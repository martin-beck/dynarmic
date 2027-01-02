/* SPDX-License-Identifier: 0BSD */

#include <array>
#include <bit>
#include <cstdint>
#include <random>

#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/fp/fpsr.h"
#include "dynarmic/common/fp/op/FPToFixed.h"
#include "./testenv.h"

using namespace Dynarmic;

TEST_CASE("A64: unsigned word FP conversions preserve FPSR flags", "[a64][fp]") {
    A64TestEnv env;
    A64::UserConfig config{};
    config.callbacks = &env;
    env.code_mem = {
        0x1e790020, // fcvtzu w0, d1
        0x1e710062, // fcvtmu w2, d3
        0x1e59c0a4, // fcvtzu w4, d5, #16
        0xb5ffffa9, // cbnz x9, start
    };
    A64::Jit jit{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::bit_cast<std::uint64_t>(0.5), std::bit_cast<std::uint64_t>(1.5),
        std::bit_cast<std::uint64_t>(4294967295.0),
        std::bit_cast<std::uint64_t>(4294967295.5),
        std::bit_cast<std::uint64_t>(4294967296.0),
        std::bit_cast<std::uint64_t>(2147483648.0),
        std::bit_cast<std::uint64_t>(-0.5), std::bit_cast<std::uint64_t>(-1.0),
        std::bit_cast<std::uint64_t>(-1.5),
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0x7ff0000000000001ULL},
        std::uint64_t{0xfff8000000000001ULL},
    };
    std::mt19937_64 random{0xf2f32d64};
    constexpr auto matrix_size = patterns.size() * patterns.size() * 4;
    for (std::size_t trial = 0; trial < matrix_size + 512; ++trial) {
        const auto lhs = trial < matrix_size ? patterns[trial % patterns.size()] : random();
        const auto rhs = trial < matrix_size ? patterns[(trial / patterns.size()) % patterns.size()] : random();
        const auto scaled = trial < matrix_size ? patterns[(trial / (patterns.size() * 4)) % patterns.size()] : random();
        const auto fpcr = static_cast<std::uint32_t>(((trial / (patterns.size() * patterns.size())) % 4) << 24);
        const auto sticky = trial % 5 == 0 ? std::uint32_t{0x10} : std::uint32_t{0};
        FP::FPSR expected_fpsr{sticky};
        const auto expected0 = FP::FPToFixed<std::uint64_t>(32, lhs, 0, true,
            FP::FPCR{fpcr}, FP::RoundingMode::TowardsZero, expected_fpsr);
        const auto expected2 = FP::FPToFixed<std::uint64_t>(32, rhs, 0, true,
            FP::FPCR{fpcr}, FP::RoundingMode::TowardsMinusInfinity, expected_fpsr);
        const auto expected4 = FP::FPToFixed<std::uint64_t>(32, scaled, 16, true,
            FP::FPCR{fpcr}, FP::RoundingMode::TowardsZero, expected_fpsr);
        jit.SetVector(1, {lhs, 0});
        jit.SetVector(3, {rhs, 0});
        jit.SetVector(5, {scaled, 0});
        jit.SetRegister(9, 0);
        jit.SetPC(0);
        jit.SetFpcr(fpcr);
        jit.SetFpsr(sticky);
        env.ticks_left = 4;
        jit.Run();
        INFO("trial=" << trial << " fpcr=" << fpcr);
        REQUIRE(jit.GetRegister(0) == expected0);
        REQUIRE(jit.GetRegister(2) == expected2);
        REQUIRE(jit.GetRegister(4) == expected4);
        REQUIRE(jit.GetFpsr() == expected_fpsr.Value());
    }
}

TEST_CASE("A64: signed single-to-word conversion isolated IOC", "[a64][fp]") {
    struct Pattern {
        std::uint32_t unscaled;
        std::uint32_t scaled;
        bool invalid;
    };
    constexpr std::array patterns{
        Pattern{0x4effffff, 0x4d7fffff, false}, // Largest FP32 below +2^31 after scaling.
        Pattern{0x4f000000, 0x4d800000, true},  // +2^31.
        Pattern{0x7f800000, 0x7f800000, true},  // +infinity.
        Pattern{0xcf000000, 0xcd800000, false}, // -2^31 is valid.
        Pattern{0xcf000001, 0xcd800001, true},  // Negative overflow.
        Pattern{0xff800000, 0xff800000, true},  // -infinity.
        Pattern{0x7fc00001, 0x7fc00001, true},  // Quiet NaN.
        Pattern{0xffc00001, 0xffc00001, true},  // Negative quiet NaN.
        Pattern{0x7f800001, 0x7f800001, true},  // Signaling NaN.
        Pattern{0xff800001, 0xff800001, true},  // Negative signaling NaN.
        Pattern{0x80000000, 0x80000000, false}, // Negative zero.
        Pattern{0x00000001, 0x00000001, false}, // Positive subnormal.
        Pattern{0x3fe00000, 0x3e000000, false}, // Inexact +1.75 / +0.125.
    };
    for (const bool scaled : {false, true}) {
        for (const bool scalar_destination : {false, true}) {
            A64TestEnv env;
            A64::UserConfig config{};
            config.callbacks = &env;
            const auto instruction = scaled ? (scalar_destination ? 0x5f3dfc20U : 0x1e18f420U) :
                                              (scalar_destination ? 0x5ea1b820U : 0x1e380020U);
            env.code_mem = {instruction, 0x14000001}; // fcvtzs {w0/s0}, s1[, #3]; b +4
            A64::Jit jit{config};
            for (std::uint32_t mode = 0; mode < 16; ++mode) {
                const auto fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
                for (const auto& pattern : patterns) {
                    const auto input = scaled ? pattern.scaled : pattern.unscaled;
                    FP::FPSR expected_fpsr{};
                    const auto expected = FP::FPToFixed<std::uint32_t>(32, input, scaled ? 3 : 0, false,
                        FP::FPCR{fpcr}, FP::RoundingMode::TowardsZero, expected_fpsr);
                    jit.SetVector(0, {0xfeedfacecafebabeULL, 0x123456789abcdef0ULL});
                    jit.SetVector(1, {input, 0xdeadbeefdeadbeefULL});
                    jit.SetRegister(0, 0xfeedfacecafebabeULL);
                    jit.SetPC(0);
                    jit.SetFpcr(fpcr);
                    jit.SetFpsr(0);
                    env.ticks_left = 2;
                    jit.Run();
                    INFO("scaled=" << scaled << " scalar=" << scalar_destination << " fpcr=" << fpcr
                         << " input=" << input);
                    REQUIRE((expected_fpsr.Value() & 1) == static_cast<std::uint32_t>(pattern.invalid));
                    REQUIRE((jit.GetFpsr() & 1) == static_cast<std::uint32_t>(pattern.invalid));
                    if (scalar_destination) {
                        REQUIRE(jit.GetVector(0)[0] == expected);
                    } else {
                        REQUIRE(jit.GetRegister(0) == expected);
                    }
                    REQUIRE(jit.GetPC() == 8);
                    REQUIRE(env.ticks_left == 0);
                }
            }
        }
    }
}

TEST_CASE("A64: unsigned word conversion linked loop benchmark", "[a64][fp][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    config.callbacks = &env;
    env.code_mem = {
        0x1e790020, // fcvtzu w0, d1
        0xd1000442, // sub x2, x2, #1
        0xb5ffffc2, // cbnz x2, start
    };
    constexpr std::uint64_t iterations = 10'000'000;
    constexpr auto input = std::bit_cast<std::uint64_t>(12345.5);
    auto run = [&](A64::Jit& jit) {
        jit.SetVector(1, {input, 0});
        jit.SetRegister(2, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 3;
        jit.Run();
        return jit.GetRegister(0);
    };
    A64::Jit warmed{config};
    REQUIRE(run(warmed) == 12345);
    REQUIRE(warmed.GetRegister(2) == 0);
    REQUIRE(warmed.GetPC() == 12);
    REQUIRE(warmed.GetFpsr() == 0x10);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("warmed x64 unsigned word conversion") {
        return run(warmed);
    };
    BENCHMARK("fresh JIT plus first unsigned word conversion run") {
        A64::Jit fresh{config};
        return run(fresh);
    };
}

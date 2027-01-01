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

using System;
using AiDotNet.MixedPrecision;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MixedPrecision;

/// <summary>
/// FP8 conversion must round to nearest, ties to even, over the whole range including subnormals, as the
/// OCP FP8 spec and <c>torch.float8_e4m3fn</c> / <c>torch.float8_e5m2</c> casts do (issue #2938).
/// </summary>
public class Float8RoundingTests
{
    [Theory]
    [InlineData(0.00121f, 0.001953125f)]     // (2^-10, 2^-9) used to flush to zero
    [InlineData(0.01508f, 0.015625f)]        // [7.5 * 2^-9, 2^-6) used to cap at 7 * 2^-9
    [InlineData(0.01546f, 0.015625f)]
    [InlineData(1.0625f, 1.0f)]              // tie: 0x38 is even (was 1.125)
    [InlineData(0.0048828125f, 0.00390625f)] // subnormal tie 2.5 * 2^-9 -> 2 * 2^-9 (was 3 * 2^-9)
    [InlineData(0.0009765625f, 0.0f)]        // exactly half the smallest subnormal ties to 0
    [InlineData(0.00098f, 0.001953125f)]     // just above half the smallest subnormal
    [InlineData(-1.0625f, -1.0f)]
    public void E4M3_MatchesTorch(float x, float expected)
    {
        Assert.Equal(expected, Float8E4M3.FromFloat(x).ToFloat());
    }

    [Theory]
    [InlineData(0.0087890625f, 0.0078125f)] // tie: 1.125 * 2^-7 -> 2^-7 (was 1.25 * 2^-7)
    [InlineData(2.2888184e-5f, 3.0517578e-5f)] // subnormal tie 1.5 * 2^-16 -> 2 * 2^-16
    [InlineData(3.8146973e-5f, 3.0517578e-5f)] // subnormal tie 2.5 * 2^-16 -> 2 * 2^-16
    [InlineData(1.125f, 1.0f)]
    [InlineData(1.375f, 1.5f)]
    public void E5M2_MatchesTorch(float x, float expected)
    {
        Assert.Equal(expected, Float8E5M2.FromFloat(x).ToFloat());
    }

    [Fact]
    public void E4M3_EveryMidpointRoundsToTheEvenCode_AndNeighboursToTheNearest()
    {
        // Positive finite codes 0x00..0x7E; ToFloat is exact for all of them.
        for (int code = 0; code < 0x7E; code++)
        {
            float lo = Float8E4M3FromCode(code);
            float hi = Float8E4M3FromCode(code + 1);
            float mid = (lo + hi) / 2;
            float even = (code & 1) == 0 ? lo : hi;
            Assert.Equal(even, Float8E4M3.FromFloat(mid).ToFloat());
            Assert.Equal(lo, Float8E4M3.FromFloat(lo + (mid - lo) * 0.5f).ToFloat());
            Assert.Equal(hi, Float8E4M3.FromFloat(mid + (hi - mid) * 0.5f).ToFloat());
        }
    }

    [Fact]
    public void E5M2_EveryMidpointRoundsToTheEvenCode()
    {
        for (int code = 0; code < 0x7B; code++)
        {
            float lo = Float8E5M2FromCode(code);
            float hi = Float8E5M2FromCode(code + 1);
            float mid = (lo + hi) / 2;
            float even = (code & 1) == 0 ? lo : hi;
            Assert.Equal(even, Float8E5M2.FromFloat(mid).ToFloat());
        }
    }

    // Decodes a positive code from its definition: exponent field e, mantissa m.
    private static float Float8E4M3FromCode(int code)
    {
        int e = code >> 3, m = code & 7;
        return e == 0 ? m * (float)Math.Pow(2, -9) : (1 + m / 8f) * (float)Math.Pow(2, e - 7);
    }

    private static float Float8E5M2FromCode(int code)
    {
        int e = code >> 2, m = code & 3;
        return e == 0 ? m * (float)Math.Pow(2, -16) : (1 + m / 4f) * (float)Math.Pow(2, e - 15);
    }
}

using System;
using AiDotNet.Video.Enhancement;
using AiDotNet.Video.FrameInterpolation;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ElementWiseSweep;

/// <summary>
/// The video timestep embedding and coordinate grid now build their tables in double and convert them in one pass.
/// These compare them with direct per-element formulas, for float and double.
/// </summary>
public class VideoHelperEquivalenceTests
{
    [Fact]
    public void SvdSinusoid_Double_MatchesFormula() => AssertSinusoid<double>(1e-12);

    [Fact]
    public void SvdSinusoid_Float_MatchesFormula() => AssertSinusoid<float>(1e-6);

    [Fact]
    public void AmtCoordsGrid_Double_HoldsPixelCoordinates() => AssertGrid<double>();

    [Fact]
    public void AmtCoordsGrid_Float_HoldsPixelCoordinates() => AssertGrid<float>();

    private static void AssertSinusoid<T>(double tolerance)
    {
        var steps = new[] { 0.0, 3.5, 250.0 };
        const int dim = 9;
        var table = SvdBlocks.Sinusoid<T>(steps, dim).ToArray();
        int half = dim / 2;
        for (int b = 0; b < steps.Length; b++)
        {
            for (int i = 0; i < half; i++)
            {
                double angle = steps[b] * Math.Exp(-Math.Log(10000.0) * i / half);
                Assert.Equal(Math.Cos(angle), Convert.ToDouble(table[b * dim + i]), tolerance);
                Assert.Equal(Math.Sin(angle), Convert.ToDouble(table[b * dim + half + i]), tolerance);
            }

            Assert.Equal(0.0, Convert.ToDouble(table[b * dim + dim - 1]));
        }
    }

    private static void AssertGrid<T>()
    {
        const int batch = 2, height = 3, width = 4;
        var grid = AmtOps.CoordsGrid<T>(batch, height, width).ToArray();
        int plane = height * width;
        for (int b = 0; b < batch; b++)
        {
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    Assert.Equal(x, Convert.ToDouble(grid[2 * b * plane + y * width + x]));
                    Assert.Equal(y, Convert.ToDouble(grid[(2 * b + 1) * plane + y * width + x]));
                }
            }
        }
    }
}

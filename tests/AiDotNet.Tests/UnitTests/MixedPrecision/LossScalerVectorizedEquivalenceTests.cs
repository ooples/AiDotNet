using System;
using System.Linq;
using AiDotNet.MixedPrecision;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MixedPrecision;

/// <summary>
/// Loss-scaler unscaling now runs as one vectorized scalar multiply with a bulk overflow scan. These check the unscaled
/// values and the overflow flag against direct division, for float and double, on tensors and vectors.
/// </summary>
public class LossScalerVectorizedEquivalenceTests
{
    private static readonly double[] Scaled = { 1024.0, -512.0, 256.0, 0.0, 2048.0, -128.0 };

    [Fact]
    public void Unscale_Double_MatchesDivision() => AssertUnscale<double>(v => v, double.NaN);

    [Fact]
    public void Unscale_Float_MatchesDivision() => AssertUnscale<float>(v => (float)v, float.PositiveInfinity);

    private static void AssertUnscale<T>(Func<double, T> convert, T overflowValue)
    {
        const double scale = 256.0;

        var tensorScaler = new LossScaler<T>(initialScale: scale, dynamicScaling: false);
        var tensor = new Tensor<T>(Scaled.Select(convert).ToArray(), new[] { 2, 3 });
        Assert.True(tensorScaler.UnscaleGradientsAndCheck(tensor));
        var unscaled = tensor.ToArray();
        for (int i = 0; i < Scaled.Length; i++)
        {
            Assert.Equal(Scaled[i] / scale, Convert.ToDouble(unscaled[i]), 12);
        }

        var vectorScaler = new LossScaler<T>(initialScale: scale, dynamicScaling: false);
        var vector = new Vector<T>(Scaled.Select(convert).ToArray());
        vectorScaler.UnscaleGradients(vector);
        for (int i = 0; i < Scaled.Length; i++)
        {
            Assert.Equal(Scaled[i] / scale, Convert.ToDouble(vector[i]), 12);
        }

        Assert.False(vectorScaler.DetectOverflow(vector));
        var withOverflow = Scaled.Select(convert).ToArray();
        withOverflow[4] = overflowValue;
        Assert.True(vectorScaler.DetectOverflow(new Vector<T>(withOverflow)));
        Assert.False(new LossScaler<T>(initialScale: scale, dynamicScaling: false)
            .UnscaleGradientsAndCheck(new Tensor<T>(withOverflow, new[] { 2, 3 })));
    }
}

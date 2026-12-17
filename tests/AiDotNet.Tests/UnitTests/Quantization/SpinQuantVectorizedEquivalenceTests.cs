using System;
using System.Reflection;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Strategies;
using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Quantization;

/// <summary>
/// SpinQuant's rotated round-trip error now runs on engine ops (matrix-vector product, round, clamp, dot product),
/// whose sums may run in a different order. This compares it with a direct double computation, for float and double.
/// </summary>
public class SpinQuantVectorizedEquivalenceTests
{
    private const int Size = 6;

    [Fact]
    public void RotatedRoundTripError_Double_MatchesReference()
    {
        var (weights, rotation) = MakeInputs();
        double actual = Error<double>(weights, rotation, v => v);
        double expected = ReferenceError(weights, rotation, qMax: 7);
        Assert.True(Math.Abs(actual - expected) <= 1e-10 * Math.Max(1.0, expected), $"{actual} vs {expected}");
    }

    [Fact]
    public void RotatedRoundTripError_Float_MatchesReference()
    {
        var (weights, rotation) = MakeInputs();
        var weightsAsFloat = Array.ConvertAll(weights, v => (double)(float)v);
        var rotationAsFloat = Array.ConvertAll(rotation, v => (double)(float)v);
        double actual = Error<float>(weightsAsFloat, rotationAsFloat, v => (float)v);
        double expected = ReferenceError(weightsAsFloat, rotationAsFloat, qMax: 7);
        Assert.True(Math.Abs(actual - expected) <= 1e-4 * Math.Max(1.0, expected), $"{actual} vs {expected}");
    }

    private static (double[] Weights, double[] Rotation) MakeInputs()
    {
        // The weights sit midway between quantization levels of the scale they produce, so float rounding cannot flip a level.
        var weights = new[] { 0.9, -0.31, 0.47, -0.66, 0.12, 0.58 };
        var rotation = new double[Size * Size];
        for (int i = 0; i < Size; i++) rotation[i * Size + i] = 1.0;
        return (weights, rotation);
    }

    private static double Error<T>(double[] weights, double[] rotation, Func<double, T> convert)
    {
        var config = new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int8,
            Strategy = QuantizationStrategy.SpinQuant,
            TargetBitWidth = 4,
            UseSymmetricQuantization = true
        };
        var quantizer = new SpinQuantQuantizer<T, T[], T[]>(config, numIterations: 1, blockSize: Size);
        var method = typeof(SpinQuantQuantizer<T, T[], T[]>).GetMethod(
            "ComputeQuantizationError", BindingFlags.NonPublic | BindingFlags.Instance);
        Assert.NotNull(method);
        var result = method?.Invoke(quantizer, new object?[]
        {
            new Vector<T>(Array.ConvertAll(weights, v => convert(v))),
            Array.ConvertAll(rotation, v => convert(v)),
            Size,
            convert(7.0)
        });
        return Convert.ToDouble(result);
    }

    // scale = max|R·w| / qMax; error = Σ (r − clamp(round(r / scale), −qMax, qMax)·scale)².
    private static double ReferenceError(double[] weights, double[] rotation, double qMax)
    {
        var rotated = new double[Size];
        double maxAbs = 0;
        for (int i = 0; i < Size; i++)
        {
            for (int j = 0; j < Size; j++) rotated[i] += rotation[i * Size + j] * weights[j];
            maxAbs = Math.Max(maxAbs, Math.Abs(rotated[i]));
        }

        double scale = maxAbs > 0 ? maxAbs / qMax : 1.0;
        double total = 0;
        foreach (double r in rotated)
        {
            double q = Math.Min(qMax, Math.Max(-qMax, Math.Round(r / scale)));
            double e = r - q * scale;
            total += e * e;
        }

        return total;
    }
}

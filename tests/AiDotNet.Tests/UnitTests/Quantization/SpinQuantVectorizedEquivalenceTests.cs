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
        // A non-identity orthogonal block: Givens rotations (c = 0.6, s = 0.8) on axes (0, 1) and (3, 4). The reference
        // error is 0.0043172; skipping the rotation would give 0.0090735 and applying its transpose 0.0117245.
        var rotation = new double[Size * Size];
        for (int i = 0; i < Size; i++) rotation[i * Size + i] = 1.0;
        rotation[0 * Size + 0] = 0.6; rotation[0 * Size + 1] = -0.8;
        rotation[1 * Size + 0] = 0.8; rotation[1 * Size + 1] = 0.6;
        rotation[3 * Size + 3] = 0.6; rotation[3 * Size + 4] = 0.8;
        rotation[4 * Size + 3] = -0.8; rotation[4 * Size + 4] = 0.6;
        return (weights, rotation);
    }

    [Fact]
    public void RotatedRoundTripError_SubnormalWeights_DoesNotThrow()
    {
        // max|w| / qMax underflows to zero here; the scale falls back to one, so the weights round to zero and the
        // error is their own (vanishing) squared norm instead of a zero-scale division.
        var weights = new double[Size];
        weights[2] = double.Epsilon;
        var rotation = new double[Size * Size];
        for (int i = 0; i < Size; i++) rotation[i * Size + i] = 1.0;
        double actual = Error<double>(weights, rotation, v => v);
        Assert.Equal(0.0, actual);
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
        var rotationMatrix = new Matrix<T>(Size, Size);
        for (int i = 0; i < Size; i++)
        {
            for (int j = 0; j < Size; j++) rotationMatrix[i, j] = convert(rotation[i * Size + j]);
        }

        var result = method?.Invoke(quantizer, new object?[]
        {
            new Vector<T>(Array.ConvertAll(weights, v => convert(v))),
            rotationMatrix,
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

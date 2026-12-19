using System;
using System.Linq;
using AiDotNet.Control;
using AiDotNet.OnlineLearning;
using AiDotNet.Pruning;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ElementWiseSweep;

/// <summary>
/// The control helpers, magnitude pruning and the online SGD regressor now work through spans, bulk conversions and
/// engine ops. These compare them with direct double computations, for float and double.
/// </summary>
public class ControlPruningOnlineEquivalenceTests
{
    private static readonly double[,] A = { { -2.0, 0.5, 0.1 }, { 0.3, -1.5, 0.2 }, { -0.4, 0.6, -3.0 } };

    [Fact]
    public void ControlMath_Double_MatchesReference() => AssertControlMath<double>(v => v, 1e-12);

    [Fact]
    public void ControlMath_Float_MatchesReference() => AssertControlMath<float>(v => (float)v, 1e-5);

    [Fact]
    public void LyapunovContinuous_Double_SatisfiesEquation() => AssertLyapunov<double>(v => v, 1e-9);

    [Fact]
    public void LyapunovContinuous_Float_SatisfiesEquation() => AssertLyapunov<float>(v => (float)v, 1e-3);

    [Fact]
    public void MagnitudeMask_Double_PrunesSmallest() => AssertMagnitudeMask<double>(v => v);

    [Fact]
    public void MagnitudeMask_Float_PrunesSmallest() => AssertMagnitudeMask<float>(v => (float)v);

    [Fact]
    public void OnlineSgd_Double_MatchesReference() => AssertOnlineSgd<double>(v => v, 1e-12);

    [Fact]
    public void OnlineSgd_Float_MatchesReference() => AssertOnlineSgd<float>(v => (float)v, 1e-4);

    private static Matrix<T> ToMatrix<T>(double[,] values, Func<double, T> convert)
    {
        var m = new Matrix<T>(values.GetLength(0), values.GetLength(1));
        for (int i = 0; i < m.Rows; i++)
            for (int j = 0; j < m.Columns; j++) m[i, j] = convert(values[i, j]);
        return m;
    }

    private static void AssertControlMath<T>(Func<double, T> convert, double tolerance)
    {
        var b = new double[,] { { 1.0, -2.0, 0.5, 4.0 }, { 3.0, 0.25, -1.0, 2.0 }, { -0.5, 6.0, 1.5, -3.0 }, { 2.5, -1.25, 0.75, 1.0 } };
        var c = new double[,] { { 0.5, 1.0, -1.0, 2.0 }, { -2.0, 0.0, 3.0, 1.0 }, { 1.0, 1.5, -0.5, 0.25 }, { 0.0, -1.0, 2.0, 4.0 } };
        var mb = ToMatrix(b, convert);
        var mc = ToMatrix(c, convert);

        var sym = ControlMath<T>.Symmetrize(mb);
        double frob = 0, dist = 0;
        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < 4; j++)
            {
                Assert.Equal(0.5 * (b[i, j] + b[j, i]), Convert.ToDouble(sym[i, j]), tolerance);
                frob += b[i, j] * b[i, j];
                dist += (b[i, j] - c[i, j]) * (b[i, j] - c[i, j]);
            }
        }

        Assert.Equal(Math.Sqrt(frob), ControlMath<T>.FrobeniusNorm(mb), tolerance * 10);
        Assert.Equal(Math.Sqrt(dist), ControlMath<T>.Distance(mb, mc), tolerance * 10);

        var block = ControlMath<T>.Block(mb, 1, 2, 2);
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) Assert.Equal(b[1 + i, 2 + j], Convert.ToDouble(block[i, j]), tolerance);
    }

    private static void AssertLyapunov<T>(Func<double, T> convert, double tolerance)
    {
        var q = new double[,] { { 2.0, 0.5, 0.0 }, { 0.5, 1.0, 0.2 }, { 0.0, 0.2, 3.0 } };
        var p = new LyapunovSolver<T>().SolveContinuous(ToMatrix(A, convert), ToMatrix(q, convert));

        // Aᵀ P + P A + Q = 0, evaluated in double.
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                double residual = q[i, j];
                for (int k = 0; k < 3; k++)
                    residual += A[k, i] * Convert.ToDouble(p[k, j]) + Convert.ToDouble(p[i, k]) * A[k, j];
                Assert.True(Math.Abs(residual) < tolerance, $"residual[{i},{j}] = {residual}");
            }
        }
    }

    private static void AssertMagnitudeMask<T>(Func<double, T> convert)
    {
        var weights = new double[,] { { 0.9, -0.05, 0.3, -1.2 }, { 0.01, 0.7, -0.45, 0.2 }, { -0.6, 0.15, 1.1, -0.02 } };
        var strategy = new MagnitudePruningStrategy<T>();
        var w = ToMatrix(weights, convert);
        var mask = strategy.CreateMask(strategy.ComputeImportanceScores(w), 0.5);
        strategy.ApplyPruning(w, mask);

        // The six smallest magnitudes are zeroed and the rest are kept unchanged.
        var flat = weights.Cast<double>().ToArray();
        var pruned = new System.Collections.Generic.HashSet<int>(flat.Select((v, i) => (Math.Abs(v), i)).OrderBy(t => t.Item1).Take(6).Select(t => t.i));
        for (int i = 0; i < flat.Length; i++)
        {
            double expected = pruned.Contains(i) ? 0.0 : Convert.ToDouble(convert(flat[i]));
            Assert.Equal(expected, Convert.ToDouble(w[i / 4, i % 4]));
        }
    }

    private static void AssertOnlineSgd<T>(Func<double, T> convert, double tolerance)
    {
        var rng = new Random(2490);
        var model = new OnlineSGDRegressor<T>(learningRate: 0.05, learningRateSchedule: LearningRateSchedule.Constant, l2Penalty: 0.0);
        var w = new double[3];
        double bias = 0;
        for (int step = 0; step < 25; step++)
        {
            var x = new double[] { rng.NextDouble() * 2 - 1, rng.NextDouble() * 2 - 1, rng.NextDouble() * 2 - 1 };
            double y = 1.5 * x[0] - 0.5 * x[1] + 0.25 * x[2] + 0.1;
            model.PartialFit(new Vector<T>(x.Select(convert).ToArray()), convert(y));

            // Reference: squared-error SGD with the rate capped at 1 / (1 + ||x||²).
            var xr = x.Select(v => Convert.ToDouble(convert(v))).ToArray();
            double prediction = bias + w.Zip(xr, (a, b) => a * b).Sum();
            double g = prediction - Convert.ToDouble(convert(y));
            double lr = Math.Min(0.05, 1.0 / (1.0 + xr.Sum(v => v * v)));
            for (int i = 0; i < 3; i++) w[i] -= lr * g * xr[i];
            bias -= lr * g;
        }

        var weights = model.GetWeights() ?? throw new InvalidOperationException("weights were not initialised");
        for (int i = 0; i < 3; i++) Assert.Equal(w[i], Convert.ToDouble(weights[i]), tolerance);
        Assert.Equal(bias, Convert.ToDouble(model.GetBias()), tolerance);
    }
}

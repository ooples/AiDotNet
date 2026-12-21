using System;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Bayesian;
using AiDotNet.Preprocessing.FeatureSelection.Causal;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;
using AiDotNet.Preprocessing.FeatureSelection.HighDimensional;
using AiDotNet.Preprocessing.FeatureSelection.Imbalanced;
using AiDotNet.Preprocessing.FeatureSelection.Streaming;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;
using HdKnockoffFilterDouble = AiDotNet.Preprocessing.FeatureSelection.HighDimensional.KnockoffFilter<double>;
using HdKnockoffFilterFloat = AiDotNet.Preprocessing.FeatureSelection.HighDimensional.KnockoffFilter<float>;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave63HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave63HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> y) MakeImbalancedData(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            int cls = (i % 5 == 0) ? 1 : 0;
            y[i] = cls;
            for (int j = 0; j < p; j++)
            {
                if (j == 0) x[i, j] = cls * 2.8 + (rng.NextDouble() - 0.5) * 1.1;
                else if (j == 1) x[i, j] = -cls * 2.2 + (rng.NextDouble() - 0.5) * 1.3;
                else if (j == 2) x[i, j] = cls * 1.6 + (rng.NextDouble() - 0.5) * 1.4;
                else x[i, j] = rng.NextDouble() * 4.0 - 2.0;
            }
        }
        return (x, y);
    }

    private static (Matrix<double> X, Vector<double> y) MakeRegressionData(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            double s0 = rng.NextDouble() * 2.0 - 1.0;
            double s1 = rng.NextDouble() * 2.0 - 1.0;
            double s2 = rng.NextDouble() * 2.0 - 1.0;
            y[i] = 2.5 * s0 - 1.8 * s1 + 1.1 * s2 + 0.2 * (rng.NextDouble() - 0.5);
            for (int j = 0; j < p; j++)
            {
                if (j == 0) x[i, j] = s0 + 0.05 * (rng.NextDouble() - 0.5);
                else if (j == 1) x[i, j] = s1 + 0.05 * (rng.NextDouble() - 0.5);
                else if (j == 2) x[i, j] = s2 + 0.05 * (rng.NextDouble() - 0.5);
                else if (j == 3) x[i, j] = 0.6 * s0 + 0.5 * s1 + 0.3 * (rng.NextDouble() - 0.5);
                else x[i, j] = rng.NextDouble() * 2.0 - 1.0;
            }
        }
        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> y) ToFloat(Matrix<double> x, Vector<double> y)
    {
        var xf = new Matrix<float>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
            for (int j = 0; j < x.Columns; j++)
                xf[i, j] = (float)x[i, j];
        var yf = new Vector<float>(y.Length);
        for (int i = 0; i < y.Length; i++)
            yf[i] = (float)y[i];
        return (xf, yf);
    }

    private static void AssertMatrixClose(Matrix<double> expected, Matrix<double> actual, double tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
            for (int j = 0; j < expected.Columns; j++)
                Assert.True(Math.Abs(expected[i, j] - actual[i, j]) <= tol,
                    $"Mismatch at ({i},{j}): expected={expected[i, j]}, actual={actual[i, j]}");
    }

    private static void AssertVectorClose(Vector<double> expected, Vector<double> actual, double tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double scale = Math.Max(1.0, Math.Abs(expected[i]));
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tol * scale,
                $"Mismatch at {i}: expected={expected[i]}, actual={actual[i]}");
        }
    }

    private static (double MedianMs, long MedianAllocBytes) Measure(Action action, int warmups = 2, int iters = 7)
    {
        for (int i = 0; i < warmups; i++)
            action();

        var times = new double[iters];
        var allocs = new long[iters];
        for (int i = 0; i < iters; i++)
        {
#if NETCOREAPP3_0_OR_GREATER
            long a0 = GC.GetAllocatedBytesForCurrentThread();
#else
            long a0 = 0L;
#endif
            long t0 = Stopwatch.GetTimestamp();
            action();
            long t1 = Stopwatch.GetTimestamp();
#if NETCOREAPP3_0_OR_GREATER
            long a1 = GC.GetAllocatedBytesForCurrentThread();
#else
            long a1 = 0L;
#endif
            times[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            allocs[i] = a1 - a0;
        }
        Array.Sort(times);
        Array.Sort(allocs);
        return (times[iters / 2], allocs[iters / 2]);
    }

    [Fact]
    public void HighDimensionalKnockoffFilter_FitTransform_Parity()
    {
        var (x, y) = MakeRegressionData(120, 12, 101);
        var fast = new HdKnockoffFilterDouble(nFeaturesToSelect: 5, fdrThreshold: 0.2, randomState: 42);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new HdKnockoffFilterDouble(nFeaturesToSelect: 5, fdrThreshold: 0.2, randomState: 42);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.FeatureStatistics);
        Assert.NotNull(fast.FeatureStatistics);
        AssertVectorClose(refSel.FeatureStatistics, fast.FeatureStatistics, 1e-6);
        Assert.NotNull(refSel.KnockoffStatistics);
        Assert.NotNull(fast.KnockoffStatistics);
        AssertVectorClose(refSel.KnockoffStatistics, fast.KnockoffStatistics, 1e-6);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new HdKnockoffFilterFloat(nFeaturesToSelect: 5, fdrThreshold: 0.2, randomState: 42);
        var refF = new HdKnockoffFilterFloat(nFeaturesToSelect: 5, fdrThreshold: 0.2, randomState: 42);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void ImbalancedSMOTEFeatureSelector_FitTransform_Parity()
    {
        var (x, y) = MakeImbalancedData(150, 14, 202);
        var fast = new SMOTEFeatureSelector<double>(nFeaturesToSelect: 5, nNeighbors: 5, samplingRatio: 1.0, randomState: 55);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new SMOTEFeatureSelector<double>(nFeaturesToSelect: 5, nNeighbors: 5, samplingRatio: 1.0, randomState: 55);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.FeatureScores);
        Assert.NotNull(fast.FeatureScores);
        AssertVectorClose(refSel.FeatureScores, fast.FeatureScores, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new SMOTEFeatureSelector<float>(nFeaturesToSelect: 5, nNeighbors: 5, samplingRatio: 1.0, randomState: 55);
        var refF = new SMOTEFeatureSelector<float>(nFeaturesToSelect: 5, nNeighbors: 5, samplingRatio: 1.0, randomState: 55);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void StreamingExponentialDecaySelector_FitTransform_Parity()
    {
        var (x, y) = MakeRegressionData(320, 14, 303);
        var fast = new ExponentialDecaySelector<double>(nFeaturesToSelect: 5, decayFactor: 0.98);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new ExponentialDecaySelector<double>(nFeaturesToSelect: 5, decayFactor: 0.98);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.FeatureScores);
        Assert.NotNull(fast.FeatureScores);
        AssertVectorClose(refSel.FeatureScores, fast.FeatureScores, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        // Also test PartialFit accumulation
        fast.PartialFit(x, y);
        using (new GradientTape<double>())
            refSel.PartialFit(x, y);
        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(refSel.FeatureScores, fast.FeatureScores, 1e-8);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new ExponentialDecaySelector<float>(nFeaturesToSelect: 5, decayFactor: 0.98);
        var refF = new ExponentialDecaySelector<float>(nFeaturesToSelect: 5, decayFactor: 0.98);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void BayesianARDSelector_FitTransform_Parity()
    {
        var (x, y) = MakeRegressionData(140, 14, 404);
        var fast = new ARDSelector<double>(nFeaturesToSelect: 5, maxIterations: 200);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new ARDSelector<double>(nFeaturesToSelect: 5, maxIterations: 200);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.Alphas);
        Assert.NotNull(fast.Alphas);
        AssertVectorClose(refSel.Alphas, fast.Alphas, 1e-6);
        Assert.NotNull(refSel.Coefficients);
        Assert.NotNull(fast.Coefficients);
        AssertVectorClose(refSel.Coefficients, fast.Coefficients, 1e-6);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new ARDSelector<float>(nFeaturesToSelect: 5, maxIterations: 200);
        var refF = new ARDSelector<float>(nFeaturesToSelect: 5, maxIterations: 200);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void CausalPCAlgorithmSelector_FitTransform_Parity()
    {
        var (x, y) = MakeRegressionData(120, 8, 505);
        var fast = new PCAlgorithmSelector<double>(maxFeatures: 5, alpha: 0.05, maxConditioningSetSize: 2);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new PCAlgorithmSelector<double>(maxFeatures: 5, alpha: 0.05, maxConditioningSetSize: 2);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.ConnectionStrengths);
        Assert.NotNull(fast.ConnectionStrengths);
        for (int i = 0; i < refSel.ConnectionStrengths.Length; i++)
            Assert.True(Math.Abs(refSel.ConnectionStrengths[i] - fast.ConnectionStrengths[i]) <= 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new PCAlgorithmSelector<float>(maxFeatures: 5, alpha: 0.05, maxConditioningSetSize: 2);
        var refF = new PCAlgorithmSelector<float>(maxFeatures: 5, alpha: 0.05, maxConditioningSetSize: 2);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void HelpersMaximalInformationCoefficient_Scores_Parity()
    {
        var (x, y) = MakeRegressionData(100, 10, 606);
        var xT = Tensor<double>.FromMatrix(x);
        var yT = Tensor<double>.FromVector(y);

        var fast = MaximalInformationCoefficient.Scores(xT, yT, 0.6, 15.0).ToVector();
        Vector<double> refScores;
        using (new GradientTape<double>())
        {
            refScores = MaximalInformationCoefficient.Scores(xT, yT, 0.6, 15.0).ToVector();
        }
        AssertVectorClose(refScores, fast, 1e-8);

        var (xf, yf) = ToFloat(x, y);
        var xTf = Tensor<float>.FromMatrix(xf);
        var yTf = Tensor<float>.FromVector(yf);
        var fastF = MaximalInformationCoefficient.Scores(xTf, yTf, 0.6, 15.0).ToVector();
        Vector<float> refF;
        using (new GradientTape<float>())
        {
            refF = MaximalInformationCoefficient.Scores(xTf, yTf, 0.6, 15.0).ToVector();
        }
        for (int i = 0; i < refF.Length; i++)
            Assert.True(Math.Abs(refF[i] - fastF[i]) <= 1e-5f);
    }

    [Fact]
    public void Wave63_Benchmarks_Report()
    {
        var (xReg, yReg) = MakeRegressionData(256, 20, 11);
        var (xImb, yImb) = MakeImbalancedData(256, 24, 22);
        var (xStr, yStr) = MakeRegressionData(512, 32, 33);
        var (xPc, yPc) = MakeRegressionData(160, 10, 44);
        var (xMic, yMic) = MakeRegressionData(120, 12, 55);
        var xMicT = Tensor<double>.FromMatrix(xMic);
        var yMicT = Tensor<double>.FromVector(yMic);

        var (t1, a1) = Measure(() => new HdKnockoffFilterDouble(6, 0.2, 42).FitTransform(xReg, yReg));
        _output.WriteLine($"WAVE63_BENCH|HighDimensionalKnockoffFilter.FitTransform|{t1:F4}|{a1}");

        var (t2, a2) = Measure(() => new SMOTEFeatureSelector<double>(8, 5, 1.0, 55).FitTransform(xImb, yImb));
        _output.WriteLine($"WAVE63_BENCH|ImbalancedSMOTEFeatureSelector.FitTransform|{t2:F4}|{a2}");

        var (t3, a3) = Measure(() => new ExponentialDecaySelector<double>(8, 0.98).FitTransform(xStr, yStr));
        _output.WriteLine($"WAVE63_BENCH|StreamingExponentialDecaySelector.FitTransform|{t3:F4}|{a3}");

        var (t4, a4) = Measure(() => new ARDSelector<double>(8, 1e8, 200).FitTransform(xReg, yReg));
        _output.WriteLine($"WAVE63_BENCH|BayesianARDSelector.FitTransform|{t4:F4}|{a4}");

        var (t5, a5) = Measure(() => new PCAlgorithmSelector<double>(6, 0.05, 2).FitTransform(xPc, yPc));
        _output.WriteLine($"WAVE63_BENCH|CausalPCAlgorithmSelector.FitTransform|{t5:F4}|{a5}");

        var (t6, a6) = Measure(() => MaximalInformationCoefficient.Scores(xMicT, yMicT, 0.6, 15.0));
        _output.WriteLine($"WAVE63_BENCH|HelpersMaximalInformationCoefficient.Scores|{t6:F4}|{a6}");
    }
}

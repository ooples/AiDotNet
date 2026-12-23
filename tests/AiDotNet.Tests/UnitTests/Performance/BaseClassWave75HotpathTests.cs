using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Hybrid;
using AiDotNet.Preprocessing.FeatureSelection.Stability;
using AiDotNet.Preprocessing.FeatureSelection.Statistical;
using AiDotNet.Preprocessing.FeatureSelection.Wrapper;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave75HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave75HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> Y) CreateRegressionDataDouble(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
                x[i, j] = rng.NextDouble() * 4.0 - 2.0;
            y[i] = 2.4 * x[i, 0] - 1.7 * x[i, 1] + 1.0 * x[i, 2] + 0.2 * (rng.NextDouble() - 0.5);
        }

        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> Y) CreateRegressionDataFloat(int n, int p, int seed)
    {
        var (xd, yd) = CreateRegressionDataDouble(n, p, seed);
        var x = new Matrix<float>(n, p);
        var y = new Vector<float>(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
                x[i, j] = (float)xd[i, j];
            y[i] = (float)yd[i];
        }

        return (x, y);
    }

    private static (Matrix<double> X, Vector<double> Y) CreateClassificationDataDouble(int n, int p, int nClasses, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            int cls = i % nClasses;
            y[i] = cls;
            for (int j = 0; j < p; j++)
            {
                double shift = j < 5 ? cls * 1.5 * (j % 2 == 0 ? 1.0 : -1.0) : 0.0;
                x[i, j] = shift + rng.NextDouble() * 2.0 - 1.0;
            }
        }

        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> Y) CreateClassificationDataFloat(int n, int p, int nClasses, int seed)
    {
        var (xd, yd) = CreateClassificationDataDouble(n, p, nClasses, seed);
        var x = new Matrix<float>(n, p);
        var y = new Vector<float>(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
                x[i, j] = (float)xd[i, j];
            y[i] = (float)yd[i];
        }

        return (x, y);
    }

    private static (Matrix<double> X, Vector<double> F1, Vector<double> F2) CreateTwoWayDataDouble(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var f1 = new Vector<double>(n);
        var f2 = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            int l1 = i % 3;
            int l2 = (i / 3) % 4;
            f1[i] = l1;
            f2[i] = l2;
            for (int j = 0; j < p; j++)
            {
                double eff = (j < 4 ? l1 * 1.3 : 0.0) + (j >= 2 && j < 6 ? l2 * 0.9 : 0.0);
                x[i, j] = eff + rng.NextDouble() * 2.0 - 1.0;
            }
        }

        return (x, f1, f2);
    }

    private static (Matrix<float> X, Vector<float> F1, Vector<float> F2) CreateTwoWayDataFloat(int n, int p, int seed)
    {
        var (xd, f1d, f2d) = CreateTwoWayDataDouble(n, p, seed);
        var x = new Matrix<float>(n, p);
        var f1 = new Vector<float>(n);
        var f2 = new Vector<float>(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
                x[i, j] = (float)xd[i, j];
            f1[i] = (float)f1d[i];
            f2[i] = (float)f2d[i];
        }

        return (x, f1, f2);
    }

    private static void AssertVectorClose(Vector<double>? a, Vector<double>? b, double tol)
    {
        Assert.NotNull(a);
        Assert.NotNull(b);
        if (a is null || b is null) return;
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
            Assert.True(Math.Abs(a[i] - b[i]) <= tol, $"Index {i}: expected {a[i]}, actual {b[i]} (diff={Math.Abs(a[i] - b[i])})");
    }

    private static void AssertVectorClose(Vector<float>? a, Vector<float>? b, float tol)
    {
        Assert.NotNull(a);
        Assert.NotNull(b);
        if (a is null || b is null) return;
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
            Assert.True(Math.Abs(a[i] - b[i]) <= tol, $"Index {i}: expected {a[i]}, actual {b[i]} (diff={Math.Abs(a[i] - b[i])})");
    }

    private static void AssertArrayClose(double[]? a, double[]? b, double tol)
    {
        Assert.NotNull(a);
        Assert.NotNull(b);
        if (a is null || b is null) return;
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
            Assert.True(Math.Abs(a[i] - b[i]) <= tol, $"Index {i}: expected {a[i]}, actual {b[i]} (diff={Math.Abs(a[i] - b[i])})");
    }

    private static void AssertMatrixClose(Matrix<double> a, Matrix<double> b, double tol)
    {
        Assert.Equal(a.Rows, b.Rows);
        Assert.Equal(a.Columns, b.Columns);
        for (int i = 0; i < a.Rows; i++)
            for (int j = 0; j < a.Columns; j++)
                Assert.True(Math.Abs(a[i, j] - b[i, j]) <= tol, $"({i},{j}): expected {a[i, j]}, actual {b[i, j]}");
    }

    private static void AssertMatrixClose(Matrix<float> a, Matrix<float> b, float tol)
    {
        Assert.Equal(a.Rows, b.Rows);
        Assert.Equal(a.Columns, b.Columns);
        for (int i = 0; i < a.Rows; i++)
            for (int j = 0; j < a.Columns; j++)
                Assert.True(Math.Abs(a[i, j] - b[i, j]) <= tol, $"({i},{j}): expected {a[i, j]}, actual {b[i, j]}");
    }

    private (double MedianMs, long MedianBytes) Measure(Action action, int warmups = 2, int iters = 7)
    {
        for (int w = 0; w < warmups; w++)
            action();

        var times = new double[iters];
        var bytes = new long[iters];
        double ticksToMs = 1000.0 / Stopwatch.Frequency;
        for (int i = 0; i < iters; i++)
        {
            long b0 = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            action();
            long t1 = Stopwatch.GetTimestamp();
            long b1 = AllocationMeter.GetAllocatedBytes();
            times[i] = (t1 - t0) * ticksToMs;
            bytes[i] = b1 - b0;
        }

        Array.Sort(times);
        Array.Sort(bytes);
        return (times[iters / 2], bytes[iters / 2]);
    }

    [Fact]
    public void DifferentialEvolutionFS_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(64, 14, 7501);
        var fast = new DifferentialEvolutionFS<double>(nFeaturesToSelect: 5, populationSize: 12, nGenerations: 10, randomState: 42);
        var outFast = fast.FitTransform(x, y);

        DifferentialEvolutionFS<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new DifferentialEvolutionFS<double>(nFeaturesToSelect: 5, populationSize: 12, nGenerations: 10, randomState: 42);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.FeatureScores, fast.FeatureScores, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(48, 10, 7502);
        var fastF = new DifferentialEvolutionFS<float>(nFeaturesToSelect: 4, populationSize: 10, nGenerations: 8, randomState: 42);
        var outFastF = fastF.FitTransform(xf, yf);

        DifferentialEvolutionFS<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new DifferentialEvolutionFS<float>(nFeaturesToSelect: 4, populationSize: 10, nGenerations: 8, randomState: 42);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.FeatureScores, fastF.FeatureScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void WhaleOptimizationFS_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(64, 14, 7511);
        var fast = new WhaleOptimizationFS<double>(nFeaturesToSelect: 5, populationSize: 12, nIterations: 10, randomState: 42);
        var outFast = fast.FitTransform(x, y);

        WhaleOptimizationFS<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new WhaleOptimizationFS<double>(nFeaturesToSelect: 5, populationSize: 12, nIterations: 10, randomState: 42);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        Assert.True(Math.Abs(tape.BestFitness - fast.BestFitness) <= 1e-10);
        AssertArrayClose(tape.FeatureImportances, fast.FeatureImportances, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(48, 10, 7512);
        var fastF = new WhaleOptimizationFS<float>(nFeaturesToSelect: 4, populationSize: 10, nIterations: 8, randomState: 42);
        var outFastF = fastF.FitTransform(xf, yf);

        WhaleOptimizationFS<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new WhaleOptimizationFS<float>(nFeaturesToSelect: 4, populationSize: 10, nIterations: 8, randomState: 42);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        Assert.True(Math.Abs(tapeF.BestFitness - fastF.BestFitness) <= 1e-5);
        AssertArrayClose(tapeF.FeatureImportances, fastF.FeatureImportances, 1e-4);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void BidirectionalSelection_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(64, 14, 7521);
        var fast = new BidirectionalSelection<double>(nFeaturesToSelect: 5, alphaAdd: 0.05, alphaRemove: 0.02);
        var outFast = fast.FitTransform(x, y);

        BidirectionalSelection<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new BidirectionalSelection<double>(nFeaturesToSelect: 5, alphaAdd: 0.05, alphaRemove: 0.02);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.FeatureImportances, fast.FeatureImportances, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(48, 12, 7522);
        var fastF = new BidirectionalSelection<float>(nFeaturesToSelect: 4, alphaAdd: 0.05, alphaRemove: 0.02);
        var outFastF = fastF.FitTransform(xf, yf);

        BidirectionalSelection<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new BidirectionalSelection<float>(nFeaturesToSelect: 4, alphaAdd: 0.05, alphaRemove: 0.02);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.FeatureImportances, fastF.FeatureImportances, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void TwoWayANOVASelector_Parity_And_TapeFallback()
    {
        var (x, f1, f2) = CreateTwoWayDataDouble(96, 16, 7531);
        var fast = new TwoWayANOVASelector<double>(nFeaturesToSelect: 6);
        fast.Fit(x, f1, f2);
        var outFast = fast.Transform(x);

        TwoWayANOVASelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new TwoWayANOVASelector<double>(nFeaturesToSelect: 6);
            tape.Fit(x, f1, f2);
            outTape = tape.Transform(x);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.FStatistics, fast.FStatistics, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, f1f, f2f) = CreateTwoWayDataFloat(72, 12, 7532);
        var fastF = new TwoWayANOVASelector<float>(nFeaturesToSelect: 5);
        fastF.Fit(xf, f1f, f2f);
        var outFastF = fastF.Transform(xf);

        TwoWayANOVASelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new TwoWayANOVASelector<float>(nFeaturesToSelect: 5);
            tapeF.Fit(xf, f1f, f2f);
            outTapeF = tapeF.Transform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.FStatistics, fastF.FStatistics, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void CorrelationMIHybrid_Parity_And_TapeFallback()
    {
        var (x, y) = CreateClassificationDataDouble(96, 16, 4, 7541);
        var fast = new CorrelationMIHybrid<double>(nFeaturesToSelect: 6, correlationWeight: 0.5, nBins: 8);
        var outFast = fast.FitTransform(x, y);

        CorrelationMIHybrid<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new CorrelationMIHybrid<double>(nFeaturesToSelect: 6, correlationWeight: 0.5, nBins: 8);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.CorrelationScores, fast.CorrelationScores, 1e-10);
        AssertVectorClose(tape.MIScores, fast.MIScores, 1e-10);
        AssertVectorClose(tape.HybridScores, fast.HybridScores, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateClassificationDataFloat(72, 12, 3, 7542);
        var fastF = new CorrelationMIHybrid<float>(nFeaturesToSelect: 5, correlationWeight: 0.5, nBins: 8);
        var outFastF = fastF.FitTransform(xf, yf);

        CorrelationMIHybrid<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new CorrelationMIHybrid<float>(nFeaturesToSelect: 5, correlationWeight: 0.5, nBins: 8);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.CorrelationScores, fastF.CorrelationScores, 1e-4f);
        AssertVectorClose(tapeF.MIScores, fastF.MIScores, 1e-4f);
        AssertVectorClose(tapeF.HybridScores, fastF.HybridScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void JackknifeSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(64, 14, 7551);
        var fast = new JackknifeSelector<double>(nFeaturesToSelect: 5, maxJackknifeIterations: 40);
        var outFast = fast.FitTransform(x, y);

        JackknifeSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new JackknifeSelector<double>(nFeaturesToSelect: 5, maxJackknifeIterations: 40);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.MeanImportance, fast.MeanImportance, 1e-10);
        AssertVectorClose(tape.ImportanceVariance, fast.ImportanceVariance, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(48, 10, 7552);
        var fastF = new JackknifeSelector<float>(nFeaturesToSelect: 4, maxJackknifeIterations: 30);
        var outFastF = fastF.FitTransform(xf, yf);

        JackknifeSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new JackknifeSelector<float>(nFeaturesToSelect: 4, maxJackknifeIterations: 30);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.MeanImportance, fastF.MeanImportance, 1e-4f);
        AssertVectorClose(tapeF.ImportanceVariance, fastF.ImportanceVariance, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void Wave75_Benchmarks_Report()
    {
        var (xReg, yReg) = CreateRegressionDataDouble(128, 32, 7561);
        var (mDe, bDe) = Measure(() =>
        {
            var sel = new DifferentialEvolutionFS<double>(nFeaturesToSelect: 8, populationSize: 16, nGenerations: 15, randomState: 42);
            _ = sel.FitTransform(xReg, yReg);
        });
        _output.WriteLine($"WAVE75_BENCH|WrapperDifferentialEvolutionFS.FitTransform|{mDe:F4}|{bDe}");

        var (mWoa, bWoa) = Measure(() =>
        {
            var sel = new WhaleOptimizationFS<double>(nFeaturesToSelect: 8, populationSize: 16, nIterations: 20, randomState: 42);
            _ = sel.FitTransform(xReg, yReg);
        });
        _output.WriteLine($"WAVE75_BENCH|WrapperWhaleOptimizationFS.FitTransform|{mWoa:F4}|{bWoa}");

        var (mBi, bBi) = Measure(() =>
        {
            var sel = new BidirectionalSelection<double>(nFeaturesToSelect: 8, alphaAdd: 0.05, alphaRemove: 0.02);
            _ = sel.FitTransform(xReg, yReg);
        });
        _output.WriteLine($"WAVE75_BENCH|WrapperBidirectionalSelection.FitTransform|{mBi:F4}|{bBi}");

        var (xTw, f1, f2) = CreateTwoWayDataDouble(512, 64, 7562);
        var (mTw, bTw) = Measure(() =>
        {
            var sel = new TwoWayANOVASelector<double>(nFeaturesToSelect: 12);
            sel.Fit(xTw, f1, f2);
            _ = sel.Transform(xTw);
        });
        _output.WriteLine($"WAVE75_BENCH|StatisticalTwoWayANOVA.FitTransform|{mTw:F4}|{bTw}");

        var (xCls, yCls) = CreateClassificationDataDouble(512, 64, 5, 7563);
        var (mHyb, bHyb) = Measure(() =>
        {
            var sel = new CorrelationMIHybrid<double>(nFeaturesToSelect: 12, correlationWeight: 0.5, nBins: 10);
            _ = sel.FitTransform(xCls, yCls);
        });
        _output.WriteLine($"WAVE75_BENCH|HybridCorrelationMI.FitTransform|{mHyb:F4}|{bHyb}");

        var (mJk, bJk) = Measure(() =>
        {
            var sel = new JackknifeSelector<double>(nFeaturesToSelect: 8, maxJackknifeIterations: 64);
            _ = sel.FitTransform(xReg, yReg);
        });
        _output.WriteLine($"WAVE75_BENCH|StabilityJackknife.FitTransform|{mJk:F4}|{bJk}");

        Assert.True(mDe > 0 && mWoa > 0 && mBi > 0 && mTw > 0 && mHyb > 0 && mJk > 0);
    }
}

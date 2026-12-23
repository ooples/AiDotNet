using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Bandit;
using AiDotNet.Preprocessing.FeatureSelection.Moment;
using AiDotNet.Preprocessing.FeatureSelection.Stability;
using AiDotNet.Preprocessing.FeatureSelection.Statistical;
using AiDotNet.Preprocessing.FeatureSelection.TimeSeries;
using AiDotNet.Preprocessing.FeatureSelection.Wrapper;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave76HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave76HotpathTests(ITestOutputHelper output)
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
            y[i] = 2.3 * x[i, 0] - 1.6 * x[i, 1] + 0.9 * x[i, 2] + 0.2 * (rng.NextDouble() - 0.5);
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

    private static (Matrix<double> X, Vector<double> Y) CreateBinaryDataDouble(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            int cls = i % 2;
            y[i] = cls;
            for (int j = 0; j < p; j++)
            {
                double shift = j < 6 ? cls * 1.5 * (j % 2 == 0 ? 1.0 : -1.0) : 0.0;
                x[i, j] = shift + rng.NextDouble() * 2.0 - 1.0;
            }
        }

        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> Y) CreateBinaryDataFloat(int n, int p, int seed)
    {
        var (xd, yd) = CreateBinaryDataDouble(n, p, seed);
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
    public void BootstrapFS_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(64, 14, 7601);
        var fast = new BootstrapFS<double>(nFeaturesToSelect: 5, nBootstrapSamples: 25, randomState: 42);
        var outFast = fast.FitTransform(x, y);

        BootstrapFS<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new BootstrapFS<double>(nFeaturesToSelect: 5, nBootstrapSamples: 25, randomState: 42);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.SelectionProbabilities, fast.SelectionProbabilities, 1e-10);
        AssertVectorClose(tape.ConfidenceIntervals, fast.ConfidenceIntervals, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(48, 10, 7602);
        var fastF = new BootstrapFS<float>(nFeaturesToSelect: 4, nBootstrapSamples: 20, randomState: 42);
        var outFastF = fastF.FitTransform(xf, yf);

        BootstrapFS<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new BootstrapFS<float>(nFeaturesToSelect: 4, nBootstrapSamples: 20, randomState: 42);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.SelectionProbabilities, fastF.SelectionProbabilities, 1e-4f);
        AssertVectorClose(tapeF.ConfidenceIntervals, fastF.ConfidenceIntervals, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void BimodalitySelector_Parity_And_TapeFallback()
    {
        var (x, _) = CreateBinaryDataDouble(96, 16, 7611);
        foreach (bool preferHigh in new[] { true, false })
        {
            var fast = new BimodalitySelector<double>(nFeaturesToSelect: 6, preferHighBimodality: preferHigh);
            var outFast = fast.FitTransform(x);

            BimodalitySelector<double> tape;
            Matrix<double> outTape;
            using (new GradientTape<double>())
            {
                tape = new BimodalitySelector<double>(nFeaturesToSelect: 6, preferHighBimodality: preferHigh);
                outTape = tape.FitTransform(x);
            }

            Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
            AssertVectorClose(tape.BimodalityValues, fast.BimodalityValues, 1e-10);
            AssertMatrixClose(outTape, outFast, 1e-12);
        }

        var (xf, _) = CreateBinaryDataFloat(72, 12, 7612);
        var fastF = new BimodalitySelector<float>(nFeaturesToSelect: 5, preferHighBimodality: true);
        var outFastF = fastF.FitTransform(xf);

        BimodalitySelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new BimodalitySelector<float>(nFeaturesToSelect: 5, preferHighBimodality: true);
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.BimodalityValues, fastF.BimodalityValues, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void LagFeatureSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(96, 16, 7621);
        var fast = new LagFeatureSelector<double>(nFeaturesToSelect: 6, maxLag: 6);
        var outFast = fast.FitTransform(x, y);

        LagFeatureSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new LagFeatureSelector<double>(nFeaturesToSelect: 6, maxLag: 6);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        Assert.Equal(tape.BestLags, fast.BestLags);
        AssertVectorClose(tape.BestLagCorrelations, fast.BestLagCorrelations, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(72, 12, 7622);
        var fastF = new LagFeatureSelector<float>(nFeaturesToSelect: 5, maxLag: 5);
        var outFastF = fastF.FitTransform(xf, yf);

        LagFeatureSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new LagFeatureSelector<float>(nFeaturesToSelect: 5, maxLag: 5);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        Assert.Equal(tapeF.BestLags, fastF.BestLags);
        AssertVectorClose(tapeF.BestLagCorrelations, fastF.BestLagCorrelations, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void SimulatedAnnealingFS_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(64, 14, 7631);
        var fast = new SimulatedAnnealingFS<double>(nFeaturesToSelect: 5, nIterations: 100, randomState: 42);
        var outFast = fast.FitTransform(x, y);

        SimulatedAnnealingFS<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new SimulatedAnnealingFS<double>(nFeaturesToSelect: 5, nIterations: 100, randomState: 42);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertArrayClose(tape.FeatureScores, fast.FeatureScores, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(48, 10, 7632);
        var fastF = new SimulatedAnnealingFS<float>(nFeaturesToSelect: 4, nIterations: 80, randomState: 42);
        var outFastF = fastF.FitTransform(xf, yf);

        SimulatedAnnealingFS<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new SimulatedAnnealingFS<float>(nFeaturesToSelect: 4, nIterations: 80, randomState: 42);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertArrayClose(tapeF.FeatureScores, fastF.FeatureScores, 1e-4);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void UCB1Selector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(96, 16, 7641);
        var fast = new UCB1Selector<double>(nFeaturesToSelect: 6, nIterations: 100, randomState: 42);
        var outFast = fast.FitTransform(x, y);

        UCB1Selector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new UCB1Selector<double>(nFeaturesToSelect: 6, nIterations: 100, randomState: 42);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        Assert.Equal(tape.PullCounts, fast.PullCounts);
        AssertArrayClose(tape.EstimatedRewards, fast.EstimatedRewards, 1e-10);
        AssertArrayClose(tape.UCBScores, fast.UCBScores, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(72, 12, 7642);
        var fastF = new UCB1Selector<float>(nFeaturesToSelect: 5, nIterations: 80, randomState: 42);
        var outFastF = fastF.FitTransform(xf, yf);

        UCB1Selector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new UCB1Selector<float>(nFeaturesToSelect: 5, nIterations: 80, randomState: 42);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        Assert.Equal(tapeF.PullCounts, fastF.PullCounts);
        AssertArrayClose(tapeF.EstimatedRewards, fastF.EstimatedRewards, 1e-5);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void PointBiserialSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateBinaryDataDouble(96, 16, 7651);
        var fast = new PointBiserialSelector<double>(nFeaturesToSelect: 6);
        var outFast = fast.FitTransform(x, y);

        PointBiserialSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new PointBiserialSelector<double>(nFeaturesToSelect: 6);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.CorrelationScores, fast.CorrelationScores, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateBinaryDataFloat(72, 12, 7652);
        var fastF = new PointBiserialSelector<float>(nFeaturesToSelect: 5);
        var outFastF = fastF.FitTransform(xf, yf);

        PointBiserialSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new PointBiserialSelector<float>(nFeaturesToSelect: 5);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.CorrelationScores, fastF.CorrelationScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void Wave76_Benchmarks_Report()
    {
        var (xReg, yReg) = CreateRegressionDataDouble(128, 32, 7661);
        var (mBoot, bBoot) = Measure(() =>
        {
            var sel = new BootstrapFS<double>(nFeaturesToSelect: 8, nBootstrapSamples: 50, randomState: 42);
            _ = sel.FitTransform(xReg, yReg);
        });
        _output.WriteLine($"WAVE76_BENCH|StabilityBootstrapFS.FitTransform|{mBoot:F4}|{bBoot}");

        var (xBin, yBin) = CreateBinaryDataDouble(512, 64, 7662);
        var (mBim, bBim) = Measure(() =>
        {
            var sel = new BimodalitySelector<double>(nFeaturesToSelect: 12);
            _ = sel.FitTransform(xBin);
        });
        _output.WriteLine($"WAVE76_BENCH|MomentBimodalitySelector.FitTransform|{mBim:F4}|{bBim}");

        var (mLag, bLag) = Measure(() =>
        {
            var sel = new LagFeatureSelector<double>(nFeaturesToSelect: 12, maxLag: 10);
            _ = sel.FitTransform(xBin, yBin);
        });
        _output.WriteLine($"WAVE76_BENCH|TimeSeriesLagFeatureSelector.FitTransform|{mLag:F4}|{bLag}");

        var (mSa, bSa) = Measure(() =>
        {
            var sel = new SimulatedAnnealingFS<double>(nFeaturesToSelect: 8, nIterations: 250, randomState: 42);
            _ = sel.FitTransform(xReg, yReg);
        });
        _output.WriteLine($"WAVE76_BENCH|WrapperSimulatedAnnealingFS.FitTransform|{mSa:F4}|{bSa}");

        var (mUcb, bUcb) = Measure(() =>
        {
            var sel = new UCB1Selector<double>(nFeaturesToSelect: 12, nIterations: 200, randomState: 42);
            _ = sel.FitTransform(xBin, yBin);
        });
        _output.WriteLine($"WAVE76_BENCH|BanditUCB1Selector.FitTransform|{mUcb:F4}|{bUcb}");

        var (mPb, bPb) = Measure(() =>
        {
            var sel = new PointBiserialSelector<double>(nFeaturesToSelect: 12);
            _ = sel.FitTransform(xBin, yBin);
        });
        _output.WriteLine($"WAVE76_BENCH|StatisticalPointBiserial.FitTransform|{mPb:F4}|{bPb}");

        Assert.True(mBoot > 0 && mBim > 0 && mLag > 0 && mSa > 0 && mUcb > 0 && mPb > 0);
    }
}

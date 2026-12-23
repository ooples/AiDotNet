using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.GameTheory;
using AiDotNet.Preprocessing.FeatureSelection.Regression;
using AiDotNet.Preprocessing.FeatureSelection.Stability;
using AiDotNet.Preprocessing.FeatureSelection.Unsupervised;
using AiDotNet.Preprocessing.FeatureSelection.Wrapper;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave74HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave74HotpathTests(ITestOutputHelper output)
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
            y[i] = 2.5 * x[i, 0] - 1.8 * x[i, 1] + 1.1 * x[i, 2] + 0.15 * (rng.NextDouble() - 0.5);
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

    private static Matrix<double> CreateCorrelatedDataDouble(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
            {
                if (j > 0 && j % 4 == 0)
                    x[i, j] = 1.4 * x[i, j - 1] + 0.08 * (rng.NextDouble() - 0.5);
                else
                    x[i, j] = (1.0 + (j % 5) * 0.25) * (rng.NextDouble() * 2.0 - 1.0);
            }
        }

        return x;
    }

    private static Matrix<float> CreateCorrelatedDataFloat(int n, int p, int seed)
    {
        var xd = CreateCorrelatedDataDouble(n, p, seed);
        var x = new Matrix<float>(n, p);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < p; j++)
                x[i, j] = (float)xd[i, j];
        return x;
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

    private static void AssertMatrixClose(Matrix<double>? a, Matrix<double>? b, double tol)
    {
        Assert.NotNull(a);
        Assert.NotNull(b);
        if (a is null || b is null) return;
        Assert.Equal(a.Rows, b.Rows);
        Assert.Equal(a.Columns, b.Columns);
        for (int i = 0; i < a.Rows; i++)
            for (int j = 0; j < a.Columns; j++)
                Assert.True(Math.Abs(a[i, j] - b[i, j]) <= tol, $"({i},{j}): expected {a[i, j]}, actual {b[i, j]}");
    }

    private static void AssertMatrixClose(Matrix<float>? a, Matrix<float>? b, float tol)
    {
        Assert.NotNull(a);
        Assert.NotNull(b);
        if (a is null || b is null) return;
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
    public void MinimalRedundancy_Parity_And_TapeFallback()
    {
        var x = CreateCorrelatedDataDouble(96, 16, 7401);
        var fast = new MinimalRedundancy<double>(nFeaturesToSelect: 6, correlationThreshold: 0.85);
        var outFast = fast.FitTransform(x);

        MinimalRedundancy<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new MinimalRedundancy<double>(nFeaturesToSelect: 6, correlationThreshold: 0.85);
            outTape = tape.FitTransform(x);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertMatrixClose(tape.CorrelationMatrix, fast.CorrelationMatrix, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var xf = CreateCorrelatedDataFloat(72, 12, 7402);
        var fastF = new MinimalRedundancy<float>(nFeaturesToSelect: 5, correlationThreshold: 0.85);
        var outFastF = fastF.FitTransform(xf);

        MinimalRedundancy<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new MinimalRedundancy<float>(nFeaturesToSelect: 5, correlationThreshold: 0.85);
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeF.CorrelationMatrix, fastF.CorrelationMatrix, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void BanzhafFeatureSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(96, 16, 7411);
        var fast = new BanzhafFeatureSelector<double>(nFeaturesToSelect: 6, nSamples: 80, threshold: 0.2, randomState: 42);
        var outFast = fast.FitTransform(x, y);

        BanzhafFeatureSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new BanzhafFeatureSelector<double>(nFeaturesToSelect: 6, nSamples: 80, threshold: 0.2, randomState: 42);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.BanzhafIndices, fast.BanzhafIndices, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(72, 12, 7412);
        var fastF = new BanzhafFeatureSelector<float>(nFeaturesToSelect: 5, nSamples: 60, threshold: 0.2, randomState: 42);
        var outFastF = fastF.FitTransform(xf, yf);

        BanzhafFeatureSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new BanzhafFeatureSelector<float>(nFeaturesToSelect: 5, nSamples: 60, threshold: 0.2, randomState: 42);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.BanzhafIndices, fastF.BanzhafIndices, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void FireflyFS_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(64, 14, 7421);
        var fast = new FireflyFS<double>(nFeaturesToSelect: 5, populationSize: 10, maxIterations: 8, randomState: 42);
        var outFast = fast.FitTransform(x, y);

        FireflyFS<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new FireflyFS<double>(nFeaturesToSelect: 5, populationSize: 10, maxIterations: 8, randomState: 42);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.FeatureImportances, fast.FeatureImportances, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(48, 10, 7422);
        var fastF = new FireflyFS<float>(nFeaturesToSelect: 4, populationSize: 8, maxIterations: 6, randomState: 42);
        var outFastF = fastF.FitTransform(xf, yf);

        FireflyFS<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new FireflyFS<float>(nFeaturesToSelect: 4, populationSize: 8, maxIterations: 6, randomState: 42);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.FeatureImportances, fastF.FeatureImportances, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void VarianceInflationSelector_Parity_And_TapeFallback()
    {
        var x = CreateCorrelatedDataDouble(96, 16, 7431);
        var fast = new VarianceInflationSelector<double>(vifThreshold: 5.0);
        var outFast = fast.FitTransform(x);

        VarianceInflationSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new VarianceInflationSelector<double>(vifThreshold: 5.0);
            outTape = tape.FitTransform(x);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.VIFScores, fast.VIFScores, 1e-7);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var xf = CreateCorrelatedDataFloat(72, 12, 7432);
        var fastF = new VarianceInflationSelector<float>(vifThreshold: 5.0);
        var outFastF = fastF.FitTransform(xf);

        VarianceInflationSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new VarianceInflationSelector<float>(vifThreshold: 5.0);
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        Assert.NotNull(tapeF.VIFScores);
        Assert.NotNull(fastF.VIFScores);
        if (tapeF.VIFScores is not null && fastF.VIFScores is not null)
        {
            Assert.Equal(tapeF.VIFScores.Length, fastF.VIFScores.Length);
            for (int i = 0; i < tapeF.VIFScores.Length; i++)
            {
                float tol = 1e-2f + 5e-3f * Math.Abs(tapeF.VIFScores[i]);
                Assert.True(Math.Abs(tapeF.VIFScores[i] - fastF.VIFScores[i]) <= tol,
                    $"Index {i}: expected {tapeF.VIFScores[i]}, actual {fastF.VIFScores[i]}");
            }
        }
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void LARSSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(96, 16, 7441);
        var fast = new LARSSelector<double>(nFeaturesToSelect: 6);
        var outFast = fast.FitTransform(x, y);

        LARSSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new LARSSelector<double>(nFeaturesToSelect: 6);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.FeatureRanks, fast.FeatureRanks, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(72, 12, 7442);
        var fastF = new LARSSelector<float>(nFeaturesToSelect: 5);
        var outFastF = fastF.FitTransform(xf, yf);

        LARSSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new LARSSelector<float>(nFeaturesToSelect: 5);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.FeatureRanks, fastF.FeatureRanks, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void RandomizedLassoSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(64, 12, 7451);
        var fast = new RandomizedLassoSelector<double>(nFeaturesToSelect: 5, nIterations: 12, alpha: 0.1, randomState: 42);
        var outFast = fast.FitTransform(x, y);

        RandomizedLassoSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new RandomizedLassoSelector<double>(nFeaturesToSelect: 5, nIterations: 12, alpha: 0.1, randomState: 42);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.SelectionProbabilities, fast.SelectionProbabilities, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(48, 10, 7452);
        var fastF = new RandomizedLassoSelector<float>(nFeaturesToSelect: 4, nIterations: 10, alpha: 0.1, randomState: 42);
        var outFastF = fastF.FitTransform(xf, yf);

        RandomizedLassoSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new RandomizedLassoSelector<float>(nFeaturesToSelect: 4, nIterations: 10, alpha: 0.1, randomState: 42);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.SelectionProbabilities, fastF.SelectionProbabilities, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void Wave74_Benchmarks_Report()
    {
        var xCorr = CreateCorrelatedDataDouble(256, 32, 7461);
        var (mMinRed, bMinRed) = Measure(() =>
        {
            var sel = new MinimalRedundancy<double>(nFeaturesToSelect: 10, correlationThreshold: 0.85);
            _ = sel.FitTransform(xCorr);
        });
        _output.WriteLine($"WAVE74_BENCH|UnsupervisedMinimalRedundancy.FitTransform|{mMinRed:F4}|{bMinRed}");

        var (xReg, yReg) = CreateRegressionDataDouble(128, 32, 7462);
        var (mBanz, bBanz) = Measure(() =>
        {
            var sel = new BanzhafFeatureSelector<double>(nFeaturesToSelect: 8, nSamples: 150, threshold: 0.2, randomState: 42);
            _ = sel.FitTransform(xReg, yReg);
        });
        _output.WriteLine($"WAVE74_BENCH|GameTheoryBanzhaf.FitTransform|{mBanz:F4}|{bBanz}");

        var (mFire, bFire) = Measure(() =>
        {
            var sel = new FireflyFS<double>(nFeaturesToSelect: 8, populationSize: 12, maxIterations: 10, randomState: 42);
            _ = sel.FitTransform(xReg, yReg);
        });
        _output.WriteLine($"WAVE74_BENCH|WrapperFireflyFS.FitTransform|{mFire:F4}|{bFire}");

        var (mVif, bVif) = Measure(() =>
        {
            var sel = new VarianceInflationSelector<double>(vifThreshold: 5.0);
            _ = sel.FitTransform(xCorr);
        });
        _output.WriteLine($"WAVE74_BENCH|UnsupervisedVIF.FitTransform|{mVif:F4}|{bVif}");

        var (mLars, bLars) = Measure(() =>
        {
            var sel = new LARSSelector<double>(nFeaturesToSelect: 10);
            _ = sel.FitTransform(xReg, yReg);
        });
        _output.WriteLine($"WAVE74_BENCH|RegressionLARS.FitTransform|{mLars:F4}|{bLars}");

        var (xSmall, ySmall) = CreateRegressionDataDouble(80, 16, 7463);
        var (mRLasso, bRLasso) = Measure(() =>
        {
            var sel = new RandomizedLassoSelector<double>(nFeaturesToSelect: 6, nIterations: 15, alpha: 0.1, randomState: 42);
            _ = sel.FitTransform(xSmall, ySmall);
        });
        _output.WriteLine($"WAVE74_BENCH|StabilityRandomizedLasso.FitTransform|{mRLasso:F4}|{bRLasso}");

        Assert.True(mMinRed > 0 && mBanz > 0 && mFire > 0 && mVif > 0 && mLars > 0 && mRLasso > 0);
    }
}

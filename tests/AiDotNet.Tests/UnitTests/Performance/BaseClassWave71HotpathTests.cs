using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Fuzzy;
using AiDotNet.Preprocessing.FeatureSelection.Genetic;
using AiDotNet.Preprocessing.FeatureSelection.Sparse;
using AiDotNet.Preprocessing.FeatureSelection.Statistical;
using AiDotNet.Preprocessing.FeatureSelection.Streaming;
using AiDotNet.Preprocessing.FeatureSelection.TimeSeries;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave71HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave71HotpathTests(ITestOutputHelper output)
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
            {
                x[i, j] = rng.NextDouble() * 4.0 - 2.0;
            }

            y[i] = 2.0 * x[i, 0] - 1.5 * x[i, 1] + 0.8 * x[i, 2] + 0.2 * (rng.NextDouble() - 0.5);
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
            {
                x[i, j] = (float)xd[i, j];
            }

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
                double shift = j < 4 ? cls * 1.5 * (j % 2 == 0 ? 1.0 : -1.0) : 0.0;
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
            {
                x[i, j] = (float)xd[i, j];
            }

            y[i] = (float)yd[i];
        }

        return (x, y);
    }

    private static (Matrix<double> X, Vector<double> Y) CreateTimeSeriesDataDouble(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
            {
                x[i, j] = rng.NextDouble() * 2.0 - 1.0;
            }
        }

        y[0] = rng.NextDouble();
        y[1] = 0.5 * y[0] + rng.NextDouble() * 0.2;
        for (int i = 2; i < n; i++)
        {
            y[i] = 0.4 * y[i - 1] + 0.9 * x[i - 1, 0] - 0.7 * x[i - 2, 1] + 0.1 * (rng.NextDouble() - 0.5);
        }

        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> Y) CreateTimeSeriesDataFloat(int n, int p, int seed)
    {
        var (xd, yd) = CreateTimeSeriesDataDouble(n, p, seed);
        var x = new Matrix<float>(n, p);
        var y = new Vector<float>(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
            {
                x[i, j] = (float)xd[i, j];
            }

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
        {
            Assert.True(Math.Abs(a[i] - b[i]) <= tol, $"Index {i}: expected {a[i]}, actual {b[i]} (diff={Math.Abs(a[i] - b[i])})");
        }
    }

    private static void AssertVectorClose(Vector<float>? a, Vector<float>? b, float tol)
    {
        Assert.NotNull(a);
        Assert.NotNull(b);
        if (a is null || b is null) return;
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
        {
            Assert.True(Math.Abs(a[i] - b[i]) <= tol, $"Index {i}: expected {a[i]}, actual {b[i]} (diff={Math.Abs(a[i] - b[i])})");
        }
    }

    private static void AssertMatrixClose(Matrix<double> a, Matrix<double> b, double tol)
    {
        Assert.Equal(a.Rows, b.Rows);
        Assert.Equal(a.Columns, b.Columns);
        for (int i = 0; i < a.Rows; i++)
        {
            for (int j = 0; j < a.Columns; j++)
            {
                Assert.True(Math.Abs(a[i, j] - b[i, j]) <= tol, $"({i},{j}): expected {a[i, j]}, actual {b[i, j]}");
            }
        }
    }

    private static void AssertMatrixClose(Matrix<float> a, Matrix<float> b, float tol)
    {
        Assert.Equal(a.Rows, b.Rows);
        Assert.Equal(a.Columns, b.Columns);
        for (int i = 0; i < a.Rows; i++)
        {
            for (int j = 0; j < a.Columns; j++)
            {
                Assert.True(Math.Abs(a[i, j] - b[i, j]) <= tol, $"({i},{j}): expected {a[i, j]}, actual {b[i, j]}");
            }
        }
    }

    private (double MedianMs, long MedianBytes) Measure(Action action, int warmups = 2, int iters = 7)
    {
        for (int w = 0; w < warmups; w++)
        {
            action();
        }

        var times = new double[iters];
        var bytes = new long[iters];
        double ticksToMs = 1000.0 / Stopwatch.Frequency;
        for (int i = 0; i < iters; i++)
        {
#if NETCOREAPP3_0_OR_GREATER
            long b0 = GC.GetAllocatedBytesForCurrentThread();
#else
            long b0 = 0L;
#endif
            long t0 = Stopwatch.GetTimestamp();
            action();
            long t1 = Stopwatch.GetTimestamp();
#if NETCOREAPP3_0_OR_GREATER
            long b1 = GC.GetAllocatedBytesForCurrentThread();
#else
            long b1 = 0L;
#endif
            times[i] = (t1 - t0) * ticksToMs;
            bytes[i] = b1 - b0;
        }

        Array.Sort(times);
        Array.Sort(bytes);
        return (times[iters / 2], bytes[iters / 2]);
    }

    [Fact]
    public void OnlineFeatureSelector_Parity_And_TapeFallback()
    {
        var (x1, y1) = CreateRegressionDataDouble(64, 16, 7101);
        var (x2, y2) = CreateRegressionDataDouble(32, 16, 7102);

        var fast = new OnlineFeatureSelector<double>(nFeaturesToSelect: 6, learningRate: 0.1);
        fast.Fit(x1, y1);
        fast.PartialFit(x2, y2);
        var outFast = fast.Transform(x2);

        OnlineFeatureSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new OnlineFeatureSelector<double>(nFeaturesToSelect: 6, learningRate: 0.1);
            tape.Fit(x1, y1);
            tape.PartialFit(x2, y2);
            outTape = tape.Transform(x2);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.RunningScores, fast.RunningScores, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf1, yf1) = CreateRegressionDataFloat(48, 12, 7103);
        var (xf2, yf2) = CreateRegressionDataFloat(24, 12, 7104);
        var fastF = new OnlineFeatureSelector<float>(nFeaturesToSelect: 5, learningRate: 0.1);
        fastF.Fit(xf1, yf1);
        fastF.PartialFit(xf2, yf2);
        var outFastF = fastF.Transform(xf2);

        OnlineFeatureSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new OnlineFeatureSelector<float>(nFeaturesToSelect: 5, learningRate: 0.1);
            tapeF.Fit(xf1, yf1);
            tapeF.PartialFit(xf2, yf2);
            outTapeF = tapeF.Transform(xf2);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.RunningScores, fastF.RunningScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void FusedLasso_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(64, 14, 7111);
        var fast = new FusedLasso<double>(nFeaturesToSelect: 5, alpha: 0.5, fusedPenalty: 0.3, maxIterations: 60, tolerance: 1e-5);
        var outFast = fast.FitTransform(x, y);

        FusedLasso<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new FusedLasso<double>(nFeaturesToSelect: 5, alpha: 0.5, fusedPenalty: 0.3, maxIterations: 60, tolerance: 1e-5);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.Coefficients, fast.Coefficients, 1e-8);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(48, 10, 7112);
        var fastF = new FusedLasso<float>(nFeaturesToSelect: 4, alpha: 0.5, fusedPenalty: 0.3, maxIterations: 50, tolerance: 1e-4);
        var outFastF = fastF.FitTransform(xf, yf);

        FusedLasso<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new FusedLasso<float>(nFeaturesToSelect: 4, alpha: 0.5, fusedPenalty: 0.3, maxIterations: 50, tolerance: 1e-4);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.Coefficients, fastF.Coefficients, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void DistanceCorrelationSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(48, 12, 7121);
        var fast = new DistanceCorrelationSelector<double>(nFeaturesToSelect: 5);
        var outFast = fast.FitTransform(x, y);

        DistanceCorrelationSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new DistanceCorrelationSelector<double>(nFeaturesToSelect: 5);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.DistanceCorrelations, fast.DistanceCorrelations, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(40, 10, 7122);
        var fastF = new DistanceCorrelationSelector<float>(nFeaturesToSelect: 4);
        var outFastF = fastF.FitTransform(xf, yf);

        DistanceCorrelationSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new DistanceCorrelationSelector<float>(nFeaturesToSelect: 4);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.DistanceCorrelations, fastF.DistanceCorrelations, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void GrangerCausalitySelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateTimeSeriesDataDouble(64, 12, 7131);
        var fast = new GrangerCausalitySelector<double>(nFeaturesToSelect: 5, maxLag: 3);
        var outFast = fast.FitTransform(x, y);

        GrangerCausalitySelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new GrangerCausalitySelector<double>(nFeaturesToSelect: 5, maxLag: 3);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.GrangerFScores, fast.GrangerFScores, 1e-7);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateTimeSeriesDataFloat(56, 10, 7132);
        var fastF = new GrangerCausalitySelector<float>(nFeaturesToSelect: 4, maxLag: 3);
        var outFastF = fastF.FitTransform(xf, yf);

        GrangerCausalitySelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new GrangerCausalitySelector<float>(nFeaturesToSelect: 4, maxLag: 3);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.GrangerFScores, fastF.GrangerFScores, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void FuzzyRoughSetSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateClassificationDataDouble(40, 10, 3, 7141);
        var fast = new FuzzyRoughSetSelector<double>(maxFeatures: 5, sigma: 0.25);
        var outFast = fast.FitTransform(x, y);

        FuzzyRoughSetSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new FuzzyRoughSetSelector<double>(maxFeatures: 5, sigma: 0.25);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.FuzzyDependencies, fast.FuzzyDependencies, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateClassificationDataFloat(32, 8, 3, 7142);
        var fastF = new FuzzyRoughSetSelector<float>(maxFeatures: 4, sigma: 0.25);
        var outFastF = fastF.FitTransform(xf, yf);

        FuzzyRoughSetSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new FuzzyRoughSetSelector<float>(maxFeatures: 4, sigma: 0.25);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.FuzzyDependencies, fastF.FuzzyDependencies, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void DifferentialEvolutionSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(64, 14, 7151);
        var fast = new DifferentialEvolutionSelector<double>(nFeaturesToSelect: 5, populationSize: 16, nGenerations: 12, randomState: 42);
        var outFast = fast.FitTransform(x, y);

        DifferentialEvolutionSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new DifferentialEvolutionSelector<double>(nFeaturesToSelect: 5, populationSize: 16, nGenerations: 12, randomState: 42);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.FeatureImportances, fast.FeatureImportances, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(48, 12, 7152);
        var fastF = new DifferentialEvolutionSelector<float>(nFeaturesToSelect: 4, populationSize: 14, nGenerations: 10, randomState: 42);
        var outFastF = fastF.FitTransform(xf, yf);

        DifferentialEvolutionSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new DifferentialEvolutionSelector<float>(nFeaturesToSelect: 4, populationSize: 14, nGenerations: 10, randomState: 42);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.FeatureImportances, fastF.FeatureImportances, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void Wave71_Benchmarks_Report()
    {
        var (xOnline, yOnline) = CreateRegressionDataDouble(256, 48, 7161);
        var (mOnline, bOnline) = Measure(() =>
        {
            var sel = new OnlineFeatureSelector<double>(nFeaturesToSelect: 10, learningRate: 0.1);
            _ = sel.FitTransform(xOnline, yOnline);
        });
        _output.WriteLine($"WAVE71_BENCH|StreamingOnlineFeatureSelector.FitTransform|{mOnline:F4}|{bOnline}");

        var (xFused, yFused) = CreateRegressionDataDouble(128, 24, 7162);
        var (mFused, bFused) = Measure(() =>
        {
            var sel = new FusedLasso<double>(nFeaturesToSelect: 8, alpha: 0.5, fusedPenalty: 0.3, maxIterations: 80, tolerance: 1e-5);
            _ = sel.FitTransform(xFused, yFused);
        });
        _output.WriteLine($"WAVE71_BENCH|SparseFusedLasso.FitTransform|{mFused:F4}|{bFused}");

        var (xDcor, yDcor) = CreateRegressionDataDouble(96, 24, 7163);
        var (mDcor, bDcor) = Measure(() =>
        {
            var sel = new DistanceCorrelationSelector<double>(nFeaturesToSelect: 8);
            _ = sel.FitTransform(xDcor, yDcor);
        });
        _output.WriteLine($"WAVE71_BENCH|StatisticalDistanceCorrelation.FitTransform|{mDcor:F4}|{bDcor}");

        var (xGranger, yGranger) = CreateTimeSeriesDataDouble(96, 20, 7164);
        var (mGranger, bGranger) = Measure(() =>
        {
            var sel = new GrangerCausalitySelector<double>(nFeaturesToSelect: 8, maxLag: 3);
            _ = sel.FitTransform(xGranger, yGranger);
        });
        _output.WriteLine($"WAVE71_BENCH|TimeSeriesGrangerCausality.FitTransform|{mGranger:F4}|{bGranger}");

        var (xFuzzy, yFuzzy) = CreateClassificationDataDouble(64, 16, 3, 7165);
        var (mFuzzy, bFuzzy) = Measure(() =>
        {
            var sel = new FuzzyRoughSetSelector<double>(maxFeatures: 6, sigma: 0.25);
            _ = sel.FitTransform(xFuzzy, yFuzzy);
        });
        _output.WriteLine($"WAVE71_BENCH|FuzzyRoughSetSelector.FitTransform|{mFuzzy:F4}|{bFuzzy}");

        var (xDe, yDe) = CreateRegressionDataDouble(128, 24, 7166);
        var (mDe, bDe) = Measure(() =>
        {
            var sel = new DifferentialEvolutionSelector<double>(nFeaturesToSelect: 8, populationSize: 24, nGenerations: 25, randomState: 42);
            _ = sel.FitTransform(xDe, yDe);
        });
        _output.WriteLine($"WAVE71_BENCH|GeneticDifferentialEvolution.FitTransform|{mDe:F4}|{bDe}");

        Assert.True(mOnline > 0 && mFused > 0 && mDcor > 0 && mGranger > 0 && mFuzzy > 0 && mDe > 0);
    }
}

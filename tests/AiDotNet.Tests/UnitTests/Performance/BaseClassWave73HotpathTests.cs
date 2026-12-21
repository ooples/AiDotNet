using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Supervised;
using AiDotNet.Preprocessing.FeatureSelection.Text;
using AiDotNet.Preprocessing.FeatureSelection.TimeSeries;
using AiDotNet.Preprocessing.FeatureSelection.Unsupervised;
using AiDotNet.Preprocessing.FeatureSelection.Wavelet;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;
using SupTTestDouble = AiDotNet.Preprocessing.FeatureSelection.Supervised.TTestSelector<double>;
using SupTTestFloat = AiDotNet.Preprocessing.FeatureSelection.Supervised.TTestSelector<float>;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave73HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave73HotpathTests(ITestOutputHelper output)
    {
        _output = output;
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

    private static Matrix<double> CreateTextDataDouble(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
            {
                double prob = j < 8 ? 0.25 : (j < 20 ? 0.55 : 0.08);
                x[i, j] = rng.NextDouble() < prob ? rng.Next(1, 6) : 0.0;
            }
        }

        return x;
    }

    private static Matrix<float> CreateTextDataFloat(int n, int p, int seed)
    {
        var xd = CreateTextDataDouble(n, p, seed);
        var x = new Matrix<float>(n, p);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < p; j++)
                x[i, j] = (float)xd[i, j];
        return x;
    }

    private static Matrix<double> CreateTrendDataDouble(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
            {
                double slope = j < 6 ? (j % 2 == 0 ? 0.05 : -0.04) * (j + 1) : 0.0;
                x[i, j] = slope * i + rng.NextDouble() * 2.0 - 1.0;
            }
        }

        return x;
    }

    private static Matrix<float> CreateTrendDataFloat(int n, int p, int seed)
    {
        var xd = CreateTrendDataDouble(n, p, seed);
        var x = new Matrix<float>(n, p);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < p; j++)
                x[i, j] = (float)xd[i, j];
        return x;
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
                    x[i, j] = 1.5 * x[i, j - 1] + 0.05 * (rng.NextDouble() - 0.5);
                else
                    x[i, j] = (1.0 + (j % 5) * 0.2) * (rng.NextDouble() * 2.0 - 1.0);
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
    public void SupervisedTTestSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateBinaryDataDouble(96, 16, 7301);
        foreach (bool eqVar in new[] { false, true })
        {
            var fast = new SupTTestDouble(nFeaturesToSelect: 6, equalVariance: eqVar);
            var outFast = fast.FitTransform(x, y);

            SupTTestDouble tape;
            Matrix<double> outTape;
            using (new GradientTape<double>())
            {
                tape = new SupTTestDouble(nFeaturesToSelect: 6, equalVariance: eqVar);
                outTape = tape.FitTransform(x, y);
            }

            Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
            AssertVectorClose(tape.TStatistics, fast.TStatistics, 1e-10);
            AssertMatrixClose(outTape, outFast, 1e-12);
        }

        var (xf, yf) = CreateBinaryDataFloat(72, 12, 7302);
        var fastF = new SupTTestFloat(nFeaturesToSelect: 5, equalVariance: false);
        var outFastF = fastF.FitTransform(xf, yf);

        SupTTestFloat tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new SupTTestFloat(nFeaturesToSelect: 5, equalVariance: false);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.TStatistics, fastF.TStatistics, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void TFIDFSelector_Parity_And_TapeFallback()
    {
        var x = CreateTextDataDouble(128, 24, 7311);
        var fast = new TFIDFSelector<double>(nFeaturesToSelect: 8, minDF: 0.05, maxDF: 0.90);
        var outFast = fast.FitTransform(x);

        TFIDFSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new TFIDFSelector<double>(nFeaturesToSelect: 8, minDF: 0.05, maxDF: 0.90);
            outTape = tape.FitTransform(x);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.IDFScores, fast.IDFScores, 1e-10);
        AssertVectorClose(tape.MaxTFIDF, fast.MaxTFIDF, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var xf = CreateTextDataFloat(96, 18, 7312);
        var fastF = new TFIDFSelector<float>(nFeaturesToSelect: 6, minDF: 0.05, maxDF: 0.90);
        var outFastF = fastF.FitTransform(xf);

        TFIDFSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new TFIDFSelector<float>(nFeaturesToSelect: 6, minDF: 0.05, maxDF: 0.90);
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.IDFScores, fastF.IDFScores, 1e-4f);
        AssertVectorClose(tapeF.MaxTFIDF, fastF.MaxTFIDF, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void TrendFS_Parity_And_TapeFallback()
    {
        var x = CreateTrendDataDouble(96, 16, 7321);
        foreach (bool absTrend in new[] { true, false })
        {
            var fast = new TrendFS<double>(nFeaturesToSelect: 6, absoluteTrend: absTrend);
            var outFast = fast.FitTransform(x);

            TrendFS<double> tape;
            Matrix<double> outTape;
            using (new GradientTape<double>())
            {
                tape = new TrendFS<double>(nFeaturesToSelect: 6, absoluteTrend: absTrend);
                outTape = tape.FitTransform(x);
            }

            Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
            AssertVectorClose(tape.TrendScores, fast.TrendScores, 1e-10);
            AssertMatrixClose(outTape, outFast, 1e-12);
        }

        var xf = CreateTrendDataFloat(72, 12, 7322);
        var fastF = new TrendFS<float>(nFeaturesToSelect: 5, absoluteTrend: true);
        var outFastF = fastF.FitTransform(xf);

        TrendFS<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new TrendFS<float>(nFeaturesToSelect: 5, absoluteTrend: true);
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.TrendScores, fastF.TrendScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void WaveletCoefficientSelector_Parity_And_TapeFallback()
    {
        // Use odd length 95 to exercise symmetric odd-length extension too
        var (x, y) = CreateBinaryDataDouble(95, 16, 7331);
        var fast = new WaveletCoefficientSelector<double>(nFeaturesToSelect: 6, decompositionLevel: 3);
        var outFast = fast.FitTransform(x, y);

        WaveletCoefficientSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new WaveletCoefficientSelector<double>(nFeaturesToSelect: 6, decompositionLevel: 3);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.WaveletScores, fast.WaveletScores, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateBinaryDataFloat(71, 12, 7332);
        var fastF = new WaveletCoefficientSelector<float>(nFeaturesToSelect: 5, decompositionLevel: 3);
        var outFastF = fastF.FitTransform(xf, yf);

        WaveletCoefficientSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new WaveletCoefficientSelector<float>(nFeaturesToSelect: 5, decompositionLevel: 3);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.WaveletScores, fastF.WaveletScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void WilcoxonSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateBinaryDataDouble(96, 16, 7341);
        for (int i = 0; i < 10; i++) x[i, 0] = 0.25;

        var fast = new WilcoxonSelector<double>(nFeaturesToSelect: 6);
        var outFast = fast.FitTransform(x, y);

        WilcoxonSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new WilcoxonSelector<double>(nFeaturesToSelect: 6);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.TestStatistics, fast.TestStatistics, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateBinaryDataFloat(72, 12, 7342);
        var fastF = new WilcoxonSelector<float>(nFeaturesToSelect: 5);
        var outFastF = fastF.FitTransform(xf, yf);

        WilcoxonSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new WilcoxonSelector<float>(nFeaturesToSelect: 5);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.TestStatistics, fastF.TestStatistics, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void CorrelationFilter_Parity_And_TapeFallback()
    {
        var x = CreateCorrelatedDataDouble(96, 16, 7351);
        foreach (var strat in new[] { CorrelationFilter<double>.KeepStrategy.KeepHigherVariance, CorrelationFilter<double>.KeepStrategy.KeepFirst })
        {
            var fast = new CorrelationFilter<double>(threshold: 0.85, strategy: strat);
            var outFast = fast.FitTransform(x);

            CorrelationFilter<double> tape;
            Matrix<double> outTape;
            using (new GradientTape<double>())
            {
                tape = new CorrelationFilter<double>(threshold: 0.85, strategy: strat);
                outTape = tape.FitTransform(x);
            }

            Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
            AssertMatrixClose(tape.CorrelationMatrix, fast.CorrelationMatrix, 1e-10);
            AssertMatrixClose(outTape, outFast, 1e-12);
        }

        var xf = CreateCorrelatedDataFloat(72, 12, 7352);
        var fastF = new CorrelationFilter<float>(threshold: 0.85);
        var outFastF = fastF.FitTransform(xf);

        CorrelationFilter<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new CorrelationFilter<float>(threshold: 0.85);
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeF.CorrelationMatrix, fastF.CorrelationMatrix, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void Wave73_Benchmarks_Report()
    {
        var (xBin, yBin) = CreateBinaryDataDouble(512, 64, 7361);

        var (mTTest, bTTest) = Measure(() =>
        {
            var sel = new SupTTestDouble(nFeaturesToSelect: 12);
            _ = sel.FitTransform(xBin, yBin);
        });
        _output.WriteLine($"WAVE73_BENCH|SupervisedTTestSelector.FitTransform|{mTTest:F4}|{bTTest}");

        var xText = CreateTextDataDouble(512, 64, 7362);
        var (mTfidf, bTfidf) = Measure(() =>
        {
            var sel = new TFIDFSelector<double>(nFeaturesToSelect: 12, minDF: 0.05, maxDF: 0.90);
            _ = sel.FitTransform(xText);
        });
        _output.WriteLine($"WAVE73_BENCH|TextTFIDFSelector.FitTransform|{mTfidf:F4}|{bTfidf}");

        var xTrend = CreateTrendDataDouble(512, 64, 7363);
        var (mTrend, bTrend) = Measure(() =>
        {
            var sel = new TrendFS<double>(nFeaturesToSelect: 12);
            _ = sel.FitTransform(xTrend);
        });
        _output.WriteLine($"WAVE73_BENCH|TimeSeriesTrendFS.FitTransform|{mTrend:F4}|{bTrend}");

        var (mWav, bWav) = Measure(() =>
        {
            var sel = new WaveletCoefficientSelector<double>(nFeaturesToSelect: 12, decompositionLevel: 3);
            _ = sel.FitTransform(xBin, yBin);
        });
        _output.WriteLine($"WAVE73_BENCH|WaveletCoefficientSelector.FitTransform|{mWav:F4}|{bWav}");

        var (mWilc, bWilc) = Measure(() =>
        {
            var sel = new WilcoxonSelector<double>(nFeaturesToSelect: 12);
            _ = sel.FitTransform(xBin, yBin);
        });
        _output.WriteLine($"WAVE73_BENCH|SupervisedWilcoxon.FitTransform|{mWilc:F4}|{bWilc}");

        var xCorr = CreateCorrelatedDataDouble(512, 64, 7364);
        var (mCorr, bCorr) = Measure(() =>
        {
            var sel = new CorrelationFilter<double>(threshold: 0.85);
            _ = sel.FitTransform(xCorr);
        });
        _output.WriteLine($"WAVE73_BENCH|UnsupervisedCorrelationFilter.FitTransform|{mCorr:F4}|{bCorr}");

        Assert.True(mTTest > 0 && mTfidf > 0 && mTrend > 0 && mWav > 0 && mWilc > 0 && mCorr > 0);
    }
}

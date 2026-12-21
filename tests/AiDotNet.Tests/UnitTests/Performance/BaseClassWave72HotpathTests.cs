using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Statistical;
using AiDotNet.Preprocessing.FeatureSelection.Supervised;
using AiDotNet.Preprocessing.FeatureSelection.Text;
using AiDotNet.Preprocessing.FeatureSelection.Unsupervised;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;
using StatTTestDouble = AiDotNet.Preprocessing.FeatureSelection.Statistical.TTestSelector<double>;
using StatTTestFloat = AiDotNet.Preprocessing.FeatureSelection.Statistical.TTestSelector<float>;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave72HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave72HotpathTests(ITestOutputHelper output)
    {
        _output = output;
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
                double shift = j < 5 ? cls * 1.4 * (j % 2 == 0 ? 1.0 : -1.0) : 0.0;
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

    private static (Matrix<double> X, Vector<double> Y) CreateTextDataDouble(int n, int p, int nClasses, int seed)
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
                double prob = (j % nClasses == cls && j < 12) ? 0.75 : 0.15;
                x[i, j] = rng.NextDouble() < prob ? rng.Next(1, 5) : 0.0;
            }
        }

        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> Y) CreateTextDataFloat(int n, int p, int nClasses, int seed)
    {
        var (xd, yd) = CreateTextDataDouble(n, p, nClasses, seed);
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
                Assert.True(Math.Abs(a[i, j] - b[i, j]) <= tol, $"({i},{j}): expected {a[i, j]}, actual {b[i, j]}");
        }
    }

    private static void AssertMatrixClose(Matrix<float> a, Matrix<float> b, float tol)
    {
        Assert.Equal(a.Rows, b.Rows);
        Assert.Equal(a.Columns, b.Columns);
        for (int i = 0; i < a.Rows; i++)
        {
            for (int j = 0; j < a.Columns; j++)
                Assert.True(Math.Abs(a[i, j] - b[i, j]) <= tol, $"({i},{j}): expected {a[i, j]}, actual {b[i, j]}");
        }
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
    public void StatisticalTTestSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateClassificationDataDouble(96, 16, 4, 7201);
        var fast = new StatTTestDouble(nFeaturesToSelect: 6);
        var outFast = fast.FitTransform(x, y);

        StatTTestDouble tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new StatTTestDouble(nFeaturesToSelect: 6);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.TStatistics, fast.TStatistics, 1e-10);
        AssertVectorClose(tape.PValues, fast.PValues, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateClassificationDataFloat(72, 12, 3, 7202);
        var fastF = new StatTTestFloat(nFeaturesToSelect: 5);
        var outFastF = fastF.FitTransform(xf, yf);

        StatTTestFloat tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new StatTTestFloat(nFeaturesToSelect: 5);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.TStatistics, fastF.TStatistics, 1e-4f);
        AssertVectorClose(tapeF.PValues, fastF.PValues, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void ChiSquareText_Parity_And_TapeFallback()
    {
        var (x, y) = CreateTextDataDouble(128, 24, 4, 7211);
        var fast = new ChiSquareText<double>(nFeaturesToSelect: 8, binarize: true);
        var outFast = fast.FitTransform(x, y);

        ChiSquareText<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new ChiSquareText<double>(nFeaturesToSelect: 8, binarize: true);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.ChiSquareScores, fast.ChiSquareScores, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateTextDataFloat(96, 18, 3, 7212);
        var fastF = new ChiSquareText<float>(nFeaturesToSelect: 6, binarize: false);
        var outFastF = fastF.FitTransform(xf, yf);

        ChiSquareText<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new ChiSquareText<float>(nFeaturesToSelect: 6, binarize: false);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.ChiSquareScores, fastF.ChiSquareScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void BhattacharyyaDistanceSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateClassificationDataDouble(96, 16, 4, 7221);
        var fast = new BhattacharyyaDistanceSelector<double>(nFeaturesToSelect: 6);
        var outFast = fast.FitTransform(x, y);

        BhattacharyyaDistanceSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new BhattacharyyaDistanceSelector<double>(nFeaturesToSelect: 6);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.DistanceScores, fast.DistanceScores, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateClassificationDataFloat(72, 12, 3, 7222);
        var fastF = new BhattacharyyaDistanceSelector<float>(nFeaturesToSelect: 5);
        var outFastF = fastF.FitTransform(xf, yf);

        BhattacharyyaDistanceSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new BhattacharyyaDistanceSelector<float>(nFeaturesToSelect: 5);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.DistanceScores, fastF.DistanceScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void MaximalInformation_Parity_And_TapeFallback()
    {
        var (x, _) = CreateClassificationDataDouble(128, 20, 4, 7231);
        var fast = new MaximalInformation<double>(nFeaturesToSelect: 8, nBins: 10);
        var outFast = fast.FitTransform(x);

        MaximalInformation<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new MaximalInformation<double>(nFeaturesToSelect: 8, nBins: 10);
            outTape = tape.FitTransform(x);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.Entropies, fast.Entropies, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, _) = CreateClassificationDataFloat(96, 14, 3, 7232);
        var fastF = new MaximalInformation<float>(nFeaturesToSelect: 5, nBins: 8);
        var outFastF = fastF.FitTransform(xf);

        MaximalInformation<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new MaximalInformation<float>(nFeaturesToSelect: 5, nBins: 8);
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.Entropies, fastF.Entropies, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void KruskalWallisSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateClassificationDataDouble(96, 16, 4, 7241);
        // Inject some exact ties
        for (int i = 0; i < 12; i++)
            x[i, 0] = 0.5;

        var fast = new KruskalWallisSelector<double>(nFeaturesToSelect: 6);
        var outFast = fast.FitTransform(x, y);

        KruskalWallisSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new KruskalWallisSelector<double>(nFeaturesToSelect: 6);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.HStatistics, fast.HStatistics, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateClassificationDataFloat(72, 12, 3, 7242);
        var fastF = new KruskalWallisSelector<float>(nFeaturesToSelect: 5);
        var outFastF = fastF.FitTransform(xf, yf);

        KruskalWallisSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new KruskalWallisSelector<float>(nFeaturesToSelect: 5);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.HStatistics, fastF.HStatistics, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void ANCOVASelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateClassificationDataDouble(96, 16, 4, 7251);
        var fast = new ANCOVASelector<double>(nFeaturesToSelect: 6, covariateIndex: 2);
        var outFast = fast.FitTransform(x, y);

        ANCOVASelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new ANCOVASelector<double>(nFeaturesToSelect: 6, covariateIndex: 2);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.AdjustedFStatistics, fast.AdjustedFStatistics, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateClassificationDataFloat(72, 12, 3, 7252);
        var fastF = new ANCOVASelector<float>(nFeaturesToSelect: 5, covariateIndex: 1);
        var outFastF = fastF.FitTransform(xf, yf);

        ANCOVASelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new ANCOVASelector<float>(nFeaturesToSelect: 5, covariateIndex: 1);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.AdjustedFStatistics, fastF.AdjustedFStatistics, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void Wave72_Benchmarks_Report()
    {
        var (xClass, yClass) = CreateClassificationDataDouble(512, 64, 5, 7261);

        var (mTTest, bTTest) = Measure(() =>
        {
            var sel = new StatTTestDouble(nFeaturesToSelect: 12);
            _ = sel.FitTransform(xClass, yClass);
        });
        _output.WriteLine($"WAVE72_BENCH|StatisticalTTestSelector.FitTransform|{mTTest:F4}|{bTTest}");

        var (xText, yText) = CreateTextDataDouble(512, 64, 5, 7262);
        var (mChi, bChi) = Measure(() =>
        {
            var sel = new ChiSquareText<double>(nFeaturesToSelect: 12, binarize: true);
            _ = sel.FitTransform(xText, yText);
        });
        _output.WriteLine($"WAVE72_BENCH|TextChiSquareText.FitTransform|{mChi:F4}|{bChi}");

        var (mBhatt, bBhatt) = Measure(() =>
        {
            var sel = new BhattacharyyaDistanceSelector<double>(nFeaturesToSelect: 12);
            _ = sel.FitTransform(xClass, yClass);
        });
        _output.WriteLine($"WAVE72_BENCH|SupervisedBhattacharyya.FitTransform|{mBhatt:F4}|{bBhatt}");

        var (mMi, bMi) = Measure(() =>
        {
            var sel = new MaximalInformation<double>(nFeaturesToSelect: 12, nBins: 10);
            _ = sel.FitTransform(xClass);
        });
        _output.WriteLine($"WAVE72_BENCH|UnsupervisedMaximalInfo.FitTransform|{mMi:F4}|{bMi}");

        var (mKw, bKw) = Measure(() =>
        {
            var sel = new KruskalWallisSelector<double>(nFeaturesToSelect: 12);
            _ = sel.FitTransform(xClass, yClass);
        });
        _output.WriteLine($"WAVE72_BENCH|SupervisedKruskalWallis.FitTransform|{mKw:F4}|{bKw}");

        var (mAncova, bAncova) = Measure(() =>
        {
            var sel = new ANCOVASelector<double>(nFeaturesToSelect: 12, covariateIndex: 0);
            _ = sel.FitTransform(xClass, yClass);
        });
        _output.WriteLine($"WAVE72_BENCH|StatisticalANCOVASelector.FitTransform|{mAncova:F4}|{bAncova}");

        Assert.True(mTTest > 0 && mChi > 0 && mBhatt > 0 && mMi > 0 && mKw > 0 && mAncova > 0);
    }
}

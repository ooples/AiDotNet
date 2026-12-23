using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Bioinformatics;
using AiDotNet.Preprocessing.FeatureSelection.Classification;
using AiDotNet.Preprocessing.FeatureSelection.Clustering;
using AiDotNet.Preprocessing.FeatureSelection.Complexity;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave78HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave78HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> Y) MakeClassificationDouble(int rows, int cols, int nClasses, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            int cls = i % nClasses;
            y[i] = cls;
            for (int j = 0; j < cols; j++)
            {
                double signal = (j < 6) ? (cls - (nClasses - 1) * 0.5) * (1.8 - 0.15 * j) : 0.0;
                x[i, j] = signal + (rng.NextDouble() * 2.0 - 1.0) * 0.7;
            }
        }
        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> Y) MakeClassificationFloat(int rows, int cols, int nClasses, int seed)
    {
        var (xd, yd) = MakeClassificationDouble(rows, cols, nClasses, seed);
        var xf = new Matrix<float>(rows, cols);
        var yf = new Vector<float>(rows);
        for (int i = 0; i < rows; i++)
        {
            yf[i] = (float)yd[i];
            for (int j = 0; j < cols; j++)
                xf[i, j] = (float)xd[i, j];
        }
        return (xf, yf);
    }

    private static Matrix<double> MakeTimeSeriesDouble(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        for (int j = 0; j < cols; j++)
        {
            double val = 0.0;
            for (int i = 0; i < rows; i++)
            {
                double noise = rng.NextDouble() * 2.0 - 1.0;
                if (j % 3 == 0)
                {
                    // Trending / persistent random walk
                    val += noise * 0.5 + 0.08 * (j + 1);
                    x[i, j] = val;
                }
                else if (j % 3 == 1)
                {
                    // Mean-reverting / anti-persistent
                    val = -0.6 * val + noise;
                    x[i, j] = val;
                }
                else
                {
                    // White noise
                    x[i, j] = noise;
                }
            }
        }
        return x;
    }

    private static Matrix<float> MakeTimeSeriesFloat(int rows, int cols, int seed)
    {
        var xd = MakeTimeSeriesDouble(rows, cols, seed);
        var xf = new Matrix<float>(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                xf[i, j] = (float)xd[i, j];
        return xf;
    }

    private static void AssertMatrixClose(Matrix<double> a, Matrix<double> b, double tol)
    {
        Assert.Equal(a.Rows, b.Rows);
        Assert.Equal(a.Columns, b.Columns);
        for (int i = 0; i < a.Rows; i++)
            for (int j = 0; j < a.Columns; j++)
                Assert.True(Math.Abs(a[i, j] - b[i, j]) <= tol, $"Mismatch at [{i},{j}]: {a[i, j]} vs {b[i, j]}");
    }

    private static void AssertMatrixClose(Matrix<float> a, Matrix<float> b, float tol)
    {
        Assert.Equal(a.Rows, b.Rows);
        Assert.Equal(a.Columns, b.Columns);
        for (int i = 0; i < a.Rows; i++)
            for (int j = 0; j < a.Columns; j++)
                Assert.True(Math.Abs(a[i, j] - b[i, j]) <= tol, $"Mismatch at [{i},{j}]: {a[i, j]} vs {b[i, j]}");
    }

    private static void AssertVectorClose(Vector<double>? a, Vector<double>? b, double tol)
    {
        Assert.NotNull(a);
        Assert.NotNull(b);
        if (a is null || b is null) return;
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
            Assert.True(Math.Abs(a[i] - b[i]) <= tol, $"Score mismatch at [{i}]: {a[i]} vs {b[i]}");
    }

    private static void AssertVectorClose(Vector<float>? a, Vector<float>? b, float tol)
    {
        Assert.NotNull(a);
        Assert.NotNull(b);
        if (a is null || b is null) return;
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
            Assert.True(Math.Abs(a[i] - b[i]) <= tol, $"Score mismatch at [{i}]: {a[i]} vs {b[i]}");
    }

    [Fact]
    public void MRMR_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeClassificationDouble(120, 16, 3, 7801);
        var fastD = new MRMR<double>(nFeaturesToSelect: 6, nBins: 8, method: MRMR<double>.MRMRMethod.MID);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new MRMR<double>(nFeaturesToSelect: 6, nBins: 8, method: MRMR<double>.MRMRMethod.MID);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.MRMRScores, fastD.MRMRScores, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        // MIQ mode + float parity
        var (xf, yf) = MakeClassificationFloat(120, 16, 3, 7802);
        var fastF = new MRMR<float>(nFeaturesToSelect: 6, nBins: 8, method: MRMR<float>.MRMRMethod.MIQ);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new MRMR<float>(nFeaturesToSelect: 6, nBins: 8, method: MRMR<float>.MRMRMethod.MIQ);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.MRMRScores, fastF.MRMRScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void SilhouetteBasedSelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeClassificationDouble(100, 14, 4, 7803);
        var fastD = new SilhouetteBasedSelector<double>(nFeaturesToSelect: 5);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new SilhouetteBasedSelector<double>(nFeaturesToSelect: 5);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.SilhouetteScores, fastD.SilhouetteScores, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeClassificationFloat(100, 14, 4, 7804);
        var fastF = new SilhouetteBasedSelector<float>(nFeaturesToSelect: 5);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new SilhouetteBasedSelector<float>(nFeaturesToSelect: 5);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.SilhouetteScores, fastF.SilhouetteScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void GiniImpuritySelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeClassificationDouble(120, 16, 4, 7805);
        var fastD = new GiniImpuritySelector<double>(nFeaturesToSelect: 6, nSplits: 12);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new GiniImpuritySelector<double>(nFeaturesToSelect: 6, nSplits: 12);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.GiniReductions, fastD.GiniReductions, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeClassificationFloat(120, 16, 4, 7806);
        var fastF = new GiniImpuritySelector<float>(nFeaturesToSelect: 6, nSplits: 12);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new GiniImpuritySelector<float>(nFeaturesToSelect: 6, nSplits: 12);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.GiniReductions, fastF.GiniReductions, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void NaiveBayesSelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeClassificationDouble(120, 16, 4, 7807);
        var fastD = new NaiveBayesSelector<double>(nFeaturesToSelect: 6);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new NaiveBayesSelector<double>(nFeaturesToSelect: 6);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.DiscriminativePower, fastD.DiscriminativePower, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeClassificationFloat(120, 16, 4, 7808);
        var fastF = new NaiveBayesSelector<float>(nFeaturesToSelect: 6);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new NaiveBayesSelector<float>(nFeaturesToSelect: 6);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.DiscriminativePower, fastF.DiscriminativePower, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void ClusterSeparabilitySelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, _) = MakeClassificationDouble(120, 14, 3, 7809);
        var fastD = new ClusterSeparabilitySelector<double>(nFeaturesToSelect: 5, nClusters: 3);
        var outFastD = fastD.FitTransform(xd);

        var tapeD = new ClusterSeparabilitySelector<double>(nFeaturesToSelect: 5, nClusters: 3);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.SeparabilityScores, fastD.SeparabilityScores, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, _) = MakeClassificationFloat(120, 14, 3, 7810);
        var fastF = new ClusterSeparabilitySelector<float>(nFeaturesToSelect: 5, nClusters: 3);
        var outFastF = fastF.FitTransform(xf);

        var tapeF = new ClusterSeparabilitySelector<float>(nFeaturesToSelect: 5, nClusters: 3);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.SeparabilityScores, fastF.SeparabilityScores, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void HurstExponentSelector_DirectCpuMatchesTapeFallback()
    {
        var xd = MakeTimeSeriesDouble(180, 14, 7811);
        var fastD = new HurstExponentSelector<double>(nFeaturesToSelect: 5, preferTrending: true);
        var outFastD = fastD.FitTransform(xd);

        var tapeD = new HurstExponentSelector<double>(nFeaturesToSelect: 5, preferTrending: true);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.HurstValues, fastD.HurstValues, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var xf = MakeTimeSeriesFloat(180, 14, 7812);
        var fastF = new HurstExponentSelector<float>(nFeaturesToSelect: 5, preferTrending: false);
        var outFastF = fastF.FitTransform(xf);

        var tapeF = new HurstExponentSelector<float>(nFeaturesToSelect: 5, preferTrending: false);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.HurstValues, fastF.HurstValues, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void Wave78_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var (xCls, yCls) = MakeClassificationDouble(300, 32, 4, 7899);
        var xTs = MakeTimeSeriesDouble(300, 32, 7898);

        RunBench("BioinformaticsMRMR.FitTransform", () =>
        {
            var s = new MRMR<double>(nFeaturesToSelect: 10, nBins: 10, method: MRMR<double>.MRMRMethod.MID);
            return s.FitTransform(xCls, yCls);
        });

        RunBench("ClusteringSilhouetteBased.FitTransform", () =>
        {
            var s = new SilhouetteBasedSelector<double>(nFeaturesToSelect: 10);
            return s.FitTransform(xCls, yCls);
        });

        RunBench("ClassificationGiniImpurity.FitTransform", () =>
        {
            var s = new GiniImpuritySelector<double>(nFeaturesToSelect: 10, nSplits: 10);
            return s.FitTransform(xCls, yCls);
        });

        RunBench("ClassificationNaiveBayes.FitTransform", () =>
        {
            var s = new NaiveBayesSelector<double>(nFeaturesToSelect: 10);
            return s.FitTransform(xCls, yCls);
        });

        RunBench("ClusteringSeparability.FitTransform", () =>
        {
            var s = new ClusterSeparabilitySelector<double>(nFeaturesToSelect: 10, nClusters: 4);
            return s.FitTransform(xCls);
        });

        RunBench("ComplexityHurstExponent.FitTransform", () =>
        {
            var s = new HurstExponentSelector<double>(nFeaturesToSelect: 10, preferTrending: true);
            return s.FitTransform(xTs);
        });
    }

    private void RunBench(string name, Func<object> action)
    {
        for (int w = 0; w < 2; w++)
            _ = action();

        const int runs = 7;
        var timesMs = new double[runs];
        var allocBytes = new long[runs];
        for (int r = 0; r < runs; r++)
        {
            long beforeAlloc = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            _ = action();
            long t1 = Stopwatch.GetTimestamp();
            long afterAlloc = AllocationMeter.GetAllocatedBytes();
            timesMs[r] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            allocBytes[r] = afterAlloc - beforeAlloc;
        }

        Array.Sort(timesMs);
        Array.Sort(allocBytes);
        _output.WriteLine($"BENCH|{name}|{timesMs[runs / 2]:F4}|{allocBytes[runs / 2]}");
    }
}

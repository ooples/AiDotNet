using System;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Bioinformatics;
using AiDotNet.Preprocessing.FeatureSelection.Filter;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Spectral;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave61HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave61HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> y) MakeBinaryData(int n, int p, int seed)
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
                if (j == 0) x[i, j] = 2.0 + cls * 3.5 + (rng.NextDouble() - 0.5) * 1.2;
                else if (j == 1) x[i, j] = 5.0 - cls * 3.0 + (rng.NextDouble() - 0.5) * 1.4;
                else if (j == 2) x[i, j] = 1.5 + cls * 2.2 + (rng.NextDouble() - 0.5) * 1.6;
                else if (j == 3) x[i, j] = 3.0 - cls * 1.8 + (rng.NextDouble() - 0.5) * 1.5;
                else x[i, j] = 1.0 + rng.NextDouble() * (1.0 + (j % 5) * 0.6);
            }
        }
        return (x, y);
    }

    private static Matrix<double> MakeClusterData(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        for (int i = 0; i < n; i++)
        {
            int c = i % 3;
            for (int j = 0; j < p; j++)
            {
                if (j == 0) x[i, j] = c * 3.0 + (rng.NextDouble() - 0.5) * 0.8;
                else if (j == 1) x[i, j] = ((c + 1) % 3) * 2.5 + (rng.NextDouble() - 0.5) * 0.9;
                else if (j == 2) x[i, j] = -c * 2.0 + (rng.NextDouble() - 0.5) * 1.0;
                else if (j % 4 == 0) x[i, j] = 0.05 * (rng.NextDouble() - 0.5);
                else x[i, j] = rng.NextDouble() * (1.0 + (j % 5)) - 0.5;
            }
        }
        return x;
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

    private static Matrix<float> ToFloatMatrix(Matrix<double> x)
    {
        var xf = new Matrix<float>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
            for (int j = 0; j < x.Columns; j++)
                xf[i, j] = (float)x[i, j];
        return xf;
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

    private static void AssertArrayClose(double[] expected, double[] actual, double tol)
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
    public void SpectralMCFS_FitTransform_Parity()
    {
        var x = MakeClusterData(80, 12, 101);
        var fast = new MCFS<double>(nFeaturesToSelect: 5, nClusters: 3, nNeighbors: 5, alpha: 0.1, randomState: 42);
        var fastOut = fast.FitTransform(x);

        var refSel = new MCFS<double>(nFeaturesToSelect: 5, nClusters: 3, nNeighbors: 5, alpha: 0.1, randomState: 42);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.MCFSScores);
        Assert.NotNull(fast.MCFSScores);
        AssertVectorClose(refSel.MCFSScores, fast.MCFSScores, 1e-6);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var xf = ToFloatMatrix(x);
        var fastF = new MCFS<float>(nFeaturesToSelect: 5, nClusters: 3, nNeighbors: 5, alpha: 0.1, randomState: 42);
        var refF = new MCFS<float>(nFeaturesToSelect: 5, nClusters: 3, nNeighbors: 5, alpha: 0.1, randomState: 42);
        fastF.FitTransform(xf);
        using (new GradientTape<float>())
            refF.FitTransform(xf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void FilterIQRThreshold_FitTransform_Parity()
    {
        var x = MakeClusterData(160, 16, 202);
        var fast = new IQRThreshold<double>(threshold: 0.3);
        var fastOut = fast.FitTransform(x);

        var refSel = new IQRThreshold<double>(threshold: 0.3);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.IQRValues);
        Assert.NotNull(fast.IQRValues);
        AssertArrayClose(refSel.IQRValues, fast.IQRValues, 1e-12);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var xf = ToFloatMatrix(x);
        var fastF = new IQRThreshold<float>(threshold: 0.3);
        var refF = new IQRThreshold<float>(threshold: 0.3);
        fastF.FitTransform(xf);
        using (new GradientTape<float>())
            refF.FitTransform(xf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void FilterMADThreshold_FitTransform_Parity()
    {
        var x = MakeClusterData(160, 16, 303);
        var fast = new MADThreshold<double>(threshold: 0.2);
        var fastOut = fast.FitTransform(x);

        var refSel = new MADThreshold<double>(threshold: 0.2);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.MADValues);
        Assert.NotNull(fast.MADValues);
        AssertVectorClose(refSel.MADValues, fast.MADValues, 1e-10);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var xf = ToFloatMatrix(x);
        var fastF = new MADThreshold<float>(threshold: 0.2);
        var refF = new MADThreshold<float>(threshold: 0.2);
        fastF.FitTransform(xf);
        using (new GradientTape<float>())
            refF.FitTransform(xf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void FilterVarianceThreshold_FitTransform_Parity()
    {
        var x = MakeClusterData(160, 16, 404);
        var fast = new VarianceThreshold<double>(threshold: 0.15);
        var fastOut = fast.FitTransform(x);

        var refSel = new VarianceThreshold<double>(threshold: 0.15);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.Variances);
        Assert.NotNull(fast.Variances);
        AssertVectorClose(refSel.Variances, fast.Variances, 1e-10);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var xf = ToFloatMatrix(x);
        var fastF = new VarianceThreshold<float>(threshold: 0.15);
        var refF = new VarianceThreshold<float>(threshold: 0.15);
        fastF.FitTransform(xf);
        using (new GradientTape<float>())
            refF.FitTransform(xf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void BioinformaticsVolcanoPlotSelector_FitTransform_Parity()
    {
        var (x, y) = MakeBinaryData(140, 16, 505);
        var fast = new VolcanoPlotSelector<double>(nFeaturesToSelect: 6, minFoldChange: 1.2, pValueThreshold: 0.05);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new VolcanoPlotSelector<double>(nFeaturesToSelect: 6, minFoldChange: 1.2, pValueThreshold: 0.05);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.Log2FoldChanges);
        Assert.NotNull(fast.Log2FoldChanges);
        AssertArrayClose(refSel.Log2FoldChanges, fast.Log2FoldChanges, 1e-10);
        Assert.NotNull(refSel.PValues);
        Assert.NotNull(fast.PValues);
        AssertArrayClose(refSel.PValues, fast.PValues, 1e-10);
        Assert.NotNull(refSel.VolcanoScores);
        Assert.NotNull(fast.VolcanoScores);
        AssertArrayClose(refSel.VolcanoScores, fast.VolcanoScores, 1e-10);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new VolcanoPlotSelector<float>(nFeaturesToSelect: 6, minFoldChange: 1.2, pValueThreshold: 0.05);
        var refF = new VolcanoPlotSelector<float>(nFeaturesToSelect: 6, minFoldChange: 1.2, pValueThreshold: 0.05);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void BioinformaticsSAM_FitTransform_Parity()
    {
        var (x, y) = MakeBinaryData(100, 16, 606);
        var fast = new SAM<double>(nFeaturesToSelect: 5, nPermutations: 40, fdrThreshold: 0.05, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new SAM<double>(nFeaturesToSelect: 5, nPermutations: 40, fdrThreshold: 0.05, randomState: 77);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.DStatistics);
        Assert.NotNull(fast.DStatistics);
        AssertVectorClose(refSel.DStatistics, fast.DStatistics, 1e-10);
        Assert.NotNull(refSel.FDR);
        Assert.NotNull(fast.FDR);
        AssertVectorClose(refSel.FDR, fast.FDR, 1e-10);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new SAM<float>(nFeaturesToSelect: 5, nPermutations: 40, fdrThreshold: 0.05, randomState: 77);
        var refF = new SAM<float>(nFeaturesToSelect: 5, nPermutations: 40, fdrThreshold: 0.05, randomState: 77);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void Wave61_Benchmarks_Report()
    {
        var xMcfs = MakeClusterData(160, 24, 11);
        var xLarge = MakeClusterData(512, 32, 22);
        var (xBin, yBin) = MakeBinaryData(512, 32, 33);
        var (xSam, ySam) = MakeBinaryData(200, 32, 44);

        var (t1, a1) = Measure(() => new MCFS<double>(8, 4, 5, 0.1, 42).FitTransform(xMcfs));
        _output.WriteLine($"WAVE61_BENCH|SpectralMCFS.FitTransform|{t1:F4}|{a1}");

        var (t2, a2) = Measure(() => new IQRThreshold<double>(0.3).FitTransform(xLarge));
        _output.WriteLine($"WAVE61_BENCH|FilterIQRThreshold.FitTransform|{t2:F4}|{a2}");

        var (t3, a3) = Measure(() => new MADThreshold<double>(0.2).FitTransform(xLarge));
        _output.WriteLine($"WAVE61_BENCH|FilterMADThreshold.FitTransform|{t3:F4}|{a3}");

        var (t4, a4) = Measure(() => new VarianceThreshold<double>(0.15).FitTransform(xLarge));
        _output.WriteLine($"WAVE61_BENCH|FilterVarianceThreshold.FitTransform|{t4:F4}|{a4}");

        var (t5, a5) = Measure(() => new VolcanoPlotSelector<double>(8, 1.2, 0.05).FitTransform(xBin, yBin));
        _output.WriteLine($"WAVE61_BENCH|BioinformaticsVolcanoPlotSelector.FitTransform|{t5:F4}|{a5}");

        var (t6, a6) = Measure(() => new SAM<double>(8, 80, 0.05, 0.5, 77).FitTransform(xSam, ySam));
        _output.WriteLine($"WAVE61_BENCH|BioinformaticsSAM.FitTransform|{t6:F4}|{a6}");
    }
}

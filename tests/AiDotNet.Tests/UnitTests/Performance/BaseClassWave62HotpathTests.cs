using System;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Bioinformatics;
using AiDotNet.Preprocessing.FeatureSelection.DomainSpecific;
using AiDotNet.Preprocessing.FeatureSelection.Filter.HighDimensional;
using AiDotNet.Preprocessing.FeatureSelection.Graph;
using AiDotNet.Preprocessing.FeatureSelection.Hybrid;
using AiDotNet.Preprocessing.FeatureSelection.Privacy;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave62HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave62HotpathTests(ITestOutputHelper output)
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
                if (j == 0) x[i, j] = 2.0 + cls * 3.5 + (rng.NextDouble() - 0.5) * 1.1;
                else if (j == 1) x[i, j] = 5.0 - cls * 2.8 + (rng.NextDouble() - 0.5) * 1.3;
                else if (j == 2) x[i, j] = 1.5 + cls * 2.1 + (rng.NextDouble() - 0.5) * 1.5;
                else if (j == 3) x[i, j] = 3.2 - cls * 1.9 + (rng.NextDouble() - 0.5) * 1.4;
                else x[i, j] = 1.0 + rng.NextDouble() * (1.2 + (j % 5) * 0.5);
            }
        }
        return (x, y);
    }

    private static (Matrix<double> X, Vector<double> y) MakeCorrelatedData(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            double s0 = rng.NextDouble() * 2.0 - 1.0;
            double s1 = rng.NextDouble() * 2.0 - 1.0;
            y[i] = Math.Max(-1.0, Math.Min(1.0, 0.7 * s0 - 0.5 * s1 + 0.15 * (rng.NextDouble() - 0.5)));
            for (int j = 0; j < p; j++)
            {
                if (j < 4) x[i, j] = 0.8 * s0 + 0.25 * (j + 1) * (rng.NextDouble() - 0.5);
                else if (j < 8) x[i, j] = 0.7 * s1 + 0.3 * (j - 3) * (rng.NextDouble() - 0.5);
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
    public void BioinformaticsSignificanceAnalysis_FitTransform_Parity()
    {
        var (x, y) = MakeBinaryData(100, 16, 101);
        var fast = new SignificanceAnalysis<double>(nFeaturesToSelect: 5, nPermutations: 40, fdrThreshold: 0.05, randomState: 42);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new SignificanceAnalysis<double>(nFeaturesToSelect: 5, nPermutations: 40, fdrThreshold: 0.05, randomState: 42);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.SAMScores);
        Assert.NotNull(fast.SAMScores);
        AssertVectorClose(refSel.SAMScores, fast.SAMScores, 1e-10);
        Assert.NotNull(refSel.QValues);
        Assert.NotNull(fast.QValues);
        AssertVectorClose(refSel.QValues, fast.QValues, 1e-10);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new SignificanceAnalysis<float>(nFeaturesToSelect: 5, nPermutations: 40, fdrThreshold: 0.05, randomState: 42);
        var refF = new SignificanceAnalysis<float>(nFeaturesToSelect: 5, nPermutations: 40, fdrThreshold: 0.05, randomState: 42);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void DomainSpecificGenomicFeatureSelector_FitTransform_Parity()
    {
        var (x, y) = MakeBinaryData(140, 20, 202);
        var fast = new GenomicFeatureSelector<double>(nFeaturesToSelect: 6, variancePercentile: 0.3, useFoldChangeFilter: true, foldChangeThreshold: 1.2);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new GenomicFeatureSelector<double>(nFeaturesToSelect: 6, variancePercentile: 0.3, useFoldChangeFilter: true, foldChangeThreshold: 1.2);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.FeatureScores);
        Assert.NotNull(fast.FeatureScores);
        AssertVectorClose(refSel.FeatureScores, fast.FeatureScores, 1e-8);
        Assert.NotNull(refSel.FoldChanges);
        Assert.NotNull(fast.FoldChanges);
        AssertVectorClose(refSel.FoldChanges, fast.FoldChanges, 1e-8);
        Assert.NotNull(refSel.Variances);
        Assert.NotNull(fast.Variances);
        AssertVectorClose(refSel.Variances, fast.Variances, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new GenomicFeatureSelector<float>(nFeaturesToSelect: 6, variancePercentile: 0.3, useFoldChangeFilter: true, foldChangeThreshold: 1.2);
        var refF = new GenomicFeatureSelector<float>(nFeaturesToSelect: 6, variancePercentile: 0.3, useFoldChangeFilter: true, foldChangeThreshold: 1.2);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void HybridFisherReliefHybrid_FitTransform_Parity()
    {
        var (x, y) = MakeBinaryData(120, 16, 303);
        var fast = new FisherReliefHybrid<double>(nFeaturesToSelect: 6, fisherWeight: 0.5, nNeighbors: 5);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new FisherReliefHybrid<double>(nFeaturesToSelect: 6, fisherWeight: 0.5, nNeighbors: 5);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.FisherScores);
        Assert.NotNull(fast.FisherScores);
        AssertVectorClose(refSel.FisherScores, fast.FisherScores, 1e-8);
        Assert.NotNull(refSel.ReliefScores);
        Assert.NotNull(fast.ReliefScores);
        AssertVectorClose(refSel.ReliefScores, fast.ReliefScores, 1e-8);
        Assert.NotNull(refSel.HybridScores);
        Assert.NotNull(fast.HybridScores);
        AssertVectorClose(refSel.HybridScores, fast.HybridScores, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new FisherReliefHybrid<float>(nFeaturesToSelect: 6, fisherWeight: 0.5, nNeighbors: 5);
        var refF = new FisherReliefHybrid<float>(nFeaturesToSelect: 6, fisherWeight: 0.5, nNeighbors: 5);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void GraphGraphBasedFS_FitTransform_Parity()
    {
        var (x, y) = MakeCorrelatedData(150, 16, 404);
        foreach (var measure in new[] { GraphCentralityMeasure.PageRank, GraphCentralityMeasure.Degree, GraphCentralityMeasure.Eigenvector, GraphCentralityMeasure.Betweenness })
        {
            var fast = new GraphBasedFS<double>(nFeaturesToSelect: 5, edgeThreshold: 0.25, centralityMeasure: measure);
            var fastOut = fast.FitTransform(x, y);

            var refSel = new GraphBasedFS<double>(nFeaturesToSelect: 5, edgeThreshold: 0.25, centralityMeasure: measure);
            Matrix<double> refOut;
            using (new GradientTape<double>())
            {
                refOut = refSel.FitTransform(x, y);
            }

            Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
            Assert.NotNull(refSel.CentralityScores);
            Assert.NotNull(fast.CentralityScores);
            AssertVectorClose(refSel.CentralityScores, fast.CentralityScores, 1e-6);
            AssertMatrixClose(refOut, fastOut, 1e-12);
        }

        var (xf, yf) = ToFloat(x, y);
        var fastF = new GraphBasedFS<float>(nFeaturesToSelect: 5, edgeThreshold: 0.25, centralityMeasure: GraphCentralityMeasure.PageRank);
        var refF = new GraphBasedFS<float>(nFeaturesToSelect: 5, edgeThreshold: 0.25, centralityMeasure: GraphCentralityMeasure.PageRank);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void FilterHighDimensionalKnockoffFilter_FitTransform_Parity()
    {
        var (x, y) = MakeCorrelatedData(140, 16, 505);
        var fast = new KnockoffFilter<double>(fdr: 0.2, randomState: 99);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new KnockoffFilter<double>(fdr: 0.2, randomState: 99);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.WStatistics);
        Assert.NotNull(fast.WStatistics);
        AssertVectorClose(refSel.WStatistics, fast.WStatistics, 1e-8);
        Assert.True(Math.Abs(refSel.Threshold - fast.Threshold) <= 1e-8 * Math.Max(1.0, Math.Abs(refSel.Threshold)));
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new KnockoffFilter<float>(fdr: 0.2, randomState: 99);
        var refF = new KnockoffFilter<float>(fdr: 0.2, randomState: 99);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void PrivacyDifferentialPrivacySelector_FitTransform_Parity()
    {
        var (x, y) = MakeCorrelatedData(150, 16, 606);
        var fast = new DifferentialPrivacySelector<double>(nFeaturesToSelect: 5, epsilon: 2.0, randomState: 123, featureBound: 1.0, targetBound: 1.0);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new DifferentialPrivacySelector<double>(nFeaturesToSelect: 5, epsilon: 2.0, randomState: 123, featureBound: 1.0, targetBound: 1.0);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.Equal(refSel.NoiseScale, fast.NoiseScale, 12);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new DifferentialPrivacySelector<float>(nFeaturesToSelect: 5, epsilon: 2.0, randomState: 123, featureBound: 1.0, targetBound: 1.0);
        var refF = new DifferentialPrivacySelector<float>(nFeaturesToSelect: 5, epsilon: 2.0, randomState: 123, featureBound: 1.0, targetBound: 1.0);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void Wave62_Benchmarks_Report()
    {
        var (xBin, yBin) = MakeBinaryData(256, 32, 11);
        var (xBinLg, yBinLg) = MakeBinaryData(512, 32, 22);
        var (xCorr, yCorr) = MakeCorrelatedData(512, 32, 33);

        var (t1, a1) = Measure(() => new SignificanceAnalysis<double>(8, 80, 0.05, 42).FitTransform(xBin, yBin));
        _output.WriteLine($"WAVE62_BENCH|BioinformaticsSignificanceAnalysis.FitTransform|{t1:F4}|{a1}");

        var (t2, a2) = Measure(() => new GenomicFeatureSelector<double>(8, 0.3, true, 1.2).FitTransform(xBinLg, yBinLg));
        _output.WriteLine($"WAVE62_BENCH|DomainSpecificGenomicFeatureSelector.FitTransform|{t2:F4}|{a2}");

        var (t3, a3) = Measure(() => new FisherReliefHybrid<double>(8, 0.5, 5).FitTransform(xBin, yBin));
        _output.WriteLine($"WAVE62_BENCH|HybridFisherReliefHybrid.FitTransform|{t3:F4}|{a3}");

        var (t4, a4) = Measure(() => new GraphBasedFS<double>(8, 0.25, GraphCentralityMeasure.PageRank).FitTransform(xCorr, yCorr));
        _output.WriteLine($"WAVE62_BENCH|GraphGraphBasedFS.FitTransform|{t4:F4}|{a4}");

        var (t5, a5) = Measure(() => new KnockoffFilter<double>(0.2, null, 99).FitTransform(xCorr, yCorr));
        _output.WriteLine($"WAVE62_BENCH|FilterHighDimensionalKnockoffFilter.FitTransform|{t5:F4}|{a5}");

        var (t6, a6) = Measure(() => new DifferentialPrivacySelector<double>(8, 2.0, 123, null, 1.0, 1.0).FitTransform(xCorr, yCorr));
        _output.WriteLine($"WAVE62_BENCH|PrivacyDifferentialPrivacySelector.FitTransform|{t6:F4}|{a6}");
    }
}

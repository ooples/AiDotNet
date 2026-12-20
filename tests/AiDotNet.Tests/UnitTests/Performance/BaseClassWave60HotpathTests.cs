using System;
using System.Diagnostics;
using AiDotNet.Tests.Helpers;
using AiDotNet.Preprocessing.FeatureSelection.Filter;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Statistical;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;
using UnivariateWilcoxonSignedRankDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.WilcoxonSignedRank<double>;
using UnivariateWilcoxonSignedRankFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.WilcoxonSignedRank<float>;
using UnivariateGiniIndexDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.GiniIndex<double>;
using UnivariateGiniIndexFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.GiniIndex<float>;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave60HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave60HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> y) MakeContinuousData(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            double baseVal = rng.NextDouble() * 4.0 - 2.0;
            y[i] = baseVal;
            for (int j = 0; j < p; j++)
            {
                if (j == 0) x[i, j] = baseVal + 1.8 + 0.3 * (rng.NextDouble() - 0.5);
                else if (j == 1) x[i, j] = baseVal - 1.2 + 0.4 * (rng.NextDouble() - 0.5);
                else if (j == 2) x[i, j] = baseVal + 0.7 + 0.5 * (rng.NextDouble() - 0.5);
                else x[i, j] = baseVal + (rng.NextDouble() - 0.5) * (1.0 + j * 0.25);
            }
        }
        return (x, y);
    }

    private static (Matrix<double> X, Vector<double> y) MakeClassificationData(int n, int p, int classes, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            int cls = i % classes;
            y[i] = cls;
            for (int j = 0; j < p; j++)
            {
                if (j == 0) x[i, j] = cls * 2.2 + (rng.NextDouble() - 0.5) * 1.2;
                else if (j == 1) x[i, j] = -cls * 1.6 + (rng.NextDouble() - 0.5) * 1.5;
                else if (j == 2) x[i, j] = (cls % 2) * 2.4 + (rng.NextDouble() - 0.5) * 1.4;
                else x[i, j] = rng.NextDouble() * (2.0 + (j % 5)) - 1.0;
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
            if (double.IsNaN(expected[i]) && double.IsNaN(actual[i])) continue;
            if (double.IsInfinity(expected[i]) || double.IsInfinity(actual[i]))
            {
                Assert.Equal(expected[i], actual[i]);
                continue;
            }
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
            long a0 = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            action();
            long t1 = Stopwatch.GetTimestamp();
            long a1 = AllocationMeter.GetAllocatedBytes();
            times[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            allocs[i] = a1 - a0;
        }
        Array.Sort(times);
        Array.Sort(allocs);
        return (times[iters / 2], allocs[iters / 2]);
    }

    [Fact]
    public void UnivariateWilcoxonSignedRank_FitTransform_Parity()
    {
        var (x, y) = MakeContinuousData(120, 14, 101);
        var fast = new UnivariateWilcoxonSignedRankDouble(nFeaturesToSelect: 5);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new UnivariateWilcoxonSignedRankDouble(nFeaturesToSelect: 5);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.WStatistics);
        Assert.NotNull(fast.WStatistics);
        AssertVectorClose(refSel.WStatistics, fast.WStatistics, 1e-8);
        Assert.NotNull(refSel.PValues);
        Assert.NotNull(fast.PValues);
        AssertVectorClose(refSel.PValues, fast.PValues, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new UnivariateWilcoxonSignedRankFloat(nFeaturesToSelect: 5);
        var refF = new UnivariateWilcoxonSignedRankFloat(nFeaturesToSelect: 5);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void StatisticalWilcoxonSelector_FitTransform_Parity()
    {
        var (x, y) = MakeClassificationData(140, 14, 2, 202);
        var fast = new WilcoxonSelector<double>(nFeaturesToSelect: 5);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new WilcoxonSelector<double>(nFeaturesToSelect: 5);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.UStatistics);
        Assert.NotNull(fast.UStatistics);
        AssertVectorClose(refSel.UStatistics, fast.UStatistics, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new WilcoxonSelector<float>(nFeaturesToSelect: 5);
        var refF = new WilcoxonSelector<float>(nFeaturesToSelect: 5);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void UnivariateChiSquare_FitTransform_Parity()
    {
        var (x, y) = MakeClassificationData(150, 14, 4, 303);
        var fast = new ChiSquare<double>(nFeaturesToSelect: 5, nBins: 8);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new ChiSquare<double>(nFeaturesToSelect: 5, nBins: 8);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.ChiSquareScores);
        Assert.NotNull(fast.ChiSquareScores);
        AssertVectorClose(refSel.ChiSquareScores, fast.ChiSquareScores, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new ChiSquare<float>(nFeaturesToSelect: 5, nBins: 8);
        var refF = new ChiSquare<float>(nFeaturesToSelect: 5, nBins: 8);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void UnivariateGiniIndex_FitTransform_Parity()
    {
        var (x, y) = MakeClassificationData(150, 14, 4, 404);
        var fast = new UnivariateGiniIndexDouble(nFeaturesToSelect: 5, nBins: 8);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new UnivariateGiniIndexDouble(nFeaturesToSelect: 5, nBins: 8);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.GiniGains);
        Assert.NotNull(fast.GiniGains);
        AssertVectorClose(refSel.GiniGains, fast.GiniGains, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new UnivariateGiniIndexFloat(nFeaturesToSelect: 5, nBins: 8);
        var refF = new UnivariateGiniIndexFloat(nFeaturesToSelect: 5, nBins: 8);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void FilterMeanAbsoluteDeviation_FitTransform_Parity()
    {
        var (x, y) = MakeContinuousData(150, 14, 505);
        foreach (bool useMedian in new[] { false, true })
        {
            var fast = new MeanAbsoluteDeviation<double>(nFeaturesToSelect: 5, minMAD: 0.2, useMedian: useMedian);
            var fastOut = fast.FitTransform(x);

            var refSel = new MeanAbsoluteDeviation<double>(nFeaturesToSelect: 5, minMAD: 0.2, useMedian: useMedian);
            Matrix<double> refOut;
            using (new GradientTape<double>())
            {
                refOut = refSel.FitTransform(x);
            }

            Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
            Assert.NotNull(refSel.MADValues);
            Assert.NotNull(fast.MADValues);
            AssertVectorClose(refSel.MADValues, fast.MADValues, 1e-8);
            AssertMatrixClose(refOut, fastOut, 1e-12);
        }

        var (xf, _) = ToFloat(x, y);
        var fastF = new MeanAbsoluteDeviation<float>(nFeaturesToSelect: 5, minMAD: 0.2, useMedian: true);
        var refF = new MeanAbsoluteDeviation<float>(nFeaturesToSelect: 5, minMAD: 0.2, useMedian: true);
        fastF.FitTransform(xf);
        using (new GradientTape<float>())
            refF.FitTransform(xf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void FilterInterquartileRange_FitTransform_Parity()
    {
        var (x, y) = MakeContinuousData(150, 14, 606);
        var fast = new InterquartileRange<double>(nFeaturesToSelect: 5, minIQR: 0.5);
        var fastOut = fast.FitTransform(x);

        var refSel = new InterquartileRange<double>(nFeaturesToSelect: 5, minIQR: 0.5);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.IQRValues);
        Assert.NotNull(fast.IQRValues);
        AssertVectorClose(refSel.IQRValues, fast.IQRValues, 1e-8);
        Assert.NotNull(refSel.Q1Values);
        Assert.NotNull(fast.Q1Values);
        AssertVectorClose(refSel.Q1Values, fast.Q1Values, 1e-8);
        Assert.NotNull(refSel.Q3Values);
        Assert.NotNull(fast.Q3Values);
        AssertVectorClose(refSel.Q3Values, fast.Q3Values, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, _) = ToFloat(x, y);
        var fastF = new InterquartileRange<float>(nFeaturesToSelect: 5, minIQR: 0.5);
        var refF = new InterquartileRange<float>(nFeaturesToSelect: 5, minIQR: 0.5);
        fastF.FitTransform(xf);
        using (new GradientTape<float>())
            refF.FitTransform(xf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void Wave60_Benchmarks_Report()
    {
        var (xCont, yCont) = MakeContinuousData(512, 32, 11);
        var (xBin, yBin) = MakeClassificationData(512, 32, 2, 22);
        var (xCls, yCls) = MakeClassificationData(512, 32, 4, 33);

        var (t1, a1) = Measure(() => new UnivariateWilcoxonSignedRankDouble(8).FitTransform(xCont, yCont));
        _output.WriteLine($"WAVE60_BENCH|UnivariateWilcoxonSignedRank.FitTransform|{t1:F4}|{a1}");

        var (t2, a2) = Measure(() => new WilcoxonSelector<double>(8).FitTransform(xBin, yBin));
        _output.WriteLine($"WAVE60_BENCH|StatisticalWilcoxonSelector.FitTransform|{t2:F4}|{a2}");

        var (t3, a3) = Measure(() => new ChiSquare<double>(8, 10).FitTransform(xCls, yCls));
        _output.WriteLine($"WAVE60_BENCH|UnivariateChiSquare.FitTransform|{t3:F4}|{a3}");

        var (t4, a4) = Measure(() => new UnivariateGiniIndexDouble(8, 10).FitTransform(xCls, yCls));
        _output.WriteLine($"WAVE60_BENCH|UnivariateGiniIndex.FitTransform|{t4:F4}|{a4}");

        var (t5, a5) = Measure(() => new MeanAbsoluteDeviation<double>(8, 0.0, true).FitTransform(xCont));
        _output.WriteLine($"WAVE60_BENCH|FilterMeanAbsoluteDeviation.FitTransform|{t5:F4}|{a5}");

        var (t6, a6) = Measure(() => new InterquartileRange<double>(8, 0.0).FitTransform(xCont));
        _output.WriteLine($"WAVE60_BENCH|FilterInterquartileRange.FitTransform|{t6:F4}|{a6}");
    }
}

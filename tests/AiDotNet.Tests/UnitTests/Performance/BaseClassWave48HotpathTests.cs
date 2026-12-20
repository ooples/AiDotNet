using System;
using System.Diagnostics;
using FilterGiniIndexDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.GiniIndex<double>;
using FilterGiniIndexFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.GiniIndex<float>;
using UnivariateVarianceThresholdDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.VarianceThreshold<double>;
using UnivariateVarianceThresholdFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.VarianceThreshold<float>;
using AiDotNet.Tests.Helpers;
using AiDotNet.Preprocessing.FeatureSelection.Filter;
using AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave48HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave48HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> ClsY) MakeDataDouble(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var clsY = new Vector<double>(rows);

        for (int i = 0; i < rows; i++)
        {
            int c = i % 3;
            clsY[i] = c;
            for (int j = 0; j < cols; j++)
            {
                double val = (rng.NextDouble() - 0.5) * 4.0;
                if (j == 0) val += c * 2.0;
                else if (j == 1) val += (c == 1 ? 1.5 : -0.5);
                else if (j == 2) val = 5.0; // constant column
                else if (j == 3) val = (rng.NextDouble() - 0.5) * 0.01; // low variance column
                x[i, j] = val;
            }
        }
        return (x, clsY);
    }

    private static (Matrix<float> X, Vector<float> ClsY) ToFloat(Matrix<double> x, Vector<double> clsY)
    {
        var xf = new Matrix<float>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
            for (int j = 0; j < x.Columns; j++)
                xf[i, j] = (float)x[i, j];
        var lf = new Vector<float>(clsY.Length);
        for (int i = 0; i < clsY.Length; i++) lf[i] = (float)clsY[i];
        return (xf, lf);
    }

    private static void AssertMatrixClose(Matrix<double> expected, Matrix<double> actual, double tol = 1e-9)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
            for (int j = 0; j < expected.Columns; j++)
                Assert.True(Math.Abs(expected[i, j] - actual[i, j]) <= tol,
                    $"Mismatch at [{i},{j}]: expected {expected[i, j]}, actual {actual[i, j]}");
    }

    private static void AssertMatrixClose(Matrix<float> expected, Matrix<float> actual, float tol = 1e-4f)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
            for (int j = 0; j < expected.Columns; j++)
                Assert.True(Math.Abs(expected[i, j] - actual[i, j]) <= tol,
                    $"Mismatch at [{i},{j}]: expected {expected[i, j]}, actual {actual[i, j]}");
    }

    private static void AssertVectorClose(Vector<double>? expected, Vector<double>? actual, double tol = 1e-9)
    {
        Assert.NotNull(expected);
        Assert.NotNull(actual);
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tol,
                $"Mismatch at [{i}]: expected {expected[i]}, actual {actual[i]}");
    }

    [Fact]
    public void GiniImpuritySelection_FitTransform_Parity()
    {
        var (xD, clsY) = MakeDataDouble(128, 20, 4801);
        var fast = new GiniImpuritySelection<double>(nFeaturesToSelect: 8, nThresholds: 15);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new GiniImpuritySelection<double>(nFeaturesToSelect: 8, nThresholds: 15);
            outRef = slow.FitTransform(xD, clsY);
            scoresRef = slow.GiniReductionScores;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(scoresRef, fast.GiniReductionScores, 1e-10);

        var (xF, clsYF) = ToFloat(xD, clsY);
        var fastF = new GiniImpuritySelection<float>(nFeaturesToSelect: 8, nThresholds: 15);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new GiniImpuritySelection<float>(nFeaturesToSelect: 8, nThresholds: 15);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void GiniIndex_FitTransform_Parity()
    {
        var (xD, clsY) = MakeDataDouble(128, 20, 4802);
        var fast = new FilterGiniIndexDouble(nFeaturesToSelect: 8, nBins: 8);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        double[]? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new FilterGiniIndexDouble(nFeaturesToSelect: 8, nBins: 8);
            outRef = slow.FitTransform(xD, clsY);
            scoresRef = slow.GiniReductions;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        Assert.NotNull(scoresRef);
        Assert.NotNull(fast.GiniReductions);
        for (int j = 0; j < scoresRef.Length; j++)
            Assert.True(Math.Abs(scoresRef[j] - fast.GiniReductions[j]) <= 1e-12);

        var (xF, clsYF) = ToFloat(xD, clsY);
        var fastF = new FilterGiniIndexFloat(nFeaturesToSelect: 8, nBins: 8);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new FilterGiniIndexFloat(nFeaturesToSelect: 8, nBins: 8);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void DispersionRatio_FitTransform_Parity()
    {
        var (xD, clsY) = MakeDataDouble(128, 20, 4803);
        var fast = new DispersionRatio<double>(nFeaturesToSelect: 8, minRatio: 0.01);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? ratioRef;
        Vector<double>? betweenRef;
        Vector<double>? withinRef;
        using (new GradientTape<double>())
        {
            var slow = new DispersionRatio<double>(nFeaturesToSelect: 8, minRatio: 0.01);
            outRef = slow.FitTransform(xD, clsY);
            ratioRef = slow.DispersionRatios;
            betweenRef = slow.BetweenClassVariances;
            withinRef = slow.WithinClassVariances;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(ratioRef, fast.DispersionRatios, 1e-9);
        AssertVectorClose(betweenRef, fast.BetweenClassVariances, 1e-9);
        AssertVectorClose(withinRef, fast.WithinClassVariances, 1e-9);

        var (xF, clsYF) = ToFloat(xD, clsY);
        var fastF = new DispersionRatio<float>(nFeaturesToSelect: 8, minRatio: 0.01);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new DispersionRatio<float>(nFeaturesToSelect: 8, minRatio: 0.01);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void GainRatioSelection_FitTransform_Parity()
    {
        var (xD, clsY) = MakeDataDouble(128, 20, 4804);
        var fast = new GainRatioSelection<double>(nFeaturesToSelect: 8, nBins: 8);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? grRef;
        Vector<double>? igRef;
        Vector<double>? siRef;
        using (new GradientTape<double>())
        {
            var slow = new GainRatioSelection<double>(nFeaturesToSelect: 8, nBins: 8);
            outRef = slow.FitTransform(xD, clsY);
            grRef = slow.GainRatioScores;
            igRef = slow.InformationGain;
            siRef = slow.SplitInfo;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(grRef, fast.GainRatioScores, 1e-10);
        AssertVectorClose(igRef, fast.InformationGain, 1e-10);
        AssertVectorClose(siRef, fast.SplitInfo, 1e-10);

        var (xF, clsYF) = ToFloat(xD, clsY);
        var fastF = new GainRatioSelection<float>(nFeaturesToSelect: 8, nBins: 8);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new GainRatioSelection<float>(nFeaturesToSelect: 8, nBins: 8);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void AdjustedMutualInformation_FitTransform_Parity()
    {
        var (xD, clsY) = MakeDataDouble(128, 20, 4805);
        var fast = new AdjustedMutualInformation<double>(nFeaturesToSelect: 8, nBins: 8);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? amiRef;
        using (new GradientTape<double>())
        {
            var slow = new AdjustedMutualInformation<double>(nFeaturesToSelect: 8, nBins: 8);
            outRef = slow.FitTransform(xD, clsY);
            amiRef = slow.AMIScores;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(amiRef, fast.AMIScores, 1e-9);

        var (xF, clsYF) = ToFloat(xD, clsY);
        var fastF = new AdjustedMutualInformation<float>(nFeaturesToSelect: 8, nBins: 8);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new AdjustedMutualInformation<float>(nFeaturesToSelect: 8, nBins: 8);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void VarianceThreshold_FitTransform_Parity()
    {
        var (xD, _) = MakeDataDouble(128, 20, 4806);
        var fast = new UnivariateVarianceThresholdDouble(threshold: 0.05);
        var outFast = fast.FitTransform(xD);

        Matrix<double> outRef;
        Vector<double>? varRef;
        using (new GradientTape<double>())
        {
            var slow = new UnivariateVarianceThresholdDouble(threshold: 0.05);
            outRef = slow.FitTransform(xD);
            varRef = slow.Variances;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(varRef, fast.Variances, 1e-10);

        var (xF, _) = ToFloat(xD, new Vector<double>(128));
        var fastF = new UnivariateVarianceThresholdFloat(threshold: 0.05);
        var outFastF = fastF.FitTransform(xF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new UnivariateVarianceThresholdFloat(threshold: 0.05);
            outRefF = slowF.FitTransform(xF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    private (double MedianMs, long AllocBytes, TResult Result) Bench<TResult>(Func<TResult> action)
    {
        TResult result = action();
        result = action();
        var times = new double[7];
        long alloc = 0;
        for (int i = 0; i < 7; i++)
        {
            long b0 = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            result = action();
            long t1 = Stopwatch.GetTimestamp();
            long b1 = AllocationMeter.GetAllocatedBytes();
            times[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            if (i == 3) alloc = b1 - b0;
        }
        Array.Sort(times);
        return (times[3], alloc, result);
    }

    [Fact]
    public void Wave48_Benchmarks_Report()
    {
        var (xBig, clsYBig) = MakeDataDouble(512, 32, 4899);

        var r1 = Bench(() => new GiniImpuritySelection<double>(nFeaturesToSelect: 10, nThresholds: 20).FitTransform(xBig, clsYBig));
        _output.WriteLine($"WAVE48_BENCH|GiniImpuritySelection.FitTransform|{r1.MedianMs:F4}|{r1.AllocBytes}");
        Matrix<double> ref1;
        using (new GradientTape<double>()) ref1 = new GiniImpuritySelection<double>(nFeaturesToSelect: 10, nThresholds: 20).FitTransform(xBig, clsYBig);
        AssertMatrixClose(ref1, r1.Result, 1e-12);

        var r2 = Bench(() => new FilterGiniIndexDouble(nFeaturesToSelect: 10, nBins: 10).FitTransform(xBig, clsYBig));
        _output.WriteLine($"WAVE48_BENCH|GiniIndex.FitTransform|{r2.MedianMs:F4}|{r2.AllocBytes}");
        Matrix<double> ref2;
        using (new GradientTape<double>()) ref2 = new FilterGiniIndexDouble(nFeaturesToSelect: 10, nBins: 10).FitTransform(xBig, clsYBig);
        AssertMatrixClose(ref2, r2.Result, 1e-12);

        var r3 = Bench(() => new DispersionRatio<double>(nFeaturesToSelect: 10, minRatio: 0.0).FitTransform(xBig, clsYBig));
        _output.WriteLine($"WAVE48_BENCH|DispersionRatio.FitTransform|{r3.MedianMs:F4}|{r3.AllocBytes}");
        Matrix<double> ref3;
        using (new GradientTape<double>()) ref3 = new DispersionRatio<double>(nFeaturesToSelect: 10, minRatio: 0.0).FitTransform(xBig, clsYBig);
        AssertMatrixClose(ref3, r3.Result, 1e-12);

        var r4 = Bench(() => new GainRatioSelection<double>(nFeaturesToSelect: 10, nBins: 10).FitTransform(xBig, clsYBig));
        _output.WriteLine($"WAVE48_BENCH|GainRatioSelection.FitTransform|{r4.MedianMs:F4}|{r4.AllocBytes}");
        Matrix<double> ref4;
        using (new GradientTape<double>()) ref4 = new GainRatioSelection<double>(nFeaturesToSelect: 10, nBins: 10).FitTransform(xBig, clsYBig);
        AssertMatrixClose(ref4, r4.Result, 1e-12);

        var r5 = Bench(() => new AdjustedMutualInformation<double>(nFeaturesToSelect: 10, nBins: 10).FitTransform(xBig, clsYBig));
        _output.WriteLine($"WAVE48_BENCH|AdjustedMutualInformation.FitTransform|{r5.MedianMs:F4}|{r5.AllocBytes}");
        Matrix<double> ref5;
        using (new GradientTape<double>()) ref5 = new AdjustedMutualInformation<double>(nFeaturesToSelect: 10, nBins: 10).FitTransform(xBig, clsYBig);
        AssertMatrixClose(ref5, r5.Result, 1e-12);

        var r6 = Bench(() => new UnivariateVarianceThresholdDouble(threshold: 0.05).FitTransform(xBig));
        _output.WriteLine($"WAVE48_BENCH|VarianceThreshold.FitTransform|{r6.MedianMs:F4}|{r6.AllocBytes}");
        Matrix<double> ref6;
        using (new GradientTape<double>()) ref6 = new UnivariateVarianceThresholdDouble(threshold: 0.05).FitTransform(xBig);
        AssertMatrixClose(ref6, r6.Result, 1e-12);
    }
}

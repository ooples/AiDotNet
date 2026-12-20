using System;
using System.Diagnostics;
using FilterReliefDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Relief<double>;
using FilterReliefFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Relief<float>;
using FilterReliefFDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.ReliefF<double>;
using FilterReliefFFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.ReliefF<float>;
using UnivariateANOVADouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.ANOVA<double>;
using UnivariateANOVAFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.ANOVA<float>;
using UnivariateMannWhitneyUDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.MannWhitneyU<double>;
using UnivariateMannWhitneyUFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.MannWhitneyU<float>;
using AiDotNet.Tests.Helpers;
using AiDotNet.Preprocessing.FeatureSelection.Filter;
using AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave52HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave52HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> ClsY, Vector<double> BinY) MakeDataDouble(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var clsY = new Vector<double>(rows);
        var binY = new Vector<double>(rows);

        for (int i = 0; i < rows; i++)
        {
            int c = i % 3;
            int b = i % 2;
            clsY[i] = c;
            binY[i] = b;
            for (int j = 0; j < cols; j++)
            {
                double val = (rng.NextDouble() - 0.5) * 4.0;
                if (j == 0) val += c * 2.0;
                else if (j == 1) val += b * 2.0;
                else if (j == 2) val = 3.0; // constant column
                else if (j == 3) val = Math.Round(val); // ties for MannWhitneyU
                x[i, j] = val;
            }
        }
        return (x, clsY, binY);
    }

    private static (Matrix<float> X, Vector<float> ClsY, Vector<float> BinY) ToFloat(
        Matrix<double> x, Vector<double> clsY, Vector<double> binY)
    {
        var xf = new Matrix<float>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
            for (int j = 0; j < x.Columns; j++)
                xf[i, j] = (float)x[i, j];
        var lf = new Vector<float>(clsY.Length);
        var bf = new Vector<float>(binY.Length);
        for (int i = 0; i < clsY.Length; i++)
        {
            lf[i] = (float)clsY[i];
            bf[i] = (float)binY[i];
        }
        return (xf, lf, bf);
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
        {
            if (double.IsPositiveInfinity(expected[i]) && double.IsPositiveInfinity(actual[i])) continue;
            if (double.IsNegativeInfinity(expected[i]) && double.IsNegativeInfinity(actual[i])) continue;
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tol,
                $"Mismatch at [{i}]: expected {expected[i]}, actual {actual[i]}");
        }
    }

    [Fact]
    public void FilterRelief_FitTransform_Parity()
    {
        var (xD, clsY, _) = MakeDataDouble(96, 16, 5201);
        var fast = new FilterReliefDouble(nFeaturesToSelect: 6, nIterations: 48, randomState: 12);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? wRef;
        using (new GradientTape<double>())
        {
            var slow = new FilterReliefDouble(nFeaturesToSelect: 6, nIterations: 48, randomState: 12);
            outRef = slow.FitTransform(xD, clsY);
            wRef = slow.FeatureWeights;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(wRef, fast.FeatureWeights, 1e-9);

        var (xF, clsYF, _) = ToFloat(xD, clsY, clsY);
        var fastF = new FilterReliefFloat(nFeaturesToSelect: 6, nIterations: 48, randomState: 12);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new FilterReliefFloat(nFeaturesToSelect: 6, nIterations: 48, randomState: 12);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void FilterReliefF_FitTransform_Parity()
    {
        var (xD, clsY, _) = MakeDataDouble(96, 16, 5202);
        var fast = new FilterReliefFDouble(nFeaturesToSelect: 6, nNeighbors: 5, nSamples: 48, randomState: 34);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? wRef;
        using (new GradientTape<double>())
        {
            var slow = new FilterReliefFDouble(nFeaturesToSelect: 6, nNeighbors: 5, nSamples: 48, randomState: 34);
            outRef = slow.FitTransform(xD, clsY);
            wRef = slow.FeatureWeights;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(wRef, fast.FeatureWeights, 1e-9);

        var (xF, clsYF, _) = ToFloat(xD, clsY, clsY);
        var fastF = new FilterReliefFFloat(nFeaturesToSelect: 6, nNeighbors: 5, nSamples: 48, randomState: 34);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new FilterReliefFFloat(nFeaturesToSelect: 6, nNeighbors: 5, nSamples: 48, randomState: 34);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void SignalToNoiseRatio_FitTransform_Parity()
    {
        var (xD, _, binY) = MakeDataDouble(128, 20, 5203);
        var fast = new SignalToNoiseRatio<double>(nFeaturesToSelect: 8, minSNR: 0.01);
        var outFast = fast.FitTransform(xD, binY);

        Matrix<double> outRef;
        Vector<double>? snrRef;
        using (new GradientTape<double>())
        {
            var slow = new SignalToNoiseRatio<double>(nFeaturesToSelect: 8, minSNR: 0.01);
            outRef = slow.FitTransform(xD, binY);
            snrRef = slow.SNRValues;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(snrRef, fast.SNRValues, 1e-9);

        var (xF, _, binYF) = ToFloat(xD, binY, binY);
        var fastF = new SignalToNoiseRatio<float>(nFeaturesToSelect: 8, minSNR: 0.01);
        var outFastF = fastF.FitTransform(xF, binYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new SignalToNoiseRatio<float>(nFeaturesToSelect: 8, minSNR: 0.01);
            outRefF = slowF.FitTransform(xF, binYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void UnivariateANOVA_FitTransform_Parity()
    {
        var (xD, clsY, _) = MakeDataDouble(128, 20, 5204);
        var fast = new UnivariateANOVADouble(nFeaturesToSelect: 8);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? fRef;
        Vector<double>? pRef;
        using (new GradientTape<double>())
        {
            var slow = new UnivariateANOVADouble(nFeaturesToSelect: 8);
            outRef = slow.FitTransform(xD, clsY);
            fRef = slow.FStatistics;
            pRef = slow.PValues;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(fRef, fast.FStatistics, 1e-8);
        AssertVectorClose(pRef, fast.PValues, 1e-9);

        var (xF, clsYF, _) = ToFloat(xD, clsY, clsY);
        var fastF = new UnivariateANOVAFloat(nFeaturesToSelect: 8);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new UnivariateANOVAFloat(nFeaturesToSelect: 8);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void UnivariateMannWhitneyU_FitTransform_Parity()
    {
        var (xD, _, binY) = MakeDataDouble(128, 20, 5205);
        var fast = new UnivariateMannWhitneyUDouble(nFeaturesToSelect: 8);
        var outFast = fast.FitTransform(xD, binY);

        Matrix<double> outRef;
        Vector<double>? uRef;
        Vector<double>? pRef;
        using (new GradientTape<double>())
        {
            var slow = new UnivariateMannWhitneyUDouble(nFeaturesToSelect: 8);
            outRef = slow.FitTransform(xD, binY);
            uRef = slow.UStatistics;
            pRef = slow.PValues;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(uRef, fast.UStatistics, 1e-9);
        AssertVectorClose(pRef, fast.PValues, 1e-9);

        var (xF, _, binYF) = ToFloat(xD, binY, binY);
        var fastF = new UnivariateMannWhitneyUFloat(nFeaturesToSelect: 8);
        var outFastF = fastF.FitTransform(xF, binYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new UnivariateMannWhitneyUFloat(nFeaturesToSelect: 8);
            outRefF = slowF.FitTransform(xF, binYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void NormalizedMutualInformation_FitTransform_Parity()
    {
        var (xD, clsY, _) = MakeDataDouble(128, 20, 5206);
        foreach (var method in new[]
        {
            NormalizedMutualInformation<double>.NormalizationMethod.Arithmetic,
            NormalizedMutualInformation<double>.NormalizationMethod.Geometric,
            NormalizedMutualInformation<double>.NormalizationMethod.Min,
            NormalizedMutualInformation<double>.NormalizationMethod.Max
        })
        {
            var fast = new NormalizedMutualInformation<double>(nFeaturesToSelect: 8, nBins: 8, normalization: method);
            var outFast = fast.FitTransform(xD, clsY);

            Matrix<double> outRef;
            Vector<double>? nmiRef;
            using (new GradientTape<double>())
            {
                var slow = new NormalizedMutualInformation<double>(nFeaturesToSelect: 8, nBins: 8, normalization: method);
                outRef = slow.FitTransform(xD, clsY);
                nmiRef = slow.NMIScores;
            }
            AssertMatrixClose(outRef, outFast, 1e-12);
            AssertVectorClose(nmiRef, fast.NMIScores, 1e-10);
        }

        var (xF, clsYF, _) = ToFloat(xD, clsY, clsY);
        var fastF = new NormalizedMutualInformation<float>(nFeaturesToSelect: 8, nBins: 8);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new NormalizedMutualInformation<float>(nFeaturesToSelect: 8, nBins: 8);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    private (double MedianMs, long AllocBytes) Bench(Action action)
    {
        for (int i = 0; i < 2; i++) action();
        var times = new double[7];
        long alloc = 0;
        for (int i = 0; i < 7; i++)
        {
            long b0 = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            action();
            long t1 = Stopwatch.GetTimestamp();
            long b1 = AllocationMeter.GetAllocatedBytes();
            times[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            if (i == 3) alloc = b1 - b0;
        }
        Array.Sort(times);
        return (times[3], alloc);
    }

    [Fact]
    public void Wave52_Benchmarks_Report()
    {
        var (xSmall, clsYSmall, _) = MakeDataDouble(160, 24, 5298);
        var (xBig, clsYBig, binYBig) = MakeDataDouble(512, 32, 5299);

        var r1 = Bench(() => new FilterReliefDouble(nFeaturesToSelect: 10, nIterations: 64, randomState: 42).FitTransform(xSmall, clsYSmall));
        _output.WriteLine($"WAVE52_BENCH|FilterRelief.FitTransform|{r1.MedianMs:F4}|{r1.AllocBytes}");

        var r2 = Bench(() => new FilterReliefFDouble(nFeaturesToSelect: 10, nNeighbors: 8, nSamples: 64, randomState: 42).FitTransform(xSmall, clsYSmall));
        _output.WriteLine($"WAVE52_BENCH|FilterReliefF.FitTransform|{r2.MedianMs:F4}|{r2.AllocBytes}");

        var r3 = Bench(() => new SignalToNoiseRatio<double>(nFeaturesToSelect: 10, minSNR: 0.0).FitTransform(xBig, binYBig));
        _output.WriteLine($"WAVE52_BENCH|SignalToNoiseRatio.FitTransform|{r3.MedianMs:F4}|{r3.AllocBytes}");

        var r4 = Bench(() => new UnivariateANOVADouble(nFeaturesToSelect: 10).FitTransform(xBig, clsYBig));
        _output.WriteLine($"WAVE52_BENCH|UnivariateANOVA.FitTransform|{r4.MedianMs:F4}|{r4.AllocBytes}");

        var r5 = Bench(() => new UnivariateMannWhitneyUDouble(nFeaturesToSelect: 10).FitTransform(xBig, binYBig));
        _output.WriteLine($"WAVE52_BENCH|UnivariateMannWhitneyU.FitTransform|{r5.MedianMs:F4}|{r5.AllocBytes}");

        var r6 = Bench(() => new NormalizedMutualInformation<double>(nFeaturesToSelect: 10, nBins: 10).FitTransform(xBig, clsYBig));
        _output.WriteLine($"WAVE52_BENCH|NormalizedMutualInformation.FitTransform|{r6.MedianMs:F4}|{r6.AllocBytes}");
    }
}

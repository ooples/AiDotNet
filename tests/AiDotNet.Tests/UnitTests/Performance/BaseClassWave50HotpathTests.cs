using System;
using System.Diagnostics;
using FilterInformationGainDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.InformationGain<double>;
using FilterInformationGainFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.InformationGain<float>;
using FilterGainRatioDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.GainRatio<double>;
using FilterGainRatioFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.GainRatio<float>;
using RegressionFRegressionDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Regression.FRegression<double>;
using RegressionFRegressionFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Regression.FRegression<float>;
using AiDotNet.Tests.Helpers;
using AiDotNet.Preprocessing.FeatureSelection.Filter;
using AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave50HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave50HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> ContY, Vector<double> ClsY) MakeDataDouble(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var contY = new Vector<double>(rows);
        var clsY = new Vector<double>(rows);

        for (int i = 0; i < rows; i++)
        {
            int c = i % 3;
            clsY[i] = c;
            double yAcc = 0.0;
            for (int j = 0; j < cols; j++)
            {
                double val = (rng.NextDouble() - 0.5) * 4.0;
                if (j == 0) val += c * 2.0;
                else if (j == 1) val += (c == 1 ? 1.5 : -0.5);
                else if (j == 2) val = 3.0; // constant column
                x[i, j] = val;
                if (j < 4) yAcc += val * (j + 1) * 0.5;
            }
            contY[i] = yAcc + (rng.NextDouble() - 0.5) * 0.2;
        }
        return (x, contY, clsY);
    }

    private static (Matrix<float> X, Vector<float> ContY, Vector<float> ClsY) ToFloat(
        Matrix<double> x, Vector<double> contY, Vector<double> clsY)
    {
        var xf = new Matrix<float>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
            for (int j = 0; j < x.Columns; j++)
                xf[i, j] = (float)x[i, j];
        var cf = new Vector<float>(contY.Length);
        var lf = new Vector<float>(clsY.Length);
        for (int i = 0; i < contY.Length; i++)
        {
            cf[i] = (float)contY[i];
            lf[i] = (float)clsY[i];
        }
        return (xf, cf, lf);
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
    public void FilterInformationGain_FitTransform_Parity()
    {
        var (xD, _, clsY) = MakeDataDouble(128, 20, 5001);
        var fast = new FilterInformationGainDouble(nFeaturesToSelect: 8, nBins: 8);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        double[]? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new FilterInformationGainDouble(nFeaturesToSelect: 8, nBins: 8);
            outRef = slow.FitTransform(xD, clsY);
            scoresRef = slow.InformationGains;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        Assert.NotNull(scoresRef);
        Assert.NotNull(fast.InformationGains);
        for (int j = 0; j < scoresRef.Length; j++)
            Assert.True(Math.Abs(scoresRef[j] - fast.InformationGains[j]) <= 1e-12);

        var (xF, _, clsYF) = ToFloat(xD, clsY, clsY);
        var fastF = new FilterInformationGainFloat(nFeaturesToSelect: 8, nBins: 8);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new FilterInformationGainFloat(nFeaturesToSelect: 8, nBins: 8);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void GainRatio_FitTransform_Parity()
    {
        var (xD, _, clsY) = MakeDataDouble(128, 20, 5002);
        var fast = new FilterGainRatioDouble(nFeaturesToSelect: 8, nBins: 8);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? grRef;
        Vector<double>? igRef;
        using (new GradientTape<double>())
        {
            var slow = new FilterGainRatioDouble(nFeaturesToSelect: 8, nBins: 8);
            outRef = slow.FitTransform(xD, clsY);
            grRef = slow.GainRatios;
            igRef = slow.InformationGains;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(grRef, fast.GainRatios, 1e-10);
        AssertVectorClose(igRef, fast.InformationGains, 1e-10);

        var (xF, _, clsYF) = ToFloat(xD, clsY, clsY);
        var fastF = new FilterGainRatioFloat(nFeaturesToSelect: 8, nBins: 8);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new FilterGainRatioFloat(nFeaturesToSelect: 8, nBins: 8);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void FCBF_FitTransform_Parity()
    {
        var (xD, _, clsY) = MakeDataDouble(128, 20, 5003);
        var fast = new FCBF<double>(nFeaturesToSelect: 8, threshold: 0.01, nBins: 8);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? suRef;
        using (new GradientTape<double>())
        {
            var slow = new FCBF<double>(nFeaturesToSelect: 8, threshold: 0.01, nBins: 8);
            outRef = slow.FitTransform(xD, clsY);
            suRef = slow.SUScores;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(suRef, fast.SUScores, 1e-10);

        var (xF, _, clsYF) = ToFloat(xD, clsY, clsY);
        var fastF = new FCBF<float>(nFeaturesToSelect: 8, threshold: 0.01, nBins: 8);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new FCBF<float>(nFeaturesToSelect: 8, threshold: 0.01, nBins: 8);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void InteractionInformation_FitTransform_Parity()
    {
        var (xD, _, clsY) = MakeDataDouble(128, 20, 5004);
        foreach (bool synergy in new[] { true, false })
        {
            var fast = new InteractionInformation<double>(nFeaturesToSelect: 6, nBins: 6, preferSynergy: synergy);
            var outFast = fast.FitTransform(xD, clsY);

            Matrix<double> outRef;
            Vector<double>? miRef;
            Vector<double>? intRef;
            using (new GradientTape<double>())
            {
                var slow = new InteractionInformation<double>(nFeaturesToSelect: 6, nBins: 6, preferSynergy: synergy);
                outRef = slow.FitTransform(xD, clsY);
                miRef = slow.MIScores;
                intRef = slow.InteractionScores;
            }
            AssertMatrixClose(outRef, outFast, 1e-12);
            AssertVectorClose(miRef, fast.MIScores, 1e-10);
            AssertVectorClose(intRef, fast.InteractionScores, 1e-9);
        }

        var (xF, _, clsYF) = ToFloat(xD, clsY, clsY);
        var fastF = new InteractionInformation<float>(nFeaturesToSelect: 6, nBins: 6, preferSynergy: true);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new InteractionInformation<float>(nFeaturesToSelect: 6, nBins: 6, preferSynergy: true);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void FTest_FitTransform_Parity()
    {
        var (xD, contY, _) = MakeDataDouble(128, 20, 5005);
        var fast = new FTest<double>(nFeaturesToSelect: 8);
        var outFast = fast.FitTransform(xD, contY);

        Matrix<double> outRef;
        Vector<double>? fRef;
        Vector<double>? pRef;
        using (new GradientTape<double>())
        {
            var slow = new FTest<double>(nFeaturesToSelect: 8);
            outRef = slow.FitTransform(xD, contY);
            fRef = slow.FScores;
            pRef = slow.PValues;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(fRef, fast.FScores, 1e-8);
        AssertVectorClose(pRef, fast.PValues, 1e-9);

        var (xF, contYF, _) = ToFloat(xD, contY, contY);
        var fastF = new FTest<float>(nFeaturesToSelect: 8);
        var outFastF = fastF.FitTransform(xF, contYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new FTest<float>(nFeaturesToSelect: 8);
            outRefF = slowF.FitTransform(xF, contYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void RegressionFRegression_FitTransform_Parity()
    {
        var (xD, contY, _) = MakeDataDouble(128, 20, 5006);
        var fast = new RegressionFRegressionDouble(nFeaturesToSelect: 8);
        var outFast = fast.FitTransform(xD, contY);

        Matrix<double> outRef;
        Vector<double>? fRef;
        Vector<double>? pRef;
        using (new GradientTape<double>())
        {
            var slow = new RegressionFRegressionDouble(nFeaturesToSelect: 8);
            outRef = slow.FitTransform(xD, contY);
            fRef = slow.FScores;
            pRef = slow.PValues;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(fRef, fast.FScores, 1e-8);
        AssertVectorClose(pRef, fast.PValues, 1e-9);

        var (xF, contYF, _) = ToFloat(xD, contY, contY);
        var fastF = new RegressionFRegressionFloat(nFeaturesToSelect: 8);
        var outFastF = fastF.FitTransform(xF, contYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new RegressionFRegressionFloat(nFeaturesToSelect: 8);
            outRefF = slowF.FitTransform(xF, contYF);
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
    public void Wave50_Benchmarks_Report()
    {
        var (xBig, contYBig, clsYBig) = MakeDataDouble(512, 32, 5099);

        var r1 = Bench(() => new FilterInformationGainDouble(nFeaturesToSelect: 10, nBins: 10).FitTransform(xBig, clsYBig));
        _output.WriteLine($"WAVE50_BENCH|FilterInformationGain.FitTransform|{r1.MedianMs:F4}|{r1.AllocBytes}");

        var r2 = Bench(() => new FilterGainRatioDouble(nFeaturesToSelect: 10, nBins: 10).FitTransform(xBig, clsYBig));
        _output.WriteLine($"WAVE50_BENCH|GainRatio.FitTransform|{r2.MedianMs:F4}|{r2.AllocBytes}");

        var r3 = Bench(() => new FCBF<double>(nFeaturesToSelect: 10, threshold: 0.01, nBins: 10).FitTransform(xBig, clsYBig));
        _output.WriteLine($"WAVE50_BENCH|FCBF.FitTransform|{r3.MedianMs:F4}|{r3.AllocBytes}");

        var r4 = Bench(() => new InteractionInformation<double>(nFeaturesToSelect: 8, nBins: 6, preferSynergy: true).FitTransform(xBig, clsYBig));
        _output.WriteLine($"WAVE50_BENCH|InteractionInformation.FitTransform|{r4.MedianMs:F4}|{r4.AllocBytes}");

        var r5 = Bench(() => new FTest<double>(nFeaturesToSelect: 10).FitTransform(xBig, contYBig));
        _output.WriteLine($"WAVE50_BENCH|FTest.FitTransform|{r5.MedianMs:F4}|{r5.AllocBytes}");

        var r6 = Bench(() => new RegressionFRegressionDouble(nFeaturesToSelect: 10).FitTransform(xBig, contYBig));
        _output.WriteLine($"WAVE50_BENCH|RegressionFRegression.FitTransform|{r6.MedianMs:F4}|{r6.AllocBytes}");
    }
}

using System;
using System.Diagnostics;
using FilterDistanceCorrelationDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.DistanceCorrelation<double>;
using FilterDistanceCorrelationFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.DistanceCorrelation<float>;
using ReliefReliefFDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Relief.ReliefF<double>;
using ReliefReliefFFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Relief.ReliefF<float>;
using UnivariateTTestDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.TTest<double>;
using UnivariateTTestFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.TTest<float>;
using AiDotNet.Tests.Helpers;
using AiDotNet.Preprocessing.FeatureSelection.Filter;
using AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave51HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave51HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> ContY, Vector<double> ClsY, Vector<double> BinY) MakeDataDouble(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var contY = new Vector<double>(rows);
        var clsY = new Vector<double>(rows);
        var binY = new Vector<double>(rows);

        for (int i = 0; i < rows; i++)
        {
            int c = i % 3;
            int b = i % 2;
            clsY[i] = c;
            binY[i] = b;
            double yAcc = 0.0;
            for (int j = 0; j < cols; j++)
            {
                double val = (rng.NextDouble() - 0.5) * 4.0;
                if (j == 0) val += c * 2.0;
                else if (j == 1) val += b * 2.0;
                else if (j == 2) val = 3.0; // constant column
                x[i, j] = val;
                if (j < 4) yAcc += val * (j + 1) * 0.5;
            }
            contY[i] = yAcc + (rng.NextDouble() - 0.5) * 0.2;
        }
        return (x, contY, clsY, binY);
    }

    private static (Matrix<float> X, Vector<float> ContY, Vector<float> ClsY, Vector<float> BinY) ToFloat(
        Matrix<double> x, Vector<double> contY, Vector<double> clsY, Vector<double> binY)
    {
        var xf = new Matrix<float>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
            for (int j = 0; j < x.Columns; j++)
                xf[i, j] = (float)x[i, j];
        var cf = new Vector<float>(contY.Length);
        var lf = new Vector<float>(clsY.Length);
        var bf = new Vector<float>(binY.Length);
        for (int i = 0; i < contY.Length; i++)
        {
            cf[i] = (float)contY[i];
            lf[i] = (float)clsY[i];
            bf[i] = (float)binY[i];
        }
        return (xf, cf, lf, bf);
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
    public void KendallTau_FitTransform_Parity()
    {
        var (xD, contY, _, _) = MakeDataDouble(128, 20, 5101);
        var fast = new KendallTau<double>(nFeaturesToSelect: 8, minCorrelation: 0.01);
        var outFast = fast.FitTransform(xD, contY);

        Matrix<double> outRef;
        Vector<double>? corrRef;
        using (new GradientTape<double>())
        {
            var slow = new KendallTau<double>(nFeaturesToSelect: 8, minCorrelation: 0.01);
            outRef = slow.FitTransform(xD, contY);
            corrRef = slow.Correlations;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(corrRef, fast.Correlations, 1e-10);

        var (xF, contYF, _, _) = ToFloat(xD, contY, contY, contY);
        var fastF = new KendallTau<float>(nFeaturesToSelect: 8, minCorrelation: 0.01);
        var outFastF = fastF.FitTransform(xF, contYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new KendallTau<float>(nFeaturesToSelect: 8, minCorrelation: 0.01);
            outRefF = slowF.FitTransform(xF, contYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void FilterDistanceCorrelation_FitTransform_Parity()
    {
        var (xD, contY, _, _) = MakeDataDouble(96, 16, 5102);
        var fast = new FilterDistanceCorrelationDouble(nFeaturesToSelect: 6, minCorrelation: 0.01);
        var outFast = fast.FitTransform(xD, contY);

        Matrix<double> outRef;
        Vector<double>? corrRef;
        using (new GradientTape<double>())
        {
            var slow = new FilterDistanceCorrelationDouble(nFeaturesToSelect: 6, minCorrelation: 0.01);
            outRef = slow.FitTransform(xD, contY);
            corrRef = slow.DistanceCorrelations;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(corrRef, fast.DistanceCorrelations, 1e-9);

        var (xF, contYF, _, _) = ToFloat(xD, contY, contY, contY);
        var fastF = new FilterDistanceCorrelationFloat(nFeaturesToSelect: 6, minCorrelation: 0.01);
        var outFastF = fastF.FitTransform(xF, contYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new FilterDistanceCorrelationFloat(nFeaturesToSelect: 6, minCorrelation: 0.01);
            outRefF = slowF.FitTransform(xF, contYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void ReliefReliefF_FitTransform_Parity()
    {
        var (xD, _, clsY, _) = MakeDataDouble(96, 16, 5103);
        var fast = new ReliefReliefFDouble(nFeaturesToSelect: 6, nNeighbors: 5, nSamples: 48, randomState: 77);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? wRef;
        using (new GradientTape<double>())
        {
            var slow = new ReliefReliefFDouble(nFeaturesToSelect: 6, nNeighbors: 5, nSamples: 48, randomState: 77);
            outRef = slow.FitTransform(xD, clsY);
            wRef = slow.FeatureWeights;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(wRef, fast.FeatureWeights, 1e-9);

        var (xF, _, clsYF, _) = ToFloat(xD, clsY, clsY, clsY);
        var fastF = new ReliefReliefFFloat(nFeaturesToSelect: 6, nNeighbors: 5, nSamples: 48, randomState: 77);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new ReliefReliefFFloat(nFeaturesToSelect: 6, nNeighbors: 5, nSamples: 48, randomState: 77);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void UnivariateTTest_FitTransform_Parity()
    {
        var (xD, _, _, binY) = MakeDataDouble(128, 20, 5104);
        var fast = new UnivariateTTestDouble(nFeaturesToSelect: 8, pValueThreshold: 0.05);
        var outFast = fast.FitTransform(xD, binY);

        Matrix<double> outRef;
        Vector<double>? tRef;
        Vector<double>? pRef;
        using (new GradientTape<double>())
        {
            var slow = new UnivariateTTestDouble(nFeaturesToSelect: 8, pValueThreshold: 0.05);
            outRef = slow.FitTransform(xD, binY);
            tRef = slow.TStatistics;
            pRef = slow.PValues;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(tRef, fast.TStatistics, 1e-9);
        AssertVectorClose(pRef, fast.PValues, 1e-9);

        var (xF, _, _, binYF) = ToFloat(xD, binY, binY, binY);
        var fastF = new UnivariateTTestFloat(nFeaturesToSelect: 8, pValueThreshold: 0.05);
        var outFastF = fastF.FitTransform(xF, binYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new UnivariateTTestFloat(nFeaturesToSelect: 8, pValueThreshold: 0.05);
            outRefF = slowF.FitTransform(xF, binYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void ANOVAFTest_FitTransform_Parity()
    {
        var (xD, _, clsY, _) = MakeDataDouble(128, 20, 5105);
        var fast = new ANOVAFTest<double>(nFeaturesToSelect: 8, pValueThreshold: 0.05);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? fRef;
        Vector<double>? pRef;
        using (new GradientTape<double>())
        {
            var slow = new ANOVAFTest<double>(nFeaturesToSelect: 8, pValueThreshold: 0.05);
            outRef = slow.FitTransform(xD, clsY);
            fRef = slow.FStatistics;
            pRef = slow.PValues;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(fRef, fast.FStatistics, 1e-8);
        AssertVectorClose(pRef, fast.PValues, 1e-9);

        var (xF, _, clsYF, _) = ToFloat(xD, clsY, clsY, clsY);
        var fastF = new ANOVAFTest<float>(nFeaturesToSelect: 8, pValueThreshold: 0.05);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new ANOVAFTest<float>(nFeaturesToSelect: 8, pValueThreshold: 0.05);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void DISR_FitTransform_Parity()
    {
        var (xD, _, clsY, _) = MakeDataDouble(128, 20, 5106);
        var fast = new DISR<double>(nFeaturesToSelect: 6, nBins: 6);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? relRef;
        Vector<double>? disrRef;
        using (new GradientTape<double>())
        {
            var slow = new DISR<double>(nFeaturesToSelect: 6, nBins: 6);
            outRef = slow.FitTransform(xD, clsY);
            relRef = slow.RelevanceScores;
            disrRef = slow.DISRScores;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(relRef, fast.RelevanceScores, 1e-10);
        AssertVectorClose(disrRef, fast.DISRScores, 1e-9);

        var (xF, _, clsYF, _) = ToFloat(xD, clsY, clsY, clsY);
        var fastF = new DISR<float>(nFeaturesToSelect: 6, nBins: 6);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new DISR<float>(nFeaturesToSelect: 6, nBins: 6);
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
    public void Wave51_Benchmarks_Report()
    {
        var (xSmall, contYSmall, clsYSmall, _) = MakeDataDouble(160, 24, 5198);
        var (xBig, _, clsYBig, binYBig) = MakeDataDouble(512, 32, 5199);

        var r1 = Bench(() => new KendallTau<double>(nFeaturesToSelect: 10, minCorrelation: 0.0).FitTransform(xSmall, contYSmall));
        _output.WriteLine($"WAVE51_BENCH|KendallTau.FitTransform|{r1.MedianMs:F4}|{r1.AllocBytes}");

        var r2 = Bench(() => new FilterDistanceCorrelationDouble(nFeaturesToSelect: 10, minCorrelation: 0.0).FitTransform(xSmall, contYSmall));
        _output.WriteLine($"WAVE51_BENCH|FilterDistanceCorrelation.FitTransform|{r2.MedianMs:F4}|{r2.AllocBytes}");

        var r3 = Bench(() => new ReliefReliefFDouble(nFeaturesToSelect: 10, nNeighbors: 8, nSamples: 64, randomState: 42).FitTransform(xSmall, clsYSmall));
        _output.WriteLine($"WAVE51_BENCH|ReliefReliefF.FitTransform|{r3.MedianMs:F4}|{r3.AllocBytes}");

        var r4 = Bench(() => new UnivariateTTestDouble(nFeaturesToSelect: 10, pValueThreshold: 0.05).FitTransform(xBig, binYBig));
        _output.WriteLine($"WAVE51_BENCH|UnivariateTTest.FitTransform|{r4.MedianMs:F4}|{r4.AllocBytes}");

        var r5 = Bench(() => new ANOVAFTest<double>(nFeaturesToSelect: 10, pValueThreshold: 0.05).FitTransform(xBig, clsYBig));
        _output.WriteLine($"WAVE51_BENCH|ANOVAFTest.FitTransform|{r5.MedianMs:F4}|{r5.AllocBytes}");

        var r6 = Bench(() => new DISR<double>(nFeaturesToSelect: 8, nBins: 6).FitTransform(xBig, clsYBig));
        _output.WriteLine($"WAVE51_BENCH|DISR.FitTransform|{r6.MedianMs:F4}|{r6.AllocBytes}");
    }
}

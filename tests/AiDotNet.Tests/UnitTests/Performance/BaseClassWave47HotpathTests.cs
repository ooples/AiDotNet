using System;
using System.Diagnostics;
using StatisticalWelchTTestDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Statistical.WelchTTest<double>;
using StatisticalWelchTTestFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Statistical.WelchTTest<float>;
using AiDotNet.Tests.Helpers;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Relief;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Statistical;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave47HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave47HotpathTests(ITestOutputHelper output)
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
                if (j == 0) val += c * 1.5;
                else if (j == 1) val += b * 2.0;
                else if (j == 2) val = 3.5; // constant column
                x[i, j] = val;
                if (j < 4) yAcc += val * (j + 1) * 0.4;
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
    public void RReliefF_FitTransform_Parity()
    {
        var (xD, contY, _, _) = MakeDataDouble(96, 16, 4701);
        var fast = new RReliefF<double>(nFeaturesToSelect: 6, nNeighbors: 5, nIterations: 48, randomState: 123);
        var outFast = fast.FitTransform(xD, contY);

        Matrix<double> outRef;
        Vector<double>? weightsRef;
        using (new GradientTape<double>())
        {
            var slow = new RReliefF<double>(nFeaturesToSelect: 6, nNeighbors: 5, nIterations: 48, randomState: 123);
            outRef = slow.FitTransform(xD, contY);
            weightsRef = slow.FeatureWeights;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(weightsRef, fast.FeatureWeights, 1e-9);

        var (xF, contYF, _, _) = ToFloat(xD, contY, contY, contY);
        var fastF = new RReliefF<float>(nFeaturesToSelect: 6, nNeighbors: 5, nIterations: 48, randomState: 123);
        var outFastF = fastF.FitTransform(xF, contYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new RReliefF<float>(nFeaturesToSelect: 6, nNeighbors: 5, nIterations: 48, randomState: 123);
            outRefF = slowF.FitTransform(xF, contYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void SURF_FitTransform_Parity()
    {
        var (xD, _, clsY, _) = MakeDataDouble(96, 16, 4702);
        var fast = new SURF<double>(nFeaturesToSelect: 6, distanceThreshold: 0.9);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? weightsRef;
        using (new GradientTape<double>())
        {
            var slow = new SURF<double>(nFeaturesToSelect: 6, distanceThreshold: 0.9);
            outRef = slow.FitTransform(xD, clsY);
            weightsRef = slow.FeatureWeights;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(weightsRef, fast.FeatureWeights, 1e-9);

        var (xF, _, clsYF, _) = ToFloat(xD, clsY, clsY, clsY);
        var fastF = new SURF<float>(nFeaturesToSelect: 6, distanceThreshold: 0.9);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new SURF<float>(nFeaturesToSelect: 6, distanceThreshold: 0.9);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void MultiSURF_FitTransform_Parity()
    {
        var (xD, _, clsY, _) = MakeDataDouble(96, 16, 4703);
        var fast = new MultiSURF<double>(nFeaturesToSelect: 6);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? weightsRef;
        using (new GradientTape<double>())
        {
            var slow = new MultiSURF<double>(nFeaturesToSelect: 6);
            outRef = slow.FitTransform(xD, clsY);
            weightsRef = slow.FeatureWeights;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(weightsRef, fast.FeatureWeights, 1e-9);

        var (xF, _, clsYF, _) = ToFloat(xD, clsY, clsY, clsY);
        var fastF = new MultiSURF<float>(nFeaturesToSelect: 6);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new MultiSURF<float>(nFeaturesToSelect: 6);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void WelchTTest_FitTransform_Parity()
    {
        var (xD, _, _, binY) = MakeDataDouble(128, 20, 4704);
        var fast = new StatisticalWelchTTestDouble(nFeaturesToSelect: 8);
        var outFast = fast.FitTransform(xD, binY);

        Matrix<double> outRef;
        Vector<double>? tRef;
        Vector<double>? pRef;
        Vector<double>? dfRef;
        using (new GradientTape<double>())
        {
            var slow = new StatisticalWelchTTestDouble(nFeaturesToSelect: 8);
            outRef = slow.FitTransform(xD, binY);
            tRef = slow.TStatistics;
            pRef = slow.PValues;
            dfRef = slow.DegreesOfFreedom;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(tRef, fast.TStatistics, 1e-9);
        AssertVectorClose(pRef, fast.PValues, 1e-9);
        AssertVectorClose(dfRef, fast.DegreesOfFreedom, 1e-9);

        var (xF, _, _, binYF) = ToFloat(xD, binY, binY, binY);
        var fastF = new StatisticalWelchTTestFloat(nFeaturesToSelect: 8);
        var outFastF = fastF.FitTransform(xF, binYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new StatisticalWelchTTestFloat(nFeaturesToSelect: 8);
            outRefF = slowF.FitTransform(xF, binYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void StudentTTest_FitTransform_Parity()
    {
        var (xD, _, _, binY) = MakeDataDouble(128, 20, 4705);
        foreach (bool eqVar in new[] { true, false })
        {
            var fast = new StudentTTest<double>(nFeaturesToSelect: 8, equalVariances: eqVar);
            var outFast = fast.FitTransform(xD, binY);

            Matrix<double> outRef;
            Vector<double>? tRef;
            Vector<double>? pRef;
            using (new GradientTape<double>())
            {
                var slow = new StudentTTest<double>(nFeaturesToSelect: 8, equalVariances: eqVar);
                outRef = slow.FitTransform(xD, binY);
                tRef = slow.TStatistics;
                pRef = slow.PValues;
            }
            AssertMatrixClose(outRef, outFast, 1e-12);
            AssertVectorClose(tRef, fast.TStatistics, 1e-9);
            AssertVectorClose(pRef, fast.PValues, 1e-9);
        }

        var (xF, _, _, binYF) = ToFloat(xD, binY, binY, binY);
        var fastF = new StudentTTest<float>(nFeaturesToSelect: 8, equalVariances: true);
        var outFastF = fastF.FitTransform(xF, binYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new StudentTTest<float>(nFeaturesToSelect: 8, equalVariances: true);
            outRefF = slowF.FitTransform(xF, binYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void FRegression_FitTransform_Parity()
    {
        var (xD, contY, _, _) = MakeDataDouble(128, 20, 4706);
        var fast = new FRegression<double>(nFeaturesToSelect: 8, pValueThreshold: 0.05);
        var outFast = fast.FitTransform(xD, contY);

        Matrix<double> outRef;
        Vector<double>? fRef;
        Vector<double>? pRef;
        Vector<double>? r2Ref;
        using (new GradientTape<double>())
        {
            var slow = new FRegression<double>(nFeaturesToSelect: 8, pValueThreshold: 0.05);
            outRef = slow.FitTransform(xD, contY);
            fRef = slow.FStatistics;
            pRef = slow.PValues;
            r2Ref = slow.RSquaredValues;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(fRef, fast.FStatistics, 1e-8);
        AssertVectorClose(pRef, fast.PValues, 1e-9);
        AssertVectorClose(r2Ref, fast.RSquaredValues, 1e-9);

        var (xF, contYF, _, _) = ToFloat(xD, contY, contY, contY);
        var fastF = new FRegression<float>(nFeaturesToSelect: 8, pValueThreshold: 0.05);
        var outFastF = fastF.FitTransform(xF, contYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new FRegression<float>(nFeaturesToSelect: 8, pValueThreshold: 0.05);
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
    public void Wave47_Benchmarks_Report()
    {
        var (xSmall, contYSmall, clsYSmall, _) = MakeDataDouble(160, 24, 4798);
        var (xBig, contYBig, _, binYBig) = MakeDataDouble(512, 32, 4799);

        var r1 = Bench(() => new RReliefF<double>(nFeaturesToSelect: 10, nNeighbors: 8, nIterations: 64, randomState: 42).FitTransform(xSmall, contYSmall));
        _output.WriteLine($"WAVE47_BENCH|RReliefF.FitTransform|{r1.MedianMs:F4}|{r1.AllocBytes}");

        var r2 = Bench(() => new SURF<double>(nFeaturesToSelect: 10, distanceThreshold: 0.9).FitTransform(xSmall, clsYSmall));
        _output.WriteLine($"WAVE47_BENCH|SURF.FitTransform|{r2.MedianMs:F4}|{r2.AllocBytes}");

        var r3 = Bench(() => new MultiSURF<double>(nFeaturesToSelect: 10).FitTransform(xSmall, clsYSmall));
        _output.WriteLine($"WAVE47_BENCH|MultiSURF.FitTransform|{r3.MedianMs:F4}|{r3.AllocBytes}");

        var r4 = Bench(() => new StatisticalWelchTTestDouble(nFeaturesToSelect: 10).FitTransform(xBig, binYBig));
        _output.WriteLine($"WAVE47_BENCH|WelchTTest.FitTransform|{r4.MedianMs:F4}|{r4.AllocBytes}");

        var r5 = Bench(() => new StudentTTest<double>(nFeaturesToSelect: 10, equalVariances: true).FitTransform(xBig, binYBig));
        _output.WriteLine($"WAVE47_BENCH|StudentTTest.FitTransform|{r5.MedianMs:F4}|{r5.AllocBytes}");

        var r6 = Bench(() => new FRegression<double>(nFeaturesToSelect: 10, pValueThreshold: 0.05).FitTransform(xBig, contYBig));
        _output.WriteLine($"WAVE47_BENCH|FRegression.FitTransform|{r6.MedianMs:F4}|{r6.AllocBytes}");
    }
}

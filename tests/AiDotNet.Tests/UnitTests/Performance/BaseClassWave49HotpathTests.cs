using System;
using System.Diagnostics;
using UnivariateWelchTTestDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.WelchTTest<double>;
using UnivariateWelchTTestFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.WelchTTest<float>;
using AiDotNet.Tests.Helpers;
using AiDotNet.Preprocessing.FeatureSelection.Filter;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Spectral;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Statistical;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave49HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave49HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> ContY, Vector<double> BinY) MakeDataDouble(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var contY = new Vector<double>(rows);
        var binY = new Vector<double>(rows);

        for (int i = 0; i < rows; i++)
        {
            int b = i % 2;
            binY[i] = b;
            double yAcc = 0.0;
            for (int j = 0; j < cols; j++)
            {
                double val = (rng.NextDouble() - 0.5) * 4.0;
                if (j == 0) val += b * 2.5;
                else if (j == 1) val += b * 1.5;
                else if (j == 2) val = 4.0; // constant column
                x[i, j] = val;
                if (j < 4) yAcc += val * (j + 1) * 0.5;
            }
            contY[i] = yAcc + (rng.NextDouble() - 0.5) * 0.2;
        }
        return (x, contY, binY);
    }

    private static (Matrix<float> X, Vector<float> ContY, Vector<float> BinY) ToFloat(
        Matrix<double> x, Vector<double> contY, Vector<double> binY)
    {
        var xf = new Matrix<float>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
            for (int j = 0; j < x.Columns; j++)
                xf[i, j] = (float)x[i, j];
        var cf = new Vector<float>(contY.Length);
        var bf = new Vector<float>(binY.Length);
        for (int i = 0; i < contY.Length; i++)
        {
            cf[i] = (float)contY[i];
            bf[i] = (float)binY[i];
        }
        return (xf, cf, bf);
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
    public void CorrelationBasedFS_FitTransform_Parity()
    {
        var (xD, contY, _) = MakeDataDouble(128, 20, 4901);
        var fast = new CorrelationBasedFS<double>(nFeaturesToSelect: 8);
        var outFast = fast.FitTransform(xD, contY);

        Matrix<double> outRef;
        Vector<double>? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new CorrelationBasedFS<double>(nFeaturesToSelect: 8);
            outRef = slow.FitTransform(xD, contY);
            scoresRef = slow.FeatureScores;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(scoresRef, fast.FeatureScores, 1e-9);

        var (xF, contYF, _) = ToFloat(xD, contY, contY);
        var fastF = new CorrelationBasedFS<float>(nFeaturesToSelect: 8);
        var outFastF = fastF.FitTransform(xF, contYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new CorrelationBasedFS<float>(nFeaturesToSelect: 8);
            outRefF = slowF.FitTransform(xF, contYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void CFS_FitTransform_Parity()
    {
        var (xD, contY, _) = MakeDataDouble(128, 20, 4902);
        var fast = new CFS<double>(nFeaturesToSelect: 8);
        var outFast = fast.FitTransform(xD, contY);

        Matrix<double> outRef;
        Vector<double>? corrRef;
        using (new GradientTape<double>())
        {
            var slow = new CFS<double>(nFeaturesToSelect: 8);
            outRef = slow.FitTransform(xD, contY);
            corrRef = slow.FeatureClassCorrelations;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(corrRef, fast.FeatureClassCorrelations, 1e-9);

        var (xF, contYF, _) = ToFloat(xD, contY, contY);
        var fastF = new CFS<float>(nFeaturesToSelect: 8);
        var outFastF = fastF.FitTransform(xF, contYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new CFS<float>(nFeaturesToSelect: 8);
            outRefF = slowF.FitTransform(xF, contYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void LaplacianScore_FitTransform_Parity()
    {
        var (xD, _, _) = MakeDataDouble(96, 16, 4903);
        for (int i = 0; i < xD.Rows; i++) xD[i, 2] += i * 0.01;
        var fast = new LaplacianScore<double>(nFeaturesToSelect: 6, nNeighbors: 5, kernelWidth: 2.0);
        var outFast = fast.FitTransform(xD);

        Matrix<double> outRef;
        Vector<double>? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new LaplacianScore<double>(nFeaturesToSelect: 6, nNeighbors: 5, kernelWidth: 2.0);
            outRef = slow.FitTransform(xD);
            scoresRef = slow.LaplacianScores;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(scoresRef, fast.LaplacianScores, 1e-9);

        var (xF, _, _) = ToFloat(xD, new Vector<double>(96), new Vector<double>(96));
        var fastF = new LaplacianScore<float>(nFeaturesToSelect: 6, nNeighbors: 5, kernelWidth: 2.0);
        var outFastF = fastF.FitTransform(xF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new LaplacianScore<float>(nFeaturesToSelect: 6, nNeighbors: 5, kernelWidth: 2.0);
            outRefF = slowF.FitTransform(xF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void UnivariateWelchTTest_FitTransform_Parity()
    {
        var (xD, _, binY) = MakeDataDouble(128, 20, 4904);
        var fast = new UnivariateWelchTTestDouble(nFeaturesToSelect: 8, pValueThreshold: 0.05);
        var outFast = fast.FitTransform(xD, binY);

        Matrix<double> outRef;
        Vector<double>? tRef;
        Vector<double>? pRef;
        Vector<double>? dfRef;
        using (new GradientTape<double>())
        {
            var slow = new UnivariateWelchTTestDouble(nFeaturesToSelect: 8, pValueThreshold: 0.05);
            outRef = slow.FitTransform(xD, binY);
            tRef = slow.TStatistics;
            pRef = slow.PValues;
            dfRef = slow.DegreesOfFreedom;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(tRef, fast.TStatistics, 1e-9);
        AssertVectorClose(pRef, fast.PValues, 1e-9);
        AssertVectorClose(dfRef, fast.DegreesOfFreedom, 1e-9);

        var (xF, _, binYF) = ToFloat(xD, binY, binY);
        var fastF = new UnivariateWelchTTestFloat(nFeaturesToSelect: 8, pValueThreshold: 0.05);
        var outFastF = fastF.FitTransform(xF, binYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new UnivariateWelchTTestFloat(nFeaturesToSelect: 8, pValueThreshold: 0.05);
            outRefF = slowF.FitTransform(xF, binYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void TTestSelector_FitTransform_Parity()
    {
        var (xD, _, binY) = MakeDataDouble(128, 20, 4905);
        var fast = new TTestSelector<double>(nFeaturesToSelect: 8);
        var outFast = fast.FitTransform(xD, binY);

        Matrix<double> outRef;
        Vector<double>? tRef;
        Vector<double>? pRef;
        using (new GradientTape<double>())
        {
            var slow = new TTestSelector<double>(nFeaturesToSelect: 8);
            outRef = slow.FitTransform(xD, binY);
            tRef = slow.TStatistics;
            pRef = slow.PValues;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        AssertVectorClose(tRef, fast.TStatistics, 1e-9);
        AssertVectorClose(pRef, fast.PValues, 1e-9);

        var (xF, _, binYF) = ToFloat(xD, binY, binY);
        var fastF = new TTestSelector<float>(nFeaturesToSelect: 8);
        var outFastF = fastF.FitTransform(xF, binYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new TTestSelector<float>(nFeaturesToSelect: 8);
            outRefF = slowF.FitTransform(xF, binYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void EntropyBasedSelection_FitTransform_Parity()
    {
        var (xD, _, _) = MakeDataDouble(128, 20, 4906);
        var fast = new EntropyBasedSelection<double>(nFeaturesToSelect: 8, nBins: 10, minEntropyRatio: 0.1);
        var outFast = fast.FitTransform(xD);

        Matrix<double> outRef;
        double[]? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new EntropyBasedSelection<double>(nFeaturesToSelect: 8, nBins: 10, minEntropyRatio: 0.1);
            outRef = slow.FitTransform(xD);
            scoresRef = slow.EntropyScores;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        Assert.NotNull(scoresRef);
        Assert.NotNull(fast.EntropyScores);
        for (int j = 0; j < scoresRef.Length; j++)
            Assert.True(Math.Abs(scoresRef[j] - fast.EntropyScores[j]) <= 1e-12);

        var (xF, _, _) = ToFloat(xD, new Vector<double>(128), new Vector<double>(128));
        var fastF = new EntropyBasedSelection<float>(nFeaturesToSelect: 8, nBins: 10, minEntropyRatio: 0.1);
        var outFastF = fastF.FitTransform(xF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new EntropyBasedSelection<float>(nFeaturesToSelect: 8, nBins: 10, minEntropyRatio: 0.1);
            outRefF = slowF.FitTransform(xF);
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
    public void Wave49_Benchmarks_Report()
    {
        var (xSmall, _, _) = MakeDataDouble(160, 24, 4998);
        var (xBig, contYBig, binYBig) = MakeDataDouble(512, 32, 4999);

        var r1 = Bench(() => new CorrelationBasedFS<double>(nFeaturesToSelect: 10).FitTransform(xBig, contYBig));
        _output.WriteLine($"WAVE49_BENCH|CorrelationBasedFS.FitTransform|{r1.MedianMs:F4}|{r1.AllocBytes}");

        var r2 = Bench(() => new CFS<double>(nFeaturesToSelect: 10).FitTransform(xBig, contYBig));
        _output.WriteLine($"WAVE49_BENCH|CFS.FitTransform|{r2.MedianMs:F4}|{r2.AllocBytes}");

        var r3 = Bench(() => new LaplacianScore<double>(nFeaturesToSelect: 10, nNeighbors: 8, kernelWidth: 2.0).FitTransform(xSmall));
        _output.WriteLine($"WAVE49_BENCH|LaplacianScore.FitTransform|{r3.MedianMs:F4}|{r3.AllocBytes}");

        var r4 = Bench(() => new UnivariateWelchTTestDouble(nFeaturesToSelect: 10, pValueThreshold: 0.05).FitTransform(xBig, binYBig));
        _output.WriteLine($"WAVE49_BENCH|UnivariateWelchTTest.FitTransform|{r4.MedianMs:F4}|{r4.AllocBytes}");

        var r5 = Bench(() => new TTestSelector<double>(nFeaturesToSelect: 10).FitTransform(xBig, binYBig));
        _output.WriteLine($"WAVE49_BENCH|TTestSelector.FitTransform|{r5.MedianMs:F4}|{r5.AllocBytes}");

        var r6 = Bench(() => new EntropyBasedSelection<double>(nFeaturesToSelect: 10, nBins: 10, minEntropyRatio: 0.1).FitTransform(xBig));
        _output.WriteLine($"WAVE49_BENCH|EntropyBasedSelection.FitTransform|{r6.MedianMs:F4}|{r6.AllocBytes}");
    }
}

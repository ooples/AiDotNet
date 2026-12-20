using System;
using System.Diagnostics;
using AiDotNet.Tests.Helpers;
using AiDotNet.Preprocessing.ImbalancedLearning;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave44HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave44HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> Y) MakeImbalancedDouble(int rows, int cols, int minorityCount, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            bool isMin = i < minorityCount;
            y[i] = isMin ? 1.0 : 0.0;
            double shift = isMin ? 0.5 : 0.0;
            for (int j = 0; j < cols; j++)
            {
                x[i, j] = rng.NextDouble() * 4.0 + shift;
            }
        }
        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> Y) ToFloat(Matrix<double> mx, Vector<double> vy)
    {
        var fx = new Matrix<float>(mx.Rows, mx.Columns);
        for (int i = 0; i < mx.Rows; i++)
            for (int j = 0; j < mx.Columns; j++)
                fx[i, j] = (float)mx[i, j];
        var fy = new Vector<float>(vy.Length);
        for (int i = 0; i < vy.Length; i++) fy[i] = (float)vy[i];
        return (fx, fy);
    }

    private static void AssertLabelsEqual<TLabel>(Vector<TLabel> expected, Vector<TLabel> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], actual[i]);
    }

    private static void AssertMatrixClose(Matrix<double> expected, Matrix<double> actual, double tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
            for (int j = 0; j < expected.Columns; j++)
                Assert.True(Math.Abs(expected[i, j] - actual[i, j]) <= tol,
                    $"Mismatch at [{i},{j}]: expected {expected[i, j]}, actual {actual[i, j]}");
    }

    private static void AssertMatrixClose(Matrix<float> expected, Matrix<float> actual, float tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
            for (int j = 0; j < expected.Columns; j++)
                Assert.True(Math.Abs(expected[i, j] - actual[i, j]) <= tol,
                    $"Mismatch at [{i},{j}]: expected {expected[i, j]}, actual {actual[i, j]}");
    }

    [Fact]
    public void ADASYN_Resample_Parity()
    {
        var (xD, yD) = MakeImbalancedDouble(120, 6, 30, 4401);
        var fast = new ADASYN<double>(samplingStrategy: 1.0, kNeighbors: 5, seed: 42);
        var (rxFast, ryFast) = fast.Resample(xD, yD);

        Matrix<double> rxRef;
        Vector<double> ryRef;
        using (new GradientTape<double>())
        {
            var slow = new ADASYN<double>(samplingStrategy: 1.0, kNeighbors: 5, seed: 42);
            (rxRef, ryRef) = slow.Resample(xD, yD);
        }
        AssertMatrixClose(rxRef, rxFast, 1e-11);
        Assert.Equal(ryRef.Length, ryFast.Length);
        AssertLabelsEqual(ryRef, ryFast);

        var (xF, yF) = ToFloat(xD, yD);
        var fastF = new ADASYN<float>(samplingStrategy: 1.0, kNeighbors: 5, seed: 42);
        var (rxFastF, ryFastF) = fastF.Resample(xF, yF);
        Matrix<float> rxRefF;
        Vector<float> ryRefF;
        using (new GradientTape<float>())
        {
            var slowF = new ADASYN<float>(samplingStrategy: 1.0, kNeighbors: 5, seed: 42);
            (rxRefF, ryRefF) = slowF.Resample(xF, yF);
        }
        AssertMatrixClose(rxRefF, rxFastF, 1e-5f);
        Assert.Equal(ryRefF.Length, ryFastF.Length);
        AssertLabelsEqual(ryRefF, ryFastF);
    }

    [Fact]
    public void BorderlineSMOTE_Resample_Parity()
    {
        var (xD, yD) = MakeImbalancedDouble(120, 6, 30, 4411);
        foreach (var kind in new[] { BorderlineSMOTEKind.Kind1, BorderlineSMOTEKind.Kind2 })
        {
            var fast = new BorderlineSMOTE<double>(samplingStrategy: 1.0, kNeighbors: 5, mNeighbors: 10, kind: kind, seed: 42);
            var (rxFast, ryFast) = fast.Resample(xD, yD);

            Matrix<double> rxRef;
            Vector<double> ryRef;
            using (new GradientTape<double>())
            {
                var slow = new BorderlineSMOTE<double>(samplingStrategy: 1.0, kNeighbors: 5, mNeighbors: 10, kind: kind, seed: 42);
                (rxRef, ryRef) = slow.Resample(xD, yD);
            }
            AssertMatrixClose(rxRef, rxFast, 1e-11);
            Assert.Equal(ryRef.Length, ryFast.Length);
            AssertLabelsEqual(ryRef, ryFast);
        }

        var (xF, yF) = ToFloat(xD, yD);
        var fastF = new BorderlineSMOTE<float>(samplingStrategy: 1.0, kNeighbors: 5, mNeighbors: 10, kind: BorderlineSMOTEKind.Kind2, seed: 42);
        var (rxFastF, ryFastF) = fastF.Resample(xF, yF);
        Matrix<float> rxRefF;
        Vector<float> ryRefF;
        using (new GradientTape<float>())
        {
            var slowF = new BorderlineSMOTE<float>(samplingStrategy: 1.0, kNeighbors: 5, mNeighbors: 10, kind: BorderlineSMOTEKind.Kind2, seed: 42);
            (rxRefF, ryRefF) = slowF.Resample(xF, yF);
        }
        AssertMatrixClose(rxRefF, rxFastF, 1e-5f);
        Assert.Equal(ryRefF.Length, ryFastF.Length);
        AssertLabelsEqual(ryRefF, ryFastF);
    }

    [Fact]
    public void NearMiss_Resample_Parity()
    {
        var (xD, yD) = MakeImbalancedDouble(120, 6, 30, 4421);
        foreach (var ver in new[] { NearMissVersion.Version1, NearMissVersion.Version2, NearMissVersion.Version3 })
        {
            var fast = new NearMiss<double>(samplingStrategy: 1.0, version: ver, kNeighbors: 3, seed: 42);
            var (rxFast, ryFast) = fast.Resample(xD, yD);

            Matrix<double> rxRef;
            Vector<double> ryRef;
            using (new GradientTape<double>())
            {
                var slow = new NearMiss<double>(samplingStrategy: 1.0, version: ver, kNeighbors: 3, seed: 42);
                (rxRef, ryRef) = slow.Resample(xD, yD);
            }
            AssertMatrixClose(rxRef, rxFast, 1e-12);
            Assert.Equal(ryRef.Length, ryFast.Length);
            AssertLabelsEqual(ryRef, ryFast);
        }

        var (xF, yF) = ToFloat(xD, yD);
        var fastF = new NearMiss<float>(samplingStrategy: 1.0, version: NearMissVersion.Version3, kNeighbors: 3, seed: 42);
        var (rxFastF, ryFastF) = fastF.Resample(xF, yF);
        Matrix<float> rxRefF;
        Vector<float> ryRefF;
        using (new GradientTape<float>())
        {
            var slowF = new NearMiss<float>(samplingStrategy: 1.0, version: NearMissVersion.Version3, kNeighbors: 3, seed: 42);
            (rxRefF, ryRefF) = slowF.Resample(xF, yF);
        }
        AssertMatrixClose(rxRefF, rxFastF, 1e-6f);
        Assert.Equal(ryRefF.Length, ryFastF.Length);
        AssertLabelsEqual(ryRefF, ryFastF);
    }

    [Fact]
    public void RandomOverSampler_Resample_Parity()
    {
        var (xD, yD) = MakeImbalancedDouble(120, 6, 30, 4431);
        var fast = new RandomOverSampler<double>(samplingStrategy: 1.0, seed: 42);
        var (rxFast, ryFast) = fast.Resample(xD, yD);

        Matrix<double> rxRef;
        Vector<double> ryRef;
        using (new GradientTape<double>())
        {
            var slow = new RandomOverSampler<double>(samplingStrategy: 1.0, seed: 42);
            (rxRef, ryRef) = slow.Resample(xD, yD);
        }
        AssertMatrixClose(rxRef, rxFast, 1e-12);
        Assert.Equal(ryRef.Length, ryFast.Length);
        AssertLabelsEqual(ryRef, ryFast);

        var (xF, yF) = ToFloat(xD, yD);
        var fastF = new RandomOverSampler<float>(samplingStrategy: 1.0, seed: 42);
        var (rxFastF, ryFastF) = fastF.Resample(xF, yF);
        Matrix<float> rxRefF;
        Vector<float> ryRefF;
        using (new GradientTape<float>())
        {
            var slowF = new RandomOverSampler<float>(samplingStrategy: 1.0, seed: 42);
            (rxRefF, ryRefF) = slowF.Resample(xF, yF);
        }
        AssertMatrixClose(rxRefF, rxFastF, 1e-6f);
        Assert.Equal(ryRefF.Length, ryFastF.Length);
        AssertLabelsEqual(ryRefF, ryFastF);
    }

    [Fact]
    public void RandomUnderSampler_BaseClass_Parity()
    {
        var (xD, yD) = MakeImbalancedDouble(120, 6, 30, 4441);
        var fast = new RandomUnderSampler<double>(samplingStrategy: 1.0, seed: 42);
        var (rxFast, ryFast) = fast.Resample(xD, yD);

        Matrix<double> rxRef;
        Vector<double> ryRef;
        using (new GradientTape<double>())
        {
            var slow = new RandomUnderSampler<double>(samplingStrategy: 1.0, seed: 42);
            (rxRef, ryRef) = slow.Resample(xD, yD);
        }
        AssertMatrixClose(rxRef, rxFast, 1e-12);
        Assert.Equal(ryRef.Length, ryFast.Length);
        AssertLabelsEqual(ryRef, ryFast);

        var (xF, yF) = ToFloat(xD, yD);
        var fastF = new RandomUnderSampler<float>(samplingStrategy: 1.0, seed: 42);
        var (rxFastF, ryFastF) = fastF.Resample(xF, yF);
        Matrix<float> rxRefF;
        Vector<float> ryRefF;
        using (new GradientTape<float>())
        {
            var slowF = new RandomUnderSampler<float>(samplingStrategy: 1.0, seed: 42);
            (rxRefF, ryRefF) = slowF.Resample(xF, yF);
        }
        AssertMatrixClose(rxRefF, rxFastF, 1e-6f);
        Assert.Equal(ryRefF.Length, ryFastF.Length);
        AssertLabelsEqual(ryRefF, ryFastF);
    }

    [Fact]
    public void BaseClasses_Statistics_Parity()
    {
        var (xD, yD) = MakeImbalancedDouble(100, 4, 25, 4451);
        var ros = new RandomOverSampler<double>(1.0, 42);
        ros.Resample(xD, yD);
        var osStats = ros.GetStatistics();
        Assert.Equal(100, osStats.TotalOriginalSamples);
        Assert.Equal(150, osStats.TotalResampledSamples);
        Assert.Equal(50, osStats.SamplesAddedPerClass[1.0]);

        var rus = new RandomUnderSampler<double>(samplingStrategy: 1.0, seed: 42);
        rus.Resample(xD, yD);
        var usStats = rus.GetStatistics();
        Assert.Equal(100, usStats.TotalOriginalSamples);
        Assert.Equal(50, usStats.TotalResampledSamples);
        Assert.Equal(50, usStats.SamplesRemovedPerClass[0.0]);
    }

    [Fact]
    public void Wave44_Benchmarks_Report()
    {
        var (x, y) = MakeImbalancedDouble(256, 8, 64, 4499);

        Bench("ADASYN.Resample", () => new ADASYN<double>(1.0, 5, 42).Resample(x, y).resampledX.Rows);
        Bench("BorderlineSMOTE.Resample", () => new BorderlineSMOTE<double>(1.0, 5, 10, BorderlineSMOTEKind.Kind1, 42).Resample(x, y).resampledX.Rows);
        Bench("NearMiss1.Resample", () => new NearMiss<double>(1.0, NearMissVersion.Version1, 3, 42).Resample(x, y).resampledX.Rows);
        Bench("NearMiss3.Resample", () => new NearMiss<double>(1.0, NearMissVersion.Version3, 3, 42).Resample(x, y).resampledX.Rows);
        Bench("RandomOverSampler.Resample", () => new RandomOverSampler<double>(1.0, 42).Resample(x, y).resampledX.Rows);
        Bench("RandomUnderSampler.Resample", () => new RandomUnderSampler<double>(samplingStrategy: 1.0, seed: 42).Resample(x, y).resampledX.Rows);
    }

    private void Bench(string name, Func<int> action)
    {
        for (int i = 0; i < 2; i++) _ = action();

        const int runs = 7;
        var times = new double[runs];
        var allocs = new long[runs];
        for (int i = 0; i < runs; i++)
        {
            long allocBefore = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            int res = action();
            long t1 = Stopwatch.GetTimestamp();
            long allocAfter = AllocationMeter.GetAllocatedBytes();
            Assert.True(res > 0);
            times[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            allocs[i] = allocAfter - allocBefore;
        }

        Array.Sort(times);
        Array.Sort(allocs);
        _output.WriteLine($"WAVE44_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }
}

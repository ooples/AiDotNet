using System;
using System.Diagnostics;
using AiDotNet.Tests.Helpers;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Classification;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Distance;
using AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave46HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave46HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> RegY, Vector<double> ClsY, Vector<double> BinY) MakeDataDouble(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var regY = new Vector<double>(rows);
        var clsY = new Vector<double>(rows);
        var binY = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            int cls = i % 3;
            int bin = i % 2;
            clsY[i] = cls;
            binY[i] = bin;
            double yVal = cls * 2.0 + rng.NextDouble();
            regY[i] = yVal;
            for (int j = 0; j < cols; j++)
            {
                double signal = (j % 4 == 0) ? yVal * (0.4 + 0.08 * j) : (j % 4 == 1 ? (bin == 1 ? 2.5 : -2.5) : 0.0);
                x[i, j] = signal + rng.NextDouble() * 3.0 - 1.5;
            }
        }
        return (x, regY, clsY, binY);
    }

    private static (Matrix<float> X, Vector<float> RegY, Vector<float> ClsY, Vector<float> BinY) ToFloat(
        Matrix<double> mx, Vector<double> ry, Vector<double> cy, Vector<double> by)
    {
        var fx = new Matrix<float>(mx.Rows, mx.Columns);
        for (int i = 0; i < mx.Rows; i++)
            for (int j = 0; j < mx.Columns; j++)
                fx[i, j] = (float)mx[i, j];
        var fry = new Vector<float>(ry.Length);
        var fcy = new Vector<float>(cy.Length);
        var fby = new Vector<float>(by.Length);
        for (int i = 0; i < ry.Length; i++)
        {
            fry[i] = (float)ry[i];
            fcy[i] = (float)cy[i];
            fby[i] = (float)by[i];
        }
        return (fx, fry, fcy, fby);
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
    public void MutualInfoClassification_FitTransform_Parity()
    {
        var (xD, _, clsY, _) = MakeDataDouble(128, 20, 4601);
        var fast = new MutualInfoClassification<double>(nFeaturesToSelect: 8, nBins: 8);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new MutualInfoClassification<double>(nFeaturesToSelect: 8, nBins: 8);
            outRef = slow.FitTransform(xD, clsY);
            scoresRef = slow.MIScores;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        Assert.NotNull(scoresRef);
        Assert.NotNull(fast.MIScores);
        for (int j = 0; j < scoresRef.Length; j++)
            Assert.True(Math.Abs(scoresRef[j] - fast.MIScores[j]) <= 1e-10);

        var (xF, _, clsYF, _) = ToFloat(xD, clsY, clsY, clsY);
        var fastF = new MutualInfoClassification<float>(nFeaturesToSelect: 8, nBins: 8);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new MutualInfoClassification<float>(nFeaturesToSelect: 8, nBins: 8);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void DistanceCorrelation_FitTransform_Parity()
    {
        var (xD, regY, _, _) = MakeDataDouble(96, 16, 4611);
        var fast = new DistanceCorrelation<double>(nFeaturesToSelect: 6);
        var outFast = fast.FitTransform(xD, regY);

        Matrix<double> outRef;
        Vector<double>? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new DistanceCorrelation<double>(nFeaturesToSelect: 6);
            outRef = slow.FitTransform(xD, regY);
            scoresRef = slow.DistCorrelations;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        Assert.NotNull(scoresRef);
        Assert.NotNull(fast.DistCorrelations);
        for (int j = 0; j < scoresRef.Length; j++)
            Assert.True(Math.Abs(scoresRef[j] - fast.DistCorrelations[j]) <= 1e-10);

        var (xF, regYF, _, _) = ToFloat(xD, regY, regY, regY);
        var fastF = new DistanceCorrelation<float>(nFeaturesToSelect: 6);
        var outFastF = fastF.FitTransform(xF, regYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new DistanceCorrelation<float>(nFeaturesToSelect: 6);
            outRefF = slowF.FitTransform(xF, regYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void PointBiserial_FitTransform_Parity()
    {
        var (xD, _, _, binY) = MakeDataDouble(128, 20, 4621);
        var fast = new PointBiserial<double>(nFeaturesToSelect: 8);
        var outFast = fast.FitTransform(xD, binY);

        Matrix<double> outRef;
        Vector<double>? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new PointBiserial<double>(nFeaturesToSelect: 8);
            outRef = slow.FitTransform(xD, binY);
            scoresRef = slow.Correlations;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        Assert.NotNull(scoresRef);
        Assert.NotNull(fast.Correlations);
        for (int j = 0; j < scoresRef.Length; j++)
            Assert.True(Math.Abs(scoresRef[j] - fast.Correlations[j]) <= 1e-10);

        var (xF, _, _, binYF) = ToFloat(xD, binY, binY, binY);
        var fastF = new PointBiserial<float>(nFeaturesToSelect: 8);
        var outFastF = fastF.FitTransform(xF, binYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new PointBiserial<float>(nFeaturesToSelect: 8);
            outRefF = slowF.FitTransform(xF, binYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void ReliefF_FitTransform_Parity()
    {
        var (xD, _, clsY, _) = MakeDataDouble(96, 12, 4631);
        var fast = new ReliefF<double>(nFeaturesToSelect: 6, nNeighbors: 5, nIterations: 48, randomState: 42);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? weightsRef;
        using (new GradientTape<double>())
        {
            var slow = new ReliefF<double>(nFeaturesToSelect: 6, nNeighbors: 5, nIterations: 48, randomState: 42);
            outRef = slow.FitTransform(xD, clsY);
            weightsRef = slow.FeatureWeights;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        Assert.NotNull(weightsRef);
        Assert.NotNull(fast.FeatureWeights);
        for (int j = 0; j < weightsRef.Length; j++)
            Assert.True(Math.Abs(weightsRef[j] - fast.FeatureWeights[j]) <= 1e-10);

        var (xF, _, clsYF, _) = ToFloat(xD, clsY, clsY, clsY);
        var fastF = new ReliefF<float>(nFeaturesToSelect: 6, nNeighbors: 5, nIterations: 48, randomState: 42);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new ReliefF<float>(nFeaturesToSelect: 6, nNeighbors: 5, nIterations: 48, randomState: 42);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void InformationGain_FitTransform_Parity()
    {
        var (xD, _, clsY, _) = MakeDataDouble(128, 20, 4641);
        var fast = new InformationGain<double>(nFeaturesToSelect: 8, nBins: 8);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new InformationGain<double>(nFeaturesToSelect: 8, nBins: 8);
            outRef = slow.FitTransform(xD, clsY);
            scoresRef = slow.InformationGains;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        Assert.NotNull(scoresRef);
        Assert.NotNull(fast.InformationGains);
        for (int j = 0; j < scoresRef.Length; j++)
            Assert.True(Math.Abs(scoresRef[j] - fast.InformationGains[j]) <= 1e-10);

        var (xF, _, clsYF, _) = ToFloat(xD, clsY, clsY, clsY);
        var fastF = new InformationGain<float>(nFeaturesToSelect: 8, nBins: 8);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new InformationGain<float>(nFeaturesToSelect: 8, nBins: 8);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void SymmetricUncertainty_FitTransform_Parity()
    {
        var (xD, _, clsY, _) = MakeDataDouble(128, 20, 4651);
        var fast = new SymmetricUncertainty<double>(nFeaturesToSelect: 8, nBins: 8);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new SymmetricUncertainty<double>(nFeaturesToSelect: 8, nBins: 8);
            outRef = slow.FitTransform(xD, clsY);
            scoresRef = slow.SUScores;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        Assert.NotNull(scoresRef);
        Assert.NotNull(fast.SUScores);
        for (int j = 0; j < scoresRef.Length; j++)
            Assert.True(Math.Abs(scoresRef[j] - fast.SUScores[j]) <= 1e-10);

        var (xF, _, clsYF, _) = ToFloat(xD, clsY, clsY, clsY);
        var fastF = new SymmetricUncertainty<float>(nFeaturesToSelect: 8, nBins: 8);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new SymmetricUncertainty<float>(nFeaturesToSelect: 8, nBins: 8);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void Wave46_Benchmarks_Report()
    {
        var (x, _, clsY, binY) = MakeDataDouble(512, 32, 4690);
        var (dx, dRegY, dClsY, _) = MakeDataDouble(160, 20, 4691);

        Bench("MutualInfoClassification.FitTransform", () => new MutualInfoClassification<double>(10, 10).FitTransform(x, clsY));
        Bench("DistanceCorrelation.FitTransform", () => new DistanceCorrelation<double>(10).FitTransform(dx, dRegY));
        Bench("PointBiserial.FitTransform", () => new PointBiserial<double>(10).FitTransform(x, binY));
        Bench("ReliefF.FitTransform", () => new ReliefF<double>(10, 5, 80, 42).FitTransform(dx, dClsY));
        Bench("InformationGain.FitTransform", () => new InformationGain<double>(10, 10).FitTransform(x, clsY));
        Bench("SymmetricUncertainty.FitTransform", () => new SymmetricUncertainty<double>(10, 10).FitTransform(x, clsY));
    }

    private void Bench(string name, Func<Matrix<double>> action)
    {
        for (int i = 0; i < 2; i++) _ = action();

        const int runs = 7;
        var times = new double[runs];
        var allocs = new long[runs];
        for (int i = 0; i < runs; i++)
        {
            long allocBefore = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            var res = action();
            long t1 = Stopwatch.GetTimestamp();
            long allocAfter = AllocationMeter.GetAllocatedBytes();
            Assert.True(res.Rows > 0);
            times[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            allocs[i] = allocAfter - allocBefore;
        }

        Array.Sort(times);
        Array.Sort(allocs);
        _output.WriteLine($"WAVE46_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }
}

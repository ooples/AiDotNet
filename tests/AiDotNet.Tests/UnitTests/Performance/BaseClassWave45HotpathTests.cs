using System;
using System.Diagnostics;
using AiDotNet.Tests.Helpers;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Classification;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Distance;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave45HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave45HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> RegY, Vector<double> ClsY) MakeDataDouble(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var regY = new Vector<double>(rows);
        var clsY = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            int cls = i % 3;
            clsY[i] = cls;
            double yVal = cls * 2.5 + rng.NextDouble();
            regY[i] = yVal;
            for (int j = 0; j < cols; j++)
            {
                double signal = (j % 4 == 0) ? yVal * (0.5 + 0.1 * j) : (j % 4 == 1 ? -yVal * 0.3 : 0.0);
                x[i, j] = signal + rng.NextDouble() * 4.0 - 2.0;
            }
        }
        return (x, regY, clsY);
    }

    private static (Matrix<float> X, Vector<float> RegY, Vector<float> ClsY) ToFloat(Matrix<double> mx, Vector<double> ry, Vector<double> cy)
    {
        var fx = new Matrix<float>(mx.Rows, mx.Columns);
        for (int i = 0; i < mx.Rows; i++)
            for (int j = 0; j < mx.Columns; j++)
                fx[i, j] = (float)mx[i, j];
        var fry = new Vector<float>(ry.Length);
        var fcy = new Vector<float>(cy.Length);
        for (int i = 0; i < ry.Length; i++)
        {
            fry[i] = (float)ry[i];
            fcy[i] = (float)cy[i];
        }
        return (fx, fry, fcy);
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
    public void PearsonCorrelation_FitTransform_Parity()
    {
        var (xD, regY, _) = MakeDataDouble(128, 20, 4501);
        var fast = new PearsonCorrelation<double>(nFeaturesToSelect: 8, useAbsoluteValue: true);
        var outFast = fast.FitTransform(xD, regY);

        Matrix<double> outRef;
        double[]? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new PearsonCorrelation<double>(nFeaturesToSelect: 8, useAbsoluteValue: true);
            outRef = slow.FitTransform(xD, regY);
            scoresRef = slow.CorrelationScores;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        Assert.NotNull(scoresRef);
        Assert.NotNull(fast.CorrelationScores);
        for (int j = 0; j < scoresRef.Length; j++)
            Assert.True(Math.Abs(scoresRef[j] - fast.CorrelationScores[j]) <= 1e-11);

        var (xF, regYF, _) = ToFloat(xD, regY, regY);
        var fastF = new PearsonCorrelation<float>(nFeaturesToSelect: 8, useAbsoluteValue: false);
        var outFastF = fastF.FitTransform(xF, regYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new PearsonCorrelation<float>(nFeaturesToSelect: 8, useAbsoluteValue: false);
            outRefF = slowF.FitTransform(xF, regYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-6f);
    }

    [Fact]
    public void SpearmanCorrelation_FitTransform_Parity()
    {
        var (xD, regY, _) = MakeDataDouble(128, 20, 4511);
        var fast = new SpearmanCorrelation<double>(nFeaturesToSelect: 8);
        var outFast = fast.FitTransform(xD, regY);

        Matrix<double> outRef;
        Vector<double>? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new SpearmanCorrelation<double>(nFeaturesToSelect: 8);
            outRef = slow.FitTransform(xD, regY);
            scoresRef = slow.CorrelationScores;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        Assert.NotNull(scoresRef);
        Assert.NotNull(fast.CorrelationScores);
        for (int j = 0; j < scoresRef.Length; j++)
            Assert.True(Math.Abs(scoresRef[j] - fast.CorrelationScores[j]) <= 1e-11);

        var (xF, regYF, _) = ToFloat(xD, regY, regY);
        var fastF = new SpearmanCorrelation<float>(nFeaturesToSelect: 8);
        var outFastF = fastF.FitTransform(xF, regYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new SpearmanCorrelation<float>(nFeaturesToSelect: 8);
            outRefF = slowF.FitTransform(xF, regYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void KendallCorrelation_FitTransform_Parity()
    {
        var (xD, regY, _) = MakeDataDouble(96, 16, 4521);
        var fast = new KendallCorrelation<double>(nFeaturesToSelect: 6);
        var outFast = fast.FitTransform(xD, regY);

        Matrix<double> outRef;
        Vector<double>? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new KendallCorrelation<double>(nFeaturesToSelect: 6);
            outRef = slow.FitTransform(xD, regY);
            scoresRef = slow.TauScores;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        Assert.NotNull(scoresRef);
        Assert.NotNull(fast.TauScores);
        for (int j = 0; j < scoresRef.Length; j++)
            Assert.True(Math.Abs(scoresRef[j] - fast.TauScores[j]) <= 1e-11);

        var (xF, regYF, _) = ToFloat(xD, regY, regY);
        var fastF = new KendallCorrelation<float>(nFeaturesToSelect: 6);
        var outFastF = fastF.FitTransform(xF, regYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new KendallCorrelation<float>(nFeaturesToSelect: 6);
            outRefF = slowF.FitTransform(xF, regYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void FClassification_FitTransform_Parity()
    {
        var (xD, _, clsY) = MakeDataDouble(128, 20, 4531);
        var fast = new FClassification<double>(nFeaturesToSelect: 8);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new FClassification<double>(nFeaturesToSelect: 8);
            outRef = slow.FitTransform(xD, clsY);
            scoresRef = slow.FScores;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        Assert.NotNull(scoresRef);
        Assert.NotNull(fast.FScores);
        for (int j = 0; j < scoresRef.Length; j++)
            Assert.True(Math.Abs(scoresRef[j] - fast.FScores[j]) <= 1e-10);

        var (xF, _, clsYF) = ToFloat(xD, clsY, clsY);
        var fastF = new FClassification<float>(nFeaturesToSelect: 8);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new FClassification<float>(nFeaturesToSelect: 8);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void ChiSquare_FitTransform_Parity()
    {
        var (xD, _, clsY) = MakeDataDouble(128, 20, 4541);
        var fast = new ChiSquare<double>(nFeaturesToSelect: 8, nBins: 8);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new ChiSquare<double>(nFeaturesToSelect: 8, nBins: 8);
            outRef = slow.FitTransform(xD, clsY);
            scoresRef = slow.ChiSquareScores;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        Assert.NotNull(scoresRef);
        Assert.NotNull(fast.ChiSquareScores);
        for (int j = 0; j < scoresRef.Length; j++)
            Assert.True(Math.Abs(scoresRef[j] - fast.ChiSquareScores[j]) <= 1e-10);

        var (xF, _, clsYF) = ToFloat(xD, clsY, clsY);
        var fastF = new ChiSquare<float>(nFeaturesToSelect: 8, nBins: 8);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new ChiSquare<float>(nFeaturesToSelect: 8, nBins: 8);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void FisherScore_FitTransform_Parity()
    {
        var (xD, _, clsY) = MakeDataDouble(128, 20, 4551);
        var fast = new FisherScore<double>(nFeaturesToSelect: 8);
        var outFast = fast.FitTransform(xD, clsY);

        Matrix<double> outRef;
        Vector<double>? scoresRef;
        using (new GradientTape<double>())
        {
            var slow = new FisherScore<double>(nFeaturesToSelect: 8);
            outRef = slow.FitTransform(xD, clsY);
            scoresRef = slow.Scores;
        }
        AssertMatrixClose(outRef, outFast, 1e-12);
        Assert.NotNull(scoresRef);
        Assert.NotNull(fast.Scores);
        for (int j = 0; j < scoresRef.Length; j++)
            Assert.True(Math.Abs(scoresRef[j] - fast.Scores[j]) <= 1e-10);

        var (xF, _, clsYF) = ToFloat(xD, clsY, clsY);
        var fastF = new FisherScore<float>(nFeaturesToSelect: 8);
        var outFastF = fastF.FitTransform(xF, clsYF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new FisherScore<float>(nFeaturesToSelect: 8);
            outRefF = slowF.FitTransform(xF, clsYF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void Wave45_Benchmarks_Report()
    {
        var (x, regY, clsY) = MakeDataDouble(512, 32, 4590);
        var (kx, kRegY, _) = MakeDataDouble(192, 24, 4591);

        Bench("PearsonCorrelation.FitTransform", () => new PearsonCorrelation<double>(10).FitTransform(x, regY));
        Bench("SpearmanCorrelation.FitTransform", () => new SpearmanCorrelation<double>(10).FitTransform(x, regY));
        Bench("KendallCorrelation.FitTransform", () => new KendallCorrelation<double>(10).FitTransform(kx, kRegY));
        Bench("FClassification.FitTransform", () => new FClassification<double>(10).FitTransform(x, clsY));
        Bench("ChiSquare.FitTransform", () => new ChiSquare<double>(10, 10).FitTransform(x, clsY));
        Bench("FisherScore.FitTransform", () => new FisherScore<double>(10).FitTransform(x, clsY));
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
        _output.WriteLine($"WAVE45_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }
}

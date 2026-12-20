using System;
using System.Diagnostics;
using AiDotNet.Tests.Helpers;
using AiDotNet.Preprocessing.FeatureSelection.Filter;
using CorrelationKendallTauDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation.KendallTau<double>;
using CorrelationKendallTauFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation.KendallTau<float>;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Regression;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave59HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave59HotpathTests(ITestOutputHelper output)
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
            double s0 = rng.NextDouble() * 4.0 - 2.0;
            double s1 = rng.NextDouble() * 4.0 - 2.0;
            y[i] = 2.0 * s0 - 1.5 * s1 * s1 + 0.25 * (rng.NextDouble() - 0.5);
            for (int j = 0; j < p; j++)
            {
                if (j == 0) x[i, j] = s0 + 0.05 * (rng.NextDouble() - 0.5);
                else if (j == 1) x[i, j] = s1 + 0.05 * (rng.NextDouble() - 0.5);
                else if (j == 2) x[i, j] = -0.8 * s0 + 0.4 * s1 + 0.1 * (rng.NextDouble() - 0.5);
                else if (j == 3) x[i, j] = 0.5 * s0 + 0.6 * (rng.NextDouble() - 0.5);
                else x[i, j] = rng.NextDouble() * 4.0 - 2.0;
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
                if (j == 0) x[i, j] = cls * 2.0 + (rng.NextDouble() - 0.5) * 1.4;
                else if (j == 1) x[i, j] = -cls * 1.5 + (rng.NextDouble() - 0.5) * 1.8;
                else if (j == 2) x[i, j] = (cls % 2) * 2.5 + (rng.NextDouble() - 0.5) * 1.6;
                else x[i, j] = rng.NextDouble() * 6.0 - 3.0;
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
    public void UnivariateFisherExactTest_FitTransform_Parity()
    {
        var (x, y) = MakeClassificationData(120, 14, 2, 101);
        var fast = new FisherExactTest<double>(nFeaturesToSelect: 5);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new FisherExactTest<double>(nFeaturesToSelect: 5);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.PValues);
        Assert.NotNull(fast.PValues);
        AssertVectorClose(refSel.PValues, fast.PValues, 1e-8);
        Assert.NotNull(refSel.OddsRatios);
        Assert.NotNull(fast.OddsRatios);
        AssertVectorClose(refSel.OddsRatios, fast.OddsRatios, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new FisherExactTest<float>(nFeaturesToSelect: 5);
        var refF = new FisherExactTest<float>(nFeaturesToSelect: 5);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void RegressionMutualInfoRegression_FitTransform_Parity()
    {
        var (x, y) = MakeContinuousData(80, 10, 202);
        var fast = new MutualInfoRegression<double>(nFeaturesToSelect: 4, nNeighbors: 3);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new MutualInfoRegression<double>(nFeaturesToSelect: 4, nNeighbors: 3);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.MIScores);
        Assert.NotNull(fast.MIScores);
        AssertVectorClose(refSel.MIScores, fast.MIScores, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new MutualInfoRegression<float>(nFeaturesToSelect: 4, nNeighbors: 3);
        var refF = new MutualInfoRegression<float>(nFeaturesToSelect: 4, nNeighbors: 3);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void UnivariateMutualInformationRegression_FitTransform_Parity()
    {
        var (x, y) = MakeContinuousData(150, 14, 303);
        var fast = new MutualInformationRegression<double>(nFeaturesToSelect: 5, nBins: 8);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new MutualInformationRegression<double>(nFeaturesToSelect: 5, nBins: 8);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.MutualInfoScores);
        Assert.NotNull(fast.MutualInfoScores);
        AssertVectorClose(refSel.MutualInfoScores, fast.MutualInfoScores, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new MutualInformationRegression<float>(nFeaturesToSelect: 5, nBins: 8);
        var refF = new MutualInformationRegression<float>(nFeaturesToSelect: 5, nBins: 8);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void FilterSymmetricalUncertainty_FitTransform_Parity()
    {
        var (x, y) = MakeClassificationData(150, 14, 4, 404);
        var fast = new SymmetricalUncertainty<double>(nFeaturesToSelect: 5, nBins: 8, minSU: 0.05);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new SymmetricalUncertainty<double>(nFeaturesToSelect: 5, nBins: 8, minSU: 0.05);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.SUValues);
        Assert.NotNull(fast.SUValues);
        AssertVectorClose(refSel.SUValues, fast.SUValues, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new SymmetricalUncertainty<float>(nFeaturesToSelect: 5, nBins: 8, minSU: 0.05);
        var refF = new SymmetricalUncertainty<float>(nFeaturesToSelect: 5, nBins: 8, minSU: 0.05);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void UnivariateMutualInformationClassification_FitTransform_Parity()
    {
        var (x, y) = MakeClassificationData(150, 14, 4, 505);
        var fast = new MutualInformationClassification<double>(nFeaturesToSelect: 5, nBins: 8, discreteFeatures: false);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new MutualInformationClassification<double>(nFeaturesToSelect: 5, nBins: 8, discreteFeatures: false);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.MutualInfoScores);
        Assert.NotNull(fast.MutualInfoScores);
        AssertVectorClose(refSel.MutualInfoScores, fast.MutualInfoScores, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        // Also test discreteFeatures: true
        var xd = new Matrix<double>(150, 10);
        for (int i = 0; i < 150; i++)
            for (int j = 0; j < 10; j++)
                xd[i, j] = Math.Floor(x[i, j]);
        var fastD = new MutualInformationClassification<double>(nFeaturesToSelect: 4, discreteFeatures: true);
        var refD = new MutualInformationClassification<double>(nFeaturesToSelect: 4, discreteFeatures: true);
        fastD.FitTransform(xd, y);
        using (new GradientTape<double>())
            refD.FitTransform(xd, y);
        Assert.Equal(refD.SelectedIndices, fastD.SelectedIndices);
        Assert.NotNull(refD.MutualInfoScores);
        Assert.NotNull(fastD.MutualInfoScores);
        AssertVectorClose(refD.MutualInfoScores, fastD.MutualInfoScores, 1e-8);
    }

    [Fact]
    public void CorrelationKendallTau_FitTransform_Parity()
    {
        var (x, y) = MakeContinuousData(100, 12, 606);
        foreach (bool useTauB in new[] { true, false })
        {
            var fast = new CorrelationKendallTauDouble(nFeaturesToSelect: 5, useTauB: useTauB);
            var fastOut = fast.FitTransform(x, y);

            var refSel = new CorrelationKendallTauDouble(nFeaturesToSelect: 5, useTauB: useTauB);
            Matrix<double> refOut;
            using (new GradientTape<double>())
            {
                refOut = refSel.FitTransform(x, y);
            }

            Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
            Assert.NotNull(refSel.TauScores);
            Assert.NotNull(fast.TauScores);
            AssertVectorClose(refSel.TauScores, fast.TauScores, 1e-8);
            AssertMatrixClose(refOut, fastOut, 1e-12);
        }

        var (xf, yf) = ToFloat(x, y);
        var fastF = new CorrelationKendallTauFloat(nFeaturesToSelect: 5, useTauB: true);
        var refF = new CorrelationKendallTauFloat(nFeaturesToSelect: 5, useTauB: true);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void Wave59_Benchmarks_Report()
    {
        var (xBin, yBin) = MakeClassificationData(256, 32, 2, 11);
        var (xRegSm, yRegSm) = MakeContinuousData(160, 16, 22);
        var (xReg, yReg) = MakeContinuousData(512, 32, 33);
        var (xCls, yCls) = MakeClassificationData(512, 32, 4, 44);
        var (xTau, yTau) = MakeContinuousData(200, 24, 55);

        var (t1, a1) = Measure(() => new FisherExactTest<double>(8).FitTransform(xBin, yBin));
        _output.WriteLine($"WAVE59_BENCH|UnivariateFisherExactTest.FitTransform|{t1:F4}|{a1}");

        var (t2, a2) = Measure(() => new MutualInfoRegression<double>(6, 3).FitTransform(xRegSm, yRegSm));
        _output.WriteLine($"WAVE59_BENCH|RegressionMutualInfoRegression.FitTransform|{t2:F4}|{a2}");

        var (t3, a3) = Measure(() => new MutualInformationRegression<double>(8, 10).FitTransform(xReg, yReg));
        _output.WriteLine($"WAVE59_BENCH|UnivariateMutualInformationRegression.FitTransform|{t3:F4}|{a3}");

        var (t4, a4) = Measure(() => new SymmetricalUncertainty<double>(8, 10).FitTransform(xCls, yCls));
        _output.WriteLine($"WAVE59_BENCH|FilterSymmetricalUncertainty.FitTransform|{t4:F4}|{a4}");

        var (t5, a5) = Measure(() => new MutualInformationClassification<double>(8, 10).FitTransform(xCls, yCls));
        _output.WriteLine($"WAVE59_BENCH|UnivariateMutualInformationClassification.FitTransform|{t5:F4}|{a5}");

        var (t6, a6) = Measure(() => new CorrelationKendallTauDouble(8, true).FitTransform(xTau, yTau));
        _output.WriteLine($"WAVE59_BENCH|CorrelationKendallTau.FitTransform|{t6:F4}|{a6}");
    }
}

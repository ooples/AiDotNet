using AiDotNet.Tests.Helpers;
using System;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Manifold;
using AiDotNet.Preprocessing.FeatureSelection.MultiLabel;
using AiDotNet.Preprocessing.FeatureSelection.Sparse;
using AiDotNet.Preprocessing.FeatureSelection.Sparsity;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave97HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave97HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> Y) MakeRegressionDataDouble(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            double target = 0.0;
            for (int j = 0; j < p; j++)
            {
                double v = rng.NextDouble() * 4.0 - 2.0;
                x[i, j] = v;
                if (j < 4)
                    target += (j + 1) * 0.8 * v;
            }
            y[i] = target + (rng.NextDouble() - 0.5) * 0.25;
        }
        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> Y) MakeRegressionDataFloat(int n, int p, int seed)
    {
        var (xd, yd) = MakeRegressionDataDouble(n, p, seed);
        var x = new Matrix<float>(n, p);
        var y = new Vector<float>(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
                x[i, j] = (float)xd[i, j];
            y[i] = (float)yd[i];
        }
        return (x, y);
    }

    private static (Matrix<double> X, Matrix<double> Y) MakeMultiLabelDataDouble(int n, int p, int nLabels, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var y = new Matrix<double>(n, nLabels);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
                x[i, j] = rng.NextDouble() * 10.0 - 5.0;
            for (int l = 0; l < nLabels; l++)
            {
                double signal = x[i, l % p] + 0.5 * x[i, (l + 1) % p] + (rng.NextDouble() - 0.5) * 2.0;
                y[i, l] = signal > 0.0 ? 1.0 : 0.0;
            }
        }
        return (x, y);
    }

    private static (Matrix<float> X, Matrix<float> Y) MakeMultiLabelDataFloat(int n, int p, int nLabels, int seed)
    {
        var (xd, yd) = MakeMultiLabelDataDouble(n, p, nLabels, seed);
        var x = new Matrix<float>(n, p);
        var y = new Matrix<float>(n, nLabels);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
                x[i, j] = (float)xd[i, j];
            for (int l = 0; l < nLabels; l++)
                y[i, l] = (float)yd[i, l];
        }
        return (x, y);
    }

    private static void AssertVectorsClose(Vector<double>? actual, Vector<double>? expected, double tol)
    {
        Assert.NotNull(actual);
        Assert.NotNull(expected);
        if (actual is null || expected is null)
            return;
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(actual[i] - expected[i]) <= tol, $"Index {i}: actual={actual[i]}, expected={expected[i]}");
    }

    private static void AssertVectorsClose(Vector<float>? actual, Vector<float>? expected, float tol)
    {
        Assert.NotNull(actual);
        Assert.NotNull(expected);
        if (actual is null || expected is null)
            return;
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(actual[i] - expected[i]) <= tol, $"Index {i}: actual={actual[i]}, expected={expected[i]}");
    }

    private static void AssertMatricesClose(Matrix<double> actual, Matrix<double> expected, double tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
            for (int j = 0; j < expected.Columns; j++)
                Assert.True(Math.Abs(actual[i, j] - expected[i, j]) <= tol, $"Cell ({i},{j}): actual={actual[i, j]}, expected={expected[i, j]}");
    }

    private static void AssertMatricesClose(Matrix<float> actual, Matrix<float> expected, float tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
            for (int j = 0; j < expected.Columns; j++)
                Assert.True(Math.Abs(actual[i, j] - expected[i, j]) <= tol, $"Cell ({i},{j}): actual={actual[i, j]}, expected={expected[i, j]}");
    }

    [Fact]
    public void GroupLassoSelector_Parity_DoubleFloatAndTape()
    {
        var (xd, yd) = MakeRegressionDataDouble(80, 16, 101);
        int[] groups = new int[16];
        for (int j = 0; j < 16; j++)
            groups[j] = j / 4;

        var fastD = new GroupLassoSelector<double>(nFeaturesToSelect: 6, alpha: 0.1, groupAssignments: groups, maxIterations: 30);
        fastD.Fit(xd, yd);
        var fastOutD = fastD.Transform(xd);

        var tapeD = new GroupLassoSelector<double>(nFeaturesToSelect: 6, alpha: 0.1, groupAssignments: groups, maxIterations: 30);
        Matrix<double> tapeOutD;
        using (var tape = new GradientTape<double>())
        {
            tapeD.Fit(xd, yd);
            tapeOutD = tapeD.Transform(xd);
        }

        AssertVectorsClose(fastD.Coefficients, tapeD.Coefficients, 1e-8);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatricesClose(fastOutD, tapeOutD, 1e-12);

        var (xf, yf) = MakeRegressionDataFloat(80, 16, 101);
        var fastF = new GroupLassoSelector<float>(nFeaturesToSelect: 6, alpha: 0.1, groupAssignments: groups, maxIterations: 30);
        fastF.Fit(xf, yf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new GroupLassoSelector<float>(nFeaturesToSelect: 6, alpha: 0.1, groupAssignments: groups, maxIterations: 30);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf, yf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertVectorsClose(fastF.Coefficients, tapeF.Coefficients, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void SparseGroupLassoSelector_Parity_DoubleFloatAndTape()
    {
        var (xd, yd) = MakeRegressionDataDouble(80, 16, 202);
        int[] groups = new int[16];
        for (int j = 0; j < 16; j++)
            groups[j] = j / 4;

        var fastD = new SparseGroupLassoSelector<double>(nFeaturesToSelect: 6, alpha: 0.1, groupRatio: 0.5, groupIndices: groups);
        fastD.Fit(xd, yd);
        var fastOutD = fastD.Transform(xd);

        var tapeD = new SparseGroupLassoSelector<double>(nFeaturesToSelect: 6, alpha: 0.1, groupRatio: 0.5, groupIndices: groups);
        Matrix<double> tapeOutD;
        using (var tape = new GradientTape<double>())
        {
            tapeD.Fit(xd, yd);
            tapeOutD = tapeD.Transform(xd);
        }

        AssertVectorsClose(fastD.Coefficients, tapeD.Coefficients, 1e-8);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatricesClose(fastOutD, tapeOutD, 1e-12);

        var (xf, yf) = MakeRegressionDataFloat(80, 16, 202);
        var fastF = new SparseGroupLassoSelector<float>(nFeaturesToSelect: 6, alpha: 0.1, groupRatio: 0.5, groupIndices: groups);
        fastF.Fit(xf, yf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new SparseGroupLassoSelector<float>(nFeaturesToSelect: 6, alpha: 0.1, groupRatio: 0.5, groupIndices: groups);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf, yf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertVectorsClose(fastF.Coefficients, tapeF.Coefficients, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void SparseGroupLasso_Parity_DoubleFloatAndTape()
    {
        var (xd, yd) = MakeRegressionDataDouble(80, 16, 303);
        int[] groups = new int[16];
        for (int j = 0; j < 16; j++)
            groups[j] = j / 4;

        var fastD = new SparseGroupLasso<double>(nFeaturesToSelect: 6, alpha: 0.1, l1Ratio: 0.5, groups: groups, maxIterations: 30);
        fastD.Fit(xd, yd);
        var fastOutD = fastD.Transform(xd);

        var tapeD = new SparseGroupLasso<double>(nFeaturesToSelect: 6, alpha: 0.1, l1Ratio: 0.5, groups: groups, maxIterations: 30);
        Matrix<double> tapeOutD;
        using (var tape = new GradientTape<double>())
        {
            tapeD.Fit(xd, yd);
            tapeOutD = tapeD.Transform(xd);
        }

        AssertVectorsClose(fastD.Coefficients, tapeD.Coefficients, 1e-8);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatricesClose(fastOutD, tapeOutD, 1e-12);

        var (xf, yf) = MakeRegressionDataFloat(80, 16, 303);
        var fastF = new SparseGroupLasso<float>(nFeaturesToSelect: 6, alpha: 0.1, l1Ratio: 0.5, groups: groups, maxIterations: 30);
        fastF.Fit(xf, yf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new SparseGroupLasso<float>(nFeaturesToSelect: 6, alpha: 0.1, l1Ratio: 0.5, groups: groups, maxIterations: 30);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf, yf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertVectorsClose(fastF.Coefficients, tapeF.Coefficients, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void LaplacianScoreSelector_Parity_DoubleFloatAndTape()
    {
        var (xd, _) = MakeRegressionDataDouble(64, 16, 404);

        var fastD = new LaplacianScoreSelector<double>(nFeaturesToSelect: 6, nNeighbors: 8, sigma: 1.5);
        fastD.Fit(xd);
        var fastOutD = fastD.Transform(xd);

        var tapeD = new LaplacianScoreSelector<double>(nFeaturesToSelect: 6, nNeighbors: 8, sigma: 1.5);
        Matrix<double> tapeOutD;
        using (var tape = new GradientTape<double>())
        {
            tapeD.Fit(xd);
            tapeOutD = tapeD.Transform(xd);
        }

        AssertVectorsClose(fastD.LaplacianScores, tapeD.LaplacianScores, 1e-9);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatricesClose(fastOutD, tapeOutD, 1e-12);

        var (xf, _) = MakeRegressionDataFloat(64, 16, 404);
        var fastF = new LaplacianScoreSelector<float>(nFeaturesToSelect: 6, nNeighbors: 8, sigma: 1.5);
        fastF.Fit(xf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new LaplacianScoreSelector<float>(nFeaturesToSelect: 6, nNeighbors: 8, sigma: 1.5);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertVectorsClose(fastF.LaplacianScores, tapeF.LaplacianScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void MLMI_Parity_DoubleFloatAndTape()
    {
        var (xd, yd) = MakeMultiLabelDataDouble(128, 20, 5, 505);

        foreach (bool corr in new[] { true, false })
        {
            var fastD = new MLMI<double>(nFeaturesToSelect: 6, nBins: 8, considerLabelCorrelations: corr);
            fastD.Fit(xd, yd);
            var fastOutD = fastD.Transform(xd);

            var tapeD = new MLMI<double>(nFeaturesToSelect: 6, nBins: 8, considerLabelCorrelations: corr);
            Matrix<double> tapeOutD;
            using (var tape = new GradientTape<double>())
            {
                tapeD.Fit(xd, yd);
                tapeOutD = tapeD.Transform(xd);
            }

            AssertVectorsClose(fastD.MutualInformation, tapeD.MutualInformation, 1e-10);
            Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
            AssertMatricesClose(fastOutD, tapeOutD, 1e-12);
        }

        var (xf, yf) = MakeMultiLabelDataFloat(128, 20, 5, 505);
        foreach (bool corr in new[] { true, false })
        {
            var fastF = new MLMI<float>(nFeaturesToSelect: 6, nBins: 8, considerLabelCorrelations: corr);
            fastF.Fit(xf, yf);
            var fastOutF = fastF.Transform(xf);

            var tapeF = new MLMI<float>(nFeaturesToSelect: 6, nBins: 8, considerLabelCorrelations: corr);
            Matrix<float> tapeOutF;
            using (var tape = new GradientTape<float>())
            {
                tapeF.Fit(xf, yf);
                tapeOutF = tapeF.Transform(xf);
            }

            AssertVectorsClose(fastF.MutualInformation, tapeF.MutualInformation, 1e-4f);
            Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
            AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
        }
    }

    [Fact]
    public void MultiLabelMutualInformation_Parity_DoubleFloatAndTape()
    {
        var (xd, yd) = MakeMultiLabelDataDouble(128, 20, 5, 606);

        var methods = new[]
        {
            MultiLabelMutualInformation<double>.AggregationMethod.Sum,
            MultiLabelMutualInformation<double>.AggregationMethod.Average,
            MultiLabelMutualInformation<double>.AggregationMethod.Max,
            MultiLabelMutualInformation<double>.AggregationMethod.Min
        };

        foreach (var agg in methods)
        {
            var fastD = new MultiLabelMutualInformation<double>(nFeaturesToSelect: 6, nBins: 8, aggregation: agg);
            fastD.Fit(xd, yd);
            var fastOutD = fastD.Transform(xd);

            var tapeD = new MultiLabelMutualInformation<double>(nFeaturesToSelect: 6, nBins: 8, aggregation: agg);
            Matrix<double> tapeOutD;
            using (var tape = new GradientTape<double>())
            {
                tapeD.Fit(xd, yd);
                tapeOutD = tapeD.Transform(xd);
            }

            AssertVectorsClose(fastD.MIScores, tapeD.MIScores, 1e-10);
            Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
            AssertMatricesClose(fastOutD, tapeOutD, 1e-12);
        }

        var (xf, yf) = MakeMultiLabelDataFloat(128, 20, 5, 606);
        var fastF = new MultiLabelMutualInformation<float>(
            nFeaturesToSelect: 6, nBins: 8, aggregation: MultiLabelMutualInformation<float>.AggregationMethod.Average);
        fastF.Fit(xf, yf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new MultiLabelMutualInformation<float>(
            nFeaturesToSelect: 6, nBins: 8, aggregation: MultiLabelMutualInformation<float>.AggregationMethod.Average);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf, yf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertVectorsClose(fastF.MIScores, tapeF.MIScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void Wave97_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var (xReg, yReg) = MakeRegressionDataDouble(256, 32, 707);
        int[] groups = new int[32];
        for (int j = 0; j < 32; j++)
            groups[j] = j / 8;

        var (xMl, yMl) = MakeMultiLabelDataDouble(512, 64, 6, 808);

        RunBench("GroupLassoSelector", 3, xReg.Rows, 8, () =>
        {
            var sel = new GroupLassoSelector<double>(nFeaturesToSelect: 8, alpha: 0.1, groupAssignments: groups, maxIterations: 40);
            sel.Fit(xReg, yReg);
            return sel.Transform(xReg);
        });

        var sglPreflight = new SparseGroupLassoSelector<double>(nFeaturesToSelect: 8, alpha: 0.1, groupRatio: 0.5, groupIndices: groups);
        sglPreflight.Fit(xReg, yReg);
        var sglOut = sglPreflight.Transform(xReg);
        Assert.NotNull(sglPreflight.SelectedIndices);
        Assert.InRange(sglPreflight.SelectedIndices.Length, 1, 8);
        Assert.Equal(xReg.Rows, sglOut.Rows);
        Assert.Equal(sglPreflight.SelectedIndices.Length, sglOut.Columns);

        RunBench("SparseGroupLassoSelector", 3, xReg.Rows, sglOut.Columns, () =>
        {
            var sel = new SparseGroupLassoSelector<double>(nFeaturesToSelect: 8, alpha: 0.1, groupRatio: 0.5, groupIndices: groups);
            sel.Fit(xReg, yReg);
            return sel.Transform(xReg);
        });

        RunBench("SparseGroupLasso", 3, xReg.Rows, 8, () =>
        {
            var sel = new SparseGroupLasso<double>(nFeaturesToSelect: 8, alpha: 0.1, l1Ratio: 0.5, groups: groups, maxIterations: 40);
            sel.Fit(xReg, yReg);
            return sel.Transform(xReg);
        });

        RunBench("LaplacianScoreSelector", 3, xReg.Rows, 8, () =>
        {
            var sel = new LaplacianScoreSelector<double>(nFeaturesToSelect: 8, nNeighbors: 10, sigma: 1.5);
            sel.Fit(xReg);
            return sel.Transform(xReg);
        });

        RunBench("MLMI", 5, xMl.Rows, 12, () =>
        {
            var sel = new MLMI<double>(nFeaturesToSelect: 12, nBins: 10, considerLabelCorrelations: true);
            sel.Fit(xMl, yMl);
            return sel.Transform(xMl);
        });

        RunBench("MultiLabelMutualInformation", 5, xMl.Rows, 12, () =>
        {
            var sel = new MultiLabelMutualInformation<double>(
                nFeaturesToSelect: 12, nBins: 10, aggregation: MultiLabelMutualInformation<double>.AggregationMethod.Average);
            sel.Fit(xMl, yMl);
            return sel.Transform(xMl);
        });
    }

    private void RunBench(string name, int iterations, int expectedRows, int expectedColumns, Func<Matrix<double>> action)
    {
        // Warmup
        var warm = action();
        Assert.Equal(expectedRows, warm.Rows);
        Assert.Equal(expectedColumns, warm.Columns);

        var timesMs = new double[iterations];
        long totalAlloc = 0;
        for (int i = 0; i < iterations; i++)
        {
            long allocBefore = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            var res = action();
            long t1 = Stopwatch.GetTimestamp();
            long allocAfter = AllocationMeter.GetAllocatedBytes();

            Assert.Equal(expectedRows, res.Rows);
            Assert.Equal(expectedColumns, res.Columns);
            timesMs[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            long iterAlloc = allocAfter - allocBefore;
            Assert.True(timesMs[i] >= 0.0);
            Assert.True(iterAlloc >= 0);
            totalAlloc += iterAlloc;
        }

        Array.Sort(timesMs);
        double medianMs = timesMs[iterations / 2];
        long avgAlloc = totalAlloc / iterations;
        _output.WriteLine($"BENCH|{name}|{medianMs:F4}|{avgAlloc}");
    }
}

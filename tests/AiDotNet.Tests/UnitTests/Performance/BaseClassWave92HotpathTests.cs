using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Robust;
using AiDotNet.Preprocessing.FeatureSelection.Similarity;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave92HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave92HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static Matrix<double> CreateDataDouble(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var m = new Matrix<double>(rows, cols);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                if (j == cols - 1)
                {
                    m[i, j] = 3.5; // constant column
                }
                else
                {
                    double scale = 1.0 + (j % 5) * 0.75;
                    double shift = (j % 3 == 0) ? 0.0 : (j + 1) * 0.5;
                    double v = shift + (rng.NextDouble() * 2.0 - 1.0) * scale;
                    if (j == cols - 2)
                        v = Math.Round(v * 2.0) * 0.5; // ties for rank/median tests
                    m[i, j] = v;
                }
            }
        }
        return m;
    }

    private static Matrix<float> ToFloatMatrix(Matrix<double> src)
    {
        var dst = new Matrix<float>(src.Rows, src.Columns);
        for (int i = 0; i < src.Rows; i++)
            for (int j = 0; j < src.Columns; j++)
                dst[i, j] = (float)src[i, j];
        return dst;
    }

    private static Vector<double> CreateTargetDouble(Matrix<double> data, int seed)
    {
        var rng = new Random(seed);
        var v = new Vector<double>(data.Rows);
        for (int i = 0; i < data.Rows; i++)
            v[i] = 2.0 * data[i, 0] - 1.5 * data[i, 1] + 0.3 * data[i, 2] + 0.1 * (rng.NextDouble() - 0.5);
        return v;
    }

    private static Vector<float> ToFloatVector(Vector<double> src)
    {
        var dst = new Vector<float>(src.Length);
        for (int i = 0; i < src.Length; i++)
            dst[i] = (float)src[i];
        return dst;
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

    private static void AssertVectorsCloseFloat(Vector<float>? actual, Vector<float>? expected, float tol)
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
                Assert.True(Math.Abs(actual[i, j] - expected[i, j]) <= tol, $"({i},{j}): actual={actual[i, j]}, expected={expected[i, j]}");
    }

    private static void AssertMatricesCloseFloat(Matrix<float> actual, Matrix<float> expected, float tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
            for (int j = 0; j < expected.Columns; j++)
                Assert.True(Math.Abs(actual[i, j] - expected[i, j]) <= tol, $"({i},{j}): actual={actual[i, j]}, expected={expected[i, j]}");
    }

    [Fact]
    public void JaccardSimilaritySelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9201);
        var target = CreateTargetDouble(data, 9211);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new JaccardSimilaritySelector<double>(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(data, target);

        JaccardSimilaritySelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new JaccardSimilaritySelector<double>(nFeaturesToSelect: 6);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.JaccardScores, tapeSel.JaccardScores, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new JaccardSimilaritySelector<float>(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        JaccardSimilaritySelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new JaccardSimilaritySelector<float>(nFeaturesToSelect: 6);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.JaccardScores, tapeSelF.JaccardScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void PearsonCorrelationSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9202);
        var target = CreateTargetDouble(data, 9212);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new PearsonCorrelationSelector<double>(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(data, target);

        PearsonCorrelationSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new PearsonCorrelationSelector<double>(nFeaturesToSelect: 6);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.Correlations, tapeSel.Correlations, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new PearsonCorrelationSelector<float>(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        PearsonCorrelationSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new PearsonCorrelationSelector<float>(nFeaturesToSelect: 6);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.Correlations, tapeSelF.Correlations, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void SpearmanCorrelationSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9203);
        var target = CreateTargetDouble(data, 9213);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new SpearmanCorrelationSelector<double>(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(data, target);

        SpearmanCorrelationSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new SpearmanCorrelationSelector<double>(nFeaturesToSelect: 6);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.Correlations, tapeSel.Correlations, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new SpearmanCorrelationSelector<float>(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        SpearmanCorrelationSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new SpearmanCorrelationSelector<float>(nFeaturesToSelect: 6);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.Correlations, tapeSelF.Correlations, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void MADBasedSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9204);
        var dataF = ToFloatMatrix(data);

        var fast = new MADBasedSelector<double>(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(data);

        MADBasedSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new MADBasedSelector<double>(nFeaturesToSelect: 6);
            tapeOut = tapeSel.FitTransform(data);
        }

        AssertVectorsClose(fast.MADScores, tapeSel.MADScores, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new MADBasedSelector<float>(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(dataF);

        MADBasedSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new MADBasedSelector<float>(nFeaturesToSelect: 6);
            tapeOutF = tapeSelF.FitTransform(dataF);
        }

        AssertVectorsCloseFloat(fastF.MADScores, tapeSelF.MADScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void TrimmedMeanSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9205);
        var dataF = ToFloatMatrix(data);

        var fast = new TrimmedMeanSelector<double>(nFeaturesToSelect: 6, trimProportion: 0.1);
        var fastOut = fast.FitTransform(data);

        TrimmedMeanSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new TrimmedMeanSelector<double>(nFeaturesToSelect: 6, trimProportion: 0.1);
            tapeOut = tapeSel.FitTransform(data);
        }

        AssertVectorsClose(fast.TrimmedVariances, tapeSel.TrimmedVariances, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new TrimmedMeanSelector<float>(nFeaturesToSelect: 6, trimProportion: 0.1);
        var fastOutF = fastF.FitTransform(dataF);

        TrimmedMeanSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new TrimmedMeanSelector<float>(nFeaturesToSelect: 6, trimProportion: 0.1);
            tapeOutF = tapeSelF.FitTransform(dataF);
        }

        AssertVectorsCloseFloat(fastF.TrimmedVariances, tapeSelF.TrimmedVariances, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void WinsorizedSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9206);
        var target = CreateTargetDouble(data, 9216);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new WinsorizedSelector<double>(nFeaturesToSelect: 6, lowerPercentile: 0.05, upperPercentile: 0.95);
        var fastOut = fast.FitTransform(data, target);

        WinsorizedSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new WinsorizedSelector<double>(nFeaturesToSelect: 6, lowerPercentile: 0.05, upperPercentile: 0.95);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.WinsorizedScores, tapeSel.WinsorizedScores, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new WinsorizedSelector<float>(nFeaturesToSelect: 6, lowerPercentile: 0.05, upperPercentile: 0.95);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        WinsorizedSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new WinsorizedSelector<float>(nFeaturesToSelect: 6, lowerPercentile: 0.05, upperPercentile: 0.95);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.WinsorizedScores, tapeSelF.WinsorizedScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void Wave92_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var data = CreateDataDouble(512, 64, 9299);
        var target = CreateTargetDouble(data, 9298);

        RunBench("JaccardSimilaritySelector.FitTransform", 5, 512, 16, () =>
        {
            var s = new JaccardSimilaritySelector<double>(nFeaturesToSelect: 16);
            return s.FitTransform(data, target);
        });

        RunBench("PearsonCorrelationSelector.FitTransform", 5, 512, 16, () =>
        {
            var s = new PearsonCorrelationSelector<double>(nFeaturesToSelect: 16);
            return s.FitTransform(data, target);
        });

        RunBench("SpearmanCorrelationSelector.FitTransform", 5, 512, 16, () =>
        {
            var s = new SpearmanCorrelationSelector<double>(nFeaturesToSelect: 16);
            return s.FitTransform(data, target);
        });

        RunBench("MADBasedSelector.FitTransform", 5, 512, 16, () =>
        {
            var s = new MADBasedSelector<double>(nFeaturesToSelect: 16);
            return s.FitTransform(data);
        });

        RunBench("TrimmedMeanSelector.FitTransform", 5, 512, 16, () =>
        {
            var s = new TrimmedMeanSelector<double>(nFeaturesToSelect: 16);
            return s.FitTransform(data);
        });

        RunBench("WinsorizedSelector.FitTransform", 5, 512, 16, () =>
        {
            var s = new WinsorizedSelector<double>(nFeaturesToSelect: 16);
            return s.FitTransform(data, target);
        });
    }

    private void RunBench(string name, int iters, int expectedRows, int expectedColumns, Func<Matrix<double>> action)
    {
        var warmup = action();
        Assert.Equal(expectedRows, warmup.Rows);
        Assert.Equal(expectedColumns, warmup.Columns);

        var timesMs = new double[iters];
        var results = new Matrix<double>[iters];
        long allocBefore = AllocationMeter.GetAllocatedBytes();
        for (int i = 0; i < iters; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            results[i] = action();
            long t1 = Stopwatch.GetTimestamp();
            timesMs[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
        }
        long allocTotal = AllocationMeter.GetAllocatedBytes() - allocBefore;

        for (int i = 0; i < iters; i++)
        {
            Assert.Equal(expectedRows, results[i].Rows);
            Assert.Equal(expectedColumns, results[i].Columns);
            Assert.True(timesMs[i] >= 0.0);
        }
        Assert.True(allocTotal >= 0);

        Array.Sort(timesMs);
        double medianMs = timesMs[iters / 2];
        double allocPerIter = (double)allocTotal / iters;
        _output.WriteLine($"BENCH|{name}|median_ms={medianMs:F3}|alloc_bytes={allocPerIter:F0}");
    }
}

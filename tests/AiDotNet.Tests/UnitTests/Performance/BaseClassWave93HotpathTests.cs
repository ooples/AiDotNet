using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.NLP;
using AiDotNet.Preprocessing.FeatureSelection.Robust;
using AiDotNet.Preprocessing.FeatureSelection.Robustness;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave93HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave93HotpathTests(ITestOutputHelper output)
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
                    double v = (rng.NextDouble() * 2.0 - 1.0) * scale;
                    if (i == 0 && j % 2 == 0)
                        v += 25.0; // outlier
                    if (j == cols - 2)
                        v = Math.Round(v * 2.0) * 0.5; // ties
                    m[i, j] = v;
                }
            }
        }
        return m;
    }

    private static Matrix<double> CreateSparseTermDataDouble(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var m = new Matrix<double>(rows, cols);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                if (j == cols - 1)
                {
                    m[i, j] = 0.0; // unseen term
                }
                else
                {
                    double prob = 0.05 + 0.85 * ((double)j / cols);
                    m[i, j] = rng.NextDouble() < prob ? (1 + rng.Next(5)) : 0.0;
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
        v[0] += 30.0; // target outlier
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
    public void HuberCorrelationSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9301);
        var target = CreateTargetDouble(data, 9311);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new HuberCorrelationSelector<double>(nFeaturesToSelect: 6, huberDelta: 1.35);
        var fastOut = fast.FitTransform(data, target);

        HuberCorrelationSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new HuberCorrelationSelector<double>(nFeaturesToSelect: 6, huberDelta: 1.35);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.RobustCorrelations, tapeSel.RobustCorrelations, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new HuberCorrelationSelector<float>(nFeaturesToSelect: 6, huberDelta: 1.35);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        HuberCorrelationSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new HuberCorrelationSelector<float>(nFeaturesToSelect: 6, huberDelta: 1.35);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.RobustCorrelations, tapeSelF.RobustCorrelations, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void RobustFeatureSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9302);
        var target = CreateTargetDouble(data, 9312);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new RobustFeatureSelector<double>(nFeaturesToSelect: 6, outlierThreshold: 3.0);
        var fastOut = fast.FitTransform(data, target);

        RobustFeatureSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new RobustFeatureSelector<double>(nFeaturesToSelect: 6, outlierThreshold: 3.0);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.RobustScores, tapeSel.RobustScores, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new RobustFeatureSelector<float>(nFeaturesToSelect: 6, outlierThreshold: 3.0);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        RobustFeatureSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new RobustFeatureSelector<float>(nFeaturesToSelect: 6, outlierThreshold: 3.0);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.RobustScores, tapeSelF.RobustScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void HuberRobustSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9303);
        var target = CreateTargetDouble(data, 9313);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new HuberRobustSelector<double>(nFeaturesToSelect: 6, delta: 1.35, maxIterations: 50, learningRate: 0.01);
        var fastOut = fast.FitTransform(data, target);

        HuberRobustSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new HuberRobustSelector<double>(nFeaturesToSelect: 6, delta: 1.35, maxIterations: 50, learningRate: 0.01);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.HuberCoefficients, tapeSel.HuberCoefficients, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new HuberRobustSelector<float>(nFeaturesToSelect: 6, delta: 1.35, maxIterations: 50, learningRate: 0.01);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        HuberRobustSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new HuberRobustSelector<float>(nFeaturesToSelect: 6, delta: 1.35, maxIterations: 50, learningRate: 0.01);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.HuberCoefficients, tapeSelF.HuberCoefficients, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void OutlierRobustSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9304);
        var target = CreateTargetDouble(data, 9314);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new OutlierRobustSelector<double>(nFeaturesToSelect: 6, outlierThreshold: 3.0);
        var fastOut = fast.FitTransform(data, target);

        OutlierRobustSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new OutlierRobustSelector<double>(nFeaturesToSelect: 6, outlierThreshold: 3.0);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.RobustnessScores, tapeSel.RobustnessScores, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new OutlierRobustSelector<float>(nFeaturesToSelect: 6, outlierThreshold: 3.0);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        OutlierRobustSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new OutlierRobustSelector<float>(nFeaturesToSelect: 6, outlierThreshold: 3.0);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.RobustnessScores, tapeSelF.RobustnessScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void DocumentFrequencyFS_Parity_DoubleFloatAndTape()
    {
        var data = CreateSparseTermDataDouble(96, 16, 9305);
        var dataF = ToFloatMatrix(data);

        var fast = new DocumentFrequencyFS<double>(nFeaturesToSelect: 6, minDf: 5, maxDf: 80);
        var fastOut = fast.FitTransform(data);

        DocumentFrequencyFS<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new DocumentFrequencyFS<double>(nFeaturesToSelect: 6, minDf: 5, maxDf: 80);
            tapeOut = tapeSel.FitTransform(data);
        }

        Assert.Equal(tapeSel.DocumentFrequencies, fast.DocumentFrequencies);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new DocumentFrequencyFS<float>(nFeaturesToSelect: 6, minDf: 5, maxDf: 80);
        var fastOutF = fastF.FitTransform(dataF);

        DocumentFrequencyFS<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new DocumentFrequencyFS<float>(nFeaturesToSelect: 6, minDf: 5, maxDf: 80);
            tapeOutF = tapeSelF.FitTransform(dataF);
        }

        Assert.Equal(tapeSelF.DocumentFrequencies, fastF.DocumentFrequencies);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void TfIdfFS_Parity_DoubleFloatAndTape()
    {
        var data = CreateSparseTermDataDouble(96, 16, 9306);
        var dataF = ToFloatMatrix(data);

        var fast = new TfIdfFS<double>(nFeaturesToSelect: 6, minDf: 0.05, maxDf: 0.90);
        var fastOut = fast.FitTransform(data);

        TfIdfFS<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new TfIdfFS<double>(nFeaturesToSelect: 6, minDf: 0.05, maxDf: 0.90);
            tapeOut = tapeSel.FitTransform(data);
        }

        AssertVectorsClose(fast.TfIdfScores, tapeSel.TfIdfScores, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new TfIdfFS<float>(nFeaturesToSelect: 6, minDf: 0.05, maxDf: 0.90);
        var fastOutF = fastF.FitTransform(dataF);

        TfIdfFS<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new TfIdfFS<float>(nFeaturesToSelect: 6, minDf: 0.05, maxDf: 0.90);
            tapeOutF = tapeSelF.FitTransform(dataF);
        }

        AssertVectorsCloseFloat(fastF.TfIdfScores, tapeSelF.TfIdfScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void Wave93_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var data = CreateDataDouble(512, 64, 9399);
        var target = CreateTargetDouble(data, 9398);
        var termData = CreateSparseTermDataDouble(512, 64, 9397);

        var hcCheck = new HuberCorrelationSelector<double>(nFeaturesToSelect: 16);
        var hcOut = hcCheck.FitTransform(data, target);
        AssertSelectedColumnsMatch(data, hcOut, hcCheck.SelectedIndices, expectedColumns: 16);

        RunBench("HuberCorrelationSelector.FitTransform", 5, data.Rows, 16, () =>
        {
            var s = new HuberCorrelationSelector<double>(nFeaturesToSelect: 16);
            return s.FitTransform(data, target);
        });

        var rfCheck = new RobustFeatureSelector<double>(nFeaturesToSelect: 16);
        var rfOut = rfCheck.FitTransform(data, target);
        AssertSelectedColumnsMatch(data, rfOut, rfCheck.SelectedIndices, expectedColumns: 16);

        RunBench("RobustFeatureSelector.FitTransform", 5, data.Rows, 16, () =>
        {
            var s = new RobustFeatureSelector<double>(nFeaturesToSelect: 16);
            return s.FitTransform(data, target);
        });

        var hrCheck = new HuberRobustSelector<double>(nFeaturesToSelect: 16);
        var hrOut = hrCheck.FitTransform(data, target);
        AssertSelectedColumnsMatch(data, hrOut, hrCheck.SelectedIndices, expectedColumns: 16);

        RunBench("HuberRobustSelector.FitTransform", 5, data.Rows, 16, () =>
        {
            var s = new HuberRobustSelector<double>(nFeaturesToSelect: 16);
            return s.FitTransform(data, target);
        });

        var orCheck = new OutlierRobustSelector<double>(nFeaturesToSelect: 16);
        var orOut = orCheck.FitTransform(data, target);
        AssertSelectedColumnsMatch(data, orOut, orCheck.SelectedIndices, expectedColumns: 16);

        RunBench("OutlierRobustSelector.FitTransform", 5, data.Rows, 16, () =>
        {
            var s = new OutlierRobustSelector<double>(nFeaturesToSelect: 16);
            return s.FitTransform(data, target);
        });

        var dfCheck = new DocumentFrequencyFS<double>(nFeaturesToSelect: 16, minDf: 5, maxDf: 480);
        var dfOut = dfCheck.FitTransform(termData);
        AssertSelectedColumnsMatch(termData, dfOut, dfCheck.SelectedIndices, expectedColumns: 16);

        RunBench("DocumentFrequencyFS.FitTransform", 5, termData.Rows, 16, () =>
        {
            var s = new DocumentFrequencyFS<double>(nFeaturesToSelect: 16, minDf: 5, maxDf: 480);
            return s.FitTransform(termData);
        });

        var tfidfCheck = new TfIdfFS<double>(nFeaturesToSelect: 16, minDf: 0.05, maxDf: 0.90);
        var tfidfOut = tfidfCheck.FitTransform(termData);
        AssertSelectedColumnsMatch(termData, tfidfOut, tfidfCheck.SelectedIndices, expectedColumns: 16);

        RunBench("TfIdfFS.FitTransform", 5, termData.Rows, 16, () =>
        {
            var s = new TfIdfFS<double>(nFeaturesToSelect: 16, minDf: 0.05, maxDf: 0.90);
            return s.FitTransform(termData);
        });
    }

    private static void AssertSelectedColumnsMatch(Matrix<double> source, Matrix<double> result, int[]? selectedIndices, int expectedColumns)
    {
        Assert.NotNull(selectedIndices);
        if (selectedIndices is null)
        {
            return;
        }

        Assert.Equal(expectedColumns, selectedIndices.Length);
        Assert.Equal(source.Rows, result.Rows);
        Assert.Equal(expectedColumns, result.Columns);
        for (int i = 0; i < result.Rows; i++)
        {
            for (int j = 0; j < result.Columns; j++)
            {
                Assert.Equal(source[i, selectedIndices[j]], result[i, j]);
            }
        }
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

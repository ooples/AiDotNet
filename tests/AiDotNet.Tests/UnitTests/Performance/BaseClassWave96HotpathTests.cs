using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Morphological;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;
using RegFs = AiDotNet.Preprocessing.FeatureSelection.Regression;
using SparsityFs = AiDotNet.Preprocessing.FeatureSelection.Sparsity;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave96HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave96HotpathTests(ITestOutputHelper output)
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
                    double wave = Math.Sin(2.0 * Math.PI * i / (5.0 + (j % 6))) * (0.8 + (j % 4) * 0.4);
                    double noise = (rng.NextDouble() * 2.0 - 1.0) * (0.5 + (j % 3) * 0.3);
                    m[i, j] = wave + noise;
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
            v[i] = 2.5 * data[i, 0] - 1.8 * data[i, 1] + 1.2 * data[i, 2] - 0.7 * data[i, 3] + 0.1 * (rng.NextDouble() - 0.5);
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
    public void ErosionDilationSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(128, 16, 9601);
        var dataF = ToFloatMatrix(data);

        var fast = new ErosionDilationSelector<double>(nFeaturesToSelect: 6, windowSize: 5);
        var fastOut = fast.FitTransform(data);

        ErosionDilationSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new ErosionDilationSelector<double>(nFeaturesToSelect: 6, windowSize: 5);
            tapeOut = tapeSel.FitTransform(data);
        }

        AssertVectorsClose(fast.MorphologicalScores, tapeSel.MorphologicalScores, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new ErosionDilationSelector<float>(nFeaturesToSelect: 6, windowSize: 5);
        var fastOutF = fastF.FitTransform(dataF);

        ErosionDilationSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new ErosionDilationSelector<float>(nFeaturesToSelect: 6, windowSize: 5);
            tapeOutF = tapeSelF.FitTransform(dataF);
        }

        AssertVectorsCloseFloat(fastF.MorphologicalScores, tapeSelF.MorphologicalScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void GranulometrySelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(128, 16, 9602);
        var dataF = ToFloatMatrix(data);

        var fast = new GranulometrySelector<double>(nFeaturesToSelect: 6, maxWindowSize: 5);
        var fastOut = fast.FitTransform(data);

        GranulometrySelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new GranulometrySelector<double>(nFeaturesToSelect: 6, maxWindowSize: 5);
            tapeOut = tapeSel.FitTransform(data);
        }

        AssertVectorsClose(fast.GranulometryScores, tapeSel.GranulometryScores, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new GranulometrySelector<float>(nFeaturesToSelect: 6, maxWindowSize: 5);
        var fastOutF = fastF.FitTransform(dataF);

        GranulometrySelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new GranulometrySelector<float>(nFeaturesToSelect: 6, maxWindowSize: 5);
            tapeOutF = tapeSelF.FitTransform(dataF);
        }

        AssertVectorsCloseFloat(fastF.GranulometryScores, tapeSelF.GranulometryScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void RegressionElasticNetSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 12, 9603);
        var target = CreateTargetDouble(data, 9613);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new RegFs.ElasticNetSelector<double>(nFeaturesToSelect: 5, alpha: 0.2, l1Ratio: 0.5, maxIterations: 100, tolerance: 1e-6);
        var fastOut = fast.FitTransform(data, target);

        RegFs.ElasticNetSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new RegFs.ElasticNetSelector<double>(nFeaturesToSelect: 5, alpha: 0.2, l1Ratio: 0.5, maxIterations: 100, tolerance: 1e-6);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.Coefficients, tapeSel.Coefficients, 1e-9);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new RegFs.ElasticNetSelector<float>(nFeaturesToSelect: 5, alpha: 0.2, l1Ratio: 0.5, maxIterations: 100, tolerance: 1e-5);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        RegFs.ElasticNetSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new RegFs.ElasticNetSelector<float>(nFeaturesToSelect: 5, alpha: 0.2, l1Ratio: 0.5, maxIterations: 100, tolerance: 1e-5);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.Coefficients, tapeSelF.Coefficients, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void RidgeImportanceSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9604);
        var target = CreateTargetDouble(data, 9614);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new RegFs.RidgeImportanceSelector<double>(nFeaturesToSelect: 6, alpha: 1.0);
        var fastOut = fast.FitTransform(data, target);

        RegFs.RidgeImportanceSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new RegFs.RidgeImportanceSelector<double>(nFeaturesToSelect: 6, alpha: 1.0);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.Coefficients, tapeSel.Coefficients, 1e-9);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new RegFs.RidgeImportanceSelector<float>(nFeaturesToSelect: 6, alpha: 1.0);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        RegFs.RidgeImportanceSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new RegFs.RidgeImportanceSelector<float>(nFeaturesToSelect: 6, alpha: 1.0);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.Coefficients, tapeSelF.Coefficients, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void L1RegularizationSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 12, 9605);
        var target = CreateTargetDouble(data, 9615);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new SparsityFs.L1RegularizationSelector<double>(nFeaturesToSelect: 5, alpha: 0.15, maxIterations: 500);
        var fastOut = fast.FitTransform(data, target);

        SparsityFs.L1RegularizationSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new SparsityFs.L1RegularizationSelector<double>(nFeaturesToSelect: 5, alpha: 0.15, maxIterations: 500);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.Coefficients, tapeSel.Coefficients, 1e-5);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new SparsityFs.L1RegularizationSelector<float>(nFeaturesToSelect: 5, alpha: 0.15, maxIterations: 500);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        SparsityFs.L1RegularizationSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new SparsityFs.L1RegularizationSelector<float>(nFeaturesToSelect: 5, alpha: 0.15, maxIterations: 500);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.Coefficients, tapeSelF.Coefficients, 1e-3f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void SparsityElasticNetSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 12, 9606);
        var target = CreateTargetDouble(data, 9616);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new SparsityFs.ElasticNetSelector<double>(nFeaturesToSelect: 5, alpha: 0.2, l1Ratio: 0.5, maxIterations: 500);
        var fastOut = fast.FitTransform(data, target);

        SparsityFs.ElasticNetSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new SparsityFs.ElasticNetSelector<double>(nFeaturesToSelect: 5, alpha: 0.2, l1Ratio: 0.5, maxIterations: 500);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.Coefficients, tapeSel.Coefficients, 1e-5);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new SparsityFs.ElasticNetSelector<float>(nFeaturesToSelect: 5, alpha: 0.2, l1Ratio: 0.5, maxIterations: 500);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        SparsityFs.ElasticNetSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new SparsityFs.ElasticNetSelector<float>(nFeaturesToSelect: 5, alpha: 0.2, l1Ratio: 0.5, maxIterations: 500);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.Coefficients, tapeSelF.Coefficients, 1e-3f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void Wave96_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var data = CreateDataDouble(512, 64, 9699);
        var target = CreateTargetDouble(data, 9698);
        var smallData = CreateDataDouble(256, 32, 9697);
        var smallTarget = CreateTargetDouble(smallData, 9696);

        var edCheck = new ErosionDilationSelector<double>(nFeaturesToSelect: 16, windowSize: 5);
        var edOut = edCheck.FitTransform(data);
        AssertSelectedColumnsMatch(data, edOut, edCheck.SelectedIndices, expectedColumns: 16);

        RunBench("ErosionDilationSelector.FitTransform", 5, data.Rows, 16, () =>
        {
            var s = new ErosionDilationSelector<double>(nFeaturesToSelect: 16, windowSize: 5);
            return s.FitTransform(data);
        });

        var granCheck = new GranulometrySelector<double>(nFeaturesToSelect: 16, maxWindowSize: 5);
        var granOut = granCheck.FitTransform(data);
        AssertSelectedColumnsMatch(data, granOut, granCheck.SelectedIndices, expectedColumns: 16);

        RunBench("GranulometrySelector.FitTransform", 5, data.Rows, 16, () =>
        {
            var s = new GranulometrySelector<double>(nFeaturesToSelect: 16, maxWindowSize: 5);
            return s.FitTransform(data);
        });

        var regEnCheck = new RegFs.ElasticNetSelector<double>(nFeaturesToSelect: 16, alpha: 0.2, l1Ratio: 0.5, maxIterations: 50, tolerance: 1e-4);
        var regEnOut = regEnCheck.FitTransform(smallData, smallTarget);
        AssertSelectedColumnsMatch(smallData, regEnOut, regEnCheck.SelectedIndices, expectedColumns: 16);

        RunBench("Regression.ElasticNetSelector.FitTransform", 3, smallData.Rows, 16, () =>
        {
            var s = new RegFs.ElasticNetSelector<double>(nFeaturesToSelect: 16, alpha: 0.2, l1Ratio: 0.5, maxIterations: 50, tolerance: 1e-4);
            return s.FitTransform(smallData, smallTarget);
        });

        var ridgeCheck = new RegFs.RidgeImportanceSelector<double>(nFeaturesToSelect: 16, alpha: 1.0);
        var ridgeOut = ridgeCheck.FitTransform(data, target);
        AssertSelectedColumnsMatch(data, ridgeOut, ridgeCheck.SelectedIndices, expectedColumns: 16);

        RunBench("RidgeImportanceSelector.FitTransform", 5, data.Rows, 16, () =>
        {
            var s = new RegFs.RidgeImportanceSelector<double>(nFeaturesToSelect: 16, alpha: 1.0);
            return s.FitTransform(data, target);
        });

        var l1Check = new SparsityFs.L1RegularizationSelector<double>(nFeaturesToSelect: 16, alpha: 0.15, maxIterations: 200);
        var l1Out = l1Check.FitTransform(smallData, smallTarget);
        AssertSelectedColumnsMatch(smallData, l1Out, l1Check.SelectedIndices, expectedColumns: 16);

        RunBench("L1RegularizationSelector.FitTransform", 3, smallData.Rows, 16, () =>
        {
            var s = new SparsityFs.L1RegularizationSelector<double>(nFeaturesToSelect: 16, alpha: 0.15, maxIterations: 200);
            return s.FitTransform(smallData, smallTarget);
        });

        var spEnCheck = new SparsityFs.ElasticNetSelector<double>(nFeaturesToSelect: 16, alpha: 0.2, l1Ratio: 0.5, maxIterations: 200);
        var spEnOut = spEnCheck.FitTransform(smallData, smallTarget);
        AssertSelectedColumnsMatch(smallData, spEnOut, spEnCheck.SelectedIndices, expectedColumns: 16);

        RunBench("Sparsity.ElasticNetSelector.FitTransform", 3, smallData.Rows, 16, () =>
        {
            var s = new SparsityFs.ElasticNetSelector<double>(nFeaturesToSelect: 16, alpha: 0.2, l1Ratio: 0.5, maxIterations: 200);
            return s.FitTransform(smallData, smallTarget);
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

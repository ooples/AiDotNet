using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Enums;
using AiDotNet.Preprocessing.FeatureSelection.Distribution;
using AiDotNet.Preprocessing.FeatureSelection.Imbalanced;
using AiDotNet.Preprocessing.FeatureSelection.Nonlinear;
using AiDotNet.Preprocessing.FeatureSelection.Redundancy;
using AiDotNet.Preprocessing.FeatureSelection.Spectral;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;
using NonparametricDcor = AiDotNet.Preprocessing.FeatureSelection.Nonparametric;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave95HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave95HotpathTests(ITestOutputHelper output)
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
                    double mode = (j % 3 == 0 && i % 2 == 0) ? 4.0 : 0.0;
                    double wave = Math.Sin(2.0 * Math.PI * i / (4.0 + (j % 7))) * (1.0 + j % 3);
                    double noise = (rng.NextDouble() * 2.0 - 1.0) * (0.5 + (j % 4) * 0.25);
                    m[i, j] = mode + wave + noise;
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

    private static Vector<double> CreateContinuousTargetDouble(Matrix<double> data, int seed)
    {
        var rng = new Random(seed);
        var v = new Vector<double>(data.Rows);
        for (int i = 0; i < data.Rows; i++)
            v[i] = 1.5 * data[i, 0] - 0.8 * data[i, 1] + 0.4 * data[i, 2] * data[i, 2] + 0.1 * (rng.NextDouble() - 0.5);
        return v;
    }

    private static Vector<double> CreateImbalancedClassTargetDouble(int rows)
    {
        var v = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            int mod = i % 10;
            v[i] = mod == 0 ? 2.0 : (mod <= 2 ? 1.0 : 0.0);
        }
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
    public void ModalitySelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(128, 16, 9501);
        var dataF = ToFloatMatrix(data);

        var fast = new ModalitySelector<double>(nFeaturesToSelect: 6, nBins: 20, targetModality: 2);
        var fastOut = fast.FitTransform(data);

        ModalitySelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new ModalitySelector<double>(nFeaturesToSelect: 6, nBins: 20, targetModality: 2);
            tapeOut = tapeSel.FitTransform(data);
        }

        Assert.Equal(tapeSel.ModalityCounts, fast.ModalityCounts);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new ModalitySelector<float>(nFeaturesToSelect: 6, nBins: 20, targetModality: 2);
        var fastOutF = fastF.FitTransform(dataF);

        ModalitySelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new ModalitySelector<float>(nFeaturesToSelect: 6, nBins: 20, targetModality: 2);
            tapeOutF = tapeSelF.FitTransform(dataF);
        }

        Assert.Equal(tapeSelF.ModalityCounts, fastF.ModalityCounts);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void MutualInformationSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(128, 16, 9502);
        var target = CreateContinuousTargetDouble(data, 9512);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new MutualInformationSelector<double>(nFeaturesToSelect: 6, nBins: 10);
        var fastOut = fast.FitTransform(data, target);

        MutualInformationSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new MutualInformationSelector<double>(nFeaturesToSelect: 6, nBins: 10);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.MIValues, tapeSel.MIValues, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new MutualInformationSelector<float>(nFeaturesToSelect: 6, nBins: 10);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        MutualInformationSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new MutualInformationSelector<float>(nFeaturesToSelect: 6, nBins: 10);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.MIValues, tapeSelF.MIValues, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void NonparametricDistanceCorrelationSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(64, 16, 9503);
        var target = CreateContinuousTargetDouble(data, 9513);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new NonparametricDcor.DistanceCorrelationSelector<double>(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(data, target);

        NonparametricDcor.DistanceCorrelationSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new NonparametricDcor.DistanceCorrelationSelector<double>(nFeaturesToSelect: 6);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.DcorScores, tapeSel.DcorScores, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new NonparametricDcor.DistanceCorrelationSelector<float>(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        NonparametricDcor.DistanceCorrelationSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new NonparametricDcor.DistanceCorrelationSelector<float>(nFeaturesToSelect: 6);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.DcorScores, tapeSelF.DcorScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void CorrelationClusterSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(128, 16, 9504);
        for (int i = 0; i < 128; i++)
            data[i, 3] = data[i, 0] * 0.98 + 0.02 * data[i, 4]; // correlated duplicate
        var target = CreateContinuousTargetDouble(data, 9514);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new CorrelationClusterSelector<double>(nFeaturesToSelect: 6, correlationThreshold: 0.75);
        var fastOut = fast.FitTransform(data, target);

        CorrelationClusterSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new CorrelationClusterSelector<double>(nFeaturesToSelect: 6, correlationThreshold: 0.75);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.ClusterRepresentativeScores, tapeSel.ClusterRepresentativeScores, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new CorrelationClusterSelector<float>(nFeaturesToSelect: 6, correlationThreshold: 0.75);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        CorrelationClusterSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new CorrelationClusterSelector<float>(nFeaturesToSelect: 6, correlationThreshold: 0.75);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.ClusterRepresentativeScores, tapeSelF.ClusterRepresentativeScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void ClassWeightedFS_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(120, 16, 9505);
        var target = CreateImbalancedClassTargetDouble(120);
        for (int i = 0; i < 120; i++)
            data[i, 0] += target[i] * 2.0;
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new ClassWeightedFS<double>(nFeaturesToSelect: 6, weightingStrategy: ClassWeightingStrategy.Balanced);
        var fastOut = fast.FitTransform(data, target);

        ClassWeightedFS<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new ClassWeightedFS<double>(nFeaturesToSelect: 6, weightingStrategy: ClassWeightingStrategy.Balanced);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.ClassWeights, tapeSel.ClassWeights, 1e-10);
        AssertVectorsClose(fast.FeatureScores, tapeSel.FeatureScores, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new ClassWeightedFS<float>(nFeaturesToSelect: 6, weightingStrategy: ClassWeightingStrategy.Sqrt);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        ClassWeightedFS<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new ClassWeightedFS<float>(nFeaturesToSelect: 6, weightingStrategy: ClassWeightingStrategy.Sqrt);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.ClassWeights, tapeSelF.ClassWeights, 1e-4f);
        AssertVectorsCloseFloat(fastF.FeatureScores, tapeSelF.FeatureScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void SpectralEntropySelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(128, 16, 9506);
        var dataF = ToFloatMatrix(data);

        var fast = new SpectralEntropySelector<double>(nFeaturesToSelect: 6, windowSize: 32);
        var fastOut = fast.FitTransform(data);

        SpectralEntropySelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new SpectralEntropySelector<double>(nFeaturesToSelect: 6, windowSize: 32);
            tapeOut = tapeSel.FitTransform(data);
        }

        AssertVectorsClose(fast.SpectralEntropyScores, tapeSel.SpectralEntropyScores, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new SpectralEntropySelector<float>(nFeaturesToSelect: 6, windowSize: 32);
        var fastOutF = fastF.FitTransform(dataF);

        SpectralEntropySelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new SpectralEntropySelector<float>(nFeaturesToSelect: 6, windowSize: 32);
            tapeOutF = tapeSelF.FitTransform(dataF);
        }

        AssertVectorsCloseFloat(fastF.SpectralEntropyScores, tapeSelF.SpectralEntropyScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void Wave95_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var data = CreateDataDouble(512, 64, 9599);
        var contTarget = CreateContinuousTargetDouble(data, 9598);
        var clsTarget = CreateImbalancedClassTargetDouble(512);
        var dcorData = CreateDataDouble(192, 32, 9597);
        var dcorTarget = CreateContinuousTargetDouble(dcorData, 9596);

        RunBench("ModalitySelector.FitTransform", 5, 512, 16, () =>
        {
            var s = new ModalitySelector<double>(nFeaturesToSelect: 16, nBins: 30, targetModality: 2);
            return s.FitTransform(data);
        });

        RunBench("MutualInformationSelector.FitTransform", 5, 512, 16, () =>
        {
            var s = new MutualInformationSelector<double>(nFeaturesToSelect: 16, nBins: 10);
            return s.FitTransform(data, contTarget);
        });

        RunBench("Nonparametric.DistanceCorrelationSelector.FitTransform", 3, 192, 16, () =>
        {
            var s = new NonparametricDcor.DistanceCorrelationSelector<double>(nFeaturesToSelect: 16);
            return s.FitTransform(dcorData, dcorTarget);
        });

        var corrPreflight = new CorrelationClusterSelector<double>(nFeaturesToSelect: 16, correlationThreshold: 0.8);
        var corrOut = corrPreflight.FitTransform(data, contTarget);
        Assert.NotNull(corrPreflight.SelectedIndices);
        Assert.InRange(corrPreflight.SelectedIndices.Length, 1, 16);
        Assert.Equal(512, corrOut.Rows);
        Assert.Equal(corrPreflight.SelectedIndices.Length, corrOut.Columns);

        RunBench("CorrelationClusterSelector.FitTransform", 5, 512, corrOut.Columns, () =>
        {
            var s = new CorrelationClusterSelector<double>(nFeaturesToSelect: 16, correlationThreshold: 0.8);
            return s.FitTransform(data, contTarget);
        });

        RunBench("ClassWeightedFS.FitTransform", 5, 512, 16, () =>
        {
            var s = new ClassWeightedFS<double>(nFeaturesToSelect: 16);
            return s.FitTransform(data, clsTarget);
        });

        RunBench("SpectralEntropySelector.FitTransform", 5, 512, 16, () =>
        {
            var s = new SpectralEntropySelector<double>(nFeaturesToSelect: 16, windowSize: 32);
            return s.FitTransform(data);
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

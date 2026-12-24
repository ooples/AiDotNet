using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Statistical;
using AiDotNet.Preprocessing.FeatureSelection.TimeSeries;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave94HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave94HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static Matrix<double> CreateTimeSeriesDouble(int rows, int cols, int seed)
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
                    double period = (j % 4) switch { 0 => 7.0, 1 => 12.0, 2 => 24.0, _ => 52.0 };
                    double seasonal = (j % 2 == 0 ? 1.5 : 0.4) * Math.Sin(2.0 * Math.PI * i / period + j * 0.3);
                    double noise = (rng.NextDouble() * 2.0 - 1.0) * (0.2 + (j % 5) * 0.3);
                    double v = seasonal + noise;
                    if (j == cols - 2)
                        v = Math.Round(v * 2.0) * 0.5; // ties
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

    private static Vector<double> CreateContinuousTargetDouble(Matrix<double> data, int seed)
    {
        var rng = new Random(seed);
        var v = new Vector<double>(data.Rows);
        for (int i = 0; i < data.Rows; i++)
        {
            int srcIdx = Math.Max(0, i - 2);
            v[i] = 1.8 * data[srcIdx, 0] - 1.2 * data[i, 1] + 0.4 * data[i, 2] + 0.1 * (rng.NextDouble() - 0.5);
        }
        return v;
    }

    private static Vector<double> CreateClassTargetDouble(int rows, int numClasses)
    {
        var v = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
            v[i] = i % numClasses;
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
        {
            if (double.IsPositiveInfinity(expected[i]))
                Assert.True(double.IsPositiveInfinity(actual[i]), $"Index {i}: expected +Inf, actual={actual[i]}");
            else
                Assert.True(Math.Abs(actual[i] - expected[i]) <= tol, $"Index {i}: actual={actual[i]}, expected={expected[i]}");
        }
    }

    private static void AssertVectorsCloseFloat(Vector<float>? actual, Vector<float>? expected, float tol)
    {
        Assert.NotNull(actual);
        Assert.NotNull(expected);
        if (actual is null || expected is null)
            return;

        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (float.IsPositiveInfinity(expected[i]))
                Assert.True(float.IsPositiveInfinity(actual[i]), $"Index {i}: expected +Inf, actual={actual[i]}");
            else
                Assert.True(Math.Abs(actual[i] - expected[i]) <= tol, $"Index {i}: actual={actual[i]}, expected={expected[i]}");
        }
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
    public void AutocorrelationFS_Parity_DoubleFloatAndTape()
    {
        var data = CreateTimeSeriesDouble(128, 16, 9401);
        var dataF = ToFloatMatrix(data);

        var fast = new AutocorrelationFS<double>(nFeaturesToSelect: 6, maxLag: 10, minAutocorrelation: 0.1);
        var fastOut = fast.FitTransform(data);

        AutocorrelationFS<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new AutocorrelationFS<double>(nFeaturesToSelect: 6, maxLag: 10, minAutocorrelation: 0.1);
            tapeOut = tapeSel.FitTransform(data);
        }

        AssertVectorsClose(fast.AutocorrelationScores, tapeSel.AutocorrelationScores, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new AutocorrelationFS<float>(nFeaturesToSelect: 6, maxLag: 10, minAutocorrelation: 0.1);
        var fastOutF = fastF.FitTransform(dataF);

        AutocorrelationFS<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new AutocorrelationFS<float>(nFeaturesToSelect: 6, maxLag: 10, minAutocorrelation: 0.1);
            tapeOutF = tapeSelF.FitTransform(dataF);
        }

        AssertVectorsCloseFloat(fastF.AutocorrelationScores, tapeSelF.AutocorrelationScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void LaggedCorrelationSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateTimeSeriesDouble(128, 16, 9402);
        var target = CreateContinuousTargetDouble(data, 9412);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new LaggedCorrelationSelector<double>(nFeaturesToSelect: 6, minLag: 0, maxLag: 8);
        var fastOut = fast.FitTransform(data, target);

        LaggedCorrelationSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new LaggedCorrelationSelector<double>(nFeaturesToSelect: 6, minLag: 0, maxLag: 8);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.CorrelationScores, tapeSel.CorrelationScores, 1e-10);
        Assert.Equal(tapeSel.BestLags, fast.BestLags);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new LaggedCorrelationSelector<float>(nFeaturesToSelect: 6, minLag: 0, maxLag: 8);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        LaggedCorrelationSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new LaggedCorrelationSelector<float>(nFeaturesToSelect: 6, minLag: 0, maxLag: 8);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.CorrelationScores, tapeSelF.CorrelationScores, 1e-4f);
        Assert.Equal(tapeSelF.BestLags, fastF.BestLags);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void SeasonalityFS_Parity_DoubleFloatAndTape()
    {
        var data = CreateTimeSeriesDouble(128, 16, 9403);
        var dataF = ToFloatMatrix(data);

        var fast = new SeasonalityFS<double>(nFeaturesToSelect: 6, seasonalPeriods: new[] { 7, 12, 24, 52 });
        var fastOut = fast.FitTransform(data);

        SeasonalityFS<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new SeasonalityFS<double>(nFeaturesToSelect: 6, seasonalPeriods: new[] { 7, 12, 24, 52 });
            tapeOut = tapeSel.FitTransform(data);
        }

        AssertVectorsClose(fast.SeasonalityScores, tapeSel.SeasonalityScores, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new SeasonalityFS<float>(nFeaturesToSelect: 6, seasonalPeriods: new[] { 7, 12, 24, 52 });
        var fastOutF = fastF.FitTransform(dataF);

        SeasonalityFS<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new SeasonalityFS<float>(nFeaturesToSelect: 6, seasonalPeriods: new[] { 7, 12, 24, 52 });
            tapeOutF = tapeSelF.FitTransform(dataF);
        }

        AssertVectorsCloseFloat(fastF.SeasonalityScores, tapeSelF.SeasonalityScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void ANOVASelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateTimeSeriesDouble(120, 16, 9404);
        var target = CreateClassTargetDouble(120, 4);
        for (int i = 0; i < 120; i++)
            data[i, 0] += target[i] * 2.5;
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new ANOVASelector<double>(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(data, target);

        ANOVASelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new ANOVASelector<double>(nFeaturesToSelect: 6);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.FStatistics, tapeSel.FStatistics, 1e-9);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new ANOVASelector<float>(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        ANOVASelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new ANOVASelector<float>(nFeaturesToSelect: 6);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.FStatistics, tapeSelF.FStatistics, 1e-3f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void KendallTauSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateTimeSeriesDouble(80, 16, 9405);
        var target = CreateContinuousTargetDouble(data, 9415);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new KendallTauSelector<double>(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(data, target);

        KendallTauSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new KendallTauSelector<double>(nFeaturesToSelect: 6);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.TauScores, tapeSel.TauScores, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new KendallTauSelector<float>(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        KendallTauSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new KendallTauSelector<float>(nFeaturesToSelect: 6);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.TauScores, tapeSelF.TauScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void StatisticalSpearmanCorrelationSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateTimeSeriesDouble(96, 16, 9406);
        var target = CreateContinuousTargetDouble(data, 9416);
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

        AssertVectorsClose(fast.CorrelationScores, tapeSel.CorrelationScores, 1e-10);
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

        AssertVectorsCloseFloat(fastF.CorrelationScores, tapeSelF.CorrelationScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void Wave94_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var data = CreateTimeSeriesDouble(512, 64, 9499);
        var contTarget = CreateContinuousTargetDouble(data, 9498);
        var clsTarget = CreateClassTargetDouble(512, 4);
        var tauData = CreateTimeSeriesDouble(256, 32, 9497);
        var tauTarget = CreateContinuousTargetDouble(tauData, 9496);

        var acCheck = new AutocorrelationFS<double>(nFeaturesToSelect: 16, maxLag: 10);
        var acOut = acCheck.FitTransform(data);
        AssertSelectedColumnsMatch(data, acOut, acCheck.SelectedIndices, expectedColumns: 16);

        RunBench("AutocorrelationFS.FitTransform", 5, data.Rows, 16, () =>
        {
            var s = new AutocorrelationFS<double>(nFeaturesToSelect: 16, maxLag: 10);
            return s.FitTransform(data);
        });

        var lcCheck = new LaggedCorrelationSelector<double>(nFeaturesToSelect: 16, minLag: 0, maxLag: 10);
        var lcOut = lcCheck.FitTransform(data, contTarget);
        AssertSelectedColumnsMatch(data, lcOut, lcCheck.SelectedIndices, expectedColumns: 16);

        RunBench("LaggedCorrelationSelector.FitTransform", 5, data.Rows, 16, () =>
        {
            var s = new LaggedCorrelationSelector<double>(nFeaturesToSelect: 16, minLag: 0, maxLag: 10);
            return s.FitTransform(data, contTarget);
        });

        var seaCheck = new SeasonalityFS<double>(nFeaturesToSelect: 16);
        var seaOut = seaCheck.FitTransform(data);
        AssertSelectedColumnsMatch(data, seaOut, seaCheck.SelectedIndices, expectedColumns: 16);

        RunBench("SeasonalityFS.FitTransform", 5, data.Rows, 16, () =>
        {
            var s = new SeasonalityFS<double>(nFeaturesToSelect: 16);
            return s.FitTransform(data);
        });

        var anovaCheck = new ANOVASelector<double>(nFeaturesToSelect: 16);
        var anovaOut = anovaCheck.FitTransform(data, clsTarget);
        AssertSelectedColumnsMatch(data, anovaOut, anovaCheck.SelectedIndices, expectedColumns: 16);

        RunBench("ANOVASelector.FitTransform", 5, data.Rows, 16, () =>
        {
            var s = new ANOVASelector<double>(nFeaturesToSelect: 16);
            return s.FitTransform(data, clsTarget);
        });

        var tauCheck = new KendallTauSelector<double>(nFeaturesToSelect: 16);
        var tauOut = tauCheck.FitTransform(tauData, tauTarget);
        AssertSelectedColumnsMatch(tauData, tauOut, tauCheck.SelectedIndices, expectedColumns: 16);

        RunBench("KendallTauSelector.FitTransform", 3, tauData.Rows, 16, () =>
        {
            var s = new KendallTauSelector<double>(nFeaturesToSelect: 16);
            return s.FitTransform(tauData, tauTarget);
        });

        var spCheck = new SpearmanCorrelationSelector<double>(nFeaturesToSelect: 16);
        var spOut = spCheck.FitTransform(data, contTarget);
        AssertSelectedColumnsMatch(data, spOut, spCheck.SelectedIndices, expectedColumns: 16);

        RunBench("Statistical.SpearmanCorrelationSelector.FitTransform", 5, data.Rows, 16, () =>
        {
            var s = new SpearmanCorrelationSelector<double>(nFeaturesToSelect: 16);
            return s.FitTransform(data, contTarget);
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

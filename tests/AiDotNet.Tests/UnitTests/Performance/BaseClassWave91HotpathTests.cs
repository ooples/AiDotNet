using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Quantile;
using AiDotNet.Preprocessing.FeatureSelection.Range;
using AiDotNet.Preprocessing.FeatureSelection.Redundancy;
using AiDotNet.Preprocessing.FeatureSelection.Similarity;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave91HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave91HotpathTests(ITestOutputHelper output)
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
                    m[i, j] = shift + (rng.NextDouble() * 2.0 - 1.0) * scale;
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
    public void QuantileRatioSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9101);
        var dataF = ToFloatMatrix(data);

        var fast = new QuantileRatioSelector<double>(nFeaturesToSelect: 6, upperQuantile: 0.90, lowerQuantile: 0.10);
        var fastOut = fast.FitTransform(data);

        QuantileRatioSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new QuantileRatioSelector<double>(nFeaturesToSelect: 6, upperQuantile: 0.90, lowerQuantile: 0.10);
            tapeOut = tapeSel.FitTransform(data);
        }

        AssertVectorsClose(fast.RatioValues, tapeSel.RatioValues, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new QuantileRatioSelector<float>(nFeaturesToSelect: 6, upperQuantile: 0.90, lowerQuantile: 0.10);
        var fastOutF = fastF.FitTransform(dataF);

        QuantileRatioSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new QuantileRatioSelector<float>(nFeaturesToSelect: 6, upperQuantile: 0.90, lowerQuantile: 0.10);
            tapeOutF = tapeSelF.FitTransform(dataF);
        }

        AssertVectorsCloseFloat(fastF.RatioValues, tapeSelF.RatioValues, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void IQRSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9102);
        var dataF = ToFloatMatrix(data);

        var fast = new IQRSelector<double>(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(data);

        IQRSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new IQRSelector<double>(nFeaturesToSelect: 6);
            tapeOut = tapeSel.FitTransform(data);
        }

        AssertVectorsClose(fast.IQRValues, tapeSel.IQRValues, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new IQRSelector<float>(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(dataF);

        IQRSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new IQRSelector<float>(nFeaturesToSelect: 6);
            tapeOutF = tapeSelF.FitTransform(dataF);
        }

        AssertVectorsCloseFloat(fastF.IQRValues, tapeSelF.IQRValues, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void MADSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9103);
        var dataF = ToFloatMatrix(data);

        var fast = new MADSelector<double>(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(data);

        MADSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new MADSelector<double>(nFeaturesToSelect: 6);
            tapeOut = tapeSel.FitTransform(data);
        }

        AssertVectorsClose(fast.MADValues, tapeSel.MADValues, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new MADSelector<float>(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(dataF);

        MADSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new MADSelector<float>(nFeaturesToSelect: 6);
            tapeOutF = tapeSelF.FitTransform(dataF);
        }

        AssertVectorsCloseFloat(fastF.MADValues, tapeSelF.MADValues, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void PercentileRangeSelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9104);
        var dataF = ToFloatMatrix(data);

        var fast = new PercentileRangeSelector<double>(nFeaturesToSelect: 6, lowerPercentile: 0.10, upperPercentile: 0.90);
        var fastOut = fast.FitTransform(data);

        PercentileRangeSelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new PercentileRangeSelector<double>(nFeaturesToSelect: 6, lowerPercentile: 0.10, upperPercentile: 0.90);
            tapeOut = tapeSel.FitTransform(data);
        }

        AssertVectorsClose(fast.RangeValues, tapeSel.RangeValues, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new PercentileRangeSelector<float>(nFeaturesToSelect: 6, lowerPercentile: 0.10, upperPercentile: 0.90);
        var fastOutF = fastF.FitTransform(dataF);

        PercentileRangeSelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new PercentileRangeSelector<float>(nFeaturesToSelect: 6, lowerPercentile: 0.10, upperPercentile: 0.90);
            tapeOutF = tapeSelF.FitTransform(dataF);
        }

        AssertVectorsCloseFloat(fastF.RangeValues, tapeSelF.RangeValues, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void MinimalRedundancySelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9105);
        var target = CreateTargetDouble(data, 9115);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new MinimalRedundancySelector<double>(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(data, target);

        MinimalRedundancySelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new MinimalRedundancySelector<double>(nFeaturesToSelect: 6);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.MRMRScores, tapeSel.MRMRScores, 1e-9);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new MinimalRedundancySelector<float>(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        MinimalRedundancySelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new MinimalRedundancySelector<float>(nFeaturesToSelect: 6);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.MRMRScores, tapeSelF.MRMRScores, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void CosineSimilaritySelector_Parity_DoubleFloatAndTape()
    {
        var data = CreateDataDouble(96, 16, 9106);
        var target = CreateTargetDouble(data, 9116);
        var dataF = ToFloatMatrix(data);
        var targetF = ToFloatVector(target);

        var fast = new CosineSimilaritySelector<double>(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(data, target);

        CosineSimilaritySelector<double> tapeSel;
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeSel = new CosineSimilaritySelector<double>(nFeaturesToSelect: 6);
            tapeOut = tapeSel.FitTransform(data, target);
        }

        AssertVectorsClose(fast.CosineSimilarities, tapeSel.CosineSimilarities, 1e-10);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(fastOut, tapeOut, 1e-12);

        var fastF = new CosineSimilaritySelector<float>(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(dataF, targetF);

        CosineSimilaritySelector<float> tapeSelF;
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeSelF = new CosineSimilaritySelector<float>(nFeaturesToSelect: 6);
            tapeOutF = tapeSelF.FitTransform(dataF, targetF);
        }

        AssertVectorsCloseFloat(fastF.CosineSimilarities, tapeSelF.CosineSimilarities, 1e-4f);
        Assert.Equal(tapeSelF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void Wave91_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var data = CreateDataDouble(512, 64, 9199);
        var target = CreateTargetDouble(data, 9198);

        QuantileRatioSelector<double>? qrSel = null;
        Matrix<double>? qrRes = null;
        RunBench("QuantileRatioSelector.FitTransform", 5, data.Rows, 16, () =>
        {
            qrSel = new QuantileRatioSelector<double>(nFeaturesToSelect: 16);
            qrRes = qrSel.FitTransform(data);
            return qrRes;
        });
        Assert.NotNull(qrSel);
        Assert.NotNull(qrRes);
        if (qrSel is not null && qrRes is not null)
        {
            AssertSelectedColumnsMatch(data, qrRes, qrSel.SelectedIndices, expectedColumns: 16);
        }

        IQRSelector<double>? iqrSel = null;
        Matrix<double>? iqrRes = null;
        RunBench("IQRSelector.FitTransform", 5, data.Rows, 16, () =>
        {
            iqrSel = new IQRSelector<double>(nFeaturesToSelect: 16);
            iqrRes = iqrSel.FitTransform(data);
            return iqrRes;
        });
        Assert.NotNull(iqrSel);
        Assert.NotNull(iqrRes);
        if (iqrSel is not null && iqrRes is not null)
        {
            AssertSelectedColumnsMatch(data, iqrRes, iqrSel.SelectedIndices, expectedColumns: 16);
        }

        MADSelector<double>? madSel = null;
        Matrix<double>? madRes = null;
        RunBench("MADSelector.FitTransform", 5, data.Rows, 16, () =>
        {
            madSel = new MADSelector<double>(nFeaturesToSelect: 16);
            madRes = madSel.FitTransform(data);
            return madRes;
        });
        Assert.NotNull(madSel);
        Assert.NotNull(madRes);
        if (madSel is not null && madRes is not null)
        {
            AssertSelectedColumnsMatch(data, madRes, madSel.SelectedIndices, expectedColumns: 16);
        }

        PercentileRangeSelector<double>? prSel = null;
        Matrix<double>? prRes = null;
        RunBench("PercentileRangeSelector.FitTransform", 5, data.Rows, 16, () =>
        {
            prSel = new PercentileRangeSelector<double>(nFeaturesToSelect: 16);
            prRes = prSel.FitTransform(data);
            return prRes;
        });
        Assert.NotNull(prSel);
        Assert.NotNull(prRes);
        if (prSel is not null && prRes is not null)
        {
            AssertSelectedColumnsMatch(data, prRes, prSel.SelectedIndices, expectedColumns: 16);
        }

        MinimalRedundancySelector<double>? mrmrSel = null;
        Matrix<double>? mrmrRes = null;
        RunBench("MinimalRedundancySelector.FitTransform", 5, data.Rows, 16, () =>
        {
            mrmrSel = new MinimalRedundancySelector<double>(nFeaturesToSelect: 16);
            mrmrRes = mrmrSel.FitTransform(data, target);
            return mrmrRes;
        });
        Assert.NotNull(mrmrSel);
        Assert.NotNull(mrmrRes);
        if (mrmrSel is not null && mrmrRes is not null)
        {
            AssertSelectedColumnsMatch(data, mrmrRes, mrmrSel.SelectedIndices, expectedColumns: 16);
        }

        CosineSimilaritySelector<double>? cosSel = null;
        Matrix<double>? cosRes = null;
        RunBench("CosineSimilaritySelector.FitTransform", 5, data.Rows, 16, () =>
        {
            cosSel = new CosineSimilaritySelector<double>(nFeaturesToSelect: 16);
            cosRes = cosSel.FitTransform(data, target);
            return cosRes;
        });
        Assert.NotNull(cosSel);
        Assert.NotNull(cosRes);
        if (cosSel is not null && cosRes is not null)
        {
            AssertSelectedColumnsMatch(data, cosRes, cosSel.SelectedIndices, expectedColumns: 16);
        }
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

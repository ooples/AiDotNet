using AiDotNet.Tests.Helpers;
using System;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Texture;
using AiDotNet.Preprocessing.FeatureSelection.Unsupervised;
using AiDotNet.Preprocessing.FeatureSelection.Wavelet;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave99HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave99HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static Matrix<double> MakeSignalDataDouble(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
            {
                double scale = 1.0 + (j % 5) * 0.7;
                double baseVal = Math.Sin(0.15 * i * (1 + (j % 4))) * scale + (rng.NextDouble() * 2.0 - 1.0) * 0.5;
                if (j > 0 && j % 7 == 0)
                    baseVal = x[i, j - 1] * 1.02 + (rng.NextDouble() - 0.5) * 0.05;
                x[i, j] = baseVal + (j % 3 == 0 ? 3.5 : 0.0);
            }
        }
        return x;
    }

    private static Matrix<float> MakeSignalDataFloat(int n, int p, int seed)
    {
        var xd = MakeSignalDataDouble(n, p, seed);
        var x = new Matrix<float>(n, p);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < p; j++)
                x[i, j] = (float)xd[i, j];
        return x;
    }

    private static void AssertVectorsClose(Vector<double>? actual, Vector<double>? expected, double tol)
    {
        Assert.NotNull(actual);
        Assert.NotNull(expected);
        if (actual is null || expected is null)
            return;
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(actual[i] - expected[i]) <= tol * Math.Max(1.0f, Math.Abs(expected[i])), $"Index {i}: actual={actual[i]}, expected={expected[i]}");
    }

    private static void AssertVectorsClose(Vector<float>? actual, Vector<float>? expected, float tol)
    {
        Assert.NotNull(actual);
        Assert.NotNull(expected);
        if (actual is null || expected is null)
            return;
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(actual[i] - expected[i]) <= tol * Math.Max(1.0f, Math.Abs(expected[i])), $"Index {i}: actual={actual[i]}, expected={expected[i]}");
    }

    private static void AssertMatricesClose(Matrix<double>? actual, Matrix<double>? expected, double tol)
    {
        Assert.NotNull(actual);
        Assert.NotNull(expected);
        if (actual is null || expected is null)
            return;
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
            for (int j = 0; j < expected.Columns; j++)
                Assert.True(Math.Abs(actual[i, j] - expected[i, j]) <= tol, $"Cell ({i},{j}): actual={actual[i, j]}, expected={expected[i, j]}");
    }

    private static void AssertMatricesClose(Matrix<float>? actual, Matrix<float>? expected, float tol)
    {
        Assert.NotNull(actual);
        Assert.NotNull(expected);
        if (actual is null || expected is null)
            return;
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
            for (int j = 0; j < expected.Columns; j++)
                Assert.True(Math.Abs(actual[i, j] - expected[i, j]) <= tol, $"Cell ({i},{j}): actual={actual[i, j]}, expected={expected[i, j]}");
    }

    [Fact]
    public void HaralickSelector_Parity_DoubleFloatAndTape()
    {
        var xd = MakeSignalDataDouble(128, 18, 101);

        var fastD = new HaralickSelector<double>(nFeaturesToSelect: 6, nLevels: 16);
        fastD.Fit(xd);
        var fastOutD = fastD.Transform(xd);

        var tapeD = new HaralickSelector<double>(nFeaturesToSelect: 6, nLevels: 16);
        Matrix<double> tapeOutD;
        using (var tape = new GradientTape<double>())
        {
            tapeD.Fit(xd);
            tapeOutD = tapeD.Transform(xd);
        }

        AssertVectorsClose(fastD.TextureScores, tapeD.TextureScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatricesClose(fastOutD, tapeOutD, 1e-12);

        var xf = MakeSignalDataFloat(128, 18, 101);
        var fastF = new HaralickSelector<float>(nFeaturesToSelect: 6, nLevels: 16);
        fastF.Fit(xf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new HaralickSelector<float>(nFeaturesToSelect: 6, nLevels: 16);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertVectorsClose(fastF.TextureScores, tapeF.TextureScores, 1e-3f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void LocalBinaryPatternSelector_Parity_DoubleFloatAndTape()
    {
        var xd = MakeSignalDataDouble(128, 18, 202);

        var fastD = new LocalBinaryPatternSelector<double>(nFeaturesToSelect: 6, neighborhoodSize: 5);
        fastD.Fit(xd);
        var fastOutD = fastD.Transform(xd);

        var tapeD = new LocalBinaryPatternSelector<double>(nFeaturesToSelect: 6, neighborhoodSize: 5);
        Matrix<double> tapeOutD;
        using (var tape = new GradientTape<double>())
        {
            tapeD.Fit(xd);
            tapeOutD = tapeD.Transform(xd);
        }

        AssertVectorsClose(fastD.PatternScores, tapeD.PatternScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatricesClose(fastOutD, tapeOutD, 1e-12);

        var xf = MakeSignalDataFloat(128, 18, 202);
        var fastF = new LocalBinaryPatternSelector<float>(nFeaturesToSelect: 6, neighborhoodSize: 5);
        fastF.Fit(xf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new LocalBinaryPatternSelector<float>(nFeaturesToSelect: 6, neighborhoodSize: 5);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertVectorsClose(fastF.PatternScores, tapeF.PatternScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void WaveletEntropySelector_Parity_DoubleFloatAndTape()
    {
        var xd = MakeSignalDataDouble(128, 18, 303);

        var fastD = new WaveletEntropySelector<double>(nFeaturesToSelect: 6, decompositionLevel: 3);
        fastD.Fit(xd);
        var fastOutD = fastD.Transform(xd);

        var tapeD = new WaveletEntropySelector<double>(nFeaturesToSelect: 6, decompositionLevel: 3);
        Matrix<double> tapeOutD;
        using (var tape = new GradientTape<double>())
        {
            tapeD.Fit(xd);
            tapeOutD = tapeD.Transform(xd);
        }

        AssertVectorsClose(fastD.WaveletEntropyScores, tapeD.WaveletEntropyScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatricesClose(fastOutD, tapeOutD, 1e-12);

        var xf = MakeSignalDataFloat(128, 18, 303);
        var fastF = new WaveletEntropySelector<float>(nFeaturesToSelect: 6, decompositionLevel: 3);
        fastF.Fit(xf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new WaveletEntropySelector<float>(nFeaturesToSelect: 6, decompositionLevel: 3);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertVectorsClose(fastF.WaveletEntropyScores, tapeF.WaveletEntropyScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void MADSelector_Parity_DoubleFloatAndTape()
    {
        var xd = MakeSignalDataDouble(128, 18, 404);

        var fastD = new MADSelector<double>(nFeaturesToSelect: 6);
        fastD.Fit(xd);
        var fastOutD = fastD.Transform(xd);

        var tapeD = new MADSelector<double>(nFeaturesToSelect: 6);
        Matrix<double> tapeOutD;
        using (var tape = new GradientTape<double>())
        {
            tapeD.Fit(xd);
            tapeOutD = tapeD.Transform(xd);
        }

        AssertVectorsClose(fastD.MADScores, tapeD.MADScores, 1e-12);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatricesClose(fastOutD, tapeOutD, 1e-12);

        var fastThresh = new MADSelector<double>(nFeaturesToSelect: -1, threshold: 1.0);
        fastThresh.Fit(xd);
        var tapeThresh = new MADSelector<double>(nFeaturesToSelect: -1, threshold: 1.0);
        using (var tape = new GradientTape<double>())
        {
            tapeThresh.Fit(xd);
        }
        Assert.Equal(tapeThresh.SelectedIndices, fastThresh.SelectedIndices);

        var xf = MakeSignalDataFloat(128, 18, 404);
        var fastF = new MADSelector<float>(nFeaturesToSelect: 6);
        fastF.Fit(xf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new MADSelector<float>(nFeaturesToSelect: 6);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertVectorsClose(fastF.MADScores, tapeF.MADScores, 1e-5f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void MaximalVariance_Parity_DoubleFloatAndTape()
    {
        var xd = MakeSignalDataDouble(128, 18, 505);

        foreach (bool norm in new[] { false, true })
        {
            var fastD = new MaximalVariance<double>(nFeaturesToSelect: 6, normalize: norm);
            fastD.Fit(xd);
            var fastOutD = fastD.Transform(xd);

            var tapeD = new MaximalVariance<double>(nFeaturesToSelect: 6, normalize: norm);
            Matrix<double> tapeOutD;
            using (var tape = new GradientTape<double>())
            {
                tapeD.Fit(xd);
                tapeOutD = tapeD.Transform(xd);
            }

            AssertVectorsClose(fastD.Variances, tapeD.Variances, 1e-10);
            Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
            AssertMatricesClose(fastOutD, tapeOutD, 1e-12);
        }

        var xf = MakeSignalDataFloat(128, 18, 505);
        var fastF = new MaximalVariance<float>(nFeaturesToSelect: 6, normalize: true);
        fastF.Fit(xf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new MaximalVariance<float>(nFeaturesToSelect: 6, normalize: true);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertVectorsClose(fastF.Variances, tapeF.Variances, 1e-3f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void CorrelationRemovalSelector_Parity_DoubleFloatAndTape()
    {
        var xd = MakeSignalDataDouble(128, 22, 606);

        var fastD = new CorrelationRemovalSelector<double>(threshold: 0.85);
        fastD.Fit(xd);
        var fastOutD = fastD.Transform(xd);

        var tapeD = new CorrelationRemovalSelector<double>(threshold: 0.85);
        Matrix<double> tapeOutD;
        using (var tape = new GradientTape<double>())
        {
            tapeD.Fit(xd);
            tapeOutD = tapeD.Transform(xd);
        }

        AssertMatricesClose(fastD.CorrelationMatrix, tapeD.CorrelationMatrix, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatricesClose(fastOutD, tapeOutD, 1e-12);

        var xf = MakeSignalDataFloat(128, 22, 606);
        var fastF = new CorrelationRemovalSelector<float>(threshold: 0.85);
        fastF.Fit(xf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new CorrelationRemovalSelector<float>(threshold: 0.85);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertMatricesClose(fastF.CorrelationMatrix, tapeF.CorrelationMatrix, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void Wave99_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var x = MakeSignalDataDouble(512, 64, 707);

        RunBench("HaralickSelector", 5, x.Rows, 12, () =>
        {
            var sel = new HaralickSelector<double>(nFeaturesToSelect: 12, nLevels: 16);
            sel.Fit(x);
            return sel.Transform(x);
        });

        RunBench("LocalBinaryPatternSelector", 5, x.Rows, 12, () =>
        {
            var sel = new LocalBinaryPatternSelector<double>(nFeaturesToSelect: 12, neighborhoodSize: 5);
            sel.Fit(x);
            return sel.Transform(x);
        });

        RunBench("WaveletEntropySelector", 5, x.Rows, 12, () =>
        {
            var sel = new WaveletEntropySelector<double>(nFeaturesToSelect: 12, decompositionLevel: 4);
            sel.Fit(x);
            return sel.Transform(x);
        });

        RunBench("MADSelector", 5, x.Rows, 12, () =>
        {
            var sel = new MADSelector<double>(nFeaturesToSelect: 12);
            sel.Fit(x);
            return sel.Transform(x);
        });

        RunBench("MaximalVariance", 5, x.Rows, 12, () =>
        {
            var sel = new MaximalVariance<double>(nFeaturesToSelect: 12, normalize: true);
            sel.Fit(x);
            return sel.Transform(x);
        });

        var corrCheck = new CorrelationRemovalSelector<double>(threshold: 0.85);
        corrCheck.Fit(x);
        var corrOut = corrCheck.Transform(x);
        var corrSelected = corrCheck.SelectedIndices;
        Assert.NotNull(corrSelected);
        if (corrSelected is not null)
        {
            Assert.InRange(corrSelected.Length, 1, x.Columns);
            Assert.Equal(x.Rows, corrOut.Rows);
            Assert.Equal(corrSelected.Length, corrOut.Columns);
            for (int i = 0; i < corrOut.Rows; i++)
            {
                for (int j = 0; j < corrOut.Columns; j++)
                {
                    Assert.Equal(x[i, corrSelected[j]], corrOut[i, j]);
                }
            }
        }

        RunBench("CorrelationRemovalSelector", 5, x.Rows, corrOut.Columns, () =>
        {
            var sel = new CorrelationRemovalSelector<double>(threshold: 0.85);
            sel.Fit(x);
            return sel.Transform(x);
        });
    }

    private void RunBench(string name, int iterations, int expectedRows, int expectedColumns, Func<Matrix<double>> action)
    {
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

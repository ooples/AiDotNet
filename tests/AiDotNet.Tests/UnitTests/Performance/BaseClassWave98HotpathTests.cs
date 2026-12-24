using AiDotNet.Tests.Helpers;
using System;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.MultiLabel;
using AiDotNet.Preprocessing.FeatureSelection.Statistical;
using AiDotNet.Preprocessing.FeatureSelection.Temporal;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave98HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave98HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> Y) MakeClassDataDouble(int n, int p, int numClasses, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            int cls = i % numClasses;
            y[i] = cls;
            for (int j = 0; j < p; j++)
            {
                double shift = j < 6 ? cls * (0.5 + 0.3 * j) : 0.0;
                x[i, j] = shift + (rng.NextDouble() * 2.0 - 1.0);
            }
        }
        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> Y) MakeClassDataFloat(int n, int p, int numClasses, int seed)
    {
        var (xd, yd) = MakeClassDataDouble(n, p, numClasses, seed);
        var x = new Matrix<float>(n, p);
        var y = new Vector<float>(n);
        for (int i = 0; i < n; i++)
        {
            y[i] = (float)yd[i];
            for (int j = 0; j < p; j++)
                x[i, j] = (float)xd[i, j];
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
                x[i, j] = rng.NextDouble() * 6.0 - 3.0;
            for (int l = 0; l < nLabels; l++)
            {
                double signal = x[i, l % p] + 0.4 * x[i, (l + 1) % p] + (rng.NextDouble() - 0.5);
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

    private static Matrix<double> MakeTemporalDataDouble(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        for (int t = 0; t < n; t++)
        {
            for (int j = 0; j < p; j++)
            {
                double noise = (rng.NextDouble() - 0.5) * 0.5;
                if (j % 3 == 0)
                    x[t, j] = Math.Sin(2.0 * Math.PI * t / (4 + (j % 7))) + noise;
                else if (j % 3 == 1)
                    x[t, j] = 0.05 * t * (1 + (j % 4)) + noise;
                else
                    x[t, j] = noise * 2.0;
            }
        }
        return x;
    }

    private static Matrix<float> MakeTemporalDataFloat(int n, int p, int seed)
    {
        var xd = MakeTemporalDataDouble(n, p, seed);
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
    public void ReliefMLC_Parity_DoubleFloatAndTape()
    {
        var (xd, yd) = MakeMultiLabelDataDouble(64, 16, 5, 101);

        var fastD = new ReliefMLC<double>(nFeaturesToSelect: 6, nNeighbors: 5, nIterations: 24, randomState: 42);
        fastD.Fit(xd, yd);
        var fastOutD = fastD.Transform(xd);

        var tapeD = new ReliefMLC<double>(nFeaturesToSelect: 6, nNeighbors: 5, nIterations: 24, randomState: 42);
        Matrix<double> tapeOutD;
        using (var tape = new GradientTape<double>())
        {
            tapeD.Fit(xd, yd);
            tapeOutD = tapeD.Transform(xd);
        }

        AssertVectorsClose(fastD.FeatureWeights, tapeD.FeatureWeights, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatricesClose(fastOutD, tapeOutD, 1e-12);

        var (xf, yf) = MakeMultiLabelDataFloat(64, 16, 5, 101);
        var fastF = new ReliefMLC<float>(nFeaturesToSelect: 6, nNeighbors: 5, nIterations: 24, randomState: 42);
        fastF.Fit(xf, yf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new ReliefMLC<float>(nFeaturesToSelect: 6, nNeighbors: 5, nIterations: 24, randomState: 42);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf, yf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertVectorsClose(fastF.FeatureWeights, tapeF.FeatureWeights, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void HotellingT2Selector_Parity_DoubleFloatAndTape()
    {
        var (xd, yd) = MakeClassDataDouble(96, 18, 2, 202);

        var fastD = new HotellingT2Selector<double>(nFeaturesToSelect: 6);
        fastD.Fit(xd, yd);
        var fastOutD = fastD.Transform(xd);

        var tapeD = new HotellingT2Selector<double>(nFeaturesToSelect: 6);
        Matrix<double> tapeOutD;
        using (var tape = new GradientTape<double>())
        {
            tapeD.Fit(xd, yd);
            tapeOutD = tapeD.Transform(xd);
        }

        AssertVectorsClose(fastD.T2Contributions, tapeD.T2Contributions, 1e-9);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatricesClose(fastOutD, tapeOutD, 1e-12);

        var (xf, yf) = MakeClassDataFloat(96, 18, 2, 202);
        var fastF = new HotellingT2Selector<float>(nFeaturesToSelect: 6);
        fastF.Fit(xf, yf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new HotellingT2Selector<float>(nFeaturesToSelect: 6);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf, yf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertVectorsClose(fastF.T2Contributions, tapeF.T2Contributions, 1e-3f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void MANOVASelector_Parity_DoubleFloatAndTape()
    {
        var (xd, yd) = MakeClassDataDouble(96, 18, 4, 303);

        var fastD = new MANOVASelector<double>(nFeaturesToSelect: 6);
        fastD.Fit(xd, yd);
        var fastOutD = fastD.Transform(xd);

        var tapeD = new MANOVASelector<double>(nFeaturesToSelect: 6);
        Matrix<double> tapeOutD;
        using (var tape = new GradientTape<double>())
        {
            tapeD.Fit(xd, yd);
            tapeOutD = tapeD.Transform(xd);
        }

        AssertVectorsClose(fastD.WilksLambda, tapeD.WilksLambda, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatricesClose(fastOutD, tapeOutD, 1e-12);

        var (xf, yf) = MakeClassDataFloat(96, 18, 4, 303);
        var fastF = new MANOVASelector<float>(nFeaturesToSelect: 6);
        fastF.Fit(xf, yf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new MANOVASelector<float>(nFeaturesToSelect: 6);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf, yf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertVectorsClose(fastF.WilksLambda, tapeF.WilksLambda, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void AutocorrelationSelector_Parity_DoubleFloatAndTape()
    {
        var xd = MakeTemporalDataDouble(128, 18, 404);

        var fastD = new AutocorrelationSelector<double>(nFeaturesToSelect: 6, maxLag: 10);
        fastD.Fit(xd);
        var fastOutD = fastD.Transform(xd);

        var tapeD = new AutocorrelationSelector<double>(nFeaturesToSelect: 6, maxLag: 10);
        Matrix<double> tapeOutD;
        using (var tape = new GradientTape<double>())
        {
            tapeD.Fit(xd);
            tapeOutD = tapeD.Transform(xd);
        }

        AssertVectorsClose(fastD.AutocorrelationScores, tapeD.AutocorrelationScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatricesClose(fastOutD, tapeOutD, 1e-12);

        var xf = MakeTemporalDataFloat(128, 18, 404);
        var fastF = new AutocorrelationSelector<float>(nFeaturesToSelect: 6, maxLag: 10);
        fastF.Fit(xf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new AutocorrelationSelector<float>(nFeaturesToSelect: 6, maxLag: 10);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertVectorsClose(fastF.AutocorrelationScores, tapeF.AutocorrelationScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void SeasonalitySelector_Parity_DoubleFloatAndTape()
    {
        var xd = MakeTemporalDataDouble(128, 18, 505);

        var fastD = new SeasonalitySelector<double>(nFeaturesToSelect: 6, minPeriod: 2, maxPeriod: 12);
        fastD.Fit(xd);
        var fastOutD = fastD.Transform(xd);

        var tapeD = new SeasonalitySelector<double>(nFeaturesToSelect: 6, minPeriod: 2, maxPeriod: 12);
        Matrix<double> tapeOutD;
        using (var tape = new GradientTape<double>())
        {
            tapeD.Fit(xd);
            tapeOutD = tapeD.Transform(xd);
        }

        AssertVectorsClose(fastD.SeasonalityStrengths, tapeD.SeasonalityStrengths, 1e-9);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatricesClose(fastOutD, tapeOutD, 1e-12);

        var xf = MakeTemporalDataFloat(128, 18, 505);
        var fastF = new SeasonalitySelector<float>(nFeaturesToSelect: 6, minPeriod: 2, maxPeriod: 12);
        fastF.Fit(xf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new SeasonalitySelector<float>(nFeaturesToSelect: 6, minPeriod: 2, maxPeriod: 12);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertVectorsClose(fastF.SeasonalityStrengths, tapeF.SeasonalityStrengths, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void TrendSelector_Parity_DoubleFloatAndTape()
    {
        var xd = MakeTemporalDataDouble(128, 18, 606);

        var fastD = new TrendSelector<double>(nFeaturesToSelect: 6);
        fastD.Fit(xd);
        var fastOutD = fastD.Transform(xd);

        var tapeD = new TrendSelector<double>(nFeaturesToSelect: 6);
        Matrix<double> tapeOutD;
        using (var tape = new GradientTape<double>())
        {
            tapeD.Fit(xd);
            tapeOutD = tapeD.Transform(xd);
        }

        AssertVectorsClose(fastD.TrendStrengths, tapeD.TrendStrengths, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatricesClose(fastOutD, tapeOutD, 1e-12);

        var xf = MakeTemporalDataFloat(128, 18, 606);
        var fastF = new TrendSelector<float>(nFeaturesToSelect: 6);
        fastF.Fit(xf);
        var fastOutF = fastF.Transform(xf);

        var tapeF = new TrendSelector<float>(nFeaturesToSelect: 6);
        Matrix<float> tapeOutF;
        using (var tape = new GradientTape<float>())
        {
            tapeF.Fit(xf);
            tapeOutF = tapeF.Transform(xf);
        }

        AssertVectorsClose(fastF.TrendStrengths, tapeF.TrendStrengths, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesClose(fastOutF, tapeOutF, 1e-6f);
    }

    [Fact]
    public void Wave98_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var (xMl, yMl) = MakeMultiLabelDataDouble(128, 32, 6, 707);
        var (xBin, yBin) = MakeClassDataDouble(512, 64, 2, 808);
        var (xCls, yCls) = MakeClassDataDouble(512, 64, 4, 809);
        var xTemp = MakeTemporalDataDouble(512, 64, 909);

        RunBench("ReliefMLC", 3, xMl.Rows, 8, () =>
        {
            var sel = new ReliefMLC<double>(nFeaturesToSelect: 8, nNeighbors: 5, nIterations: 48, randomState: 42);
            sel.Fit(xMl, yMl);
            return sel.Transform(xMl);
        });

        RunBench("HotellingT2Selector", 5, xBin.Rows, 12, () =>
        {
            var sel = new HotellingT2Selector<double>(nFeaturesToSelect: 12);
            sel.Fit(xBin, yBin);
            return sel.Transform(xBin);
        });

        RunBench("MANOVASelector", 5, xCls.Rows, 12, () =>
        {
            var sel = new MANOVASelector<double>(nFeaturesToSelect: 12);
            sel.Fit(xCls, yCls);
            return sel.Transform(xCls);
        });

        RunBench("AutocorrelationSelector", 5, xTemp.Rows, 12, () =>
        {
            var sel = new AutocorrelationSelector<double>(nFeaturesToSelect: 12, maxLag: 12);
            sel.Fit(xTemp);
            return sel.Transform(xTemp);
        });

        RunBench("SeasonalitySelector", 5, xTemp.Rows, 12, () =>
        {
            var sel = new SeasonalitySelector<double>(nFeaturesToSelect: 12, minPeriod: 2, maxPeriod: 16);
            sel.Fit(xTemp);
            return sel.Transform(xTemp);
        });

        RunBench("TrendSelector", 5, xTemp.Rows, 12, () =>
        {
            var sel = new TrendSelector<double>(nFeaturesToSelect: 12);
            sel.Fit(xTemp);
            return sel.Transform(xTemp);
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

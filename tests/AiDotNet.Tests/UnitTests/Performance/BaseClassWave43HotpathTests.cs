using System;
using System.Diagnostics;
using AiDotNet.Tests.Helpers;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Preprocessing.ImbalancedLearning;
using AiDotNet.Preprocessing.TimeSeries;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave43HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave43HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static Tensor<double> MakeTimeSeriesDouble(int timeSteps, int features, int seed, double nanChance = 0.0)
    {
        var rng = new Random(seed);
        var data = new double[timeSteps * features];
        for (int f = 0; f < features; f++)
        {
            double val = 100.0 + f * 12.0;
            for (int t = 0; t < timeSteps; t++)
            {
                if (nanChance > 0.0 && rng.NextDouble() < nanChance)
                {
                    data[t * features + f] = double.NaN;
                    continue;
                }
                val += (rng.NextDouble() - 0.48) * 3.0;
                if (val < 5.0) val = 5.0;
                data[t * features + f] = val;
            }
        }
        return new Tensor<double>(data, new[] { timeSteps, features });
    }

    private static Tensor<float> ToFloat(Tensor<double> d)
    {
        var src = d.AsSpan();
        var dst = new float[src.Length];
        for (int i = 0; i < src.Length; i++) dst[i] = (float)src[i];
        return new Tensor<float>(dst, d.Shape.ToArray());
    }

    private static (Matrix<double> X, Vector<double> Y) MakeImbalancedDouble(int rows, int cols, int minorityCount, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            bool isMin = i < minorityCount;
            y[i] = isMin ? 1.0 : 0.0;
            double shift = isMin ? 0.6 : 0.0;
            for (int j = 0; j < cols; j++)
            {
                x[i, j] = rng.NextDouble() * 4.0 + shift;
            }
        }
        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> Y) ToFloat(Matrix<double> mx, Vector<double> vy)
    {
        var fx = new Matrix<float>(mx.Rows, mx.Columns);
        for (int i = 0; i < mx.Rows; i++)
            for (int j = 0; j < mx.Columns; j++)
                fx[i, j] = (float)mx[i, j];
        var fy = new Vector<float>(vy.Length);
        for (int i = 0; i < vy.Length; i++) fy[i] = (float)vy[i];
        return (fx, fy);
    }

    private static void AssertTensorClose(Tensor<double> expected, Tensor<double> actual, double tol)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var eSpan = expected.AsSpan();
        var aSpan = actual.AsSpan();
        for (int i = 0; i < eSpan.Length; i++)
        {
            double e = eSpan[i];
            double a = aSpan[i];
            if (double.IsNaN(e))
                Assert.True(double.IsNaN(a), $"Expected NaN at {i}, got {a}");
            else
                Assert.True(Math.Abs(e - a) <= tol, $"Mismatch at {i}: expected {e}, actual {a}, diff {Math.Abs(e - a)}");
        }
    }

    private static void AssertTensorClose(Tensor<float> expected, Tensor<float> actual, float tol)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var eSpan = expected.AsSpan();
        var aSpan = actual.AsSpan();
        for (int i = 0; i < eSpan.Length; i++)
        {
            float e = eSpan[i];
            float a = aSpan[i];
            if (float.IsNaN(e))
                Assert.True(float.IsNaN(a), $"Expected NaN at {i}, got {a}");
            else
                Assert.True(Math.Abs(e - a) <= tol, $"Mismatch at {i}: expected {e}, actual {a}, diff {Math.Abs(e - a)}");
        }
    }

    private static void AssertMatrixClose(Matrix<double> expected, Matrix<double> actual, double tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
            for (int j = 0; j < expected.Columns; j++)
                Assert.True(Math.Abs(expected[i, j] - actual[i, j]) <= tol,
                    $"Mismatch at [{i},{j}]: expected {expected[i, j]}, actual {actual[i, j]}");
    }

    private static void AssertMatrixClose(Matrix<float> expected, Matrix<float> actual, float tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
            for (int j = 0; j < expected.Columns; j++)
                Assert.True(Math.Abs(expected[i, j] - actual[i, j]) <= tol,
                    $"Mismatch at [{i},{j}]: expected {expected[i, j]}, actual {actual[i, j]}");
    }

    [Fact]
    public void AnomalyFeaturesTransformer_Transform_Parity()
    {
        var opts = new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 7, 14 },
            EnabledAnomalyFeatures = AnomalyFeatures.ZScore
                | AnomalyFeatures.ZScoreFlag
                | AnomalyFeatures.ModifiedZScore
                | AnomalyFeatures.IqrOutlierScore
                | AnomalyFeatures.IqrOutlierFlag
                | AnomalyFeatures.CusumStatistic
                | AnomalyFeatures.CusumFlag
                | AnomalyFeatures.IsolationScore
                | AnomalyFeatures.PercentileRank,
            UseParallelProcessing = false
        };
        var dataD = MakeTimeSeriesDouble(96, 4, 4301, nanChance: 0.04);
        var fast = new AnomalyFeaturesTransformer<double>(opts);
        var outFast = fast.FitTransform(dataD);

        Tensor<double> outRef;
        using (new GradientTape<double>())
        {
            var slow = new AnomalyFeaturesTransformer<double>(opts);
            outRef = slow.FitTransform(dataD);
        }
        AssertTensorClose(outRef, outFast, 1e-10);

        var dataF = ToFloat(dataD);
        var fastF = new AnomalyFeaturesTransformer<float>(opts);
        var outFastF = fastF.FitTransform(dataF);
        Tensor<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new AnomalyFeaturesTransformer<float>(opts);
            outRefF = slowF.FitTransform(dataF);
        }
        AssertTensorClose(outRefF, outFastF, 1e-4f);
    }

    [Fact]
    public void RollingRegressionTransformer_Transform_Parity()
    {
        var opts = new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 10, 20 },
            BenchmarkColumnIndex = 0,
            EnabledRegressionFeatures = RollingRegressionFeatures.Beta
                | RollingRegressionFeatures.Alpha
                | RollingRegressionFeatures.RSquared
                | RollingRegressionFeatures.SharpeRatio
                | RollingRegressionFeatures.SortinoRatio
                | RollingRegressionFeatures.Correlation
                | RollingRegressionFeatures.TrackingError
                | RollingRegressionFeatures.InformationRatio,
            UseParallelProcessing = false
        };
        var dataD = MakeTimeSeriesDouble(96, 4, 4311, nanChance: 0.03);
        var fast = new RollingRegressionTransformer<double>(opts);
        var outFast = fast.FitTransform(dataD);

        Tensor<double> outRef;
        using (new GradientTape<double>())
        {
            var slow = new RollingRegressionTransformer<double>(opts);
            outRef = slow.FitTransform(dataD);
        }
        AssertTensorClose(outRef, outFast, 1e-10);

        var dataF = ToFloat(dataD);
        var fastF = new RollingRegressionTransformer<float>(opts);
        var outFastF = fastF.FitTransform(dataF);
        Tensor<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new RollingRegressionTransformer<float>(opts);
            outRefF = slowF.FitTransform(dataF);
        }
        AssertTensorClose(outRefF, outFastF, 1e-3f);
    }

    [Fact]
    public void TechnicalIndicatorsTransformer_Transform_Parity()
    {
        var opts = new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 7, 14 },
            EnabledIndicators = TechnicalIndicators.SMA
                | TechnicalIndicators.EMA
                | TechnicalIndicators.WMA
                | TechnicalIndicators.BollingerBands
                | TechnicalIndicators.RSI,
            UseParallelProcessing = false
        };
        var dataD = MakeTimeSeriesDouble(128, 4, 4321, nanChance: 0.02);
        var fast = new TechnicalIndicatorsTransformer<double>(opts);
        var outFast = fast.FitTransform(dataD);

        Tensor<double> outRef;
        using (new GradientTape<double>())
        {
            var slow = new TechnicalIndicatorsTransformer<double>(opts);
            outRef = slow.FitTransform(dataD);
        }
        AssertTensorClose(outRef, outFast, 1e-11);

        var dataF = ToFloat(dataD);
        var fastF = new TechnicalIndicatorsTransformer<float>(opts);
        var outFastF = fastF.FitTransform(dataF);
        Tensor<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new TechnicalIndicatorsTransformer<float>(opts);
            outRefF = slowF.FitTransform(dataF);
        }
        AssertTensorClose(outRefF, outFastF, 1e-4f);
    }

    [Fact]
    public void SMOTE_Resample_Parity()
    {
        var (xD, yD) = MakeImbalancedDouble(100, 6, 20, 4331);
        var fast = new SMOTE<double>(samplingStrategy: 1.0, kNeighbors: 5, seed: 42);
        var (rxFast, ryFast) = fast.Resample(xD, yD);

        Matrix<double> rxRef;
        Vector<double> ryRef;
        using (new GradientTape<double>())
        {
            var slow = new SMOTE<double>(samplingStrategy: 1.0, kNeighbors: 5, seed: 42);
            (rxRef, ryRef) = slow.Resample(xD, yD);
        }
        AssertMatrixClose(rxRef, rxFast, 1e-11);
        Assert.Equal(ryRef.Length, ryFast.Length);
        for (int i = 0; i < ryRef.Length; i++) Assert.Equal(ryRef[i], ryFast[i]);

        var (xF, yF) = ToFloat(xD, yD);
        var fastF = new SMOTE<float>(samplingStrategy: 1.0, kNeighbors: 5, seed: 42);
        var (rxFastF, ryFastF) = fastF.Resample(xF, yF);
        Matrix<float> rxRefF;
        Vector<float> ryRefF;
        using (new GradientTape<float>())
        {
            var slowF = new SMOTE<float>(samplingStrategy: 1.0, kNeighbors: 5, seed: 42);
            (rxRefF, ryRefF) = slowF.Resample(xF, yF);
        }
        AssertMatrixClose(rxRefF, rxFastF, 1e-5f);
        Assert.Equal(ryRefF.Length, ryFastF.Length);
    }

    [Fact]
    public void TomekLinks_Resample_Parity()
    {
        var (xD, yD) = MakeImbalancedDouble(120, 6, 30, 4341);
        var fast = new TomekLinks<double>();
        var (rxFast, ryFast) = fast.Resample(xD, yD);

        Matrix<double> rxRef;
        Vector<double> ryRef;
        using (new GradientTape<double>())
        {
            var slow = new TomekLinks<double>();
            (rxRef, ryRef) = slow.Resample(xD, yD);
        }
        AssertMatrixClose(rxRef, rxFast, 1e-12);
        Assert.Equal(ryRef.Length, ryFast.Length);

        var (xF, yF) = ToFloat(xD, yD);
        var fastF = new TomekLinks<float>();
        var (rxFastF, ryFastF) = fastF.Resample(xF, yF);
        Matrix<float> rxRefF;
        Vector<float> ryRefF;
        using (new GradientTape<float>())
        {
            var slowF = new TomekLinks<float>();
            (rxRefF, ryRefF) = slowF.Resample(xF, yF);
        }
        AssertMatrixClose(rxRefF, rxFastF, 1e-6f);
        Assert.Equal(ryRefF.Length, ryFastF.Length);
    }

    [Fact]
    public void EditedNearestNeighbors_Resample_Parity()
    {
        var (xD, yD) = MakeImbalancedDouble(120, 6, 30, 4351);
        foreach (var kind in new[] { ENNKind.All, ENNKind.Mode })
        {
            var fast = new EditedNearestNeighbors<double>(kNeighbors: 3, kind: kind);
            var (rxFast, ryFast) = fast.Resample(xD, yD);

            Matrix<double> rxRef;
            Vector<double> ryRef;
            using (new GradientTape<double>())
            {
                var slow = new EditedNearestNeighbors<double>(kNeighbors: 3, kind: kind);
                (rxRef, ryRef) = slow.Resample(xD, yD);
            }
            AssertMatrixClose(rxRef, rxFast, 1e-12);
            Assert.Equal(ryRef.Length, ryFast.Length);
        }

        var (xF, yF) = ToFloat(xD, yD);
        var fastF = new EditedNearestNeighbors<float>(kNeighbors: 3, kind: ENNKind.Mode);
        var (rxFastF, ryFastF) = fastF.Resample(xF, yF);
        Matrix<float> rxRefF;
        Vector<float> ryRefF;
        using (new GradientTape<float>())
        {
            var slowF = new EditedNearestNeighbors<float>(kNeighbors: 3, kind: ENNKind.Mode);
            (rxRefF, ryRefF) = slowF.Resample(xF, yF);
        }
        AssertMatrixClose(rxRefF, rxFastF, 1e-6f);
        Assert.Equal(ryRefF.Length, ryFastF.Length);
    }

    [Fact]
    public void Wave43_Benchmarks_Report()
    {
        var tsData = MakeTimeSeriesDouble(512, 8, 4390, nanChance: 0.02);
        var (imbX, imbY) = MakeImbalancedDouble(256, 8, 64, 4391);

        var anom = new AnomalyFeaturesTransformer<double>(new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 7, 14 },
            EnabledAnomalyFeatures = AnomalyFeatures.ZScore
                | AnomalyFeatures.ModifiedZScore
                | AnomalyFeatures.IqrOutlierScore
                | AnomalyFeatures.CusumStatistic
                | AnomalyFeatures.IsolationScore
                | AnomalyFeatures.PercentileRank,
            UseParallelProcessing = false
        });
        anom.Fit(tsData);

        var reg = new RollingRegressionTransformer<double>(new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 10, 20 },
            BenchmarkColumnIndex = 0,
            EnabledRegressionFeatures = RollingRegressionFeatures.Beta
                | RollingRegressionFeatures.Alpha
                | RollingRegressionFeatures.RSquared
                | RollingRegressionFeatures.SharpeRatio
                | RollingRegressionFeatures.SortinoRatio
                | RollingRegressionFeatures.TrackingError
                | RollingRegressionFeatures.InformationRatio,
            UseParallelProcessing = false
        });
        reg.Fit(tsData);

        var tech = new TechnicalIndicatorsTransformer<double>(new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 7, 14 },
            EnabledIndicators = TechnicalIndicators.SMA
                | TechnicalIndicators.EMA
                | TechnicalIndicators.WMA
                | TechnicalIndicators.BollingerBands
                | TechnicalIndicators.RSI,
            UseParallelProcessing = false
        });
        tech.Fit(tsData);

        Bench("AnomalyFeaturesTransformer.Transform", () => anom.Transform(tsData).Length);
        Bench("RollingRegressionTransformer.Transform", () => reg.Transform(tsData).Length);
        Bench("TechnicalIndicatorsTransformer.Transform", () => tech.Transform(tsData).Length);
        Bench("SMOTE.Resample", () => new SMOTE<double>(1.0, 5, 42).Resample(imbX, imbY).resampledX.Rows);
        Bench("TomekLinks.Resample", () => new TomekLinks<double>().Resample(imbX, imbY).resampledX.Rows);
        Bench("EditedNearestNeighbors.Resample", () => new EditedNearestNeighbors<double>(3, ENNKind.Mode).Resample(imbX, imbY).resampledX.Rows);
    }

    private void Bench(string name, Func<int> action)
    {
        for (int i = 0; i < 2; i++) _ = action();

        const int runs = 7;
        var times = new double[runs];
        var allocs = new long[runs];
        for (int i = 0; i < runs; i++)
        {
            long allocBefore = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            int res = action();
            long t1 = Stopwatch.GetTimestamp();
            long allocAfter = AllocationMeter.GetAllocatedBytes();
            Assert.True(res > 0);
            times[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            allocs[i] = allocAfter - allocBefore;
        }

        Array.Sort(times);
        Array.Sort(allocs);
        _output.WriteLine($"WAVE43_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }
}

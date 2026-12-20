using System;
using System.Diagnostics;
using AiDotNet.Tests.Helpers;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Preprocessing.TimeSeries;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave42HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave42HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static Tensor<double> MakeTimeSeriesDouble(int timeSteps, int features, int seed, bool positiveOnly = true, double nanChance = 0.0)
    {
        var rng = new Random(seed);
        var data = new double[timeSteps * features];
        for (int f = 0; f < features; f++)
        {
            double val = 100.0 + f * 15.0;
            for (int t = 0; t < timeSteps; t++)
            {
                if (nanChance > 0.0 && rng.NextDouble() < nanChance)
                {
                    data[t * features + f] = double.NaN;
                    continue;
                }
                val += (rng.NextDouble() - 0.48) * 2.5;
                if (positiveOnly && val < 5.0) val = 5.0;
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
            {
                Assert.True(double.IsNaN(a), $"Expected NaN at flat index {i}, got {a}");
            }
            else
            {
                Assert.True(Math.Abs(e - a) <= tol, $"Mismatch at flat index {i}: expected {e}, actual {a}, diff {Math.Abs(e - a)}");
            }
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
            {
                Assert.True(float.IsNaN(a), $"Expected NaN at flat index {i}, got {a}");
            }
            else
            {
                Assert.True(Math.Abs(e - a) <= tol, $"Mismatch at flat index {i}: expected {e}, actual {a}, diff {Math.Abs(e - a)}");
            }
        }
    }

    [Fact]
    public void LagLeadTransformer_Transform_Parity()
    {
        var opts = new TimeSeriesFeatureOptions
        {
            LagSteps = new[] { 1, 2, 3, 5 },
            LeadSteps = new[] { 1, 2 },
            UseParallelProcessing = false
        };
        var dataD = MakeTimeSeriesDouble(128, 6, 4201, positiveOnly: false, nanChance: 0.05);
        var fast = new LagLeadTransformer<double>(opts);
        var outFast = fast.FitTransform(dataD);

        Tensor<double> outRef;
        using (new GradientTape<double>())
        {
            var slow = new LagLeadTransformer<double>(opts);
            outRef = slow.FitTransform(dataD);
        }
        AssertTensorClose(outRef, outFast, 1e-12);

        var dataF = ToFloat(dataD);
        var fastF = new LagLeadTransformer<float>(opts);
        var outFastF = fastF.FitTransform(dataF);
        Tensor<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new LagLeadTransformer<float>(opts);
            outRefF = slowF.FitTransform(dataF);
        }
        AssertTensorClose(outRefF, outFastF, 1e-6f);
    }

    [Fact]
    public void DifferencingTransformer_Transform_Parity()
    {
        var opts = new TimeSeriesFeatureOptions
        {
            EnabledDifferencingFeatures = DifferencingFeatures.FirstDifference
                | DifferencingFeatures.SecondDifference
                | DifferencingFeatures.SeasonalDifference
                | DifferencingFeatures.PercentChange
                | DifferencingFeatures.LogDifference
                | DifferencingFeatures.LinearDetrend,
            SeasonalDifferencingPeriod = 7,
            UseParallelProcessing = false
        };
        var dataD = MakeTimeSeriesDouble(128, 4, 4211, positiveOnly: true, nanChance: 0.04);
        var fast = new DifferencingTransformer<double>(opts);
        var outFast = fast.FitTransform(dataD);

        Tensor<double> outRef;
        using (new GradientTape<double>())
        {
            var slow = new DifferencingTransformer<double>(opts);
            outRef = slow.FitTransform(dataD);
        }
        AssertTensorClose(outRef, outFast, 1e-11);

        var dataF = ToFloat(dataD);
        var fastF = new DifferencingTransformer<float>(opts);
        var outFastF = fastF.FitTransform(dataF);
        Tensor<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new DifferencingTransformer<float>(opts);
            outRefF = slowF.FitTransform(dataF);
        }
        AssertTensorClose(outRefF, outFastF, 1e-4f);
    }

    [Fact]
    public void RollingStatsTransformer_Transform_Parity()
    {
        var opts = new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 7, 14 },
            EnabledStatistics = RollingStatistics.Mean
                | RollingStatistics.Median
                | RollingStatistics.StandardDeviation
                | RollingStatistics.Variance
                | RollingStatistics.Min
                | RollingStatistics.Max
                | RollingStatistics.Sum
                | RollingStatistics.Count
                | RollingStatistics.Range
                | RollingStatistics.Skewness
                | RollingStatistics.Kurtosis
                | RollingStatistics.IQR
                | RollingStatistics.MAD
                | RollingStatistics.FirstQuartile
                | RollingStatistics.ThirdQuartile,
            EdgeHandling = EdgeHandling.NaN,
            UseParallelProcessing = false
        };
        var dataD = MakeTimeSeriesDouble(96, 4, 4221, positiveOnly: false, nanChance: 0.05);
        var fast = new RollingStatsTransformer<double>(opts);
        var outFast = fast.FitTransform(dataD);

        Tensor<double> outRef;
        using (new GradientTape<double>())
        {
            var slow = new RollingStatsTransformer<double>(opts);
            outRef = slow.FitTransform(dataD);
        }
        AssertTensorClose(outRef, outFast, 1e-10);

        var dataF = ToFloat(dataD);
        var fastF = new RollingStatsTransformer<float>(opts);
        var outFastF = fastF.FitTransform(dataF);
        Tensor<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new RollingStatsTransformer<float>(opts);
            outRefF = slowF.FitTransform(dataF);
        }
        AssertTensorClose(outRefF, outFastF, 1e-4f);
    }

    [Fact]
    public void RollingVolatilityTransformer_Transform_Parity()
    {
        var opts = new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 7, 14 },
            EnabledVolatilityMeasures = VolatilityMeasures.SimpleReturns
                | VolatilityMeasures.LogReturns
                | VolatilityMeasures.RealizedVolatility
                | VolatilityMeasures.ParkinsonVolatility
                | VolatilityMeasures.Momentum,
            EdgeHandling = EdgeHandling.NaN,
            UseParallelProcessing = false
        };
        var dataD = MakeTimeSeriesDouble(96, 4, 4231, positiveOnly: true, nanChance: 0.04);
        var fast = new RollingVolatilityTransformer<double>(opts);
        var outFast = fast.FitTransform(dataD);

        Tensor<double> outRef;
        using (new GradientTape<double>())
        {
            var slow = new RollingVolatilityTransformer<double>(opts);
            outRef = slow.FitTransform(dataD);
        }
        AssertTensorClose(outRef, outFast, 1e-11);

        var dataF = ToFloat(dataD);
        var fastF = new RollingVolatilityTransformer<float>(opts);
        var outFastF = fastF.FitTransform(dataF);
        Tensor<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new RollingVolatilityTransformer<float>(opts);
            outRefF = slowF.FitTransform(dataF);
        }
        AssertTensorClose(outRefF, outFastF, 1e-4f);
    }

    [Fact]
    public void RollingCorrelationTransformer_Transform_Parity()
    {
        var opts = new TimeSeriesFeatureOptions
        {
            CorrelationWindowSizes = new[] { 10, 20 },
            FullCorrelationMatrix = false,
            EdgeHandling = EdgeHandling.NaN,
            UseParallelProcessing = false
        };
        var dataD = MakeTimeSeriesDouble(96, 5, 4241, positiveOnly: false, nanChance: 0.05);
        var fast = new RollingCorrelationTransformer<double>(opts);
        var outFast = fast.FitTransform(dataD);

        Tensor<double> outRef;
        using (new GradientTape<double>())
        {
            var slow = new RollingCorrelationTransformer<double>(opts);
            outRef = slow.FitTransform(dataD);
        }
        AssertTensorClose(outRef, outFast, 1e-11);

        var dataF = ToFloat(dataD);
        var fastF = new RollingCorrelationTransformer<float>(opts);
        var outFastF = fastF.FitTransform(dataF);
        Tensor<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new RollingCorrelationTransformer<float>(opts);
            outRefF = slowF.FitTransform(dataF);
        }
        AssertTensorClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void SeasonalityTransformer_Transform_Parity()
    {
        var opts = new TimeSeriesFeatureOptions
        {
            TimeSeriesStartDate = new DateTime(2024, 1, 1),
            EnabledSeasonalityFeatures = SeasonalityFeatures.FourierFeatures
                | SeasonalityFeatures.HourOfDay
                | SeasonalityFeatures.DayOfWeek
                | SeasonalityFeatures.DayOfMonth
                | SeasonalityFeatures.DayOfYear
                | SeasonalityFeatures.MonthOfYear
                | SeasonalityFeatures.QuarterOfYear
                | SeasonalityFeatures.Year
                | SeasonalityFeatures.IsWeekend
                | SeasonalityFeatures.MonthStartEnd
                | SeasonalityFeatures.QuarterStartEnd,
            SeasonalPeriods = new[] { 7, 30 },
            FourierTerms = 3,
            UseParallelProcessing = false
        };
        var dataD = MakeTimeSeriesDouble(128, 2, 4251, positiveOnly: true, nanChance: 0.0);
        var fast = new SeasonalityTransformer<double>(opts);
        var outFast = fast.FitTransform(dataD);

        Tensor<double> outRef;
        using (new GradientTape<double>())
        {
            var slow = new SeasonalityTransformer<double>(opts);
            outRef = slow.FitTransform(dataD);
        }
        AssertTensorClose(outRef, outFast, 1e-12);

        var dataF = ToFloat(dataD);
        var fastF = new SeasonalityTransformer<float>(opts);
        var outFastF = fastF.FitTransform(dataF);
        Tensor<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new SeasonalityTransformer<float>(opts);
            outRefF = slowF.FitTransform(dataF);
        }
        AssertTensorClose(outRefF, outFastF, 1e-6f);
    }

    [Fact]
    public void Wave42_Benchmarks_Report()
    {
        var data = MakeTimeSeriesDouble(512, 8, 4299, positiveOnly: true, nanChance: 0.02);

        var lag = new LagLeadTransformer<double>(new TimeSeriesFeatureOptions
        {
            LagSteps = new[] { 1, 2, 3, 5, 7 },
            LeadSteps = new[] { 1, 2 },
            UseParallelProcessing = false
        });
        lag.Fit(data);

        var diff = new DifferencingTransformer<double>(new TimeSeriesFeatureOptions
        {
            EnabledDifferencingFeatures = DifferencingFeatures.FirstDifference
                | DifferencingFeatures.SecondDifference
                | DifferencingFeatures.SeasonalDifference
                | DifferencingFeatures.PercentChange
                | DifferencingFeatures.LogDifference
                | DifferencingFeatures.LinearDetrend,
            SeasonalDifferencingPeriod = 7,
            UseParallelProcessing = false
        });
        diff.Fit(data);

        var stats = new RollingStatsTransformer<double>(new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 7, 14 },
            EnabledStatistics = RollingStatistics.Mean
                | RollingStatistics.Median
                | RollingStatistics.StandardDeviation
                | RollingStatistics.Variance
                | RollingStatistics.Min
                | RollingStatistics.Max
                | RollingStatistics.Sum
                | RollingStatistics.Range
                | RollingStatistics.IQR,
            UseParallelProcessing = false
        });
        stats.Fit(data);

        var vol = new RollingVolatilityTransformer<double>(new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 7, 14 },
            EnabledVolatilityMeasures = VolatilityMeasures.SimpleReturns
                | VolatilityMeasures.LogReturns
                | VolatilityMeasures.RealizedVolatility
                | VolatilityMeasures.ParkinsonVolatility
                | VolatilityMeasures.Momentum,
            UseParallelProcessing = false
        });
        vol.Fit(data);

        var corr = new RollingCorrelationTransformer<double>(new TimeSeriesFeatureOptions
        {
            CorrelationWindowSizes = new[] { 10, 20 },
            FullCorrelationMatrix = false,
            UseParallelProcessing = false
        });
        corr.Fit(data);

        var seas = new SeasonalityTransformer<double>(new TimeSeriesFeatureOptions
        {
            TimeSeriesStartDate = new DateTime(2024, 1, 1),
            EnabledSeasonalityFeatures = SeasonalityFeatures.FourierFeatures
                | SeasonalityFeatures.DayOfWeek
                | SeasonalityFeatures.DayOfMonth
                | SeasonalityFeatures.MonthOfYear
                | SeasonalityFeatures.IsWeekend
                | SeasonalityFeatures.MonthStartEnd
                | SeasonalityFeatures.QuarterStartEnd,
            SeasonalPeriods = new[] { 7, 30, 365 },
            FourierTerms = 3,
            UseParallelProcessing = false
        });
        seas.Fit(data);

        Bench("LagLeadTransformer.Transform", () => lag.Transform(data));
        Bench("DifferencingTransformer.Transform", () => diff.Transform(data));
        Bench("RollingStatsTransformer.Transform", () => stats.Transform(data));
        Bench("RollingVolatilityTransformer.Transform", () => vol.Transform(data));
        Bench("RollingCorrelationTransformer.Transform", () => corr.Transform(data));
        Bench("SeasonalityTransformer.Transform", () => seas.Transform(data));
    }

    private void Bench(string name, Func<Tensor<double>> action)
    {
        for (int i = 0; i < 2; i++)
        {
            _ = action();
        }

        const int runs = 7;
        var times = new double[runs];
        var allocs = new long[runs];
        for (int i = 0; i < runs; i++)
        {
            long allocBefore = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            var res = action();
            long t1 = Stopwatch.GetTimestamp();
            long allocAfter = AllocationMeter.GetAllocatedBytes();
            Assert.True(res.Length > 0);
            times[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            allocs[i] = allocAfter - allocBefore;
        }

        Array.Sort(times);
        Array.Sort(allocs);
        _output.WriteLine($"WAVE42_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }
}

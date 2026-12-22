using System;
using AiDotNet.Models.Options;
using AiDotNet.Preprocessing.TimeSeries;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Performance;

/// <summary>
/// Regression tests for PR #3153 review group E (TimeSeries transformers): the typed CPU fast paths
/// must match the reference (tape-active) path, including NaN/Inf handling and out-of-range
/// configurations that the reference path rejects through its bounds-checked indexers.
/// </summary>
public class PR3153ReviewERegressionTests
{
    private static Tensor<double> Column(params double[] values) =>
        new Tensor<double>(values, new[] { values.Length, 1 });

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
                Assert.True(double.IsNaN(a), $"Expected NaN at flat index {i}, got {a}");
            else if (double.IsInfinity(e))
                Assert.True(e.Equals(a), $"Expected {e} at flat index {i}, got {a}");
            else
                Assert.True(Math.Abs(e - a) <= tol, $"Mismatch at flat index {i}: expected {e}, actual {a}");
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
                Assert.True(float.IsNaN(a), $"Expected NaN at flat index {i}, got {a}");
            else if (float.IsInfinity(e))
                Assert.True(e.Equals(a), $"Expected {e} at flat index {i}, got {a}");
            else
                Assert.True(Math.Abs(e - a) <= tol, $"Mismatch at flat index {i}: expected {e}, actual {a}");
        }
    }

    /// <summary>
    /// Runs the reference path (inside a gradient tape, which disables the typed fast path) and the
    /// fast path. If the reference throws, the fast path must throw the same exception type instead
    /// of reading/writing outside its buffers; otherwise outputs must match.
    /// </summary>
    private static void AssertSameOutcomeDouble(Func<Tensor<double>> run)
    {
        Tensor<double>? refOut = null;
        Exception? refEx = null;
        try
        {
            using (new GradientTape<double>())
            {
                refOut = run();
            }
        }
        catch (Exception ex)
        {
            refEx = ex;
        }

        if (refEx is not null)
        {
            var fastEx = Record.Exception(() => { run(); });
            Assert.NotNull(fastEx);
            Assert.Equal(refEx.GetType(), fastEx!.GetType());
        }
        else
        {
            AssertTensorClose(refOut!, run(), 1e-12);
        }
    }

    private static void AssertSameOutcomeFloat(Func<Tensor<float>> run)
    {
        Tensor<float>? refOut = null;
        Exception? refEx = null;
        try
        {
            using (new GradientTape<float>())
            {
                refOut = run();
            }
        }
        catch (Exception ex)
        {
            refEx = ex;
        }

        if (refEx is not null)
        {
            var fastEx = Record.Exception(() => { run(); });
            Assert.NotNull(fastEx);
            Assert.Equal(refEx.GetType(), fastEx!.GetType());
        }
        else
        {
            AssertTensorClose(refOut!, run(), 1e-6f);
        }
    }

    // #79 / #80: undefined CUSUM (NaN std) and isolation range (Inf - Inf) must stay NaN.
    [Fact]
    public void AnomalyFeatures_NonFiniteWindows_PreserveNaN_LikeReference()
    {
        var opts = new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 2 },
            EnabledAnomalyFeatures = AnomalyFeatures.CusumStatistic | AnomalyFeatures.IsolationScore,
            UseParallelProcessing = false
        };
        var data = Column(1.0, double.PositiveInfinity, double.PositiveInfinity, 5.0, 5.0);

        var fast = new AnomalyFeaturesTransformer<double>(opts).FitTransform(data);
        var span = fast.AsSpan();
        // Columns: [cusum, isolation].
        Assert.True(double.IsNaN(span[1 * 2 + 0]), "CUSUM of [1, +Inf] must be NaN");
        Assert.True(double.IsNaN(span[2 * 2 + 0]), "CUSUM of [+Inf, +Inf] must be NaN");
        Assert.True(double.IsNaN(span[2 * 2 + 1]), "Isolation score of [+Inf, +Inf] must be NaN");
        Assert.Equal(0.0, span[4 * 2 + 0]);   // finite constant window keeps zero CUSUM
        Assert.Equal(0.5, span[4 * 2 + 1]);   // and the 0.5 constant-window isolation score

        AssertSameOutcomeDouble(() => new AnomalyFeaturesTransformer<double>(opts).FitTransform(data));
        var dataF = ToFloat(data);
        AssertSameOutcomeFloat(() => new AnomalyFeaturesTransformer<float>(opts).FitTransform(dataF));
    }

    // #81: negative seasonal period must not reach the unchecked typed loops.
    [Fact]
    public void Differencing_NegativeSeasonalPeriod_MatchesReference()
    {
        var opts = new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 2 },
            EnabledDifferencingFeatures = DifferencingFeatures.SeasonalDifference,
            SeasonalDifferencingPeriod = -1,
            UseParallelProcessing = false
        };
        var data = Column(1, 2, 3, 4, 5, 6);
        AssertSameOutcomeDouble(() => new DifferencingTransformer<double>(opts).FitTransform(data));
        var dataF = ToFloat(data);
        AssertSameOutcomeFloat(() => new DifferencingTransformer<float>(opts).FitTransform(dataF));
    }

    // #82: a lead step whose t + lead overflows int must not produce a negative source row.
    [Fact]
    public void LagLead_OverflowingLead_MatchesReference()
    {
        var opts = new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 2 },
            LagSteps = new[] { 1 },
            LeadSteps = new[] { int.MaxValue },
            UseParallelProcessing = false
        };
        var data = Column(1, 2, 3, 4);
        AssertSameOutcomeDouble(() => new LagLeadTransformer<double>(opts).FitTransform(data));
        var dataF = ToFloat(data);
        AssertSameOutcomeFloat(() => new LagLeadTransformer<float>(opts).FitTransform(dataF));
    }

    // #83: restored state whose width does not match the configured correlation windows.
    [Fact]
    public void RollingCorrelation_ImportedWidthMismatch_MatchesReference()
    {
        var data = new Tensor<double>(new double[]
        {
            1, 5, 2,  2, 4, 3,  3, 6, 1,  4, 2, 5,  5, 7, 4,  6, 3, 6,
            7, 8, 2,  8, 1, 7,  9, 9, 3, 10, 2, 8, 11, 6, 5, 12, 4, 9
        }, new[] { 12, 3 });

        var fittedOpts = new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 3 },
            EnableCorrelation = true,
            CorrelationWindowSizes = new[] { 3 },
            UseParallelProcessing = false
        };
        var fitted = new RollingCorrelationTransformer<double>(fittedOpts);
        fitted.Fit(data);
        var state = fitted.ExportState();

        var otherOpts = new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 3 },
            EnableCorrelation = true,
            CorrelationWindowSizes = new[] { 3, 4 },
            UseParallelProcessing = false
        };

        AssertSameOutcomeDouble(() =>
        {
            var restored = new RollingCorrelationTransformer<double>(otherOpts);
            restored.ImportState(state);
            return restored.Transform(data);
        });
    }

    // #84: a percentile mutated out of [0, 1] after construction must not read stale pooled slots.
    [Fact]
    public void RollingStats_PercentileMutatedOutOfRange_MatchesReference()
    {
        var opts = new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 3 },
            EnabledStatistics = RollingStatistics.Mean,
            CustomPercentiles = new[] { 0.5 },
            UseParallelProcessing = false
        };
        var data = Column(1, 2, 3, 4, 5, 6, 7, 8);

        AssertSameOutcomeDouble(() =>
        {
            var t = new RollingStatsTransformer<double>(opts);
            opts.CustomPercentiles[0] = 1.5;
            try { return t.FitTransform(data); }
            finally { opts.CustomPercentiles[0] = 0.5; }
        });
    }

    // #85 / #86: computed NaN returns are skipped; momentum uses first/last positive prices.
    [Fact]
    public void RollingVolatility_InfReturnsAndNonPositiveMomentum_MatchReference()
    {
        var opts = new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 3 },
            EnabledVolatilityMeasures = VolatilityMeasures.SimpleReturns | VolatilityMeasures.LogReturns
                | VolatilityMeasures.RealizedVolatility | VolatilityMeasures.ParkinsonVolatility
                | VolatilityMeasures.Momentum,
            EdgeHandling = EdgeHandling.Partial,
            UseParallelProcessing = false
        };
        // f0 = [1, 2, +Inf, 4, 5], f1 = [-1, 2, 4, NaN, 6]
        var data = new Tensor<double>(new double[]
        {
            1, -1,
            2, 2,
            double.PositiveInfinity, 4,
            4, double.NaN,
            5, 6
        }, new[] { 5, 2 });

        var fast = new RollingVolatilityTransformer<double>(opts).FitTransform(data);
        var span = fast.AsSpan();
        int cols = fast.Shape[1];
        Assert.Equal(10, cols);
        // Row 3, f0 window [2, +Inf, 4]: returns are +Inf then NaN -> last non-NaN simple return is +Inf.
        Assert.Equal(double.PositiveInfinity, span[3 * cols + 0]);
        // Row 2, f1 window [-1, 2, 4]: momentum = 4 / 2 - 1 = 1.
        Assert.Equal(1.0, span[2 * cols + 9]);
        // Row 4, f1 window [4, NaN, 6]: momentum = 6 / 4 - 1 = 0.5.
        Assert.Equal(0.5, span[4 * cols + 9]);

        AssertSameOutcomeDouble(() => new RollingVolatilityTransformer<double>(opts).FitTransform(data));
        var dataF = ToFloat(data);
        AssertSameOutcomeFloat(() => new RollingVolatilityTransformer<float>(opts).FitTransform(dataF));
    }

    // #87: duplicate window sizes must not let the typed fill write past the row.
    [Fact]
    public void TechnicalIndicators_DuplicateWindows_MatchesReference()
    {
        var opts = new TimeSeriesFeatureOptions
        {
            WindowSizes = new[] { 2, 2 },
            EnabledIndicators = TechnicalIndicators.SMA,
            UseParallelProcessing = false
        };
        var data = Column(1, 2, 3, 4, 5, 6, 7, 8);
        AssertSameOutcomeDouble(() => new TechnicalIndicatorsTransformer<double>(opts).FitTransform(data));
        var dataF = ToFloat(data);
        AssertSameOutcomeFloat(() => new TechnicalIndicatorsTransformer<float>(opts).FitTransform(dataF));
    }
}

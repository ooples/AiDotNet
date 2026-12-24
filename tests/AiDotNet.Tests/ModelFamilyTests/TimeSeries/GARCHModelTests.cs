using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class GARCHModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new GARCHModel<double>();

    // The default mean is a constant, as in Python's arch_model: only the variance moves. A trend needs a MeanModel with one.
    protected override bool CanCaptureTrend => false;

    public override string? Reference => "arch.arch_model(mean='Constant', vol='GARCH', p=1, q=1)";

    // The defaults: a constant mean and a GARCH(1,1) variance, fitted together.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new GARCHModel<double>();

    protected override IReadOnlyDictionary<string, double[]> ReferenceOutputs(
        IFullModel<double, Matrix<double>, Vector<double>> model, TimeSeriesReferenceFixture.ReferenceCase reference)
    {
        double[] train = reference.Train;
        var x = new Matrix<double>(train.Length, 1);
        for (int i = 0; i < train.Length; i++) x[i, 0] = i;
        var y = new Vector<double>(train);
        model.Train(x, y);
        var garch = (GARCHModel<double>)model;
        return new Dictionary<string, double[]>
        {
            ["forecast"] = garch.Forecast(y, reference.Horizon).ToArray(),
            ["variance"] = garch.ForecastVariance(reference.Horizon).ToArray(),
        };
    }

    protected override IReadOnlyDictionary<string, double> FittedParameters(IFullModel<double, Matrix<double>, Vector<double>> model)
        => new Dictionary<string, double>
        {
            ["mu"] = ((GARCHModel<double>)model).Forecast(new Vector<double>(new[] { 0.0 }), 1)[0],
            ["omega"] = MetadataValues(model, "Omega")[0],
            ["alpha.L1"] = MetadataValues(model, "Alpha")[0],
            ["beta.L1"] = MetadataValues(model, "Beta")[0],
        };

    private static GARCHModelOptions<double> ConstantMeanOptions(int garchOrder = 1, int maxIterations = 1000) => new()
    {
        ARCHOrder = 1,
        GARCHOrder = garchOrder,
        MaxIterations = maxIterations,
        MeanModel = new ARIMAModel<double>(new ARIMAOptions<double>
        {
            P = 0, D = 0, Q = 0,
        }),
    };

    private static Vector<double> Field(GARCHModel<double> model, string name) =>
        (Vector<double>)typeof(GARCHModel<double>)
            .GetField(name, System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!
            .GetValue(model)!;

    // A GARCH(1,1) path with clustered volatility (omega 0.1, alpha 0.15, beta 0.75), from a fixed seed.
    private static (Matrix<double> X, Vector<double> Y) Returns(int n)
    {
        var random = new Random(2869);
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        double variance = 1.0, previous = 0.0;
        for (int t = 0; t < n; t++)
        {
            variance = 0.1 + 0.15 * previous * previous + 0.75 * variance;
            double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
            previous = Math.Sqrt(variance) * Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
            x[t, 0] = t;
            y[t] = previous;
        }

        return (x, y);
    }

    // Reset clears the variance fit but not the separately trained mean model; Predict used to answer from it.
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Reset_rejects_predictions()
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = Returns(200);
        var model = new GARCHModel<double>(ConstantMeanOptions());
        model.Train(x, y);
        model.Reset();
        Xunit.Assert.Throws<InvalidOperationException>(() => model.Predict(x));
        Xunit.Assert.Throws<InvalidOperationException>(() => model.ForecastVariance(1));
        Xunit.Assert.Throws<InvalidOperationException>(() => model.Forecast(y, 1));
    }

    // Twelve residuals cannot fit GARCH(1,20): the likelihood conditions on the first 20, which leaves nothing.
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Too_few_observations_for_the_variance_equation_are_rejected()
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = Returns(12);
        var model = new GARCHModel<double>(ConstantMeanOptions(garchOrder: 20));
        var error = Xunit.Assert.Throws<ArgumentException>(() => model.Train(x, y));
        Xunit.Assert.Contains("20", error.Message);
    }

    // After SetParameters the variance cache is rebuilt with the restored coefficients:
    // sigma2[t] = w + a e[t-1]^2 + b sigma2[t-1], shock and variance before the first both at the backcast, and the one-step
    // forecast is w + a e[n-1]^2 + b sigma2[n-1].
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Restored_coefficients_rebuild_the_variance_cache()
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = Returns(200);
        var model = new GARCHModel<double>(ConstantMeanOptions());
        model.Train(x, y);

        // The variance coefficients are the last three entries of the parameter vector (alpha, beta, omega), after
        // the fitted buffers; locate them from the fields rather than assume, then change them through SetParameters.
        var parameters = model.GetParameters();
        int last = parameters.Length - 1;
        Xunit.Assert.Equal(Field(model, "_omega")[0], parameters[last]);
        Xunit.Assert.Equal(Field(model, "_alpha")[0], parameters[last - 2]);
        Xunit.Assert.Equal(Field(model, "_beta")[0], parameters[last - 1]);
        double w = 2.0 * parameters[last], a = 0.5 * parameters[last - 2], b = 0.9 * parameters[last - 1];
        parameters[last] = w;
        parameters[last - 2] = a;
        parameters[last - 1] = b;
        model.SetParameters(parameters);

        var residuals = ((Vector<double>)typeof(GARCHModel<double>)
            .GetField("_residuals", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!
            .GetValue(model)!).ToArray();
        double backcast = (double)typeof(GARCHModel<double>)
            .GetField("_backcast", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!
            .GetValue(model)!;
        double sigma2 = w + (a + b) * backcast;
        for (int t = 1; t < residuals.Length; t++)
        {
            sigma2 = Math.Max(1e-8 * backcast, w + a * residuals[t - 1] * residuals[t - 1] + b * sigma2);
        }

        double expected = w + a * residuals[residuals.Length - 1] * residuals[residuals.Length - 1] + b * sigma2;
        Xunit.Assert.Equal(expected, model.ForecastVariance(1)[0], 1e-10);
    }

    // A cancelled training stops the search before its first evaluation: nothing was fitted, so the search reports the
    // cancellation instead of returning its starting values as estimates.
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Cancellation_before_any_candidate_is_not_a_fit()
    {
        await System.Threading.Tasks.Task.Yield();
        var (_, y) = Returns(200);
        using var source = new System.Threading.CancellationTokenSource();
        source.Cancel();
        Xunit.Assert.Throws<OperationCanceledException>(
            () => GarchEstimation.Estimate(y.ToArray(), 0, true, 1, 1, 1e-8, 1000, 1e-6, source.Token));
    }

    // MaxIterations bounds the whole search: one iteration improves on the best starting point but not to the maximum.
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task MaxIterations_bounds_the_whole_search()
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = Returns(300);
        double Reached(int iterations)
        {
            var model = new GARCHModel<double>(ConstantMeanOptions(maxIterations: iterations));
            model.Train(x, y);
            return (double)model.GetModelMetadata().AdditionalInfo["LogLikelihood"];
        }

        Xunit.Assert.True(Reached(1) < Reached(1000) - 1e-3, $"{Reached(1)} vs {Reached(1000)}");
        Xunit.Assert.Equal(Reached(1000), Reached(100000), 1e-4);
    }

    // arch 9.0.0 on the same path, with its optimum refined as in scripts/reference-fixtures/timeseries.py:
    // arch_model(y, mean, lags, vol='GARCH', p, q). Order: constant, AR coefficients, omega, alphas, betas.
    // The variances are residual_variance, those of the shocks; arch's variance is that of the value, which an AR mean raises.
    [Xunit.Theory(Timeout = 120000)]
    [Xunit.MemberData(nameof(ArchFits))]
    public async System.Threading.Tasks.Task Fits_the_mean_and_the_variance_together_as_arch_does(
        int lags, bool constant, int p, int q, double[] expected, double logLikelihood, double[] variance)
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = SkewedReturns();
        var model = new GARCHModel<double>(new GARCHModelOptions<double>
        {
            ARCHOrder = p, GARCHOrder = q, Tolerance = 1e-10,
            MeanModel = new ARIMAModel<double>(new ARIMAOptions<double>
            {
                P = lags, Trend = constant ? AiDotNet.Enums.AutoRegressiveTrend.Constant : AiDotNet.Enums.AutoRegressiveTrend.None,
            }),
        });
        model.Train(x, y);

        Xunit.Assert.Equal(logLikelihood, (double)model.GetModelMetadata().AdditionalInfo["LogLikelihood"], 1e-5);
        double atZero = model.Forecast(new Vector<double>(new double[3]), 1)[0];
        var fitted = new List<double> { atZero };
        for (int lag = 1; lag <= lags; lag++)
        {
            var one = new double[3];
            one[3 - lag] = 1.0;
            fitted.Add(model.Forecast(new Vector<double>(one), 1)[0] - atZero);
        }

        fitted.AddRange(Field(model, "_omega").ToArray().Concat(Field(model, "_alpha").ToArray()).Concat(Field(model, "_beta").ToArray()));
        for (int i = 0; i < expected.Length; i++) Xunit.Assert.Equal(expected[i], fitted[i], 1e-3);
        for (int h = 0; h < 3; h++) Xunit.Assert.Equal(1.0, model.ForecastVariance(3)[h] / variance[h], 1e-3);
    }

    public static IEnumerable<object[]> ArchFits() => new[]
    {
        new object[] { 0, true, 1, 1, new[] { 0.2338764388, 0.1529631964, 0.4226519968, 0.4843420015 }, -771.98002473, new[] { 0.3953332696, 0.5115280992, 0.6169161123 } },
        new object[] { 1, true, 1, 1, new[] { 0.1442102079, 0.237966893, 0.1112201049, 0.2756496241, 0.6274574465 }, -759.04778720, new[] { 0.3791296634, 0.4536147846, 0.5208828242 } },
        new object[] { 2, true, 1, 1, new[] { 0.1140952004, 0.2275685951, 0.093580457, 0.0923640485, 0.2146374868, 0.6905389463 }, -755.70592686, new[] { 0.3714813879, 0.4286202462, 0.4803409941 } },
        new object[] { 0, false, 1, 1, new[] { 0.0, 0.1099781807, 0.2889724686, 0.6195039054 }, -796.61522415, new[] { 0.5116482369, 0.5747985157, 0.6321690521 } },
        new object[] { 0, true, 2, 1, new[] { 0.2338764441, 0.1529631974, 0.4226520077, 0.0, 0.4843419916 }, -771.98002473, new[] { 0.3953332645, 0.5115280961, 0.6169161111 } },
        new object[] { 0, true, 1, 0, new[] { 0.242990185, 0.4786859125, 0.8020002008 }, -800.87923435, new[] { 0.5871690114, 0.9495955775, 1.2402617564 } },
    };

    // 600 values from the Lehmer generator s -> 16807 s mod (2^31 - 1): shocks skewed to the left, so that the mean fitted with
    // the variance differs from the sample mean.
    private static (Matrix<double> X, Vector<double> Y) SkewedReturns()
    {
        long state = 77;
        double Uniform() => (state = state * 16807 % 2147483647) / 2147483647.0;
        var x = new Matrix<double>(600, 1);
        var y = new Vector<double>(600);
        double variance = 1.0, shock = 0.0, before = 0.0;
        for (int t = 0; t < 600; t++)
        {
            variance = 0.05 + (0.15 * shock * shock) + (0.8 * variance);
            shock = Math.Sqrt(variance) * (Math.Log(Uniform()) + 1.0);
            before = 0.1 + (0.3 * before) + shock;
            x[t, 0] = t;
            y[t] = before;
        }

        return (x, y);
    }

    // The next value is normal with the forecast variance; quantiles pair up around the forecast.
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task One_step_quantiles_are_normal_with_the_forecast_variance()
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = Returns(500);
        var model = new GARCHModel<double>(ConstantMeanOptions());
        model.Train(x, y);
        double mean = model.Forecast(y, 1)[0], deviation = Math.Sqrt(model.ForecastVariance(1)[0]);

        var quantiles = model.ForecastWithQuantiles(y, new[] { 0.05, 0.5, 0.95 }, 3);
        Xunit.Assert.Equal(mean - (1.6448536269514722 * deviation), quantiles[0.05][0], 1e-10);
        Xunit.Assert.Equal(mean + (1.6448536269514722 * deviation), quantiles[0.95][0], 1e-10);
        for (int h = 0; h < 3; h++)
        {
            Xunit.Assert.Equal(model.Forecast(y, 3)[h], quantiles[0.5][h], 1e-12);
            Xunit.Assert.Equal(2 * quantiles[0.5][h], quantiles[0.05][h] + quantiles[0.95][h], 1e-9);
        }

        var next = new Matrix<double>(3, 1);
        for (int h = 0; h < 3; h++) next[h, 0] = 500 + h;
        var (_, lower, upper) = model.PredictWithIntervals(next, 0.9);
        for (int h = 0; h < 3; h++)
        {
            Xunit.Assert.Equal(quantiles[0.05][h], lower[h], 1e-9);
            Xunit.Assert.Equal(quantiles[0.95][h], upper[h], 1e-9);
        }
    }

    // Two steps ahead the distribution is an integral over the first shock z:
    // P(y2 <= m + q) = E[ Phi((q - phi sqrt(v1) z) / sqrt(w + a v1 z^2 + b v1)) ], evaluated here on a fine grid. Checked for
    // a constant mean and for an autoregressive one, whose first shock carries over into the second value.
    [Xunit.Theory(Timeout = 120000)]
    [Xunit.InlineData(false)]
    [Xunit.InlineData(true)]
    public async System.Threading.Tasks.Task Two_step_quantiles_match_the_exact_distribution(bool autoregressive)
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = Returns(500);
        if (autoregressive) for (int t = 1; t < 500; t++) y[t] += 0.6 * y[t - 1];
        var options = ConstantMeanOptions();
        if (autoregressive) options.MeanModel = new ARIMAModel<double>(new ARIMAOptions<double> { P = 1 });
        var model = new GARCHModel<double>(options);
        model.Train(x, y);

        var mean = model.Forecast(y, 3);
        double phi = autoregressive ? (mean[2] - mean[1]) / (mean[1] - mean[0]) : 0.0;
        double v1 = model.ForecastVariance(1)[0];
        double w = Field(model, "_omega")[0], a = Field(model, "_alpha")[0], b = Field(model, "_beta")[0];
        foreach (double probability in new[] { 0.6, 0.9, 0.99 })
        {
            double q = model.ForecastWithQuantiles(y, new[] { probability }, 2)[probability][1] - mean[1];
            double reached = 0.0;
            for (int i = -8000; i <= 8000; i++)
            {
                double z = i / 1000.0;
                double v2 = w + (a * v1 * z * z) + (b * v1);
                reached += NormalDistribution.Cumulative((q - (phi * Math.Sqrt(v1) * z)) / Math.Sqrt(v2)) * Math.Exp(-0.5 * z * z);
            }

            reached /= 1000.0 * Math.Sqrt(2.0 * Math.PI);
            Xunit.Assert.Equal(probability, reached, 3e-3);
        }
    }

    // On training times the ranges come from the conditional variances and hold their share of the values.
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Ranges_hold_their_share_of_the_values()
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = Returns(4000);
        var model = new GARCHModel<double>(ConstantMeanOptions());
        model.Train(x, y);
        var (predicted, lower, upper) = model.PredictWithIntervals(x, 0.8);
        double share = Enumerable.Range(0, 4000).Count(t => y[t] >= lower[t] && y[t] <= upper[t]) / 4000.0;
        Xunit.Assert.InRange(share, 0.78, 0.82);

        var variance = model.GetConditionalVariance();
        Xunit.Assert.Equal(4000, variance.Length);
        Xunit.Assert.Equal(1.2815515655446004 * Math.Sqrt(variance[17]), upper[17] - predicted[17], 1e-9);
        Xunit.Assert.True(variance.ToArray().Max() > 3 * variance.ToArray().Min());
    }

    // Values that follow the training series move the variance; the same call gives the same numbers.
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task A_shock_after_training_widens_the_quantiles()
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = Returns(500);
        var model = new GARCHModel<double>(ConstantMeanOptions());
        model.Train(x, y);
        double Width(double last)
        {
            var history = new Vector<double>(y.ToArray().Append(last).ToArray());
            var quantiles = model.ForecastWithQuantiles(history, new[] { 0.1, 0.9 }, 5);
            return quantiles[0.9][4] - quantiles[0.1][4];
        }

        Xunit.Assert.True(Width(8.0) > 1.2 * Width(0.0), $"{Width(8.0)} vs {Width(0.0)}");
        Xunit.Assert.Equal(Width(8.0), Width(8.0));
    }

    // The default mean is flat; an ARIMA mean with a drift follows a trend, and its unknown first level is no shock.
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task A_mean_model_with_a_drift_follows_a_trend()
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = Returns(300);
        for (int t = 0; t < 300; t++) y[t] += 1000.0 + (0.5 * t);
        var flat = new GARCHModel<double>();
        var rising = new GARCHModel<double>(new GARCHModelOptions<double>
        {
            MeanModel = new ARIMAModel<double>(new ARIMAOptions<double>
            {
                P = 1, D = 1, Q = 1, Trend = AiDotNet.Enums.AutoRegressiveTrend.ConstantAndLinear,
            }),
        });
        flat.Train(x, y);
        rising.Train(x, y);
        Xunit.Assert.Equal(flat.Forecast(y, 40)[0], flat.Forecast(y, 40)[39], 1e-9);
        Xunit.Assert.InRange(rising.Forecast(y, 40)[39] - rising.Forecast(y, 40)[0], 17.0, 22.0);
        Xunit.Assert.InRange(rising.ForecastVariance(1)[0], 0.1, 10.0);
    }

    // The variance floor used to be 1e-8 whatever the unit, which swallowed the variance of small returns.
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task The_fit_does_not_depend_on_the_unit_of_the_series()
    {
        await System.Threading.Tasks.Task.Yield();
        const double unit = 1e-5;
        var (x, y) = Returns(1000);
        var small = new Vector<double>(y.ToArray().Select(value => unit * value).ToArray());
        var model = new GARCHModel<double>(ConstantMeanOptions());
        var scaled = new GARCHModel<double>(ConstantMeanOptions());
        model.Train(x, y);
        scaled.Train(x, small);
        Xunit.Assert.Equal(Field(model, "_alpha")[0], Field(scaled, "_alpha")[0], 1e-4);
        Xunit.Assert.Equal(Field(model, "_beta")[0], Field(scaled, "_beta")[0], 1e-4);
        double expected = model.ForecastVariance(1)[0];
        Xunit.Assert.Equal(1.0, scaled.ForecastVariance(1)[0] / (unit * unit * expected), 1e-3);
    }

    // A copy used to share the mean model, so training it changed the original's predictions.
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Training_a_copy_leaves_the_original_alone()
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = Returns(300);
        var model = new GARCHModel<double>(ConstantMeanOptions());
        model.Train(x, y);
        double before = model.Forecast(y, 1)[0];
        var copy = (GARCHModel<double>)model.DeepCopy();
        var original = model.ForecastWithQuantiles(y, new[] { 0.9 }, 4)[0.9].ToArray();
        Xunit.Assert.Equal(original, copy.ForecastWithQuantiles(y, new[] { 0.9 }, 4)[0.9].ToArray());

        copy.Train(x, new Vector<double>(y.ToArray().Select(value => value + 100.0).ToArray()));
        Xunit.Assert.Equal(before, model.Forecast(y, 1)[0]);
        Xunit.Assert.Equal(before + 100.0, copy.Forecast(y, 1)[0], 1e-6);
    }

    // The facade exposes the variance: AiModelResult.PredictVariance returns the GARCH variance forecast, and a
    // model without a variance equation is refused.
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task The_facade_forecasts_the_variance()
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = Returns(200);
        var model = new GARCHModel<double>(ConstantMeanOptions());
        model.Train(x, y);
        var result = new AiDotNet.Models.Results.AiModelResult<double, Matrix<double>, Vector<double>> { Model = model };

        var expected = model.ForecastVariance(5).ToArray();
        var actual = result.PredictVariance(5).ToArray();
        Xunit.Assert.Equal(5, actual.Length);
        for (int h = 0; h < 5; h++) Xunit.Assert.Equal(expected[h], actual[h], 12);

        var other = new AiDotNet.Models.Results.AiModelResult<double, Matrix<double>, Vector<double>>
        {
            Model = new ARIMAModel<double>(),
        };
        Xunit.Assert.Throws<NotSupportedException>(() => other.PredictVariance(5));
    }

    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Null_input_is_refused_although_a_constant_mean_reads_none()
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = Returns(100);
        var model = new GARCHModel<double>();
        model.Train(x, y);
#pragma warning disable CS8625 // the null is the point of the test
        Xunit.Assert.Throws<ArgumentNullException>(() => model.PredictSingle(null));
#pragma warning restore CS8625
    }

    // The first 12 values have no shock under a mean with a seasonal difference, so the variance equation is the one of a
    // model fitted to the seasonal differences themselves.
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Values_a_differenced_mean_uses_up_are_not_shocks()
    {
        await System.Threading.Tasks.Task.Yield();
        var (_, shocks) = Returns(400);
        const int period = 12;
        int n = shocks.Length + period;
        var y = new Vector<double>(n);
        var times = new Matrix<double>(n, 1);
        for (int t = 0; t < n; t++)
        {
            times[t, 0] = t;
            y[t] = t < period ? 50.0 + t : y[t - period] + shocks[t - period];
        }

        GARCHModel<double> Fitted(ITimeSeriesModel<double> mean, Matrix<double> x, Vector<double> series)
        {
            var model = new GARCHModel<double>(new GARCHModelOptions<double> { MeanModel = mean });
            model.Train(x, series);
            return model;
        }

        var seasonal = Fitted(new SARIMAModel<double>(new SARIMAOptions<double> { P = 0, SeasonalD = 1, SeasonalPeriod = period }), times, y);
        var plain = Fitted(
            new ARIMAModel<double>(new ARIMAOptions<double> { Trend = AiDotNet.Enums.AutoRegressiveTrend.None }),
            times.GetSubMatrix(0, 0, shocks.Length, 1), shocks);

        double[] expected = plain.ForecastVariance(5).ToArray(), actual = seasonal.ForecastVariance(5).ToArray();
        for (int h = 0; h < 5; h++) Xunit.Assert.InRange(actual[h] / expected[h], 1.0 - 1e-3, 1.0 + 1e-3);
    }
}

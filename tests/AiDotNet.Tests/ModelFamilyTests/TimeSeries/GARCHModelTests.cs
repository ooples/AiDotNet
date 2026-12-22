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

    public override string? Reference => "GARCH(1,1) Gaussian maximum likelihood, constant mean (scipy.optimize)";

    // GARCH(1,1) on the residuals of a constant mean: the mean model is ARIMA(0,0,0) with an intercept and no
    // seasonal part, whose fit is the training mean.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new GARCHModel<double>(new GARCHModelOptions<double>
        {
            ARCHOrder = 1,
            GARCHOrder = 1,
            MeanModel = new ARIMAModel<double>(new ARIMAOptions<double>
            {
                P = 0, D = 0, Q = 0,
            }),
        });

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
    // sigma2[0] = sample variance of the residuals, sigma2[t] = w + a e[t-1]^2 + b sigma2[t-1], and the one-step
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
        double sigma2 = AiDotNet.Helpers.StatisticsHelper<double>.CalculateVariance(new Vector<double>(residuals));
        for (int t = 1; t < residuals.Length; t++)
        {
            sigma2 = Math.Max(1e-8, w + a * residuals[t - 1] * residuals[t - 1] + b * sigma2);
        }

        double expected = w + a * residuals[residuals.Length - 1] * residuals[residuals.Length - 1] + b * sigma2;
        Xunit.Assert.Equal(expected, model.ForecastVariance(1)[0], 1e-10);
    }

    // A cancelled training stops the variance search before its first evaluation: nothing was fitted, so the
    // search reports the cancellation instead of installing its starting values as estimates.
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Cancellation_before_any_candidate_is_not_a_fit()
    {
        await System.Threading.Tasks.Task.Yield();
        var (_, y) = Returns(200);
        var model = new GARCHModel<double>(ConstantMeanOptions());
        using var source = new System.Threading.CancellationTokenSource();
        source.Cancel();
        typeof(TimeSeriesModelBase<double>)
            .GetProperty("TrainingCancellationToken", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!
            .SetValue(model, source.Token);
        var estimate = typeof(GARCHModel<double>)
            .GetMethod("EstimateParameters", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!;

        var error = Xunit.Assert.Throws<System.Reflection.TargetInvocationException>(() => estimate.Invoke(model, new object[] { y }));
        Xunit.Assert.IsAssignableFrom<OperationCanceledException>(error.InnerException);
        Xunit.Assert.Throws<InvalidOperationException>(() => model.ForecastVariance(1));
    }

    // MaxIterations bounds the whole multi-start search rather than each of its five starts. With a budget of one
    // iteration, only the start with the lowest objective is refined, by one BFGS iteration, and the fit is that
    // iterate: reproduced here from the model's own objective, starts and shared optimiser.
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task MaxIterations_bounds_the_whole_search()
    {
        await System.Threading.Tasks.Task.Yield();
        const System.Reflection.BindingFlags Private = System.Reflection.BindingFlags.NonPublic
            | System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Static;
        var (x, y) = Returns(300);
        var model = new GARCHModel<double>(ConstantMeanOptions(maxIterations: 1));
        model.Train(x, y);

        var type = typeof(GARCHModel<double>);
        double[] residuals = ((Vector<double>)type.GetField("_residuals", Private)!.GetValue(model)!).ToArray();
        int n = residuals.Length;
        double unconditional = AiDotNet.Helpers.StatisticsHelper<double>.CalculateVariance(new Vector<double>(residuals));
        double floor = 1e-8 * unconditional;
        var pack = type.GetMethod("Pack", Private)!;
        var unpack = type.GetMethod("Unpack", Private)!;
        var logLikelihood = type.GetMethod("CalculateLogLikelihoodDouble", Private)!;
        double[] Coefficients(double[] u)
        {
            var args = new object?[] { u, 1, 1, floor, null, null, null };
            unpack.Invoke(null, args);
            return new[] { (double)args[4]!, ((double[])args[5]!)[0], ((double[])args[6]!)[0] };
        }

        double Objective(double[] u)
        {
            double[] c = Coefficients(u);
            double ll = (double)logLikelihood.Invoke(model, new object[] { residuals, unconditional, c[0], new[] { c[1] }, new[] { c[2] }, floor })!;
            return -ll / n;
        }

        double[]? bestStart = null;
        double bestValue = double.PositiveInfinity;
        foreach (var (a0, b0) in new[] { (0.05, 0.90), (0.10, 0.80), (0.20, 0.60), (0.30, 0.30), (0.50, 0.10) })
        {
            var u0 = (double[])pack.Invoke(null, new object[] { unconditional * (1 - a0 - b0), a0, b0, 1, 1, floor })!;
            double f0 = Objective(u0);
            if (f0 < bestValue) { bestValue = f0; bestStart = u0; }
        }

        var (u, _) = ArimaMaximumLikelihood.Minimize(Objective, bestStart!, bestValue, 1, 1e-6 / n);
        double[] expected = Coefficients(u);
        double[] fitted = { Field(model, "_omega")[0], Field(model, "_alpha")[0], Field(model, "_beta")[0] };
        for (int i = 0; i < 3; i++) Xunit.Assert.Equal(expected[i], fitted[i], 12);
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
}

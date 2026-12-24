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
        const double floor = 1e-8;
        double unconditional = AiDotNet.Helpers.StatisticsHelper<double>.CalculateVariance(new Vector<double>(residuals));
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

using System;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// ARIMA and SARIMA models saved in state format 2 keep forecasting with the recursion they were fitted as. The
/// expected values are that recursion written out here: Box and Jenkins, "Time Series Analysis: Forecasting and
/// Control", chapters 5 and 9, for w the differenced series:
/// w(t) = c + phi w(t-1) + PHI w(t-s) - phi PHI w(t-s-1), without the last term for a fit whose terms add up.
/// </summary>
public class ArimaSavedRecursionTests
{
    private const int N = 80;
    private const int Period = 4;
    private const double Phi = 0.5;
    private const double SeasonalPhi = 0.3;
    private const double Constant = 0.7;

    private static double[] Series()
    {
        var random = new Random(17);
        return Enumerable.Range(0, N).Select(t => 20.0 + 0.4 * t + 3.0 * Math.Sin(Math.PI * t / 2.0) + random.NextDouble()).ToArray();
    }

    private static Matrix<double> Times(int start, int rows)
    {
        var x = new Matrix<double>(rows, 1);
        for (int t = 0; t < rows; t++) x[t, 0] = start + t;
        return x;
    }

    private static void Set(object model, string field, object value)
    {
        FieldInfo info = model.GetType().GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"{model.GetType().Name} has no field {field}.");
        info.SetValue(model, value);
    }

    private static TimeSeriesModelBase<double> Empty(bool seasonal) => seasonal
        ? new SARIMAModel<double>(new SARIMAOptions<double> { P = 1, D = 1, Q = 0, SeasonalP = 1, SeasonalD = 0, SeasonalQ = 0, SeasonalPeriod = Period })
        : new ARIMAModel<double>(new ARIMAOptions<double> { P = 1, D = 1, Q = 0, SeasonalP = 1, SeasonalD = 0, SeasonalQ = 0, SeasonalPeriod = Period });

    // A model holding what format 2 held, and its bytes with that format's number.
    private static byte[] Format2(bool seasonal, bool multiplicative)
    {
        TimeSeriesModelBase<double> model = Empty(seasonal);
        model.Train(Times(0, N), new Vector<double>(Series()));
        Set(model, "_savedRecursion", true);
        Set(model, "_multiplicativeRecursion", multiplicative);
        Set(model, "_constant", Constant);
        Set(model, "_arCoefficients", new Vector<double>(new[] { Phi }));
        Set(model, "_regressionCoefficients", Vector<double>.Empty());
        if (seasonal) Set(model, "_sarCoefficients", new Vector<double>(new[] { SeasonalPhi }));
        else
        {
            Set(model, "_sarCoefficients", Vector<double>.Empty());
            Set(model, "_seasonalArCoefficients", new[] { SeasonalPhi });
        }

        byte[] bytes = model.Serialize();
        byte[] marker = BitConverter.GetBytes(ARIMAModel<double>.StateFormatMarker)
            .Concat(BitConverter.GetBytes(ARIMAModel<double>.SavedRecursionStateFormat)).ToArray();
        int at = Enumerable.Range(0, bytes.Length - marker.Length).First(i => marker.SequenceEqual(bytes.Skip(i).Take(marker.Length)));
        bytes[at + sizeof(int)] = 2;
        return bytes;
    }

    private static double[] ByHand(double[] y, int steps, bool multiplicative)
    {
        var w = y.Skip(1).Zip(y, (next, previous) => next - previous).ToList();
        double level = y[^1];
        var forecast = new double[steps];
        for (int h = 0; h < steps; h++)
        {
            int t = w.Count;
            double value = Constant + Phi * w[t - 1] + SeasonalPhi * w[t - Period];
            if (multiplicative) value -= Phi * SeasonalPhi * w[t - Period - 1];
            w.Add(value);
            forecast[h] = level += value;
        }

        return forecast;
    }

    private static void AssertEqual(double[] expected, Vector<double> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int h = 0; h < expected.Length; h++) Assert.Equal(expected[h], actual[h], 9);
    }

    [Theory]
    [InlineData(false, true)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void A_format_2_model_forecasts_with_its_own_recursion_also_after_saving_it_again(bool seasonal, bool multiplicative)
    {
        double[] y = Series();
        double[] expected = ByHand(y, 10, multiplicative);
        TimeSeriesModelBase<double> loaded = Empty(seasonal);
        // Loading into a fitted instance leaves nothing of that fit behind.
        loaded.Train(Times(0, N), new Vector<double>(y));
        loaded.Deserialize(Format2(seasonal, multiplicative));

        TimeSeriesModelBase<double> again = Empty(seasonal);
        again.Deserialize(loaded.Serialize());
        var copy = Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(loaded.Clone());
        foreach (TimeSeriesModelBase<double> model in new[] { loaded, again, copy })
        {
            AssertEqual(expected, model.Forecast(new Vector<double>(y), 10));
            AssertEqual(expected, model.Predict(Times(N, 10)));
            AssertEqual(ByHand(y.Take(50).ToArray(), 1, multiplicative), model.Predict(Times(50, 1)));
            Assert.Equal(Constant, Convert.ToDouble(model.GetModelMetadata().AdditionalInfo["Constant"]), 12);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void What_format_2_did_not_hold_is_named_and_a_new_fit_brings_it_back(bool seasonal)
    {
        double[] y = Series();
        TimeSeriesModelBase<double> model = Empty(seasonal);
        model.Deserialize(Format2(seasonal, multiplicative: true));
        Action intervals = () =>
        {
            if (model is ARIMAModel<double> arima) arima.PredictWithIntervals(Times(N, 3));
            else ((SARIMAModel<double>)model).PredictWithIntervals(Times(N, 3));
        };
        Assert.Contains("trained again", Assert.Throws<InvalidOperationException>(intervals).Message);

        TimeSeriesModelBase<double> fresh = Empty(seasonal);
        fresh.Train(Times(0, N), new Vector<double>(y));
        model.Train(Times(0, N), new Vector<double>(y));
        intervals();
        AssertEqual(fresh.Forecast(new Vector<double>(y), 6).ToArray(), model.Forecast(new Vector<double>(y), 6));
    }

    // The bytes as a version wrote them that did not know these names: a reader skips a name it does not know.
    internal static byte[] Without(byte[] saved, params string[] names)
    {
        var bytes = (byte[])saved.Clone();
        foreach (string name in names)
        {
            // BinaryWriter puts the length in front, so a longer name that ends the same way is not taken for it.
            byte[] text = new[] { (byte)name.Length }.Concat(System.Text.Encoding.UTF8.GetBytes(name)).ToArray();
            int[] places = Enumerable.Range(0, bytes.Length - text.Length + 1)
                .Where(i => text.AsSpan().SequenceEqual(bytes.AsSpan(i, text.Length))).ToArray();
            Assert.NotEmpty(places);
            foreach (int at in places) bytes[at + 1] = (byte)'#';
        }

        return bytes;
    }

    // TBATS up to 0.238.0-beta.20261223.4 without a season: the plain error alone moves level and trend, and an ARMA(1,1)
    // of those errors, conditional on the first one, is added to what the state forecasts.
    private static (double[] Inside, double[] Ahead) SeparateArma(
        double[] y, double level, double trend, double alpha, double beta, double phi, double ar, double ma, int steps)
    {
        var inside = new double[y.Length];
        double error = 0.0, innovation = 0.0;
        for (int t = 0; t < y.Length; t++)
        {
            double expected = ar * error + ma * innovation;
            double state = level + phi * trend;
            inside[t] = state + expected;
            error = y[t] - state;
            innovation = t == 0 ? 0.0 : error - expected;
            level = state + alpha * error;
            trend = phi * trend + beta * error;
        }

        var ahead = new double[steps];
        for (int h = 0; h < steps; h++)
        {
            error = ar * error + ma * innovation;
            innovation = 0.0;
            level += phi * trend;
            trend *= phi;
            ahead[h] = level + error;
        }

        return (inside, ahead);
    }

    private static TBATSModel<double> Tbats(int order) => new(new TBATSModelOptions<double>
    {
        ARMAOrder = order, SeasonalPeriods = Array.Empty<int>(), MaxIterations = 200,
    });

    private static T Get<T>(object model, string field) => Assert.IsType<T>(
        model.GetType().GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(model));

    [Fact]
    public void A_tbats_file_with_separate_arma_errors_keeps_its_recursion_until_it_is_trained_again()
    {
        const double Ar = 0.6, Ma = 0.2;
        double[] y = Series();
        var options = new TBATSModelOptions<double> { ARMAOrder = 0, SeasonalPeriods = Array.Empty<int>(), MaxIterations = 200 };
        var model = new TBATSModel<double>(options);
        model.Train(Times(0, N), new Vector<double>(y));
        options.ARMAOrder = 1;
        Set(model, "_arCoefficients", new Vector<double>(new[] { Ar }));
        Set(model, "_maCoefficients", new Vector<double>(new[] { Ma }));
        double[] smoothing = Get<double[]>(model, "_smoothing"), seed = Get<double[]>(model, "_seedState");
        byte[] old = Without(model.Serialize(), "TBATSModel._jointSeedState", "TBATSModel.SeasonalPeriods");
        var (inside, ahead) = SeparateArma(y, seed[0], seed[1], smoothing[0], smoothing[1], options.TrendDampingFactor, Ar, Ma, 10);

        // Loading into an instance fitted with joint errors leaves nothing of that fit behind.
        TBATSModel<double> loaded = Tbats(1);
        loaded.Train(Times(0, N), new Vector<double>(y));
        loaded.Deserialize(old);
        var byDefault = new TBATSModel<double>();
        byDefault.Deserialize(old);
        var again = new TBATSModel<double>();
        again.Deserialize(loaded.Serialize());
        var copy = Assert.IsType<TBATSModel<double>>(loaded.Clone());
        foreach (TBATSModel<double> each in new[] { loaded, byDefault, again, copy })
        {
            AssertEqual(ahead, each.Forecast(new Vector<double>(y), 10));
            AssertEqual(ahead, each.Predict(Times(N, 10)));
            AssertEqual(inside, each.Predict(Times(0, N)));
        }

        TBATSModel<double> fresh = Tbats(1);
        fresh.Train(Times(0, N), new Vector<double>(y));
        loaded.Train(Times(0, N), new Vector<double>(y));
        AssertEqual(fresh.Forecast(new Vector<double>(y), 10).ToArray(), loaded.Forecast(new Vector<double>(y), 10));
    }

    [Fact]
    public void A_new_tbats_file_with_arma_errors_leaves_the_field_empty_that_earlier_versions_forecast_from()
    {
        double[] y = Series();
        TBATSModel<double> joint = Tbats(1), without = Tbats(0);
        joint.Train(Times(0, N), new Vector<double>(y));
        without.Train(Times(0, N), new Vector<double>(y));
        Assert.Empty(Get<double[]>(joint, "_seedState"));
        Assert.Equal(2, Get<double[]>(without, "_seedState").Length);

        double[] expected = joint.Forecast(new Vector<double>(y), 10).ToArray();
        double[] plain = without.Forecast(new Vector<double>(y), 10).ToArray();
        without.Deserialize(joint.Serialize());
        AssertEqual(expected, without.Forecast(new Vector<double>(y), 10));

        TBATSModel<double> second = Tbats(0);
        second.Train(Times(0, N), new Vector<double>(y));
        joint.Deserialize(second.Serialize());
        AssertEqual(plain, joint.Forecast(new Vector<double>(y), 10));
    }

    [Fact]
    public void An_older_tbats_file_is_trained_further_with_the_seasons_it_was_fitted_with()
    {
        double[] y = Series();
        var model = new TBATSModel<double>(new TBATSModelOptions<double> { SeasonalPeriods = new[] { Period }, MaxIterations = 200 });
        model.Train(Times(0, N), new Vector<double>(y));
        var loaded = new TBATSModel<double>();
        loaded.Deserialize(Without(model.Serialize(), "TBATSModel._jointSeedState", "TBATSModel.SeasonalPeriods", "SeasonalPeriods"));
        AssertEqual(model.Forecast(new Vector<double>(y), 8).ToArray(), loaded.Forecast(new Vector<double>(y), 8));
        loaded.Train(Times(0, N), new Vector<double>(y));
        Assert.Equal(new[] { Period }, Get<int[]>(loaded, "_activePeriods"));
    }

    [Fact]
    public void A_neural_network_arima_file_without_its_differencing_order_uses_the_one_in_its_options()
    {
        double[] y = Series();
        NeuralNetworkARIMAModel<double> Create(int differencing) => new(new NeuralNetworkARIMAOptions<double>
        {
            AROrder = 1, MAOrder = 1, DifferencingOrder = differencing, TrainingEpochs = 5,
        });
        NeuralNetworkARIMAModel<double> model = Create(1), loaded = Create(0);
        model.Train(Times(0, N), new Vector<double>(y));
        loaded.Train(Times(0, N), new Vector<double>(y));
        loaded.Deserialize(Without(model.Serialize(), "NeuralNetworkARIMAModel._fittedDifferencingOrder"));
        var again = Create(0);
        again.Deserialize(loaded.Serialize());
        foreach (NeuralNetworkARIMAModel<double> each in new[] { loaded, again })
        {
            AssertEqual(model.Forecast(new Vector<double>(y), 8).ToArray(), each.Forecast(new Vector<double>(y), 8));
            AssertEqual(model.Predict(Times(0, N + 8)).ToArray(), each.Predict(Times(0, N + 8)));
            Assert.Equal(1, Convert.ToInt32(each.GetModelMetadata().AdditionalInfo["Differencing"]));
        }
    }
}

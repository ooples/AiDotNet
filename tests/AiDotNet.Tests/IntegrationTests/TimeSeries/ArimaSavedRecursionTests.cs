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
}

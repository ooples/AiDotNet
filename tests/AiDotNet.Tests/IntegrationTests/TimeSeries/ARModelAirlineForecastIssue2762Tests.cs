using System;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// Regression tests for issue #2762: ARModel.Forecast on the Box-Jenkins airline passengers series
/// fell far below the series instead of matching statsmodels <c>AutoReg(lags=1, trend='c')</c>.
/// </summary>
public class ARModelAirlineForecastIssue2762Tests
{
    // Box-Jenkins airline passengers (series G), monthly totals in thousands, Jan 1949 - Dec 1960.
    private static readonly double[] AirlinePassengers =
    {
        112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118,
        115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
        145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166,
        171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
        196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201,
        204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
        242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278,
        284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
        315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336,
        340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
        360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405,
        417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432,
    };

    private const int TrainSize = 120;
    private const int Horizon = 24;

    // statsmodels 0.15.0: AutoReg(train, lags=1, trend="c").fit()
    private const double StatsmodelsConst = 14.264266574592508;
    private const double StatsmodelsPhi = 0.9495253077479597;
    private const double StatsmodelsMape = 0.2887;
    private const double GoldenMapeTolerance = 0.05;

    private static (ARModel<double> model, Vector<double> history, double[] actual) TrainOnFirst120()
    {
        var history = new Vector<double>(TrainSize);
        var x = new Matrix<double>(TrainSize, 1);
        for (int i = 0; i < TrainSize; i++)
        {
            history[i] = AirlinePassengers[i];
            x[i, 0] = i;
        }

        var model = new ARModel<double>(new ARModelOptions<double> { AROrder = 1, Trend = AutoRegressiveTrend.Constant, AutoDetectSeasonality = false });
        model.Train(x, history);

        var actual = new double[Horizon];
        Array.Copy(AirlinePassengers, TrainSize, actual, 0, Horizon);
        return (model, history, actual);
    }

    [Fact]
    public void Forecast_AirlinePassengers_MatchesStatsmodelsAutoRegMape()
    {
        var (model, history, actual) = TrainOnFirst120();

        var forecast = model.Forecast(history, Horizon);

        double mape = 0;
        for (int i = 0; i < Horizon; i++)
        {
            mape += Math.Abs((actual[i] - forecast[i]) / actual[i]);
        }
        mape /= Horizon;

        Assert.True(mape <= StatsmodelsMape + GoldenMapeTolerance,
            $"AR(1) MAPE {mape:F4} exceeds statsmodels {StatsmodelsMape:F4} + {GoldenMapeTolerance}");
        // Same model and estimator as statsmodels, so the MAPE should agree to rounding.
        Assert.Equal(StatsmodelsMape, mape, 3);
    }

    [Fact]
    public void Forecast_AirlinePassengers_MatchesStatsmodelsRecursion()
    {
        var (model, history, _) = TrainOnFirst120();

        var forecast = model.Forecast(history, Horizon);

        // AutoReg forecast: y[t] = const + phi * y[t-1], seeded with the last observation.
        double previous = history[TrainSize - 1];
        for (int i = 0; i < Horizon; i++)
        {
            double expected = StatsmodelsConst + StatsmodelsPhi * previous;
            Assert.Equal(expected, forecast[i], 6);
            previous = expected;
        }
    }

    // statsmodels 0.15.0 AutoReg on the first 120 months, predict(start=120, end=143): forecasts at steps 1, 12, 24.
    // Linear trend, two lags (phi = 1.086, -0.515: stationary although |phi| sums to 1.6, so nothing is shrunk).
    [Theory]
    [InlineData(2, AutoRegressiveTrend.ConstantAndLinear, 0, 377.3378881119, 427.1032652422, 456.3301627227)]
    // Constant and monthly dummies, one lag.
    [InlineData(1, AutoRegressiveTrend.Constant, 12, 340.5644167961, 343.7389056606, 349.6263827356)]
    // Constant, linear trend and monthly dummies, one lag (MAPE 0.0695).
    [InlineData(1, AutoRegressiveTrend.ConstantAndLinear, 12, 349.5168892192, 395.5681453504, 427.1277197390)]
    public void Forecast_AirlinePassengers_MatchesStatsmodelsDeterministicTerms(
        int lags, AutoRegressiveTrend trend, int period, double step1, double step12, double step24)
    {
        var history = new Vector<double>(TrainSize);
        var x = new Matrix<double>(TrainSize, 1);
        for (int i = 0; i < TrainSize; i++)
        {
            history[i] = AirlinePassengers[i];
            x[i, 0] = i;
        }

        var model = new ARModel<double>(new ARModelOptions<double>
        {
            AROrder = lags,
            Trend = trend,
            SeasonalPeriod = period,
            AutoDetectSeasonality = false,
        });
        model.Train(x, history);

        var forecast = model.Forecast(history, Horizon);

        // The deterministic terms are fitted jointly with the lags, as AutoReg does, so the forecasts agree to rounding.
        Assert.Equal(step1, forecast[0], 6);
        Assert.Equal(step12, forecast[11], 6);
        Assert.Equal(step24, forecast[23], 6);
    }
}

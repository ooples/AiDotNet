using System;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// Regression tests for issues #2803 and #2804: ARIMAModel and SARIMAModel forecasts matched no standard
/// estimator. Both now fit by exact maximum likelihood of the multiplicative seasonal model, so their forecasts
/// agree with statsmodels' default fit. References: statsmodels 0.15.0 on the first 120 months of the airline
/// passengers series, the L-BFGS fit refined by Nelder-Mead and BFGS to gtol 1e-12 (it moves the default fit's
/// forecast by under 1e-5).
/// </summary>
public class ArimaMaximumLikelihoodIssue2803Tests
{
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
    };

    // The issue asks for 0.1% a month; the fits agree far more closely than that.
    private const double RelativeTolerance = 1e-4;

    // SARIMAX(train, order=(1, 1, 1)).fit().forecast(24)
    private static readonly double[] Arima111 =
    {
        371.772818047, 353.9727612644, 363.0845341738, 358.4202566062, 360.8078803369, 359.5856659646,
        360.2113122726, 359.8910466044, 360.0549892297, 359.9710677012, 360.0140267726, 359.9920362077,
        360.0032930838, 359.9975307371, 360.0004804577, 359.9989705084, 359.999743445, 359.999347782,
        359.9995503202, 359.9994466418, 359.9994997143, 359.9994725467, 359.9994864537, 359.9994793348,
    };

    // SARIMAX(train, order=(1, 1, 1), trend="c") (the same model as ARIMA(order=(1, 1, 1), trend="t")): drift.
    private static readonly double[] Arima111Drift =
    {
        373.4365258502, 357.830851733, 369.0446077096, 366.4372371579, 370.952446685, 371.7971054162,
        374.5333459894, 376.2947786758, 378.5585689103, 380.5634741792, 382.7017932401, 384.7713588303,
        386.8763558378, 388.9630936168, 391.0592411076, 393.150539397, 395.2443366741, 397.3368461228,
        399.430019241, 401.5228503437, 403.6158577007, 405.7087742268, 407.8017375618, 409.8946767742,
    };

    // SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)): ARIMAModel with its seasonality
    // left to the data (period 12, one seasonal difference).
    // statsmodels' own start stops at a lower peak of the likelihood (-398.8302); started from (0.3, -0.5, 0.1, -0.2, 130) it
    // reaches -398.7590, whose forecasts these are.
    private static readonly double[] Sarima111x111 =
    {
        345.529339, 325.86273, 372.682646, 360.421677, 374.982473, 445.785912,
        501.87931, 515.236675, 416.835355, 370.877147, 321.296169, 348.666729,
        356.000472, 335.936078, 381.291423, 368.107551, 383.385946, 455.420093,
        511.554201, 525.535675, 424.945094, 379.835595, 330.768942, 357.830299,
    };

    // SARIMAX(train, order=(1, 0, 1), seasonal_order=(1, 0, 1, 12), trend="c")
    private static readonly double[] Sarima101x101Constant =
    {
        341.1898335049, 320.0717686457, 362.2035448958, 348.7147998722, 362.6350779268, 431.197401268,
        484.2558115206, 497.1424741911, 401.2513863521, 357.6937935388, 310.7997828398, 336.5833122524,
        340.434177177, 320.0520928269, 360.2921512605, 347.2347715306, 360.4509138671, 426.0390245101,
        476.7745373376, 489.0168029321, 397.0170946283, 355.1759388768, 310.1419176684, 334.7626986923,
    };

    public static TheoryData<string> Cases => new() { "arima111", "arima111-drift", "arima111-detected", "sarima" };

    [Theory]
    [MemberData(nameof(Cases))]
    public void Forecast_AirlinePassengers_MatchesStatsmodelsMaximumLikelihood(string name)
    {
        (TimeSeriesModelBase<double> model, double[] expected) = name switch
        {
            "arima111" => ((TimeSeriesModelBase<double>)new ARIMAModel<double>(new ARIMAOptions<double>
            {
                P = 1, D = 1, Q = 1,
            }), Arima111),
            "arima111-drift" => (new ARIMAModel<double>(new ARIMAOptions<double>
            {
                P = 1, D = 1, Q = 1, Trend = AiDotNet.Enums.AutoRegressiveTrend.ConstantAndLinear,
            }), Arima111Drift),
            "arima111-detected" => (new ARIMAModel<double>(new ARIMAOptions<double>
            {
                P = 1, D = 1, Q = 1, SeasonalP = 1, SeasonalD = -1, SeasonalQ = 1, AutoDetectSeasonality = true,
            }), Sarima111x111),
            _ => (new SARIMAModel<double>(new SARIMAOptions<double>
            {
                P = 1, D = 0, Q = 1, SeasonalP = 1, SeasonalD = 0, SeasonalQ = 1, SeasonalPeriod = 12,
                Trend = AiDotNet.Enums.AutoRegressiveTrend.Constant,
            }), Sarima101x101Constant),
        };

        var history = new Vector<double>(AirlinePassengers);
        var x = new Matrix<double>(history.Length, 1);
        for (int i = 0; i < history.Length; i++) x[i, 0] = i;
        model.Train(x, history);

        var forecast = model.Forecast(history, expected.Length);

        for (int h = 0; h < expected.Length; h++)
        {
            double gap = Math.Abs(forecast[h] / expected[h] - 1.0);
            Assert.True(gap < RelativeTolerance,
                $"{name} step {h + 1}: {forecast[h]:F6} vs statsmodels {expected[h]:F6} (relative gap {gap:E2})");
        }
    }
}

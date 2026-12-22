using AiDotNet.AnomalyDetection.TimeSeries;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// Regression tests for issue #2969: MatrixProfileDetector's scoring rule, UnobservedComponentsModel's
/// serialization round trip, ARIMAX's deterministic terms against statsmodels, and TBATS's smoothing-weight search.
/// </summary>
public class ClassicalTimeSeriesIssue2969Tests
{
    // Box-Jenkins airline passengers, January 1949 - December 1958.
    private static readonly double[] Airline120 =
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

    /// <summary>Deterministic uniform value in [0, 1) for index i.</summary>
    private static double Uniform(int i)
    {
        double v = Math.Sin(i * 12.9898 + 78.233) * 43758.5453;
        return v - Math.Floor(v);
    }

    /// <summary>Deterministic standard normal draw (Box-Muller on two uniforms).</summary>
    private static double Gaussian(int i)
    {
        double a = Math.Max(Uniform(2 * i + 1), 1e-12);
        double b = Uniform(2 * i + 2);
        return Math.Sqrt(-2.0 * Math.Log(a)) * Math.Cos(2.0 * Math.PI * b);
    }

    private static Matrix<double> Column(double[] values)
    {
        var m = new Matrix<double>(values.Length, 1);
        for (int i = 0; i < values.Length; i++) m[i, 0] = values[i];
        return m;
    }

    [Fact(Timeout = 120000)]
    public async Task MatrixProfile_ScoresDoNotDependOnWhetherTheInputIsTheTrainingSeries()
    {
        await Task.Yield();

        // 10 sin(2 pi t / 24) + N(0, 1) with spikes at t = 100, 230, 310 and 399.
        var y = new double[400];
        for (int t = 0; t < y.Length; t++) y[t] = 10 * Math.Sin(2 * Math.PI * t / 24) + Gaussian(t);
        foreach (int spike in new[] { 100, 230, 310, 399 }) y[spike] += 8;

        var detector = new MatrixProfileDetector<double>(subsequenceLength: 24, exclusionZone: 6);
        detector.Fit(Column(y));
        var onTraining = detector.ScoreAnomalies(Column(y));

        // One value off by 1e-9 used to switch to an AB-join without trivial-match exclusion: every point scored 0.
        var nudged = (double[])y.Clone();
        nudged[0] += 1e-9;
        var onNudged = detector.ScoreAnomalies(Column(nudged));
        for (int t = 0; t < y.Length; t++)
        {
            Assert.Equal(onTraining[t], onNudged[t], 6);
        }

        // Expected scores from stumpy 1.14.1 (P = stumpy.stump(y, 24)[:, 0], exclusion zone ceil(24 / 4) = 6 as here):
        // max(0, max of P over the windows containing t) / (2 sqrt(24)) + 0.1 |y_t - mean(y)| / std(y), capped at 1.
        int[] spikes = { 100, 230, 310, 399 };
        double[] stumpyScores = { 0.354169855, 0.123074590, 0.129527557, 0.150714704 };
        for (int s = 0; s < spikes.Length; s++)
        {
            Assert.Equal(stumpyScores[s], onTraining[spikes[s]], 6);
        }

        // A prefix is scored by its own self-join (stumpy.stump(y[:399], 24)): the spikes it contains keep their
        // scores, which stumpy gives as the same three values.
        var prefix = y.Take(399).ToArray();
        var onPrefix = detector.ScoreAnomalies(Column(prefix));
        for (int s = 0; s < 3; s++)
        {
            Assert.Equal(stumpyScores[s], onPrefix[spikes[s]], 6);
            Assert.Equal(onTraining[spikes[s]], onPrefix[spikes[s]], 9);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task UnobservedComponents_ForecastsTheSameAfterASerializationRoundTrip()
    {
        await Task.Yield();
        var logAirline = new Vector<double>(Airline120.Select(x => Math.Log(x)).ToArray());
        var timeIndex = new Matrix<double>(Airline120.Length, 1);
        for (int t = 0; t < Airline120.Length; t++) timeIndex[t, 0] = t;

        var options = new UnobservedComponentsOptions<double, Matrix<double>, Vector<double>> { SeasonalPeriod = 12, IncludeCycle = false };
        var model = new UnobservedComponentsModel<double, Matrix<double>, Vector<double>>(options);
        model.Train(timeIndex, logAirline);
        var expected = model.Forecast(logAirline, 3);

        var copy = new UnobservedComponentsModel<double, Matrix<double>, Vector<double>>(
            new UnobservedComponentsOptions<double, Matrix<double>, Vector<double>> { SeasonalPeriod = 12, IncludeCycle = false });
        copy.Deserialize(model.Serialize());

        // Threw "The fitted state (4 parameters, 0 states) does not describe a structural model" before the fix.
        var restored = copy.Forecast(logAirline, 3);
        for (int h = 0; h < 3; h++)
        {
            Assert.Equal(expected[h], restored[h], 12);
        }
    }

    // y = 1.5 x1 - 0.8 x2 + integrated ARMA(1, 1) noise; 230 rows to fit, 20 to forecast.
    private static (Matrix<double> X, Vector<double> Y) ArimaxData()
    {
        const int n = 250;
        var x = new Matrix<double>(n, 2);
        var y = new Vector<double>(n);
        double previousW = 0.0, previousE = 0.0, noise = 0.0;
        for (int t = 0; t < n; t++)
        {
            x[t, 0] = Math.Sin(t / 7.0) + 0.3 * Gaussian(1000 + t);
            x[t, 1] = Math.Cos(t / 11.0) + 0.3 * Gaussian(2000 + t);
            double e = Gaussian(3000 + t);
            double w = t == 0 ? e : 0.5 * previousW + e + 0.3 * previousE;
            previousW = w;
            previousE = e;
            noise += w;
            y[t] = 1.5 * x[t, 0] - 0.8 * x[t, 1] + noise;
        }

        return (x, y);
    }

    private static Vector<double> ArimaxForecast(AutoRegressiveTrend trend)
    {
        var (x, y) = ArimaxData();
        var model = new ARIMAXModel<double>(new ARIMAXModelOptions<double>
        {
            AROrder = 1, MAOrder = 1, DifferenceOrder = 1, ExogenousVariables = 2, Trend = trend
        });
        model.Train(x.GetSubMatrix(0, 0, 230, 2), y.GetSubVector(0, 230));
        return model.Predict(x.GetSubMatrix(230, 0, 20, 2));
    }

    [Fact(Timeout = 120000)]
    public async Task Arimax_WithDifferencing_FitsNoDriftUnlessTrendAsksForOne()
    {
        await Task.Yield();

        // statsmodels ARIMA(y[:230], exog=X[:230], order=(1, 1, 1)).fit().forecast(20, exog=X[230:])
        double[] noDrift =
        {
            -33.419514, -33.038513, -32.660382, -33.533785, -33.55677, -32.123336, -33.208973, -32.700038,
            -34.195059, -34.089917, -34.646042, -33.938886, -35.069451, -34.558349, -35.25466, -34.913324,
            -35.141704, -35.651187, -35.52988, -36.301872,
        };

        // The same with trend='t' (a constant on the differenced scale: a drift).
        double[] withDrift =
        {
            -33.474074, -33.195963, -32.945446, -33.958977, -34.128266, -32.844199, -34.080816, -33.723713,
            -35.370912, -35.418105, -36.126615, -35.572014, -36.855035, -36.49642, -37.345168, -37.156367,
            -37.537279, -38.199256, -38.230457, -39.154972,
        };

        var auto = ArimaxForecast(AutoRegressiveTrend.Auto);
        var none = ArimaxForecast(AutoRegressiveTrend.None);
        var constant = ArimaxForecast(AutoRegressiveTrend.Constant);
        for (int h = 0; h < 20; h++)
        {
            Assert.True(Math.Abs(noDrift[h] - auto[h]) < 0.01, $"Auto, step {h}: {auto[h]} vs statsmodels {noDrift[h]}.");
            Assert.True(Math.Abs(noDrift[h] - none[h]) < 0.01, $"None, step {h}: {none[h]} vs statsmodels {noDrift[h]}.");
            Assert.True(Math.Abs(withDrift[h] - constant[h]) < 0.01,
                $"Constant, step {h}: {constant[h]} vs statsmodels trend='t' {withDrift[h]}.");
        }
    }

    private static ARIMAXModelOptions<double> ArimaxOptions(AutoRegressiveTrend trend) => new ARIMAXModelOptions<double>
    {
        AROrder = 1, MAOrder = 1, DifferenceOrder = 1, ExogenousVariables = 2, Trend = trend
    };

    /// <summary>Writes what ARIMAX wrote before the state format existed: nothing after the base payload.</summary>
    private sealed class LegacyFormatArimax : ARIMAXModel<double>
    {
        public LegacyFormatArimax(ARIMAXModelOptions<double> options) : base(options) { }

        protected override void SerializeCore(BinaryWriter writer)
        {
        }
    }

    /// <summary>Writes a state format newer than this version knows.</summary>
    private sealed class FutureFormatArimax : ARIMAXModel<double>
    {
        public FutureFormatArimax(ARIMAXModelOptions<double> options) : base(options) { }

        protected override void SerializeCore(BinaryWriter writer)
        {
            writer.Write(StateFormatMarker);
            writer.Write(CurrentStateFormat + 1);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Arimax_LegacyCheckpoint_LoadsWithNoTrendSlope_AndParameterLayoutIsUnchanged()
    {
        await Task.Yield();
        var (x, y) = ArimaxData();
        var trainX = x.GetSubMatrix(0, 0, 230, 2);
        var trainY = y.GetSubVector(0, 230);
        var futureX = x.GetSubMatrix(230, 0, 20, 2);

        // A checkpoint in the format-1 layout (no state-format block), as models saved before Trend was read.
        var legacy = new LegacyFormatArimax(ArimaxOptions(AutoRegressiveTrend.Auto));
        legacy.Train(trainX, trainY);
        var expected = legacy.Predict(futureX);

        var restored = new ARIMAXModel<double>(ArimaxOptions(AutoRegressiveTrend.Auto));
        restored.Deserialize(legacy.Serialize());
        var actual = restored.Predict(futureX);
        for (int h = 0; h < 20; h++) Assert.Equal(expected[h], actual[h], 10);

        // The trend slope is not a parameter, so the flat vector keeps its pre-slope layout and a vector taken from
        // a format-1 model restores positionally, field for field.
        var parameters = legacy.GetParameters();
        var copy = new ARIMAXModel<double>(ArimaxOptions(AutoRegressiveTrend.Auto));
        copy.Deserialize(legacy.Serialize());
        copy.SetParameters(parameters);
        Assert.Equal(parameters.ToArray(), copy.GetParameters().ToArray());

        // A model with a linear trend keeps its slope through a current-format round trip.
        var linear = new ARIMAXModel<double>(ArimaxOptions(AutoRegressiveTrend.ConstantAndLinear));
        linear.Train(trainX, trainY);
        var linearExpected = linear.Predict(futureX);
        var linearRestored = new ARIMAXModel<double>(ArimaxOptions(AutoRegressiveTrend.ConstantAndLinear));
        linearRestored.Deserialize(linear.Serialize());
        var linearActual = linearRestored.Predict(futureX);
        for (int h = 0; h < 20; h++) Assert.Equal(linearExpected[h], linearActual[h], 10);
    }

    [Fact(Timeout = 120000)]
    public async Task Arimax_CheckpointFromANewerStateFormat_FailsWithAVersionedError()
    {
        await Task.Yield();
        var (x, y) = ArimaxData();
        var future = new FutureFormatArimax(ArimaxOptions(AutoRegressiveTrend.Auto));
        future.Train(x.GetSubMatrix(0, 0, 230, 2), y.GetSubVector(0, 230));

        var restored = new ARIMAXModel<double>(ArimaxOptions(AutoRegressiveTrend.Auto));
        var error = Assert.ThrowsAny<Exception>(() => restored.Deserialize(future.Serialize()));
        string messages = error.Message + " " + (error.InnerException?.Message ?? string.Empty);
        Assert.Contains($"state format {ARIMAXModel<double>.CurrentStateFormat + 1}", messages);
    }

    [Fact(Timeout = 300000)]
    public async Task Tbats_SmoothingWeights_ReachTheMinimumOfTheOneStepError()
    {
        await Task.Yield();
        var y = new Vector<double>(Airline120);
        var timeIndex = new Matrix<double>(Airline120.Length, 1);
        for (int t = 0; t < Airline120.Length; t++) timeIndex[t, 0] = t;

        var model = new TBATSModel<double>(new TBATSModelOptions<double>
        {
            SeasonalPeriods = new[] { 12.0 }, ARMAOrder = 0, BoxCoxLambda = 1.0
        });
        model.Train(timeIndex, y);

        // With no ARMA errors, the in-sample predictions are the one-step predictions the weights were chosen by.
        var fitted = model.Predict(timeIndex);
        double sse = 0.0;
        for (int t = 0; t < y.Length; t++) sse += (y[t] - fitted[t]) * (y[t] - fitted[t]);

        // The same objective minimized by scipy L-BFGS-B from five starts: 28158 at weights (0.206, 0, 0.110, -0.076).
        // The single Nelder-Mead start stopped at 29717 (0.991, 0, -0.0026, 0.0069).
        Assert.True(sse < 28158 * 1.005, $"One-step SSE {sse:F1} is above the minimum 28158 of the stated objective.");
    }

    [Fact(Timeout = 60000)]
    public async Task MatrixProfile_SeriesWithoutAnAdmissibleNeighbourForEveryWindow_UsesTheTrainingJoin()
    {
        await Task.Yield();

        // Six values, windows of 4 and an exclusion zone of 1: the middle of the three windows has no other window
        // outside its zone, so a self-join left it at the "no neighbour" sentinel and the max over windows scored
        // points 1-4 as 1. The training join matches every window of the alternating series exactly (distance 0),
        // leaving only the value deviation 0.1 * |y - 0.5| / 0.5 = 0.1.
        var training = Enumerable.Range(0, 40).Select(t => (double)(t % 2)).ToArray();
        var detector = new MatrixProfileDetector<double>(subsequenceLength: 4, exclusionZone: 1);
        detector.Fit(Column(training));
        var scores = detector.ScoreAnomalies(Column(new[] { 0.0, 1, 0, 1, 0, 1 }));
        for (int t = 0; t < 6; t++)
        {
            Assert.True(Math.Abs(scores[t] - 0.1) < 1e-6, $"point {t} scored {scores[t]}.");
        }
    }
}

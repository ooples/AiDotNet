using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// The protocol of issue #2762 on the classic monthly airline-passenger series (Box and Jenkins, series G): train
/// on the first 120 months with X = the time index, then predict months 120 to 143 one row at a time.
/// </summary>
/// <remarks>
/// Reference errors (MAPE over the 24 held-out months) from statsmodels 0.14 on the same split:
/// <c>AutoReg(1, trend='ct')</c> 0.1103, <c>AutoReg(1, trend='ct', seasonal=True, period=12)</c> 0.0695,
/// <c>ARIMA(1,1,1)</c> 0.1884, <c>SARIMAX(1,1,1)(1,1,1,12)</c> 0.1470. Before the fix all three models returned the
/// first training value (112) for every row, a MAPE near 0.75.
/// </remarks>
public class AutoregressiveTrendForecastTests
{
    private const int TrainLength = 120;

    private static readonly double[] Airline =
    {
        112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118, 115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
        145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166, 171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
        196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201, 204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
        242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278, 284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
        315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336, 340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
        360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405, 417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432,
    };

    /// <summary>
    /// An AR file of release 0.236.1 or 0.237.1 holds the mean of the series where later files hold an intercept. It
    /// forecasts by that release's equation, y[t] = mean + phi (y[t-1] - mean), written out here.
    /// </summary>
    [Theory]
    [InlineData(0.95)]
    [InlineData(0.6)]
    [InlineData(-0.4)]
    public void An_ar_file_with_a_series_mean_forecasts_as_the_release_that_saved_it(double phi)
    {
        const double Mean = 270.0;
        var model = (ARModel<double>)Trained("AR");
        void Set(string field, object value) => typeof(ARModel<double>)
            .GetField(field, System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.SetValue(model, value);
        Set("_arCoefficients", new Vector<double>(new[] { phi }));
        Set("_seriesMean", Mean);

        // The entries those releases did not have get a name nothing reads, as if they were absent.
        string text = System.Text.Encoding.GetEncoding(28591).GetString(model.Serialize());
        foreach (string later in new[] { "_intercept", "_trendSlope", "_seasonalEffects", "_timeIndexKnown", "_timeIndexStart", "_timeIndexStep" })
        {
            Assert.Contains("ARModel." + later, text);
            text = text.Replace("ARModel." + later, "ARModel." + later.Replace('_', '-'));
        }

        // Read by a model with another fit, of which nothing may stay
        var loaded = (ARModel<double>)Trained("AR");
        loaded.Deserialize(System.Text.Encoding.GetEncoding(28591).GetBytes(text));
        var copy = new ARModel<double>();
        copy.Deserialize(loaded.Serialize());

        foreach (var saved in new[] { loaded, copy })
        {
            var series = new Vector<double>(Airline.Take(TrainLength).ToArray());
            var next = new Matrix<double>(6, 1);
            for (int h = 0; h < 6; h++) next[h, 0] = TrainLength + h;
            var ownEnd = saved.Predict(next);
            var history = saved.Forecast(series, 6);
            var lastValue = saved.Forecast(new Vector<double>(new[] { 500.0 }), 6);
            double a = Airline[TrainLength - 1], b = 500.0;
            for (int h = 0; h < 6; h++)
            {
                a = Mean + phi * (a - Mean);
                b = Mean + phi * (b - Mean);
                Assert.Equal(a, ownEnd[h], 8);
                Assert.Equal(a, history[h], 8);
                Assert.Equal(b, lastValue[h], 8);
            }
        }

        // Trained again it is an ordinary model (with the options deserialized from the saved file)
        var x = new Matrix<double>(TrainLength, 1);
        for (int i = 0; i < TrainLength; i++) x[i, 0] = i;
        var y = new Vector<double>(Airline.Take(TrainLength).ToArray());
        var fresh = DataChosenAr();
        fresh.Train(x, y);
        copy.Train(x, y);
        Assert.Equal(fresh.Forecast(y, 6).ToArray(), copy.Forecast(y, 6).ToArray());
    }

    public static IEnumerable<object[]> Models() => new[]
    {
        // name, the largest MAPE accepted: at or below the statsmodels reference for the same model family
        new object[] { "AR", 0.0750 },
        new object[] { "ARIMA", 0.1470 },
        new object[] { "SARIMA", 0.1470 },
    };

    private static IFullModel<double, Matrix<double>, Vector<double>> Create(string name) => name switch
    {
        "AR" => DataChosenAr(),
        "ARIMA" => DataChosenArima(),
        _ => new SARIMAModel<double>(new SARIMAOptions<double>
        {
            P = 1, D = 1, Q = 1, SeasonalP = 1, SeasonalD = 1, SeasonalQ = 1, SeasonalPeriod = 12,
        }),
    };

    // The trend and the season are read off the data; the default is a constant alone, as statsmodels' AutoReg has it.
    private static ARModel<double> DataChosenAr() => new(new ARModelOptions<double>
    {
        Trend = AutoRegressiveTrend.Auto, AutoDetectSeasonality = true,
    });

    // One of everything, with the differencing and the season read off the data.
    private static ARIMAModel<double> DataChosenArima() => new(new ARIMAOptions<double>
    {
        P = 1, D = -1, Q = 1, SeasonalP = 1, SeasonalD = -1, SeasonalQ = 1, AutoDetectSeasonality = true,
    });

    private static IFullModel<double, Matrix<double>, Vector<double>> Trained(string name)
    {
        var x = new Matrix<double>(TrainLength, 1);
        var y = new Vector<double>(TrainLength);
        for (int i = 0; i < TrainLength; i++)
        {
            x[i, 0] = i;
            y[i] = Airline[i];
        }

        var model = Create(name);
        model.Train(x, y);
        return model;
    }

    private static double PredictAt(IFullModel<double, Matrix<double>, Vector<double>> model, int time)
    {
        var row = new Matrix<double>(1, 1);
        row[0, 0] = time;
        return model.Predict(row)[0];
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void Model_PredictingHeldOutMonthsOneRowAtATime_FollowsTheTrend(string name, double maxMape)
    {
        var model = Trained(name);

        double mape = 0.0, forecastMean = 0.0, actualMean = 0.0;
        for (int t = TrainLength; t < Airline.Length; t++)
        {
            double prediction = PredictAt(model, t);
            mape += Math.Abs(prediction - Airline[t]) / Airline[t];
            forecastMean += prediction;
            actualMean += Airline[t];
        }

        int count = Airline.Length - TrainLength;
        mape /= count;
        forecastMean /= count;
        actualMean /= count;

        Assert.True(mape <= maxMape, $"{name}: MAPE {mape:F4} is above {maxMape:F4}");
        // The reported symptom: a forecast level far below the series it continues (139 against 449).
        Assert.InRange(forecastMean, 0.85 * actualMean, 1.15 * actualMean);
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void Predict_RowsOneAtATime_MatchRowsTogetherAndForecast(string name, double maxMape)
    {
        Assert.True(maxMape > 0.0);
        var model = Trained(name);
        int count = Airline.Length - TrainLength;

        var together = new Matrix<double>(count, 1);
        for (int i = 0; i < count; i++) together[i, 0] = TrainLength + i;
        var batch = model.Predict(together);

        var history = new Vector<double>(TrainLength);
        for (int i = 0; i < TrainLength; i++) history[i] = Airline[i];
        var forecast = ((TimeSeriesModelBase<double>)model).Forecast(history, count);

        for (int i = 0; i < count; i++)
        {
            double single = PredictAt(model, TrainLength + i);
            Assert.Equal(batch[i], single, 9);
            Assert.Equal(forecast[i], single, 9);
        }
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void Predict_TimeInsideTraining_IsTheOneStepPredictionNotTheObservation(string name, double maxMape)
    {
        Assert.True(maxMape > 0.0);
        var model = Trained(name);

        double error = 0.0;
        int exact = 0;
        for (int t = 36; t < TrainLength; t++)
        {
            double prediction = PredictAt(model, t);
            error += Math.Abs(prediction - Airline[t]) / Airline[t];
            if (prediction == Airline[t]) exact++;
        }

        // A model that hands back its training values scores a perfect, meaningless zero here.
        Assert.True(exact < 5, $"{name}: {exact} in-sample predictions equal the training value exactly");
        Assert.InRange(error / (TrainLength - 36), 1e-4, 0.10);
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void Predict_TimeBeforeTraining_Throws(string name, double maxMape)
    {
        Assert.True(maxMape > 0.0);
        var model = Trained(name);
        var row = new Matrix<double>(1, 1);
        row[0, 0] = -5;

        Assert.Throws<ArgumentException>(() => model.Predict(row));
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void SerializeRoundTrip_KeepsTheForecast(string name, double maxMape)
    {
        Assert.True(maxMape > 0.0);
        var model = Trained(name);
        var restored = Create(name);
        restored.Deserialize(model.Serialize());

        foreach (int t in new[] { 50, TrainLength, TrainLength + 11, Airline.Length - 1 })
        {
            Assert.Equal(PredictAt(model, t), PredictAt(restored, t), 9);
        }
    }

    [Theory]
    [InlineData(120, 0)]
    [InlineData(144, 1)]
    public void Arima_DifferencingLeftToTheModel_IsChosenFromTheData(int length, int expectedD)
    {
        var x = new Matrix<double>(length, 1);
        var y = new Vector<double>(length);
        for (int i = 0; i < length; i++)
        {
            x[i, 0] = i;
            y[i] = Airline[i];
        }

        var model = DataChosenArima();
        model.Train(x, y);
        var info = model.GetModelMetadata().AdditionalInfo;

        // Monthly data with a yearly cycle: period 12 and one seasonal difference. The regular difference follows
        // the KPSS test on the seasonally differenced series at the 5% level (critical value 0.463): statsmodels
        // kpss gives 0.328 for the first 120 months (stationary, no difference) and 0.666 for all 144 (one
        // difference, the order forecast::auto.arima reports for the full series).
        Assert.Equal(12, info["SeasonalPeriod"]);
        Assert.Equal(1, info["SeasonalD"]);
        Assert.Equal(expectedD, info["D"]);
    }

    [Fact]
    public void Arima_AssignedDifferencing_IsUsedAsGiven()
    {
        var x = new Matrix<double>(TrainLength, 1);
        var y = new Vector<double>(TrainLength);
        for (int i = 0; i < TrainLength; i++)
        {
            x[i, 0] = i;
            y[i] = Airline[i];
        }

        var model = new ARIMAModel<double>(new ARIMAOptions<double> { P = 1, D = 0, Q = 1 });
        model.Train(x, y);
        var info = model.GetModelMetadata().AdditionalInfo;

        Assert.Equal(0, info["D"]);
        Assert.Equal(0, info["SeasonalD"]);
        Assert.Equal(0, info["SeasonalPeriod"]);
    }

    [Fact]
    public void Ar_ConstantTrend_RevertsToTheMeanWhileTheDefaultFollowsTheTrend()
    {
        var x = new Matrix<double>(TrainLength, 1);
        var y = new Vector<double>(TrainLength);
        double mean = 0.0;
        for (int i = 0; i < TrainLength; i++)
        {
            x[i, 0] = i;
            y[i] = Airline[i];
            mean += Airline[i] / TrainLength;
        }

        var constant = new ARModel<double>(new ARModelOptions<double> { Trend = AutoRegressiveTrend.Constant, AutoDetectSeasonality = false });
        constant.Train(x, y);
        var automatic = DataChosenAr();
        automatic.Train(x, y);

        // Two years out, a level-only AR(1) has moved from the last value toward the training mean; the data-chosen
        // trend keeps rising with the series.
        double levelOnly = PredictAt(constant, Airline.Length - 1);
        Assert.InRange(levelOnly, mean, Airline[TrainLength - 1]);
        Assert.True(PredictAt(automatic, Airline.Length - 1) > Airline[TrainLength - 1]);
    }

    [Fact]
    public void Ar_RowsWithoutATimeIndex_AreTheTrainingSeriesOrTheStepsAfterIt()
    {
        // With no times to go by, a caller asks either about the series the model trained on (as many rows as
        // training observations) or about what comes next (any other number of rows), the convention every
        // forecaster in the library follows. Rows were first taken in order from the start of training whatever
        // their number, so one row asked for the first training observation, and a model that feeds a forecaster
        // one row per step (TimeSeriesRegression) got that observation's prediction for every step.
        var y = new Vector<double>(TrainLength);
        for (int i = 0; i < TrainLength; i++) y[i] = Airline[i];
        var model = DataChosenAr();
        model.Train(new Matrix<double>(TrainLength, 1), y);
        var forecast = model.Forecast(y, 3);

        var ahead = model.Predict(new Matrix<double>(3, 1));
        var one = model.Predict(new Matrix<double>(1, 1));
        var inSample = model.Predict(new Matrix<double>(TrainLength, 1));

        Assert.Equal(3, ahead.Length);
        for (int i = 0; i < 3; i++) Assert.Equal(forecast[i], ahead[i], 9);
        Assert.Equal(forecast[0], one[0], 9);

        // The training rows get one-step predictions that follow the series, not the forecast.
        Assert.Equal(TrainLength, inSample.Length);
        Assert.True(Math.Abs(inSample[TrainLength - 1] - Airline[TrainLength - 1]) < Math.Abs(forecast[2] - Airline[TrainLength - 1]) + 60.0);
        Assert.NotEqual(forecast[0], inSample[0], 6);
    }

    private static (Matrix<double> X, Vector<double> Y) Indexed(double[] values, double start = 0.0, double step = 1.0)
    {
        var x = new Matrix<double>(values.Length, 1);
        var y = new Vector<double>(values.Length);
        for (int i = 0; i < values.Length; i++)
        {
            x[i, 0] = start + step * i;
            y[i] = values[i];
        }

        return (x, y);
    }

    private static double[] Ramp(int length, double scale)
    {
        var values = new double[length];
        for (int i = 0; i < length; i++) values[i] = scale * i;
        return values;
    }

    [Theory]
    [InlineData(1.0)]
    [InlineData(1e-8)]
    [InlineData(1e8)]
    public void Arima_ChosenDifferencing_DoesNotDependOnTheUnits(double scale)
    {
        var (x, y) = Indexed(Ramp(100, scale));
        var model = DataChosenArima();
        model.Train(x, y);

        // A ramp is not level-stationary in any unit of measurement.
        Assert.Equal(1, model.GetModelMetadata().AdditionalInfo["D"]);
    }

    [Fact]
    public void Predict_TrainingIndexWithANonFiniteValue_FallsBackToRowOrder()
    {
        var (x, y) = Indexed(Airline.Take(TrainLength).ToArray());
        x[2, 0] = double.NaN;
        var model = DataChosenArima();
        model.Train(x, y);

        // The column is not a usable time index, so the rows are taken in order and the training matrix itself
        // can be predicted (GARCH does exactly this with its mean model).
        var predictions = model.Predict(x);
        Assert.Equal(TrainLength, predictions.Length);
        Assert.All(predictions.ToArray(), value => Assert.False(double.IsNaN(value)));
    }

    [Fact]
    public void Predict_TimeHalfAStepBeforeTraining_ThrowsRatherThanRoundingToTheStart()
    {
        var (x, y) = Indexed(Airline.Take(TrainLength).ToArray(), start: 10.0, step: 2.0);
        var model = DataChosenArima();
        model.Train(x, y);
        var row = new Matrix<double>(1, 1);
        row[0, 0] = 9.5;

        Assert.Throws<ArgumentException>(() => model.Predict(row));
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void Predict_TimeFarPastTraining_IsRefusedBeforeAnyWork(string name, double maxMape)
    {
        Assert.True(maxMape > 0.0);
        var model = Trained(name);
        var row = new Matrix<double>(1, 1);
        row[0, 0] = 500_000_000;

        Assert.Throws<ArgumentException>(() => model.Predict(row));
    }

    [Fact]
    public void Arima_AnomalyScores_OnTheTrainingTrend_AreZero()
    {
        var (x, y) = Indexed(Ramp(60, 10.0));
        var model = new ARIMAModel<double>(new ARIMAOptions<double>
        {
            P = 1, D = 1, Q = 0, SeasonalD = 0, LagOrder = 1, Trend = AutoRegressiveTrend.ConstantAndLinear,
            AutoDetectSeasonality = false, EnableAnomalyDetection = true,
        });
        model.Train(x, y);

        // Every step of the series is the same 10; a point the model has no prediction for is not an anomaly.
        var scores = model.ComputeAnomalyScores(y);
        Assert.Equal(y.Length, scores.Length);
        Assert.All(scores.ToArray(), score => Assert.True(Math.Abs(score) < 1e-6, $"score {score}"));
        Assert.Empty(model.DetectAnomaliesDetailed(y));
    }

    [Fact]
    public void Arima_ExplosiveSeries_ForecastStaysBounded()
    {
        var (x, y) = Indexed(new double[] { 1, 100, 10000 });
        var model = new ARIMAModel<double>(new ARIMAOptions<double>
        {
            P = 1, D = 0, Q = 0, SeasonalD = 0, LagOrder = 1, Trend = AutoRegressiveTrend.None,
        });
        model.Train(x, y);

        // Least squares puts the AR coefficient near 100. A fit that cannot be made stationary must not be
        // returned as it is: the forecast may not grow past the data it started from.
        var forecast = model.Forecast(y, 20);
        Assert.All(forecast.ToArray(), value => Assert.InRange(Math.Abs(value), 0.0, 10000.0));
    }

    [Fact]
    public void Sarima_HistoryExactlyAsLongAsTheDifferencing_Forecasts()
    {
        var (x, y) = Indexed(Airline.Take(TrainLength).ToArray());
        var model = new SARIMAModel<double>(new SARIMAOptions<double>
        {
            P = 0, D = 1, Q = 0, SeasonalP = 0, SeasonalD = 1, SeasonalQ = 0, SeasonalPeriod = 12,
        });
        model.Train(x, y);

        var history = new Vector<double>(13);
        for (int i = 0; i < 13; i++) history[i] = Airline[i];

        var forecast = model.Forecast(history, 1);
        Assert.False(double.IsNaN(forecast[0]));
    }

    // A level of 20 that steps up by 6 from time 60 on, with small deterministic wobble.
    private static double[] SteppedSeries(int length)
    {
        var series = new double[length];
        for (int t = 0; t < length; t++)
        {
            series[t] = 20.0 + (t >= 60 ? 6.0 : 0.0) + 0.3 * Math.Sin(t * 1.7) + 0.2 * Math.Cos(t * 0.9);
        }

        return series;
    }

    [Fact]
    public void InterventionAnalysis_RecoversTheStepAndForecastsFromTheNewLevel()
    {
        var (x, y) = Indexed(SteppedSeries(100));
        var model = new InterventionAnalysisModel<double>(new InterventionAnalysisOptions<double, Matrix<double>, Vector<double>>
        {
            Interventions = { new AiDotNet.Models.InterventionInfo { StartIndex = 60, Duration = 0 } },
        });
        model.Train(x, y);

        double effect = model.GetInterventionEffects().Values.Single();
        Assert.InRange(effect, 5.5, 6.5);

        // The forecast stays at the level after the step, not at the average of the two levels.
        var forecast = model.Forecast(y, 10);
        Assert.All(forecast.ToArray(), value => Assert.InRange(value, 25.0, 27.0));

        // A row asking for a time past training gets that time's forecast, not a training value.
        var ahead = new Matrix<double>(1, 1);
        ahead[0, 0] = 105;
        Assert.InRange(model.Predict(ahead)[0], 25.0, 27.0);
    }

    [Fact]
    public void TransferFunction_FollowsItsInputPastTheEndOfTraining()
    {
        // The output is 5 + 2 x[t] + x[t - 1] for an input that is not a time index, so the rows are taken in
        // order from the start of training and the rows past the training length are the ones to forecast.
        const int train = 100, total = 110;
        var input = new double[total];
        var output = new double[total];
        for (int t = 0; t < total; t++) input[t] = Math.Sin(t * 0.37) + 0.5 * Math.Cos(t * 1.3) + (t % 7 == 0 ? 1.0 : 0.0);
        for (int t = 0; t < total; t++) output[t] = 5.0 + 2.0 * input[t] + input[Math.Max(t - 1, 0)];

        var x = new Matrix<double>(train, 1);
        var y = new Vector<double>(train);
        for (int t = 0; t < train; t++)
        {
            x[t, 0] = input[t];
            y[t] = output[t];
        }

        var model = new TransferFunctionModel<double>(new TransferFunctionOptions<double, Matrix<double>, Vector<double>>
        {
            InputLagOrder = 2, OutputLagOrder = 0,
        });
        model.Train(x, y);

        var all = new Matrix<double>(total, 1);
        for (int t = 0; t < total; t++) all[t, 0] = input[t];
        var predicted = model.Predict(all);
        for (int t = train; t < total; t++) Assert.Equal(output[t], predicted[t], 6);

        // The input is not a time index, so a history of the output alone cannot say what the input will be.
        Assert.Throws<InvalidOperationException>(() => model.Forecast(y, 5));
    }

    [Fact]
    public void Tbats_ContinuesATrendWithTwoSeasonalPeriods()
    {
        // A line with a 12-step and a 30-step cycle: the forecast has to carry all three past the end.
        const int train = 240, horizon = 24;
        static double At(int t) => 10.0 + 0.3 * t + 4.0 * Math.Sin(2.0 * Math.PI * t / 12.0) + 2.0 * Math.Cos(2.0 * Math.PI * t / 30.0);
        var x = new Matrix<double>(train, 1);
        var y = new Vector<double>(train);
        for (int t = 0; t < train; t++)
        {
            x[t, 0] = t;
            y[t] = At(t);
        }

        var model = new TBATSModel<double>(new TBATSModelOptions<double> { SeasonalPeriods = new[] { 12, 30 } });
        model.Train(x, y);
        var forecast = model.Forecast(y, horizon);
        for (int h = 0; h < horizon; h++) Assert.InRange(forecast[h], At(train + h) - 0.5, At(train + h) + 0.5);

        // Predict answers for the times it is asked about, and agrees with the forecast past the end.
        var future = new Matrix<double>(horizon, 1);
        for (int h = 0; h < horizon; h++) future[h, 0] = train + h;
        var predicted = model.Predict(future);
        for (int h = 0; h < horizon; h++) Assert.Equal(forecast[h], predicted[h], 8);
    }

    [Fact]
    public void NeuralNetworkArima_NetworkLearnsWhatTheLinearPartLeaves()
    {
        // The logistic map: each value is a parabola of the one before it, which no AR coefficient describes
        // (the lag-one correlation is close to zero). The network sees what the linear part leaves.
        const int n = 400;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        double value = 0.3;
        for (int t = 0; t < n; t++)
        {
            x[t, 0] = t;
            y[t] = value;
            value = 3.9 * value * (1.0 - value);
        }

        double Error(int epochs, out NeuralNetworkARIMAModel<double> trained)
        {
            trained = new NeuralNetworkARIMAModel<double>(new NeuralNetworkARIMAOptions<double>
            {
                TrainingEpochs = epochs, Trend = AutoRegressiveTrend.Constant,
            });
            trained.Train(x, y);
            var predicted = trained.Predict(x);
            double total = 0.0;
            for (int t = 10; t < n; t++) total += (predicted[t] - y[t]) * (predicted[t] - y[t]);
            return Math.Sqrt(total / (n - 10));
        }

        double linearOnly = Error(0, out _);
        double hybrid = Error(400, out var model);
        Assert.True(hybrid < 0.8 * linearOnly, $"hybrid one-step error {hybrid} against the linear part's {linearOnly}");

        // A copy carries the trained network with it.
        var copy = model.Clone();
        var original = model.Predict(x);
        var copied = copy.Predict(x);
        for (int t = 0; t < n; t++) Assert.Equal(original[t], copied[t]);
    }

    [Fact]
    public void BayesianStructural_ForecastsTrendSeasonAndRegressor()
    {
        // A line, a four-step season and twice a regressor that is not a function of time. The rows carry the
        // time index and the regressor, and the rows past the training length are the ones to forecast.
        const int train = 120, total = 132;
        double[] season = { 1.5, -0.5, -2.0, 1.0 };
        static double Regressor(int t) => Math.Sin(t * 0.83) + (t % 5 == 0 ? 1.0 : 0.0);
        double At(int t) => 3.0 + 0.2 * t + season[t % 4] + 2.0 * Regressor(t);

        var x = new Matrix<double>(train, 2);
        var y = new Vector<double>(train);
        for (int t = 0; t < train; t++)
        {
            x[t, 0] = t;
            x[t, 1] = Regressor(t);
            y[t] = At(t);
        }

        var model = new BayesianStructuralTimeSeriesModel<double>(new BayesianStructuralTimeSeriesOptions<double>
        {
            SeasonalPeriods = new List<int> { 4 }, IncludeRegression = true, RidgeParameter = 0.0,
        });
        model.Train(x, y);

        var future = new Matrix<double>(total - train, 2);
        for (int t = train; t < total; t++)
        {
            future[t - train, 0] = t;
            future[t - train, 1] = Regressor(t);
        }

        var predicted = model.Predict(future);
        for (int t = train; t < total; t++) Assert.InRange(predicted[t - train], At(t) - 0.2, At(t) + 0.2);

        // Forecasting from the history takes the regressors of the future times, and agrees with Predict.
        var regressors = new Matrix<double>(total - train, 1);
        for (int t = train; t < total; t++) regressors[t - train, 0] = Regressor(t);
        var forecast = model.Forecast(y, total - train, regressors);
        for (int h = 0; h < total - train; h++) Assert.Equal(predicted[h], forecast[h], 8);

        // A history of the series alone does not say what the regressor will be.
        Assert.Throws<ArgumentException>(() => model.Forecast(y, 3));
    }

    [Fact]
    public void Varma_MovingAveragePartExplainsWhatTheAutoregressionCannot()
    {
        // y[t] = 0.6 y[t-1] + e[t] + 0.5 e[t-1] with unit-variance errors: an autoregression of order one leaves
        // part of e[t-1] in its error, and the moving-average term takes it out.
        const int n = 1500;
        var random = RandomHelper.CreateSeededRandom(11);
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        var errors = new double[n];
        double previous = 0.0, previousError = 0.0, squares = 0.0;
        for (int t = 0; t < n; t++)
        {
            double error = Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
            double value = 0.6 * previous + error + 0.5 * previousError;
            x[t, 0] = t;
            y[t] = value;
            errors[t] = error;
            squares += error * error;
            previous = value;
            previousError = error;
        }

        double OneStepError(IFullModel<double, Matrix<double>, Vector<double>> model)
        {
            model.Train(x, y);
            var predicted = model.Predict(x);
            double total = 0.0;
            for (int t = 10; t < n; t++) total += (predicted[t] - y[t]) * (predicted[t] - y[t]);
            return Math.Sqrt(total / (n - 10));
        }

        double noise = Math.Sqrt(squares / n);
        double autoregression = OneStepError(new VectorAutoRegressionModel<double>(new VARModelOptions<double> { Lag = 1, OutputDimension = 1 }));
        double withMovingAverage = OneStepError(new VARMAModel<double>(new VARMAModelOptions<double> { Lag = 1, MaLag = 1, OutputDimension = 1 }));
        Assert.True(withMovingAverage < autoregression - 0.02, $"VARMA one-step error {withMovingAverage} against VAR's {autoregression}");
        Assert.InRange(withMovingAverage, 0.97 * noise, 1.03 * noise);
    }

    [Fact]
    public void Var_ForecastsEverySeriesFromAHistoryOfAll()
    {
        // Two series that drive each other with no noise: the forecast from any history is the recursion itself.
        const int n = 60;
        var observations = new Matrix<double>(n, 2);
        double a = 1.0, b = -0.5;
        for (int t = 0; t < n; t++)
        {
            observations[t, 0] = a;
            observations[t, 1] = b;
            (a, b) = (0.2 + 0.5 * a + 0.3 * b, -0.1 + 0.2 * a - 0.4 * b);
        }

        var model = new VectorAutoRegressionModel<double>(new VARModelOptions<double> { Lag = 1, OutputDimension = 2 });
        model.Train(observations, new Vector<double>(n));
        var forecast = model.Forecast(observations, 3);
        for (int h = 0; h < 3; h++)
        {
            Assert.Equal(a, forecast[h, 0], 6);
            Assert.Equal(b, forecast[h, 1], 6);
            (a, b) = (0.2 + 0.5 * a + 0.3 * b, -0.1 + 0.2 * a - 0.4 * b);
        }

        // One history is not an observation of two series.
        Assert.Throws<NotSupportedException>(() => ((TimeSeriesModelBase<double>)model).Forecast(new Vector<double>(n), 3));
    }
}

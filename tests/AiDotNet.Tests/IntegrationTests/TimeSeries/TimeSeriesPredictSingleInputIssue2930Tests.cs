using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// Issue #2930. <c>PredictSingle</c> keeps each model's documented input layout, but an input of another layout is
/// now rejected with an <see cref="ArgumentException"/> instead of answering a different question. On
/// y_t = 100 + 0.5 t + 5 sin(2 pi t / 12), t = 0..119 with X = the time index, <c>PredictSingle(history)</c> returned
/// -116.509 (ARIMA, GARCH), -68.806 (SARIMA) and 154.330 (ARMA, state-space, ...: the history's first value read as
/// a time) where <c>Forecast(history, 1)</c> gives 160. VAR / VARMA <c>PredictSingle</c> takes the lagged values of every variable followed by the index of
/// the variable to predict. Given a history of values instead, it read the last value as the index and reported
/// "Variable index 157 is out of range [0, 0]". The layout is now checked first, with a message that says what the
/// input must hold, and a non-integer index is rejected rather than rounded.
/// </summary>
public class TimeSeriesPredictSingleInputIssue2930Tests
{
    private static VectorAutoRegressionModel<double> TrainedVar(int outputDimension)
    {
        int n = 120;
        var x = new Matrix<double>(n, outputDimension);
        var y = new Vector<double>(n);
        double a = 1.0, b = -1.0;
        for (int t = 0; t < n; t++)
        {
            // A stable VAR(1) driven by a deterministic, non-periodic shock so the regressors are not collinear.
            x[t, 0] = a;
            if (outputDimension > 1) x[t, 1] = b;
            y[t] = a;
            double shockA = Math.Sin(1.7 * t) + 0.5 * Math.Cos(0.31 * t * t);
            double shockB = Math.Cos(2.3 * t) - 0.5 * Math.Sin(0.17 * t * t);
            (a, b) = (0.2 + 0.5 * a + 0.3 * b + shockA, -0.1 + 0.2 * a - 0.4 * b + shockB);
        }

        var model = new VectorAutoRegressionModel<double>(new VARModelOptions<double> { Lag = 1, OutputDimension = outputDimension });
        model.Train(x, y);
        return model;
    }

    [Fact]
    [Trait("category", "integration")]
    public void PredictSingle_GivenAHistory_SaysWhatTheInputMustHold()
    {
        var model = TrainedVar(1);
        var history = new Vector<double>(120);
        for (int t = 0; t < history.Length; t++) history[t] = 100 + 0.5 * t;

        var error = Assert.Throws<ArgumentException>(() => model.PredictSingle(history));
        Assert.Contains("expected length (2)", error.Message);
        Assert.DoesNotContain("Variable index", error.Message);
    }

    [Fact]
    [Trait("category", "integration")]
    public void PredictSingle_NonIntegerIndex_IsRejected()
    {
        var model = TrainedVar(2);
        Assert.Throws<ArgumentException>(() => model.PredictSingle(new Vector<double>(new[] { 101.0, 102.0, 0.6 })));
        Assert.Throws<ArgumentException>(() => model.PredictSingle(new Vector<double>(new[] { 101.0, 102.0, 2.0 })));

        double viaIndex = model.PredictSingle(new Vector<double>(new[] { 101.0, 102.0, 1.0 }));
        Assert.False(double.IsNaN(viaIndex));
    }

    private static (Matrix<double> X, Vector<double> Y) IssueSeries()
    {
        var x = new Matrix<double>(120, 1);
        var y = new Vector<double>(120);
        for (int t = 0; t < 120; t++)
        {
            x[t, 0] = t;
            y[t] = 100 + 0.5 * t + 5 * Math.Sin(2 * Math.PI * t / 12.0);
        }

        return (x, y);
    }

    public static TheoryData<string> RowModels => new() { "ARMA", "StateSpace", "ExponentialSmoothing" };

    private static TimeSeriesModelBase<double> CreateRowModel(string name) => name switch
    {
        "ARMA" => new ARMAModel<double>(),
        "StateSpace" => new StateSpaceModel<double>(),
        "ExponentialSmoothing" => new ExponentialSmoothingModel<double>(),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    [Theory]
    [MemberData(nameof(RowModels))]
    [Trait("category", "integration")]
    public void FeatureRowModels_RejectAHistory_AndAnswerOneRowAsPredictDoes(string name)
    {
        var (x, y) = IssueSeries();
        var model = CreateRowModel(name);
        model.Train(x, y);

        // A history was read as a row whose first value (100) is the time: 154.33, the fit at t = 100.
        var error = Assert.Throws<ArgumentException>(() => model.PredictSingle(y));
        Assert.Contains("feature columns", error.Message);

        // One row of the time index is the documented input, and is Predict's answer for that row.
        var row = new Vector<double>(new[] { 120.0 });
        Assert.Equal(model.Predict(new Matrix<double>(new[,] { { 120.0 } }))[0], model.PredictSingle(row), 9);
    }

    [Fact]
    [Trait("category", "integration")]
    public void Arima_RejectsAHistory_ReadAsNewestFirstLags()
    {
        var (x, y) = IssueSeries();
        var model = new ARIMAModel<double>(new ARIMAOptions<double>
        {
            P = 1, D = -1, Q = 1, SeasonalP = 1, SeasonalD = -1, SeasonalQ = 1, AutoDetectSeasonality = true,
        });
        model.Train(x, y);

        // Was -116.509 against Forecast's 160.000.
        Assert.Throws<ArgumentException>(() => model.PredictSingle(y));
        Assert.Equal(160.0, model.Forecast(y, 1)[0], 1);

        // Exercise a mean that actually takes lags. The default constant mean ignores their values.
        var garch = new GARCHModel<double>(new GARCHModelOptions<double>
        {
            ARCHOrder = 1, GARCHOrder = 1, MeanModel = new ARIMAModel<double>(new ARIMAOptions<double> { P = 1 })
        });
        garch.Train(x, y);
        Assert.Throws<ArgumentException>(() => garch.PredictSingle(y));
    }

    [Fact]
    public void Garch_ConstantMean_RequiresANonNullVector()
    {
        var (x, y) = IssueSeries();
        var model = new GARCHModel<double>();
        model.Train(x, y);
        Assert.Throws<ArgumentNullException>(() => model.PredictSingle(null!));
        Assert.Equal(model.PredictSingle(new Vector<double>(0)), model.PredictSingle(y));
    }

    [Fact]
    [Trait("category", "integration")]
    public void Sarima_RejectsAHistory_LongerThanLagsAndErrors()
    {
        var (x, y) = IssueSeries();
        var model = new SARIMAModel<double>(new SARIMAOptions<double>
        {
            P = 1, D = 1, Q = 1, SeasonalP = 1, SeasonalQ = 1, SeasonalPeriod = 12,
        });
        model.Train(x, y);

        // Was -68.806 against Forecast's 160.000.
        var error = Assert.Throws<ArgumentException>(() => model.PredictSingle(y));
        Assert.Contains("too long", error.Message);
    }

    [Fact]
    [Trait("category", "integration")]
    public void Arima_WithoutArLags_RejectsANonEmptyInput()
    {
        var (x, y) = IssueSeries();
        var model = new ARIMAModel<double>(new ARIMAOptions<double> { P = 0, SeasonalP = 0, Q = 1 });
        model.Train(x, y);

        // A pure MA fit used to take any history and return its constant.
        Assert.Throws<ArgumentException>(() => model.PredictSingle(y));
        Assert.False(double.IsNaN(model.PredictSingle(new Vector<double>(0))));
    }

    [Fact]
    [Trait("category", "integration")]
    public void HistoryPredict_GoesThroughForecast_ForModelsWhosePredictSingleTakesNoHistory()
    {
        var (x, y) = IssueSeries();
        Vector<double> history = y.GetSubVector(100, 20);

        var sarima = new SARIMAModel<double>(new SARIMAOptions<double>
        {
            P = 1, D = 0, Q = 0, SeasonalP = 0, SeasonalD = 0, SeasonalQ = 0, AutoDetectSeasonality = false,
        });
        sarima.Train(x, y);
        // PredictSingle rejects a 20-value history; Predict(history, 1) is the history forecast.
        Assert.Throws<ArgumentException>(() => sarima.PredictSingle(history));
        Assert.Equal(sarima.Forecast(history, 1)[0], sarima.Predict(history, 1)[0], 9);

        var tbats = new TBATSModel<double>();
        tbats.Train(x, y);
        Assert.Throws<ArgumentException>(() => tbats.PredictSingle(y));
        Vector<double> viaPredict = tbats.Predict(y, 3);
        Vector<double> viaForecast = tbats.Forecast(y, 3);
        for (int h = 0; h < 3; h++) Assert.Equal(viaForecast[h], viaPredict[h], 9);
    }

    [Theory]
    [InlineData("DLinear")]
    [InlineData("NLinear")]
    [Trait("category", "integration")]
    public void WindowPredict_IsGuarded_LikePredictSingle(string name)
    {
        var x = new Matrix<double>(60, 1);
        var y = new Vector<double>(60);
        for (int t = 0; t < 60; t++)
        {
            x[t, 0] = t;
            y[t] = 10.0;
        }

        TimeSeriesModelBase<double> model = name == "DLinear"
            ? new DLinearModel<double>(new DLinearOptions<double>
            {
                LookbackWindow = 8, Epochs = 5, Seed = 1, Trend = AiDotNet.Enums.AutoRegressiveTrend.None, MaxPredictionAbsValue = 1,
            })
            : new NLinearModel<double>(new NLinearOptions<double>
            {
                LookbackWindow = 8, Epochs = 5, Seed = 1, Trend = AiDotNet.Enums.AutoRegressiveTrend.None, MaxPredictionAbsValue = 1,
            });
        model.Train(x, y);

        Vector<double> window = y.GetSubVector(52, 8);
        // Both paths apply the configured guard (|prediction| <= 1) the same way.
        Assert.Equal(model.Forecast(window, 1)[0], model.PredictSingle(window), 9);
        Assert.Equal(model.Predict(window, 1)[0], model.PredictSingle(window), 9);
        Assert.InRange(model.PredictSingle(window), -1.0, 1.0);
    }
}

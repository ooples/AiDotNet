using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// What the state-space models predict for the training times, and which training rows count in the builder's score.
/// </summary>
public class TimeSeriesTrainingScoreTests
{
    private static double Normal(Random random)
        => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());

    // A level near 500 that wanders, with a pattern of four periods.
    private static Vector<double> Series(int count)
    {
        var random = new Random(11);
        var y = new Vector<double>(count);
        double level = 500.0;
        for (int t = 0; t < count; t++)
        {
            level += 0.5 * Normal(random);
            y[t] = level + new[] { 4.0, -1.0, -5.0, 2.0 }[t % 4] + Normal(random);
        }

        return y;
    }

    private static Matrix<double> Times(int count, int first = 0)
    {
        var x = new Matrix<double>(count, 1);
        for (int t = 0; t < count; t++) x[t, 0] = first + t;
        return x;
    }

    private static UnobservedComponentsModel<double, Matrix<double>, Vector<double>> Components(bool smooth = false)
        => new(new UnobservedComponentsOptions<double, Matrix<double>, Vector<double>> { SeasonalPeriod = 4, SmoothTrainingPredictions = smooth });

    [Fact]
    public void Unobserved_components_predicts_a_training_time_from_the_values_before_it()
    {
        const int n = 60;
        Vector<double> y = Series(n);
        var model = Components();
        model.Train(Times(n), y);

        double[] predictions = model.Predict(Times(n)).ToArray();

        // Level, slope and three seasonal states are unknown at first.
        Assert.Equal(5, model.StartUpRows);
        for (int t = 5; t < n; t++) Assert.Equal(model.Forecast(1, t - 1)[0], predictions[t], 6);
        Assert.Equal(model.Forecast(y, 3).ToArray(), model.Predict(Times(3, n)).ToArray());
    }

    [Fact]
    public void Unobserved_components_gives_the_smoothed_values_when_asked()
    {
        const int n = 60;
        var model = Components(smooth: true);
        model.Train(Times(n), Series(n));

        Dictionary<string, Vector<double>> parts = model.GetComponents();
        double[] predictions = model.Predict(Times(n)).ToArray();

        Assert.Equal(0, model.StartUpRows);
        for (int t = 0; t < n; t++) Assert.Equal(parts["Trend"][t] + parts["Seasonal"][t] + parts["Cycle"][t], predictions[t], 9);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Unobserved_components_keeps_its_predictions_when_saved_and_cloned(bool smooth)
    {
        const int n = 60;
        var model = Components(smooth);
        model.Train(Times(n), Series(n));
        double[] expected = model.Predict(Times(n + 6)).ToArray();

        var loaded = new UnobservedComponentsModel<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(model.Serialize());
        var clone = Assert.IsType<UnobservedComponentsModel<double, Matrix<double>, Vector<double>>>(model.DeepCopy());

        foreach (var copy in new[] { loaded, clone })
        {
            Assert.Equal(expected, copy.Predict(Times(n + 6)).ToArray());
            Assert.Equal(model.StartUpRows, copy.StartUpRows);
        }
    }

    [Fact]
    public void Unobserved_components_steps_over_missing_values()
    {
        const int n = 80;
        Vector<double> whole = Series(n), y = whole.Clone();
        y[0] = y[33] = y[34] = double.NaN;
        var model = Components();
        model.Train(Times(n), y);

        double[] predictions = model.Predict(Times(n + 4)).ToArray();

        for (int t = model.StartUpRows + 4; t < n; t++) Assert.InRange(predictions[t], whole[t] - 8.0, whole[t] + 8.0);
        Assert.All(model.GetComponents()["Trend"].ToArray(), value => Assert.InRange(value, 480.0, 520.0));
        Assert.All(predictions, value => Assert.False(double.IsNaN(value)));
        var gone = new Vector<double>(Enumerable.Repeat(double.NaN, n).ToArray());
        Assert.Throws<ArgumentException>(() => Components().Train(Times(n), gone));
    }

    [Fact]
    public void State_space_predicts_a_training_time_from_the_values_before_it_unless_smoothing_is_asked()
    {
        const int n = 60;
        Vector<double> y = Series(n);
        var model = new StateSpaceModel<double>(new StateSpaceModelOptions<double> { Trend = AiDotNet.Enums.AutoRegressiveTrend.Constant });
        model.Train(Times(n), y);

        double[] predictions = model.Predict(Times(n)).ToArray();
        for (int t = 1; t < n; t++) Assert.Equal(model.Forecast(y.GetSubVector(0, t), 1)[0], predictions[t], 6);

        var smooth = new StateSpaceModel<double>(new StateSpaceModelOptions<double>
        {
            Trend = AiDotNet.Enums.AutoRegressiveTrend.Constant, SmoothTrainingPredictions = true,
        });
        smooth.Train(Times(n), y);
        double Error(double[] values) => values.Select((value, t) => Math.Pow(value - y[t], 2)).Average();
        Assert.True(Error(smooth.Predict(Times(n)).ToArray()) < Error(predictions));
        Assert.Equal(model.Predict(Times(5, n)).ToArray(), smooth.Predict(Times(5, n)).ToArray());
    }

    [Theory]
    [InlineData(2)]
    [InlineData(1)]
    public void State_space_forecasts_the_target_and_not_the_first_input(int observationSize)
    {
        const int n = 80;
        var random = new Random(3);
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        double state = 0.0;
        for (int t = 0; t < n; t++)
        {
            state = 0.8 * state + Normal(random);
            x[t, 0] = 100.0 + state;
            y[t] = 5.0 + 0.5 * state;
        }

        var model = new StateSpaceModel<double>(new StateSpaceModelOptions<double>
        {
            StateSize = observationSize, ObservationSize = observationSize, MaxIterations = 200,
        });
        model.Train(x, y);

        // The inputs are near 100 and the target near 5.
        double[] fitted = model.Predict(x).ToArray();
        for (int t = 5; t < n; t++) Assert.InRange(fitted[t], 0.0, 15.0);
    }

    [Fact]
    public void State_space_refuses_a_target_it_would_ignore_and_missing_values()
    {
        const int n = 40;
        Vector<double> y = Series(n);
        var x = new Matrix<double>(n, 2);
        for (int t = 0; t < n; t++) (x[t, 0], x[t, 1]) = (0.1 * t, Math.Sin(t));
        var options = new StateSpaceModelOptions<double> { StateSize = 2, ObservationSize = 2, MaxIterations = 5 };

        Assert.Contains("ObservationSize to 3", Assert.Throws<ArgumentException>(() => new StateSpaceModel<double>(options).Train(x, y)).Message);
        new StateSpaceModel<double>(options).Train(x, x.GetColumn(1));
        y[7] = double.NaN;
        Assert.Contains("index 7", Assert.Throws<ArgumentException>(() => new StateSpaceModel<double>().Train(Times(n), y)).Message);
        Assert.Throws<InvalidOperationException>(() => new StateSpaceModel<double>().Predict(Times(3)));
    }

    public static IEnumerable<object[]> ModelsWithAStartUp() => new[]
    {
        new object[] { "ARIMA", 1 }, new object[] { "SARIMA", 5 }, new object[] { "dynamic regression", 1 }, new object[] { "components", 5 },
    };

    private static TimeSeriesModelBase<double> Create(string name) => name switch
    {
        "ARIMA" => new ARIMAModel<double>(new ARIMAOptions<double> { P = 1, D = 1 }),
        "SARIMA" => new SARIMAModel<double>(new SARIMAOptions<double> { P = 1, D = 1, SeasonalD = 1, SeasonalPeriod = 4 }),
        "dynamic regression" => new DynamicRegressionWithARIMAErrors<double>(
            new DynamicRegressionWithARIMAErrorsOptions<double> { DifferenceOrder = 1 }),
        _ => Components(),
    };

    [Theory]
    [MemberData(nameof(ModelsWithAStartUp))]
    public async Task The_training_score_leaves_out_the_rows_before_the_level_is_known(string name, int startUp)
    {
        const int n = 120;
        var x = new Matrix<double>(n, 1);
        for (int t = 0; t < n; t++) x[t, 0] = name == "dynamic regression" ? Math.Sin(0.7 * t) : t;
        TimeSeriesModelBase<double> model = Create(name);

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, Series(n)))
            .ConfigureModel(model)
            .BuildAsync();

        var training = result.OptimizationResult.TrainingResult;
        double[] actual = Assert.IsType<Vector<double>>(training.Y).ToArray();
        double[] predicted = Assert.IsType<Vector<double>>(training.Predictions).ToArray();
        Assert.Equal(startUp, model.StartUpRows);
        // The result keeps every row; only the score skips the first ones, whose errors are the size of the level.
        Assert.Equal(actual.Length, predicted.Length);
        double expected = actual.Zip(predicted, (a, p) => (a - p) * (a - p)).Skip(startUp).Average();
        Assert.Equal(expected, training.ErrorStats.MSE, 9);
        Assert.InRange(training.ErrorStats.MSE, 0.0, 100.0);
    }

    [Fact]
    public void A_series_too_short_for_the_error_model_says_so()
    {
        var x = new Matrix<double>(new double[,] { { 1 }, { 3 }, { 2 }, { 5 } });
        var model = new DynamicRegressionWithARIMAErrors<double>();
        model.Train(x, new Vector<double>(new[] { 1.0, 3.5, 2.0, 5.0 }));

        Dictionary<string, object> info = model.GetModelMetadata().AdditionalInfo;
        Assert.False(Assert.IsType<bool>(info["ErrorModelFitted"]));
        // A mean, a slope, two error coefficients and a variance need five observations, and one to spare.
        Assert.Contains("needs 6 observations, and there were 4", Assert.IsType<string>(info["Notice"]));
        var loaded = new DynamicRegressionWithARIMAErrors<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(info["Notice"], loaded.GetModelMetadata().AdditionalInfo["Notice"]);
    }
}

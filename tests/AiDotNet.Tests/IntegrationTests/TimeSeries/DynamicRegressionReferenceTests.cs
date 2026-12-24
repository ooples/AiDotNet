using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// The regression with ARIMA errors against statsmodels 0.15.0's <c>SARIMAX(y, exog)</c> at the maximum of its likelihood, and
/// with a penalty against scikit-learn's elastic net on the whitened data. The values are written by
/// <c>scripts/reference-fixtures/dynamic_regression.py</c>.
/// </summary>
public class DynamicRegressionReferenceTests
{
    // In units of the innovations' standard deviation.
    private const double Tolerance = 1e-3;

    private static readonly Lazy<Dictionary<string, JsonElement>> Cases = new(() =>
    {
        string path = Path.Combine(
            AppContext.BaseDirectory, "ModelFamilyTests", "TimeSeries", "ReferenceData", "dynamic_regression_reference.json");
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
        return document.RootElement.Clone().GetProperty("cases").EnumerateArray()
            .ToDictionary(c => c.GetProperty("name").GetString() ?? string.Empty);
    });

    public static IEnumerable<object[]> Names() => Cases.Value.Keys.Select(name => new object[] { name });

    private static double[] Values(JsonElement c, string name) => Values(c.GetProperty(name));

    private static double[] Values(JsonElement array)
        => array.EnumerateArray().Select(value => value.ValueKind == JsonValueKind.Null ? double.NaN : value.GetDouble()).ToArray();

    private static Matrix<T> Rows<T>(JsonElement c, int first, int count, Func<double, T> convert)
    {
        double[][] columns = c.GetProperty("exog").EnumerateArray().Select(Values).ToArray();
        var rows = new Matrix<T>(count, columns.Length);
        for (int i = 0; i < count; i++)
        {
            for (int k = 0; k < columns.Length; k++) rows[i, k] = convert(columns[k][first + i]);
        }

        return rows;
    }

    private static DynamicRegressionWithARIMAErrors<T> ModelFor<T>(JsonElement c)
    {
        int[] order = c.GetProperty("order").EnumerateArray().Select(value => value.GetInt32()).ToArray();
        double strength = c.GetProperty("strength").GetDouble(), ratio = c.GetProperty("ratio").GetDouble();
        IRegularization<T, Matrix<T>, Vector<T>>? penalty = c.GetProperty("penalty").GetString() switch
        {
            "L1" => new L1Regularization<T, Matrix<T>, Vector<T>>(
                new RegularizationOptions { Type = RegularizationType.L1, Strength = strength, L1Ratio = ratio }),
            "L2" => new L2Regularization<T, Matrix<T>, Vector<T>>(
                new RegularizationOptions { Type = RegularizationType.L2, Strength = strength, L1Ratio = ratio }),
            "ElasticNet" => new ElasticNetRegularization<T, Matrix<T>, Vector<T>>(
                new RegularizationOptions { Type = RegularizationType.ElasticNet, Strength = strength, L1Ratio = ratio }),
            _ => null,
        };
        return new DynamicRegressionWithARIMAErrors<T>(new DynamicRegressionWithARIMAErrorsOptions<T>
        {
            AROrder = order[0], DifferenceOrder = order[1], MAOrder = order[2], Regularization = penalty,
        });
    }

    private static DynamicRegressionWithARIMAErrors<double> Trained(JsonElement c)
    {
        double[] y = Values(c, "series");
        DynamicRegressionWithARIMAErrors<double> model = ModelFor<double>(c);
        model.Train(Rows(c, 0, y.Length, value => value), new Vector<double>(y));
        return model;
    }

    private static double Scale(JsonElement c) => Math.Sqrt(c.GetProperty("variance").GetDouble());

    private static void AssertClose(double[] expected, double[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"{what}[{i}]: expected {expected[i]}, got {actual[i]}.");
        }
    }

    [Theory]
    [MemberData(nameof(Names))]
    public void Fit_and_forecasts_are_the_reference_ones(string name)
    {
        JsonElement c = Cases.Value[name];
        int n = Values(c, "series").Length;
        double[] forecast = Values(c, "forecast");
        DynamicRegressionWithARIMAErrors<double> model = Trained(c);

        Dictionary<string, object> info = model.GetModelMetadata().AdditionalInfo;
        AssertClose(Values(c, "slopes"), Assert.IsType<Vector<double>>(info["RegressionCoefficients"]).ToArray(), Tolerance, "slope");
        AssertClose(Values(c, "ar"), Assert.IsType<Vector<double>>(info["ARCoefficients"]).ToArray(), Tolerance, "ar");
        AssertClose(Values(c, "ma"), Assert.IsType<Vector<double>>(info["MACoefficients"]).ToArray(), Tolerance, "ma");
        Assert.Equal(c.GetProperty("mean").GetDouble(), Assert.IsType<double>(info["Intercept"]), 3);

        double tolerance = Tolerance * Scale(c);
        AssertClose(forecast, model.ForecastWithExogenous(Rows(c, n, forecast.Length, value => value)).ToArray(), tolerance, "forecast");
        AssertClose(Values(c, "fitted"), model.Predict(Rows(c, 0, n, value => value)).ToArray(), tolerance, "fitted");
        Assert.Equal(model.ForecastWithExogenous(Rows(c, n, 1, value => value))[0], model.PredictSingle(Rows(c, n, 1, value => value).GetRow(0)));
    }

    [Theory]
    [MemberData(nameof(Names))]
    public void Float_forecasts_are_the_reference_ones(string name)
    {
        JsonElement c = Cases.Value[name];
        double[] y = Values(c, "series"), forecast = Values(c, "forecast");
        DynamicRegressionWithARIMAErrors<float> model = ModelFor<float>(c);
        model.Train(Rows(c, 0, y.Length, value => (float)value), new Vector<float>(Array.ConvertAll(y, value => (float)value)));

        double[] actual = model.ForecastWithExogenous(Rows(c, y.Length, forecast.Length, value => (float)value))
            .ToArray().Select(value => (double)value).ToArray();
        AssertClose(forecast, actual, 2e-2 * Scale(c), "forecast");
    }

    [Theory]
    [MemberData(nameof(Names))]
    public void Saved_and_cloned_models_give_the_same_predictions(string name)
    {
        JsonElement c = Cases.Value[name];
        int n = Values(c, "series").Length;
        DynamicRegressionWithARIMAErrors<double> model = Trained(c);
        Matrix<double> training = Rows(c, 0, n, value => value), future = Rows(c, n, 12, value => value);

        // The file carries the fitted orders too: the model it is loaded into has the defaults.
        var loaded = new DynamicRegressionWithARIMAErrors<double>();
        loaded.Deserialize(model.Serialize());
        var clone = Assert.IsType<DynamicRegressionWithARIMAErrors<double>>(model.DeepCopy());

        foreach (DynamicRegressionWithARIMAErrors<double> copy in new[] { loaded, clone })
        {
            Assert.Equal(model.ForecastWithExogenous(future).ToArray(), copy.ForecastWithExogenous(future).ToArray());
            Assert.Equal(model.Predict(training).ToArray(), copy.Predict(training).ToArray());
        }
    }

    [Fact]
    public void Predictions_follow_the_regressors_and_are_not_the_training_targets()
    {
        JsonElement c = Cases.Value["default (1,0,1)"];
        double[] y = Values(c, "series");
        DynamicRegressionWithARIMAErrors<double> model = Trained(c);
        Matrix<double> future = Rows(c, y.Length, 12, value => value);

        AssertClose(Values(c, "forecast"), model.Predict(future).ToArray(), Tolerance * Scale(c), "forecast");

        Matrix<double> raised = future.Clone();
        for (int i = 0; i < raised.Rows; i++) raised[i, 0] += 10.0;
        double slope = Assert.IsType<Vector<double>>(model.GetModelMetadata().AdditionalInfo["RegressionCoefficients"])[0];
        AssertClose(
            model.Predict(future).ToArray().Select(value => value + 10.0 * slope).ToArray(), model.Predict(raised).ToArray(), 1e-9, "raised");
        Assert.NotEqual(y, model.Predict(Rows(c, 0, y.Length, value => value)).ToArray());
    }

    [Fact]
    public async Task The_builder_forecasts_from_the_future_regressors()
    {
        JsonElement c = Cases.Value["default (1,0,1)"];
        double[] y = Values(c, "series");
        Matrix<double> all = Rows(c, 0, y.Length, value => value);

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(all, new Vector<double>(y)))
            .ConfigureModel(ModelFor<double>(c))
            .BuildAsync();

        // The builder keeps the last rows for its own checks, so the same model is trained on the rows it used.
        int used = Assert.IsType<Vector<double>>(result.OptimizationResult.TrainingResult.Y).Length;
        DynamicRegressionWithARIMAErrors<double> alone = ModelFor<double>(c);
        alone.Train(Rows(c, 0, used, value => value), new Vector<double>(y.Take(used).ToArray()));
        Matrix<double> future = Rows(c, used, 12, value => value);
        AssertClose(alone.ForecastWithExogenous(future).ToArray(), result.Predict(future).ToArray(), 1e-9, "forecast");
    }

    [Fact]
    public void Repeated_columns_do_not_stop_the_fit_and_missing_regressors_do()
    {
        JsonElement c = Cases.Value["(1,0,0) one column"];
        double[] y = Values(c, "series");
        Matrix<double> once = Rows(c, 0, y.Length, value => value), future = Rows(c, y.Length, 12, value => value);
        Matrix<double> Twice(Matrix<double> column)
        {
            var both = new Matrix<double>(column.Rows, 2);
            for (int i = 0; i < column.Rows; i++) (both[i, 0], both[i, 1]) = (column[i, 0], 2.0 * column[i, 0]);
            return both;
        }

        DynamicRegressionWithARIMAErrors<double> model = ModelFor<double>(c);
        model.Train(Twice(once), new Vector<double>(y));
        AssertClose(Values(c, "forecast"), model.ForecastWithExogenous(Twice(future)).ToArray(), Tolerance * Scale(c), "forecast");

        once[7, 0] = double.NaN;
        var error = Assert.Throws<ArgumentException>(() => ModelFor<double>(c).Train(once, new Vector<double>(y)));
        Assert.Contains("row 7", error.Message);
        Assert.Throws<InvalidOperationException>(() => ModelFor<double>(c).Predict(future));
        Assert.Throws<ArgumentException>(() => model.Predict(future));
        Assert.Throws<NotSupportedException>(() => model.Forecast(new Vector<double>(y), 3));
    }

    [Fact]
    public void The_mean_is_fitted_under_the_error_model_when_the_penalty_removes_every_slope()
    {
        JsonElement c = Cases.Value["(1,0,0) one column"];
        double[] y = Values(c, "series");
        Matrix<double> x = Rows(c, 0, y.Length, value => value);
        var model = new DynamicRegressionWithARIMAErrors<double>(new DynamicRegressionWithARIMAErrorsOptions<double>
        {
            AROrder = 1, DifferenceOrder = 0, MAOrder = 0,
            Regularization = new L1Regularization<double, Matrix<double>, Vector<double>>(
                new RegularizationOptions { Type = RegularizationType.L1, Strength = 1e6, L1Ratio = 1.0 }),
        });
        model.Train(x, new Vector<double>(y));
        var alone = new ARIMAModel<double>(new ARIMAOptions<double> { P = 1 });
        alone.Train(x, new Vector<double>(y));

        // Without slopes this is the autoregression around a mean, whose parameters are the coefficient and the mean.
        var info = model.GetModelMetadata().AdditionalInfo;
        double[] expected = alone.GetParameters().ToArray();
        Assert.All(Assert.IsType<Vector<double>>(info["RegressionCoefficients"]).ToArray(), slope => Assert.Equal(0.0, slope));
        Assert.Equal(expected[0], Assert.IsType<Vector<double>>(info["ARCoefficients"])[0], 5);
        Assert.Equal(expected[1], Assert.IsType<double>(info["Intercept"]), 5);
        Assert.True(Math.Abs(y.Average() - expected[1]) > 1e-4);
    }
}

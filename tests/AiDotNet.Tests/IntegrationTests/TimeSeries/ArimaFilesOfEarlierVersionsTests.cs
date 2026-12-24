using System;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// Files saved with the 0.236.1 package. A model with one difference and no moving-average terms was right and keeps its
/// predictions; every other ARIMA and SARIMA model is refused, with what was wrong with it.
/// </summary>
public class ArimaFilesOfEarlierVersionsTests
{
    private const int Trained = 60;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string path = Path.Combine(AppContext.BaseDirectory, "ModelFamilyTests", "TimeSeries", "ReferenceData", "arima_files_0_236_1.json");
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
        return document.RootElement.Clone();
    });

    private static double[] Numbers(JsonElement values) => values.EnumerateArray().Select(value => value.GetDouble()).ToArray();

    private static double[] Predictions(string name) => Numbers(Data.Value.GetProperty("cases").GetProperty(name).GetProperty("predictions"));

    private static byte[] SavedFile(string name)
    {
        byte[] packed = Data.Value.GetProperty("cases").GetProperty(name).GetProperty("file").GetBytesFromBase64();
        using var stream = new GZipStream(new MemoryStream(packed), CompressionMode.Decompress);
        using var file = new MemoryStream();
        stream.CopyTo(file);
        return file.ToArray();
    }

    private static Matrix<double> Times(int count)
    {
        var x = new Matrix<double>(count, 1);
        for (int i = 0; i < count; i++) x[i, 0] = i;
        return x;
    }

    private static TimeSeriesModelBase<double> New(string name) => name.StartsWith("garch", StringComparison.Ordinal)
        ? new GARCHModel<double>(new GARCHModelOptions<double>())
        : name == "sarima" ? new SARIMAModel<double>(new SARIMAOptions<double>()) : new ARIMAModel<double>();

    private static void AssertSame(double[] expected, Vector<double> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i], expected[i] - 1e-9, expected[i] + 1e-9);
    }

    [Theory]
    [InlineData("arima210")]
    [InlineData("arima010")]
    [InlineData("garch210")]
    public void A_model_that_was_right_predicts_as_it_did(string name)
    {
        double[] expected = Predictions(name);
        TimeSeriesModelBase<double> loaded = New(name);
        loaded.Deserialize(SavedFile(name));
        AssertSame(expected, loaded.Predict(Times(72)));
        AssertSame(expected.Take(10).ToArray(), loaded.Predict(Times(10)));
        AssertSame(expected.Skip(Trained).ToArray(), loaded.Forecast(new Vector<double>(Numbers(Data.Value.GetProperty("series"))), 12));

        // Saved again, copied, and loaded over a model that has a fit of its own, it stays the same model.
        TimeSeriesModelBase<double> again = New(name);
        again.Deserialize(loaded.Serialize());
        AssertSame(expected, again.Predict(Times(72)));
        AssertSame(expected, ((IFullModel<double, Matrix<double>, Vector<double>>)loaded).DeepCopy().Predict(Times(72)));

        var other = new Vector<double>(Enumerable.Range(0, 40).Select(t => Math.Sin(t) + ((t * 7) % 5)).ToArray());
        TimeSeriesModelBase<double> used = New(name);
        used.Train(Times(40), other);
        used.Deserialize(SavedFile(name));
        AssertSame(expected, used.Predict(Times(72)));

        // And a current file loaded over it, or a new fit, leaves nothing of it.
        TimeSeriesModelBase<double> current = New(name);
        current.Train(Times(40), other);
        used.Deserialize(current.Serialize());
        AssertSame(current.Predict(Times(50)).ToArray(), used.Predict(Times(50)));
        loaded.Train(Times(40), other);
        Assert.All(loaded.Predict(Times(50)).ToArray(), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
    }

    [Fact]
    public void The_ranges_of_a_loaded_model_are_around_its_predictions()
    {
        double[] series = Numbers(Data.Value.GetProperty("series"));
        double[] expected = Predictions("arima210");
        double error = Math.Sqrt(Enumerable.Range(3, Trained - 3).Average(t => Math.Pow(series[t] - expected[t], 2)));

        var arima = new ARIMAModel<double>();
        arima.Deserialize(SavedFile("arima210"));
        var ranges = arima.PredictWithIntervals(Times(72));
        AssertSame(expected, ranges.Predictions);
        Assert.InRange((ranges.UpperBound[60] - ranges.LowerBound[60]) / (2.0 * 1.959964 * error), 0.999, 1.001);
        Assert.True(ranges.UpperBound[71] - ranges.LowerBound[71] > ranges.UpperBound[60] - ranges.LowerBound[60]);

        var garch = new GARCHModel<double>(new GARCHModelOptions<double>());
        garch.Deserialize(SavedFile("garch210"));
        ranges = garch.PredictWithIntervals(Times(72));
        AssertSame(expected, ranges.Predictions);
        for (int t = 0; t < 72; t++) Assert.InRange(ranges.UpperBound[t] - expected[t], 1e-3, 100.0);
    }

    [Theory]
    [InlineData("arima111", "left the moving-average terms out")]
    [InlineData("arima121", "original scale wrongly when D was above 1 and left the moving-average terms out")]
    [InlineData("arima220", "original scale wrongly when D was above 1.")]
    [InlineData("arima100", "forecasts from its end when D was 0")]
    [InlineData("arima101", "forecasts from its end when D was 0")]
    [InlineData("sarima", "returned the training values as its predictions")]
    [InlineData("garch111", "left the moving-average terms out")]
    public void A_model_that_was_wrong_is_refused_with_the_reason(string name, string reason)
    {
        TimeSeriesModelBase<double> model = New(name);
        var error = Assert.Throws<InvalidOperationException>(() => model.Deserialize(SavedFile(name)));
        Assert.Contains(reason, error.Message);
        Assert.Contains("Train the model again", error.Message);
        Assert.DoesNotContain("seasonal", error.Message);
        if (name == "garch111") Assert.Contains("because of a model it contains. This ARIMAModel", error.Message);
        Assert.Throws<InvalidOperationException>(() => model.Predict(Times(5)));
    }

    private const string Zeros = "trained on inputs set to zero";
    private const string Changed = "trained on inputs that its regularization had changed";
    private const string Layout = "With a regularization strength of 0, this version no longer reads that file layout";
    private const string NoHistory = "lacks the last training inputs";
    private const string LeastSquares = "plain least-squares fit";

    [Theory]
    [InlineData("regression", false, Zeros, Layout, NoHistory)]
    [InlineData("regressionL2", false, Changed)]
    [InlineData("regressionL2zero", false, Layout, NoHistory)]
    [InlineData("regressionL2zeroNoLags", false, Layout)]
    [InlineData("regressionL2", true, LeastSquares)]
    public void A_regression_is_refused_with_the_reason_that_holds_for_it(string name, bool leastSquares, params string[] reasons)
    {
        byte[] file = SavedFile(name);
        if (leastSquares)
        {
            // The flag of releases before 0.236.1: the byte after the inner model.
            int options = sizeof(int) + BitConverter.ToInt32(file, 0);
            int inner = options + 3 * sizeof(int) + 2;
            file[inner + sizeof(int) + BitConverter.ToInt32(file, inner)] = 1;
        }

        var model = new TimeSeriesRegression<double>(new TimeSeriesRegressionOptions<double> { LagOrder = 1 });
        var error = Assert.Throws<InvalidDataException>(() => model.Deserialize(file));
        Assert.Contains("Train the model again", error.Message);
        foreach (string reason in new[] { Zeros, Changed, Layout, NoHistory, LeastSquares })
        {
            Assert.Equal(reasons.Contains(reason), error.Message.Contains(reason));
        }
    }
}

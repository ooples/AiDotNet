using System;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text.Json;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using AiDotNet.TimeSeries.AnomalyDetection;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// Files saved with the 0.236.1 package. An autoregression around a mean was right and keeps its predictions; the models that
/// predicted wrongly, or had another network, are refused with the reason.
/// </summary>
public class FilesOfEarlierVersionsTests
{
    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string path = Path.Combine(AppContext.BaseDirectory, "ModelFamilyTests", "TimeSeries", "ReferenceData", "timeseries_files_0_236_1.json");
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
        return document.RootElement.Clone();
    });

    private static double[] Numbers(string name) => Data.Value.GetProperty(name).EnumerateArray().Select(value => value.GetDouble()).ToArray();

    private static byte[] SavedFile(string name)
    {
        using var stream = new GZipStream(
            new MemoryStream(Data.Value.GetProperty("files").GetProperty(name).GetBytesFromBase64()), CompressionMode.Decompress);
        using var file = new MemoryStream();
        stream.CopyTo(file);
        return file.ToArray();
    }

    private static Matrix<double> Times(int count, double first = 0.0)
    {
        var x = new Matrix<double>(count, 1);
        for (int i = 0; i < count; i++) x[i, 0] = first + i;
        return x;
    }

    private static Vector<double> Other() => new(Enumerable.Range(0, 40).Select(t => Math.Sin(t) + ((t * 7) % 5)).ToArray());

    private static ARMAModel<double> Arma() => new(new ARMAOptions<double> { AROrder = 2, MAOrder = 0 });

    private static TimeSeriesModelBase<double> New(string name) => name switch
    {
        "ar" => new ARModel<double>(),
        "intervention" => new InterventionAnalysisModel<double>(),
        "neuralArima" => new NeuralNetworkARIMAModel<double>(),
        "transferFunction" => new TransferFunctionModel<double>(),
        "bayesian" => new BayesianStructuralTimeSeriesModel<double>(),
        "tbats" => new TBATSModel<double>(),
        "var" => new VectorAutoRegressionModel<double>(),
        "varma" => new VARMAModel<double>(),
        "stl" => new STLDecomposition<double>(),
        "tide" => new TiDEModel<double>(),
        "lstmvae" => new LSTMVAE<double>(),
        _ => new ARMAModel<double>(new ARMAOptions<double>()),
    };

    private static void AssertSame(double[] expected, Vector<double> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i], expected[i] - 1e-9, expected[i] + 1e-9);
    }

    [Fact]
    public void An_autoregression_predicts_as_it_did()
    {
        double[] expected = Numbers("predictions");
        ARMAModel<double> loaded = Arma();
        loaded.Deserialize(SavedFile("arma20"));
        AssertSame(expected, loaded.Predict(Times(72)));

        // Its Forecast starts from the same mean and continues the same series.
        AssertSame(expected.Skip(60).ToArray(), loaded.Forecast(new Vector<double>(Numbers("series")), 12));

        ARMAModel<double> again = Arma();
        again.Deserialize(loaded.Serialize());
        AssertSame(expected, again.Predict(Times(72)));
        AssertSame(expected, ((IFullModel<double, Matrix<double>, Vector<double>>)loaded).DeepCopy().Predict(Times(72)));

        // Nothing of an earlier fit, such as its time index, reaches the loaded model, and the other way round.
        ARMAModel<double> used = Arma();
        used.Train(Times(40, 100.0), Other());
        double[] own = used.Predict(Times(50, 100.0)).ToArray();
        byte[] current = used.Serialize();
        used.Deserialize(SavedFile("arma20"));
        AssertSame(expected, used.Predict(Times(72)));
        used.Deserialize(current);
        AssertSame(own, used.Predict(Times(50, 100.0)));
        loaded.Train(Times(40, 100.0), Other());
        AssertSame(own, loaded.Predict(Times(50, 100.0)));
    }

    [Theory]
    [InlineData("arma11", "left the moving-average terms out of its forecasts")]
    [InlineData("ar", "returned the training values as its predictions")]
    [InlineData("intervention", "returned the training values as its predictions")]
    [InlineData("neuralArima", "returned the training values as its predictions")]
    [InlineData("transferFunction", "returned the training values as its predictions")]
    [InlineData("bayesian", "returned the training values as its predictions")]
    [InlineData("tbats", "returned the training values as its predictions")]
    [InlineData("var", "one constant for every later row")]
    [InlineData("varma", "one constant for every later row")]
    [InlineData("stl", "the seasonal values of the last season")]
    [InlineData("tide", "had one hidden layer")]
    [InlineData("lstmvae", "had no LSTM gates")]
    public void A_model_that_was_wrong_is_refused_with_the_reason(string name, string reason)
    {
        var error = Assert.Throws<InvalidOperationException>(() => New(name).Deserialize(SavedFile(name)));
        Assert.Contains("saved by AiDotNet 0.237.1 or earlier", error.Message);
        Assert.Contains(reason, error.Message);
        Assert.Contains("Train the model again", error.Message);
    }

    [Fact]
    public void A_refused_file_leaves_the_model_as_it_was()
    {
        var model = new ARModel<double>();
        model.Train(Times(40), Other());
        double[] before = model.Predict(Times(50)).ToArray();
        Assert.Throws<InvalidOperationException>(() => model.Deserialize(SavedFile("ar")));
        AssertSame(before, model.Predict(Times(50)));
    }
}

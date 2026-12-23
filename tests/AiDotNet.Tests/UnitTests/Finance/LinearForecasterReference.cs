using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// The checks DLinear and NLinear share against the authors' code (tools/reference-data/linear_forecasters_reference.py): with the
/// same weights, the same forecast and loss, the same gradients, and the same weights after one Adam step at the default rate.
/// </summary>
internal static class LinearForecasterReference
{
    private const int Batch = 2;
    private const double Tolerance = 1e-12;

    internal static NeuralNetworkArchitecture<double> Architecture(int series, List<ILayer<double>>? layers = null)
        => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: series, outputSize: series, layers: layers);

    internal static Tensor<double> Window(int length, int series, int seed = 1)
    {
        var random = new Random(seed);
        return new Tensor<double>(new[] { Batch, length, series },
            new Vector<double>(Enumerable.Range(0, Batch * length * series).Select(_ => random.NextDouble() * 4 - 1).ToArray()));
    }

    private static JsonElement Fixture(string name)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "UnitTests", "Finance", "ReferenceData", "linear_forecasters_reference.json");
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement.GetProperty(name);
    }

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static ForecastingModelBase<double> Create(
        JsonElement fixture, IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null)
    {
        var o = fixture.GetProperty("options");
        int length = o.GetProperty("seq_len").GetInt32(), horizon = o.GetProperty("pred_len").GetInt32();
        bool individual = o.GetProperty("individual").GetBoolean();
        var architecture = Architecture(o.GetProperty("enc_in").GetInt32());
        return o.GetProperty("model").GetString() == "DLinear"
            ? new DLinear<double>(architecture, new DLinearOptions<double>
            {
                LookbackWindow = length, ForecastHorizon = horizon, Individual = individual, MovingAverageKernel = o.GetProperty("kernel").GetInt32(),
            }, optimizer)
            : new NLinear<double>(architecture, new NLinearOptions<double>
            {
                LookbackWindow = length, ForecastHorizon = horizon, Individual = individual,
            }, optimizer);
    }

    private static List<(string Name, Tensor<double> Tensor, int Series)> Weights(ForecastingModelBase<double> model)
        => (model is DLinear<double> dlinear ? dlinear.NamedTensors() : ((NLinear<double>)model).NamedTensors()).ToList();

    // Ours is [sets, inputSteps, outputSteps]; PyTorch's weight is [outputSteps, inputSteps]. The bias has the same order in both.
    private static IEnumerable<int[]> TorchOrder(Tensor<double> tensor, int series)
    {
        if (tensor.Rank == 2)
        {
            for (int o = 0; o < tensor.Shape[1]; o++) yield return new[] { series, o };
            yield break;
        }

        for (int o = 0; o < tensor.Shape[2]; o++)
            for (int i = 0; i < tensor.Shape[1]; i++) yield return new[] { series, i, o };
    }

    private static double[] Read(Tensor<double> tensor, int series) => TorchOrder(tensor, series).Select(at => tensor[at]).ToArray();

    private static void Load(ForecastingModelBase<double> model, JsonElement fixture)
    {
        var official = fixture.GetProperty("weights");
        var ours = Weights(model);
        Assert.Equal(official.EnumerateObject().Select(w => w.Name).OrderBy(n => n, StringComparer.Ordinal),
            ours.Select(w => w.Name).OrderBy(n => n, StringComparer.Ordinal));
        foreach (var (name, tensor, series) in ours)
        {
            double[] values = Values(official.GetProperty(name));
            var places = TorchOrder(tensor, series).ToList();
            Assert.Equal(values.Length, places.Count);
            for (int i = 0; i < values.Length; i++) tensor[places[i]] = values[i];
        }
    }

    private static (Tensor<double> X, Tensor<double> Y) Data(JsonElement fixture, ForecastingModelBase<double> model)
        => (new Tensor<double>(new[] { Batch, model.SequenceLength, model.NumFeatures }, new Vector<double>(Values(fixture.GetProperty("x")))),
            new Tensor<double>(new[] { Batch, model.PredictionHorizon, model.NumFeatures }, new Vector<double>(Values(fixture.GetProperty("target")))));

    private static void AssertClose(double[] expected, double[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= Tolerance, $"{what}[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
    }

    internal static void ForecastLossAndAdamStepMatch(string name)
    {
        var fixture = Fixture(name);
        using var model = Create(fixture);
        Load(model, fixture);
        var (x, y) = Data(fixture, model);

        AssertClose(Values(fixture.GetProperty("forecast")), model.Predict(x).ToArray(), "forecast");
        model.Train(x, y);

        AssertClose(new[] { fixture.GetProperty("loss").GetDouble() }, new[] { model.GetLastLoss() }, "loss");
        var after = fixture.GetProperty("after_adam");
        foreach (var (part, tensor, series) in Weights(model)) AssertClose(Values(after.GetProperty(part)), Read(tensor, series), part);
    }

    /// <summary>A plain step at rate 1 takes the gradient off each weight, so the difference is the gradient.</summary>
    internal static void GradientsMatch(string name)
    {
        var fixture = Fixture(name);
        using var model = Create(fixture, new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 1, UseAdaptiveLearningRate = false, EnableGradientClipping = false,
            }));
        Load(model, fixture);
        var (x, y) = Data(fixture, model);
        model.Train(x, y);

        foreach (var (part, tensor, series) in Weights(model))
        {
            double[] before = Values(fixture.GetProperty("weights").GetProperty(part));
            AssertClose(Values(fixture.GetProperty("gradients").GetProperty(part)), before.Zip(Read(tensor, series), (b, a) => b - a).ToArray(), part);
        }
    }

    /// <summary>Both starts: uniform in ±1/√length like nn.Linear, or weights 1/length with the same offsets as nn.Linear.</summary>
    internal static void StartWeightsAreTheOfficialOnes(Func<LinearForecasterInitialization, ForecastingModelBase<double>> create)
    {
        using var uniform = create(LinearForecasterInitialization.Uniform);
        using var average = create(LinearForecasterInitialization.Average);
        using var again = create(LinearForecasterInitialization.Uniform);
        int length = uniform.SequenceLength;
        double bound = 1 / Math.Sqrt(length);
        foreach (var (name, tensor, series) in Weights(uniform))
        {
            double[] values = Read(tensor, series);
            Assert.All(values, v => Assert.InRange(v, -bound, bound));
            // The standard deviation of the uniform distribution is bound / √3.
            if (values.Length > 1000) Assert.InRange(Math.Sqrt(values.Average(v => v * v)) * Math.Sqrt(3) / bound, 0.93, 1.07);
            Assert.True(values.Distinct().Count() > 1, name);
        }

        foreach (var (name, tensor, series) in Weights(average))
        {
            double[] values = Read(tensor, series);
            if (name.EndsWith("weight", StringComparison.Ordinal)) Assert.All(values, v => Assert.Equal(1.0 / length, v));
            else Assert.All(values, v => Assert.InRange(v, -bound, bound));
        }

        Assert.Equal(uniform.GetParameters().ToArray(), again.GetParameters().ToArray());
    }

    /// <summary>The same forecast for one window without a batch axis and, with one series, for rows of windows.</summary>
    internal static void EveryInputLayoutGivesTheSameForecast(Func<int, ForecastingModelBase<double>> create)
    {
        using var three = create(3);
        int length = three.SequenceLength, horizon = three.PredictionHorizon;
        var x = Window(length, 3);
        var forecast = three.Predict(x);
        Assert.Equal(new[] { Batch, horizon, 3 }, forecast.Shape.ToArray());
        var single = three.Predict(new Tensor<double>(new[] { length, 3 }, new Vector<double>(x.ToArray().Take(length * 3).ToArray())));
        Assert.Equal(forecast.ToArray().Take(horizon * 3).ToArray(), single.ToArray());

        using var one = create(1);
        var rows = Window(length, 1);
        double[] expected = one.Predict(rows).ToArray();
        var flat = one.Predict(new Tensor<double>(new[] { Batch, length }, new Vector<double>(rows.ToArray())));
        Assert.Equal(expected, flat.ToArray());

        Assert.Throws<ArgumentException>(() => three.Predict(Window(length + 1, 3)));
        Assert.Throws<ArgumentException>(() => three.Predict(Window(length, 2)));
        Assert.Throws<NotSupportedException>(() => three.Forecast(x, new[] { 0.5 }));
    }

    /// <summary>Changing one series changes only its own forecast.</summary>
    internal static void SeriesDoNotMix(ForecastingModelBase<double> model)
    {
        var x = Window(model.SequenceLength, model.NumFeatures);
        double[] before = model.Predict(x).ToArray();
        for (int t = 0; t < model.SequenceLength; t += 3) x[0, t, 1] += 2;
        double[] after = model.Predict(x).ToArray();
        for (int i = 0; i < before.Length; i++)
        {
            bool changed = i < before.Length / Batch && i % model.NumFeatures == 1;
            Assert.Equal(changed, before[i] != after[i]);
        }
    }
}

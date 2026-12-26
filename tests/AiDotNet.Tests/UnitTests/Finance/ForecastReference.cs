using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.LossFunctions;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// A fixture of <c>tools/reference-data/_forecast.py</c>: an official forecasting network's weights and what they give
/// on two batches (forecast, loss, gradients) and after four steps of Adam that alternate between the batches.
/// </summary>
internal sealed class ForecastReference
{
    private readonly JsonElement _root;

    internal ForecastReference(string name)
    {
        string relative = Path.Combine("UnitTests", "Finance", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }

        _root = JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    internal double LearningRate => _root.GetProperty("learning_rate").GetDouble();

    internal string[] Parameters => Strings("parameters");

    /// <summary>The parameters, then the reference's saved but untrained state.</summary>
    private string[] Everything => Parameters.Concat(Strings("buffers")).ToArray();

    internal int ParameterCount => Parameters.Sum(name => State(name).Length);

    internal int Setting(string name) => _root.GetProperty("config").GetProperty(name).GetInt32();

    internal Tensor<double> Input(int batch) => Batch(batch, "input", "input_shape");

    internal Tensor<double> Target(int batch) => Batch(batch, "target", "target_shape");

    private string[] Strings(string name) =>
        _root.GetProperty(name).EnumerateArray().Select(value => value.GetString() ?? string.Empty).ToArray();

    private double[] State(string name) => Doubles(_root.GetProperty("state").GetProperty(name).GetProperty("values"));

    private Tensor<double> Batch(int batch, string values, string shape) => new(
        _root.GetProperty(shape).EnumerateArray().Select(value => value.GetInt32()).ToArray(),
        new Vector<double>(Doubles(_root.GetProperty("batches")[batch].GetProperty(values))));

    private static double[] Doubles(JsonElement element) => element.EnumerateArray().Select(value => value.GetDouble()).ToArray();

    /// <summary>Gives the model the reference's weights and saved state, each to the tensor of its name.</summary>
    internal void LoadInto(FinancialModelBase<double> model)
    {
        var network = Network(model);
        foreach (var (name, tensor) in network.NamedTensors)
            Assert.True(State(name).Length == tensor.Length, $"{name} has {tensor.Length} values.");
        string[] names = network.StateNames.ToArray();
        Assert.Equal(Everything.OrderBy(name => name, StringComparer.Ordinal), names.OrderBy(name => name, StringComparer.Ordinal));
        double[] state = names.SelectMany(State).ToArray();
        Assert.Equal(state.Length, model.GetParameters().Length);
        model.SetParameters(new Vector<double>(state));
    }

    private static ForecastNetworkLayer<double> Network(FinancialModelBase<double> model) =>
        Assert.IsAssignableFrom<ForecastNetworkLayer<double>>(Assert.Single(model.Layers));

    internal void AssertForecasts(FinancialModelBase<double> model)
    {
        for (int batch = 0; batch < 2; batch++)
        {
            var forecast = model.Predict(Input(batch));
            Assert.Equal(Target(batch).Shape.ToArray(), forecast.Shape.ToArray());
            AssertClose($"forecast of batch {batch}", Doubles(_root.GetProperty("batches")[batch].GetProperty("forecast")), forecast.ToArray(), 1e-9);
        }
    }

    internal void AssertGradients(FinancialModelBase<double> model)
    {
        for (int batch = 0; batch < 2; batch++)
        {
            double[] actual = model.ComputeGradients(Input(batch), Target(batch), new MeanSquaredErrorLoss<double>()).ToArray();
            var expected = _root.GetProperty("batches")[batch].GetProperty("gradients");
            int offset = 0;
            foreach (string name in Network(model).StateNames)
            {
                // Saved state that is not trained has no gradient.
                double[] gradient = expected.TryGetProperty(name, out var values) ? Doubles(values) : new double[State(name).Length];
                AssertClose($"gradient of {name}, batch {batch}", gradient, actual.Skip(offset).Take(gradient.Length).ToArray(), 1e-8);
                offset += gradient.Length;
            }
        }
    }

    /// <summary>Losses and final weights of the alternating steps; a step that replays another batch's values fails.</summary>
    internal void AssertTraining(FinancialModelBase<double> model)
    {
        double[] losses = Doubles(_root.GetProperty("losses"));
        for (int step = 0; step < losses.Length; step++)
        {
            model.Train(Input(step % 2), Target(step % 2));
            AssertClose($"loss of step {step}", new[] { losses[step] }, new[] { model.GetLastLoss() }, 1e-7);
        }

        double[] actual = model.GetParameters().ToArray();
        int offset = 0;
        foreach (string name in Network(model).StateNames)
        {
            double[] expected = Doubles(_root.GetProperty("trained_state").GetProperty(name));
            AssertClose($"trained {name}", expected, actual.Skip(offset).Take(expected.Length).ToArray(), 1e-6);
            offset += expected.Length;
        }

        AssertClose("trained forecast", Doubles(_root.GetProperty("trained_forecast")), model.Predict(Input(0)).ToArray(), 1e-6);
    }

    /// <summary>A trained model answers the same after saving and loading into a new one, and as a clone.</summary>
    internal void AssertSaving(FinancialModelBase<double> model, FinancialModelBase<double> fresh)
    {
        model.Train(Input(0), Target(0));
        double[] expected = model.Predict(Input(1)).ToArray();
        Assert.NotEqual(expected, fresh.Predict(Input(1)).ToArray());
        fresh.Deserialize(model.Serialize());
        Assert.Equal(expected, fresh.Predict(Input(1)).ToArray());
        Assert.Equal(expected, Assert.IsAssignableFrom<FinancialModelBase<double>>(model.Clone()).Predict(Input(1)).ToArray());
    }

    internal static void AssertClose(string what, double[] expected, double[] actual, double tolerance)
    {
        Assert.True(expected.Length == actual.Length, $"{what}: {actual.Length} values, expected {expected.Length}.");
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * Math.Max(1.0, Math.Abs(expected[i])),
                $"{what} [{i}]: {actual[i]:R}, the reference gives {expected[i]:R}");
    }
}

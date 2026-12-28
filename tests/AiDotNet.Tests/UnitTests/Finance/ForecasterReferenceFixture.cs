using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// One file of UnitTests/Finance/ReferenceData written by a tools/reference-data generator, and the comparisons the
/// forecaster reference tests share.
/// </summary>
internal sealed class ForecasterReferenceFixture
{
    private readonly Lazy<JsonElement> _root;

    public ForecasterReferenceFixture(string name) => _root = new Lazy<JsonElement>(() => Load(name));

    private static JsonElement Load(string name)
    {
        string relative = Path.Combine("UnitTests", "Finance", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }

        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    public double[] Values(string name) => _root.Value.GetProperty(name).EnumerateArray().Select(v => v.GetDouble()).ToArray();

    public double Setting(string name) => _root.Value.GetProperty("config").GetProperty(name).GetDouble();

    public int Size(string name) => (int)Setting(name);

    public Tensor<double> Tensor(string name, params int[] shape) => new(shape, new Vector<double>(Values(name)));

    /// <summary>An architecture that names the features of one step and the values of one forecast.</summary>
    public static NeuralNetworkArchitecture<double> Architecture(int features, int outputs) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.TimeSeriesForecasting, inputSize: features, outputSize: outputs);

    /// <summary>Gives the model the reference's weights; both must have the same number of them.</summary>
    public void Install(NeuralNetworkBase<double> model, string name = "parameters")
    {
        double[] weights = Values(name);
        Assert.Equal(weights.Length, model.GetParameters().Length);
        model.SetParameters(new Vector<double>(weights));
    }

    public static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * Math.Max(1.0, Math.Abs(expected[i])),
                $"{i}: {expected[i]:R} vs {actual[i]:R}");
    }

    /// <summary>The gradient of a loss for every parameter, in the order of the parameter vector.</summary>
    public static double[] Gradients(NeuralNetworkBase<double> model, Func<Tensor<double>> loss)
    {
        var sources = model.CollectModelTrainableTensors();
        using var tape = new GradientTape<double>();
        var gradients = tape.ComputeGradients(loss(), sources: sources);
        return sources.SelectMany(source => gradients.TryGetValue(source, out var gradient)
            ? gradient.ToArray()
            : new double[source.Length]).ToArray();
    }

    /// <summary>Trains on the whole batch once per recorded loss, then compares every weight.</summary>
    public void AssertTrainingSteps(NeuralNetworkBase<double> model, Tensor<double> input, Tensor<double> target, double tolerance = 1e-9)
    {
        foreach (double expected in Values("losses"))
        {
            model.Train(input, target);
            Assert.True(Math.Abs(expected - model.GetLastLoss()) <= tolerance * Math.Max(1.0, Math.Abs(expected)),
                $"loss {expected:R} vs {model.GetLastLoss():R}");
        }

        AssertClose(Values("trained_parameters"), model.GetParameters().ToArray(), tolerance);
    }

    /// <summary>A loaded file and a clone must answer exactly as the model does.</summary>
    public static void AssertSavesAndClones(NeuralNetworkBase<double> model, NeuralNetworkBase<double> empty, Tensor<double> input)
    {
        double[] expected = model.Predict(input).ToArray();
        empty.Deserialize(model.Serialize());
        Assert.Equal(expected, empty.Predict(input).ToArray());
        Assert.Equal(expected, ((NeuralNetworkBase<double>)model.Clone()).Predict(input).ToArray());
    }
}

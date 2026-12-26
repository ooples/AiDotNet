using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// The recorded run of a published forecasting network (tools/reference-data): its weights by state-dict name, inputs,
/// outputs, loss, gradients and weights after a training step.
/// </summary>
internal sealed class PublishedNetworkFixture
{
    private readonly Lazy<JsonElement> _root;

    public PublishedNetworkFixture(string file) => _root = new Lazy<JsonElement>(() =>
    {
        string relative = Path.Combine("UnitTests", "Finance", "ReferenceData", file);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(file), "tests", "AiDotNet.Tests", relative);
        }

        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private PublishedNetworkFixture(PublishedNetworkFixture whole, string part) =>
        _root = new Lazy<JsonElement>(() => whole._root.Value.GetProperty(part));

    /// <summary>A second recording inside the same file.</summary>
    public PublishedNetworkFixture Part(string name) => new(this, name);

    public double Number(string name) => _root.Value.GetProperty(name).GetDouble();

    public int Setting(string name) => _root.Value.GetProperty("config").GetProperty(name).GetInt32();

    public double[] Values(string name) => Read(_root.Value.GetProperty(name));

    public Tensor<double> Tensor(string name, params int[] shape) => new(shape, new Vector<double>(Values(name)));

    private static double[] Read(JsonElement array) => array.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    public static NeuralNetworkArchitecture<double> Architecture(int inputs, int outputs) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.TimeSeriesForecasting, inputSize: inputs, outputSize: outputs);

    /// <summary>Copies the reference's weights into the network, which must have exactly the reference's weights.</summary>
    public void Load(PublishedForecastNetwork<double> network)
    {
        var weights = _root.Value.GetProperty("weights");
        Assert.Equal(weights.EnumerateObject().Select(p => p.Name).OrderBy(n => n, StringComparer.Ordinal),
            network.NamedTensors.Select(p => p.Name).OrderBy(n => n, StringComparer.Ordinal));
        foreach (var (name, tensor) in network.NamedTensors)
        {
            double[] values = Read(weights.GetProperty(name));
            Assert.True(values.Length == tensor.Length, $"{name}: {values.Length} values in the reference, {tensor.Length} here.");
            values.AsSpan().CopyTo(tensor.AsWritableSpan());
        }
    }

    public int ParameterCount => _root.Value.GetProperty("weights").EnumerateObject().Sum(p => p.Value.GetArrayLength());

    /// <summary>Compares every weight with the recorded table <paramref name="name"/>.</summary>
    public void AssertWeights(string name, PublishedForecastNetwork<double> network, double tolerance)
    {
        var table = _root.Value.GetProperty(name);
        foreach (var (weight, tensor) in network.NamedTensors)
            AssertClose(Read(table.GetProperty(weight)), tensor.ToArray(), tolerance, weight);
    }

    /// <summary>Compares the loss and its gradient in every weight with the recorded ones.</summary>
    public void AssertLossAndGradients(PublishedForecastNetwork<double> network, Func<Tensor<double>> loss, double tolerance)
    {
        var table = _root.Value.GetProperty("gradients");
        var sources = network.NamedTensors.Select(p => p.Tensor).ToArray();
        using var tape = new GradientTape<double>();
        var value = loss();
        AssertClose(new[] { Number("loss") }, new[] { value.GetFlat(0) }, tolerance, "loss");
        var gradients = tape.ComputeGradients(value, sources: sources);
        foreach (var (name, tensor) in network.NamedTensors)
        {
            // A weight without influence on the loss has no entry.
            double[] actual = gradients.TryGetValue(tensor, out var gradient) && gradient is not null
                ? gradient.ToArray() : new double[tensor.Length];
            AssertClose(Read(table.GetProperty(name)), actual, tolerance, "gradient of " + name);
        }
    }

    public static void AssertClose(IReadOnlyList<double> expected, IReadOnlyList<double> actual, double tolerance, string what)
    {
        Assert.True(expected.Count == actual.Count, $"{what}: {expected.Count} values expected, {actual.Count} found.");
        for (int i = 0; i < expected.Count; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * Math.Max(1.0, Math.Abs(expected[i])),
                $"{what}[{i}]: {expected[i]:R} in the reference, {actual[i]:R} here.");
    }
}

using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// A reference fixture of a network whose weights carry their authors' state-dict names: finds the file, orders its named
/// tensors as the model orders its parameters, and compares.
/// </summary>
internal sealed class NamedWeightsFixture
{
    private readonly JsonElement _root;

    internal NamedWeightsFixture(string name)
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

    internal JsonElement this[string name] => _root.GetProperty(name);

    internal int Int(string name) => _root.GetProperty(name).GetInt32();

    internal double Number(string name) => _root.GetProperty(name).GetDouble();

    internal double[] Values(string name) => Values(_root.GetProperty(name));

    internal static double[] Values(JsonElement element) => element.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    internal Tensor<double> Tensor(string name, params int[] shape) => new(shape, new Vector<double>(Values(name)));

    private static PublishedNetworkLayer<double> Network(NeuralNetworkBase<double> model)
        => Assert.IsAssignableFrom<PublishedNetworkLayer<double>>(Assert.Single(model.LayersReadOnly));

    /// <summary>The named tensors of <paramref name="set"/> joined in the order of the model's parameters.</summary>
    internal double[] Flatten(NeuralNetworkBase<double> model, string set)
    {
        var tensors = _root.GetProperty(set);
        return Network(model).NamedTensors.SelectMany(entry => Values(tensors.GetProperty(entry.Name))).ToArray();
    }

    /// <summary>
    /// Installs the reference's weights, after checking that the model has exactly the reference's tensors, in its shapes.
    /// </summary>
    internal void LoadWeights(NeuralNetworkBase<double> model)
    {
        var named = Network(model).NamedTensors;
        var shapes = _root.GetProperty("shapes");
        Assert.Equal(shapes.EnumerateObject().Select(p => p.Name).OrderBy(n => n, StringComparer.Ordinal),
            named.Select(entry => entry.Name).OrderBy(n => n, StringComparer.Ordinal));
        foreach (var (name, tensor) in named)
            Assert.Equal(shapes.GetProperty(name).EnumerateArray().Select(v => v.GetInt32()), tensor.Shape.ToArray());

        double[] weights = Flatten(model, "weights");
        Assert.Equal(weights.Length, model.GetParameters().Length);
        model.SetParameters(new Vector<double>(weights));
    }

    internal static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * Math.Max(1.0, Math.Abs(expected[i])), $"{i}: {expected[i]:R} vs {actual[i]:R}");
    }
}

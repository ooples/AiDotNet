using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Finance.Portfolio;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// The view network of BlackLittermanNeural against the same network in PyTorch, one Adam step of it, and the closed-form
/// posterior on its views (tools/reference-data/black_litterman_neural_reference.py).
/// </summary>
public class BlackLittermanNeuralReferenceTests
{
    private static readonly Lazy<JsonElement> Fixture = new(() =>
    {
        const string name = "black_litterman_neural_reference.json";
        string relative = Path.Combine("UnitTests", "Finance", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }

        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static double[] Values(string name) =>
        Fixture.Value.GetProperty(name).EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static int Size(string name) => Fixture.Value.GetProperty(name).GetInt32();

    private static Tensor<double> Tensor(string name, params int[] shape) => new(shape, new Vector<double>(Values(name)));

    private static Tensor<double> Input() => Tensor("input", Size("batch"), Size("features"));

    private static Tensor<double> Target() => Tensor("target", Size("batch"), 2 * Size("assets"));

    private static BlackLittermanNeural<double> Build()
    {
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: Size("features"), outputSize: 2 * Size("assets"));
        return new BlackLittermanNeural<double>(architecture,
            new BlackLittermanNeuralOptions<double> { NumAssets = Size("assets"), HiddenDimension = Size("hidden"), DropoutRate = 0 },
            new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-3, UseAdaptiveBetas = false }));
    }

    private static BlackLittermanNeural<double> Model()
    {
        var model = Build();
        model.Predict(Input());
        double[] weights = Values("parameters");
        int[] trained = TrainedPositions(model);
        Assert.Equal(weights.Length, trained.Length);
        var all = model.GetParameters();
        for (int i = 0; i < trained.Length; i++) all[trained[i]] = weights[i];
        model.SetParameters(all);
        return model;
    }

    // GetParameters also holds each batch normalization's running mean and variance, after its scale and shift. PyTorch
    // keeps them as buffers, so the fixture's vectors do not have them.
    private static int[] TrainedPositions(BlackLittermanNeural<double> model)
    {
        var positions = new List<int>();
        int offset = 0;
        foreach (var layer in model.Layers)
        {
            int count = layer.GetParameters().Length;
            positions.AddRange(Enumerable.Range(offset, layer is BatchNormalizationLayer<double> ? count / 2 : count));
            offset += count;
        }

        return positions.ToArray();
    }

    private static double[] Trained(BlackLittermanNeural<double> model)
    {
        var all = model.GetParameters();
        return TrainedPositions(model).Select(i => all[i]).ToArray();
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * Math.Max(1.0, Math.Abs(expected[i])), $"{i}: {expected[i]:R} vs {actual[i]:R}");
    }

    [Fact]
    public void ViewsAndPosteriorWeightsMatchTheClosedForm()
    {
        using var model = Model();
        int n = Size("assets");

        AssertClose(Values("heads"), model.Predict(Input()).ToArray(), 1e-10);
        AssertClose(Values("weights"),
            model.OptimizePortfolio(Input(), Tensor("covariance", n, n), Tensor("market", n)).ToArray(), 1e-10);
    }

    [Fact]
    public void ATrainingStepMatchesPyTorch()
    {
        using var model = Model();

        model.Train(Input(), Target());

        Assert.Equal(Fixture.Value.GetProperty("loss").GetDouble(), model.GetLastLoss(), 10);
        AssertClose(Values("stepped"), Trained(model), 1e-8);
        // Inference reads the running statistics, which the step updated as BatchNorm1d does.
        AssertClose(Values("heads_after"), model.Predict(Input()).ToArray(), 1e-8);
    }

    [Fact]
    public void SavingAndCloningKeepTheViews()
    {
        using var model = Model();
        model.Train(Input(), Target());
        double[] expected = model.Predict(Input()).ToArray();

        using var loaded = Build();
        loaded.Deserialize(model.Serialize());
        using var copy = (BlackLittermanNeural<double>)model.Clone();

        Assert.Equal(expected, loaded.Predict(Input()).ToArray());
        Assert.Equal(expected, copy.Predict(Input()).ToArray());
    }
}

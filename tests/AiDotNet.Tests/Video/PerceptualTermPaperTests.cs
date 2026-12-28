using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video;
using Xunit;

namespace AiDotNet.Tests.Video;

/// <summary>
/// A perceptual loss compares features of a pretrained network. Without its released weights the term is left out, and the
/// model says so once; with them it joins the loss.
/// </summary>
public class PerceptualTermPaperTests
{
    // Each model at the training stage whose loss has the term.
    private static (VideoNeuralNetworkBase<double> Model, int Low, int Scale) Create(string name) => name switch
    {
        "DAMVSR" => (DAMVSRPaperTests.Small(controlNetIterations: 0, backwardIterations: 0, perceptual: 1, low: 8), 8, 2),
        "DualXVSR" => (DualXVSRPaperTests.Small(reconstruction: 0, perceptual: 1), 8, 4),
        "RealBasicVSRSharp" => (RealBasicVSRSharpPaperTests.Small(perceptual: 1), 8, 4),
        "RealESRGANVideo" => (RealESRGANVideoPaperTests.Small(perceptual: 1), 8, 4),
        "RealViformer" => (RealViformerPaperTests.Small(reconstruction: 0, perceptual: 1), 8, 4),
        "FlashVSR" => (FlashVSRPaperTests.Small(lpips: 2), 8, 4),
        "MGLDVSR" => (MGLDVSRPaperTests.Small(diffusionIterations: 0, perceptual: 1), 8, 4),
        "StreamDiffVSR" => (StreamDiffVSRPaperTests.Small(), 8, 4),
        "DOVE" => (DOVEPaperTests.Small(adaptationIterations: 0, distsWeight: 1), 4, 2),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    [Theory(Timeout = 600000)]
    [InlineData("DAMVSR", false)]
    [InlineData("DualXVSR", true)]
    [InlineData("RealBasicVSRSharp", false)]
    [InlineData("RealESRGANVideo", false)]
    [InlineData("RealViformer", true)]
    [InlineData("FlashVSR", true)]
    [InlineData("MGLDVSR", true)]
    [InlineData("StreamDiffVSR", true)]
    [InlineData("DOVE", true)]
    public async Task TheTermWaitsForItsWeights_AndTheModelSaysSoOnce(string name, bool evaluationHasTheTerm)
    {
        await Task.Yield();
        var (model, size, scale) = Create(name);
        var (restored, _, _) = Create(name);
        using var first = model;
        using var second = restored;
        var low = Pixels(3, 2, 3, size, size);
        var high = Pixels(4, 2, 3, scale * size, scale * size);

        var warnings = WarningsOf(() =>
        {
            model.Train(low, high);
            model.Train(low, high);
        });
        Assert.Single(warnings, m => m.Contains(name) && m.Contains("trains without the"));

        double without = evaluationHasTheTerm ? Evaluate(model, low, high) : 0;
        model.LoadPerceptualNetwork(PerceptualTestWeights.Create());
        if (evaluationHasTheTerm) Assert.NotEqual(without, Evaluate(model, low, high));

        // A model that has said nothing yet would say it now, had it not taken the loaded weights over.
        restored.Deserialize(model.Serialize());
        warnings = WarningsOf(() => restored.Train(low, high));
        Assert.DoesNotContain(warnings, m => m.Contains("trains without the"));
    }

    private static double Evaluate(VideoNeuralNetworkBase<double> model, Tensor<double> low, Tensor<double> high)
        => ((ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(low, high);

    private static Tensor<double> Pixels(int seed, params int[] shape)
    {
        var tensor = new Tensor<double>(shape);
        var random = new Random(seed);
        for (int i = 0; i < tensor.Length; i++) tensor[i] = 255.0 * random.NextDouble();
        return tensor;
    }

    private static List<string> WarningsOf(Action action)
    {
        var listener = new WarningCollector();
        Trace.Listeners.Add(listener);
        try { action(); }
        finally { Trace.Listeners.Remove(listener); }
        lock (listener.Messages) return listener.Messages.ToList();
    }

    private sealed class WarningCollector : TraceListener
    {
        public List<string> Messages { get; } = new();

        public override void Write(string? message) => Add(message);

        public override void WriteLine(string? message) => Add(message);

        private void Add(string? message)
        {
            if (message is null) return;
            lock (Messages) Messages.Add(message);
        }
    }
}

/// <summary>Stands in for the released weights of a perceptual loss network: every tensor asked for, seeded and scaled.</summary>
internal static class PerceptualTestWeights
{
    internal static TorchTensorSource Create() => TorchTensorSource.From((string name, int[] shape) =>
    {
        int length = shape.Aggregate(1, (a, b) => a * b);
        var random = new Random(length);
        // Convolution kernels keep their input's scale; biases are small; LPIPS's and DISTS's own weights are positive.
        bool kernel = name.StartsWith("features.", StringComparison.Ordinal) && shape.Length == 4;
        double bound = kernel ? Math.Sqrt(6.0 / (length / shape[0])) : 0.1;
        return Enumerable.Range(0, length)
            .Select(_ => kernel ? bound * (2 * random.NextDouble() - 1) : bound * random.NextDouble()).ToArray();
    });
}

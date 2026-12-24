using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Parameters a model owns outside <c>Layers</c> (a class token, a position table, learned queries) take the configured
/// optimizer's step whether the training step runs eagerly or on a compiled plan. The eager step used to give them plain
/// gradient descent. Every compiled step starts from the weights the eager run had there, so each step is compared on its
/// own while the optimizer's moments carry over.
/// </summary>
[Collection("FusedOptimizerGlobalState")]
public class ModelOwnedParameterTrainingTests
{
    private const int Steps = 3;

    private sealed record Run<T>(Dictionary<string, double[]>[] Before, Dictionary<string, double[]>[] After, Vector<T>[] Starts, long FusedSteps);

    private static NeuralNetworkBase<T> Build<T>(string model) => model switch
    {
        "VisionTransformer" => new VisionTransformer<T>(
            new NeuralNetworkArchitecture<T>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
                inputHeight: 16, inputWidth: 16, inputDepth: 3, outputSize: 5) { RandomSeed = 11 },
            imageHeight: 16, imageWidth: 16, channels: 3, patchSize: 8, numClasses: 5,
            options: new VisionTransformerOptions { HiddenDim = 16, NumLayers = 1, NumHeads = 2, MlpDim = 32, Seed = 11 }),
        "Blip2" => new Blip2NeuralNetwork<T>(
            new NeuralNetworkArchitecture<T>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
                inputHeight: 16, inputWidth: 16, inputDepth: 3, outputSize: 10) { RandomSeed = 11 },
            options: new Blip2Options
            {
                EmbeddingDimension = 16, MaxSequenceLength = 16, ImageSize = 16, PatchSize = 8, Channels = 3,
                QformerHiddenDim = 32, VisionDim = 32, LmHiddenDim = 32, NumQformerLayers = 1, NumQueryTokens = 4,
                NumHeads = 2, NumLmDecoderLayers = 1, VocabSize = 1000, Seed = 11,
            },
            lossFunction: new MeanSquaredErrorLoss<T>()),
        _ => throw new ArgumentOutOfRangeException(nameof(model), model, "No such model."),
    };

    private static IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> Optimizer<T>(bool adam) => adam
        ? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = 0.01, UseAdaptiveLearningRate = false })
        : new MomentumOptimizer<T, Tensor<T>, Tensor<T>>(null,
            new MomentumOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = 0.05, InitialMomentum = 0.9, UseAdaptiveLearningRate = false, UseAdaptiveMomentum = false,
            });

    private static Dictionary<string, double[]> Read<T>(NeuralNetworkBase<T> network, string[] names) => names.ToDictionary(
        name => name,
        name => network.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(network) is Tensor<T> tensor
            ? tensor.ToArray().Select(value => Convert.ToDouble(value)).ToArray()
            : throw new InvalidOperationException($"{network.GetType().Name} has no tensor {name}."));

    private static Tensor<T> Wave<T>(int[] shape, double phase) => new(
        Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b))
            .Select(i => (T)Convert.ChangeType(0.5 + 0.4 * Math.Sin(0.37 * i + phase), typeof(T))).ToArray(), shape);

    private static Run<T> Train<T>(string model, bool adam, bool compile, string[] names, Vector<T>[]? starts)
    {
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<T>.Invalidate();
            CompiledTapeTrainingStep<T>.ResetFusedStepCount();
            using var network = Build<T>(model);
            // BLIP-2 encodes one [channels, height, width] image at a time.
            var image = model == "Blip2" ? new[] { 3, 16, 16 } : new[] { 1, 3, 16, 16 };
            // Sizes the lazy layers, so the parameter vector is complete.
            var output = network.Predict(Wave<T>(image, 0));
            network.SetBaseTrainOptimizer(Optimizer<T>(adam));
            var before = new Dictionary<string, double[]>[Steps];
            var after = new Dictionary<string, double[]>[Steps];
            var used = new Vector<T>[Steps];
            for (int step = 0; step < Steps; step++)
            {
                if (starts is not null) network.SetParameters(starts[step]);
                used[step] = network.GetParameters();
                before[step] = Read(network, names);
                var target = model == "Blip2" ? Wave<T>(output.Shape.ToArray(), 1.0 + step) : new Tensor<T>(output.Shape.ToArray());
                if (model != "Blip2") target[step] = (T)Convert.ChangeType(1.0, typeof(T));
                network.Train(Wave<T>(image, step), target);
                after[step] = Read(network, names);
            }
            return new Run<T>(before, after, used, CompiledTapeTrainingStep<T>.GetFusedStepCount());
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<T>.Invalidate();
        }
    }

    private static void AssertSameUpdates<T>(string model, bool adam, string[] names, double tolerance, double rounding)
    {
        var eager = Train<T>(model, adam, compile: false, names, null);
        var compiled = Train(model, adam, compile: true, names, eager.Starts);
        Assert.Equal(0, eager.FusedSteps);
        Assert.Equal(Steps, compiled.FusedSteps);
        for (int step = 0; step < Steps; step++)
            foreach (string name in names)
            {
                double[] from = eager.Before[step][name], e = eager.After[step][name], c = compiled.After[step][name];
                Assert.Equal(from, compiled.Before[step][name]);
                double scale = from.Zip(e, (a, b) => Math.Abs(b - a)).Max();
                double worst = e.Zip(c, (a, b) => Math.Abs(b - a)).Max();
                Assert.True(scale > 0, $"{model} {name} step {step} did not move.");
                double allowed = tolerance * scale + rounding * from.Max(value => Math.Abs(value));
                Assert.True(worst <= allowed, $"{model} {name} step {step}: compiled and eager differ by {worst:G6}, allowed {allowed:G6} (update {scale:G6}).");
            }
    }

    [Theory(Timeout = 120000)]
    [InlineData("VisionTransformer", "_clsToken,_positionalEmbeddings")]
    [InlineData("Blip2", "_queryTokens,_queryPositionalEmbeddings,_visionClsToken,_visionPositionalEmbeddings")]
    public async Task Adam_StepsModelOwnedParametersAlikeEagerAndCompiled(string model, string parameters)
    {
        await Task.Yield();
        AssertSameUpdates<double>(model, adam: true, parameters.Split(','), tolerance: 1e-5, rounding: 0);
    }

    // In float: AiDotNet.Tensors 0.156.0 has no compiled momentum kernel for double. The rounding term covers storing a
    // float parameter.
    [Theory(Timeout = 120000)]
    [InlineData("VisionTransformer", "_clsToken,_positionalEmbeddings")]
    [InlineData("Blip2", "_queryTokens,_queryPositionalEmbeddings,_visionClsToken,_visionPositionalEmbeddings")]
    public async Task Momentum_StepsModelOwnedParametersAlikeEagerAndCompiled(string model, string parameters)
    {
        await Task.Yield();
        AssertSameUpdates<float>(model, adam: false, parameters.Split(','), tolerance: 1e-3, rounding: 2.4e-7);
    }
}

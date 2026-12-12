using System;
using System.Collections.Generic;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// The builder's automatic gradient-checkpointing default (no memory configuration, a deep network): it applies to a
/// fresh model, and leaves alone a model whose fused training already committed (its compiled plan was traced with the
/// old segmentation and owns the optimizer moments) and a graph that checkpointing cannot replay.
/// </summary>
[Collection("FusedTrainingSerial")]
public class BuilderDefaultCheckpointingTests
{
    private const int Width = 8, Outputs = 3, DeepLayers = 8;

    private static NeuralNetwork<float> Build(params ILayer<float>[] layers)
    {
        NeuralNetworkArchitecture<float>.DefaultRandomSeedOverride = 1234;
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: Width,
            outputSize: Outputs,
            layers: new List<ILayer<float>>(layers));
        var adam = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(
            null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 1e-2 });
        var network = new NeuralNetwork<float>(architecture, adam, new MeanSquaredErrorLoss<float>());
        network.SetTrainingMode(true);
        return network;
    }

    private static ILayer<float>[] DenseStack()
    {
        var layers = new ILayer<float>[DeepLayers];
        for (int i = 0; i < DeepLayers - 1; i++) layers[i] = new DenseLayer<float>(Width);
        layers[DeepLayers - 1] = new DenseLayer<float>(Outputs);
        return layers;
    }

    private static (Tensor<float> X, Tensor<float> Y) Data()
    {
        var x = new Tensor<float>(new[] { 4, Width });
        var y = new Tensor<float>(new[] { 4, Outputs });
        for (int b = 0; b < 4; b++)
        {
            for (int f = 0; f < Width; f++) x[b, f] = (((b * Width + f) % 7) - 3) * 0.1f;
            for (int o = 0; o < Outputs; o++) y[b, o] = (((b * Outputs + o) % 5) - 2) * 0.2f;
        }
        return (x, y);
    }

    private static void ApplyBuilderDefault(NeuralNetwork<float> network)
    {
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
        builder.ConfigureModel(network);
        builder.ApplyGradientCheckpointingFromMemoryConfig();
    }

    [Fact(Timeout = 120_000)]
    public async System.Threading.Tasks.Task DefaultCheckpointing_EnablesForAFreshDeepNetwork()
    {
        await System.Threading.Tasks.Task.Yield();
        var network = Build(DenseStack());

        ApplyBuilderDefault(network);

        Assert.True(network.IsGradientCheckpointingEnabled);
    }

    /// <summary>
    /// A deep network that already committed fused training without checkpointing, then handed to a new builder with
    /// no memory configuration: the default must not change its segmentation, or its next step would throw because the
    /// committed plan was traced without checkpointing.
    /// </summary>
    [Fact(Timeout = 120_000)]
    public async System.Threading.Tasks.Task DefaultCheckpointing_LeavesACommittedFusedSessionsSegmentationAlone()
    {
        await System.Threading.Tasks.Task.Yield();
        var network = Build(DenseStack());
        var (x, y) = Data();
        var saved = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            CompiledTapeTrainingStep<float>.Invalidate();
            network.Train(x, y);
            network.Train(x, y);
            Assert.True(network.HasCommittedFusedTraining, "the fixture needs a committed fused session");
            float[] before = network.GetParameters().ToArray();

            ApplyBuilderDefault(network);

            Assert.False(network.IsGradientCheckpointingEnabled);
            Assert.True(network.HasCommittedFusedTraining);
            var exception = Record.Exception(() => network.Train(x, y));
            Assert.Null(exception);
            Assert.NotEqual(before, network.GetParameters().ToArray());
        }
        finally
        {
            TensorCodecOptions.SetCurrent(saved);
            CompiledTapeTrainingStep<float>.Invalidate();
        }
    }

    /// <summary>
    /// A stateful GRU starts each forward from the hidden state the previous call left, so a checkpoint replay would
    /// read the state its own forward wrote and advance it again: the default does not checkpoint such a graph.
    /// </summary>
    [Fact(Timeout = 120_000)]
    public async System.Threading.Tasks.Task DefaultCheckpointing_SkipsAGraphWithAStatefulGru()
    {
        await System.Threading.Tasks.Task.Yield();
        var stateful = DenseStack();
        stateful[0] = new GRULayer<float>(Width, stateful: true);
        var statefulNetwork = Build(stateful);

        var stateless = DenseStack();
        stateless[0] = new GRULayer<float>(Width, stateful: false);
        var statelessNetwork = Build(stateless);

        ApplyBuilderDefault(statefulNetwork);
        ApplyBuilderDefault(statelessNetwork);

        Assert.False(statefulNetwork.CanCheckpointCurrentLayerGraph);
        Assert.False(statefulNetwork.IsGradientCheckpointingEnabled);
        Assert.True(statelessNetwork.CanCheckpointCurrentLayerGraph);
        Assert.True(statelessNetwork.IsGradientCheckpointingEnabled);
    }
}

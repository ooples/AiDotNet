using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Builder = AiDotNet.AiModelBuilder<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;

namespace AiDotNetTests.IntegrationTests.Training;

/// <summary>
/// A build can start from a network that is already trained, give it a new last layer and train that layer only. Before,
/// every build trained every layer, and a checkpoint always kept the number of outputs it was published with.
/// </summary>
public sealed class TransferLearningBuildTests
{
    private const int Inputs = 3;
    private const int Hidden = 6;
    private const int Rows = 40;

    public enum Trainer { NetworksOwnAdam, ConfiguredAdam, ConfiguredAdamW }

    // Without the option, or with it unread, the first layer's weights and the running statistics move in the first step.
    // AdamW also moves weights whose gradient is zero, so it shows a layer that is only left without a gradient.
    [Theory(Timeout = 120000)]
    [InlineData(Trainer.NetworksOwnAdam)]
    [InlineData(Trainer.ConfiguredAdam)]
    [InlineData(Trainer.ConfiguredAdamW)]
    public async Task LastLayer_TrainsThatLayerAndLeavesTheRestAsItWas(Trainer trainer)
    {
        var own = trainer == Trainer.NetworksOwnAdam ? Adam(TrainedLayerScope.LastLayer) : null;
        var network = Network(1, own);
        network.Predict(Data(1).X);
        var before = State(network);
        Assert.Contains(before, part => part.Role != ParameterSlotRole.Trainable); // the running statistics

        var builder = new Builder().ConfigureModel(network);
        if (trainer == Trainer.ConfiguredAdam) builder = builder.ConfigureOptimizer(Adam(TrainedLayerScope.LastLayer));
        if (trainer == Trainer.ConfiguredAdamW)
        {
            builder = builder.ConfigureOptimizer(new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(null,
                new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>>
                {
                    MaxIterations = 3, BatchSize = 7, WeightDecay = 0.1, TrainedLayers = TrainedLayerScope.LastLayer,
                }));
        }

        await Build(builder, 1);

        AssertOnlyLastLayerChanged(before, State(network));
    }

    // Fails if the choice of one build stays on the network for the next.
    [Fact(Timeout = 120000)]
    public async Task ALaterBuildWithoutTheChoice_TrainsEveryLayer()
    {
        var network = Network(1);
        await Build(new Builder().ConfigureModel(network).ConfigureOptimizer(Adam(TrainedLayerScope.LastLayer)), 1);
        var before = State(network);

        await Build(new Builder().ConfigureModel(network).ConfigureOptimizer(Adam(null)), 1);

        var after = State(network);
        Assert.NotEqual(before[0].Values, after[0].Values);
        // The statistics of the batch normalization are learned again too.
        Assert.Contains(before.Zip(after, (old, now) => (old, now)), pair =>
            pair.old.Role != ParameterSlotRole.Trainable && !pair.old.Values.SequenceEqual(pair.now.Values));
    }

    // L-BFGS moves one vector of all weights. Training every layer instead without a word would destroy the published ones.
    [Fact(Timeout = 120000)]
    public async Task AnOptimizerThatCannotLeaveLayersOut_IsRefused()
    {
        var optimizer = new LBFGSOptimizer<float, Tensor<float>, Tensor<float>>(null,
            new LBFGSOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                MaxIterations = 2, TrainedLayers = TrainedLayerScope.LastLayer,
            });

        var error = await Assert.ThrowsAsync<NotSupportedException>(
            () => Build(new Builder().ConfigureModel(Network(1)).ConfigureOptimizer(optimizer), 1));

        Assert.Contains("last layer only", error.Message);
    }

    // Without WithOutputClasses the network answers with the checkpoint's five outputs and cannot train on three.
    [Fact(Timeout = 120000)]
    public async Task PublishedWeights_GetANewLastLayer_AndTheTrainedModelSurvivesSaving()
    {
        const string architecture = "TransferLearningBuildTestsNetwork";
        PretrainedArchitectures<float>.Register(architecture, (config, weights) =>
            FromCheckpoint(weights.ReadAsDouble("body"), config.OutputClasses ?? 5));
        string directory = Checkpoint(architecture, out float[] published);
        try
        {
            var builder = new Builder().ConfigureModel(PretrainedSource.Safetensors(directory).WithOutputClasses(3));

            var result = await Build(builder.ConfigureOptimizer(Adam(TrainedLayerScope.LastLayer)), 3);

            var network = Assert.IsType<FeedForwardNeuralNetwork<float>>(result.Model);
            Assert.Equal(published, network.Layers[0].GetParameters().ToArray());
            var x = Data(3).X;
            var predicted = result.Predict(x);
            Assert.Equal(new[] { Rows, 3 }, predicted.Shape.ToArray());
            var loaded = new Builder().DeserializeModel(result.Serialize());
            Assert.All(predicted.ToArray().Zip(loaded.Predict(x).ToArray(), (saved, read) => Math.Abs(saved - read)),
                difference => Assert.InRange(difference, 0f, 1e-5f));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    // A factory that ignores the requested number would otherwise give a model that still answers with the old classes.
    [Fact]
    public void AnArchitectureThatKeepsItsOutputs_IsRefused()
    {
        const string architecture = "TransferLearningBuildTestsFixedNetwork";
        PretrainedArchitectures<float>.Register(architecture, (_, weights) => FromCheckpoint(weights.ReadAsDouble("body"), 5));
        string directory = Checkpoint(architecture, out _);
        try
        {
            var error = Assert.Throws<NotSupportedException>(() =>
                new Builder().ConfigureModel(PretrainedSource.Safetensors(directory).WithOutputClasses(3)));
            Assert.Contains("3 output classes", error.Message);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    private static void AssertOnlyLastLayerChanged(
        List<(string Id, ParameterSlotRole Role, float[] Values)> before, List<(string Id, ParameterSlotRole Role, float[] Values)> after)
    {
        Assert.Equal(before.Count, after.Count);
        bool lastLayerChanged = false;
        for (int i = 0; i < before.Count; i++)
        {
            Assert.Equal(before[i].Id, after[i].Id);
            if (before[i].Id.StartsWith("layers/00000002", StringComparison.Ordinal))
                lastLayerChanged |= !before[i].Values.SequenceEqual(after[i].Values);
            else
                Assert.Equal(before[i].Values, after[i].Values);
        }

        Assert.True(lastLayerChanged);
    }

    private static List<(string Id, ParameterSlotRole Role, float[] Values)> State(NeuralNetworkBase<float> network)
        => network.GetParameterStateChunks().Select(chunk => (chunk.StableId, chunk.Role, chunk.Tensor.ToArray())).ToList();

    private static AdamOptimizer<float, Tensor<float>, Tensor<float>> Adam(TrainedLayerScope? trained)
        => new(null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            MaxIterations = 3, BatchSize = 7, InitialLearningRate = 0.02, TrainedLayers = trained,
        });

    private static FeedForwardNeuralNetwork<float> Network(
        int outputs, AdamOptimizer<float, Tensor<float>, Tensor<float>>? optimizer = null)
        => new(new NeuralNetworkArchitecture<float>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Inputs, outputSize: outputs,
                layers: new List<ILayer<float>>
                {
                    new DenseLayer<float>(Hidden, activationFunction: new TanhActivation<float>()),
                    new BatchNormalizationLayer<float>(Hidden),
                    new DenseLayer<float>(outputs, activationFunction: new IdentityActivation<float>()),
                }),
            optimizer: optimizer, lossFunction: new MeanSquaredErrorLoss<float>());

    private static FeedForwardNeuralNetwork<float> FromCheckpoint(double[] body, int outputs)
    {
        var network = Network(outputs);
        network.Predict(Data(outputs).X); // sizes the layers
        network.Layers[0].SetParameters(new Vector<float>(body.Select(value => (float)value).ToArray()));
        return network;
    }

    private static string Checkpoint(string architecture, out float[] body)
    {
        body = Enumerable.Range(0, (Inputs + 1) * Hidden).Select(i => (i % 7 - 3) * 0.125f).ToArray();
        string directory = Path.Combine(Path.GetTempPath(), "adn_transfer_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        File.WriteAllText(Path.Combine(directory, "config.json"),
            "{\"architectures\":[\"" + architecture + "\"],\"model_type\":\"test\",\"hidden_size\":4,\"num_attention_heads\":1,"
            + "\"intermediate_size\":4,\"num_hidden_layers\":1,\"vocab_size\":5,\"max_position_embeddings\":8,"
            + "\"id2label\":{\"0\":\"a\",\"1\":\"b\",\"2\":\"c\",\"3\":\"d\",\"4\":\"e\"}}");
        byte[] header = Encoding.UTF8.GetBytes(
            "{\"body\":{\"dtype\":\"F32\",\"shape\":[" + body.Length + "],\"data_offsets\":[0," + body.Length * sizeof(float) + "]}}");
        using var writer = new BinaryWriter(File.Create(Path.Combine(directory, "model.safetensors")));
        writer.Write((long)header.Length);
        writer.Write(header);
        foreach (float value in body) writer.Write(value);
        return directory;
    }

    private static (Tensor<float> X, Tensor<float> Y) Data(int outputs)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(1);
        var x = new Tensor<float>(new[] { Rows, Inputs });
        var y = new Tensor<float>(new[] { Rows, outputs });
        for (int r = 0; r < Rows; r++)
        {
            for (int d = 0; d < Inputs; d++) x[r, d] = (float)(random.NextDouble() * 2 - 1);
            for (int o = 0; o < outputs; o++) y[r, o] = 0.5f * x[r, o % Inputs] - 0.3f * x[r, (o + 1) % Inputs] + 0.1f;
        }

        return (x, y);
    }

    private static Task<AiDotNet.Models.Results.AiModelResult<float, Tensor<float>, Tensor<float>>> Build(
        IAiModelBuilder<float, Tensor<float>, Tensor<float>> builder, int outputs)
    {
        var (x, y) = Data(outputs);
        return builder.ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();
    }
}

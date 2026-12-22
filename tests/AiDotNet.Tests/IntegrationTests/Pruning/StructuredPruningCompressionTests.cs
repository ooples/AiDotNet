using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.CheckpointManagement;
using AiDotNet.ComputerVision.Segmentation.Efficient;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.Data.Loaders;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.LossFunctions;
using AiDotNet.ModelCompression;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Pruning;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Pruning;

/// <summary>
/// Structured pruning during training through <see cref="AiModelBuilder{T, TInput, TOutput}"/>'s
/// <c>ConfigureModelCompressionStrategy</c> with a <see cref="PruningCompressionStrategy{T}"/>, on the in-memory and
/// streaming paths: a dense chain zeroed and then slimmed, by magnitude and by Taylor importance; a layer-normalized
/// chain and an attention layer's inner width (rotary pairs whole) removed when pruned; and SlimSAM's alternate slimming of its ViT while it
/// distills from a SAM teacher.
/// </summary>
[Collection("TrainingDiagnosticsSequential")]
public class StructuredPruningCompressionTests
{
    private const int InputDim = 6, Classes = 4, Rows = 16, Epochs = 6;

    private static NeuralNetwork<float> Chain(int seed, bool batchNorm = false, bool layerNorm = false)
    {
        var layers = new List<ILayer<float>> { new DenseLayer<float>(16, activationFunction: new ReLUActivation<float>()) };
        if (batchNorm) layers.Add(new BatchNormalizationLayer<float>(16));
        if (layerNorm) layers.Add(new LayerNormalizationLayer<float>());
        layers.Add(new DenseLayer<float>(8, activationFunction: new ReLUActivation<float>()));
        layers.Add(new DenseLayer<float>(Classes, activationFunction: new IdentityActivation<float>()));
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: InputDim,
            outputSize: Classes,
            layers: layers);
        var network = new NeuralNetwork<float>(arch, lossFunction: new CrossEntropyLoss<float>());
        _ = network.Predict(new Tensor<float>(new[] { 1, InputDim }));   // resolves the lazily sized layers
        network.SetParameters(Random(seed, network.GetParameters().Length, 0.5));
        return network;
    }

    private static Vector<float> Random(int seed, int length, double scale)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var values = new float[length];
        for (int i = 0; i < length; i++) values[i] = (float)((rng.NextDouble() * 2 - 1) * scale);
        return new Vector<float>(values);
    }

    private static Tensor<float> Tensor(int seed, double scale, params int[] shape)
        => new(shape, Random(seed, shape.Aggregate(1, (a, b) => a * b), scale));

    private static StreamingDataLoader<float, Tensor<float>, Tensor<float>> Streaming(Tensor<float> x, Tensor<float> y, int batchSize)
    {
        int rows = x.Shape[0];
        Tensor<float> Row(Tensor<float> t, int r)
        {
            var shape = t.Shape.ToArray().Skip(1).ToArray();
            int size = shape.Aggregate(1, (a, b) => a * b);
            return new Tensor<float>(shape, new Vector<float>(t.ToArray().Skip(r * size).Take(size).ToArray()));
        }
        var inputs = Enumerable.Range(0, rows).Select(r => Row(x, r)).ToArray();
        var targets = Enumerable.Range(0, rows).Select(r => Row(y, r)).ToArray();
        return new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            sampleCount: rows,
            sampleReader: (idx, ct) => Task.FromResult((inputs[idx], targets[idx])),
            batchSize: batchSize,
            prefetchCount: 1,
            numWorkers: 1);
    }

    private static async Task WithCpuEngine(Func<Task> body)
    {
        await Task.Yield();
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try { await body(); }
        finally { AiDotNetEngine.Current = previous; }
    }

    private static int Parameters(ILayer<float> layer) => Convert.ToInt32(layer.ParameterCount);

    private static void AssertFinite(Tensor<float> t)
        => Assert.All(t.ToArray(), v => Assert.False(float.IsNaN(v) || float.IsInfinity(v), "A prediction is not finite."));

    [Theory(Timeout = 120000)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public Task Dense_chain_is_pruned_while_training_and_slimmed_after(bool streaming, bool taylor) => WithCpuEngine(async () =>
    {
        var network = Chain(1);
        var x = Tensor(3, 1.0, Rows, InputDim);
        var y = Tensor(4, 1.0, Rows, Classes);
        var options = new StructuredPruningOptions
        {
            TargetRatio = 0.5, ImportanceSteps = 1, StepsBetweenPrunings = 1, PruningIterations = 2, UseTaylorImportance = taylor,
        };
        var strategy = new PruningCompressionStrategy<float>(
            new StructuredPruningStrategy<float>(StructuredPruningStrategy<float>.StructurePruningType.Neuron, options), options);
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<float, Tensor<float>, Tensor<float>>(network,
                new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.01, MaxIterations = Epochs }))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureModelCompressionStrategy(strategy);
        if (streaming)
            _ = await builder.ConfigureDataLoader(Streaming(x, y, 4)).BuildAsync();
        else
            _ = await builder.BuildAsync(x, y);

        // Half of each hidden layer's neurons are gone, from its outputs and from the next layer's inputs; the
        // network's own outputs are kept.
        Assert.Equal(InputDim * 8 + 8, Parameters(network.Layers[0]));
        Assert.Equal(8 * 4 + 4, Parameters(network.Layers[1]));
        Assert.Equal(4 * Classes + Classes, Parameters(network.Layers[2]));
        Assert.Equal(network.Layers.Sum(Parameters), network.GetParameters().Length);
        var prediction = network.Predict(x);
        Assert.Equal(new[] { Rows, Classes }, prediction.Shape.ToArray());
        AssertFinite(prediction);
        Assert.Null(network.PruningSchedule);
    });

    // Without a layer normalization the pruned neurons are zeroed and removed after training; with one they are removed as
    // soon as they are pruned.
    [Theory(Timeout = 120000)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public Task Each_distillation_generation_is_pruned_from_full_width(bool streaming, bool layerNorm) => WithCpuEngine(async () =>
    {
        var network = Chain(1, layerNorm: layerNorm);
        var x = Tensor(3, 1.0, Rows, InputDim);
        var y = new Tensor<float>(new[] { Rows, Classes });
        for (int row = 0; row < Rows; row++) y[row, row % Classes] = 1f;

        int LiveNeurons()
        {
            var parameters = network.Layers[0].GetParameters().ToArray();
            int width = parameters.Length / (InputDim + 1);
            return Enumerable.Range(0, width).Count(n => Enumerable.Range(0, InputDim).Any(i => parameters[i * width + n] != 0f));
        }

        var live = new List<int>();
        var kd = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
        {
            TeacherForward = input => Tensor(5, 1.0, input.Shape[0], Classes),
            SelfDistillationGenerations = 2,
            BatchSize = Rows,
            UseEarlyStopping = false,
            OnEpochComplete = (_, _) => live.Add(LiveNeurons()),
        };
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<float, Tensor<float>, Tensor<float>>(network,
                new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.01, MaxIterations = Epochs }))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(kd)
            .ConfigureModelCompressionStrategy(NeuronPruning(taylor: false, stepsBetween: 2));
        if (streaming)
            _ = await builder.ConfigureDataLoader(Streaming(x, y, Rows)).BuildAsync();
        else
            _ = await builder.BuildAsync(x, y);

        // An epoch is one step: a quarter goes after the first, another after the third. The second generation repeats that
        // from all 16 neurons.
        var generation = new[] { 12, 12, 8, 8, 8, 8 };
        Assert.Equal(generation.Concat(generation), live);
        Assert.Equal(InputDim * 8 + 8, Parameters(network.Layers[0]));
        Assert.Equal(network.Layers.Sum(Parameters), network.GetParameters().Length);
        AssertFinite(network.Predict(x));
        Assert.Null(network.PruningSchedule);
    });

    [Fact(Timeout = 120000)]
    public Task Slimming_keeps_what_the_zeroed_network_computes() => WithCpuEngine(() =>
    {
        // Dense -> BatchNorm -> Dense -> Dense: zeroing a neuron (and its BatchNorm channel) and then removing it, with
        // the next layer's input, must not change the network's output.
        var network = Chain(2, batchNorm: true);
        network.SetTrainingMode(false);
        var x = Tensor(5, 1.0, 8, InputDim);
        var schedule = new NetworkPruningSchedule<float>(
            new StructuredPruningStrategy<float>(StructuredPruningStrategy<float>.StructurePruningType.Neuron),
            new StructuredPruningOptions { TargetRatio = 0.5, ImportanceSteps = 1, PruningIterations = 1 });
        schedule.Attach(network);
        schedule.AfterOptimizerStep(network);
        Assert.Equal(1, schedule.Prunings);
        var zeroed = network.Predict(x).ToArray();
        int before = network.GetParameters().Length;

        schedule.Complete(network);

        var slimmed = network.Predict(x).ToArray();
        Assert.True(network.GetParameters().Length < before, "Slimming removed no parameters.");
        Assert.Equal(InputDim * 8 + 8, Parameters(network.Layers[0]));
        // The batch normalization keeps 8 channels: gamma and beta (trainable) plus its running mean and variance, which
        // ParameterCount carries as persistent buffers.
        var batchNorm = Assert.IsType<BatchNormalizationLayer<float>>(network.Layers[1]);
        Assert.Equal(2 * 8, batchNorm.TrainableParameterCount);
        Assert.Equal(2 * 8, batchNorm.GetRegisteredBuffers().Sum(buffer => buffer.Tensor.Length));
        Assert.Equal(4 * 8, Parameters(batchNorm));
        Assert.Equal(zeroed.Length, slimmed.Length);
        for (int i = 0; i < zeroed.Length; i++) Assert.Equal(zeroed[i], slimmed[i], 4);
        return Task.CompletedTask;
    });

    [Fact(Timeout = 120000)]
    public Task Layer_norm_chain_loses_its_features_as_soon_as_they_are_pruned() => WithCpuEngine(() =>
    {
        // Dense -> LayerNorm -> Dense -> Dense: the layer normalization normalizes the whole width, so removing features
        // changes what it computes; the chain loses them at each pruning, while training goes on, not when it ends.
        var network = Chain(6, layerNorm: true);
        var x = Tensor(7, 1.0, 8, InputDim);
        var schedule = new NetworkPruningSchedule<float>(
            new StructuredPruningStrategy<float>(StructuredPruningStrategy<float>.StructurePruningType.Neuron),
            new StructuredPruningOptions { TargetRatio = 0.5, ImportanceSteps = 1, StepsBetweenPrunings = 1, PruningIterations = 2 });
        schedule.Attach(network);

        schedule.AfterOptimizerStep(network);
        Assert.Equal(1, schedule.Prunings);
        Assert.Equal(InputDim * 12 + 12, Parameters(network.Layers[0]));
        Assert.Equal(2 * 12, Parameters(network.Layers[1]));
        Assert.Equal(12 * 8 + 8, Parameters(network.Layers[2]));
        Assert.Equal(network.Layers.Sum(Parameters), network.GetParameters().Length);
        AssertFinite(network.Predict(x));

        schedule.AfterOptimizerStep(network);
        schedule.Complete(network);
        Assert.Equal(InputDim * 8 + 8, Parameters(network.Layers[0]));
        Assert.Equal(2 * 8, Parameters(network.Layers[1]));
        Assert.Equal(8 * 4 + 4, Parameters(network.Layers[2]));
        Assert.Equal(new[] { 8, Classes }, network.Predict(x).Shape.ToArray());
        return Task.CompletedTask;
    });

    [Fact(Timeout = 120000)]
    public Task Attention_inner_width_is_removed_separately_from_its_embedding_width() => WithCpuEngine(() =>
    {
        // Two heads of width 4 over an embedding of 8. Removing head dimension 1 in both heads narrows the query, key and
        // value projections to 6 (the embedding stays 8) and changes the attention scale from 1/sqrt(4) to 1/sqrt(3); so
        // the slimmed layer computes what the zeroed layer computes with its queries scaled by sqrt(4)/sqrt(3).
        var layer = new MultiHeadAttentionLayer<float>(headCount: 2, headDimension: 4);
        layer.SetTrainingMode(false);
        var x = Tensor(8, 1.0, 1, 3, 8);
        _ = layer.Forward(x);
        layer.SetParameters(Random(9, layer.GetParameters().Length, 0.5));
        var prunable = (IChannelPrunableLayer<float>)layer;
        Assert.Equal(8, prunable.PrunableChannels);
        Assert.True(prunable.CanSlim);

        prunable.ZeroChannels(new[] { true, false, true, true });
        var query = prunable.ChannelWeights[0].Weight;
        var zeroedQuery = query.ToArray();
        float factor = (float)(2.0 / Math.Sqrt(3.0));
        zeroedQuery.Select(v => v * factor).ToArray().CopyTo(query.AsWritableSpan());
        AiDotNetEngine.Current.InvalidatePersistentTensor(query);
        var zeroed = layer.Forward(x).ToArray();
        zeroedQuery.CopyTo(query.AsWritableSpan());
        AiDotNetEngine.Current.InvalidatePersistentTensor(query);

        prunable.SlimChannels(new[] { 0, 2, 3 });

        Assert.Equal(6, prunable.PrunableChannels);
        Assert.Equal(new[] { 8, 6 }, prunable.ChannelWeights[0].Weight.Shape.ToArray());
        Assert.Equal(new[] { 6, 8 }, prunable.ChannelWeights[3].Weight.Shape.ToArray());
        Assert.Equal(3 * 8 * 6 + 6 * 8 + 8, Parameters(layer));
        var slimmed = layer.Forward(x).ToArray();
        Assert.Equal(zeroed.Length, slimmed.Length);
        for (int i = 0; i < zeroed.Length; i++) Assert.Equal(zeroed[i], slimmed[i], 4);
        return Task.CompletedTask;
    });

    [Theory(Timeout = 120000)]
    [InlineData(PositionalEncodingType.None)]
    [InlineData(PositionalEncodingType.Rotary)]
    public Task Attention_takes_its_removed_width_back_from_an_unpruned_copy(PositionalEncodingType encoding) => WithCpuEngine(() =>
    {
        MultiHeadAttentionLayer<float> Attention()
        {
            var created = new MultiHeadAttentionLayer<float>(headCount: 2, headDimension: 4);
            created.ConfigurePositionalEncoding(encoding);
            created.SetTrainingMode(false);
            _ = created.Forward(Tensor(8, 1.0, 1, 3, 8));
            created.SetParameters(Random(9, created.GetParameters().Length, 0.5));
            return created;
        }

        var x = Tensor(8, 1.0, 1, 3, 8);
        var original = Attention();
        var pruned = Attention();
        var expected = original.Forward(x).ToArray();
        ((IChannelPrunableLayer<float>)pruned).SlimChannels(new[] { 2, 3 });
        Assert.NotEqual(original.GetParameters().Length, pruned.GetParameters().Length);

        ((IChannelPrunableLayer<float>)pruned).RestoreChannels(original);

        Assert.Equal(original.GetParameters().ToArray(), pruned.GetParameters().ToArray());
        Assert.Equal(expected, pruned.Forward(x).ToArray());
        return Task.CompletedTask;
    });

    [Fact(Timeout = 120000)]
    public Task Rotary_attention_loses_whole_rotation_pairs_and_their_frequencies() => WithCpuEngine(() =>
    {
        // Two heads of width 4 with rotary positions: pairs (0,1) and (2,3) of each head turn at frequencies 1 and
        // 10000^(-1/2). Removing pair 0 keeps dimensions 2 and 3 turning at their own frequency, and the attention scale
        // goes from 1/sqrt(4) to 1/sqrt(2); so the slimmed layer computes what the zeroed layer computes with its
        // queries scaled by sqrt(4)/sqrt(2).
        var layer = new MultiHeadAttentionLayer<float>(headCount: 2, headDimension: 4);
        layer.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, ropeTheta: 10000.0, maxSequenceLength: 16);
        layer.SetTrainingMode(false);
        var x = Tensor(10, 1.0, 1, 5, 8);
        _ = layer.Forward(x);
        layer.SetParameters(Random(11, layer.GetParameters().Length, 0.5));
        var prunable = (IChannelPrunableLayer<float>)layer;
        Assert.Equal(2, prunable.ChannelUnit);
        Assert.True(prunable.CanSlim);
        Assert.Throws<ArgumentException>(() => prunable.SlimChannels(new[] { 1, 2 }));

        prunable.ZeroChannels(new[] { false, false, true, true });
        var query = prunable.ChannelWeights[0].Weight;
        var zeroedQuery = query.ToArray();
        float factor = (float)Math.Sqrt(2.0);
        zeroedQuery.Select(v => v * factor).ToArray().CopyTo(query.AsWritableSpan());
        AiDotNetEngine.Current.InvalidatePersistentTensor(query);
        var zeroed = layer.Forward(x).ToArray();
        zeroedQuery.CopyTo(query.AsWritableSpan());
        AiDotNetEngine.Current.InvalidatePersistentTensor(query);

        prunable.SlimChannels(new[] { 2, 3 });

        Assert.Equal(4, prunable.PrunableChannels);
        Assert.Equal(new[] { 8, 4 }, prunable.ChannelWeights[0].Weight.Shape.ToArray());
        var slimmed = layer.Forward(x).ToArray();
        Assert.Equal(zeroed.Length, slimmed.Length);
        for (int i = 0; i < zeroed.Length; i++) Assert.Equal(zeroed[i], slimmed[i], 4);

        // A clone keeps the rotary encoding and the pair it kept, so it rotates and computes the same way.
        var clone = Assert.IsType<MultiHeadAttentionLayer<float>>(layer.Clone());
        Assert.Equal(PositionalEncodingType.Rotary, clone.PositionalEncoding);
        Assert.Equal(layer.RopeTheta, clone.RopeTheta);
        clone.SetTrainingMode(false);
        var cloned = clone.Forward(x).ToArray();
        Assert.Equal(slimmed.Length, cloned.Length);
        for (int i = 0; i < slimmed.Length; i++) Assert.Equal(slimmed[i], cloned[i], 5);
        return Task.CompletedTask;
    });

    [Fact(Timeout = 120000)]
    public Task Rotary_attention_group_prunes_pairs_through_the_schedule() => WithCpuEngine(() =>
    {
        // The schedule scores and removes rotation pairs whole: half of each head's two pairs leaves width 2 per head.
        var attention = new MultiHeadAttentionLayer<float>(headCount: 2, headDimension: 4);
        attention.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, ropeTheta: 10000.0, maxSequenceLength: 16);
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 40,
            outputSize: 3,
            layers: new List<ILayer<float>>
            {
                new InputLayer<float>(40),
                new ReshapeLayer<float>(new[] { 5, 8 }),
                attention,
                new FlattenLayer<float>(),
                new DenseLayer<float>(3, activationFunction: new IdentityActivation<float>()),
            });
        var network = new NeuralNetwork<float>(arch);
        var x = Tensor(12, 1.0, 2, 40);
        _ = network.Predict(x);
        network.SetParameters(Random(13, network.GetParameters().Length, 0.5));
        var schedule = new NetworkPruningSchedule<float>(
            new StructuredPruningStrategy<float>(StructuredPruningStrategy<float>.StructurePruningType.Neuron),
            new StructuredPruningOptions { TargetRatio = 0.5, ImportanceSteps = 1, PruningIterations = 1 });
        schedule.Attach(network);
        schedule.AfterOptimizerStep(network);
        schedule.Complete(network);

        var prunable = (IChannelPrunableLayer<float>)attention;
        Assert.Equal(4, prunable.PrunableChannels);
        Assert.Equal(3 * 8 * 4 + 4 * 8 + 8, Parameters(attention));
        var prediction = network.Predict(x);
        Assert.Equal(new[] { 2, 3 }, prediction.Shape.ToArray());
        AssertFinite(prediction);
        return Task.CompletedTask;
    });

    [Fact(Timeout = 120000)]
    public Task Pruning_strategy_checks_its_settings_and_compresses_weight_vectors() => WithCpuEngine(() =>
    {
        Assert.Throws<ArgumentException>(() => new StructuredPruningOptions { TargetRatio = 1.0 }.Validate());
        Assert.Throws<ArgumentException>(() => new StructuredPruningOptions { ImportanceSteps = 0 }.Validate());
        Assert.Throws<ArgumentException>(() => new StructuredPruningOptions { ImportanceSteps = 10, StepsBetweenPrunings = 5 }.Validate());
        // A strategy that scores with gradients needs Taylor importance to receive them.
        Assert.Throws<ArgumentException>(() => new PruningCompressionStrategy<float>(new GradientPruningStrategy<float>()));

        var strategy = new PruningCompressionStrategy<float>(new MagnitudePruningStrategy<float>(),
            new StructuredPruningOptions { TargetRatio = 0.25 });
        var weights = new Vector<float>(new[] { 0.5f, -0.1f, 2f, 0.05f, -3f, 0.3f, 0.01f, 1f });
        var (packed, metadata) = strategy.Compress(weights);
        Assert.Equal(6, packed.Length);
        var restored = strategy.Decompress(packed, metadata).ToArray();
        Assert.Equal(new[] { 0.5f, -0.1f, 2f, 0f, -3f, 0.3f, 0f, 1f }, restored);
        Assert.True(strategy.GetCompressedSize(packed, metadata) > 0);
        return Task.CompletedTask;
    });

    private static NeuralNetworkArchitecture<float> ImageArchitecture()
        => new(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Deep, 0, 32, 32, 3, 0);

    [Theory(Timeout = 300000)]
    [InlineData(false)]
    [InlineData(true)]
    public Task SlimSam_slims_its_vit_alternately_while_distilling_from_sam(bool streaming) => WithCpuEngine(async () =>
    {
        // SlimSAM's recipe at a small size: start from a SAM-width ViT, distill its image embedding toward the SAM
        // teacher's, and prune the embedding width and then the bottlenecks by Taylor importance.
        var teacher = new SAM<float>(ImageArchitecture(), options: new SAMOptions
        {
            NumClasses = 1, EncoderDim = 32, EncoderDepth = 2, EncoderHeads = 2, GlobalAttentionBlocks = new[] { 1 },
        });
        var slimOptions = new SlimSAMOptions
        {
            EncoderDim = 32, MlpDim = 64, EncoderDepth = 2, EncoderHeads = 2, GlobalAttentionBlocks = new[] { 1 },
        };
        var student = new SlimSAM<float>(ImageArchitecture(), options: slimOptions);
        const int images = 4;
        var x = AiDotNetEngine.Current.TensorAddScalar(Tensor(5, 127.5, images, 3, 32, 32), 127.5f);
        var y = new Tensor<float>(new[] { images, 1, 32, 32 });
        var options = new StructuredPruningOptions
        {
            TargetRatio = 0.5, ImportanceSteps = 1, StepsBetweenPrunings = 2, PruningIterations = 2, UseTaylorImportance = true,
        };
        var kd = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
        {
            TeacherModel = teacher,
            FeatureLayerPairs = new Vector<string>(new[] { "image_encoder:image_encoder" }),
            FeatureWeight = 1.0,
            BatchSize = 2,
            Epochs = 4,
            FreezeTeacher = true,
            ValidateAfterEpoch = false,
            UseEarlyStopping = false,
        };
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(student,
                new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 1e-3, MaxIterations = 4 }))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(kd)
            .ConfigureModelCompressionStrategy(new PruningCompressionStrategy<float>(
                new StructuredPruningStrategy<float>(StructuredPruningStrategy<float>.StructurePruningType.Neuron, options), options));
        if (streaming)
            _ = await builder.ConfigureDataLoader(Streaming(x, y, 2)).BuildAsync();
        else
            _ = await builder.BuildAsync(x, y);

        // Head dimension 16 keeps 8 in both heads, so the embedding and attention widths are 16; the MLP keeps 32.
        var encoder = Assert.IsType<SamViTImageEncoder<float>>(student.Network.ImageEncoder);
        Assert.Equal((16, 16, 32), encoder.Widths);
        Assert.Equal(16, slimOptions.EncoderDim);
        Assert.Equal(32, slimOptions.MlpDim);
        using var tap = new DistillationFeatureTap<float>(copy: true);
        _ = student.Predict(x);
        var embedding = tap.Features["image_encoder"];
        Assert.Equal(teacher.Predict(x).Shape[0], embedding.Shape[0]);
        AssertFinite(embedding);
    });

    private static SAM<float> SmallSamTeacher() => new(ImageArchitecture(), options: new SAMOptions
    {
        NumClasses = 1, EncoderDim = 32, EncoderDepth = 2, EncoderHeads = 2, GlobalAttentionBlocks = new[] { 1 },
    });

    private static SlimSAMOptions SmallSlimOptions(int dim = 32, int mlp = 64) => new()
    {
        EncoderDim = dim, MlpDim = mlp, EncoderDepth = 2, EncoderHeads = 2, GlobalAttentionBlocks = new[] { 1 },
    };

    private static Tensor<float> SamImages(int images)
        => AiDotNetEngine.Current.TensorAddScalar(Tensor(5, 127.5, images, 3, 32, 32), 127.5f);

    /// <summary>The parameters of the ViT trunk the slimming narrows: patch projection, position table and blocks.</summary>
    private static long TrunkParameters(SamViTImageEncoder<float> encoder)
    {
        long count = encoder.PatchProjection.ParameterCount + encoder.PositionTable.ParameterCount;
        foreach (var block in encoder.Blocks)
        {
            count += block.Norm1.ParameterCount + block.Qkv.ParameterCount + block.Projection.ParameterCount
                + block.Norm2.ParameterCount + block.Mlp1.ParameterCount + block.Mlp2.ParameterCount
                + (block.RelativeHeight?.ParameterCount ?? 0) + (block.RelativeWidth?.ParameterCount ?? 0);
        }
        return count;
    }

    /// <summary>Mean squared error between the student's and the teacher's image embeddings: the feature
    /// distillation loss SlimSAM recovers with.</summary>
    private static double EmbeddingLoss(SlimSAM<float> student, SAM<float> teacher, Tensor<float> x)
    {
        Tensor<float> Embedding(Func<Tensor<float>> predict)
        {
            using var tap = new DistillationFeatureTap<float>(copy: true);
            _ = predict();
            return tap.Features["image_encoder"];
        }
        var s = Embedding(() => student.Predict(x)).ToArray();
        var t = Embedding(() => teacher.Predict(x)).ToArray();
        Assert.Equal(t.Length, s.Length);
        double sum = 0;
        for (int i = 0; i < s.Length; i++) sum += (s[i] - (double)t[i]) * (s[i] - t[i]);
        return sum / s.Length;
    }

    [Fact(Timeout = 300000)]
    public Task SlimSam_alternates_embedding_and_bottleneck_prunings_and_ends_at_the_target_ratio() => WithCpuEngine(() =>
    {
        // SlimSAM's alternate slimming: step 1 prunes the embedding width (bottlenecks untouched), step 2 the bottlenecks
        // (attention head dimensions and MLP width; embedding untouched), and so on, each kind reaching its share of the
        // target ratio. Four prunings: embedding, bottleneck, embedding, bottleneck.
        const double target = 0.5;
        var student = new SlimSAM<float>(ImageArchitecture(), options: SmallSlimOptions());
        var x = SamImages(2);
        _ = student.Predict(x);
        var encoder = Assert.IsType<SamViTImageEncoder<float>>(student.Network.ImageEncoder);
        Assert.Equal((32, 32, 64), encoder.Widths);
        long trunkBefore = TrunkParameters(encoder);

        var options = new StructuredPruningOptions
        {
            TargetRatio = target, ImportanceSteps = 1, StepsBetweenPrunings = 1, PruningIterations = 4,
        };
        var schedule = new NetworkPruningSchedule<float>(
            new StructuredPruningStrategy<float>(StructuredPruningStrategy<float>.StructurePruningType.Neuron, options), options);
        schedule.Attach(student);
        var widths = new List<(int Embedding, int Attention, int Mlp)>();
        for (int step = 0; step < 4; step++)
        {
            schedule.AfterOptimizerStep(student);
            Assert.Equal(step + 1, schedule.Prunings);
            widths.Add(encoder.Widths);
        }
        schedule.Complete(student);

        // Head dimension 16 at a quarter then half the target: 12 then 8 per head (two heads); the MLP 48 then 32.
        Assert.Equal(new[] { (24, 32, 64), (24, 24, 48), (16, 24, 48), (16, 16, 32) }, widths);

        // Every narrowed width ends at (1 - TargetRatio) of SAM's, so each trunk weight matrix keeps at most that share
        // of its parameters (a quarter of each width-by-width matrix): the trunk drops by at least TargetRatio.
        long trunkAfter = TrunkParameters(encoder);
        Assert.True(trunkAfter <= (1 - target) * trunkBefore, $"Trunk parameters {trunkBefore} -> {trunkAfter}.");

        // The slimmed model has exactly the parameters of a SlimSAM built at the pruned widths, and its options say so.
        var fresh = new SlimSAM<float>(ImageArchitecture(), options: SmallSlimOptions(16, 32));
        _ = fresh.Predict(x);
        Assert.Equal(TrunkParameters((SamViTImageEncoder<float>)fresh.Network.ImageEncoder), trunkAfter);
        Assert.Equal(fresh.GetParameterCount(), student.GetParameterCount());
        AssertFinite(student.Predict(x));
        return Task.CompletedTask;
    });

    [Fact(Timeout = 300000)]
    public Task SlimSam_recovery_distillation_lowers_the_loss_against_the_teacher() => WithCpuEngine(async () =>
    {
        var teacher = SmallSamTeacher();
        var student = new SlimSAM<float>(ImageArchitecture(), options: SmallSlimOptions());
        const int images = 4;
        var x = SamImages(images);
        var y = new Tensor<float>(new[] { images, 1, 32, 32 });

        KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>> Distill(int epochs) => new()
        {
            TeacherModel = teacher,
            FeatureLayerPairs = new Vector<string>(new[] { "image_encoder:image_encoder" }),
            FeatureWeight = 1.0,
            BatchSize = 2,
            Epochs = epochs,
            FreezeTeacher = true,
            ValidateAfterEpoch = false,
            UseEarlyStopping = false,
        };
        AdamWOptimizer<float, Tensor<float>, Tensor<float>> Optimizer(int steps) => new(student,
            new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 1e-3, MaxIterations = steps });

        // Both prunings inside one epoch of two steps: the embedding pruning after step 1, the bottleneck pruning after
        // step 2, the last step, so the model leaves training freshly pruned.
        var options = new StructuredPruningOptions
        {
            TargetRatio = 0.5, ImportanceSteps = 1, StepsBetweenPrunings = 1, PruningIterations = 2, UseTaylorImportance = true,
        };
        _ = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(Optimizer(2))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(Distill(1))
            .ConfigureModelCompressionStrategy(new PruningCompressionStrategy<float>(
                new StructuredPruningStrategy<float>(StructuredPruningStrategy<float>.StructurePruningType.Neuron, options), options))
            .BuildAsync(x, y);
        var encoder = Assert.IsType<SamViTImageEncoder<float>>(student.Network.ImageEncoder);
        Assert.Equal((16, 16, 32), encoder.Widths);
        double pruned = EmbeddingLoss(student, teacher, x);

        // Recovery: distill the slimmed student from SAM's image embedding.
        _ = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(Optimizer(8))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(Distill(4))
            .BuildAsync(x, y);
        Assert.Equal((16, 16, 32), encoder.Widths);
        double recovered = EmbeddingLoss(student, teacher, x);

        Assert.True(!double.IsNaN(pruned + recovered) && !double.IsInfinity(pruned + recovered), $"Losses {pruned} -> {recovered}.");
        Assert.True(recovered < pruned, $"Recovery distillation did not lower the embedding loss: {pruned} -> {recovered}.");
    });

    private static PruningCompressionStrategy<float> NeuronPruning(bool taylor, int stepsBetween = 1)
    {
        var options = new StructuredPruningOptions
        {
            TargetRatio = 0.5, ImportanceSteps = 1, StepsBetweenPrunings = stepsBetween, PruningIterations = 2, UseTaylorImportance = taylor,
        };
        return new PruningCompressionStrategy<float>(
            new StructuredPruningStrategy<float>(StructuredPruningStrategy<float>.StructurePruningType.Neuron, options), options);
    }

    private static void AssertHalfPruned(NeuralNetwork<float> network)
    {
        Assert.Equal(InputDim * 8 + 8, Parameters(network.Layers[0]));
        Assert.Equal(8 * 4 + 4, Parameters(network.Layers[1]));
        Assert.Equal(network.Layers.Sum(Parameters), network.GetParameters().Length);
        Assert.Null(network.PruningSchedule);
    }

    [Fact(Timeout = 120000)]
    public Task Taylor_prunings_training_did_not_reach_complete_without_gradients() => WithCpuEngine(() =>
    {
        // No gradients reach the schedule, so both Taylor prunings happen at completion: the second one has no
        // importance gathered since the first, and scores by magnitude instead of failing half-way.
        var network = Chain(1);
        var schedule = NeuronPruning(taylor: true).CreateSchedule();
        schedule.Attach(network);
        schedule.Complete(network);
        Assert.Equal(2, schedule.Prunings);
        AssertHalfPruned(network);
        AssertFinite(network.Predict(Tensor(3, 1.0, Rows, InputDim)));
        return Task.CompletedTask;
    });

    [Fact(Timeout = 120000)]
    public Task Taylor_pruning_after_one_in_training_completes_the_rest() => WithCpuEngine(async () =>
    {
        // The first Taylor pruning happens at step 1; the second is far beyond training, so it happens at completion.
        var network = Chain(1);
        var x = Tensor(3, 1.0, Rows, InputDim);
        var y = Tensor(4, 1.0, Rows, Classes);
        _ = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<float, Tensor<float>, Tensor<float>>(network,
                new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.01, MaxIterations = 2 }))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureModelCompressionStrategy(NeuronPruning(taylor: true, stepsBetween: 100000))
            .ConfigureDataLoader(Streaming(x, y, 4))
            .BuildAsync();
        AssertHalfPruned(network);
    });

    private sealed class ThrowingTrainEnd : ITrainingCallback<float>
    {
        public void OnTrainBegin(TrainingProgress<float> progress) { }
        public bool OnEpochEnd(TrainingProgress<float> progress) => true;
        public void OnTrainEnd(TrainingProgress<float> progress) => throw new InvalidOperationException("train end failed");
    }

    [Fact(Timeout = 120000)]
    public Task A_throwing_train_end_callback_leaves_no_schedule_on_the_network() => WithCpuEngine(async () =>
    {
        var network = Chain(1);
        var x = Tensor(3, 1.0, Rows, InputDim);
        var y = Tensor(4, 1.0, Rows, Classes);
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<float, Tensor<float>, Tensor<float>>(network,
                new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.01, MaxIterations = 2 }))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureModelCompressionStrategy(NeuronPruning(taylor: false))
            .ConfigureTrainingCallback(new ThrowingTrainEnd());
        var error = await Assert.ThrowsAnyAsync<Exception>(() => builder.BuildAsync(x, y));
        Assert.Contains("train end failed", error.ToString());
        Assert.Null(network.PruningSchedule);
    });

    [Fact(Timeout = 120000)]
    public Task Data_parallel_build_prunes_the_replicated_network() => WithCpuEngine(async () =>
    {
        var network = Chain(1);
        var x = Tensor(3, 1.0, Rows, InputDim);
        var y = Tensor(4, 1.0, Rows, Classes);
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<float, Tensor<float>, Tensor<float>>(network,
                new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.01, MaxIterations = Epochs }))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureModelCompressionStrategy(NeuronPruning(taylor: false))
            .ConfigureDistributedTraining(new InMemoryCommunicationBackend<float>(rank: 0, worldSize: 1), DistributedStrategy.DDP)
            .BuildAsync(x, y);
        var ddp = Assert.IsAssignableFrom<IShardedModel<float, Tensor<float>, Tensor<float>>>(result.Model);
        var built = Assert.IsAssignableFrom<NeuralNetwork<float>>(ddp.WrappedModel);
        AssertHalfPruned(built);
        AssertFinite(result.Predict(x));
    });

    [Fact(Timeout = 120000)]
    public Task Streaming_resume_with_pruning_is_refused() => WithCpuEngine(async () =>
    {
        var directory = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "aidotnet-pruning-resume-" + Guid.NewGuid().ToString("N"));
        try
        {
            var x = Tensor(3, 1.0, Rows, InputDim);
            var y = Tensor(4, 1.0, Rows, Classes);
            async Task Train(bool prune)
            {
                var network = Chain(1);
                var checkpoints = new CheckpointManager<float, Tensor<float>, Tensor<float>>(directory);
                checkpoints.ConfigureAutoCheckpointing(saveFrequency: 1, keepLast: 2, saveOnImprovement: false);
                var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(network)
                    .ConfigureOptimizer(new AdamOptimizer<float, Tensor<float>, Tensor<float>>(network,
                        new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.01, MaxIterations = 2 }))
                    .ConfigureCompilation(CompilationOptions.Eager)
                    .ConfigureCheckpointManager(checkpoints);
                if (prune) builder = builder.ConfigureModelCompressionStrategy(NeuronPruning(taylor: false));
                _ = await builder.ConfigureDataLoader(Streaming(x, y, 4), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                {
                    Seed = 7, MaxSteps = 2, ResumeFromLatestCheckpoint = true,
                }).BuildAsync();
                if (prune) Assert.Null(network.PruningSchedule);
            }

            await Train(prune: false);
            // A checkpoint records no pruning progress: resuming would restart the schedule over trained weights.
            var error = await Assert.ThrowsAsync<InvalidOperationException>(() => Train(prune: true));
            Assert.Contains("pruning", error.Message, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            if (System.IO.Directory.Exists(directory)) System.IO.Directory.Delete(directory, recursive: true);
        }
    });

    [Fact(Timeout = 120000)]
    public Task Weight_vector_scoring_follows_the_strategy_and_keeps_exact_values() => WithCpuEngine(() =>
    {
        // Taylor scoring of a vector is |w·g| and needs matching gradients; tensors must match in shape, not only size.
        var taylorOptions = new StructuredPruningOptions { UseTaylorImportance = true };
        var taylor = new StructuredPruningStrategy<float>(StructuredPruningStrategy<float>.StructurePruningType.Neuron, taylorOptions);
        var scores = taylor.ComputeImportanceScores(new Vector<float>(new[] { 2f, -3f, 4f }), new Vector<float>(new[] { 0.5f, 2f, -0.25f }));
        Assert.Equal(new[] { 1f, 6f, 1f }, scores.ToArray());
        Assert.Throws<ArgumentException>(() => taylor.ComputeImportanceScores(new Vector<float>(new[] { 1f, 2f })));
        Assert.Throws<ArgumentException>(() => taylor.ComputeImportanceScores(new Vector<float>(new[] { 1f, 2f }), new Vector<float>(new[] { 1f })));
        Assert.Throws<ArgumentException>(() => taylor.ComputeImportanceScores(Tensor(1, 1.0, 2, 3), Tensor(2, 1.0, 3, 2)));

        // Standalone compression has no gradients: a Taylor strategy falls back to magnitude there.
        var compressed = new PruningCompressionStrategy<float>(taylor, new StructuredPruningOptions { UseTaylorImportance = true, TargetRatio = 0.5 })
            .Compress(new Vector<float>(new[] { 0.1f, -5f, 0.2f, 3f }));
        Assert.Equal(new[] { -5f, 3f }, compressed.compressedWeights.ToArray());

        // Values are copied, not round-tripped through double.
        const decimal precise = 0.12345678901234567890123456789m;
        var exact = new PruningCompressionStrategy<decimal>(new MagnitudePruningStrategy<decimal>(), new StructuredPruningOptions { TargetRatio = 0.5 });
        var (packed, metadata) = exact.Compress(new Vector<decimal>(new[] { precise, 0.0000001m }));
        Assert.Equal(precise, packed[0]);
        Assert.Equal(new[] { precise, 0m }, exact.Decompress(packed, metadata).ToArray());
        return Task.CompletedTask;
    });

    [Fact(Timeout = 120000)]
    public Task Filter_scoring_ranks_channels_by_their_own_weights() => WithCpuEngine(() =>
    {
        // Two filters along axis 0 with weights 1 and 10: filter scoring ranks the rows, so filter 1 scores higher.
        var weight = new Tensor<float>(new[] { 2, 3 }, new Vector<float>(new[] { 1f, 1f, 1f, 10f, 10f, 10f }));
        var filter = new StructuredPruningStrategy<float>(StructuredPruningStrategy<float>.StructurePruningType.Filter);
        var scores = ChannelSlicing.Scores(filter, new ChannelWeight<float>(weight, 0), null, 2);
        Assert.True(scores[1] > scores[0] * 5, $"Filter scores {scores[0]}, {scores[1]}.");
        var neuron = new StructuredPruningStrategy<float>(StructuredPruningStrategy<float>.StructurePruningType.Neuron);
        var neuronScores = ChannelSlicing.Scores(neuron, new ChannelWeight<float>(weight, 0), null, 2);
        Assert.True(neuronScores[1] > neuronScores[0] * 5, $"Neuron scores {neuronScores[0]}, {neuronScores[1]}.");
        return Task.CompletedTask;
    });

    [Fact(Timeout = 120000)]
    public Task Architecture_clone_of_pruned_rotary_attention_has_the_pruned_widths() => WithCpuEngine(() =>
    {
        var layer = new MultiHeadAttentionLayer<float>(headCount: 2, headDimension: 4);
        layer.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, ropeTheta: 10000.0, maxSequenceLength: 16);
        layer.SetTrainingMode(false);
        var x = Tensor(10, 1.0, 1, 5, 8);
        _ = layer.Forward(x);
        ((IChannelPrunableLayer<float>)layer).SlimChannels(new[] { 2, 3 });

        var clone = Assert.IsType<MultiHeadAttentionLayer<float>>(layer.Clone(CloneOptions.Architecture));
        Assert.Equal(layer.ParameterCount, clone.ParameterCount);
        Assert.Equal(new[] { 8, 4 }, ((IChannelPrunableLayer<float>)clone).ChannelWeights[0].Weight.Shape.ToArray());
        clone.SetTrainingMode(false);
        var output = clone.Forward(x);
        Assert.Equal(new[] { 1, 5, 8 }, output.Shape.ToArray());
        AssertFinite(output);

        var encoder = new TransformerEncoderBlock<float>(hiddenSize: 8, numHeads: 2, ffnDim: 16);
        _ = encoder.Forward(x);
        var hosted = Assert.IsType<MultiHeadAttentionLayer<float>>(encoder.AttentionLayer);
        hosted.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, ropeTheta: 10000.0, maxSequenceLength: 16);
        ((IChannelPrunableLayer<float>)hosted).SlimChannels(new[] { 2, 3 });
        var encoderClone = Assert.IsType<TransformerEncoderBlock<float>>(encoder.Clone(CloneOptions.Architecture));
        Assert.Equal(encoder.ParameterCount, encoderClone.ParameterCount);
        encoderClone.SetTrainingMode(false);
        AssertFinite(encoderClone.Forward(x));
        return Task.CompletedTask;
    });

    private sealed class BestTrackingAdam : AdamOptimizer<float, Tensor<float>, Tensor<float>>
    {
        public BestTrackingAdam(NeuralNetwork<float> network)
            : base(network, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { MaxIterations = 1 })
        {
        }

        public void Evaluate(IFullModel<float, Tensor<float>, Tensor<float>> solution, float fitness,
            ref OptimizationStepData<float, Tensor<float>, Tensor<float>> best)
            => UpdateBestSolution(new OptimizationStepData<float, Tensor<float>, Tensor<float>> { Solution = solution, FitnessScore = fitness }, ref best);
    }

    [Fact(Timeout = 120000)]
    public Task A_diverged_step_after_the_last_pruning_never_becomes_the_best() => WithCpuEngine(() =>
    {
        var network = Chain(1);
        var optimizer = new BestTrackingAdam(network);
        var best = new OptimizationStepData<float, Tensor<float>, Tensor<float>>();
        var beforePruning = Chain(2);
        optimizer.Evaluate(beforePruning, 1f, ref best);
        Assert.Same(beforePruning, best.Solution);

        // The restart takes the next finite step only: a NaN step keeps the finite best and leaves the restart pending.
        optimizer.RestartBestSolutionTracking();
        optimizer.Evaluate(Chain(3), float.NaN, ref best);
        Assert.Same(beforePruning, best.Solution);
        Assert.False(float.IsNaN(best.FitnessScore));
        Assert.True(optimizer.RestartRefusedNonFiniteCandidate);
        var afterPruning = Chain(4);
        optimizer.Evaluate(afterPruning, 5f, ref best);
        Assert.Same(afterPruning, best.Solution);
        Assert.False(optimizer.RestartRefusedNonFiniteCandidate);

        // No finite step after the last pruning: the build completes the pruning and then fails explicitly rather than
        // returning the stale (unpruned) best.
        optimizer.RestartBestSolutionTracking();
        optimizer.Evaluate(Chain(5), float.PositiveInfinity, ref best);
        var schedule = NeuronPruning(taylor: false).CreateSchedule();
        schedule.Attach(network);
        var finish = typeof(AiModelBuilder<float, Tensor<float>, Tensor<float>>).GetMethod("FinishConfiguredPruning",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("The builder finishes a configured pruning.");
        var error = Assert.Throws<System.Reflection.TargetInvocationException>(() => finish.Invoke(
            new AiModelBuilder<float, Tensor<float>, Tensor<float>>(), new object?[] { schedule, network, best.Solution, optimizer }));
        var failure = Assert.IsType<InvalidOperationException>(error.InnerException);
        Assert.Contains("diverged", failure.Message);
        AssertHalfPruned(network);
        return Task.CompletedTask;
    });

    private const int Vocab = 11, Sequence = 7, Sequences = 8;

    private static NeuralNetwork<float> TokenModel()
    {
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: Sequence,
            outputSize: Vocab,
            layers: new List<ILayer<float>>
            {
                new EmbeddingLayer<float>(Vocab, 8),
                new DenseLayer<float>(8, activationFunction: new SiLUActivation<float>()),
                new DenseLayer<float>(Vocab, activationFunction: new IdentityActivation<float>()),
            });
        return new NeuralNetwork<float>(arch, lossFunction: new CrossEntropyLoss<float>());
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public Task Failed_auxiliary_objective_setup_leaves_no_multi_token_heads(bool streaming) => WithCpuEngine(async () =>
    {
        var rng = RandomHelper.CreateSeededRandom(11);
        var x = new Tensor<float>(new[] { Sequences, Sequence });
        for (int b = 0; b < Sequences; b++)
            for (int t = 0; t < Sequence; t++) x[b, t] = rng.Next(Vocab);
        var y = new Tensor<float>(new[] { Sequences, Sequence, Vocab });
        var teacher = TokenModel();
        var student = TokenModel();
        _ = teacher.Predict(x);
        _ = student.Predict(x);
        int ownParameters = student.GetParameters().Length;

        Task Build(IDistillationStrategy<float> strategy)
        {
            var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(student)
                .ConfigureOptimizer(new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(student,
                    new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.02, MaxIterations = 1 }))
                .ConfigureCompilation(CompilationOptions.Eager)
                .ConfigureKnowledgeDistillation(new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
                {
                    TeacherModel = teacher, Strategy = strategy, BatchSize = 4, Epochs = 1, FreezeTeacher = true,
                    ValidateAfterEpoch = false, UseEarlyStopping = false,
                    MultiTokenLookaheadSteps = 2, MultiTokenLossWeight = 0.3, DiscardAuxiliaryHeadsOnExport = true,
                });
            return streaming ? builder.ConfigureDataLoader(Streaming(x, y, 4)).BuildAsync() : builder.BuildAsync(x, y);
        }

        // The prompt-in-the-loop objective needs a SAM-family student: its setup fails after the heads are attached.
        await Assert.ThrowsAsync<NotSupportedException>(() => Build(new PromptInTheLoopDistillationStrategy<float>()));
        Assert.Empty(student.AttachedAuxiliaryTrainingHeads);
        Assert.Equal(ownParameters, student.GetParameters().Length);
        Assert.All(student.Layers.OfType<LayerBase<float>>(), layer => Assert.Null(layer.ForwardTap));

        // The student is as it was: a second build attaches, trains and discards the heads again.
        await Build(new TaidAdaptiveDistillationStrategy<float>());
        Assert.Empty(student.AttachedAuxiliaryTrainingHeads);
        Assert.Equal(ownParameters, student.GetParameters().Length);
    });
}

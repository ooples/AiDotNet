using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Configuration;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Inference;
using AiDotNet.Interfaces;
using AiDotNet.LoRA;
using AiDotNet.LoRA.Adapters;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Preprocessing;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.LoRA;

/// <summary>
/// LoRA on the projections inside a Llama-style decoder block: what is adapted, what trains, and that merging, saving and
/// cloning keep the model the training produced.
/// </summary>
public class DecoderBlockLoRATests
{
    private const int Vocab = 24, Hidden = 16, Heads = 4, KeyValueHeads = 2, Ffn = 20, Steps = 6, Rank = 2;

    public static IEnumerable<object[]> Kinds => Enum.GetValues(typeof(LoRAAdapterKind)).Cast<object>().Select(kind => new[] { kind });

    private static NeuralNetwork<double> Decoder(bool gated = true, bool projectionBias = false)
    {
        var layers = new List<ILayer<double>> { new EmbeddingLayer<double>(Vocab, Hidden) };
        for (int i = 0; i < 2; i++)
        {
            var attention = new GroupedQueryAttentionLayer<double>(Steps, Hidden, Heads, KeyValueHeads,
                useProjectionBias: projectionBias, useCausalMask: true);
            attention.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, 10000.0, Steps);
            layers.Add(new PreLNTransformerBlock<double>(Hidden, Ffn, attention, new SiLUActivation<double>(), gated, 1e-5));
        }

        layers.Add(new RMSNormalizationLayer<double>(Hidden, 1e-5));
        layers.Add(new DenseLayer<double>(Vocab, activationFunction: new IdentityActivation<double>()));
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.TextGeneration,
            NetworkComplexity.Simple, inputSize: 1, outputSize: Vocab, layers: layers);
        var network = new NeuralNetwork<double>(architecture,
            new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.02 }),
            new CrossEntropyWithLogitsLoss<double>());
        network.Predict(Tokens());
        // Weights that are the same in every run and large enough to make a wrong formula show.
        for (int i = 0; i < network.Layers.Count; i++)
        {
            var values = network.Layers[i].GetParameters();
            for (int j = 0; j < values.Length; j++) values[j] = network.Layers[i] is RMSNormalizationLayer<double> ? 1.0 : 0.3 * Math.Sin((j + 1) * (1.7 + i));
            network.Layers[i].SetParameters(values);
        }

        network.SetTrainingMode(false);
        return network;
    }

    private static Tensor<double> Tokens() => new([1, Steps], new Vector<double>([3.0, 7, 1, 19, 5, 11]));

    private static Tensor<double> Targets()
    {
        var target = new Tensor<double>([1, Steps, Vocab]);
        int[] next = [7, 1, 19, 5, 11, 2];
        for (int t = 0; t < Steps; t++) target[0, t, next[t]] = 1.0;
        return target;
    }

    private static void Adapt(NeuralNetwork<double> network, DefaultLoRAConfiguration<double> configuration)
    {
        for (int i = 0; i < network.Layers.Count; i++) network.Layers[i] = configuration.ApplyLoRA(network.Layers[i]);
    }

    private static DefaultLoRAConfiguration<double> AllProjections(LoRAAdapterKind kind) => new(Rank, 4)
    {
        AdapterKind = kind,
        TargetModules = new[] { "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj" }
    };

    private static double[] Output(NeuralNetwork<double> network)
    {
        network.SetTrainingMode(false);
        return network.Predict(Tokens()).ToArray();
    }

    private static void Train(NeuralNetwork<double> network, int steps = 3)
    {
        network.SetTrainingMode(true);
        for (int i = 0; i < steps; i++) network.Train(Tokens(), Targets());
        network.SetTrainingMode(false);
    }

    private static double Largest(double[] a, double[] b)
    {
        Assert.Equal(a.Length, b.Length);
        return a.Zip(b, (x, y) => Math.Abs(x - y)).Max();
    }

    private static List<ILoRAAdapter<double>> Adapters(NeuralNetwork<double> network)
        => network.Layers.SelectMany(LoRAAdapterSlots.In).Select(slot => slot.Get()).OfType<ILoRAAdapter<double>>().ToList();

    // Every weight the pretrained model came with, wherever the adapters moved it.
    private static List<double[]> PretrainedWeights(NeuralNetwork<double> network)
    {
        var weights = new List<double[]> { network.Layers[0].GetParameters().ToArray() };
        foreach (var block in network.Layers.OfType<PreLNTransformerBlock<double>>())
        {
            weights.Add(block.Norm1.GetParameters().ToArray());
            weights.Add(block.Norm2.GetParameters().ToArray());
            foreach (var slot in LoRAAdapterSlots.In<double>(block))
            {
                var layer = slot.Get();
                weights.Add(((layer as ILoRAAdapter<double>)?.BaseLayer ?? layer).GetParameters().ToArray());
            }
        }

        weights.Add(network.Layers[^2].GetParameters().ToArray());
        weights.Add(network.Layers[^1].GetParameters().ToArray());
        return weights;
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Kinds))]
    public async Task EveryKind_StartsAsTheBaseModel_TrainsOnlyItsOwnWeights_AndSurvivesSaveCloneAndMerge(LoRAAdapterKind kind)
    {
        await Task.Yield();
        var network = Decoder();
        var original = Output(network);
        var pretrained = PretrainedWeights(network);

        Adapt(network, AllProjections(kind));
        Assert.Equal(14, Adapters(network).Count);
        // QLoRA rounds the base weights to 4 bits, so only it may differ from the original before training.
        double atStart = Largest(original, Output(network));
        if (kind == LoRAAdapterKind.QLoRA) Assert.InRange(atStart, 1e-9, 2.0);
        else Assert.True(atStart < 1e-9, $"The untrained adapters moved the output by {atStart}.");

        var beforeTraining = Output(network);
        Train(network);
        var trained = Output(network);
        Assert.True(Largest(beforeTraining, trained) > 1e-4, "Training changed nothing.");
        var after = PretrainedWeights(network);
        for (int i = 0; i < pretrained.Count; i++)
            Assert.True(Largest(pretrained[i], after[i]) == 0, $"Training moved pretrained weight group {i}.");

        // Save and load into a network that has never seen an adapter.
        var loaded = Decoder();
        byte[] file = network.Serialize();
        // The file holds the frozen weights once, after the block's description, not inside the description as well.
        var block = (LayerBase<double>)network.Layers[1];
        int frozen = LoRAAdapterSlots.In<double>(block).Sum(slot => (int)((ILoRAAdapter<double>)slot.Get()).BaseLayer.ParameterCount);
        int described = AiDotNet.Serialization.NestedLayerValues.Describe(block).Values.Sum(text => text.Length);
        Assert.True(described + frozen * sizeof(double) < block.GetMetadata().Values.Sum(text => text.Length), "The description repeats the weights.");
        loaded.Deserialize(file);
        Assert.Equal(14, Adapters(loaded).Count);
        Assert.All(Adapters(loaded), adapter => Assert.Equal(Adapters(network)[0].GetType(), adapter.GetType()));
        Assert.True(Largest(trained, Output(loaded)) < 1e-9, $"Reloading moved the output by {Largest(trained, Output(loaded))}.");

        var clone = (NeuralNetwork<double>)network.Clone();
        Assert.True(Largest(trained, Output(clone)) < 1e-9, $"Cloning moved the output by {Largest(trained, Output(clone))}.");

        // What was frozen before saving is still frozen: further training leaves the pretrained weights alone.
        Train(loaded);
        Assert.True(Largest(trained, Output(loaded)) > 1e-5, "The reloaded model does not train.");
        var reloadedAfter = PretrainedWeights(loaded);
        for (int i = 0; i < pretrained.Count; i++)
            Assert.True(Largest(pretrained[i], reloadedAfter[i]) == 0, $"Training the reloaded model moved pretrained weight group {i}.");

        Assert.True(LoRAAdapterMerger.HasAdapters(network));
        Assert.Equal(14, LoRAAdapterMerger.MergeInPlace(network));
        Assert.False(LoRAAdapterMerger.HasAdapters(network));
        Assert.True(Largest(trained, Output(network)) < 1e-6, $"Merging moved the output by {Largest(trained, Output(network))}.");
    }

    [Fact(Timeout = 120000)]
    public async Task TargetModules_AdaptsOnlyTheNamedProjections()
    {
        await Task.Yield();
        var network = Decoder();
        Adapt(network, new DefaultLoRAConfiguration<double>(Rank) { TargetModules = new[] { "q_proj", "v_proj", "up_proj" } });

        var adapted = LoRAAdapterSlots.In(network.Layers[1]).Where(slot => slot.Get() is ILoRAAdapter<double>).Select(slot => slot.Module);
        Assert.Equal(new[] { "q_proj", "v_proj", "up_proj" }, adapted);
        Assert.DoesNotContain(network.Layers, layer => layer is ILoRAAdapter<double>);

        var pretrained = PretrainedWeights(network);
        Train(network);
        Assert.All(pretrained.Zip(PretrainedWeights(network), Largest), difference => Assert.Equal(0, difference));
    }

    [Fact(Timeout = 120000)]
    public async Task TargetModules_RejectsNamesThatDoNotExist()
    {
        await Task.Yield();
        var configuration = new DefaultLoRAConfiguration<double>(Rank);
        Assert.Throws<ArgumentException>(() => configuration.TargetModules = new[] { "q_proj", "w_proj" });
        Assert.Throws<ArgumentException>(() => configuration.TargetModules = Array.Empty<string>());
    }

    [Fact(Timeout = 120000)]
    public async Task WithoutTargetModules_TheTokenEmbeddingGetsNoAdapter()
    {
        await Task.Yield();
        var network = Decoder();
        var configuration = new DefaultLoRAConfiguration<double>(Rank);
        Assert.False(configuration.IsLoRATarget(network.Layers[0]));
        var embedding = network.Layers[0].GetParameters().ToArray();

        Adapt(network, configuration);

        Assert.IsType<EmbeddingLayer<double>>(network.Layers[0]);
        Assert.IsType<StandardLoRAAdapter<double>>(network.Layers[^1]);
        Assert.Equal(14, Adapters(network).Count);
        Train(network);
        Assert.Equal(embedding, network.Layers[0].GetParameters().ToArray());
    }

    [Theory(Timeout = 120000)]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public async Task AdaptedWeights_MatchThePeftFormula(bool gated, bool projectionBias)
    {
        // PEFT: W' = W + (alpha / r) * B A, here in this library's [in, out] order as A B. The reference model gets W'
        // written into its plain weights, so attention and the activated feed-forward run without any adapter code.
        await Task.Yield();
        const double alpha = 6;
        var network = Decoder(gated, projectionBias);
        var reference = Decoder(gated, projectionBias);
        Adapt(network, new DefaultLoRAConfiguration<double>(Rank, alpha) { AdapterKind = LoRAAdapterKind.LoRA });
        LoRAAdapterMerger.MergeInPlace(network);
        Adapt(network, AllProjectionsAlpha(alpha));

        foreach (var (adaptedLayer, plainLayer) in network.Layers.Zip(reference.Layers, (a, b) => (a, b)))
        {
            foreach (var (slot, plain) in LoRAAdapterSlots.In(adaptedLayer).Zip(LoRAAdapterSlots.In(plainLayer), (a, b) => (a, b)))
            {
                var adapter = (StandardLoRAAdapter<double>)slot.Get();
                var factors = adapter.LoRALayer.GetParameters();
                for (int i = 0; i < factors.Length; i++) factors[i] = 0.2 * Math.Cos(i + 1.0);
                adapter.LoRALayer.SetParameters(factors);

                var projection = plain.Get();
                var weights = Assert.IsType<Tensor<double>>(projection.GetWeights());
                var a = adapter.LoRALayer.GetMatrixA();
                var b = adapter.LoRALayer.GetMatrixB();
                var values = projection.GetParameters();
                int outputs = weights.Shape[1];
                for (int row = 0; row < weights.Shape[0]; row++)
                    for (int column = 0; column < outputs; column++)
                        for (int r = 0; r < Rank; r++)
                            values[row * outputs + column] += alpha / Rank * a[row, r] * b[r, column];
                projection.SetParameters(values);
                plain.Replace(projection);
            }
        }

        double difference = Largest(Output(reference), Output(network));
        Assert.True(difference < 1e-9, $"The adapted model is {difference} away from the reference.");
    }

    private static DefaultLoRAConfiguration<double> AllProjectionsAlpha(double alpha) => new(Rank, alpha)
    {
        TargetModules = AllProjections(LoRAAdapterKind.LoRA).TargetModules
    };

    [Fact(Timeout = 120000)]
    public async Task LoRAPlusAndQLoRA_KeepTheirSettingsWhenReloaded()
    {
        await Task.Yield();
        var plus = Decoder();
        var configuration = AllProjections(LoRAAdapterKind.LoRAPlus);
        configuration.LearningRateRatio = 8;
        Adapt(plus, configuration);
        var loadedPlus = Decoder();
        loadedPlus.Deserialize(plus.Serialize());
        Assert.Equal(14, Adapters(loadedPlus).Count);
        Assert.All(Adapters(loadedPlus), adapter =>
        {
            Assert.Equal(8, ((LoRAPlusAdapter<double>)adapter).LearningRateRatio);
            Assert.Equal(8, ((LoRAPlusAdapter<double>)adapter).LoRALayer.FactorBLearningRateScale);
        });

        var dense = new DenseLayer<double>(Hidden, activationFunction: new IdentityActivation<double>());
        dense.ResolveFromShape([Hidden]);
        var quantized = Decoder();
        Adapt(quantized, new DefaultLoRAConfiguration<double>(Rank, loraAdapter: new QLoRAAdapter<double>(
            dense, Rank, quantizationType: QLoRAAdapter<double>.QuantizationType.INT4, useDoubleQuantization: false, quantizationBlockSize: 32)));
        var loadedQuantized = Decoder();
        loadedQuantized.Deserialize(quantized.Serialize());
        Assert.Equal(14, Adapters(loadedQuantized).Count);
        Assert.All(Adapters(loadedQuantized), adapter =>
        {
            var qlora = (QLoRAAdapter<double>)adapter;
            Assert.Equal(QLoRAAdapter<double>.QuantizationType.INT4, qlora.Quantization);
            Assert.False(qlora.UsesDoubleQuantization);
            Assert.Equal(32, qlora.BlockSize);
        });
    }

    [Fact(Timeout = 120000)]
    public async Task VeRA_TrainsTwoVectorsPerProjection()
    {
        // Kopiczko et al. 2024: a rank-sized and an output-sized vector per layer; the matrices are shared and frozen.
        await Task.Yield();
        var network = Decoder();
        Adapt(network, AllProjections(LoRAAdapterKind.VeRA));
        Assert.All(Adapters(network), adapter =>
            Assert.Equal(Rank + adapter.BaseLayer.GetOutputShape()[^1], adapter.ParameterCount));
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task OneAdaptedAttention_LeavesTheWholeModelWithoutAKeyValueCache(bool adapted)
    {
        // Decoding with a cache feeds one token at a time; an attention without one would see only that token.
        await Task.Yield();
        var network = Decoder();
        if (adapted) network.Layers[1] = AllProjections(LoRAAdapterKind.LoRA).ApplyLoRA(network.Layers[1]);
        var (optimized, _) = new InferenceOptimizer<double>(new InferenceOptimizationConfig
        {
            EnableKVCache = true, AttentionMasking = AttentionMaskingMode.Causal
        }).OptimizeForInference(network, cloneModel: true);
        Assert.Equal(adapted ? 2 : 0, optimized.Layers.OfType<PreLNTransformerBlock<double>>()
            .Count(block => block.AttentionLayer is GroupedQueryAttentionLayer<double>));
    }

    [Fact(Timeout = 120000)]
    public async Task FreezingALayer_ReachesWhatTrainingCollects_TheLayoutAndAClone()
    {
        await Task.Yield();
        var layers = Decoder().Layers;
        int before = TapeTrainingStep<double>.CollectParameters(layers, 7).Count;
        var embedding = (EmbeddingLayer<double>)layers[0];
        Assert.Same(embedding, AllProjections(LoRAAdapterKind.LoRA).ApplyLoRA(embedding));
        Assert.Equal(before - 1, TapeTrainingStep<double>.CollectParameters(layers, 7).Count);
        Assert.Equal(AiDotNet.Models.Parameters.ParameterSlotRole.Frozen, Assert.Single(embedding.GetParameterLayout()).Role);
        Assert.True(((LayerBase<double>)embedding.Clone()).OwnParametersFrozen);
    }

    [Fact(Timeout = 120000)]
    public async Task AttentionOfAnotherKind_GetsNoAdapter_AndTheBlockReloads()
    {
        await Task.Yield();
        static NeuralNetwork<double> Classic()
        {
            var block = new PreLNTransformerBlock<double>(Hidden, Ffn, new MultiHeadAttentionLayer<double>(Heads, Hidden / Heads));
            var network = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
                NeuralNetworkTaskType.TextGeneration, NetworkComplexity.Simple, inputSize: 1, outputSize: Vocab,
                layers: new List<ILayer<double>> { new EmbeddingLayer<double>(Vocab, Hidden), block, new DenseLayer<double>(Vocab) }));
            network.Predict(Tokens());
            return network;
        }

        var network = Classic();
        Adapt(network, new DefaultLoRAConfiguration<double>(Rank) { AdapterKind = LoRAAdapterKind.QLoRA });
        Assert.Equal(2, Adapters(network).Count);
        var loaded = Classic();
        loaded.Deserialize(network.Serialize());
        Assert.Equal(2, Adapters(loaded).Count);
        Assert.IsType<QLoRAAdapter<double>>(loaded.Layers[^1]);
        Assert.True(Largest(Output(network), Output(loaded)) < 1e-12);
    }

    [Fact(Timeout = 120000)]
    public async Task ASavedBlockWithMissingFrozenWeights_IsRefused()
    {
        await Task.Yield();
        var network = Decoder();
        Adapt(network, AllProjections(LoRAAdapterKind.LoRA));
        var saved = (ILayerSerializationExtras<double>)network.Layers[1];
        int count = saved.ExtraParameterCount;
        Assert.True(count > 0);
        Assert.Throws<InvalidOperationException>(() => saved.SetExtraParameters(new Vector<double>(0)));
        Assert.Throws<InvalidOperationException>(() => saved.SetExtraParameters(new Vector<double>(count - 1)));
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Kinds))]
    public async Task EveryKind_OnTheOutputLayer_ReadsASequence(LoRAAdapterKind kind)
    {
        // Without target modules the output layer gets an adapter too, and it reads [batch, steps, width].
        await Task.Yield();
        var network = Decoder();
        Adapt(network, new DefaultLoRAConfiguration<double>(Rank, 4) { AdapterKind = kind });
        Assert.IsAssignableFrom<ILoRAAdapter<double>>(network.Layers[^1]);
        Train(network);
        var output = Output(network);
        Assert.Equal(Steps * Vocab, output.Length);
        LoRAAdapterMerger.MergeInPlace(network);
        Assert.False(LoRAAdapterMerger.HasAdapters(network));
        Assert.True(Largest(output, Output(network)) < 1e-6);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Kinds))]
    public async Task Dropout_ReachesOnlyWhatTheAdapterAdds(LoRAAdapterKind kind)
    {
        // PEFT: y = base(x) + adapter(dropout(x)) while training, for DoRA too. All of them are linear in x, so the adapter's
        // part on the dropped input follows from two predictions, f with and g without what the adapter learned.
        await Task.Yield();
        var dense = new DenseLayer<double>(6, activationFunction: new IdentityActivation<double>());
        dense.ResolveFromShape([8]);
        var adapter = (LoRAAdapterBase<double>)new DefaultLoRAConfiguration<double>(Rank, 4) { AdapterKind = kind, Dropout = 0.5 }.ApplyLoRA(dense);
        Assert.Equal(0.5, adapter.Dropout);
        var x = new Tensor<double>([5, 8], new Vector<double>(Enumerable.Range(0, 40).Select(i => Math.Cos(i * 1.3)).ToArray()));
        var drop = Assert.Single(adapter.GetSubLayers().OfType<DropoutLayer<double>>());
        drop.RandomSeed = 11;
        var twin = new DropoutLayer<double>(0.5) { RandomSeed = 11 };
        var dropped = twin.Forward(x);
        Assert.InRange(dropped.ToArray().Count(value => value == 0), 8, 32);

        adapter.SetTrainingMode(false);
        var baseOnX = adapter.Forward(x).ToArray();
        var baseOnDropped = adapter.Forward(dropped).ToArray();
        var learned = adapter.GetParameters();
        for (int i = 0; i < learned.Length; i++) learned[i] += 0.4 * Math.Sin(i * 2.1 + 1);
        adapter.SetParameters(learned);
        var adaptedOnDropped = adapter.Forward(dropped).ToArray();
        Assert.Equal(adapter.Forward(x).ToArray(), adapter.Forward(x).ToArray());

        adapter.SetTrainingMode(true);
        var trained = adapter.Forward(x).ToArray();
        var expected = baseOnX.Select((value, i) => value + adaptedOnDropped[i] - baseOnDropped[i]).ToArray();
        Assert.True(Largest(expected, trained) < 1e-9, $"{kind} is {Largest(expected, trained)} away from base(x) + adapter(dropout(x)).");
        Assert.True(Largest(baseOnX, trained) > 1e-3);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Kinds))]
    public async Task Dropout_TrainsTheSameModelForASeed_AndSurvivesSaveCloneAndMerge(LoRAAdapterKind kind)
    {
        await Task.Yield();
        NeuralNetwork<double> Trained(double rate, int seed)
        {
            var network = Decoder();
            var configuration = AllProjections(kind);
            configuration.Dropout = rate;
            // Every adapter starts from the same numbers, so only the masks can differ.
            Adapt(network, configuration);
            int n = 0;
            foreach (var adapter in Adapters(network).Cast<LoRAAdapterBase<double>>())
            {
                if (kind is not LoRAAdapterKind.VeRA) Reset(adapter);
                foreach (var drop in adapter.GetSubLayers().OfType<DropoutLayer<double>>()) drop.RandomSeed = seed + n++;
            }

            Train(network, 4);
            return network;
        }

        static void Reset(LoRAAdapterBase<double> adapter)
        {
            var values = adapter.GetParameters();
            for (int i = 0; i < values.Length; i++) if (values[i] != 0) values[i] = 0.2 * Math.Sin(i + 1);
            adapter.SetParameters(values);
        }

        var network = Trained(0.4, 5);
        var output = Output(network);
        Assert.Equal(output, Output(Trained(0.4, 5)));
        Assert.True(Largest(output, Output(Trained(0.4, 900))) > 1e-9);
        Assert.True(Largest(output, Output(Trained(0, 5))) > 1e-9);

        var loaded = Decoder();
        loaded.Deserialize(network.Serialize());
        foreach (var copy in new[] { loaded, (NeuralNetwork<double>)network.Clone() })
        {
            Assert.Equal(14, Adapters(copy).Count);
            Assert.All(Adapters(copy), adapter => Assert.Equal(0.4, ((LoRAAdapterBase<double>)adapter).Dropout));
            Assert.Equal(output, Output(copy));
        }

        Assert.Equal(14, LoRAAdapterMerger.MergeInPlace(network));
        Assert.True(Largest(output, Output(network)) < 1e-6);
    }

    [Fact(Timeout = 120000)]
    public async Task Dropout_RefusesARateOrAnAdapterItCantUse()
    {
        await Task.Yield();
        var configuration = new DefaultLoRAConfiguration<double>(Rank);
        Assert.Equal(0, configuration.Dropout);
        foreach (double rate in new[] { -0.1, 1.0, double.NaN })
            Assert.Throws<ArgumentOutOfRangeException>(() => configuration.Dropout = rate);

        var dense = new DenseLayer<double>(6);
        dense.ResolveFromShape([8]);
        var other = new DefaultLoRAConfiguration<double>(Rank, loraAdapter: new LoRAFAAdapter<double>(dense, Rank)) { Dropout = 0.1 };
        Assert.Throws<NotSupportedException>(() => other.ApplyLoRA(dense));

        // An adapter that is already there keeps its rate, so another one is refused before anything changes.
        var block = (LayerBase<double>)Decoder().Layers[1];
        DefaultLoRAConfiguration<double> Query(double rate, params string[] modules) => new(Rank, 4) { TargetModules = modules, Dropout = rate };
        Query(0, "q_proj").ApplyLoRA(block);
        var refused = Assert.Throws<InvalidOperationException>(() => Query(0.2, "v_proj", "q_proj").ApplyLoRA(block));
        Assert.Contains("q_proj", refused.Message);
        Assert.Contains("0.2", refused.Message);
        Assert.Single(LoRAAdapterSlots.In<double>(block), slot => slot.Get() is ILoRAAdapter<double>);
        Query(0.2, "v_proj").ApplyLoRA(block);
        Assert.Equal(2, LoRAAdapterSlots.In<double>(block).Count(slot => slot.Get() is ILoRAAdapter<double>));
    }

    [Fact(Timeout = 120000)]
    public async Task ASecondConfiguration_FreezesTheBlockTheFirstLeftTrainable()
    {
        await Task.Yield();
        var block = (LayerBase<double>)Decoder().Layers[1];
        new DefaultLoRAConfiguration<double>(Rank, 4, freezeBaseLayer: false) { TargetModules = new[] { "q_proj" } }.ApplyLoRA(block);
        Assert.True(TapeTrainingStep<double>.CollectParameters([block], -1).Count > 4);
        new DefaultLoRAConfiguration<double>(Rank, 4) { TargetModules = new[] { "v_proj" } }.ApplyLoRA(block);

        var updated = TapeTrainingStep<double>.CollectParameters([block], -1);
        var factors = LoRAAdapterSlots.In<double>(block).Select(slot => slot.Get()).OfType<LoRAAdapterBase<double>>()
            .SelectMany(adapter => adapter.LoRALayer.GetTrainableParameters()).ToList();
        Assert.Equal(4, factors.Count);
        Assert.Equal(4, updated.Count);
        Assert.All(factors, factor => Assert.Contains(updated, parameter => ReferenceEquals(parameter, factor)));
    }

    [Fact(Timeout = 120000)]
    public async Task AFrozenBlockWithoutAdapters_IsStillFrozenAfterSaveAndClone()
    {
        await Task.Yield();
        NeuralNetwork<double> Model()
        {
            var layers = new List<ILayer<double>>
            {
                new DenseLayer<double>(Hidden, activationFunction: new IdentityActivation<double>()),
                new TransformerEncoderBlock<double>(Hidden, Heads, Ffn),
                new DenseLayer<double>(3, activationFunction: new IdentityActivation<double>()),
            };
            var built = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                NetworkComplexity.Simple, inputSize: 5, outputSize: 3, layers: layers));
            built.Predict(new Tensor<double>([1, Steps, 5]));
            return built;
        }

        var network = Model();
        int all = TapeTrainingStep<double>.CollectParameters(network.Layers, -1).Count;
        new DefaultLoRAConfiguration<double>(Rank, 4) { TargetModules = new[] { "q_proj" } }.ApplyLoRA(network.Layers[1]);
        int updated = TapeTrainingStep<double>.CollectParameters(network.Layers, -1).Count;
        Assert.Equal(4, updated);
        Assert.True(all > updated);

        var loaded = Model();
        loaded.Deserialize(network.Serialize());
        foreach (var copy in new[] { loaded, (NeuralNetwork<double>)network.Clone() })
        {
            copy.Predict(new Tensor<double>([1, Steps, 5]));
            Assert.Equal(updated, TapeTrainingStep<double>.CollectParameters(copy.Layers, -1).Count);
        }

        var unfitted = ((LayerBase<double>)network.Layers[1]).Clone(AiDotNet.Models.CloneOptions.Architecture);
        Assert.Empty(TapeTrainingStep<double>.CollectParameters([(ILayer<double>)unfitted], -1));
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ALayerFrozenBetweenSteps_StopsMoving(bool compiled)
    {
        await Task.Yield();
        var first = new DenseLayer<double>(6, activationFunction: new IdentityActivation<double>());
        var second = new DenseLayer<double>(2, activationFunction: new IdentityActivation<double>());
        var x = new Tensor<double>([4, 5], new Vector<double>(Enumerable.Range(0, 20).Select(i => Math.Sin(i + 1)).ToArray()));
        var y = new Tensor<double>([4, 2], new Vector<double>(Enumerable.Range(0, 8).Select(i => Math.Cos(i)).ToArray()));
        Tensor<double> Forward(Tensor<double> input) => second.Forward(first.Forward(input));
        Forward(x);
        ITrainableLayer<double>[] layers = [first, second];
        var loss = new MeanSquaredErrorLoss<double>();
        void Step()
        {
            if (compiled) CompiledTapeTrainingStep<double>.Step(layers, x, y, 0.05, Forward, loss.ComputeTapeLoss, this);
            else TapeTrainingStep<double>.Step(layers, x, y, 0.05, Forward, loss.ComputeTapeLoss);
        }

        var start = first.GetParameters().ToArray();
        Step();
        Step();
        var (firstBefore, secondBefore) = (first.GetParameters().ToArray(), second.GetParameters().ToArray());
        Assert.True(Largest(start, firstBefore) > 1e-6);
        first.SetAllParametersFrozen(true);
        Step();
        Step();
        Assert.Equal(firstBefore, first.GetParameters().ToArray());
        Assert.True(Largest(secondBefore, second.GetParameters().ToArray()) > 1e-6);
        first.SetAllParametersFrozen(false);
        Step();
        Assert.True(Largest(firstBefore, first.GetParameters().ToArray()) > 1e-6);
    }

    // Adapts a block as a whole and leaves a layer on its own alone.
    private sealed class BlocksOnly : ILoRAConfiguration<double>
    {
        private readonly DefaultLoRAConfiguration<double> _inner = AllProjections(LoRAAdapterKind.AdaLoRA);
        public int Rank => _inner.Rank;
        public double Alpha => _inner.Alpha;
        public bool FreezeBaseLayer => true;
        public ILayer<double> ApplyLoRA(ILayer<double> layer) => layer is PreLNTransformerBlock<double> ? _inner.ApplyLoRA(layer) : layer;
    }

    [Fact(Timeout = 120000)]
    public async Task AnotherGeneration_RefusesAConfigurationThatCannotDrawAProjectionAgain()
    {
        await Task.Yield();
        var network = Decoder();
        var configuration = new BlocksOnly();
        for (int i = 0; i < network.Layers.Count; i++) network.Layers[i] = configuration.ApplyLoRA(network.Layers[i]);
        var before = Adapters(network);
        Assert.Equal(14, before.Count);
        var start = network.CaptureWeights();
        Assert.Throws<NotSupportedException>(() => network.ReinitializeAdapters(configuration, start, generation: 1));
        Assert.Equal(before, Adapters(network));
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Kinds))]
    public async Task EveryKind_ReadsOneVector_AndStepsThroughASequence(LoRAAdapterKind kind)
    {
        await Task.Yield();
        var dense = new DenseLayer<double>(6, activationFunction: new IdentityActivation<double>());
        dense.ResolveFromShape([8]);
        var adapter = (LayerBase<double>)new DefaultLoRAConfiguration<double>(Rank, 4) { AdapterKind = kind }.ApplyLoRA(dense);
        adapter.SetTrainingMode(false);
        Assert.Equal(new[] { 6 }, adapter.Forward(new Tensor<double>([8])).Shape.ToArray());

        var network = Decoder(projectionBias: true);
        Adapt(network, AllProjections(kind));
        Train(network);
        var attention = (GroupedQueryAttentionLayer<double>)((PreLNTransformerBlock<double>)network.Layers[1]).AttentionLayer;
        var x = new Tensor<double>([1, Steps, Hidden], new Vector<double>(Enumerable.Range(0, Steps * Hidden).Select(i => Math.Sin(i * .7)).ToArray()));
        var whole = attention.Forward(x).ToArray();
        var state = attention.CreateStepState(1);
        var stepped = new List<double>();
        for (int s = 0; s < Steps; s++)
            stepped.AddRange(attention.Step(new Tensor<double>([1, 1, Hidden], new Vector<double>(x.ToArray().Skip(s * Hidden).Take(Hidden).ToArray())), state).ToArray());
        Assert.True(Largest(whole, stepped.ToArray()) < 1e-9);
    }

    [Fact(Timeout = 120000)]
    public async Task AVeRACopy_KeepsTheMatricesOfItsOriginal_AfterTheSharedSeedChanged()
    {
        await Task.Yield();
        var dense = new DenseLayer<double>(6, activationFunction: new IdentityActivation<double>());
        dense.ResolveFromShape([8]);
        var adapter = new VeRAAdapter<double>(dense, Rank, 4);
        adapter.UseProjectionSeed(12345);
        var learned = adapter.GetParameters();
        for (int i = 0; i < learned.Length; i++) learned[i] = 0.5 + i;
        adapter.SetParameters(learned);
        adapter.SetTrainingMode(false);
        var x = new Tensor<double>([1, 8], new Vector<double>([1.0, 2, 3, 4, 5, 6, 7, 8]));
        Assert.Equal(adapter.Forward(x).ToArray(), adapter.Clone().Forward(x).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task AReplacementThatIsNoAdapter_IsNotCountedAsOne_AndMustFit()
    {
        await Task.Yield();
        var network = Decoder();
        var block = (PreLNTransformerBlock<double>)network.Layers[1];
        var attention = (GroupedQueryAttentionLayer<double>)block.AttentionLayer;
        var before = Output(network);
        foreach (var (inputs, outputs) in new[] { (Hidden, Hidden), (Hidden + 1, Hidden / 2) })
        {
            var wrong = new DenseLayer<double>(outputs, activationFunction: new IdentityActivation<double>());
            wrong.ResolveFromShape([inputs]);
            Assert.Throws<ArgumentException>(() => attention.ReplaceProjection(AttentionProjection.Key, wrong));
            Assert.Throws<ArgumentException>(() => block.ReplaceProjection(FeedForwardProjection.Down, wrong));
        }

        Assert.Equal(before, Output(network));
        attention.ReplaceProjection(AttentionProjection.Query, new FullyConnectedLayer<double>(Hidden, (IActivationFunction<double>)new IdentityActivation<double>()));
        Assert.True(attention.HasReplacedProjections);
        Assert.False(LoRAAdapterMerger.HasAdapters(network));
    }

    [Fact(Timeout = 120000)]
    public async Task AChildAFrozenLayerCreatesLater_IsFrozen()
    {
        await Task.Yield();
        var block = new BottleneckBlock<double>(8, stride: 2);
        new DefaultLoRAConfiguration<double>(Rank, 4) { TargetModules = new[] { "q_proj" } }.ApplyLoRA(block);
        block.Forward(new Tensor<double>([1, 4, 8, 8]));
        Assert.NotEmpty(block.GetSubLayers());
        Assert.Empty(TapeTrainingStep<double>.CollectParameters([(ILayer<double>)block], -1));
    }

    [Fact(Timeout = 120000)]
    public async Task AnUntrainedAdapter_KeepsTheOutputOfAnEluBlock()
    {
        await Task.Yield();
        var attention = new GroupedQueryAttentionLayer<double>(Steps, Hidden, Heads, KeyValueHeads);
        var block = new PreLNTransformerBlock<double>(Hidden, Ffn, attention, new ELUActivation<double>(0.3), true, 1e-5);
        var x = new Tensor<double>([1, Steps, Hidden], new Vector<double>(Enumerable.Range(0, Steps * Hidden).Select(i => Math.Sin(i * .7)).ToArray()));
        block.SetTrainingMode(false);
        var before = block.Forward(x).ToArray();
        new DefaultLoRAConfiguration<double>(Rank, 4).ApplyLoRA(block);
        Assert.True(Largest(before, block.Forward(x).ToArray()) < 1e-9);
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task OneAttentionWithoutACache_DecodesAsTheWholePrefix(bool adapted)
    {
        await Task.Yield();
        var network = Decoder();
        if (adapted) AllProjections(LoRAAdapterKind.LoRA).ApplyLoRA(network.Layers[1]);
        else
        {
            var window = new GroupedQueryAttentionLayer<double>(Steps, Hidden, Heads, KeyValueHeads, useCausalMask: true, slidingWindowSize: 2);
            network.Layers[1] = new PreLNTransformerBlock<double>(Hidden, Ffn, window, new SiLUActivation<double>(), true, 1e-5);
        }

        foreach (bool paged in new[] { false, true })
        {
            var configuration = new InferenceOptimizationConfig
            {
                EnableKVCache = true, EnablePagedKVCache = paged, EnableFlashAttention = false, AttentionMasking = AttentionMaskingMode.Causal
            };
            var (optimized, _) = new InferenceOptimizer<double>(configuration).OptimizeForInference(network, cloneModel: true);
            Assert.Equal(2, optimized.Layers.OfType<PreLNTransformerBlock<double>>()
                .Count(block => block.AttentionLayer is GroupedQueryAttentionLayer<double>));

            // What the text reader does: one more token when there is a cache, the whole prefix when there is none.
            var result = new AiModelResult<double, Tensor<double>, Tensor<double>>(new AiModelResultOptions<double, Tensor<double>, Tensor<double>>
            {
                OptimizationResult = new OptimizationResult<double, Tensor<double>, Tensor<double>> { BestSolution = network },
                PreprocessingInfo = new PreprocessingInfo<double, Tensor<double>, Tensor<double>>(),
                InferenceOptimizationConfig = configuration
            });
            using var session = result.BeginInferenceSession();
            using var sequence = session.CreateSequence();
            var tokens = Tokens().ToArray();
            for (int length = 1; length <= Steps; length++)
            {
                var prefix = new Tensor<double>([1, length], new Vector<double>(tokens.Take(length).ToArray()));
                var next = sequence.IsKvCacheActive ? new Tensor<double>([1, 1], new Vector<double>([tokens[length - 1]])) : prefix;
                var decoded = sequence.Predict(next).ToArray();
                var full = network.Predict(prefix).ToArray();
                Assert.True(Largest(full.Skip(full.Length - Vocab).ToArray(), decoded.Skip(decoded.Length - Vocab).ToArray()) < 1e-9);
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ARefusedConfiguration_LeavesTheModelAsItWas()
    {
        // The rank fits q_proj (16 to 16) and not k_proj (16 to 8).
        DefaultLoRAConfiguration<double> TooWide() => new(Rank * 5, 4) { TargetModules = new[] { "q_proj", "up_proj", "k_proj" } };
        DefaultLoRAConfiguration<double> Unknown() => new(Rank, 4) { TargetModules = new[] { "q_proj" }, AdapterKind = (LoRAAdapterKind)99 };
        foreach (var make in new Func<DefaultLoRAConfiguration<double>>[] { TooWide, Unknown })
        {
            var network = Decoder();
            int trainable = TapeTrainingStep<double>.CollectParameters(network.Layers, 7).Count;
            var before = Output(network);
            Assert.ThrowsAny<Exception>(() => make().ApplyLoRA(network.Layers[1]));
            await Assert.ThrowsAnyAsync<Exception>(() => new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(network)
                .ConfigureDataLoader(DataLoaders.FromTensors(Tokens(), Targets()))
                .ConfigureLoRA(make())
                .BuildAsync());
            Assert.Empty(Adapters(network));
            Assert.Equal(trainable, TapeTrainingStep<double>.CollectParameters(network.Layers, 8).Count);
            Assert.Equal(before, Output(network));

            // Another try starts from the unchanged model.
            new DefaultLoRAConfiguration<double>(Rank, 4) { TargetModules = new[] { "k_proj" } }.ApplyLoRA(network.Layers[1]);
            Assert.Single(Adapters(network));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SteppingWithAnAdapter_KeepsNothingOfTheSteps()
    {
        await Task.Yield();
        var attention = (GroupedQueryAttentionLayer<double>)((PreLNTransformerBlock<double>)Decoder().Layers[1]).AttentionLayer;
        AllProjections(LoRAAdapterKind.LoRA).ApplyLoRA(attention);
        attention.SetTrainingMode(true);
        var state = attention.CreateStepState(1);
        for (int s = 0; s < 3; s++) attention.Step(new Tensor<double>([1, 1, Hidden]), state);

        var cache = typeof(LayerBase<double>).GetField("_preActivationCache", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        Assert.NotNull(cache);
        int Kept(ILayer<double> layer) => ((System.Collections.ICollection?)cache.GetValue(layer))?.Count + layer.GetSubLayers().Sum(Kept) ?? 0;
        Assert.Equal(0, Kept(attention));
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task AReplacementWithAnotherBias_Reloads(bool blockHasBias)
    {
        await Task.Yield();
        NeuralNetwork<double> Network()
        {
            var network = Decoder();
            network.Layers[1] = new PreLNTransformerBlock<double>(Hidden, Ffn, ((PreLNTransformerBlock<double>)network.Layers[1]).AttentionLayer,
                new SiLUActivation<double>(), true, 1e-5, blockHasBias ? BiasMode.Always : BiasMode.Never);
            network.Predict(Tokens());
            return network;
        }

        var saved = Network();
        var block = (PreLNTransformerBlock<double>)saved.Layers[1];
        foreach (var (projection, inputs, outputs) in new[] { (FeedForwardProjection.Gate, Hidden, Ffn), (FeedForwardProjection.Down, Ffn, Hidden) })
        {
            var dense = new DenseLayer<double>(outputs, activationFunction: new IdentityActivation<double>(), biasMode: blockHasBias ? BiasMode.Never : BiasMode.Always);
            dense.ResolveFromShape([inputs]);
            var values = dense.GetParameters();
            for (int i = 0; i < values.Length; i++) values[i] = 0.2 * Math.Cos(i + 1);
            dense.SetParameters(values);
            block.ReplaceProjection(projection, dense);
        }

        var expected = Output(saved);
        var loaded = Network();
        loaded.Deserialize(saved.Serialize());
        Assert.Equal(expected, Output(loaded));
        Assert.Equal(expected, Output((NeuralNetwork<double>)saved.Clone()));
    }

    [Theory(Timeout = 120000)]
    [InlineData("00")]
    [InlineData("0.01")]
    [InlineData("99999999999")]
    [InlineData("+1")]
    [InlineData("")]
    public async Task AFrozenPathWrittenAnotherWay_IsRefused(string path)
    {
        await Task.Yield();
        var block = new BottleneckBlock<double>(8, stride: 2);
        var metadata = block.GetMetadata().ToDictionary(pair => pair.Key, pair => (object)pair.Value);
        metadata[LayerBase<double>.FrozenInsideMetadataKey] = path;
        var error = Assert.ThrowsAny<Exception>(() => DeserializationHelper.CreateLayerFromType<double>("BottleneckBlock`1", [4, 8, 8], [32, 4, 4], metadata));
        Assert.Contains(LayerBase<double>.FrozenInsideMetadataKey, error.ToString());
    }

    [Fact(Timeout = 120000)]
    public async Task ABlockWithoutAdapters_HasTheParametersItAlwaysHad()
    {
        await Task.Yield();
        var block = (PreLNTransformerBlock<double>)Decoder().Layers[1];
        int headSize = Hidden / Heads, keyValueSize = KeyValueHeads * headSize;
        int attention = Hidden * Hidden + 2 * Hidden * keyValueSize + Hidden * Hidden;
        Assert.Empty(((GroupedQueryAttentionLayer<double>)block.AttentionLayer).GetSubLayers().Where(layer => layer is DenseLayer<double>));
        Assert.False(block.HasReplacedProjections);
        Assert.Equal(attention, block.AttentionLayer.ParameterCount - (((GroupedQueryAttentionLayer<double>)block.AttentionLayer).UsesOutputBias ? Hidden : 0));
    }
}

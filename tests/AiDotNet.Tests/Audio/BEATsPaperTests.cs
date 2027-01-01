using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Audio.Classification;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// BEATs (Chen et al. 2023). The expected values come from the authors' code, github.com/microsoft/unilm/tree/master/beats, in torch
/// (float64) with 16 mel bands, patches of 4 by 4, two blocks, 3 events and every parameter set to a formula of its name.
/// </summary>
public class BEATsPaperTests
{
    private static readonly double[] Expected =
    {
        0.19970677977763598, 0.27602907317847436, 0.2828386179675493, 0.20660082346222391, 0.30481795274130286, 0.26120714217399926,
    };

    internal static BEATs<double> Create(params (string Option, object Value)[] changes)
    {
        var options = BandSplitRNNReference.Changed(new BEATsOptions
        {
            NumMels = 16, PatchSize = 4, PatchStride = 4, PatchEmbeddingDim = 8, EmbeddingDim = 16, NumEncoderLayers = 2, NumAttentionHeads = 4,
            FeedForwardDim = 20, DropoutRate = 0, AttentionDropoutRate = 0, LayerDropRate = 0, CustomLabels = new[] { "bell", "dog", "speech" }, WindowSize = 0.5,
        }, changes);
        return new(new NeuralNetworkArchitecture<double>(inputFeatures: options.NumMels, outputSize: 3), options);
    }

    private static BeatsNetworkLayer<double> Network(BEATs<double> model) => Assert.IsType<BeatsNetworkLayer<double>>(Assert.Single(model.Layers));

    private static Tensor<double> Clips(int batch = 2)
    {
        var x = new Tensor<double>(new[] { batch, 40, 16 });
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < 40; t++)
                for (int k = 0; k < 16; k++)
                    x[b, t, k] = (1.5 * Math.Sin((0.17 * t * (b + 1)) + (0.41 * k)) * Math.Cos(0.013 * k * t)) + (0.05 * k);
        return x;
    }

    private static Tensor<double> Labels(int batch = 2) => new(new[] { 1.0, 0, 1, 0, 1, 0 }.Take(3 * batch).ToArray(), new[] { batch, 3 });

    private static double[] Weight(string name, int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        bool gain = name.EndsWith("grep_a") || name.EndsWith("weight_g") || name.EndsWith("layer_norm.weight");
        var values = BandSplitRNNReference.Weight(name, count, gain);
        return gain ? values : values.Select(v => v * (0.5 / 0.12)).ToArray();
    }

    /// <summary>Sets every weight from a function that gives a torch tensor by name and shape.</summary>
    internal static void Load(BeatsNetworkLayer<double> network, Func<string, int[], double[]> of)
    {
        var loader = new TorchStateDictLoader<double>(of, AiDotNetEngine.Current);
        loader.Tensor(network.Patches, "patch_embedding.weight");
        loader.LayerNorm(network.Norms[0], "layer_norm");
        loader.Linear(network.Linear[0], "post_extract_proj");
        var (direction, magnitude, bias) = network.PositionConvolution.WeightNormParameters;
        loader.Tensor(direction, "encoder.pos_conv.0.weight_v");
        loader.Tensor(magnitude, "encoder.pos_conv.0.weight_g");
        loader.Tensor(bias, "encoder.pos_conv.0.bias");
        loader.LayerNorm(network.Norms[1], "encoder.layer_norm");
        loader.Tensor(network.Positions, "encoder.layers.0.self_attn.relative_attention_bias.weight");
        for (int i = 0; i < network.Blocks.Count; i++)
        {
            var names = new[] { "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "self_attn.grep_linear", "fc1", "fc2" };
            for (int n = 0; n < names.Length; n++) loader.Linear(network.Blocks[i].Linear[n], $"encoder.layers.{i}.{names[n]}");
            loader.LayerNorm(network.Blocks[i].Norms[0], $"encoder.layers.{i}.self_attn_layer_norm");
            loader.LayerNorm(network.Blocks[i].Norms[1], $"encoder.layers.{i}.final_layer_norm");
            loader.Tensor(network.Blocks[i].GateScale, $"encoder.layers.{i}.self_attn.grep_a");
        }

        loader.Linear(network.Linear[1], "predictor");
    }

    private static T[][] Snapshot<T>(BeatsNetworkLayer<T> n)
        => new[] { n.Patches, n.Positions }.Concat(n.PositionConvolution.GetTrainableParameters()).Concat(n.Norms.SelectMany(x => x.GetTrainableParameters()))
            .Concat(n.Linear.SelectMany(x => x.GetTrainableParameters()))
            .Concat(n.Blocks.SelectMany(b => b.Linear.SelectMany(x => x.GetTrainableParameters()).Concat(b.Norms.SelectMany(x => x.GetTrainableParameters())).Append(b.GateScale)))
            .Select(t => t.ToArray()).ToArray();

    [Fact]
    public void Probabilities_MatchTheReference()
    {
        using var model = Create();
        model.Predict(Clips());
        Load(Network(model), Weight);
        var clip = model.Predict(Clips());
        Assert.Equal(new[] { 2, 3 }, clip.Shape.ToArray());
        for (int k = 0; k < Expected.Length; k++) Assert.InRange(clip.ToArray()[k] - Expected[k], -1e-8, 1e-8);
        Assert.Equal(new[] { 3 }, model.Predict(Clips(1).Reshape(40, 16)).Shape.ToArray());
    }

    [Fact]
    public void Training_MatchesTheReference()
    {
        using var model = Create(("LayerGradientDecay", 0.6));
        model.Predict(Clips());
        var network = Network(model);
        Load(network, Weight);
        model.SetTrainingMode(true);
        var expected = new (Tensor<double> Weight, double Norm)[]
        {
            (network.Patches, 0.21649002070373996), (network.Linear[0].GetTrainableParameters()[0], 0.04027227771048636),
            (network.PositionConvolution.WeightNormParameters.Magnitude, 0.014393309863453982), (network.Positions, 0.004606038871709203),
            (network.Blocks[0].GateScale, 2.712977538836322e-05), (network.Blocks[0].Linear[0].GetTrainableParameters()[0], 0.04622329251326773),
            (network.Blocks[1].Linear[4].GetTrainableParameters()[0], 0.000468874387383032), (network.Blocks[1].Linear[5].GetTrainableParameters()[0], 0.47936734594265845),
            (network.Linear[1].GetTrainableParameters()[0], 0.5243261136146294),
        };

        using var tape = new GradientTape<double>();
        var loss = new SmoothedEventLoss<double>().ComputeTapeLoss(model.ForwardForTraining(Clips()), Labels());
        var gradients = tape.ComputeGradients(loss, sources: expected.Select(e => e.Weight).ToArray());

        Assert.Equal(0.8198324991953044, loss.ToArray()[0], 8);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs((Math.Sqrt(gradients[expected[i].Weight].ToArray().Sum(g => g * g)) / expected[i].Norm) - 1) < 1e-5, $"gradient {i}");
    }

    [Fact]
    public void DefaultNetwork_HasTheReleasedSize()
    {
        var o = new BEATsOptions();
        Assert.Equal((16000, 160, 128, 20, 8000), (o.SampleRate, o.HopLength, o.NumMels, o.FMin, o.FMax));
        using var model = new BEATs<float>(new NeuralNetworkArchitecture<float>(inputFeatures: 128, outputSize: 527), o);
        Assert.Equal(new[] { 1, 527 }, model.Predict(new Tensor<float>(new[] { 1, 16, 128 })).Shape.ToArray());
        // The checkpoint has 90,717,055.
        Assert.Equal(90717055, Snapshot(Assert.IsType<BeatsNetworkLayer<float>>(Assert.Single(model.Layers))).Sum(t => (long)t.Length));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void Training_UpdatesEveryTensor(int batch)
    {
        using var model = Create(("Seed", 3), ("DropoutRate", 0.1), ("AttentionDropoutRate", 0.1), ("LayerDropRate", 0.05));
        model.Predict(Clips(batch));
        var before = Snapshot(Network(model));

        for (int i = 0; i < 4; i++) model.Train(Clips(batch), Labels(batch));

        var after = Snapshot(Network(model));
        Assert.All(after, t => Assert.All(t, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v))));
        for (int l = 0; l < before.Length; l++) Assert.False(before[l].SequenceEqual(after[l]), $"tensor {l} did not train");
    }

    [Fact]
    public void LayerDrop_SkipsBlocks()
    {
        double[] Trained(double rate)
        {
            using var model = Create(("Seed", 3), ("LayerDropRate", rate));
            model.Predict(Clips());
            for (int i = 0; i < 3; i++) model.Train(Clips(), Labels());
            return model.Predict(Clips()).ToArray();
        }

        Assert.Equal(Trained(0), Trained(0));
        Assert.NotEqual(Trained(0), Trained(0.9));
    }

    [Fact]
    public void Labels_AreLearned()
    {
        using var model = Create(("Seed", 3), ("LearningRate", 3e-3));
        for (int i = 0; i < 40; i++) model.Train(Clips(), Labels());
        var present = model.Predict(Clips()).ToArray();
        for (int k = 0; k < present.Length; k++) Assert.Equal(Labels().ToArray()[k] > 0.5, present[k] > 0.5);
    }

    [Fact]
    public void Copies_GiveTheSameResult()
    {
        using var model = Create(("Seed", 3));
        model.Train(Clips(), Labels());
        var expected = model.Predict(Clips()).ToArray();
        using var copy = Assert.IsType<BEATs<double>>(model.DeepCopy());
        Assert.Equal(expected, copy.Predict(Clips()).ToArray());
    }

    [Fact]
    public void AudioOptions_ChangeTheFeatures()
    {
        double[] Features(params (string Option, object Value)[] changes)
        {
            using var model = Create(changes);
            return model.Features(BandSplitRNNReference.Recording(2000)).ToArray();
        }

        var expected = Features();
        Assert.Equal(11 * 16, expected.Length);   // 25 ms windows every 10 ms
        Assert.NotEqual(expected, Features(("HopLength", 80)));
        Assert.NotEqual(expected, Features(("FMin", 50)));
        Assert.NotEqual(expected, Features(("FMax", 6000)));
        using var model = Create();
        Assert.Equal(new[] { 4, 3 }, model.GetEventProbabilities(BandSplitRNNReference.Recording(16000)).Shape.ToArray());
    }

    [Fact]
    public void LayersBuiltBeforehand_StartFromTheModelsSeed()
    {
        double[][] Start(int seed)
        {
            var built = new BeatsNetworkLayer<double>(4, 4, 8, 16, 2, 4, 20, 3, 0.1, 0.1, 0.05, 1);
            built.RandomSeed = seed;
            return Snapshot(built);
        }

        var (first, again, other) = (Start(5), Start(5), Start(6));
        Assert.Equal(first, again);
        Assert.Contains(first.Zip(other, (a, b) => (a, b)), pair => !pair.a.SequenceEqual(pair.b));
        // What was loaded or trained stays.
        var network = new BeatsNetworkLayer<double>(4, 4, 8, 16, 2, 4, 20, 3, 0.1, 0.1, 0.05, 1);
        foreach (var weight in network.Blocks.SelectMany(b => b.Linear).Select(l => l.GetWeights()).Append(network.Patches).Concat(network.Linear.Select(l => l.GetWeights())).Append(network.PositionConvolution.WeightNormParameters.Direction)) weight[0] = 7;
        var loaded = Snapshot(network);
        network.RandomSeed = 5;
        Assert.Equal(loaded, Snapshot(network));
    }
}

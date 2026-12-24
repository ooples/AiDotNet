using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Exceptions;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>The Vision Transformer (Dosovitskiy et al. 2021) against torchvision.</summary>
public class VisionTransformerPaperTests
{
    private const int Classes = TorchvisionClassifierReference.Classes;

    private static VisionTransformerOptions Small(string? file = null, bool final = true, double dropout = 0, int? representation = null) => new()
    {
        HiddenDim = 24, NumLayers = 2, NumHeads = 3, MlpDim = 40, DropoutRate = dropout, RepresentationSize = representation,
        WeightsFile = file, LoadClassifier = final
    };

    private static VisionTransformer<T> Build<T>(int height, int width, int classes, VisionTransformerOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null, int patch = 16) =>
        new(new NeuralNetworkArchitecture<T>(inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
                inputHeight: height, inputWidth: width, inputDepth: 3, outputSize: classes),
            height, width, 3, patch, classes, options: options, optimizer: optimizer);

    // The recipe's step at its full rate; the default optimizer starts with 10,000 steps of warm-up.
    private static AdamWOptimizer<double, Tensor<double>, Tensor<double>> Recipe() => new(null,
        new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 3e-3, WeightDecay = 0.3, EnableGradientClipping = false });

    [Theory(Timeout = 300000)]
    [InlineData("vit", null)]
    [InlineData("vit_representation", 20)]
    public async Task OutputLossGradientsAndSteps_MatchTorchvision(string name, int? representation)
    {
        await Task.Yield();
        TorchvisionClassifierReference.Matches(() => Build(TorchvisionClassifierReference.Size, TorchvisionClassifierReference.Size, Classes,
            Small(representation: representation), Recipe()), name, smoothing: 0);
    }

    [Fact(Timeout = 600000)]
    public async Task Defaults_AreViTBase()
    {
        await Task.Yield();
        var network = Build<float>(32, 32, 1000);
        var scores = network.Predict(new Tensor<float>(new[] { 1, 3, 32, 32 }));
        Assert.Equal(new[] { 1, 1000 }, scores.Shape.ToArray());
        // torchvision's network for 224x224 images has 196 patches instead of 4, and a bias of the keys, which changes nothing.
        long published = TorchvisionClassifierReference.Load().GetProperty("parameter_counts").GetProperty("vit_b_16").GetInt64();
        Assert.Equal(published - (196 - 4) * 768 - 12 * 768, TorchvisionClassifierReference.TrainableCount(network));
        Assert.Throws<TensorShapeMismatchException>(() => network.Predict(new Tensor<float>(new[] { 1, 3, 48, 48 })));
        Assert.Throws<TensorShapeMismatchException>(() => network.Predict(new Tensor<float>(new[] { 1, 1, 32, 32 })));
        Assert.Equal(1, new VisionTransformerOptions().MaxGradNorm);
    }

    /// <summary>torchvision's starting weights.</summary>
    [Fact(Timeout = 120000)]
    public async Task StartingWeights_FollowTorchvision()
    {
        await Task.Yield();
        var options = Small(representation: 40);
        options.HiddenDim = 96;
        options.MlpDim = 128;
        var network = Build<double>(64, 64, 10, options);
        network.Predict(new Tensor<double>(new[] { 1, 3, 64, 64 }));

        Spread(((LayerBase<double>)network.Layers[0]).GetTrainableParameters()[0], Math.Sqrt(1.0 / (3 * 16 * 16)));
        Assert.All(((LayerBase<double>)network.Layers[0]).GetTrainableParameters()[1].ToArray(), b => Assert.Equal(0, b));
        foreach (var block in network.Layers.OfType<TransformerEncoderBlock<double>>())
        {
            var attention = Assert.IsType<MultiHeadAttentionLayer<double>>(block.AttentionLayer);
            foreach (var weights in new[] { attention.GetQueryWeights(), attention.GetKeyWeights(), attention.GetValueWeights() })
                Spread(weights, Math.Sqrt(6.0 / (4 * 96)) / Math.Sqrt(3));
            Spread(attention.GetOutputWeights(), 1 / Math.Sqrt(96) / Math.Sqrt(3));
            foreach (var layer in new[] { block.FfnUpLayer, block.FfnDownLayer })
            {
                var dense = Assert.IsType<DenseLayer<double>>(layer);
                Spread(dense.GetWeights(), Math.Sqrt(2.0 / (96 + 128)));
                Assert.All(dense.GetBiases().ToArray(), b => Assert.InRange(Math.Abs(b), 0, 1e-5));
                Assert.Contains(dense.GetBiases().ToArray(), b => b != 0);
            }
        }
        var hidden = Assert.IsType<DenseLayer<double>>(network.Layers[network.Layers.Count - 2]);
        Spread(hidden.GetWeights(), Math.Sqrt(1.0 / 96));
        Assert.All(((LayerBase<double>)network.Layers[network.Layers.Count - 1]).GetParameters().ToArray(), w => Assert.Equal(0, w));
        var all = network.CollectModelTrainableTensors();
        var layers = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(network.Layers);
        var token = all.Single(t => t.Rank == 1 && !layers.Any(l => ReferenceEquals(l, t)));
        Assert.Equal(96, token.Length);
        Assert.All(token.ToArray(), v => Assert.Equal(0, v));
        Spread(all.Single(t => t.Rank == 2 && t.Shape[0] == 17 && t.Shape[1] == 96), 0.02);

        // Five standard errors of the mean and of the deviation (a normal distribution's, the larger ones).
        static void Spread(Tensor<double> weights, double deviation)
        {
            var values = weights.ToArray();
            double mean = values.Average(), found = Math.Sqrt(values.Average(v => (v - mean) * (v - mean)));
            Assert.InRange(mean, -5 * deviation / Math.Sqrt(values.Length), 5 * deviation / Math.Sqrt(values.Length));
            Assert.InRange(found / deviation, 1 - 5 / Math.Sqrt(2.0 * values.Length), 1 + 5 / Math.Sqrt(2.0 * values.Length));
        }
    }

    [Fact(Timeout = 300000)]
    public async Task Checkpoint_LoadsAllWeights_OrAllButTheFinalLayer()
    {
        await Task.Yield();
        TorchvisionClassifierReference.LoadsCheckpoints(
            (path, final, classes) => Build<float>(32, 32, classes, Small(path, final)),
            path => Build<float>(32, 32, Classes, Small(path, representation: 8)));
    }

    /// <summary>The published files call the feed-forward layers linear_1 and linear_2, and may be for another image size.</summary>
    [Fact(Timeout = 300000)]
    public async Task PublishedCheckpoint_LoadsWithItsOlderNames_AndForAnotherImageSize()
    {
        await Task.Yield();
        string path = Path.Combine(Path.GetTempPath(), $"vit_{Guid.NewGuid():N}.safetensors");
        try
        {
            var written = Build<float>(64, 64, Classes, Small());
            TorchvisionClassifierReference.WriteCheckpoint(written, path, name => name.Replace(".mlp.0.", ".mlp.linear_1.").Replace(".mlp.3.", ".mlp.linear_2."));
            var image = new Tensor<float>(new[] { 1, 3, 64, 64 });
            for (int i = 0; i < image.Length; i++) image[i] = (float)Math.Sin(i);
            Assert.Equal(written.Predict(image).ToArray(), Build<float>(64, 64, Classes, Small(path)).Predict(image).ToArray());

            var other = Build<float>(80, 48, Classes, Small(path));
            Assert.Equal(Classes, other.Predict(new Tensor<float>(new[] { 1, 3, 80, 48 })).Length);
            var stored = Positions(written, 17);
            var expected = VisionTransformer<float>.ResizePositions(stored.Select(v => (double)v).ToArray(), 24, 5, 3);
            Assert.Equal(expected.Select(v => (float)v).ToArray(), Positions(other, 16));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }

        static float[] Positions(VisionTransformer<float> network, int count) =>
            network.CollectModelTrainableTensors().Single(t => t.Rank == 2 && t.Shape[0] == count && t.Shape[1] == 24).ToArray();
    }

    [Fact]
    public void ResizedPositions_MatchTorch()
    {
        var expected = SegmentationReferenceData.Values(TorchvisionClassifierReference.Load().GetProperty("positions_5x3"));
        uint seed = TorchvisionClassifierReference.Seed("positions");
        var stored = Enumerable.Range(0, 17 * 4).Select(i => TorchvisionClassifierReference.Uniform(seed, i)).ToArray();
        var found = VisionTransformer<double>.ResizePositions(stored, 4, 5, 3);
        Assert.Equal(expected.Length, found.Length);
        for (int i = 0; i < found.Length; i++) Assert.InRange(found[i] - expected[i], -1e-12, 1e-12);
    }

    [Fact(Timeout = 300000)]
    public Task Builder_TrainsSavesLoadsAndCopies() => TorchvisionClassifierReference.RunsThroughTheBuilder(
        Build<double>(32, 32, Classes, Small(dropout: 0.1)), Build<double>(32, 32, Classes, Small(dropout: 0.1)));

    /// <summary>A file of release 0.236.1 keeps that release's layers, so it predicts as before; the network now gives logits.</summary>
    [Fact(Timeout = 120000)]
    public async Task FileOfRelease0236_PredictsAsItDid()
    {
        await Task.Yield();
        var options = new VisionTransformerOptions { HiddenDim = 12, NumLayers = 2, NumHeads = 2, MlpDim = 16 };
        TorchvisionClassifierReference.LoadsAnOldFile(Build<double>(8, 8, 3, options, patch: 4), "vision_transformer", probabilities: true);
    }

    [Fact(Timeout = 120000)]
    public async Task Options_AreCheckedAndUsed()
    {
        await Task.Yield();
        void Refuses(Action<VisionTransformerOptions> change)
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Build<float>(32, 32, 4, options));
        }
        Refuses(o => o.HiddenDim = 0);
        Refuses(o => o.NumLayers = 0);
        Refuses(o => o.NumHeads = 5);
        Refuses(o => o.MlpDim = -1);
        Refuses(o => o.DropoutRate = 1);
        Refuses(o => o.AttentionDropoutRate = -0.1);
        Refuses(o => o.LayerNormEpsilon = 0);
        Refuses(o => o.RepresentationSize = 0);
        Refuses(o => o.WeightsFile = " ");
        Assert.Throws<ArgumentException>(() => Build<float>(40, 32, 4, Small()));

        var copy = new VisionTransformerOptions(new VisionTransformerOptions
        {
            HiddenDim = 8, NumLayers = 1, NumHeads = 2, MlpDim = 16, DropoutRate = 0.2, AttentionDropoutRate = 0.3, LayerNormEpsilon = 1e-4,
            RepresentationSize = 5, LabelSmoothing = 0.1, MaxGradNorm = 2, Seed = 3
        });
        Assert.Equal((8, 1, 2, 16, 0.2, 0.3), (copy.HiddenDim, copy.NumLayers, copy.NumHeads, copy.MlpDim, copy.DropoutRate, copy.AttentionDropoutRate));
        Assert.Equal((1e-4, 5, 0.1, 2.0, 3), (copy.LayerNormEpsilon, copy.RepresentationSize, copy.LabelSmoothing, copy.MaxGradNorm, copy.Seed));

        var network = Build<float>(32, 32, 4, copy);
        var block = network.Layers.OfType<TransformerEncoderBlock<float>>().Single();
        Assert.Equal((0.2, 0.2, 1e-4), (block.DropoutRate, block.FfnDropoutRate, block.LayerNormEpsilon));
        Assert.Equal(0.3, Assert.IsType<MultiHeadAttentionLayer<float>>(block.AttentionLayer).AttentionDropoutRate);

        // Dropout changes the training pass only. The final layer starts at 0, so the first scores are compared after a load.
        var dropped = Build<double>(64, 64, Classes, Small(dropout: 0.3));
        dropped.LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource.Generated(TorchvisionClassifierReference.Fill));
        var images = TorchvisionClassifierReference.Images();
        var predicted = dropped.Predict(images).ToArray();
        Assert.Equal(predicted, dropped.Predict(images).ToArray());
        dropped.SetTrainingMode(true);
        Assert.NotEqual(predicted, dropped.ForwardForTraining(images).ToArray());

        double[] Weights(int seed)
        {
            var options = Small();
            options.Seed = seed;
            var seeded = Build<double>(32, 32, 4, options);
            seeded.Predict(new Tensor<double>(new[] { 1, 3, 32, 32 }));
            return seeded.GetParameters().ToArray();
        }
        var first = Weights(3);
        Assert.Equal(first, Weights(3));
        Assert.NotEqual(first, Weights(4));
    }

    /// <summary>The block's inner dropout survives saving and copying.</summary>
    [Fact(Timeout = 120000)]
    public async Task InnerDropout_SurvivesSavingAndCopying()
    {
        await Task.Yield();
        var network = Build<double>(32, 32, 4, Small(dropout: 0.25));
        network.Predict(new Tensor<double>(new[] { 1, 3, 32, 32 }));
        var restored = Build<double>(32, 32, 4, Small());
        restored.Deserialize(network.Serialize());
        foreach (var other in new[] { restored, (VisionTransformer<double>)network.Clone() })
            Assert.All(other.Layers.OfType<TransformerEncoderBlock<double>>(), b => Assert.Equal((0.25, 0.25), (b.DropoutRate, b.FfnDropoutRate)));
    }
}

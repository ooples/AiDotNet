using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.UnitTests.NeuralNetworks.GANs.ImageTranslationReference;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.GANs;

/// <summary>
/// BigGAN against the authors' PyTorch code in double precision: losses, weights, images and scores for three
/// configurations, and what the options promise.
/// </summary>
[Collection("NonParallelIntegration")]
public class BigGANPaperTests
{
    private static BigGANOptions Small() => new()
    {
        LatentSize = 6, NumClasses = 3, ClassEmbeddingDim = 4, ImageChannels = 1, ImageHeight = 16, ImageWidth = 16,
        GeneratorChannels = 2, DiscriminatorChannels = 2, AttentionResolutions = [8],
    };

    private static Tensor<double> Tensor(JsonElement values, params int[] shape) => new(shape, new Vector<double>(Values(values)));

    private static Tensor<double> Classes(JsonElement classes, int count)
    {
        int[] indices = classes.EnumerateArray().Select(c => c.GetInt32()).ToArray();
        var rows = new double[indices.Length * count];
        for (int i = 0; i < indices.Length; i++) rows[i * count + indices[i]] = 1.0;
        return new Tensor<double>([indices.Length, count], new Vector<double>(rows));
    }

    private static IEnumerable<SpectralMapLayer<double>> Maps(ILayer<double> layer)
        => layer is SpectralMapLayer<double> map ? new[] { map } : layer.GetSubLayers().SelectMany(Maps);

    // PyTorch walks parameters in submodule registration order, with each block's maps,
    // normalization and attention together. The serialized vector groups the layer arrays.
    private static List<Tensor<double>> Weights(NeuralNetworkBase<double> network)
    {
        network.MaterializeParameters();
        return network.CollectModelTrainableTensors().ToList();
    }

    private static double[] Flat(NeuralNetworkBase<double> network) => Weights(network).SelectMany(w => w.ToArray()).ToArray();

    private static void Fill(IEnumerable<Tensor<double>> tensors, double[] values)
    {
        int at = 0;
        foreach (var tensor in tensors)
        {
            values.AsSpan(at, tensor.Length).CopyTo(tensor.AsWritableSpan());
            at += tensor.Length;
        }

        Assert.Equal(values.Length, at);
    }

    [Theory(Timeout = 600000)]
    [InlineData("hierarchical_attention")]
    [InlineData("flat_split_orthogonal")]
    [InlineData("logistic")]
    public async Task TrainingAndGeneration_MatchTheAuthorsCode(string configuration)
    {
        await Task.Yield();
        var reference = Load("biggan_reference.json", configuration);
        var c = reference.GetProperty("options");
        int Whole(string name) => c.GetProperty(name).GetInt32();
        double Real(string name) => c.GetProperty(name).GetDouble();
        bool Flag(string name) => c.GetProperty(name).GetBoolean();
        int classes = Whole("n_classes"), side = Whole("resolution"), batch = Whole("batch");
        var options = new BigGANOptions
        {
            LatentSize = Whole("dim_z"), NumClasses = classes, ClassEmbeddingDim = Whole("shared_dim"), ImageHeight = side, ImageWidth = side,
            GeneratorChannels = Whole("G_ch"), DiscriminatorChannels = Whole("D_ch"), UseHierarchicalLatent = Flag("hier"),
            AttentionResolutions = [int.Parse(c.GetProperty("G_attn").GetString() ?? "0") is var at and > 0 ? at : 1],
            UseWideDiscriminator = Flag("D_wide"), PowerIterations = Whole("num_SV_itrs"), SpectralEpsilon = Real("SN_eps"),
            NormalizationEpsilon = Real("BN_eps"), AdamEpsilon = Real("adam_eps"), InitialLearningRate = Real("G_lr"),
            DiscriminatorLearningRate = Real("D_lr"), Beta1 = Real("B1"), Beta2 = Real("B2"), SplitDiscriminatorBatch = Flag("split_D"),
            GeneratorOrthogonalPenalty = Real("G_ortho"), DiscriminatorOrthogonalPenalty = Real("D_ortho"),
            AverageDecay = Real("ema_decay"), AverageStart = Whole("ema_start"), EvaluationMode = Flag("G_eval_mode"),
        };
        bool logistic = c.GetProperty("loss").GetString() == "dcgan";
        var model = new BigGAN<double>(options, lossFunction: logistic ? new BinaryCrossEntropyWithLogitsLoss<double>() : null);
        Fill(Weights(model.Generator), Values(reference.GetProperty("beforeG")));
        Fill(Weights(model.Discriminator), Values(reference.GetProperty("beforeD")));
        var embedding = ((BigGanGeneratorBody<double>)model.Generator.Layers[0]).ClassEmbedding;
        Fill(Maps(model.Generator.Layers[0]).Where(map => !ReferenceEquals(map, embedding)).Select(map => map.SingularVector),
            Values(reference.GetProperty("singularG")));
        Fill(Maps(model.Discriminator.Layers[0]).Select(map => map.SingularVector), Values(reference.GetProperty("singularD")));

        foreach (var step in reference.GetProperty("steps").EnumerateArray())
        {
            var (discriminatorLoss, generatorLoss) = model.TrainStep(
                Tensor(step.GetProperty("x"), batch, 3, side, side), Classes(step.GetProperty("realClasses"), classes),
                Tensor(step.GetProperty("z"), batch, options.LatentSize), Classes(step.GetProperty("fakeClasses"), classes));
            // The library's losses include the orthogonal penalty, which the authors add to the gradient only.
            if (options.GeneratorOrthogonalPenalty == 0.0)
            {
                Assert.Equal(step.GetProperty("lossD").GetDouble(), discriminatorLoss, 6);
                Assert.Equal(step.GetProperty("lossG").GetDouble(), generatorLoss, 6);
            }

            if (step.GetProperty("afterG").GetArrayLength() == 0) continue;
            AssertClose(Values(step.GetProperty("afterD")), Flat(model.Discriminator), "discriminator weights", 1e-6);
            AssertClose(Values(step.GetProperty("afterG")), Flat(model.Generator), "generator weights", 1e-6);
        }

        var labels = Classes(reference.GetProperty("classes"), classes);
        var images = model.GenerateConditional(Tensor(reference.GetProperty("z"), 4, options.LatentSize), labels);
        AssertClose(Values(reference.GetProperty("images")), images.ToArray(), "generated images", 1e-6);
        AssertClose(Values(reference.GetProperty("scores")), model.DiscriminateConditional(images, labels).ToArray(), "scores", 1e-5);
    }

    [Theory]
    [InlineData(32, new[] { 4, 4, 4, 4 }, new[] { 4, 4, 4, 4 }, 2)]
    [InlineData(64, new[] { 16, 16, 8, 4, 2 }, new[] { 1, 2, 4, 8, 16 }, 4)]
    [InlineData(128, new[] { 16, 16, 8, 4, 2, 1 }, new[] { 1, 2, 4, 8, 16, 16 }, 5)]
    [InlineData(256, new[] { 16, 16, 8, 8, 4, 2, 1 }, new[] { 1, 2, 4, 8, 8, 16, 16 }, 6)]
    public void Widths_AreTheAuthorsTables(int side, int[] generator, int[] discriminator, int halvings)
    {
        int stages = BigGanArchitecture.Stages(side, side);
        Assert.Equal(generator, BigGanArchitecture.GeneratorWidths(stages));
        var (widths, downsample) = BigGanArchitecture.DiscriminatorBlocks(stages);
        Assert.Equal(discriminator, widths);
        Assert.Equal(halvings, downsample.Count(halve => halve));
    }

    [Theory]
    [InlineData(16, 4)]
    [InlineData(8, 0)]
    public void SmallDiscriminator_UsesTheAuthorsAttentionTable(int resolution, int count)
    {
        var options = Small();
        options.LatentSize = 8;
        options.ImageHeight = options.ImageWidth = 32;
        options.AttentionResolutions = [resolution];
        using var model = new BigGAN<double>(options);
        var discriminator = Assert.IsType<BigGanDiscriminatorBody<double>>(model.Discriminator.Layers[0]);
        Assert.Equal(count, discriminator.AttentionCount);
    }

    // Counted with the authors' code for 128x128 images, 96 channels and 1000 classes.
    [Fact(Timeout = 900000)]
    public async Task Defaults_AreTheAuthorsImageNetModel()
    {
        await Task.Yield();
        var model = new BigGAN<float>(new BigGANOptions { Initialization = ImageTranslationInitialization.Normal, AverageDecay = 0.0 });
        model.Generator.MaterializeParameters();
        model.Discriminator.MaterializeParameters();
        Assert.Equal(70_433_988L, model.Generator.TrainableParameterCount);
        Assert.Equal(87_982_370L, model.Discriminator.TrainableParameterCount);
    }

    [Fact]
    public void SpectralNormalization_OnlyTrainingAdvancesTheStoredVector()
    {
        var layer = new SpectralMapLayer<double>(SpectralMapKind.Linear, 2, 2, 1, false, 2, 1e-6,
            BigGanArchitecture.Initialization<double>(ImageTranslationInitialization.Normal));
        Fill([layer.Weights], [2.0, 0.0, 0.0, 1.0]);
        Fill([layer.SingularVector], [1.0, 1.0]);
        var input = new Tensor<double>([1, 2], new Vector<double>(new[] { 1.0, 0.0 }));

        // With W = diag(2, 1) each power iteration multiplies the ratio of the left
        // vector's coordinates by four. The spectral estimate is the length of W v.
        layer.SetTrainingMode(false);
        Assert.Equal(2 * Math.Sqrt(5.0 / 17), layer.Forward(input)[0, 0], 10);
        Assert.Equal(new[] { 1.0, 1.0 }, layer.SingularVector.ToArray());

        layer.SetTrainingMode(true);
        Assert.Equal(2 * Math.Sqrt(65.0 / 257), layer.Forward(input)[0, 0], 10);
        var trained = layer.SingularVector.ToArray();
        Assert.Equal(16 / Math.Sqrt(257), trained[0], 10);
        Assert.Equal(1 / Math.Sqrt(257), trained[1], 10);

        layer.SetTrainingMode(false);
        Assert.Equal(2 * Math.Sqrt(1025.0 / 4097), layer.Forward(input)[0, 0], 10);
        Assert.Equal(trained, layer.SingularVector.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task OrthogonalWeights_HaveOrthonormalRowsOrColumns()
    {
        await Task.Yield();
        foreach (var (outputs, inputs) in new[] { (150, 200), (200, 150) })
        {
            var weights = new SpectralMapLayer<double>(SpectralMapKind.Linear, inputs, outputs, 1, false, 1, 1e-6,
                BigGanArchitecture.Initialization<double>(ImageTranslationInitialization.Orthogonal)).Weights;
            int count = Math.Min(outputs, inputs);
            for (int i = 0; i < count; i += 37)
            {
                for (int j = 0; j < count; j += 41)
                {
                    double product = 0;
                    for (int k = 0; k < Math.Max(outputs, inputs); k++)
                        product += outputs <= inputs ? weights[i, k] * weights[j, k] : weights[k, i] * weights[k, j];
                    Assert.Equal(i == j ? 1.0 : 0.0, product, 10);
                }
            }
        }
    }

    [Theory(Timeout = 300000)]
    [InlineData(0)]
    [InlineData(3)]
    public async Task SavedLoadedAndClonedModels_GenerateTheSame(int averageStart)
    {
        await Task.Yield();
        var options = Small();
        options.AverageDecay = 0.5;
        options.AverageStart = averageStart;
        using var model = new BigGAN<double>(options);
        for (int step = 0; step < 2; step++)
            model.TrainStep(Random(1 + step, 4, 1, 16, 16), model.CreateOneHotLabels(4, 1), Random(5 + step, 4, 6), model.CreateOneHotLabels(4, 2));

        var input = model.JoinNoiseAndClasses(Random(3, 3, 6), model.CreateOneHotLabels(3, 2));
        var expected = model.Predict(input).ToArray();
        Assert.Equal(expected, model.Predict(input).ToArray());
        Assert.NotEqual(expected, model.GenerateConditional(Random(3, 3, 6), model.CreateOneHotLabels(3, 0)).ToArray());
        var beforeAverage = Flat(model.AveragedGenerator!);
        if (averageStart == 3)
            Assert.Equal(Flat(model.Generator), beforeAverage);
        else
            Assert.NotEqual(expected, model.Generator.Predict(input).ToArray());
        Assert.Equal(expected, model.Clone().Predict(input).ToArray());
        using var loaded = new BigGAN<double>(options);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Predict(input).ToArray());

        // The model round trip above is sufficient for inference. Training also needs the
        // Adam moments and step counter held by each of the two optimizers.
        static AiDotNet.Models.Checkpoint<double, Tensor<double>, Tensor<double>> Capture(NeuralNetworkBase<double> network)
            => new(network, network.ResolveTrainingOptimizer(), epoch: 0, step: 2, metrics: new());

        var generatorState = Capture(model.Generator);
        var discriminatorState = Capture(model.Discriminator);
        generatorState.RestoreOptimizer(loaded.Generator.ResolveTrainingOptimizer());
        discriminatorState.RestoreOptimizer(loaded.Discriminator.ResolveTrainingOptimizer());
        foreach (var copy in new[] { model, loaded })
            copy.TrainStep(Random(8, 4, 1, 16, 16), copy.CreateOneHotLabels(4, 0), Random(9, 4, 6), copy.CreateOneHotLabels(4, 1));
        AssertClose(Flat(model.Discriminator), Flat(loaded.Discriminator), "resumed discriminator weights", 1e-9);
        var generator = Flat(model.Generator);
        AssertClose(generator, Flat(loaded.Generator), "resumed generator weights", 1e-9);

        // At step three averaging must start even when the first two updates copied the live weights.
        // A reset counter would copy the third update too, instead of blending it with the second.
        var expectedAverage = beforeAverage.Zip(generator, (previous, current) => 0.5 * (previous + current)).ToArray();
        Assert.NotEqual(generator, expectedAverage);
        AssertClose(expectedAverage, Flat(model.AveragedGenerator!), "generator average at step three", 1e-9);
        AssertClose(expectedAverage, Flat(loaded.AveragedGenerator!), "resumed generator average", 1e-9);
        AssertClose(model.Predict(input).ToArray(), loaded.Predict(input).ToArray(), "images after a resumed step", 1e-9);
    }

    [Fact(Timeout = 120000)]
    public async Task TruncatedNoise_StaysWithinTheThresholdAndKeepsItsDistribution()
    {
        await Task.Yield();
        var options = Small();
        options.UseTruncation = true;
        foreach (var (threshold, variance) in new[] { (0.5, 0.0806), (2.0, 0.7737) })
        {
            options.TruncationThreshold = threshold;
            var noise = new BigGAN<double>(options).GenerateRandomNoiseTensor(1000, 20).ToArray();
            Assert.All(noise, v => Assert.InRange(v, -threshold, threshold));
            // The variance of a normal distribution cut off at the threshold.
            Assert.InRange(noise.Average(v => v * v), variance * 0.95, variance * 1.05);
        }
    }

    [Fact(Timeout = 600000)]
    public async Task EveryTrainingSetting_ChangesTraining()
    {
        await Task.Yield();
        double[] Train(Action<BigGANOptions> change, Action<BigGAN<double>>? aid = null, bool generator = true)
        {
            var options = Small();
            options.Seed = 7;
            change(options);
            var model = new BigGAN<double>(options);
            int seed = 11;
            foreach (var weight in Weights(model.Generator).Concat(Weights(model.Discriminator)))
                Fill([weight], Random(seed++, weight.Length).ToArray());
            aid?.Invoke(model);
            model.TrainStep(Random(1, 4, 1, 16, 16), model.CreateOneHotLabels(4, 1), Random(2, 4, 6), model.CreateOneHotLabels(4, 2));
            return Flat(generator ? model.Generator : model.Discriminator);
        }

        var plain = Train(_ => { });
        var plainDiscriminator = Train(_ => { }, generator: false);
        Assert.NotEqual(plain, Train(o => o.CriticIterations = 2));
        Assert.NotEqual(plain, Train(o => o.GeneratorOrthogonalPenalty = 0.01));
        Assert.NotEqual(plain, Train(o => o.MaxGradNorm = 1e-9));
        Assert.NotEqual(plain, Train(o => o.UseSpectralNormalization = false));
        Assert.NotEqual(plain, Train(_ => { }, m => m.EnableFeatureMatching()));
        Assert.NotEqual(plainDiscriminator, Train(o => o.DiscriminatorOrthogonalPenalty = 0.01, generator: false));
        Assert.NotEqual(plainDiscriminator, Train(_ => { }, m => m.EnableGradientPenalty(true, 5.0), generator: false));
        Assert.NotEqual(plain.Length, Train(o => o.UseSelfAttention = false).Length);
    }

    [Fact(Timeout = 120000)]
    public async Task PlainNoise_TrainsAndGeneratesWithoutAClass()
    {
        await Task.Yield();
        var model = new BigGAN<double>(Small());
        var embedding = ((BigGanGeneratorBody<double>)model.Generator.Layers[0]).ClassEmbedding.Weights;
        var before = embedding.ToArray();
        model.Train(Random(1, 2, 6), Random(2, 2, 1, 16, 16));
        Assert.Equal(before, embedding.ToArray());
        Assert.Equal(new[] { 1, 1, 16, 16 }, model.Predict(Random(3, 6)).Shape.ToArray());
    }

    [Fact]
    public void Seed_FixesTheUntrainedWeights()
    {
        double[] Untrained(int seed)
        {
            var options = Small();
            options.Seed = seed;
            var model = new BigGAN<double>(options);
            var weights = Flat(model.Generator).Concat(Flat(model.Discriminator));
            var buffers = model.Generator.CollectRegisteredBuffers().Concat(model.Discriminator.CollectRegisteredBuffers());
            return weights.Concat(buffers.SelectMany(t => t.ToArray())).ToArray();
        }

        Assert.Equal(Untrained(4), Untrained(4));
        Assert.NotEqual(Untrained(4), Untrained(5));
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(0.5)]
    public void ConditionalGeneration_UsesConstructedDimensions(double averageDecay)
    {
        var options = Small();
        options.AverageDecay = averageDecay;
        using var model = new BigGAN<double>(options);
        options.LatentSize = 12;
        options.NumClasses = 4;
        options.ImageHeight = options.ImageWidth = 32;
        var metadata = model.GetModelMetadata();
        Assert.Equal(16, metadata.Properties["ImageHeight"]);
        Assert.Equal(16, metadata.Properties["ImageWidth"]);
        Assert.Equal(6, model.LatentSize);
        Assert.Equal(3, model.NumClasses);
        var labels = model.CreateOneHotLabels(2, 2);
        Assert.Equal(new[] { 2, 3 }, labels.Shape.ToArray());
        var noise = Random(3, 2, 6);
        var images = model.GenerateConditional(noise, labels);
        Assert.Equal(new[] { 2, 1, 16, 16 }, images.Shape.ToArray());
        Assert.Throws<ArgumentOutOfRangeException>(() => model.CreateOneHotLabels(2, 3));
    }

    [Fact]
    public void SettingsOutOfRange_AreRefused()
    {
        foreach (Action<BigGANOptions> change in new Action<BigGANOptions>[]
        {
            o => o.LatentSize = 7, o => o.ImageHeight = 18, o => o.ImageWidth = 4, o => o.NumClasses = 0, o => o.PowerIterations = 0,
            o => o.AverageDecay = 1, o => o.TruncationThreshold = 0, o => o.AttentionResolutions = [0], o => o.Initialization = (ImageTranslationInitialization)99, o => o.Beta2 = 1, o => o.CriticIterations = 0,
            o => o.GeneratorOrthogonalPenalty = double.PositiveInfinity, o => o.DiscriminatorOrthogonalPenalty = double.PositiveInfinity,
        })
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => new BigGAN<double>(options));
        }
    }
}

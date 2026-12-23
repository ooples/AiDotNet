using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.ImageEditing;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Transformers;

/// <summary>BrushNet, BrushNetX, BrushEdit and TurboFill as models: training, saving, copying, their options and their errors.</summary>
public class BrushNetModelTrainingTests
{
    [Theory]
    [InlineData("BrushNet")]
    [InlineData("BrushNetX")]
    [InlineData("BrushEdit")]
    public async Task Builder_TrainsOnlyTheSecondNetwork_SavesAndLoads(string name)
    {
        var model = Create(name);
        var unet = Network(model);
        var before = unet.GetParameters().ToArray();
        var pictures = Values(2, 3, 16, 16);
        var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(model,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                MaxIterations = 2, BatchSize = 2, UseEarlyStopping = false, InitialLearningRate = 1e-3
            });
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(DataLoaders.FromTensors(pictures, pictures))
            .BuildAsync();

        var input = Values(1, 9, 8, 8);
        var trained = model.NoisePredictor.PredictNoise(input, 300).ToArray();
        Assert.Equal(before, unet.GetParameters().ToArray());
        Assert.NotEqual(Create(name).NoisePredictor.PredictNoise(input, 300).ToArray(), trained);

        string path = Path.GetTempFileName();
        try
        {
            result.SaveModel(path);
            LatentDiffusionModelBase<float>? target = null;
            var loaded = AiModelResult<float, Tensor<float>, Tensor<float>>.LoadModel(path, _ => target = Create(name, seed: 9));
            Assert.NotNull(loaded);
            Assert.NotNull(target);
            Assert.Equal(trained, target?.NoisePredictor.PredictNoise(input, 300).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>The denoiser holds both networks, so a model that also listed them would save every weight twice.</summary>
    [Theory]
    [InlineData("BrushNet")]
    [InlineData("BrushNetX")]
    [InlineData("BrushEdit")]
    [InlineData("TurboFill")]
    public void EveryWeight_CountsOnce(string name)
    {
        var model = Create(name);
        long networks = ((NoisePredictorBase<float>)model.NoisePredictor).ParameterCount + ((VAEModelBase<float>)model.VAE).ParameterCount;
        Assert.Equal(networks, model.ParameterCount);
        Assert.Equal(networks, model.GetParameterChunks().Sum(chunk => (long)chunk.Length));
    }

    [Fact]
    public void ACopy_KeepsTheTrainedSecondNetwork()
    {
        var model = Create("BrushNet");
        model.Train(Values(1, 3, 16, 16), Values(1, 3, 16, 16));
        var input = Values(1, 9, 8, 8);
        var expected = model.NoisePredictor.PredictNoise(input, 300).ToArray();
        var copy = Assert.IsType<BrushNetModel<float>>(model.Clone());
        Assert.Equal(expected, copy.NoisePredictor.PredictNoise(input, 300).ToArray());

        copy.Train(Values(1, 3, 16, 16), Values(1, 3, 16, 16));
        Assert.NotEqual(expected, copy.NoisePredictor.PredictNoise(input, 300).ToArray());
        Assert.Equal(expected, model.NoisePredictor.PredictNoise(input, 300).ToArray());
    }

    [Fact]
    public void AnUntrainedUNet_IsRefused_UnlessItIsTrainedToo()
    {
        var pictures = Values(1, 3, 16, 16);
        var frozen = new BrushNetModel<float>(predictor: UNet(4, trained: false), vae: Vae(), seed: 1);
        Assert.Contains("TrainBaseNetwork", Assert.Throws<InvalidOperationException>(() => frozen.Train(pictures, pictures)).Message);

        var both = new BrushNetModel<float>(options: new BrushNetOptions<float> { TrainBaseNetwork = true, Seed = 1 },
            predictor: UNet(4, trained: false), vae: Vae(), seed: 1);
        var before = Network(both).GetParameters().ToArray();
        both.Train(pictures, pictures);
        Assert.NotEqual(before, Network(both).GetParameters().ToArray());
    }

    /// <summary>Until now these models had one U-Net with nine channels. Such a file must not load.</summary>
    [Theory]
    [InlineData("BrushNet")]
    [InlineData("BrushNetX")]
    [InlineData("BrushEdit")]
    [InlineData("TurboFill")]
    public void AModelSavedWithOneNineChannelUNet_IsRefused(string name)
    {
        var old = new SDXLInpaintingModel<float>(predictor: UNet(9), vae: Vae(), seed: 1);
        var state = new MemoryStream();
        old.SaveState(state);
        state.Position = 0;
        var target = Create(name);
        var before = target.GetParameterChunks().Select(chunk => chunk.ToArray()).ToArray();
        Assert.Contains("parameter", Assert.ThrowsAny<InvalidOperationException>(() => target.LoadState(state)).Message, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(before, target.GetParameterChunks().Select(chunk => chunk.ToArray()).ToArray());
    }

    [Fact]
    public void AUNetThatReadsTheMask_IsRefused() =>
        Assert.Contains("4 channels", Assert.Throws<ArgumentException>(() => new BrushNetModel<float>(predictor: UNet(9), vae: Vae())).Message);

    [Fact]
    public void BrushEdit_EditsWithAMaskOrAPlanner()
    {
        Tensor<float> image = Values(1, 3, 16, 16), mask = new(new[] { 1, 1, 16, 16 });
        for (int i = 0; i < 128; i++) mask[i] = 1f;
        var planner = new Planner(new ImageEditPlan<float>(mask, "an empty street"));
        var texts = new Texts();
        BrushEditModel<float> New(IImageEditPlanner<float>? used) => new(options: new BrushEditOptions<float> { Planner = used },
            predictor: UNet(4), vae: Vae(), conditioner: texts, seed: 1);
        float[] Edit(BrushEditModel<float> model, Tensor<float>? given, string prompt) => model.GenerateFromImages(
            new DiffusionImageConditions<float> { SourceImage = image, Mask = given }, prompt, numInferenceSteps: 2, seed: 4).ToArray();

        Assert.Contains("Planner", Assert.Throws<InvalidOperationException>(() => Edit(New(null), null, "remove the car")).Message);
        var expected = Edit(New(null), mask, "an empty street");
        Assert.Equal(expected, Edit(New(planner), null, "remove the car"));
        Assert.Equal(new[] { "remove the car" }, planner.Instructions);
        Assert.Contains("an empty street", texts.Seen);
        Assert.DoesNotContain("remove the car", texts.Seen);
        Assert.Equal(expected, Edit(New(planner), mask, "an empty street"));
        Assert.Single(planner.Instructions);
    }

    [Fact]
    public void TurboFill_UsesTheDistilledTimesteps_AndRefusesToTrain()
    {
        var model = Create("TurboFill");
        model.Scheduler.SetTimesteps(4);
        Assert.Equal(new[] { 999, 749, 499, 249 }, model.Scheduler.Timesteps);
        Assert.Equal(0.0, model.GuidanceScale);
        Assert.Contains("discriminator", Assert.Throws<NotSupportedException>(() =>
            model.Train(Values(1, 3, 16, 16), Values(1, 3, 16, 16))).Message);
    }

    [Fact]
    public void Options_HaveThePublishedDefaults_AreCheckedAndCopied()
    {
        var options = new BrushEditOptions<float>();
        Assert.Equal((1.0, 0.0, 1.0, false, false, 0.0, 0.0), (options.ConditioningScale, options.ConditioningStart, options.ConditioningEnd,
            options.GuessMode, options.TrainBaseNetwork, options.Inpainting.PasteBlurRadius, options.Inpainting.FullTrainingMaskProbability));
        Assert.Throws<ArgumentOutOfRangeException>(() => options.ConditioningScale = -1);
        Assert.Throws<ArgumentOutOfRangeException>(() => options.ConditioningStart = 1.5);
        Assert.Throws<ArgumentOutOfRangeException>(() => options.ConditioningEnd = double.NaN);
        options.Inpainting.PasteBlurRadius = -1;
        Assert.Throws<ArgumentOutOfRangeException>(() => options.Inpainting.Validate());

        var planner = new Planner(new ImageEditPlan<float>(new Tensor<float>(new[] { 1, 1, 1, 1 }), string.Empty));
        var set = new BrushEditOptions<float>
        {
            ConditioningScale = 0.5, ConditioningStart = 0.1, ConditioningEnd = 0.9, GuessMode = true, TrainBaseNetwork = true, Planner = planner,
            Inpainting = new DiffusionInpaintingOptions { PasteBlurRadius = 3.5 }
        };
        var copy = new BrushEditOptions<float>(set);
        Assert.Equal((0.5, 0.1, 0.9, true, true, 3.5), (copy.ConditioningScale, copy.ConditioningStart, copy.ConditioningEnd,
            copy.GuessMode, copy.TrainBaseNetwork, copy.Inpainting.PasteBlurRadius));
        Assert.Same(planner, copy.Planner);
    }

    /// <summary>The original comes back unchanged away from the mask, and the generated image inside it.</summary>
    [Fact]
    public void PasteBlur_FadesOutAroundTheMask()
    {
        var image = Values(1, 3, 32, 32);
        var mask = new Tensor<float>(new[] { 1, 1, 32, 32 });
        for (int row = 0; row < 32; row++)
            for (int column = 0; column < 8; column++) mask[(row * 32) + column] = 1f;
        float[] Run(bool preserve, double blur) => new BrushNetModel<float>(options: new BrushNetOptions<float>
        {
            Inpainting = new DiffusionInpaintingOptions { PreserveUnmaskedPixels = preserve, PasteBlurRadius = blur }
        }, predictor: UNet(4), vae: Vae(), conditioner: new Texts(), seed: 1).GenerateFromImages(
            new DiffusionImageConditions<float> { SourceImage = image, Mask = mask }, "a", numInferenceSteps: 2, seed: 4).ToArray();

        float[] generated = Run(false, 0), hard = Run(true, 0), soft = Run(true, 2), original = image.ToArray();
        int between = 0;
        for (int i = 0; i < original.Length; i++)
        {
            int column = i % 32;
            Assert.Equal(column < 8 ? generated[i] : original[i], hard[i], 5);
            if (column < 8) Assert.Equal(generated[i], soft[i], 5);
            else if (column >= 20) Assert.Equal(original[i], soft[i], 5);
            else if (Math.Abs(soft[i] - original[i]) > 1e-3 && Math.Abs(soft[i] - generated[i]) > 1e-3) between++;
        }
        Assert.True(between > 0);
    }

    private static UNetNoisePredictor<float> Network(LatentDiffusionModelBase<float> model) =>
        Assert.IsType<BrushNetNoisePredictor<float>>(model.NoisePredictor).GetTextToImageNetwork();

    private static LatentDiffusionModelBase<float> Create(string name, int seed = 1) => name switch
    {
        "BrushNet" => new BrushNetModel<float>(options: new BrushNetOptions<float> { Seed = 1 }, predictor: UNet(4, seed: seed), vae: Vae(), seed: seed),
        "BrushNetX" => new BrushNetXModel<float>(options: new BrushNetOptions<float> { Seed = 1 }, predictor: UNet(4, seed: seed), vae: Vae(), seed: seed),
        "BrushEdit" => new BrushEditModel<float>(options: new BrushEditOptions<float> { Seed = 1 }, predictor: UNet(4, seed: seed), vae: Vae(), seed: seed),
        "TurboFill" => new TurboFillModel<float>(predictor: UNet(4, seed: seed), vae: Vae(), seed: seed),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, null)
    };

    private static UNetNoisePredictor<float> UNet(int channels, bool trained = true, int seed = 1)
    {
        var unet = new UNetNoisePredictor<float>(inputChannels: channels, outputChannels: 4, baseChannels: 32, channelMultipliers: [1, 2],
            numResBlocks: 1, attentionResolutions: [1], contextDim: 8, numHeads: 2, inputHeight: 8, seed: seed);
        if (trained)
        {
            // Any weights with an output layer that is not zero.
            unet.LoadTorchWeights(TorchTensorSource.Generated((name, shape, offset, values) =>
            {
                double fan = Math.Sqrt(shape.Skip(1).Aggregate(1, (count, size) => count * size));
                for (int i = 0; i < values.Length; i++) values[i] = 0.4 * Math.Sin((0.7 * (offset + i)) + name.Length + seed) / fan;
            }));
        }
        return unet;
    }

    private static StandardVAE<float> Vae() => new(inputChannels: 3, latentChannels: 4, baseChannels: 32, channelMultipliers: [1, 2],
        numResBlocksPerLevel: 1, seed: 3);

    private static Tensor<float> Values(int batch, int channels, int height, int width)
    {
        var random = new Random(1);
        return new Tensor<float>(new[] { batch, channels, height, width }, new Vector<float>(
            Enumerable.Range(0, batch * channels * height * width).Select(_ => (float)(random.NextDouble() - 0.5)).ToArray()));
    }

    private sealed class Planner : IImageEditPlanner<float>
    {
        private readonly ImageEditPlan<float> _plan;

        public Planner(ImageEditPlan<float> plan) => _plan = plan;

        public List<string> Instructions { get; } = new();

        public ImageEditPlan<float> Plan(Tensor<float> image, string instruction)
        {
            Instructions.Add(instruction);
            return _plan;
        }
    }

    /// <summary>Gives every text its own embedding and records the texts.</summary>
    private sealed class Texts : IConditioningModule<float>
    {
        public List<string> Seen { get; } = new();
        public int EmbeddingDimension => 8;
        public ConditioningType ConditioningType => ConditioningType.Text;
        public bool ProducesPooledOutput => false;
        public int MaxSequenceLength => 2;
        public Tensor<float> Encode(Tensor<float> input) => EncodeText(input);
        public Tensor<float> EncodeText(Tensor<float> tokenIds, Tensor<float>? attentionMask = null) => new(new[] { 1, 2, 8 },
            new Vector<float>(Enumerable.Range(0, 16).Select(i => (float)Math.Sin(i + tokenIds[0])).ToArray()));
        public Tensor<float> GetPooledEmbedding(Tensor<float> sequenceEmbeddings) => new(new[] { 1, 8 });
        public Tensor<float> GetUnconditionalEmbedding(int batchSize) => new(new[] { batchSize, 2, 8 });
        public Tensor<float> TokenizeBatch(string[] texts) => throw new NotSupportedException();

        public Tensor<float> Tokenize(string text)
        {
            Seen.Add(text);
            return new Tensor<float>(new[] { 1, 1 }, new Vector<float>(new[] { (float)text.Length }));
        }
    }
}

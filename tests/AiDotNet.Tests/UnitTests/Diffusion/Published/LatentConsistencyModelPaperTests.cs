using System;
using System.IO;
using System.Linq;
using AiDotNet.Diffusion.FastGeneration;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.Diffusion.Conditioning;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Published;

/// <summary>The latent consistency model against diffusers' LatentConsistencyModelPipeline.</summary>
public class LatentConsistencyModelPaperTests
{
    /// <summary>Draws the reference's latents and, after each step but the last, its fresh noise.</summary>
    private sealed class FromReferenceNoise : LatentConsistencyModel<double>
    {
        private int _drawn;

        public FromReferenceNoise(UNetNoisePredictor<double> unet, StableDiffusion15Model<double> parts)
            : base(unet: unet, vae: Assert.IsType<StandardVAE<double>>(parts.VAE), conditioner: parts.Conditioner) { }

        protected override Tensor<double> SampleNoiseTensor(int[] shape, Random rng) =>
            StableDiffusionReference.Tensor(_drawn++ == 0 ? "latents" : $"lcm_noise{_drawn - 1}", shape);
    }

    private static UNetNoisePredictor<double> UNet(int timeConditionDim = 6) => new(
        inputChannels: 4, outputChannels: 4, baseChannels: 32, channelMultipliers: new[] { 1, 2 }, numResBlocks: 1,
        attentionResolutions: new[] { 1 }, contextDim: 16, numHeads: 8, inputHeight: 8, seed: 3, timeConditionDim: timeConditionDim);

    private static UNetNoisePredictor<double> ReferenceUNet()
    {
        var unet = UNet();
        unet.LoadTorchWeights(StableDiffusionReference.Weights("lcm"));
        return unet;
    }

    private static FromReferenceNoise Model(StableDiffusionReference reference, UNetNoisePredictor<double> unet) => new(unet,
        new StableDiffusion15Model<double>(options: new StableDiffusion15Options<double> { Pretrained = reference.Checkpoint(), Seed = 5 }));

    private static double[] Expected(string name) => StableDiffusionReference.Values("latent_consistency", name);

    [Theory]
    [InlineData(null, "image")]
    [InlineData(1.0, "image_unguided")]
    public void GenerateFromText_MatchesDiffusersPipeline(double? guidanceScale, string expected)
    {
        using var reference = new StableDiffusionReference();
        var model = Model(reference, ReferenceUNet());
        var image = model.GenerateFromText("a cat", width: 16, height: 16, numInferenceSteps: 3, guidanceScale: guidanceScale);
        Assert.Equal(TextEncoderReference.Required<JArray>(StableDiffusionReference.Part("latent_consistency"), "timesteps")
            .Select(t => (int)t), model.Scheduler.Timesteps);
        TextEncoderReference.Same(Expected(expected), image, expected, 1e-9);
    }

    [Fact]
    public void TheGuidanceScale_IsReadOnlyWhileGenerating_AndCostsOnePrediction()
    {
        using var reference = new StableDiffusionReference();
        var unet = ReferenceUNet();
        var sample = StableDiffusionReference.Tensor("sample", 1, 4, 8, 8);
        var context = StableDiffusionReference.Tensor("context", 1, 5, 16);
        var before = unet.PredictNoise(sample, 125, context).ToArray();
        using (unet.BeginGuidance(3.0))
            Assert.NotEqual(before, unet.PredictNoise(sample, 125, context).ToArray());
        Assert.Equal(before, unet.PredictNoise(sample, 125, context).ToArray());
        Assert.False(unet.SupportsCFG);
        Assert.False(Model(reference, unet).SupportsNegativePrompt);
    }

    [Fact]
    public void Defaults_AreThePublishedOnes()
    {
        var model = new LatentConsistencyModel<float>();
        Assert.IsType<LCMScheduler<float>>(model.Scheduler);
        Assert.Equal(8.5, model.GuidanceScale);
        Assert.False(model.NoisePredictor.SupportsCFG);
    }

    [Fact]
    public void ANetworkWithoutTheGuidanceInput_IsGuidedWithTwoPredictions()
    {
        var model = new LatentConsistencyModel<double>(unet: UNet(timeConditionDim: 0));
        Assert.True(model.NoisePredictor.SupportsCFG);
        Assert.Equal(1.5, model.GuidanceScale);
    }

    [Fact]
    public void ANegativePrompt_IsRefused()
    {
        using var reference = new StableDiffusionReference();
        var model = Model(reference, ReferenceUNet());
        var image = new Tensor<double>(new[] { 1, 3, 16, 16 });
        var mask = new Tensor<double>(new[] { 1, 1, 16, 16 });
        foreach (var generate in new Action[]
        {
            () => model.GenerateFromText("a cat", "dog", 16, 16),
            () => model.ImageToImage(image, "a cat", "dog"),
            () => model.Inpaint(image, mask, "a cat", "dog"),
        })
        {
            var error = Assert.Throws<ArgumentException>(generate);
            Assert.Contains("negative prompt", error.Message);
            Assert.Contains("guidance is built into the distilled network", error.Message);
        }
    }

    [Fact]
    public void MoreStepsThanTheTeacherTook_AreRefusedWithTheLimit()
    {
        using var reference = new StableDiffusionReference();
        var model = Model(reference, ReferenceUNet());
        var image = new Tensor<double>(new[] { 1, 3, 16, 16 });
        var mask = new Tensor<double>(new[] { 1, 1, 16, 16 });
        foreach (Func<Tensor<double>> generate in new Func<Tensor<double>>[]
        {
            () => model.GenerateFromText("a cat", width: 16, height: 16, numInferenceSteps: 51),
            () => model.ImageToImage(image, "a cat", numInferenceSteps: 51),
            () => model.Inpaint(image, mask, "a cat", numInferenceSteps: 51),
        })
        {
            string message = Assert.Throws<ArgumentOutOfRangeException>(() => generate()).Message;
            Assert.Contains("51", message);
            Assert.Contains("50", message);
        }
    }

    [Fact]
    public void Inpaint_TakesFourStepsByDefault()
    {
        using var reference = new StableDiffusionReference();
        var model = Model(reference, ReferenceUNet());
        model.Inpaint(new Tensor<double>(new[] { 1, 3, 16, 16 }), new Tensor<double>(new[] { 1, 1, 16, 16 }), "a cat");
        Assert.Equal(4, model.Scheduler.Timesteps.Length);
    }

    [Fact]
    public void CloneAndSave_KeepTheGuidanceInput()
    {
        var unet = ReferenceUNet();
        var sample = StableDiffusionReference.Tensor("sample", 1, 4, 8, 8);
        var context = StableDiffusionReference.Tensor("context", 1, 5, 16);
        double[] Guided(UNetNoisePredictor<double> from)
        {
            using var guidance = from.BeginGuidance(8.5);
            Assert.NotNull(guidance);
            return from.PredictNoise(sample, 125, context).ToArray();
        }

        var expected = Guided(unet);
        Assert.Equal(expected, Guided(Assert.IsType<UNetNoisePredictor<double>>(unet.Clone())));
        using var saved = new MemoryStream();
        unet.SaveState(saved);
        saved.Position = 0;
        var loaded = UNet();
        loaded.LoadState(saved);
        Assert.Equal(expected, Guided(loaded));
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(2)]
    public void AnImpossibleEmbeddingWidth_IsRefused(int width) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => UNet(width));
}

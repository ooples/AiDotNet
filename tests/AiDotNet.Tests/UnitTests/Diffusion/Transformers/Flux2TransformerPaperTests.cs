using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Transformers;

/// <summary>FLUX.2's transformer against diffusers' Flux2Transformer2DModel, with Flux2Pipeline's packing around it.</summary>
[Collection("FoundationScaleSerial")]
public class Flux2TransformerPredictorPaperTests
{
    internal static Flux2TransformerOptions Small(string name) => new()
    {
        InputChannels = 3,
        NumJointLayers = 2,
        NumSingleLayers = 1,
        NumHeads = 2,
        HeadDimension = 12,
        MlpRatio = 1.5,
        RotaryAxisDimensions = new[] { 2, 2, 4, 4 },
        ContextDimension = 6,
        UseGuidanceEmbedding = name == "flux_2_dev",
    };

    private static Flux2TransformerPredictor<double> Load(string name, PretrainedSource source) =>
        new(new Flux2TransformerOptions(Small(name)) { Pretrained = source });

    private static Tensor<double> PredictEach(MMDiTNoisePredictor<double> model, DiffusionTransformerReference reference) =>
        model.PredictNoiseWithEmbedding(reference.Input("sample"), model.GetTimestepEmbedding(reference.Input("timesteps")), reference.Input("text"));

    [Theory]
    [InlineData("flux_2_dev", false)]
    [InlineData("flux_2_klein", false)]
    [InlineData("flux_2_dev", true)]
    public void MatchesDiffusers_ForwardLossGradientsAndOneStep(string name, bool checkpointing)
    {
        using var reference = new DiffusionTransformerReference(name);
        // The checkpoint stores a single-stream block's queries, keys, values and feed-forward input as one matrix.
        reference.CheckAgainst(
            source =>
            {
                var model = Load(name, source);
                model.ActivationCheckpointingEnabled = checkpointing;
                return model;
            },
            model => PredictEach(model, reference),
            extraParameters: 3);
    }

    [Theory]
    [InlineData("flux_2_dev")]
    [InlineData("flux_2_klein")]
    public void PredictNoise_MatchesDiffusers(string name)
    {
        using var reference = new DiffusionTransformerReference(name);
        using var model = Load(name, reference.Checkpoint());
        DiffusionTransformerReference.Same(
            reference.OutputAt300, model.PredictNoise(reference.Input("sample"), 300, reference.Input("text")), "at 300");
    }

    [Fact]
    public void AnotherGuidanceScale_MatchesDiffusers()
    {
        using var reference = new DiffusionTransformerReference("flux_2_dev");
        using var model = new Flux2TransformerPredictor<double>(
            new Flux2TransformerOptions(Small("flux_2_dev")) { GuidanceScale = 1.5, Pretrained = reference.Checkpoint() });
        DiffusionTransformerReference.Same(reference.OutputAtOtherScale, PredictEach(model, reference), "scale 1.5");
        var (sample, text) = (reference.Input("sample"), reference.Input("text"));
        DiffusionTransformerReference.Same(reference.OutputAt300, model.PredictNoise(sample, 300, text, 4.0), "passed 4");
        Assert.False(model.SupportsCFG);
        Assert.Throws<ArgumentOutOfRangeException>(() => model.PredictNoise(sample, 300, text, double.NaN));

        using var klein = new Flux2TransformerPredictor<double>(Small("flux_2_klein"));
        Assert.True(klein.SupportsCFG);
        Assert.Throws<InvalidOperationException>(() => klein.PredictNoise(sample, 300, text, 4.0));
    }

    [Fact]
    public void EveryPositionOption_ChangesThePrediction()
    {
        using var reference = new DiffusionTransformerReference("flux_2_klein");
        void Changes(Action<Flux2TransformerOptions> change)
        {
            var options = new Flux2TransformerOptions(Small("flux_2_klein")) { Pretrained = reference.Checkpoint() };
            change(options);
            using var model = new Flux2TransformerPredictor<double>(options);
            var values = PredictEach(model, reference).ToArray();
            Assert.Contains(values.Zip(reference.Output, (a, b) => Math.Abs(a - b)), difference => difference > 1e-6);
        }

        Changes(o => o.RotaryTheta = 100);
        Changes(o => o.RotaryAxisDimensions = new[] { 4, 2, 4, 2 });
        Changes(o => o.RotaryAxisDimensions = new[] { 2, 4, 2, 4 });
    }

    [Fact]
    public void EverySizeOption_ChangesTheNetwork()
    {
        long usual = new Flux2TransformerPredictor<double>(Small("flux_2_dev")).ParameterCount;
        void Changes(Action<Flux2TransformerOptions> change, int channels = 3)
        {
            var options = Small("flux_2_dev");
            change(options);
            using var model = new Flux2TransformerPredictor<double>(options, seed: 1);
            Assert.NotEqual(usual, model.ParameterCount);
            var output = model.PredictNoise(new Tensor<double>(new[] { 1, channels, 12, 12 }), 1, null);
            Assert.Equal(new[] { 1, options.OutputChannels ?? channels, 12, 12 }, output.Shape.ToArray());
        }

        Changes(o => o.InputChannels = 4, channels: 4);
        Changes(o => o.OutputChannels = 2);
        Changes(o => o.PatchSize = 3);
        Changes(o => o.NumJointLayers = 1);
        Changes(o => o.NumSingleLayers = 0);
        Changes(o => o.NumHeads = 1);
        Changes(o => { o.HeadDimension = 8; o.RotaryAxisDimensions = new[] { 2, 2, 2, 2 }; });
        Changes(o => o.MlpRatio = 2);
        Changes(o => o.ContextDimension = 7);
        Changes(o => o.UseGuidanceEmbedding = false);
    }

    [Theory]
    [InlineData("flux_2_dev")]
    [InlineData("flux_2_klein")]
    public void ABatchWithATimestepPerImage_EqualsEachImageAlone(string name)
    {
        using var reference = new DiffusionTransformerReference(name);
        using var model = Load(name, reference.Checkpoint());
        reference.CheckEachImageAlone(model);
    }

    [Theory]
    [InlineData("flux_2_dev")]
    [InlineData("flux_2_klein")]
    public void SaveLoadAndClone_KeepThePrediction(string name)
    {
        using var reference = new DiffusionTransformerReference(name);
        using var model = Load(name, reference.Checkpoint());

        using var restored = new Flux2TransformerPredictor<double>(Small(name));
        restored.Deserialize(model.Serialize());
        DiffusionTransformerReference.Same(reference.Output, PredictEach(restored, reference), "restored");

        using var clone = Assert.IsType<Flux2TransformerPredictor<double>>(model.Clone());
        DiffusionTransformerReference.Same(reference.Output, PredictEach(clone, reference), "clone");
        using var second = Assert.IsType<Flux2TransformerPredictor<double>>(clone.Clone());
        DiffusionTransformerReference.Same(reference.Output, PredictEach(second, reference), "clone of the clone");
    }

    [Fact]
    public void ASaveOfTheOldNetwork_IsRefusedWithTheReason()
    {
        using var model = new Flux2TransformerPredictor<double>(Small("flux_2_dev"));
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            // The header of the old FLUX.2, which had FLUX.1's sizes: version, channels in and out, width, time embedding.
            foreach (int value in new[] { 1, 16, 16, 3072, 12288 }) writer.Write(value);
        }
        stream.Position = 0;
        var error = Assert.Throws<InvalidOperationException>(() => model.LoadState(stream));
        Assert.Contains("before its network was corrected", error.Message);
        Assert.Contains("Flux2TransformerOptions.Pretrained", error.Message);
    }

    [Theory]
    [InlineData("x_embedder.weight")]
    [InlineData("single_stream_modulation.linear.weight")]
    [InlineData("single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight")]
    [InlineData("time_guidance_embed.guidance_embedder.linear_2.weight")]
    public void ACheckpointWithoutATensor_IsRefused(string missing)
    {
        using var reference = new DiffusionTransformerReference("flux_2_dev");
        var error = Assert.Throws<InvalidDataException>(() =>
            Load("flux_2_dev", reference.Checkpoint(rename: name => name == missing ? null : name)));
        Assert.Contains(missing, error.Message);
    }

    [Fact]
    public void ACheckpointWithAGuidanceEmbedding_IsRefusedByANetworkWithoutOne()
    {
        using var reference = new DiffusionTransformerReference("flux_2_dev");
        Assert.Throws<InvalidDataException>(() => Load("flux_2_klein", reference.Checkpoint()));
    }

    [Fact]
    public void Options_RejectNetworksThatCannotExist()
    {
        void Refused(Action<Flux2TransformerOptions> change)
        {
            var options = Small("flux_2_dev");
            change(options);
            Assert.ThrowsAny<ArgumentException>(options.Validate);
        }

        Small("flux_2_dev").Validate();
        new Flux2TransformerOptions().Validate();
        Refused(o => o.InputChannels = 0);
        Refused(o => o.OutputChannels = 0);
        Refused(o => o.PatchSize = 0);
        Refused(o => o.NumJointLayers = 0);
        Refused(o => o.NumSingleLayers = -1);
        Refused(o => o.NumHeads = 0);
        Refused(o => o.HeadDimension = 14);
        Refused(o => o.MlpRatio = double.PositiveInfinity);
        Refused(o => o.ContextDimension = 0);
        Refused(o => o.GuidanceScale = double.NaN);
        Refused(o => o.RotaryTheta = 0);
        Refused(o => o.RotaryAxisDimensions = new[] { 4, 4, 4 });
        Refused(o => o.RotaryAxisDimensions = new[] { 6, 0, 2, 4 });
        Assert.Throws<ArgumentOutOfRangeException>(() => new Flux2TransformerOptions((Flux2Variant)99));
    }

    [Fact]
    public void TheOptionsCopy_KeepsEverySetting()
    {
        var options = new Flux2TransformerOptions
        {
            Seed = 3, InputChannels = 5, OutputChannels = 6, PatchSize = 3, NumJointLayers = 7, NumSingleLayers = 9, NumHeads = 10,
            HeadDimension = 14, MlpRatio = 1.5, ContextDimension = 11, UseGuidanceEmbedding = false, GuidanceScale = 2.5,
            RotaryAxisDimensions = new[] { 2, 4, 4, 4 }, RotaryTheta = 13, Pretrained = PretrainedSource.Safetensors("somewhere"),
        };
        var copy = new Flux2TransformerOptions(options);
        foreach (var property in typeof(Flux2TransformerOptions).GetProperties())
            Assert.Equal(property.GetValue(options), property.GetValue(copy));
    }

    // The klein 4B count is the one Hugging Face lists for the published file black-forest-labs/FLUX.2-klein-4B. The others are
    // gated; theirs follow from the sizes in the official model.py.
    [Theory]
    [InlineData(Flux2Variant.Dev, 32_223_281_152L)]
    [InlineData(Flux2Variant.Klein4B, 3_875_544_576L)]
    [InlineData(Flux2Variant.Klein9B, 9_078_581_248L)]
    [InlineData(Flux2Variant.KleinBase4B, 3_875_544_576L)]
    [InlineData(Flux2Variant.KleinBase9B, 9_078_581_248L)]
    public void Variants_HaveThePublishedParameterCounts(Flux2Variant variant, long expected) =>
        Assert.Equal(expected, new Flux2TransformerPredictor<float>(new Flux2TransformerOptions(variant)).ParameterCount);
}

/// <summary>FLUX.2's model: which transformer it builds, how it guides, and training it through the builder.</summary>
[Collection("FoundationScaleSerial")]
public class Flux2ModelPaperTests
{
    private static Flux2TransformerOptions Tiny() => new(Flux2TransformerPredictorPaperTests.Small("flux_2_dev"))
    {
        InputChannels = 32,
        ContextDimension = 12,
    };

    private static StandardVAE<float> Vae() => new(
        inputChannels: 3, latentChannels: 32, baseChannels: 8, channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1,
        latentScaleFactor: 1.0, seed: 1);

    private static Flux2TransformerPredictor<float> Transformer(Flux2Model<float> model) =>
        Assert.IsType<Flux2TransformerPredictor<float>>(model.NoisePredictor);

    [Theory]
    [InlineData(Flux2Variant.Dev, 32_223_281_152L, 4.0, 50)]
    [InlineData(Flux2Variant.Klein4B, 3_875_544_576L, 1.0, 4)]
    [InlineData(Flux2Variant.Klein9B, 9_078_581_248L, 1.0, 4)]
    [InlineData(Flux2Variant.KleinBase4B, 3_875_544_576L, 4.0, 50)]
    [InlineData(Flux2Variant.KleinBase9B, 9_078_581_248L, 4.0, 50)]
    public void Variants_HaveThePublishedDefaults(Flux2Variant variant, long parameters, double guidance, int steps)
    {
        var model = new Flux2Model<float>(vae: Vae(), variant: variant);
        Assert.Equal(parameters, Transformer(model).ParameterCount);
        Assert.Equal(guidance, model.GuidanceScale);
        Assert.Equal(steps, model.GetModelMetadata().Properties["default_inference_steps"]);
        Assert.Equal(steps == 4, model.IsGuidanceFree);
        Assert.Equal(32, model.LatentChannels);
    }

    [Fact]
    public void TheOptionsTransformer_IsBuilt_AndTheSharedSizesApplyOnTop()
    {
        var options = new Flux2Options<float> { Transformer = new Flux2TransformerOptions(Tiny()) { GuidanceScale = 2 } };
        var plain = new Flux2Model<float>(options: options, vae: Vae());
        Assert.Equal(new Flux2TransformerPredictor<float>(Tiny()).ParameterCount, Transformer(plain).ParameterCount);
        Assert.Equal(2.0, plain.GuidanceScale);

        options.NoisePredictor.NumLayers = 3;
        options.NoisePredictor.NumSingleLayers = 2;
        options.NoisePredictor.HiddenSize = 64;
        var other = Transformer(new Flux2Model<float>(options: options, vae: Vae()));
        Assert.Equal((3, 2, 64), (other.NumJointLayers, other.NumSingleLayers, other.HiddenSize));
    }

    [Fact(Timeout = 300000)]
    public async Task Builder_TrainsPredictsSavesAndLoads()
    {
        await Task.Yield();
        Flux2Model<float> New() => new(options: new Flux2Options<float> { Transformer = Tiny(), Seed = 1, TrainingSampleSpace = DiffusionTrainingSampleSpace.Latent }, vae: Vae(), seed: 1);
        var model = New();
        var latents = new Tensor<float>(Enumerable.Range(0, 2 * 32 * 8 * 8).Select(i => (float)Math.Sin(0.37 * i)).ToArray(), new[] { 2, 32, 8, 8 });
        var before = Transformer(model).GetParameters().ToArray();
        var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(model,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                MaxIterations = 2, BatchSize = 2, UseEarlyStopping = false, InitialLearningRate = 1e-3,
            });
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(DataLoaders.FromTensors(latents, latents))
            .BuildAsync();
        Assert.NotEqual(before, Transformer(model).GetParameters().ToArray());

        var expected = result.Predict(latents).ToArray();
        Assert.All(expected, value => Assert.False(float.IsNaN(value) || float.IsInfinity(value)));
        string path = Path.Combine(Path.GetTempPath(), "aidn_flux2_" + Guid.NewGuid().ToString("N") + ".bin");
        try
        {
            result.SaveModel(path);
            var loaded = AiModelResult<float, Tensor<float>, Tensor<float>>.LoadModel(path, _ => New());
            Assert.Equal(expected, loaded.Predict(latents).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }
}

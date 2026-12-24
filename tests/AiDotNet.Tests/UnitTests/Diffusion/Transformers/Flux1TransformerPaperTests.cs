using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.Diffusion.Conditioning;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Transformers;

/// <summary>FLUX.1's transformer against diffusers' FluxTransformer2DModel, with FluxPipeline's packing around it.</summary>
[Collection("FoundationScaleSerial")]
public class FluxDoubleStreamPredictorPaperTests
{
    internal static FluxTransformerOptions Small(string name) => new()
    {
        InputChannels = 4,
        NumJointLayers = 2,
        NumSingleLayers = 2,
        NumHeads = 2,
        HeadDimension = 16,
        RotaryAxisDimensions = new[] { 4, 6, 6 },
        ContextDimension = 6,
        PooledTextDimension = 5,
        UseGuidanceEmbedding = name == "flux_dev",
    };

    private static FluxDoubleStreamPredictor<double> Load(string name, PretrainedSource source) =>
        new(new FluxTransformerOptions(Small(name)) { Pretrained = source });

    private static Tensor<double> Text(DiffusionTransformerReference reference)
    {
        var text = reference.Input("text");
        PooledText<double>.Attach(text, reference.Input("pooled"));
        return text;
    }

    private static Tensor<double> PredictEach(MMDiTNoisePredictor<double> model, DiffusionTransformerReference reference) =>
        model.PredictNoiseWithEmbedding(reference.Input("sample"), model.GetTimestepEmbedding(reference.Input("timesteps")), Text(reference));

    [Theory]
    [InlineData("flux_dev", false)]
    [InlineData("flux_schnell", false)]
    [InlineData("flux_dev", true)]
    public void MatchesDiffusers_ForwardLossGradientsAndOneStep(string name, bool checkpointing)
    {
        using var reference = new DiffusionTransformerReference(name);
        reference.CheckAgainst(
            source =>
            {
                var model = Load(name, source);
                model.ActivationCheckpointingEnabled = checkpointing;
                return model;
            },
            model => PredictEach(model, reference));
    }

    [Theory]
    [InlineData("flux_dev")]
    [InlineData("flux_schnell")]
    public void PredictNoise_MatchesDiffusers_WithAttachedAndWithPassedPooledText(string name)
    {
        using var reference = new DiffusionTransformerReference(name);
        using var model = Load(name, reference.Checkpoint());
        var sample = reference.Input("sample");
        DiffusionTransformerReference.Same(reference.OutputAt300, model.PredictNoise(sample, 300, Text(reference)), "attached");
        DiffusionTransformerReference.Same(
            reference.OutputAt300, model.PredictNoise(sample, 300, reference.Input("text"), reference.Input("pooled")), "passed");
    }

    [Fact]
    public void AnotherGuidanceScale_MatchesDiffusers_AndLastsOnePrediction()
    {
        using var reference = new DiffusionTransformerReference("flux_dev");
        using var model = Load("flux_dev", reference.Checkpoint());
        using (model.BeginGuidance(1.5))
            DiffusionTransformerReference.Same(reference.OutputAtOtherScale, PredictEach(model, reference), "scale 1.5");
        DiffusionTransformerReference.Same(reference.Output, PredictEach(model, reference), "the usual scale again");

        var (sample, text, pooled) = (reference.Input("sample"), reference.Input("text"), reference.Input("pooled"));
        DiffusionTransformerReference.Same(reference.OutputAt300, model.PredictNoise(sample, 300, text, pooled, 3.5), "passed 3.5");
        double[] low = model.PredictNoise(sample, 300, text, pooled, 1.5).ToArray();
        Assert.Contains(low.Zip(reference.OutputAt300, (a, b) => Math.Abs(a - b)), difference => difference > 1e-4);
        DiffusionTransformerReference.Same(reference.OutputAt300, model.PredictNoise(sample, 300, text, pooled), "after the call");

        // The scale is the network's input, so nothing is left for a second, unconditional prediction.
        Assert.False(model.SupportsCFG);
        Assert.Throws<ArgumentOutOfRangeException>(() => model.PredictNoise(sample, 300, text, pooled, double.NaN));

        using var schnell = new FluxDoubleStreamPredictor<double>(Small("flux_schnell"));
        Assert.True(schnell.SupportsCFG);
        Assert.Contains(nameof(FluxTransformerOptions.UseGuidanceEmbedding),
            Assert.Throws<InvalidOperationException>(() => schnell.PredictNoise(sample, 300, text, pooled, 3.5)).Message);
    }

    [Fact]
    public void TheOptionsGuidanceScale_IsTheOneUsedByDefault()
    {
        using var reference = new DiffusionTransformerReference("flux_dev");
        using var model = new FluxDoubleStreamPredictor<double>(
            new FluxTransformerOptions(Small("flux_dev")) { GuidanceScale = 1.5, Pretrained = reference.Checkpoint() });
        DiffusionTransformerReference.Same(reference.OutputAtOtherScale, PredictEach(model, reference), "scale 1.5");
    }

    [Fact]
    public void EveryPositionOption_ChangesThePrediction()
    {
        using var reference = new DiffusionTransformerReference("flux_schnell");
        void Changes(Action<FluxTransformerOptions> change)
        {
            var options = new FluxTransformerOptions(Small("flux_schnell")) { Pretrained = reference.Checkpoint() };
            change(options);
            using var model = new FluxDoubleStreamPredictor<double>(options);
            var values = PredictEach(model, reference).ToArray();
            Assert.Contains(values.Zip(reference.Output, (a, b) => Math.Abs(a - b)), difference => difference > 1e-6);
        }

        Changes(o => o.RotaryTheta = 100);
        Changes(o => o.RotaryAxisDimensions = new[] { 0, 8, 8 });
        Changes(o => o.RotaryAxisDimensions = new[] { 4, 4, 8 });
    }

    [Fact]
    public void EverySizeOption_ChangesTheNetwork()
    {
        long usual = new FluxDoubleStreamPredictor<double>(Small("flux_dev")).ParameterCount;
        void Changes(Action<FluxTransformerOptions> change, int channels = 4, int text = 6)
        {
            var options = Small("flux_dev");
            change(options);
            using var model = new FluxDoubleStreamPredictor<double>(options, seed: 1);
            Assert.NotEqual(usual, model.ParameterCount);
            var output = model.PredictNoise(new Tensor<double>(new[] { 1, channels, 12, 12 }), 1, null);
            Assert.Equal(new[] { 1, options.OutputChannels ?? channels, 12, 12 }, output.Shape.ToArray());
        }

        Changes(o => o.InputChannels = 3, channels: 3);
        Changes(o => o.OutputChannels = 2);
        Changes(o => o.PatchSize = 3);
        Changes(o => o.NumJointLayers = 1);
        Changes(o => o.NumSingleLayers = 0);
        Changes(o => o.NumHeads = 1);
        Changes(o => { o.HeadDimension = 6; o.RotaryAxisDimensions = new[] { 2, 2, 2 }; });
        Changes(o => o.MlpRatio = 2);
        Changes(o => o.ContextDimension = 7);
        Changes(o => o.PooledTextDimension = 0);
        Changes(o => o.UseGuidanceEmbedding = false);
        Changes(o => o.UseQueryKeyNormalization = false);
    }

    [Theory]
    [InlineData("flux_dev")]
    [InlineData("flux_schnell")]
    public void ABatchWithATimestepPerImage_EqualsEachImageAlone(string name)
    {
        using var reference = new DiffusionTransformerReference(name);
        using var model = Load(name, reference.Checkpoint());
        reference.CheckEachImageAlone(model);
    }

    [Theory]
    [InlineData("flux_dev")]
    [InlineData("flux_schnell")]
    public void SaveLoadAndClone_KeepThePrediction(string name)
    {
        using var reference = new DiffusionTransformerReference(name);
        using var model = Load(name, reference.Checkpoint());

        using var restored = new FluxDoubleStreamPredictor<double>(Small(name));
        restored.Deserialize(model.Serialize());
        DiffusionTransformerReference.Same(reference.Output, PredictEach(restored, reference), "restored");

        using var clone = Assert.IsType<FluxDoubleStreamPredictor<double>>(model.Clone());
        DiffusionTransformerReference.Same(reference.Output, PredictEach(clone, reference), "clone");
        using var second = Assert.IsType<FluxDoubleStreamPredictor<double>>(clone.Clone());
        DiffusionTransformerReference.Same(reference.Output, PredictEach(second, reference), "clone of the clone");
    }

    [Fact]
    public void ASaveOfTheOldNetwork_IsRefusedWithTheReason()
    {
        using var model = new FluxDoubleStreamPredictor<double>(Small("flux_dev"));
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            // The header older versions wrote: version, channels in and out, width, and four widths of time embedding.
            foreach (int value in new[] { 1, 4, 4, 32, 128 }) writer.Write(value);
        }
        stream.Position = 0;
        var error = Assert.Throws<InvalidOperationException>(() => model.LoadState(stream));
        Assert.Contains("before its network was corrected", error.Message);
        Assert.Contains("FluxTransformerOptions.Pretrained", error.Message);
    }

    [Theory]
    [InlineData("x_embedder.weight")]
    [InlineData("single_transformer_blocks.1.proj_mlp.bias")]
    [InlineData("time_text_embed.guidance_embedder.linear_2.weight")]
    public void ACheckpointWithoutATensor_IsRefused(string missing)
    {
        using var reference = new DiffusionTransformerReference("flux_dev");
        var error = Assert.Throws<InvalidDataException>(() =>
            Load("flux_dev", reference.Checkpoint(rename: name => name == missing ? null : name)));
        Assert.Contains(missing, error.Message);
    }

    [Fact]
    public void ACheckpointWithAGuidanceEmbedding_IsRefusedByANetworkWithoutOne()
    {
        using var reference = new DiffusionTransformerReference("flux_dev");
        Assert.Throws<InvalidDataException>(() => Load("flux_schnell", reference.Checkpoint()));
    }

    [Fact]
    public void Options_RejectNetworksThatCannotExist()
    {
        void Refused(Action<FluxTransformerOptions> change)
        {
            var options = Small("flux_dev");
            change(options);
            Assert.ThrowsAny<ArgumentException>(options.Validate);
        }

        Small("flux_dev").Validate();
        new FluxTransformerOptions().Validate();
        Refused(o => o.InputChannels = 0);
        Refused(o => o.OutputChannels = 0);
        Refused(o => o.PatchSize = 0);
        Refused(o => o.NumJointLayers = 0);
        Refused(o => o.NumSingleLayers = -1);
        Refused(o => o.NumHeads = 0);
        Refused(o => o.HeadDimension = 18);
        Refused(o => o.MlpRatio = double.PositiveInfinity);
        Refused(o => o.ContextDimension = 0);
        Refused(o => o.PooledTextDimension = -1);
        Refused(o => o.GuidanceScale = double.NaN);
        Refused(o => o.RotaryTheta = 0);
        Refused(o => o.RotaryAxisDimensions = new[] { 8, 8 });
        Refused(o => o.RotaryAxisDimensions = new[] { 5, 5, 6 });
        Refused(o => o.RotaryAxisDimensions = new[] { 8, 0, 8 });
    }

    [Fact]
    public void TheOptionsCopy_KeepsEverySetting()
    {
        var options = new FluxTransformerOptions
        {
            Seed = 3, InputChannels = 5, OutputChannels = 6, PatchSize = 3, NumJointLayers = 7, NumSingleLayers = 8, NumHeads = 9,
            HeadDimension = 10, MlpRatio = 1.5, ContextDimension = 11, PooledTextDimension = 12, UseGuidanceEmbedding = false,
            GuidanceScale = 2.5, RotaryAxisDimensions = new[] { 2, 4, 4 }, RotaryTheta = 13, UseQueryKeyNormalization = false,
            Pretrained = PretrainedSource.Safetensors("somewhere"),
        };
        var copy = new FluxTransformerOptions(options);
        foreach (var property in typeof(FluxTransformerOptions).GetProperties())
            Assert.Equal(property.GetValue(options), property.GetValue(copy));
    }

    // black-forest-labs' repositories are gated. The total of the safetensors index of the ungated copy unsloth/FLUX.1-schnell is
    // 23,782,357,120 bytes of bfloat16; FLUX.1 [dev] adds the guidance embedding of the published flux/util.py.
    [Theory]
    [InlineData(FluxPredictorVariant.Dev, 11_901_408_320L)]
    [InlineData(FluxPredictorVariant.Schnell, 11_891_178_560L)]
    public void Variants_HaveThePublishedParameterCounts(FluxPredictorVariant variant, long expected) =>
        Assert.Equal(expected, new FluxDoubleStreamPredictor<float>(variant).ParameterCount);

    [Fact]
    public void TheDefaultOptions_AreFluxDev() =>
        Assert.Equal(11_901_408_320L, new FluxDoubleStreamPredictor<float>(new FluxTransformerOptions()).ParameterCount);
}

/// <summary>FLUX.1's model: which transformer it builds, how it guides, and training it through the builder.</summary>
[Collection("FoundationScaleSerial")]
public class Flux1ModelPaperTests
{
    private static FluxTransformerOptions Tiny() => new(FluxDoubleStreamPredictorPaperTests.Small("flux_dev"))
    {
        InputChannels = 16,
        ContextDimension = 12,
        PooledTextDimension = 12,
    };

    private static StandardVAE<float> Vae() => new(
        inputChannels: 3, latentChannels: 16, baseChannels: 8, channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: 1);

    private static FluxDoubleStreamPredictor<float> Transformer(Flux1Model<float> model) =>
        Assert.IsType<FluxDoubleStreamPredictor<float>>(model.NoisePredictor);

    [Theory]
    [InlineData(FluxVariant.Dev, 11_901_408_320L, 3.5)]
    [InlineData(FluxVariant.Pro, 11_901_408_320L, 3.5)]
    [InlineData(FluxVariant.Schnell, 11_891_178_560L, 0.0)]
    public void Variants_BuildThePublishedTransformer(FluxVariant variant, long expected, double guidance)
    {
        var model = new Flux1Model<float>(vae: Vae(), variant: variant);
        Assert.Equal(expected, Transformer(model).ParameterCount);
        Assert.Equal(guidance, model.GuidanceScale);
    }

    [Fact]
    public void TheOptionsTransformer_IsBuilt_AndTheSharedSizesApplyOnTop()
    {
        var options = new FluxOptions<float> { Transformer = new FluxTransformerOptions(Tiny()) { GuidanceScale = 2 } };
        var plain = new Flux1Model<float>(options: options, vae: Vae());
        Assert.Equal(new FluxDoubleStreamPredictor<float>(Tiny()).ParameterCount, Transformer(plain).ParameterCount);
        Assert.Equal(2.0, plain.GuidanceScale);

        options.NoisePredictor.NumLayers = 3;
        options.NoisePredictor.NumSingleLayers = 1;
        options.NoisePredictor.HiddenSize = 64;
        var other = Transformer(new Flux1Model<float>(options: options, vae: Vae()));
        Assert.Equal((3, 1, 64), (other.NumJointLayers, other.NumSingleLayers, other.HiddenSize));
    }

    private static DualTextConditioner<float> Conditioner() => new(
        new CLIPTextConditioner<float>(TextEncoderReference.Tokenizer(), options: new CLIPTextConditionerOptions
        {
            HiddenSize = 12, NumLayers = 1, NumHeads = 3, IntermediateSize = 16, ProjectionSize = 12, MaxSequenceLength = 9, Seed = 1,
        }),
        new T5TextConditioner<float>(TextEncoderReference.Tokenizer(), options: new T5TextConditionerOptions
        {
            HiddenSize = 12, NumLayers = 1, NumHeads = 3, FeedForwardSize = 16, MaxSequenceLength = 7, Seed = 2,
        }));

    [Theory]
    [InlineData(FluxVariant.Dev, null, 512)]
    [InlineData(FluxVariant.Schnell, null, 256)]
    [InlineData(FluxVariant.Dev, 11, 11)]
    public void ThePromptLength_IsTheVariantsOrTheOptions(FluxVariant variant, int? option, int expected)
    {
        var model = new Flux1Model<float>(
            options: new FluxOptions<float> { Transformer = Tiny(), T5SequenceLength = option }, vae: Vae(), conditioner: Conditioner(), variant: variant);
        var conditioner = Assert.IsType<DualTextConditioner<float>>(model.Conditioner);
        Assert.Equal(expected, conditioner.MaxSequenceLength);
        var ids = conditioner.Tokenize("a cat");
        Assert.Equal(new[] { 1, 9 + expected }, ids.Shape.ToArray());
        Assert.Equal(new[] { 1, expected, 12 }, conditioner.EncodeText(ids).Shape.ToArray());
        Assert.Throws<ArgumentOutOfRangeException>(() => new FluxOptions<float> { T5SequenceLength = 0 });
    }

    [Fact]
    public void GenerateFromText_GivesTheGuidanceScaleToTheNetwork()
    {
        var model = new Flux1Model<float>(
            options: new FluxOptions<float> { Transformer = Tiny(), T5SequenceLength = 5 }, vae: Vae(), conditioner: Conditioner(), seed: 1);
        SeededPredictorWeights.FillZeroLayers(Transformer(model), seed: 4);
        float[] Generate(double? scale) =>
            model.GenerateFromText("a cat", width: 16, height: 16, numInferenceSteps: 2, guidanceScale: scale, seed: 3).ToArray();
        var usual = Generate(null);
        Assert.Contains(usual, value => value != 0);
        Assert.Equal(usual, Generate(3.5));
        Assert.NotEqual(usual, Generate(1.5));
        model.SetGuidanceScale(1.5);
        Assert.Equal(Generate(1.5), Generate(null));
    }

    [Theory]
    [InlineData(3.0, false, null)]
    [InlineData(1.0, true, 0.1)]
    public void ASavedScheduler_KeepsItsSchedule(double shift, bool dynamicShift, double? terminal)
    {
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow(), shift, dynamicShift,
            baseShift: 0.4, maxShift: 1.2, baseImageSequenceLength: 100, maxImageSequenceLength: 900, shiftTerminal: terminal)
        {
            SigmaGrid = FlowMatchingSigmaGrid.SchedulerDefault,
        };
        var settings = new Newtonsoft.Json.JsonSerializerSettings { ContractResolver = new AiDotNet.Serialization.AiModelResultContractResolver() };
        var json = Newtonsoft.Json.JsonConvert.SerializeObject(scheduler, settings);
        var loaded = Assert.IsType<FlowMatchingScheduler<double>>(
            Newtonsoft.Json.JsonConvert.DeserializeObject<FlowMatchingScheduler<double>>(json, settings));

        double[] Steps(FlowMatchingScheduler<double> used)
        {
            ((IImageSequenceLengthAware)used).SetImageSequenceLength(400);
            used.SetTimesteps(4);
            var output = new Vector<double>(new[] { 1.0, -2.0 });
            var sample = new Vector<double>(new[] { 0.5, 0.25 });
            return used.Timesteps.SelectMany(t => (sample = used.Step(output, t, sample, 0.0)).ToArray()).ToArray();
        }
        Assert.Equal(Steps(scheduler), Steps(loaded));
        Assert.NotEqual(Steps(new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow())), Steps(loaded));
    }

    [Fact(Timeout = 300000)]
    public async Task Builder_TrainsPredictsSavesAndLoads()
    {
        await Task.Yield();
        Flux1Model<float> New() => new(options: new FluxOptions<float> { Transformer = Tiny(), Seed = 1, TrainingSampleSpace = DiffusionTrainingSampleSpace.Latent }, vae: Vae(), seed: 1);
        var model = New();
        var latents = new Tensor<float>(Enumerable.Range(0, 2 * 16 * 8 * 8).Select(i => (float)Math.Sin(0.37 * i)).ToArray(), new[] { 2, 16, 8, 8 });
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
        string path = Path.Combine(Path.GetTempPath(), "aidn_flux1_" + Guid.NewGuid().ToString("N") + ".bin");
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

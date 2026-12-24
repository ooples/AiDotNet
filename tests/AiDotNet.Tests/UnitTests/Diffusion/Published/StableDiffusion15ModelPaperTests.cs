using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using AiDotNet.Tests.UnitTests.Diffusion.Conditioning;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Published;

/// <summary>Stable Diffusion 1.5 against diffusers' pipeline and U-Net, and training it on captions.</summary>
[Collection("FusedOptimizerGlobalState")]
public class StableDiffusion15ModelPaperTests
{
    private const double Tolerance = 1e-9;

    /// <summary>Starts from the latents of the reference instead of random ones.</summary>
    private sealed class FromReferenceLatents : StableDiffusion15Model<double>
    {
        public FromReferenceLatents(DiffusionModelOptions<double>? options = null) : base(options: options) { }

        protected override Tensor<double> SampleNoiseTensor(int[] shape, Random rng) => StableDiffusionReference.Tensor("latents", shape);
    }

    private static StableDiffusion15Options<double> Options(PretrainedSource source, double unconditional = 0.1) =>
        new() { Pretrained = source, UnconditionalProbability = unconditional, Seed = 5, LearningRate = 1e-3 };

    private static UNetNoisePredictor<double> UNet(IDiffusionModel<double> model) =>
        Assert.IsType<UNetNoisePredictor<double>>(((LatentDiffusionModelBase<double>)model).NoisePredictor);

    private static Tensor<double> Predict(UNetNoisePredictor<double> unet) => unet.PredictNoiseWithEmbedding(
        StableDiffusionReference.Tensor("sample", 2, 4, 8, 4),
        unet.GetTimestepEmbedding(new Tensor<double>(new[] { 125.0, 731.0 }, new[] { 2 })),
        StableDiffusionReference.Tensor("context", 2, 5, 16));

    private static void Same(double[] expected, Tensor<double> actual, string what) =>
        TextEncoderReference.Same(expected, actual, what, Tolerance);

    private static Tensor<double>[] Parameters(UNetNoisePredictor<double> unet) => unet.GetParameterChunks()
        .Where(tensor => tensor.Length > 0).ToArray();

    // ----- the published model -----

    [Fact]
    public void UNet_MatchesDiffusers_ForwardLossGradientsAndOneStep()
    {
        using var reference = new StableDiffusionReference();
        var unet = UNet(new StableDiffusion15Model<double>(options: Options(reference.Checkpoint())));
        var engine = AiDotNetEngine.Current;
        Same(StableDiffusionReference.Values("unet", "output"), Predict(unet), "output");

        var target = StableDiffusionReference.Tensor("target", 2, 4, 8, 4);
        Tensor<double> Loss()
        {
            var difference = engine.TensorSubtract(Predict(unet), target);
            return engine.ReduceMean(engine.TensorMultiply(difference, difference), new[] { 0, 1, 2, 3 }, false);
        }

        // Loading a direction like weights lays it out like the parameters, so that both sides multiply the same pairs.
        var directions = new[] { 1, 2 }.Select(index =>
        {
            var direction = UNet(new StableDiffusion15Model<double>(options: Options(reference.Checkpoint())));
            direction.LoadTorchWeights(StableDiffusionReference.Direction(index));
            return Parameters(direction);
        }).ToArray();
        var parameters = Parameters(unet);
        double learningRate = StableDiffusionReference.Value("unet", "learning_rate");
        using (var tape = new GradientTape<double>())
        {
            var loss = Loss();
            Near(StableDiffusionReference.Value("unet", "loss"), loss[0], "loss");
            var gradients = tape.ComputeGradients(loss, sources: parameters);
            var products = new double[2];
            for (int p = 0; p < parameters.Length; p++)
            {
                Assert.True(gradients.TryGetValue(parameters[p], out var gradient) && gradient is not null, $"parameter {p} has no gradient");
                for (int i = 0; i < parameters[p].Length; i++)
                {
                    for (int d = 0; d < products.Length; d++) products[d] += gradient![i] * directions[d][p][i];
                    parameters[p][i] -= learningRate * gradient![i];
                }
                engine.InvalidatePersistentTensor(parameters[p]);
            }
            var expected = StableDiffusionReference.Values("unet", "gradient_directions");
            for (int d = 0; d < products.Length; d++) Near(expected[d], products[d], $"gradients along direction {d + 1}");
        }
        using (new NoGradScope<double>())
            Near(StableDiffusionReference.Value("unet", "loss_after"), Loss()[0], "loss after the step");
    }

    private static void Near(double expected, double actual, string what) =>
        Assert.True(Math.Abs(expected - actual) < Tolerance * Math.Max(1, Math.Abs(expected)), $"{what}: expected {expected:R}, got {actual:R}");

    [Fact]
    public void TheTokenizerAndTextEncoder_MatchTransformers()
    {
        using var reference = new StableDiffusionReference();
        var model = new StableDiffusion15Model<double>(options: Options(reference.Checkpoint()));
        var encoder = Assert.IsType<CLIPTextConditioner<double>>(model.Conditioner);
        var ids = encoder.TokenizeBatch(new[] { "a cat", "" });
        var expected = TextEncoderReference.Required<JArray>(StableDiffusionReference.Part("generation"), "ids")
            .SelectMany(row => row.Select(id => (double)id)).ToArray();
        Assert.Equal(expected, ids.ToArray());
        Same(StableDiffusionReference.Values("generation", "states"), encoder.EncodeText(ids), "states");
    }

    [Theory]
    [InlineData(null, "image")]
    [InlineData("dog", "image_away_from_dog")]
    public void GenerateFromText_MatchesDiffusersPipeline(string? negativePrompt, string expected)
    {
        using var reference = new StableDiffusionReference();
        var model = new FromReferenceLatents(Options(reference.Checkpoint()));
        var image = model.GenerateFromText("a cat", negativePrompt, width: 16, height: 16, numInferenceSteps: 3);
        Assert.Equal(new[] { 1, 3, 16, 16 }, image.Shape.ToArray());
        Same(StableDiffusionReference.Values("generation", expected), image, expected);
    }

    [Fact]
    public void Clone_GeneratesTheSameImage_WithoutTheFiles()
    {
        StableDiffusion15Model<double> model;
        using (var reference = new StableDiffusionReference())
            model = new StableDiffusion15Model<double>(options: Options(reference.Checkpoint()));
        var clone = Assert.IsType<StableDiffusion15Model<double>>(model.Clone());
        Assert.NotSame(model.Conditioner, clone.Conditioner);
        Assert.IsType<PNDMScheduler<double>>(clone.Scheduler);
        double[] Image(StableDiffusion15Model<double> from) =>
            from.GenerateFromText("a cat", width: 16, height: 16, numInferenceSteps: 3, seed: 3).ToArray();
        Assert.Equal(Image(model), Image(clone));
    }

    [Fact]
    public void OlderAttentionNamesOfTheVae_AreRead()
    {
        string Older(string name) => name.Replace(".to_q.", ".query.").Replace(".to_k.", ".key.").Replace(".to_v.", ".value.")
            .Replace(".to_out.0.", ".proj_attn.");
        using var reference = new StableDiffusionReference();
        var model = new FromReferenceLatents(Options(reference.Checkpoint(rename: (part, name) => part == "vae" ? Older(name) : name)));
        Same(StableDiffusionReference.Values("generation", "image"),
            model.GenerateFromText("a cat", width: 16, height: 16, numInferenceSteps: 3), "image");
    }

    [Theory]
    [InlineData("unet", "mid_block.attentions.0.transformer_blocks.0.attn2.to_k.weight")]
    [InlineData("vae", "decoder.conv_in.bias")]
    public void AMissingTensor_IsNamedInTheError(string folder, string missing)
    {
        using var reference = new StableDiffusionReference();
        var source = reference.Checkpoint(rename: (part, name) => part == folder && name == missing ? null : name);
        var error = Assert.Throws<InvalidDataException>(() => new StableDiffusion15Model<double>(options: Options(source)));
        Assert.Contains(missing, error.Message);
    }

    [Theory]
    [InlineData("unet", "in_channels", "9")]
    [InlineData("unet", "num_class_embeds", "1000")]
    [InlineData("unet", "act_fn", "\"gelu\"")]
    [InlineData("vae", "norm_num_groups", "16")]
    [InlineData("scheduler", "_class_name", "\"HeunDiscreteScheduler\"")]
    [InlineData("scheduler", "skip_prk_steps", "false")]
    public void ASettingTheNetworkDoesNotHave_IsRefused(string folder, string setting, string value)
    {
        using var reference = new StableDiffusionReference();
        var source = reference.Checkpoint(config: (part, json) =>
        {
            if (part == folder) json[setting] = JToken.Parse(value);
        });
        var error = Assert.Throws<NotSupportedException>(() => new StableDiffusion15Model<double>(options: Options(source)));
        Assert.Contains(setting, error.Message);
    }

    [Fact]
    public void PartsPassedByTheCaller_ReplaceThePublishedOnes_WhichAreNotRead()
    {
        using var reference = new StableDiffusionReference();
        var full = new StableDiffusion15Model<double>(options: Options(reference.Checkpoint()));
        var scheduler = new DDIMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion());
        var model = new StableDiffusion15Model<double>(
            options: Options(reference.Checkpoint(without: new[] { "unet", "vae", "text_encoder", "tokenizer" })),
            scheduler: scheduler, unet: UNet(full), vae: (AiDotNet.Diffusion.VAE.StandardVAE<double>)full.VAE, conditioner: full.Conditioner);
        Assert.Same(scheduler, model.Scheduler);
        Assert.Same(full.NoisePredictor, model.NoisePredictor);
        Assert.Same(full.Conditioner, model.Conditioner);
    }

    [Fact]
    public void SizesBesideAPublishedModel_AreRefused()
    {
        using var reference = new StableDiffusionReference();
        var options = Options(reference.Checkpoint());
        options.NoisePredictor.BaseChannels = 64;
        Assert.Throws<ArgumentException>(() => new StableDiffusion15Model<double>(options: options));
    }

    // ----- defaults and options -----

    [Fact]
    public void Defaults_AreThePublishedModel()
    {
        var model = new StableDiffusion15Model<float>();
        // The total of the published safetensors header of stable-diffusion-v1-5's U-Net.
        Assert.Equal(859_520_964L, model.NoisePredictor.ParameterCount);
        var scheduler = Assert.IsType<PNDMScheduler<float>>(model.Scheduler);
        Assert.Equal(TimestepSpacing.Leading, scheduler.Config.TimestepSpacing);
        Assert.Equal(1, scheduler.Config.StepsOffset);
        Assert.False(scheduler.Config.SetAlphaToOne);
        Assert.Equal(7.5, model.GuidanceScale);
        var error = Assert.Throws<InvalidOperationException>(() => model.GenerateFromText("a cat"));
        Assert.Contains(nameof(StableDiffusion15Options<float>.Pretrained), error.Message);
    }

    [Fact]
    public void SharedOptions_KeepThePublishedSchedule_UnlessTheyChangeIt()
    {
        var untouched = new StableDiffusion15Options<double>(new DiffusionModelOptions<double> { Seed = 3 });
        Assert.Equal((0.00085, 0.012, 1, 3), (untouched.BetaStart, untouched.BetaEnd, untouched.StepsOffset, untouched.Seed));
        Assert.Equal((BetaSchedule.ScaledLinear, TimestepSpacing.Leading), (untouched.BetaSchedule, untouched.TimestepSpacing));

        var changed = new StableDiffusion15Options<double>(new DiffusionModelOptions<double> { BetaEnd = 0.013, StepsOffset = 2 });
        Assert.Equal((0.00085, 0.013, 2), (changed.BetaStart, changed.BetaEnd, changed.StepsOffset));

        var own = new StableDiffusion15Options<double>(new StableDiffusion15Options<double>
        {
            StepsOffset = 0, UnconditionalProbability = 0.3, Pretrained = PretrainedSource.Safetensors("somewhere"),
        });
        Assert.Equal((0, 0.3, "somewhere"), (own.StepsOffset, own.UnconditionalProbability, own.Pretrained?.Locator));
        Assert.Throws<ArgumentOutOfRangeException>(() => own.UnconditionalProbability = 1.1);
        Assert.Throws<ArgumentOutOfRangeException>(() => own.UnconditionalProbability = double.NaN);
    }

    [Fact]
    public void ScheduleSettingThatContradictsTheCheckpoint_Throws()
    {
        using var reference = new StableDiffusionReference();
        var source = reference.Checkpoint();
        void Refused(string setting, Action<StableDiffusion15Options<double>> change)
        {
            var options = Options(source);
            change(options);
            var error = Assert.Throws<ArgumentException>(() => new StableDiffusion15Model<double>(options: options));
            Assert.Contains(setting, error.Message);
            Assert.Contains("Pretrained", error.Message);
        }

        Refused("TrainTimesteps", o => o.TrainTimesteps = 500);
        Refused("BetaStart", o => o.BetaStart = 0.001);
        Refused("BetaEnd", o => o.BetaEnd = 0.03);
        Refused("BetaSchedule", o => o.BetaSchedule = BetaSchedule.Linear);
        Refused("PredictionType", o => o.PredictionType = DiffusionPredictionType.VPrediction);
        Refused("TimestepSpacing", o => o.TimestepSpacing = TimestepSpacing.Trailing);
        Refused("StepsOffset", o => o.StepsOffset = 3);
    }

    // ----- training on captions -----

    private static Tensor<double> Images(int count) => StableDiffusionReference.Tensor("images", count, 3, 16, 16);

    // The keys and values of the cross-attention, the only weights as wide as the text.
    private static double[] TextKeys(IDiffusionModel<double> model)
    {
        var weights = Parameters(UNet(model)).Where(tensor => tensor.Rank == 2 && tensor.Shape.ToArray().Contains(16)).ToArray();
        Assert.Equal(8, weights.Length); // two in each of the four blocks
        return weights.SelectMany(tensor => tensor.ToArray()).ToArray();
    }

    private static StableDiffusion15Model<double> TrainOnCaptions(
        PretrainedSource source, string[] captions, bool compile, double unconditional = 0, int steps = 3, Func<int, string[]>? later = null)
    {
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<double>.Invalidate();
            var model = new StableDiffusion15Model<double>(options: Options(source, unconditional));
            var encoder = model.Conditioner ?? throw new InvalidOperationException("no encoder");
            for (int step = 0; step < steps; step++)
                model.Train(encoder.TokenizeBatch(step == 0 || later is null ? captions : later(step)), Images(captions.Length));
            Assert.Equal(compile ? (steps, 0) : (0, steps), (model.FusedTrainingStepCount, model.EagerTrainingStepCount));
            return model;
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    private static double Distance(double[] a, double[] b) => a.Zip(b, (x, y) => Math.Abs(x - y)).Max();

    [Fact(Timeout = 600000)]
    public async Task Train_ReadsTheCaptions_AndLeavesTheEncodersAlone()
    {
        await Task.Yield();
        using var reference = new StableDiffusionReference();
        var source = reference.Checkpoint();
        var untrained = new StableDiffusion15Model<double>(options: Options(source));
        var cat = TrainOnCaptions(source, new[] { "a cat", "a cat" }, compile: false);
        var dog = TrainOnCaptions(source, new[] { "a dog", "a dog" }, compile: false);

        Assert.True(Distance(TextKeys(untrained), TextKeys(cat)) > 1e-6, "the text keys were not trained");
        Assert.True(Distance(TextKeys(cat), TextKeys(dog)) > 1e-9, "the caption made no difference");
        Assert.Equal(untrained.VAE.GetParameters().ToArray(), cat.VAE.GetParameters().ToArray());
        var ids = Assert.IsType<CLIPTextConditioner<double>>(cat.Conditioner).Tokenize("a cat");
        Assert.Equal(untrained.Conditioner?.EncodeText(ids).ToArray(), cat.Conditioner?.EncodeText(ids).ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task CompiledCaptionTraining_ReadsEachStepsOwnCaptions()
    {
        // The compiled step is traced once. If the first captions were baked into it, the later ones would not count.
        await Task.Yield();
        using var reference = new StableDiffusionReference();
        var source = reference.Checkpoint();
        string[] Later(int step) => step == 1 ? new[] { "dog", "a cat dog" } : new[] { "", "a dog" };
        var first = new[] { "a cat", "cat" };
        var eager = TrainOnCaptions(source, first, compile: false, later: Later);
        var compiled = TrainOnCaptions(source, first, compile: true, later: Later);
        double worst = Distance(UNet(eager).GetParameters().ToArray(), UNet(compiled).GetParameters().ToArray());
        // The compiled Adam takes its betas as float, which moves weights by a few 1e-8 a step; another caption by the learning rate.
        Assert.True(worst < 1e-5, $"compiled training is {worst:G3} away from the eager one");
    }

    [Fact(Timeout = 600000)]
    public async Task ADroppedCaption_IsTheEmptyPrompt()
    {
        await Task.Yield();
        using var reference = new StableDiffusionReference();
        var source = reference.Checkpoint();
        // One step: the dropout draws a number per caption, so later steps see other noise than without it.
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = false });
            double[] Train(string caption)
            {
                var model = new StableDiffusion15Model<double>(options: Options(source, unconditional: 1));
                model.Train((model.Conditioner ?? throw new InvalidOperationException()).TokenizeBatch(new[] { caption, caption }), Images(2));
                return UNet(model).GetParameters().ToArray();
            }
            Assert.Equal(Train(""), Train("a cat"));
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
        }
    }

    [Fact]
    public void Train_OnCaptionsThatDoNotFit_IsRefused()
    {
        using var reference = new StableDiffusionReference();
        var model = new StableDiffusion15Model<double>(options: Options(reference.Checkpoint()));
        var ids = (model.Conditioner ?? throw new InvalidOperationException()).TokenizeBatch(new[] { "a cat", "a dog" });
        Assert.Contains("2 captions for 3 images", Assert.Throws<ArgumentException>(() => model.Train(ids, Images(3))).Message);

        var without = new StableDiffusion15Model<double>(unet: UNet(model), vae: (AiDotNet.Diffusion.VAE.StandardVAE<double>)model.VAE);
        Assert.Contains("text encoder", Assert.Throws<InvalidOperationException>(() => without.Train(ids, Images(2))).Message);
    }

    [Fact(Timeout = 600000)]
    public async Task Builder_TrainsOnCaptions_SavesAndLoads()
    {
        await Task.Yield();
        using var reference = new StableDiffusionReference();
        var source = reference.Checkpoint();
        StableDiffusion15Model<double> New() => new(options: Options(source));
        var model = New();
        var captions = (model.Conditioner ?? throw new InvalidOperationException()).TokenizeBatch(new[] { "a cat", "a dog", "cat", "dog" });
        var before = TextKeys(model);
        var optimizer = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                MaxIterations = 2, BatchSize = 2, UseEarlyStopping = false, InitialLearningRate = 1e-3,
            });
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(DataLoaders.FromTensors(captions, Images(4)))
            .BuildAsync();
        Assert.True(Distance(before, TextKeys(model)) > 1e-9, "the builder did not train the text keys");

        var latent = StableDiffusionReference.Tensor("latents", 1, 4, 8, 8);
        var expected = result.Predict(latent).ToArray();
        string path = Path.Combine(Path.GetTempPath(), "aidn_sd15_" + Guid.NewGuid().ToString("N") + ".bin");
        try
        {
            result.SaveModel(path);
            var loaded = AiModelResult<double, Tensor<double>, Tensor<double>>.LoadModel(path, _ => New());
            Assert.Equal(expected, loaded.Predict(latent).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }
}

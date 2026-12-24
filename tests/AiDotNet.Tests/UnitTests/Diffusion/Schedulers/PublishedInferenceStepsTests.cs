using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Diffusion.Control;
using AiDotNet.Diffusion.Extensions;
using AiDotNet.Diffusion.FastGeneration;
using AiDotNet.Diffusion.ImageEditing;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.SuperResolution;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using Moq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Schedulers;

/// <summary>How many steps a generation takes, and the noise a latent consistency sampler gets in each of them.</summary>
public class PublishedInferenceStepsTests
{
    public static IEnumerable<object[]> Published()
    {
        yield return Model("TSD-SR", () => new TSDSRModel<float>(), 1);
        yield return Model("SiD-DiT", () => new SiDDiTModel<float>(), 4);
        yield return Model("Shortcut", () => new OSDSModel<float>(), 1);
        yield return Model("Flow maps", () => new FlowMapModel<float>(), 1);
        yield return Model("PhotoMaker", () => new PhotoMakerModel<float>(), 50);
        yield return Model("T2I-Adapter", () => new T2IAdapterModel<float>(), 30);
        yield return Model("ControlNet Union", () => new ControlNetUnionModel<float>(), 30);
        yield return Model("MagicBrush", () => new MagicBrushModel<float>(), 100);
        yield return Model("Meissonic", () => new MeissonicModel<float>(), 64);
        yield return Model("InstructPix2Pix", () => new InstructPix2PixModel<float>(), 100);
        yield return Model("Step1X-Edit", () => new Step1XEditModel<float>(), 28);
        yield return Model("Kandinsky 2.2", () => new KandinskyModel<float>(version: KandinskyVersion.V2_2), 100);
        yield return Model("Kandinsky 3", () => new KandinskyModel<float>(), 50);
        yield return Model("SD-Turbo", () => new SDTurboModel<float>(), 1);
        yield return Model("SDXL-Lightning", () => new SDXLLightningModel<float>(), 4);
        yield return Model("PeRFlow", () => new PeRFlowModel<float>(), 4);
        yield return Model("PCM", () => new PCMModel<float>(), 4);
        yield return Model("SwiftBrush", () => new SwiftBrushModel<float>(), 1);
        yield return Model("SANA-Sprint", () => new SANASprintModel<float>(), 2);
        yield return Model("LCM", () => new LatentConsistencyModel<float>(), 4);
        yield return Model("SD 3", () => new StableDiffusion3Model<float>(), 28);
        yield return Model("SD 3.5 Medium", () => new StableDiffusion35Model<float>(variant: MMDiTXVariant.Medium), 40);
        yield return Model("SD 3.5 Large", () => new StableDiffusion35Model<float>(variant: MMDiTXVariant.Large), 28);
        yield return Model("SD 3.5 Large Turbo", () => new StableDiffusion35Model<float>(variant: MMDiTXVariant.LargeTurbo), 4);
        yield return Model("FLUX.1 [dev]", () => new Flux1Model<float>(variant: FluxVariant.Dev), 50);
        yield return Model("FLUX.1 [schnell]", () => new Flux1Model<float>(variant: FluxVariant.Schnell), 4);
        yield return Model("HiDream-I1 Full", () => new HiDreamModel<float>(variant: HiDreamVariant.Full), 50);
        yield return Model("HiDream-I1 Dev", () => new HiDreamModel<float>(variant: HiDreamVariant.Dev), 28);
        yield return Model("HiDream-I1 Fast", () => new HiDreamModel<float>(variant: HiDreamVariant.Fast), 16);
        static object[] Model(string name, Func<LatentDiffusionModelBase<float>> create, int steps) => [name, create, steps];
    }

    [Theory]
    [MemberData(nameof(Published))]
    public void WithoutANumber_AModelTakesItsPublishedSteps(string name, Func<LatentDiffusionModelBase<float>> create, int steps)
    {
        var model = create();
        Assert.True(steps == model.InferenceSteps(null), $"{name} takes {model.InferenceSteps(null)} steps, not {steps}.");
        Assert.Equal(7, model.InferenceSteps(7));
    }

    [Fact]
    public void OptionsWithoutANumber_KeepThePublishedSteps()
    {
        Assert.Equal(4, new SD3TurboModel<float>(options: new DiffusionModelOptions<float>()).InferenceSteps(null));
        Assert.Equal(6, new SD3TurboModel<float>(options: new DiffusionModelOptions<float> { DefaultInferenceSteps = 6 }).InferenceSteps(null));
    }

    [Theory]
    [InlineData(null, 0, 3)]
    [InlineData(null, 5, 5)]
    [InlineData(2, 5, 2)]
    public void Generation_TakesTheCallsStepsThenTheOptionsThenThePublished(int? requested, int inOptions, int expected)
    {
        var options = new DiffusionModelOptions<double> { DefaultInferenceSteps = inOptions };
        var model = new ThreeStepModel(options, new DDIMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion()));
        model.GenerateFromText("prompt", width: 4, height: 4, numInferenceSteps: requested, guidanceScale: 1.0);
        Assert.Equal(expected, model.Predictor.Timesteps.Distinct().Count());
        Assert.Single(model.Draws);
    }

    [Theory]
    [InlineData(null, 0, 3)]
    [InlineData(null, 5, 5)]
    [InlineData(2, 5, 2)]
    public async System.Threading.Tasks.Task ShapeGenerationUsesTheSameScheduleForSyncAndAsync(
        int? requested, int configured, int expected)
    {
        var options = new DiffusionModelOptions<double> { DefaultInferenceSteps = configured };
        using var model = new ThreeStepModel(options, new DDIMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion()));
        int[] shape = [1, 4, 4, 4];
        IDiffusionModel<double> sync = model;
        DiffusionModelBase<double> asyncModel = model;
        // The first synchronous call materializes lazy weights with one extra prediction
        // outside the denoising loop. Warm it separately before counting scheduler steps.
        sync.Generate(shape, 1, seed: 7);
        model.Predictor.Timesteps.Clear();
        if (requested.HasValue)
            sync.Generate(shape, requested.Value, seed: 7);
        else
            sync.Generate(shape, seed: 7);
        Assert.Equal(expected, model.Predictor.Timesteps.Count);
        model.Predictor.Timesteps.Clear();
        if (requested.HasValue)
            await asyncModel.GenerateAsync(shape, requested.Value, seed: 7);
        else
            await asyncModel.GenerateAsync(shape, seed: 7);
        Assert.Equal(expected, model.Predictor.Timesteps.Count);
    }

    [Theory]
    [InlineData(null, 0, 3)]
    [InlineData(null, 5, 5)]
    [InlineData(2, 5, 2)]
    public async System.Threading.Tasks.Task FacadeUsesTheModelsScheduleForGenerationAndTelemetry(
        int? requested, int configured, int expected)
    {
        var options = new DiffusionModelOptions<double> { DefaultInferenceSteps = configured };
        using var model = new ThreeStepModel(options, new DDIMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion()));
        var monitor = new Mock<ITrainingMonitor<double>>();
        var result = new AiModelResult<double, Tensor<double>, Tensor<double>>(
            new AiModelResultOptions<double, Tensor<double>, Tensor<double>>
            {
                OptimizationResult = new OptimizationResult<double, Tensor<double>, Tensor<double>> { BestSolution = model },
                TrainingMonitor = monitor.Object
            });
        var progress = new ProgressRecorder();
        int[] shape = [1, 4, 4, 4];
        if (requested is int count)
        {
            result.Generate(shape, count);
            await result.GenerateAsync(shape, count, progress: progress);
            result.GenerateBatch(shape, 2, count);
        }
        else
        {
            result.Generate(shape);
            await result.GenerateAsync(shape, progress: progress);
            result.GenerateBatch(shape, 2);
        }
        Assert.Equal(new[] { 0.0, 1.0 }, progress.Reports);
        Assert.Equal(4, model.CoreCalls.Count);
        Assert.All(model.CoreCalls, call => Assert.Equal(expected, call.Steps));
        foreach (string operation in new[] { "Generate", "GenerateAsync", "GenerateBatch" })
        {
            monitor.Verify(m => m.LogMetrics("inference",
                It.Is<Dictionary<string, double>>(metrics => metrics.ContainsKey(operation + ".result_count") && metrics[operation + ".result_count"] == expected), 0), Times.Once);
        }
    }

    [Theory]
    [InlineData(11)]
    [InlineData(null)]
    public void ABatchWithoutSeeds_HasDifferentSamplesAndCanBeRepeated(int? configured)
    {
        using var model = BatchModel(configured);
        var result = ResultOf(model);
        var first = Batch(result, null);
        for (int i = 0; i < first.Length; i++)
            for (int j = i + 1; j < first.Length; j++)
                Assert.NotEqual(first[i], first[j]);
        Assert.Equal(first, Batch(result, null));

        int seed = Assert.IsType<int>(model.UsedSeed);
        Assert.Equal(model.Generate(BatchShape, 3, seed).ToArray(), first[0]);
        if (configured is null) return;
        Assert.Equal(model.Generate(BatchShape, 3).ToArray(), first[0]);
        using var again = BatchModel(configured);
        Assert.Equal(first, Batch(ResultOf(again), null));
    }

    [Fact]
    public void ABatchWithSeeds_EqualsSingleGenerationsWithThem()
    {
        using var model = BatchModel(11);
        var result = ResultOf(model);
        int[] seeds = [5, 0, 5, 9];
        var batch = Batch(result, seeds);
        Assert.Equal(seeds.Select(seed => model.Generate(BatchShape, 3, seed).ToArray()), batch);

        // Samples the list is too short for differ from each other and equal those of a batch without seeds.
        var partly = Batch(result, [5]);
        Assert.Equal(batch[0], partly[0]);
        Assert.Equal(Batch(result, null).Skip(1), partly.Skip(1));
    }

    public static IEnumerable<object[]> SchedulersOfABatch()
    {
        yield return Scheduler("DDIM", config => new DDIMScheduler<double>(config));
        yield return Scheduler("PNDM", config => new PNDMScheduler<double>(config));
        yield return Scheduler("DPM-Solver multistep", config => new DPMSolverMultistepScheduler<double>(config));
        yield return Scheduler("UniPC multistep", config => new UniPCMultistepScheduler<double>(config));
        yield return Scheduler("UniPC", config => new UniPCScheduler<double>(config));
        yield return Scheduler("DEIS multistep", config => new DEISMultistepScheduler<double>(config));
        static object[] Scheduler(string name, Func<SchedulerConfig<double>, INoiseScheduler<double>> create) => [name, create];
    }

    /// <summary>
    /// A scheduler with memory keeps the earlier steps of a sample. None of it may reach the next sample of the batch, so
    /// every sample equals the one a new model with a new scheduler makes from the same seed.
    /// </summary>
    [Theory]
    [MemberData(nameof(SchedulersOfABatch))]
    public void EachSampleOfABatch_EqualsTheOneOfANewModel(string name, Func<SchedulerConfig<double>, INoiseScheduler<double>> create)
    {
        ThreeStepModel NewModel() => new(new DiffusionModelOptions<double> { Seed = 11 },
            create(SchedulerConfig<double>.CreateStableDiffusion()));
        int[] seeds = [5, 6, 7, 5];
        using var model = NewModel();
        var batch = ResultOf(model).GenerateBatch(BatchShape, 4, 6, seeds);
        for (int i = 0; i < seeds.Length; i++)
        {
            using var alone = NewModel();
            Assert.True(alone.Generate(BatchShape, 6, seeds[i]).ToArray().SequenceEqual(batch[i].ToArray()),
                $"{name}: sample {i} differs from the one made alone.");
        }
    }

    /// <summary>A fixed default would silently win over the configured and the published step count.</summary>
    [Fact]
    public void NoPublicDiffusionMethod_HasAFixedDefaultStepCount()
    {
        const System.Reflection.BindingFlags Declared = System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic
            | System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.DeclaredOnly;
        var fixedCounts = typeof(DiffusionModelBase<>).Assembly.GetTypes()
            .Where(type => type.IsVisible && (type.Namespace?.StartsWith("AiDotNet.Diffusion", StringComparison.Ordinal) == true
                || type.Name.EndsWith("DiffusionModel`1", StringComparison.Ordinal)))
            .SelectMany(type => type.GetMethods(Declared))
            .Where(method => method.GetParameters().Any(parameter =>
                parameter.Name == "numInferenceSteps" && parameter.HasDefaultValue && parameter.ParameterType == typeof(int)))
            .Select(method => $"{method.DeclaringType?.Name}.{method.Name}")
            // Changed on another branch.
            .Except(["ControlNetFluxModel`1.GenerateWithControl", "ControlNetSD3Model`1.GenerateWithControl"])
            .ToList();
        Assert.True(fixedCounts.Count == 0, string.Join(", ", fixedCounts));
    }

    private static readonly int[] BatchShape = [1, 4, 4, 4];

    private static ThreeStepModel BatchModel(int? seed) =>
        new(new DiffusionModelOptions<double> { Seed = seed }, new DDIMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion()));

    private static AiModelResult<double, Tensor<double>, Tensor<double>> ResultOf(ThreeStepModel model) =>
        new(new AiModelResultOptions<double, Tensor<double>, Tensor<double>>
        {
            OptimizationResult = new OptimizationResult<double, Tensor<double>, Tensor<double>> { BestSolution = model }
        });

    private static double[][] Batch(AiModelResult<double, Tensor<double>, Tensor<double>> result, int[]? seeds) =>
        result.GenerateBatch(BatchShape, 4, 3, seeds).Select(sample => sample.ToArray()).ToArray();

    [Theory]
    [InlineData(0, 100, 200)]
    [InlineData(5, 5, 5)]
    public void AudioLdmReturnsTheAlreadyDecodedResult(int configured, int audioSteps, int musicSteps)
    {
        using var model = new AudioLdmProbe(configured);
        Assert.Same(model.Sentinel, model.GenerateAudio("probe"));
        Assert.Equal(audioSteps, model.LastSteps);
        Assert.Same(model.Sentinel, model.GenerateMusic("probe"));
        Assert.Equal(musicSteps, model.LastSteps);
        Assert.Same(model.Sentinel, model.GenerateAudio("probe", numInferenceSteps: 7));
        Assert.Equal(7, model.LastSteps);
    }

    private sealed class AudioLdmProbe : AudioLDMModel<double>
    {
        public AudioLdmProbe(int configured)
            : base(options: new DiffusionModelOptions<double> { DefaultInferenceSteps = configured },
                unet: new UNetNoisePredictor<double>(inputChannels: 8, outputChannels: 8, baseChannels: 32,
                    channelMultipliers: [1, 2], numResBlocks: 1, attentionResolutions: [1], contextDim: 0,
                    numHeads: 2, inputHeight: 8, seed: 3),
                audioVAE: new AudioVAE<double>(blockOutChannels: [8, 8], layersPerBlock: 1, normGroups: 4, seed: 3),
                seed: 3)
        {
        }

        public Tensor<double> Sentinel { get; } = new([1, 2]);
        public int? LastSteps { get; private set; }

        public override Tensor<double> GenerateFromText(string prompt, string? negativePrompt = null,
            double? durationSeconds = null, int? numInferenceSteps = null, double guidanceScale = 3.0, int? seed = null)
        {
            LastSteps = numInferenceSteps;
            return Sentinel;
        }
    }

    private sealed class ProgressRecorder : IProgress<double>
    {
        public List<double> Reports { get; } = new();
        public void Report(double value) => Reports.Add(value);
    }

    [Fact]
    public void GenerateAndPredictDispatchToTheProtectedCoreWithResolvedSteps()
    {
        using var model = new ThreeStepModel(new DiffusionModelOptions<double>(),
            new DDIMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion()));
        int[] shape = [1, 4, 4, 4];
        model.Generate(shape, numInferenceSteps: 2);
        model.Predict(new Tensor<double>(shape));

        Assert.Equal(new[] { (2, false), (3, true) }, model.CoreCalls);
    }

    [Fact]
    public void GenerationHelpersLeaveOmittedCountsUnset()
    {
        // Optional arguments are compiled at the call site, including calls via interfaces.
        static void Check(Type type, string method)
        {
            var parameter = type.GetMethod(method)!.GetParameters().Single(p => p.Name == "numInferenceSteps");
            Assert.Equal(typeof(int?), parameter.ParameterType);
            Assert.True(parameter.HasDefaultValue);
            Assert.Null(parameter.DefaultValue);
        }

        Check(typeof(AiModelResultDiffusionExtensions), nameof(AiModelResultDiffusionExtensions.Generate));
        Check(typeof(AiModelResultDiffusionExtensions), nameof(AiModelResultDiffusionExtensions.GenerateAsync));
        Check(typeof(AiModelResultDiffusionExtensions), nameof(AiModelResultDiffusionExtensions.GenerateBatch));
        Check(typeof(PixArtModel<double>), nameof(PixArtModel<double>.GenerateVariations));
        Check(typeof(PixArtModel<double>), nameof(PixArtModel<double>.GenerateWithAspectRatio));
        Check(typeof(StableDiffusion15Model<double>), nameof(StableDiffusion15Model<double>.GenerateVariations));
        Check(typeof(IAudioDiffusionModel<double>), nameof(IAudioDiffusionModel<double>.GenerateMusic));
        Check(typeof(AudioDiffusionModelBase<double>), nameof(AudioDiffusionModelBase<double>.GenerateMusic));
        Check(typeof(AudioLDMModel<double>), nameof(AudioLDMModel<double>.GenerateMusic));
        Check(typeof(AudioLDMModel<double>), nameof(AudioLDMModel<double>.GenerateAudio));
        Check(typeof(AudioLDM2Model<double>), nameof(AudioLDM2Model<double>.GenerateMusic));
        Check(typeof(AudioLDM2Model<double>), nameof(AudioLDM2Model<double>.GenerateAudio));
        Check(typeof(StableCascadeModel<double>), nameof(StableCascadeModel<double>.Generate));
        Check(typeof(StableCascadeModel<double>), nameof(StableCascadeModel<double>.GenerateAsync));
    }

    [Theory]
    [InlineData(null, 0, 200)]
    [InlineData(null, 5, 5)]
    [InlineData(2, 5, 2)]
    public void OperationFallbackOnlyAppliesWhenTheCallerAndOptionsOmitTheCount(int? requested, int configured, int expected)
    {
        var options = new DiffusionModelOptions<double> { DefaultInferenceSteps = configured };
        using var model = new ThreeStepModel(options, new DDIMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion()));
        Assert.Equal(expected, model.InferenceSteps(requested, fallback: 200));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1001)]
    public void PeRFlowRejectsInvalidSegments(int count) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => new PeRFlowModel<float>(numSegments: count));

    [Theory]
    [InlineData(null, 28, 10)]
    [InlineData(17, 17, 17)]
    public void Step1XEditKeepsExplicitPredictionSteps(int? configured, int generation, int prediction)
    {
        using var model = new Step1XEditModel<float>(options: configured is int count
            ? new DiffusionModelOptions<float> { DefaultInferenceSteps = count } : null);
        Assert.Equal(generation, model.InferenceSteps(null));
        var property = typeof(LatentDiffusionModelBase<float>).GetProperty("PredictionSteps",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        Assert.Equal(prediction, Assert.IsType<int>(property!.GetValue(model)));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(4)]
    public void FewStepEditingPreservesStrengthAndUnmaskedPixels(int steps)
    {
        var options = new DiffusionModelOptions<double> { DefaultInferenceSteps = steps };
        using var model = new ThreeStepModel(options, new DDIMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion()));
        var original = new Tensor<double>(new[] { 1, 4, 4, 4 }, new Vector<double>(Enumerable.Repeat(0.25, 64).ToArray()));
        var mask = new Tensor<double>(new[] { 1, 1, 4, 4 });
        var preserved = model.Inpaint(original, mask, "prompt", guidanceScale: 1.0, seed: 3);
        Assert.Equal(original.ToArray(), preserved.ToArray());
        Assert.Equal(model.Scheduler.Timesteps.Skip(1).Concat(new[] { -1 }), model.BlendLevels);

        int FirstStep(double strength)
        {
            model.Predictor.Timesteps.Clear();
            model.ImageToImage(original, "prompt", strength: strength, guidanceScale: 1.0, seed: 3);
            Assert.Equal(steps, model.Scheduler.Timesteps.Length);
            return model.Predictor.Timesteps.First();
        }
        Assert.True(FirstStep(0.1) < FirstStep(0.9));
    }

    [Fact]
    public void AStepCountBelowOne_IsRefused()
    {
        var model = new ThreeStepModel(new DiffusionModelOptions<double>(), new DDIMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion()));
        Assert.ThrowsAny<ArgumentException>(() => model.GenerateFromText("prompt", width: 4, height: 4, numInferenceSteps: 0));
    }

    /// <summary>
    /// diffusers' LCMScheduler: denoised = c_out * x_0 + c_skip * x, then sqrt(a) * denoised + sqrt(1 - a) * fresh noise, and no
    /// noise after the last step.
    /// </summary>
    [Fact]
    public void LatentConsistencySampling_DrawsFreshNoiseForEveryStepButTheLast()
    {
        var scheduler = new LCMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion(), originalInferenceSteps: 1000);
        var model = new ThreeStepModel(new DiffusionModelOptions<double>(), scheduler);
        var drawn = model.GenerateFromText("prompt", width: 4, height: 4, guidanceScale: 1.0, seed: 3).ToArray();

        Assert.Equal(3, model.Draws.Count);
        Assert.NotEqual(model.Draws[0], model.Draws[1]);
        Assert.NotEqual(model.Draws[1], model.Draws[2]);

        var alphas = new double[1000];
        double product = 1.0;
        for (int t = 0; t < alphas.Length; t++)
        {
            double root = Math.Sqrt(0.00085) + ((Math.Sqrt(0.012) - Math.Sqrt(0.00085)) * t / 999.0);
            alphas[t] = product *= 1.0 - (root * root);
        }

        int[] timesteps = model.Predictor.Timesteps.Distinct().ToArray();
        Assert.Equal(3, timesteps.Length);
        var x = model.Draws[0];
        for (int step = 0; step < timesteps.Length; step++)
        {
            double a = alphas[timesteps[step]], scaled = timesteps[step] * 10.0;
            double skip = 0.25 / ((scaled * scaled) + 0.25), keep = scaled / Math.Sqrt((scaled * scaled) + 0.25);
            x = x.Select(v => (keep * (v - (Math.Sqrt(1 - a) * Formula.Noise(v))) / Math.Sqrt(a)) + (skip * v)).ToArray();
            if (step == timesteps.Length - 1) break;
            double next = alphas[timesteps[step + 1]];
            x = x.Zip(model.Draws[step + 1], (v, z) => (Math.Sqrt(next) * v) + (Math.Sqrt(1 - next) * z)).ToArray();
        }

        double error = drawn.Zip(x, (g, e) => Math.Abs(g - e)).Max();
        Assert.True(error < 1e-9, $"The largest difference is {error:R}.");
    }

    [Fact]
    public void LatentConsistencySampling_WithoutText_DrawsFreshNoiseToo()
    {
        double[] Draw(INoiseScheduler<double> scheduler) =>
            new ThreeStepModel(new DiffusionModelOptions<double>(), scheduler).Generate(new[] { 1, 4, 4, 4 }, 3, seed: 3).ToArray();
        var consistency = new LCMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion(), originalInferenceSteps: 1000);
        var first = Draw(consistency);
        Assert.Equal(first, Draw(consistency));

        // Without fresh noise, every value would depend on its own start value only.
        var model = new ThreeStepModel(new DiffusionModelOptions<double>(), consistency) { ConstantStart = true };
        Assert.True(model.Generate(new[] { 1, 4, 4, 4 }, 3, seed: 3).ToArray().Distinct().Count() > 1);
    }

    private static class Formula
    {
        public static double Noise(double value) => 0.3 * Math.Sin(value);
    }

    private sealed class ThreeStepModel : LatentDiffusionModelBase<double>
    {
        private readonly PlainVae _vae = new();
        private readonly OneText _text = new();

        public ThreeStepModel(DiffusionModelOptions<double> options, INoiseScheduler<double> scheduler) : base(options, scheduler)
        {
        }

        public FormulaPredictor Predictor { get; } = new();
        // The formula, identity VAE and constant text fixture have no learned weights.
        // The facade reads model metadata before making the first prediction.
        public override long ParameterCount => 0;
        public List<double[]> Draws { get; } = new();
        public bool ConstantStart { get; set; }
        public override IVAEModel<double> VAE => _vae;
        public override INoisePredictor<double> NoisePredictor => Predictor;
        public override IConditioningModule<double> Conditioner => _text;
        public override int LatentChannels => 4;
        public List<int> BlendLevels { get; } = new();

        protected override Tensor<double> BlendLatentsWithMask(Tensor<double> generated, Tensor<double> original,
            Tensor<double> mask, int timestep)
        {
            BlendLevels.Add(timestep);
            return base.BlendLatentsWithMask(generated, original, mask, timestep);
        }

        protected override int PublishedInferenceSteps => 3;

        protected override Tensor<double> SampleNoiseTensor(int[] shape, Random rng)
        {
            var noise = base.SampleNoiseTensor(shape, rng);
            Draws.Add(noise.ToArray());
            return noise;
        }

        public List<(int Steps, bool HasInitialSample)> CoreCalls { get; } = new();

        protected override Tensor<double> GenerateCore(int[] shape, int numInferenceSteps, int? seed, Vector<double>? initialSample)
        {
            CoreCalls.Add((numInferenceSteps, initialSample is not null));
            return base.GenerateCore(shape, numInferenceSteps, seed,
                ConstantStart ? new Vector<double>(Enumerable.Repeat(0.5, 64).ToArray()) : initialSample);
        }
    }

    private sealed class FormulaPredictor : NoisePredictorBase<double>
    {
        public List<int> Timesteps { get; } = new();
        public override int InputChannels => 4;
        public override int OutputChannels => 4;
        public override int BaseChannels => 4;
        public override int TimeEmbeddingDim => 4;
        public override bool SupportsCFG => true;
        public override bool SupportsCrossAttention => true;
        public override int ContextDimension => 1;

        public override Tensor<double> PredictNoise(Tensor<double> noisySample, int timestep, Tensor<double>? conditioning = null)
        {
            Timesteps.Add(timestep);
            return new Tensor<double>(noisySample.Shape.ToArray(), new Vector<double>(noisySample.ToArray().Select(Formula.Noise).ToArray()));
        }

        public override Tensor<double> PredictNoiseWithEmbedding(Tensor<double> noisySample, Tensor<double> timeEmbedding, Tensor<double>? conditioning = null) =>
            PredictNoise(noisySample, 0, conditioning);

        protected override Vector<double> GetParameterGradients() => new(0);
    }

    private sealed class PlainVae : VAEModelBase<double>
    {
        public override int InputChannels => 4;
        public override int LatentChannels => 4;
        public override int DownsampleFactor => 1;
        public override double LatentScaleFactor => 1.0;
        public override Tensor<double> Encode(Tensor<double> image, bool sampleMode = true) => image;
        public override (Tensor<double> Mean, Tensor<double> LogVariance) EncodeWithDistribution(Tensor<double> image) =>
            (image, new Tensor<double>(image.Shape.ToArray()));
        public override Tensor<double> Decode(Tensor<double> latent) => latent;
        protected override Vector<double> GetParameterGradients() => new(0);
    }

    private sealed class OneText : IConditioningModule<double>
    {
        public int EmbeddingDimension => 1;
        public ConditioningType ConditioningType => ConditioningType.Text;
        public bool ProducesPooledOutput => false;
        public int MaxSequenceLength => 1;
        public Tensor<double> Encode(Tensor<double> input) => EncodeText(input);
        public Tensor<double> EncodeText(Tensor<double> tokenIds, Tensor<double>? attentionMask = null) => new(new[] { 1, 1, 1 });
        public Tensor<double> GetPooledEmbedding(Tensor<double> sequenceEmbeddings) => new(new[] { 1, 1 });
        public Tensor<double> GetUnconditionalEmbedding(int batchSize) => new(new[] { batchSize, 1, 1 });
        public Tensor<double> Tokenize(string text) => new(new[] { 1, 1 });
        public Tensor<double> TokenizeBatch(string[] texts) => throw new NotSupportedException();
    }
}

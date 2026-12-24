using System;
using System.Linq;
using System.Reflection;
using System.Runtime.ExceptionServices;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralRadianceFields.Models;
using AiDotNet.PointCloud.Models;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.VisionLanguage.Editing;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// A learning rate or weight decay in a model's options must change how the model trains. Models with a test fixture are
/// measured through it, without the allowances the generated tests make for known defects; the others are built here.
/// </summary>
[Collection("FoundationScaleSerial")]
[Trait("Category", "PaperFidelity")]
public class TrainingOptionsReachTheOptimizerTests
{
    private const string Rate = "LearningRate";
    private const string GanRate = "InitialLearningRate";
    private const string Decay = "WeightDecay";

    [ScaledSkippableTheory(BaseTimeoutMilliseconds = 300000)]
    [InlineData("Generated.AdaSpeechTests", Decay)]
    [InlineData("Generated.AdaSpeech2Tests", Decay)]
    [InlineData("Generated.AlignTTSTests", Decay)]
    [InlineData("NeuralNetworks.BigGANTests", GanRate)]
    [InlineData("Generated.BridgeTowerTests", Rate)]
    [InlineData("Generated.BridgeTowerTests", Decay)]
    [InlineData("NeuralNetworks.CycleGANTests", GanRate)]
    [InlineData("NeuralNetworks.DCGANTests", GanRate)]
    [InlineData("Generated.DGCNNTests", Rate)]
    [InlineData("Generated.DINOv2Tests", Rate)]
    [InlineData("Generated.DINOv2Tests", Decay)]
    [InlineData("Generated.DINOv3Tests", Rate)]
    [InlineData("Generated.DINOv3Tests", Decay)]
    [InlineData("Generated.DiTToTTSTests", Decay)]
    [InlineData("Generated.E3TTSTests", Rate)]
    [InlineData("Generated.E3TTSTests", Decay)]
    [InlineData("Generated.ECAPATDNNSpeakerTests", Decay)]
    [InlineData("Generated.EfficientTAMTests", Rate)]
    [InlineData("Generated.EfficientTAMTests", Decay)]
    [InlineData("Generated.EmotiVoiceTests", Decay)]
    [InlineData("Generated.FastSpeechTests", Rate)]
    [InlineData("Generated.FastSpeechTests", Decay)]
    [InlineData("Generated.FastSpeech2Tests", Rate)]
    [InlineData("Generated.FastSpeech2Tests", Decay)]
    [InlineData("Generated.Florence2Tests", Rate)]
    [InlineData("Generated.Florence2Tests", Decay)]
    [InlineData("Generated.GraphAttentionPortfolioTests", Rate)]
    [InlineData("NeuralNetworks.InfoGANTests", GanRate)]
    [InlineData("Generated.InstantNGPTests", Rate)]
    [InlineData("Generated.InternViTTests", Rate)]
    [InlineData("Generated.InternViTTests", Decay)]
    [InlineData("Generated.LXMERTTests", Rate)]
    [InlineData("Generated.LXMERTTests", Decay)]
    [InlineData("Generated.LlamaOmniTests", Decay)]
    [InlineData("Generated.MARS5TTSTests", Rate)]
    [InlineData("Generated.MARS5TTSTests", Decay)]
    [InlineData("Generated.MatchaTTSTests", Decay)]
    [InlineData("Generated.MedicalSAM2Tests", Rate)]
    [InlineData("Generated.MedicalSAM2Tests", Decay)]
    [InlineData("Generated.MegaTTS2Tests", Rate)]
    [InlineData("Generated.MegaTTS2Tests", Decay)]
    [InlineData("Generated.MegaTTS3Tests", Decay)]
    [InlineData("Generated.MetaVoice1BTests", Rate)]
    [InlineData("Generated.MetaVoice1BTests", Decay)]
    [InlineData("Generated.MoshiTests", Rate)]
    [InlineData("Generated.MoshiTests", Decay)]
    [InlineData("Generated.OpenVoiceTests", Rate)]
    [InlineData("Generated.OpenVoiceTests", Decay)]
    [InlineData("Generated.PerceptionEncoderTests", Rate)]
    [InlineData("Generated.PerceptionEncoderTests", Decay)]
    [InlineData("Generated.Pix2PixTests", GanRate)]
    [InlineData("Generated.PortaSpeechTests", Rate)]
    [InlineData("Generated.PortaSpeechTests", Decay)]
    [InlineData("Generated.ProDiffTests", Decay)]
    [InlineData("Generated.PromptTTSTests", Rate)]
    [InlineData("Generated.PromptTTSTests", Decay)]
    [InlineData("Generated.RADIOv25Tests", Rate)]
    [InlineData("Generated.RADIOv25Tests", Decay)]
    [InlineData("NeuralNetworks.SAGANTests", GanRate)]
    [InlineData("NeuralNetworks.SAMEncoderTests", Rate)]
    [InlineData("NeuralNetworks.SAMEncoderTests", Decay)]
    [InlineData("Generated.SAM2Tests", Rate)]
    [InlineData("Generated.SAM2Tests", Decay)]
    [InlineData("Generated.SAM21Tests", Rate)]
    [InlineData("Generated.SAM21Tests", Decay)]
    [InlineData("Generated.SPEARTTSTests", Rate)]
    [InlineData("Generated.SPEARTTSTests", Decay)]
    [InlineData("Generated.SigLIPSOTests", Rate)]
    [InlineData("Generated.SigLIPSOTests", Decay)]
    [InlineData("Generated.SignatureInformedTransformerTests", Rate)]
    [InlineData("Generated.SpeechT5Tests", Decay)]
    [InlineData("Generated.SpeedySpeechTests", Decay)]
    [InlineData("Generated.TabNetNetworkTests", Rate)]
    [InlineData("Generated.TacotronTests", Decay)]
    [InlineData("Generated.TortoiseTTSTests", Decay)]
    [InlineData("Generated.ViTTests", Rate)]
    [InlineData("Generated.ViTTests", Decay)]
    [InlineData("Generated.VoiceCraftTests", Decay)]
    [InlineData("Generated.VoiceboxTests", Decay)]
    [InlineData("Generated.WGANTests", GanRate)]
    [InlineData("Generated.WGANGPTests", GanRate)]
    public async System.Threading.Tasks.Task ThroughTheModelsFixture(string fixture, string option)
    {
        await System.Threading.Tasks.Task.Yield();
        string name = "AiDotNet.Tests.ModelFamilyTests." + fixture;
        var type = typeof(TrainingOptionsReachTheOptimizerTests).Assembly.GetType(name);
        Assert.True(type is not null, $"The test fixture {name} doesn't exist.");
        if (type is null) return;
        var check = type.GetMethod("AssertOptionChangesObservableBehaviour", BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.True(check is not null, $"{name} can't measure an option.");
        if (check is null) return;

        var instance = Activator.CreateInstance(type);
        try
        {
            check.Invoke(instance, new object[] { option });
        }
        catch (TargetInvocationException failure) when (failure.InnerException is { } cause)
        {
            // The generated tests skip a listed defect; here it is a failure like any other.
            if (cause is SkipException) Assert.Fail(cause.Message);
            ExceptionDispatchInfo.Capture(cause).Throw();
        }
        finally
        {
            (instance as IDisposable)?.Dispose();
        }
    }

    [Theory]
    [InlineData("NeRF", Rate)]
    [InlineData("PointNet", Rate)]
    [InlineData("SAM", Rate)]
    [InlineData("SAM", Decay)]
    [InlineData("MedSAM2", Rate)]
    [InlineData("MedSAM2", Decay)]
    public void InTraining(string model, string option)
    {
        double[]? start = null;
        double[] small = Train(model, option, 1e-4, ref start);
        double[] again = Train(model, option, 1e-4, ref start);
        double[] large = Train(model, option, 1e-1, ref start);

        Assert.True(small.SequenceEqual(again), $"{model} trains differently from run to run, so the option can't be judged.");
        Assert.False(small.SequenceEqual(large), $"{model} trains to the same weights whatever {option} is set to.");
    }

    [Theory]
    [InlineData("StableAudioModel", Rate)]
    [InlineData("EmuEdit", Decay)]
    [InlineData("MGIE", Decay)]
    [InlineData("SmartEdit", Decay)]
    public void InADiffusionModelsOptimizer(string model, string option)
    {
        const double set = 0.0375;
        var diffusion = Assert.IsAssignableFrom<IOwnTrainingSetup<float>>(Diffusion(model, set));
        try
        {
            object options = diffusion.ResolveTrainingOptimizer().GetOptions();
            var property = options.GetType().GetProperty(option == Rate ? GanRate : option);
            Assert.True(property is not null, $"{model} trains with an optimizer that has no {option}.");
            Assert.Equal(set, Convert.ToDouble(property?.GetValue(options)), 6);
        }
        finally
        {
            (diffusion as IDisposable)?.Dispose();
        }
    }

    // Every run starts from the first run's weights and takes two steps on the same batch.
    private static double[] Train(string name, string option, double value, ref double[]? start)
    {
        using var model = Network(name, option, value);
        var (input, target) = Batch(name);
        model.Predict(input);
        if (start is null) start = model.GetParameters().ToArray();
        else model.SetParameters(new Vector<double>((double[])start.Clone()));

        model.SetTrainingMode(true);
        for (int step = 0; step < 2; step++) model.Train(input, target);
        double[] trained = model.GetParameters().ToArray();
        Assert.False(trained.SequenceEqual(start), $"{name} didn't train.");
        return trained;
    }

    private static NeuralNetworkBase<double> Network(string name, string option, double value) => name switch
    {
        "NeRF" => new NeRF<double>(options: new NeRFOptions
        {
            Seed = 5, PositionEncodingLevels = 2, DirectionEncodingLevels = 2, HiddenDim = 8, NumLayers = 1, ColorHiddenDim = 4,
            ColorNumLayers = 1, UseHierarchicalSampling = false, RenderSamples = 2, LearningRate = value,
        }),
        "PointNet" => new PointNet<double>(new PointNetOptions
        {
            NumClasses = 4, InputFeatureDim = 3, InputTransformDim = 3, InputMlpChannels = new[] { 16, 32 },
            FeatureMlpChannels = new[] { 32, 64 }, ClassifierChannels = new[] { 32 }, UseDropout = false, LearningRate = value,
        }),
        "SAM" => new SAM<double>(Picture32(), options: Sam(option, value)),
        "MedSAM2" => new MedSAM2<double>(Picture32(), options: MedSam2(option, value)),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No model to train."),
    };

    private static NeuralNetworkArchitecture<double> Picture32() => new(
        InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep,
        inputSize: 0, inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 1);

    private static SAMOptions Sam(string option, double value)
    {
        var options = new SAMOptions
        {
            NumClasses = 1, EncoderDim = 32, EncoderDepth = 1, EncoderHeads = 2, GlobalAttentionBlocks = new[] { 0 },
        };
        if (option == Decay) options.WeightDecay = value;
        else options.LearningRate = value;
        return options;
    }

    private static MedSAM2Options MedSam2(string option, double value)
    {
        var options = new MedSAM2Options
        {
            ImageSize = 32, HieraEmbeddingDimension = 8, HieraStageDepths = new[] { 1, 1, 1, 1 }, HieraInitialHeadCount = 1,
            HieraWindowSizes = new[] { 4, 4, 2, 1 }, HieraGlobalAttentionBlockIndexes = new[] { 2 }, ModelDimension = 32,
            MemoryDimension = 16, DecoderHeadCount = 2, MaskDecoderMlpDimension = 32, MemoryAttentionLayerCount = 1,
            MemoryAttentionFeedForwardDimension = 32, MemoryFuserDimension = 32, CorrectionPoints = 1, Seed = 5,
        };
        if (option == Decay) options.WeightDecay = value;
        else options.LearningRate = value;
        return options;
    }

    private static (Tensor<double> Input, Tensor<double> Target) Batch(string name) => name switch
    {
        "NeRF" => (Wave(4, 6), Wave(4, 4)),
        "PointNet" => (Wave(16, 3), new Tensor<double>(new[] { 0.0, 1.0, 0.0, 0.0 }, new[] { 1, 4 })),
        "SAM" => (Wave(1, 3, 32, 32), new Tensor<double>(Disc().ToArray(), new[] { 32 * 32 })),
        "MedSAM2" => (Wave(1, 3, 32, 32), Disc()),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No batch to train on."),
    };

    private static Tensor<double> Wave(params int[] shape)
        => new(Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(i => 0.5 + 0.4 * Math.Sin(0.7 * i)).ToArray(), shape);

    private static Tensor<double> Disc()
        => new(Enumerable.Range(0, 32 * 32).Select(i => Math.Pow(i % 32 - 15.5, 2) + Math.Pow(i / 32 - 15.5, 2) < 64 ? 1.0 : 0.0).ToArray(),
            new[] { 1, 1, 32, 32 });

    // The networks are small and never run: only the optimizer the model would train with is read.
    private static object Diffusion(string name, double value) => name switch
    {
        "StableAudioModel" => new StableAudioModel<float>(options: new DiffusionModelOptions<float>
        {
            LearningRate = value,
            NoisePredictor = new DiffusionNoisePredictorOptions { HiddenSize = 64, NumLayers = 1, NumHeads = 2 },
            Vae = new DiffusionVaeOptions { BaseChannels = 32, NumResBlocksPerLevel = 1 },
        }),
        "EmuEdit" => new EmuEdit<float>(options: new EmuEditOptions
        {
            WeightDecay = value, DecoderDim = 64, NumDecoderLayers = 1, NumHeads = 4, VocabSize = 1000, MaxSequenceLength = 32,
        }, unet: Unet(32, 16), vae: Vae(16), seed: 42),
        "MGIE" => new MGIE<float>(options: new MGIEOptions
        {
            WeightDecay = value, ImageSize = 28, VisionPatchSize = 14, VisionDim = 32, NumVisionLayers = 1, DecoderDim = 64,
            NumDecoderLayers = 1, NumHeads = 4, VocabSize = 1000, MaxSequenceLength = 32,
        }, unet: Unet(8, 4), vae: Vae(4), seed: 42),
        "SmartEdit" => new SmartEdit<float>(options: new SmartEditOptions
        {
            WeightDecay = value, ImageSize = 28, VisionPatchSize = 14, VisionDim = 32, NumVisionLayers = 1, DecoderDim = 64,
            NumDecoderLayers = 1, NumHeads = 4, VocabSize = 1000, MaxSequenceLength = 32,
        }, unet: Unet(8, 4), vae: Vae(4), seed: 42),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No diffusion model to build."),
    };

    private static UNetNoisePredictor<float> Unet(int inputs, int outputs) => new(
        inputChannels: inputs, outputChannels: outputs, baseChannels: 32, channelMultipliers: new[] { 1, 2 }, numResBlocks: 1,
        attentionResolutions: new[] { 1 }, contextDim: 768, numHeads: 8, inputHeight: 8, seed: 42);

    private static StandardVAE<float> Vae(int latents) => new(
        inputChannels: 3, latentChannels: latents, baseChannels: 8, channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1,
        latentScaleFactor: 0.18215, seed: 42);
}

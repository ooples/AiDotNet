using AiDotNet.Diffusion;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Transformers;

/// <summary>
/// What a diffusion model was built with is in its file: the text encoders with their weights, and settings that no weight
/// shows, such as the number of attention heads. A program that has only the file gets the same model.
/// </summary>
public class SavedDiffusionPartsTests
{
    private const string Prompt = "a small red car";

    private sealed class OwnLoss : MeanSquaredErrorLoss<float>
    {
        public OwnLoss(int unknown) => _ = unknown;
    }

    [Theory]
    [MemberData(nameof(SavedDiffusionModelTests.Families), MemberType = typeof(SavedDiffusionModelTests))]
    public void OwnSizes_AreLoadedFromTheFileAlone(string family)
    {
        using var model = SavedDiffusionModelTests.WithNonzeroWeights(SavedDiffusionModelTests.Create(family));
        using var loaded = Load(model);
        var x = SavedDiffusionModelTests.Latents(family);
        Assert.Equal(model.Predict(x).ToArray(), loaded.Predict(x).ToArray());
    }

    [Theory]
    [InlineData(1, 0.5)]
    [InlineData(4, 0.18215)]
    public void HeadsAndVaeScale_AreLoadedFromTheFileAlone(int heads, double scale)
    {
        using var model = SavedDiffusionModelTests.WithNonzeroWeights(StableDiffusion(null, heads, scale));
        using var loaded = Load(model);
        Assert.Equal(scale, loaded.VAE.LatentScaleFactor);
        Assert.Equal(heads, ((UNetNoisePredictor<float>)loaded.NoisePredictor).NumHeads);
        var x = SavedDiffusionModelTests.Latents("unet");
        Assert.Equal(model.Predict(x).ToArray(), loaded.Predict(x).ToArray());
        Assert.Equal(model.VAE.ScaleLatent(x).ToArray(), loaded.VAE.ScaleLatent(x).ToArray());
    }

    public static TheoryData<string> Encoders => new() { "clip", "t5", "dual", "triple" };

    [Theory]
    [MemberData(nameof(Encoders))]
    public void TextEncoder_IsLoadedFromTheFileAlone(string kind)
    {
        using var model = StableDiffusion(Encoder(kind, 1));
        using var loaded = Load(model);
        AssertSameText(model.Conditioner, loaded.Conditioner);
    }

    [Theory]
    [MemberData(nameof(Encoders))]
    public void TextEncoder_IsLoadedIntoAModelWithAnotherOne(string kind)
    {
        using var model = StableDiffusion(Encoder(kind, 1));
        using var other = StableDiffusion(Encoder(kind, 2));
        Assert.NotEqual(Text(model.Conditioner), Text(other.Conditioner));
        other.Deserialize(model.Serialize());
        AssertSameText(model.Conditioner, other.Conditioner);
    }

    /// <summary>The file has two CLIPs, and the model it is loaded into uses one in both places: it cannot hold both.</summary>
    [Fact]
    public void TwoEncoders_AreNotLoadedIntoOne()
    {
        TripleTextConditioner<float> Shared(int variant)
        {
            var clip = Clip(variant);
            return new TripleTextConditioner<float>(clip, clip, T5(3, hidden: 32));
        }

        using var model = StableDiffusion(Encoder("triple", 1));
        using var other = StableDiffusion(Shared(7), seed: 9);
        var before = Text(other.Conditioner);
        var ownerWeights = other.GetParameterChunks().Select(chunk => chunk.ToArray()).ToArray();
        var scheduler = other.Scheduler;
        var refusal = Assert.Throws<InvalidOperationException>(() => other.Deserialize(model.Serialize()));
        Assert.Contains("clipGEncoder", refusal.Message, StringComparison.Ordinal);
        Assert.Contains("two separate CLIPTextConditioner", refusal.Message, StringComparison.Ordinal);
        Assert.Equal(before, Text(other.Conditioner));
        Assert.Same(scheduler, other.Scheduler);
        var after = other.GetParameterChunks().ToArray();
        Assert.Equal(ownerWeights.Length, after.Length);
        for (int i = 0; i < ownerWeights.Length; i++) Assert.Equal(ownerWeights[i], after[i].ToArray());
        Assert.Equal(9, other.UsedSeed);

        // One encoder in both places, or two with the same weights, do fit.
        using var same = StableDiffusion(Shared(1));
        other.Deserialize(same.Serialize());
        AssertSameText(same.Conditioner, other.Conditioner);
        // Each new encoder draws its own weights.
        var first = Clip(2);
        var second = Clip(2);
        second.SetParameters(first.GetParameters());
        using var equal = StableDiffusion(new TripleTextConditioner<float>(first, second, T5(3, hidden: 32)));
        other.Deserialize(equal.Serialize());
        AssertSameText(equal.Conditioner, other.Conditioner);
    }

    [Fact]
    public void SecondTextEncoder_IsLoaded()
    {
        using var model = Sdxl(1);
        using var loaded = (SDXLModel<float>)Load(model);
        AssertSameText(model.Conditioner, loaded.Conditioner);
        AssertSameText(model.SecondaryConditioner, loaded.SecondaryConditioner);

        using var other = Sdxl(5);
        other.Deserialize(model.Serialize());
        AssertSameText(model.SecondaryConditioner, other.SecondaryConditioner);
    }

    [Fact]
    public void ResultFile_HasTheTextEncoderAndSettings_WithoutAFactory()
    {
        using var model = SavedDiffusionModelTests.WithNonzeroWeights(StableDiffusion(Encoder("dual", 1), heads: 4, scale: 0.5));
        model.TrainingSampleSpace = DiffusionTrainingSampleSpace.Latent;
        var result = new AiDotNet.Models.Results.AiModelResult<float, Tensor<float>, Tensor<float>> { Model = model };
        result.OptimizationResult.BestSolution = model;
        var loaded = new AiDotNet.Models.Results.AiModelResult<float, Tensor<float>, Tensor<float>>();
        loaded.Deserialize(result.Serialize());

        var restored = Assert.IsType<StableDiffusion15Model<float>>(loaded.Model);
        Assert.Equal(DiffusionTrainingSampleSpace.Latent, restored.TrainingSampleSpace);
        Assert.Equal(0.5, restored.VAE.LatentScaleFactor);
        AssertSameText(model.Conditioner, restored.Conditioner);
        var x = SavedDiffusionModelTests.Latents("unet");
        Assert.Equal(model.Predict(x).ToArray(), restored.Predict(x).ToArray());
    }

    [Fact]
    public void ControlStrength_IsLoaded()
    {
        using var model = new AiDotNet.Diffusion.Control.ControlNetModel<float>(baseUNet: UNet(16), vae: Vae(), seed: 1) { ConditioningStrength = 0.3 };
        Assert.Equal(0.3, ((AiDotNet.Diffusion.Control.ControlNetModel<float>)Load(model)).ConditioningStrength);
    }

    [Fact]
    public void LossAFileCannotHold_DoesNotKeepTheModelFromLoading()
    {
        using var model = SavedDiffusionModelTests.WithNonzeroWeights(StableDiffusion(null, loss: new OwnLoss(1)));
        using var loaded = Load(model);
        var x = SavedDiffusionModelTests.Latents("unet");
        Assert.Equal(model.Predict(x).ToArray(), loaded.Predict(x).ToArray());
    }

    [Fact]
    public void FileWithoutARecord_LoadsIntoAModelBuiltTheSameWay()
    {
        using var model = StableDiffusion(Encoder("clip", 1));
        using var state = new MemoryStream();
        model.SaveState(state);
        using var other = StableDiffusion(Encoder("clip", 2));
        other.Deserialize(state.ToArray());
        AssertSameText(model.Conditioner, other.Conditioner);
    }

    [Fact]
    public void WeightsOfATextEncoderTheModelLacks_AreRefusedWithThatReason()
    {
        using var model = StableDiffusion(Encoder("clip", 1));
        using var without = StableDiffusion(null);
        var error = Assert.Throws<InvalidOperationException>(() => without.Deserialize(model.Serialize()));
        Assert.Contains("without its text encoder", error.Message);
    }

    private static LatentDiffusionModelBase<float> Load(LatentDiffusionModelBase<float> model)
    {
        byte[] file = model.Serialize();
        using var payload = new MemoryStream(file, writable: false);
        var loaded = (LatentDiffusionModelBase<float>)ModelTypeRegistry.CreateInstance<float>(model.GetType(), payload);
        loaded.Deserialize(file);
        return loaded;
    }

    [Fact]
    public void NestedWeightsLoaded_InvokesOnParametersRestoredAndInvalidatesTrainableParametersCache()
    {
        using var model = StableDiffusion(Encoder("clip", 1));
        using var other = StableDiffusion(Encoder("clip", 2));

        // Populate _cachedTrainableParameters on the target model.
        var cachedField = typeof(DiffusionModelBase<float>).GetField(
            "_cachedTrainableParameters",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
            ?? throw new MissingFieldException(typeof(DiffusionModelBase<float>).FullName, "_cachedTrainableParameters");
        cachedField.SetValue(other, Array.Empty<Tensor<float>>());
        Assert.NotNull(cachedField.GetValue(other));

        // Loading a serialized model with different nested text-encoder weights triggers OnNestedWeightsLoaded -> OnParametersRestored -> ForgetWhatOldWeightsComputed -> InvalidateTrainableParametersCache.
        other.Deserialize(model.Serialize());

        Assert.Null(cachedField.GetValue(other));
    }

    private static UNetNoisePredictor<float> UNet(int contextDim, int heads = 2, int addEmbedding = 0) => new(
        baseChannels: 32, channelMultipliers: new[] { 1, 2 }, numResBlocks: 1, attentionResolutions: new[] { 1 },
        contextDim: contextDim, numHeads: heads, inputHeight: 8, addEmbeddingInputDim: addEmbedding, seed: 1);

    private static StandardVAE<float> Vae(double scale = 0.18215) => new(
        inputChannels: 3, latentChannels: 4, baseChannels: 8, channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1,
        latentScaleFactor: scale, seed: 1);

    private static StableDiffusion15Model<float> StableDiffusion(
        IConditioningModule<float>? conditioner, int heads = 2, double scale = 0.18215, ILossFunction<float>? loss = null, int seed = 1) => new(
        options: new DiffusionModelOptions<float> { Seed = seed, LossFunction = loss },
        unet: UNet(16, heads), vae: Vae(scale), conditioner: conditioner, seed: seed);

    private static SDXLModel<float> Sdxl(int variant) => new(
        options: new DiffusionModelOptions<float> { Seed = 1 }, unet: UNet(32, addEmbedding: 160), vae: Vae(),
        conditioner1: Clip(variant), conditioner2: Clip(variant + 1), crossAttentionDim: 32, seed: 1);

    private static IConditioningModule<float> Encoder(string kind, int variant) => kind switch
    {
        "clip" => Clip(variant),
        "t5" => T5(variant),
        "dual" => new DualTextConditioner<float>(Clip(variant), T5(variant + 1)),
        "triple" => new TripleTextConditioner<float>(Clip(variant), Clip(variant + 1), T5(variant + 2, hidden: 32)),
        _ => throw new ArgumentOutOfRangeException(nameof(kind)),
    };

    private static CLIPTextConditioner<float> Clip(int variant) => Trained(new CLIPTextConditioner<float>(
        ClipTokenizerFactory.CreateSimple(), options: new CLIPTextConditionerOptions
        {
            HiddenSize = 16, NumLayers = 1, NumHeads = 2, IntermediateSize = 32, ProjectionSize = 16,
        }), variant);

    private static T5TextConditioner<float> T5(int variant, int hidden = 16) => Trained(new T5TextConditioner<float>(
        LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.FlanT5), options: new T5TextConditionerOptions
        {
            HiddenSize = hidden, NumLayers = 1, NumHeads = 2, KeyValueSize = 8, FeedForwardSize = 32, MaxSequenceLength = 16,
        }), variant);

    private static TConditioner Trained<TConditioner>(TConditioner encoder, int variant) where TConditioner : TextConditioningBase<float>
    {
        encoder.EncodeText(encoder.Tokenize(Prompt));
        var weights = encoder.GetParameters();
        for (int i = 0; i < weights.Length; i++) weights[i] = (0.7f * weights[i]) + (0.05f * (float)Math.Sin((0.37 * i) + variant));
        encoder.SetParameters(weights);
        return encoder;
    }

    private static float[] Text(IConditioningModule<float>? encoder)
    {
        Assert.NotNull(encoder);
        if (encoder is DualTextConditioner<float> dual)
        {
            var (sequence, pooled) = dual.EncodeDual(Prompt);
            return sequence.ToArray().Concat(pooled.ToArray()).ToArray();
        }

        var encoded = encoder!.EncodeText(encoder.Tokenize(Prompt));
        return encoded.ToArray().Concat(encoder.GetPooledEmbedding(encoded).ToArray()).ToArray();
    }

    private static void AssertSameText(IConditioningModule<float>? expected, IConditioningModule<float>? actual)
        => Assert.Equal(Text(expected), Text(actual));
}

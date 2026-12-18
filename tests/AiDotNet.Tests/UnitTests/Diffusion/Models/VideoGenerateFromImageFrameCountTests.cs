using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Models;

/// <summary>
/// Every video model that supports image-to-video returns a clip of the requested length, frames-first:
/// [batch, frames, channels, height, width]. The models are found by reflection over every concrete
/// <see cref="VideoDiffusionModelBase{T}"/> so a new model is covered without editing this file.
/// </summary>
[Collection("FoundationScaleSerial")]
public class VideoGenerateFromImageFrameCountTests
{
    private const int ImageSize = 32;
    private const int LatentSize = 16; // the small VAEs below downsample 2x

    // The 3D U-Nets are built for 8-frame clips and asked for 3 or 5: their temporal layers run over any clip length.
    private const int TypicalUNetFrames = 8;

    public static IEnumerable<object[]> ImageToVideoModels()
        => typeof(VideoDiffusionModelBase<>).Assembly.GetTypes()
            .Where(t => t.IsClass && !t.IsAbstract && t.IsGenericTypeDefinition && t.GetGenericArguments().Length == 1
                && DerivesFromVideoBase(t))
            .OrderBy(t => t.Name, StringComparer.Ordinal)
            .Select(t => new object[] { t.Name.Split('`')[0] });

    private static bool DerivesFromVideoBase(Type type)
    {
        for (var t = type.BaseType; t is not null; t = t.BaseType)
            if (t.IsGenericType && t.GetGenericTypeDefinition() == typeof(VideoDiffusionModelBase<>)) return true;
        return false;
    }

    [Theory(Timeout = 600000)]
    [MemberData(nameof(ImageToVideoModels))]
    public async System.Threading.Tasks.Task GenerateFromImage_ReturnsRequestedFramesFramesFirst(string modelName)
    {
        await System.Threading.Tasks.Task.Yield();
        var model = Build(modelName, out int frames);
        if (!model.SupportsImageToVideo)
        {
            Assert.Throws<NotSupportedException>(() => model.GenerateFromImage(
                new Tensor<float>(new[] { 1, 3, ImageSize, ImageSize }), numFrames: frames, numInferenceSteps: 1));
            return;
        }

        var video = model.GenerateFromImage(Image(), numFrames: frames, numInferenceSteps: 1, seed: 1);
        Assert.Equal(new[] { 1, frames, 3, ImageSize, ImageSize }, video.Shape.ToArray());
    }

    /// <summary>
    /// A model whose predictor denoises frames separately still conditions every frame on the image, not only the
    /// first: with the seed fixed, a different image changes the last frame too.
    /// </summary>
    [Theory(Timeout = 600000)]
    [InlineData("OpenSoraModel")]
    [InlineData("WanVideoModel")]
    public async System.Threading.Tasks.Task GenerateFromImage_PerFrameModel_ConditionsTheLastFrameOnTheImage(string modelName)
    {
        await System.Threading.Tasks.Task.Yield();
        var model = Build(modelName, out int frames);
        Assert.True(model.SupportsImageToVideo);

        var first = model.GenerateFromImage(Image(), numFrames: frames, numInferenceSteps: 2, seed: 7);
        var other = Image();
        for (int i = 0; i < other.Length; i++) other[i] = -other[i];
        var second = model.GenerateFromImage(other, numFrames: frames, numInferenceSteps: 2, seed: 7);

        int frameSize = 3 * ImageSize * ImageSize;
        double change = 0;
        var a = first.ToArray();
        var b = second.ToArray();
        for (int i = (frames - 1) * frameSize; i < frames * frameSize; i++) change += Math.Abs(a[i] - b[i]);
        Assert.True(change > 1e-3, $"The last frame did not depend on the image (total change {change}).");
    }

    private static Tensor<float> Image()
    {
        var data = new float[3 * ImageSize * ImageSize];
        for (int i = 0; i < data.Length; i++) data[i] = (i % 23) / 11.5f - 1f;
        return new Tensor<float>(data, new[] { 1, 3, ImageSize, ImageSize });
    }

    private static VideoDiffusionModelBase<float> Build(string modelName, out int frames)
    {
        var type = typeof(VideoDiffusionModelBase<>).Assembly.GetTypes()
            .Single(t => t.IsGenericTypeDefinition && t.Name == modelName + "`1")
            .MakeGenericType(typeof(float));
        int latentChannels = Constant(type, "LATENT_CHANNELS") ?? 4;
        int contextDim = Constant(type, "CONTEXT_DIM", "CROSS_ATTENTION_DIM") ?? 1024;
        var ctor = type.GetConstructors().OrderByDescending(c => c.GetParameters().Length).First();
        // 3 frames is none of the latent channel counts (4, 12, 16, 128), so a clip that came back with
        // LatentChannels frames, the symptom of a channels/frames mix-up, fails the assertion. CogVideoX's causal
        // VAE (built here with one time-compressing stage) keeps the first frame and halves the rest, so its clip is
        // 5 frames from 3 latent frames.
        frames = ctor.GetParameters().Any(p => p.ParameterType == typeof(Causal3DVAE<float>)) ? 5 : 3;
        var args = ctor.GetParameters().Select(p => Argument(p, latentChannels, contextDim)).ToArray();
        var model = (VideoDiffusionModelBase<float>)ctor.Invoke(args);
        Assert.Equal(latentChannels, model.LatentChannels); // the small components match the model's latent width
        return model;
    }

    // The model's own constant whose name ends with one of the suffixes (LATENT_CHANNELS, COG_LATENT_CHANNELS, ...).
    private static int? Constant(Type type, params string[] suffixes)
    {
        for (var t = type; t is not null; t = t.BaseType)
        {
            var field = t.GetFields(BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly)
                .FirstOrDefault(f => f.IsLiteral && f.FieldType == typeof(int)
                    && suffixes.Any(suffix => f.Name.EndsWith(suffix, StringComparison.Ordinal)));
            if (field?.GetRawConstantValue() is int value) return value;
        }

        return null;
    }

    private static object? Argument(ParameterInfo p, int latentChannels, int contextDim)
    {
        var t = p.ParameterType;
        if (t == typeof(DiTNoisePredictor<float>))
            return new DiTNoisePredictor<float>(inputChannels: latentChannels, hiddenSize: 64, numLayers: 1, numHeads: 2,
                patchSize: 2, contextDim: contextDim, latentSpatialSize: LatentSize, seed: 42);
        if (t == typeof(VideoUNetPredictor<float>))
            return new VideoUNetPredictor<float>(inputChannels: latentChannels, baseChannels: 32,
                channelMultipliers: new[] { 1, 2 }, numResBlocks: 1, numHeads: 8, contextDim: contextDim,
                inputHeight: LatentSize, inputWidth: LatentSize, numFrames: TypicalUNetFrames, seed: 42);
        if (t == typeof(UNetNoisePredictor<float>))
            return new UNetNoisePredictor<float>(inputChannels: latentChannels, baseChannels: 32,
                channelMultipliers: new[] { 1, 2 }, numResBlocks: 1, attentionResolutions: new[] { 2, 1 }, numHeads: 8, contextDim: contextDim,
                inputHeight: LatentSize, seed: 42);
        if (t == typeof(TemporalVAE<float>))
            return new TemporalVAE<float>(inputChannels: 3, latentChannels: latentChannels, baseChannels: 16,
                channelMultipliers: new[] { 1, 2 }, numTemporalLayers: 1, temporalKernelSize: 3, seed: 42);
        if (t == typeof(Causal3DVAE<float>))
            return new Causal3DVAE<float>(inputChannels: 3, latentChannels: latentChannels,
                blockOutChannels: new[] { 8, 16 }, layersPerBlock: 1, normGroups: 4, temporalCompression: 2, seed: 42);
        if (t == typeof(StandardVAE<float>))
            return new StandardVAE<float>(inputChannels: 3, latentChannels: latentChannels, baseChannels: 16,
                channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: 42);
        if (t == typeof(IConditioningModule<float>))
            return new FixedTextConditioner(contextDim);
        if (p.Name == "seed")
            return 42;
        if (p.HasDefaultValue)
            return p.DefaultValue;
        throw new InvalidOperationException($"No test value for constructor parameter {t.Name} {p.Name}.");
    }

    /// <summary>A text encoder stand-in: one token of a fixed embedding, of the width the predictor attends to.</summary>
    private sealed class FixedTextConditioner : IConditioningModule<float>
    {
        public FixedTextConditioner(int dimension) => EmbeddingDimension = dimension;

        public int EmbeddingDimension { get; }
        public ConditioningType ConditioningType => ConditioningType.Text;
        public bool ProducesPooledOutput => false;
        public int MaxSequenceLength => 1;

        public Tensor<float> Encode(Tensor<float> input) => EncodeText(input);

        public Tensor<float> EncodeText(Tensor<float> tokenIds, Tensor<float>? attentionMask = null)
            => Filled(tokenIds.Shape[0], 0.01f, new[] { tokenIds.Shape[0], 1, EmbeddingDimension });

        public Tensor<float> GetPooledEmbedding(Tensor<float> sequenceEmbeddings)
            => Filled(sequenceEmbeddings.Shape[0], 0.02f, new[] { sequenceEmbeddings.Shape[0], EmbeddingDimension });

        public Tensor<float> GetUnconditionalEmbedding(int batchSize)
            => Filled(batchSize, -0.01f, new[] { batchSize, 1, EmbeddingDimension });

        public Tensor<float> Tokenize(string text) => new(new float[1], new[] { 1, 1 });

        public Tensor<float> TokenizeBatch(string[] texts) => new(new float[texts.Length], new[] { texts.Length, 1 });

        private Tensor<float> Filled(int batch, float step, int[] shape)
        {
            var data = new float[batch * EmbeddingDimension];
            for (int i = 0; i < data.Length; i++) data[i] = (i % 97 + 1) * step;
            return new Tensor<float>(data, shape);
        }
    }
}

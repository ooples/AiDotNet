using System;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Diffusion.Video;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Models;

/// <summary>
/// A generated clip has the number of frames that was asked for. The temporal VAEs read
/// [batch, channels, frames, height, width] while the video models keep [batch, frames, channels, height, width]; handing
/// the VAE frames-first latents made it read the latent channels as frames, so CogVideo always returned 16 frames and
/// Stable Video Diffusion and Open-Sora 4, whatever was requested. CogVideo's VAE also compresses time 4x (CogVideoX's
/// causal 3D VAE), so its 9-frame clip is generated from 3 latent frames.
/// </summary>
[Collection("FoundationScaleSerial")]
public class VideoGenerateFromTextFrameCountTests
{
    // Small same-architecture components; channel counts and context widths keep each model's paper values.
    private static CogVideoModel<float> CogVideo() => new(
        videoUnet: new VideoUNetPredictor<float>(
            inputChannels: 16, baseChannels: 32, contextDim: 4096, numTemporalLayers: 1,
            channelMultipliers: new[] { 1, 2 }, inputHeight: 16, inputWidth: 16,
            numResBlocks: 1, numHeads: 4, attentionResolutions: new[] { 1 }, seed: 42),
        temporalVae: new Causal3DVAE<float>(
            inputChannels: 3, latentChannels: 16, blockOutChannels: new[] { 8, 16, 16 }, layersPerBlock: 1,
            normGroups: 4, temporalCompression: 4, seed: 42),
        conditioner: new FixedTextConditioner(4096),
        seed: 42);

    private static StableVideoDiffusion<float> StableVideo() => new(
        videoUNet: new VideoUNetPredictor<float>(
            inputChannels: 4, baseChannels: 32, channelMultipliers: new[] { 1, 2 },
            numResBlocks: 1, numHeads: 8, contextDim: 1024,
            inputHeight: 16, inputWidth: 16, numFrames: 16, seed: 42),
        temporalVAE: new TemporalVAE<float>(
            inputChannels: 3, latentChannels: 4, baseChannels: 16,
            channelMultipliers: new[] { 1, 2 }, numTemporalLayers: 1,
            temporalKernelSize: 3, latentScaleFactor: 0.18215, seed: 42),
        conditioner: new FixedTextConditioner(1024));

    private static OpenSoraModel<float> OpenSora() => new(
        dit: new DiTNoisePredictor<float>(
            inputChannels: 4, hiddenSize: 64, numLayers: 2, numHeads: 2, patchSize: 2,
            contextDim: 4096, latentSpatialSize: 16, seed: 42),
        temporalVAE: new TemporalVAE<float>(
            inputChannels: 3, latentChannels: 4, baseChannels: 16,
            channelMultipliers: new[] { 1, 2 }, numTemporalLayers: 1, temporalKernelSize: 3,
            causalMode: true, latentScaleFactor: 0.13025, seed: 42),
        conditioner: new FixedTextConditioner(4096),
        seed: 42);

    private static void AssertClip(Tensor<float> video, int frames, int height, int width)
        => Assert.Equal(new[] { 1, frames, 3, height, width }, video.Shape.ToArray());

    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task CogVideo_GenerateFromText_ReturnsRequestedFrames()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = CogVideo();
        // Spatial compression 4 puts the 64x64 clip on the predictor's 16x16 latent; 9 frames are 3 latent frames.
        var vae = Assert.IsAssignableFrom<IVideoVAEModel<float>>(model.TemporalVAE);
        Assert.Equal(3, vae.GetLatentFrameCount(9));
        Assert.Equal(13, vae.GetLatentFrameCount(49)); // the paper's 49-frame clip
        Assert.Equal(49, vae.GetDecodedFrameCount(13));
        var video = model.GenerateFromText("a cat", width: 64, height: 64, numFrames: 9,
            numInferenceSteps: 1, guidanceScale: 1.0, seed: 1);
        AssertClip(video, 9, 64, 64);
    }

    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task CogVideo_FrameCountTheCausalVaeCannotDecode_IsRejected()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = CogVideo();
        var error = Assert.Throws<ArgumentOutOfRangeException>(() => model.GenerateFromText("a cat",
            width: 64, height: 64, numFrames: 5, numInferenceSteps: 1, guidanceScale: 1.0, seed: 1));
        // CogVideoX's VAE decodes 8k or 8k + 1 frames: 5 frames encode to 2 latent frames, which decode to 8.
        Assert.Contains("request 1 or 8", error.Message);
    }

    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task StableVideoDiffusion_GenerateFromText_ReturnsRequestedFrames()
    {
        await System.Threading.Tasks.Task.Yield();
        var video = StableVideo().GenerateFromText("a cat", width: 32, height: 32, numFrames: 3,
            numInferenceSteps: 1, guidanceScale: 1.0, seed: 1);
        AssertClip(video, 3, 32, 32);
    }

    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task StableVideoDiffusion_GenerateFromImage_ReturnsRequestedFramesFramesFirst()
    {
        await System.Threading.Tasks.Task.Yield();
        // The 3D U-Net was built for 16-frame clips; its temporal convolutions and attention run over the frame axis,
        // so shorter and longer clips come from the same weights, as with diffusers' StableVideoDiffusionPipeline.
        var image = new Tensor<float>(new[] { 1, 3, 32, 32 });
        var model = StableVideo();
        foreach (int frames in new[] { 16, 3, 20 })
        {
            var video = model.GenerateFromImage(image, numFrames: frames, numInferenceSteps: 1, seed: 1);
            AssertClip(video, frames, 32, 32);
        }
    }

    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task OpenSora_GenerateFromText_ReturnsRequestedFrames()
    {
        await System.Threading.Tasks.Task.Yield();
        var video = OpenSora().GenerateFromText("a cat", width: 32, height: 32, numFrames: 3,
            numInferenceSteps: 1, guidanceScale: 1.0, seed: 1);
        AssertClip(video, 3, 32, 32);
    }

    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task VideoCrafter_GenerateFromText_ReturnsRequestedFrames()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new VideoCrafterModel<float>(
            videoUNet: new VideoUNetPredictor<float>(
                inputChannels: 4, baseChannels: 32, channelMultipliers: new[] { 1, 2 },
                numResBlocks: 1, numHeads: 8, contextDim: 1024,
                inputHeight: 16, inputWidth: 16, numFrames: 16, seed: 42),
            temporalVAE: new TemporalVAE<float>(
                inputChannels: 3, latentChannels: 4, baseChannels: 16,
                channelMultipliers: new[] { 1, 2 }, numTemporalLayers: 1,
                temporalKernelSize: 3, latentScaleFactor: 0.18215, seed: 42),
            textConditioner: new FixedTextConditioner(1024));
        var video = model.GenerateFromText("a cat", width: 32, height: 32, numFrames: 3,
            numInferenceSteps: 1, guidanceScale: 1.0, seed: 1);
        AssertClip(video, 3, 32, 32);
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

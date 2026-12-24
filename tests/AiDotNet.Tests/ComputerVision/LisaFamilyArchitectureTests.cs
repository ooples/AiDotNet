using System;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Referring;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Helpers;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// LISA (Lai et al., CVPR 2024; dvlab-research/LISA, LISA-7B-v1) and VideoLISA (Bai et al., NeurIPS 2024;
/// showlab/VideoLISA, VideoLISA-3.8B) on the shared <see cref="LisaNetwork{T}"/> (#3064): LLaVA (CLIP ViT-L/14, a
/// projector and a LLaMA-family LLM with LoRA), <c>text_hidden_fcs</c> on the <c>[SEG]</c> state, and SAM ViT-H.
/// </summary>
public class LisaFamilyArchitectureTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int size) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
        inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 2);

    private static T Tiny<T>(T o, int classes) where T : LISAOptions
    {
        o.NumClasses = classes; o.Seed = 5;
        o.ClipImageSize = 28; o.ClipPatchSize = 7; o.ClipHidden = 32; o.ClipLayers = 2; o.ClipHeads = 4; o.ClipIntermediate = 64;
        o.LlmVocabSize = 300; o.LlmHidden = 32; o.LlmLayers = 2; o.LlmHeads = 4; o.LlmIntermediate = 64;
        o.LoraRank = 4; o.LoraAlpha = 8; o.LoraDropout = 0;
        o.SamImageSize = 32; o.SamEncoderDim = 32; o.SamEncoderDepth = 2; o.SamEncoderHeads = 4; o.SamGlobalAttentionBlocks = new[] { 1 };
        o.SamPromptDimension = 32; o.SamDecoderMlpDimension = 64;
        return o;
    }

    internal static LISAOptions TinyLisa(int classes = 2) => Tiny(new LISAOptions(), classes);

    internal static VideoLISAOptions TinyVideoLisa(int classes = 2)
    {
        var o = Tiny(new VideoLISAOptions(), classes);
        o.SparseFrames = 3; o.DenseFrames = 2;
        return o;
    }

    private static Tensor<double> Pattern(params int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = 0.5 + 0.5 * Math.Sin(0.29 * i + 0.1);
        return new Tensor<double>(values, shape);
    }

    [Fact]
    public void PaperConfiguration_MatchesTheReleasedLISA7B()
    {
        var c = LISA<double>.Configuration(new LISAOptions());
        // openai/clip-vit-large-patch14's vision tower (loaded separately; not in LISA's checkpoint).
        Assert.Equal(303_179_776L, PixelLMNetwork<double>.ClipParameterCount(c.Clip));
        Assert.Equal(4_198_400L, LisaNetwork<double>.ProjectorParameterCount(c));                // linear mm_projector
        Assert.Equal(6_738_448_384L, PixelLMNetwork<double>.LlmParameterCount(c.Llm));           // LLaMA-7B, 32,004 tokens
        Assert.Equal(17_830_144L, LisaNetwork<double>.TextFcParameterCount(c));                  // text_hidden_fcs
        Assert.Equal(641_090_608L, LisaNetwork<double>.SamParameterCount(c.Sam));               // SAM ViT-H (sam_vit_h_4b8939)
        Assert.Equal(32L * 2 * (4096 * 8 + 8 * 4096), LisaNetwork<double>.LoraParameterCount(c.Llm));
        // xinlai/LISA-7B-v1's pytorch_model.bin.index.json: total_size 16,120,985,792 bytes = (LLaMA + projector) in bf16
        // + (SAM + text_hidden_fcs) in fp32 + the rotary inv_freq (32 x 64) and SAM's Fourier matrix (2 x 128) fp32 buffers.
        long checkpoint = LisaNetwork<double>.ParameterCount(c) - PixelLMNetwork<double>.ClipParameterCount(c.Clip) - LisaNetwork<double>.LoraParameterCount(c.Llm);
        Assert.Equal(7_401_567_536L, checkpoint);
        Assert.Equal(16_120_985_792L, (6_738_448_384L + 4_198_400L) * 2 + (641_090_608L + 17_830_144L) * 4 + (32L * 64 + 256) * 4);
    }

    [Fact]
    public void PaperConfiguration_MatchesTheReleasedVideoLISA3_8B()
    {
        var c = VideoLISA<double>.Configuration(new VideoLISAOptions());
        Assert.Equal(303_507_456L, PixelLMNetwork<double>.ClipParameterCount(c.Clip));           // clip-vit-large-patch14-336
        Assert.Equal(12_589_056L, LisaNetwork<double>.ProjectorParameterCount(c));               // mlp2x_gelu
        Assert.Equal(3_820_925_952L, PixelLMNetwork<double>.LlmParameterCount(c.Llm));          // Phi-3-mini, 32,039 tokens
        Assert.Equal(10_226_944L, LisaNetwork<double>.TextFcParameterCount(c));
        Assert.Equal(641_090_608L, LisaNetwork<double>.SamParameterCount(c.Sam));
        Assert.Equal(32L * (3072 * 8 + 8 * 9216), LisaNetwork<double>.LoraParameterCount(c.Llm)); // r 8 on the fused qkv_proj
        // ZechenBai/VideoLISA-3.8B's safetensors: BF16 3,833,515,008 (Phi-3 + projector) and F32 651,317,808 (SAM +
        // text_hidden_fcs + SAM's 256-value Fourier matrix); the CLIP tower is loaded separately.
        Assert.Equal(3_833_515_008L, PixelLMNetwork<double>.LlmParameterCount(c.Llm) + LisaNetwork<double>.ProjectorParameterCount(c));
        Assert.Equal(651_317_808L - 256, LisaNetwork<double>.SamParameterCount(c.Sam) + LisaNetwork<double>.TextFcParameterCount(c));
        Assert.Equal(new[] { 5, 17, 29, 42 }, LisaNetwork<double>.DenseIndices(50, 4));
    }

    [Fact]
    public void FrameSampling_FollowsTheOfficialIndices()
    {
        Assert.Equal(new[] { 0, 0, 1, 1, 2 }, LisaNetwork<double>.SparseIndices(3, 5));
        Assert.Equal(new[] { 0, 3, 6, 9 }, LisaNetwork<double>.SparseIndices(11, 4));
        Assert.Equal(Enumerable.Repeat(0, 50).ToArray(), LisaNetwork<double>.SparseIndices(1, 50));
    }

    [Fact]
    public void TinyConfigurations_ParameterCountFollowsTheFormula()
    {
        using var lisa = new LISA<double>(Architecture(32), new DeterministicTextEncoder<double>(), options: TinyLisa());
        Assert.Equal(LisaNetwork<double>.ParameterCount(LISA<double>.Configuration(TinyLisa())), (long)lisa.ParameterCount);
        using var video = new VideoLISA<double>(Architecture(32), new DeterministicTextEncoder<double>(), options: TinyVideoLisa());
        Assert.Equal(LisaNetwork<double>.ParameterCount(VideoLISA<double>.Configuration(TinyVideoLisa())), (long)video.ParameterCount);
    }

    [Fact]
    public void LISA_ReturnsOneMaskPerClassName_AtTheInputResolution()
    {
        using var model = new LISA<double>(Architecture(40), new DeterministicTextEncoder<double>(), options: TinyLisa());
        var output = model.Predict(Pattern(1, 3, 40, 36));
        Assert.Equal(new[] { 1, 2, 40, 36 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));

        var a = model.SegmentFromExpression(Pattern(3, 40, 36), "the red car");
        Assert.Equal(new[] { 1, 40, 36 }, a.Masks.Shape.ToArray());
    }

    [Fact]
    public void VideoLISA_SegmentsEveryFrameWithOneToken()
    {
        using var model = new VideoLISA<double>(Architecture(32), new DeterministicTextEncoder<double>(), options: TinyVideoLisa());
        var output = model.Predict(Pattern(2, 3, 32, 32));
        Assert.Equal(new[] { 2, 2, 32, 32 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));

        var frames = model.SegmentVideoFromExpression(Pattern(4, 3, 32, 32), "the dog that jumps");
        Assert.Equal(4, frames.Count);
        Assert.All(frames, f => Assert.Equal(new[] { 1, 32, 32 }, f.Masks.Shape.ToArray()));
        Assert.Equal(new[] { 0, 1, 2, 3 }, frames.Select(f => f.FrameIndex).ToArray());
    }

    [Fact]
    public void LISA_Train_UpdatesTheTrainableModules_AndLeavesTheFrozenTowersAlone()
    {
        using var model = new LISA<double>(Architecture(32), new DeterministicTextEncoder<double>(), options: TinyLisa());
        AssertTrains(model, model.Network);
    }

    [Fact]
    public void VideoLISA_Train_UpdatesTheTrainableModules_AndLeavesTheFrozenTowersAlone()
    {
        using var model = new VideoLISA<double>(Architecture(32), new DeterministicTextEncoder<double>(), options: TinyVideoLisa());
        AssertTrains(model, model.Network);
    }

    private static void AssertTrains(NeuralNetworkBase<double> model, LisaNetwork<double> network)
    {
        var image = Pattern(1, 3, 32, 32);
        var target = new Tensor<double>(new[] { 1, 2, 32, 32 });
        for (int i = 0; i < target.Length; i++) target[i] = (i / 32) % 32 < 16 ? 1 : 0;
        var before = model.Predict(image).ToArray();
        var clip = network.Clip.PatchEmbedding.GetParameters().ToArray();
        var samEncoder = network.SamLayers[0].GetParameters().ToArray();
        var decoder = network.Sam.IouToken.GetParameters().ToArray();
        model.Train(image, target);
        var after = model.Predict(image).ToArray();
        Assert.All(after, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.NotEqual(before, after);
        Assert.Equal(clip, network.Clip.PatchEmbedding.GetParameters().ToArray());
        Assert.Equal(samEncoder, network.SamLayers[0].GetParameters().ToArray());
        Assert.NotEqual(decoder, network.Sam.IouToken.GetParameters().ToArray());
    }

    [Fact]
    public void LISA_ResizedImages_TrainCompiled_AsUncompiled()
        => TrainsCompiledAsUncompiled(() => new LISA<double>(Architecture(32), new DeterministicTextEncoder<double>(), options: TinyLisa()));

    [Fact]
    public void VideoLISA_ResizedImages_TrainCompiled_AsUncompiled()
        => TrainsCompiledAsUncompiled(() => new VideoLISA<double>(Architecture(32), new DeterministicTextEncoder<double>(), options: TinyVideoLisa()));

    // CLIP's images are resized on the host. A plan must take each step's own pixels, not keep the first image's.
    private static void TrainsCompiledAsUncompiled(Func<NeuralNetworkBase<double>> create)
    {
        var first = Pattern(1, 3, 32, 32);
        var second = new Tensor<double>(first.ToArray().Select(v => 1 - v).ToArray(), first.Shape.ToArray());
        var target = new Tensor<double>(new[] { 1, 2, 32, 32 });
        for (int i = 0; i < target.Length; i++) target[i] = (i / 32) % 32 < 16 ? 1 : 0;

        double[] Trained(bool compiled)
        {
            var previous = TensorCodecOptions.Current;
            if (!compiled) TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = false });
            try
            {
                using var model = create();
                foreach (var image in new[] { first, second, first, second }) model.Train(image, target);
                if (compiled)
                    Assert.True(model.CustomFusedStepCount == 4 && model.CustomEagerStepCount == 0,
                        $"{model.CustomFusedStepCount} of 4 steps ran compiled ({model.LastObjectiveMissReason ?? model.LastFusedGateMissReason}).");
                return model.GetParameters().ToArray();
            }
            finally
            {
                TensorCodecOptions.SetCurrent(previous);
            }
        }

        var expected = Trained(compiled: false);
        var actual = Trained(compiled: true);
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i] - expected[i], -1e-8, 1e-8);
    }
}

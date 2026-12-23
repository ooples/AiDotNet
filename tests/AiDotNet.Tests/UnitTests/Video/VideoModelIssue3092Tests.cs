using System.Linq;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.ActionRecognition;
using AiDotNet.Video.Depth;
using AiDotNet.Video.FrameInterpolation;
using AiDotNet.Video.Options;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Video;

/// <summary>Issue #3092: the repros from the issue, each with its expected outcome.</summary>
public class VideoModelIssue3092Tests
{
    [Theory]
    [InlineData(16)]
    [InlineData(14)]
    [InlineData(8)]
    [InlineData(4)]
    public void DepthAnythingV2_DepthMapIsTheInputSize_ForAnyPatchSize(int patch)
    {
        // DINOv2's patch 14 needs a multiple of 14; the issue's 32 x 32 image for the others.
        int size = patch == 14 ? 56 : 32;
        var arch = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
            inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 1);
        var model = new DepthAnythingV2<double>(arch,
            options: new DepthAnythingV2Options { NumFeatures = 16, NumEncoderBlocks = 1, PatchSize = patch });
        var depth = model.EstimateDepth(new Tensor<double>(new[] { 3, size, size }));
        Assert.Equal(new[] { 1, size, size }, depth.Shape.ToArray());
    }

    [Fact]
    public void DepthAnythingV2_CustomDecoderEndingInAnUpsampling_KeepsItsOutputSize()
    {
        // The default decoder with its output convolution and last upsampling exchanged: at PatchSize 16 and 32 x 32 it
        // ends at 16 x 16 and its last layer doubles that to 32 x 32. The map used to be resized to 32 x 32 before
        // that last layer, which then returned 64 x 64.
        var layers = AiDotNet.Helpers.LayerHelper<double>.CreateDefaultDepthAnythingV2Layers(3, 32, 32, 16, 1, 16).ToList();
        int head = layers.Count - 1;
        Assert.IsType<AiDotNet.NeuralNetworks.Layers.UpsamplingLayer<double>>(layers[head - 1]);
        (layers[head - 1], layers[head]) = (layers[head], layers[head - 1]);
        var arch = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 1, layers: layers);
        var model = new DepthAnythingV2<double>(arch,
            options: new DepthAnythingV2Options { NumFeatures = 16, NumEncoderBlocks = 1, PatchSize = 16 });
        var depth = model.EstimateDepth(new Tensor<double>(new[] { 3, 32, 32 }));
        Assert.Equal(new[] { 1, 32, 32 }, depth.Shape.ToArray());
    }

    private static SlowFast<double> MakeSlowFast() => new(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputHeight: 16, inputWidth: 16, inputDepth: 3, outputSize: 3),
        new SlowFastOptions { SlowFrames = 2, SlowChannels = 2, FastChannels = 1, Alpha = 2, NumClasses = 3 });

    [Fact]
    public void SlowFast_ClassifyThenParameterCount()
    {
        var model = MakeSlowFast();
        var clip = new Tensor<double>(new[] { 1, 4, 3, 16, 16 });
        var before = model.Classify(clip).ToArray();
        Assert.True(model.ParameterCount > 0);
        Assert.Equal(before, model.Classify(clip).ToArray());
    }

    [Fact]
    public void SlowFast_ParameterCountThenClassify()
    {
        var model = MakeSlowFast();
        long count = model.ParameterCount;
        var output = model.Classify(new Tensor<double>(new[] { 1, 4, 3, 16, 16 }));
        Assert.Equal(3, output.Length);
        Assert.Equal(count, model.ParameterCount);
    }

    [Fact]
    public void SlowFast_RejectedClipThenParameterCount_StillSizesTheLayers()
    {
        // A four-channel clip for a three-channel model is refused before any layer runs. It used to mark the layers
        // as sized anyway, so ParameterCount skipped its probe and reported the unsized layout.
        long expected = MakeSlowFast().ParameterCount;
        var model = MakeSlowFast();
        Assert.ThrowsAny<Exception>(() => model.Classify(new Tensor<double>(new[] { 1, 4, 4, 16, 16 })));
        Assert.Equal(expected, model.ParameterCount);
        Assert.Equal(3, model.Classify(new Tensor<double>(new[] { 1, 4, 3, 16, 16 })).Length);
    }

    [Fact]
    public void FILM_EveryLayerRunsInInterpolate()
    {
        var film = new FILM<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.Regression, inputHeight: 8, inputWidth: 8, inputDepth: 3, outputSize: 3),
            new FILMOptions { NumFeatures = 4, NumScales = 2 });
        var frame = new Tensor<double>(new[] { 1, 3, 8, 8 });
        film.Interpolate(frame, frame, 0.5);
        var dead = film.Layers.Select((l, i) => (l, i)).Where(p => p.l.ParameterCount == 0).Select(p => p.i).ToList();
        Assert.Empty(dead);
    }
    [Fact]
    public void DepthAnythingV2_EncoderTokens_DependOnPatchPosition()
    {
        // ViT / DINOv2 add a learned position embedding to the patch tokens (Dosovitskiy et al. 2021, Sec. 3.1), so a
        // page made of four identical 16 x 16 patches must give four different tokens. Without it the encoder is
        // permutation-equivariant and the four tokens were identical (largest difference 0).
        var model = new DepthAnythingV2<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
                NeuralNetworkTaskType.Regression, inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 1),
            options: new DepthAnythingV2Options { NumFeatures = 16, NumEncoderBlocks = 1, PatchSize = 16 });
        var image = new Tensor<double>(new[] { 1, 3, 32, 32 });
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < 32; y++)
                for (int x = 0; x < 32; x++)
                    image[0, c, y, x] = 0.5 + 0.4 * System.Math.Sin(0.37 * ((c * 16 + y % 16) * 16 + x % 16) + 0.2);
        model.EstimateDepth(new Tensor<double>(new[] { 3, 32, 32 }, image.ToVector()));

        // Patch embedding, then the encoder up to (not including) its final LayerNorm.
        var layerTypes = model.Layers.Select(l => l.GetType().Name).ToArray();
        Tensor<double> t = image;
        int last = System.Array.FindIndex(layerTypes, n => n.StartsWith("TransformerEncoderLayer", System.StringComparison.Ordinal));
        for (int i = 0; i <= last; i++) t = model.Layers[i].Forward(t);
        Assert.Equal(new[] { 1, 4, 16 }, t.Shape.ToArray());
        double spread = 0;
        for (int token = 1; token < 4; token++)
            for (int d = 0; d < 16; d++)
                spread = System.Math.Max(spread, System.Math.Abs(t[0, token, d] - t[0, 0, d]));
        Assert.True(spread > 1e-6, $"Identical patches at different places gave tokens that differ by {spread}.");
    }

    [Fact]
    public void TimeSformerBlock_HasTheOfficialTemporalFc()
    {
        // facebookresearch/TimeSformer vit.py Block (divided_space_time, qkv_bias=False, mlp_ratio 4), dim 8, 2 heads:
        // norm1 16 + attn (qkv 192 + proj 72) + temporal_norm1 16 + temporal_attn 264 + temporal_fc 72 + norm2 16
        // + mlp (fc1 288 + fc2 264) = 1200 parameters (sum(p.numel() for p in Block(8, 2, 4.0).parameters())).
        using var block = new AiDotNet.NeuralNetworks.Layers.TimeSformerBlockLayer<double>(8, 2, 32, 4);
        var x = new Tensor<double>(new[] { 1, 17, 8 });
        for (int i = 0; i < x.Length; i++) x.SetFlat(i, System.Math.Sin(0.3 * i + 0.1));
        block.SetTrainingMode(false);
        block.Forward(x);
        Assert.Equal(1200L, block.ParameterCount);

        // temporal_fc sits on the temporal residual branch: res_temporal = temporal_fc(temporal_attn(norm(x))).
        // Its weights are the 72 parameters after temporal_norm1 (16) and temporal_attn (264), so changing them must
        // change the output.
        var p = block.GetParameters();
        for (int i = 0; i < p.Length; i++) p[i] = 0.1 * System.Math.Sin(0.7 * i + 0.3);
        block.SetParameters(p);
        var before = block.Forward(x).ToArray();
        var q = block.GetParameters();
        for (int i = 280; i < 352; i++) q[i] += 0.05;
        block.SetParameters(q);
        var after = block.Forward(x).ToArray();
        Assert.True(before.Zip(after, (a, b) => System.Math.Abs(a - b)).Max() > 1e-6);
    }
}

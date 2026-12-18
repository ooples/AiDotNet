using System.Reflection;
using AiDotNet.ActivationFunctions;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion;

/// <summary>
/// Issue #3102: the U-ViT long skips (baofff/U-ViT libs/uvit.py) and the video U-Net attention, time MLP and output
/// norm (diffusers UNet3DConditionModel / UNetSpatioTemporalConditionModel).
/// </summary>
public class NoisePredictorWiringIssue3102Tests
{
    private const double G = 0.7548776662466927;
    private const BindingFlags Private = BindingFlags.NonPublic | BindingFlags.Instance;

    private static Tensor<double> Sine(int[] shape, double amp, double phase)
    {
        var t = new Tensor<double>(shape);
        var span = t.AsWritableSpan();
        for (int k = 0; k < span.Length; k++) span[k] = amp * Math.Sin(phase + G * k);
        return t;
    }

    private static object Field(object owner, string name)
    {
        for (var type = owner.GetType(); type is not null; type = type.BaseType)
        {
            var field = type.GetField(name, Private);
            if (field is not null) return field.GetValue(owner) ?? throw new InvalidOperationException($"{name} is null");
        }

        throw new InvalidOperationException($"{name} not found");
    }

    private static double MaxAbsDiff(Tensor<double> a, Tensor<double> b)
    {
        var x = a.ToArray();
        var y = b.ToArray();
        Assert.Equal(x.Length, y.Length);
        double max = 0;
        for (int i = 0; i < x.Length; i++) max = Math.Max(max, Math.Abs(x[i] - y[i]));
        return max;
    }

    [Fact]
    public void UViT_LongSkipsCarryEachEncoderBlocksOutput()
    {
        // uvit.py: for blk in in_blocks: x = blk(x); skips.append(x). Every skip projection here reads only its skip
        // half (identity on the skip, zero on the running tokens), so the prediction is a function of the skips
        // alone. When a skip carries an encoder block's output, changing that block changes the prediction; when
        // the skips carried the block inputs (the bug), the first encoder block's weights could not reach the output.
        var p = new UViTNoisePredictor<double>(inputChannels: 4, hiddenSize: 32, numLayers: 4, numHeads: 2,
            patchSize: 2, contextDim: 16, latentSpatialSize: 8, seed: 1);
        var x = Sine(new[] { 1, 4, 8, 8 }, 1.0, 0.3);
        _ = p.PredictNoise(x, 500);

        foreach (var projection in (List<DenseLayer<double>>)Field(p, "_skipProjections"))
        {
            var w = (Tensor<double>)Field(projection, "_weights");   // [2 * hidden, hidden], input-major
            var b = (Tensor<double>)Field(projection, "_biases");
            for (int i = 0; i < 64; i++)
                for (int j = 0; j < 32; j++)
                    w[i, j] = i >= 32 && i - 32 == j ? 1.0 : 0.0;
            for (int j = 0; j < 32; j++) b[j] = 0.0;
        }

        var before = p.PredictNoise(x, 500);

        var encoder = (List<UViTNoisePredictor<double>.UViTBlock>)Field(p, "_encoderBlocks");
        var mlpOut = encoder[0].MLP2 ?? throw new InvalidOperationException("MLP2 is null");
        var bias = (Tensor<double>)Field(mlpOut, "_biases");
        for (int j = 0; j < 32; j++) bias[j] += 0.5 * Math.Sin(1.0 + G * j);

        var after = p.PredictNoise(x, 500);

        Assert.True(MaxAbsDiff(before, after) > 1e-3,
            "the first encoder block's output does not reach the prediction through its long skip");
    }

    private static VideoUNetPredictor<double> SmallVideoUNet() =>
        new(inputChannels: 4, baseChannels: 32, channelMultipliers: new[] { 1, 2 }, numResBlocks: 1,
            attentionResolutions: new[] { 0, 1 }, numTemporalLayers: 1, contextDim: 16, numHeads: 2,
            supportsImageConditioning: false, inputHeight: 8, inputWidth: 8, numFrames: 2, clipTokenLength: 3, seed: 1);

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void VideoUNet_PredictionDependsOnTheNoisyInput(bool conditioned)
    {
        // diffusers' video blocks compute x + attn(norm(x)); with the attention output replacing x, two different
        // noisy clips gave the same prediction to 5e-16.
        var u = SmallVideoUNet();
        var context = conditioned ? Sine(new[] { 1, 3, 16 }, 1.0, 2.0) : null;
        var a = u.PredictNoise(Sine(new[] { 1, 4, 2, 8, 8 }, 1.0, 0.1), 500, context);
        var b = u.PredictNoise(Sine(new[] { 1, 4, 2, 8, 8 }, 1.0, 1.7), 500, context);

        Assert.True(MaxAbsDiff(a, b) > 1e-3, "the prediction ignores the noisy input");
    }

    [Fact]
    public void VideoUNet_TimeMlpIsLinearSiluLinear_AndTheOutputIsNormalizedFirst()
    {
        var u = SmallVideoUNet();

        var second = (DenseLayer<double>)Field(u, "_timeEmbedMlp2");
        Assert.IsType<IdentityActivation<double>>(second.ScalarActivation);
        var first = (DenseLayer<double>)Field(u, "_timeEmbedMlp1");
        Assert.IsType<SiLUActivation<double>>(first.ScalarActivation);

        // conv_norm_out + SiLU before conv_out in the Generic profile too.
        Assert.IsType<GroupNormalizationLayer<double>>(Field(u, "_outputNorm"));
    }
}

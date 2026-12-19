using System;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Diffusion;

/// <summary>
/// Issue #3047: the U-Net noise predictor's time MLP, output head and attention placement follow LDM / diffusers.
/// Expected values come from diffusers 0.43 (TimestepEmbedding with act_fn="silu") and torch (GroupNorm + SiLU) in
/// float64, with inputs w(k, a) = a·sin(0.7548776662466927k + 0.3).
/// </summary>
public class UNetNoisePredictorIssue3047Tests
{
    private const BindingFlags Private = BindingFlags.NonPublic | BindingFlags.Instance;

    private static double W(int k, double a) => a * Math.Sin(0.7548776662466927 * k + 0.3);

    private static double[] Series(int count, int offset, double scale)
    {
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = W(offset + i, scale);
        return values;
    }

    private static object Field(object owner, string name) =>
        owner.GetType().GetField(name, Private)?.GetValue(owner) ?? throw new InvalidOperationException(name);

    private static Tensor<double> Call(object owner, string method, Tensor<double> input) =>
        owner.GetType().GetMethod(method, Private)?.Invoke(owner, new object[] { input }) as Tensor<double>
        ?? throw new InvalidOperationException(method);

    private static UNetNoisePredictor<double> Tiny(int[] multipliers, int[] attention) =>
        new(inputChannels: 2, outputChannels: 2, baseChannels: 8, channelMultipliers: multipliers, numResBlocks: 1,
            attentionResolutions: attention, contextDim: 0, numHeads: 2, inputHeight: 8, seed: 3);

    [Fact(Timeout = 60000)]
    public async Task TimeMlp_IsLinearSiLULinear_AsDiffusersTimestepEmbedding()
    {
        await Task.Yield();
        var unet = Tiny(new[] { 1, 2 }, new[] { 2 });
        const int b = 8;  // sinusoid width = baseChannels (diffusers' Timesteps(block_out_channels[0]))
        const int d = 32; // time embedding = 4 · baseChannels
        var mlp1 = (ILayer<double>)Field(unet, "_timeEmbedMlp1");
        var mlp2 = (ILayer<double>)Field(unet, "_timeEmbedMlp2");
        mlp1.SetParameters(new Vector<double>(Series(b * d, 0, 0.3).Concat(Series(d, 2000, 0.3)).ToArray()));
        mlp2.SetParameters(new Vector<double>(Series(d * d, 3000, 0.3).Concat(Series(d, 5000, 0.3)).ToArray()));

        var embedded = Call(unet, "ProjectTimeEmbedding", new Tensor<double>(new[] { 1, b }, new Vector<double>(Series(b, 7000, 1.0))));

        // diffusers TimestepEmbedding(8, 32, act_fn="silu"): linear_2(silu(linear_1(e))). Half its outputs are
        // negative; a ReLU after the second projection would have zeroed them.
        double[] expected = { -0.5267631534908925, -0.3047806391935923, 0.08278592201672162, 0.4253757811924447, 0.5368635484011107, 0.35667911746888825 };
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], embedded[0, i], 10);
        Assert.Equal(16, embedded.ToArray().Count(v => v < 0));
    }

    [Fact(Timeout = 60000)]
    public async Task OutputHead_AppliesGroupNormAndSiLU_BeforeTheOutputConv()
    {
        await Task.Yield();
        var unet = Tiny(new[] { 1, 2 }, new[] { 2 });
        var x = new double[8 * 4];
        for (int c = 0; c < 8; c++)
            for (int p = 0; p < 4; p++)
                x[c * 4 + p] = W(9000 + c * 4 + p, 2.0) + 0.25 * c;

        var y = Call(unet, "ApplyOutputNorm", new Tensor<double>(new[] { 1, 8, 2, 2 }, new Vector<double>(x)));

        // torch: silu(GroupNorm(8, 8, eps=1e-5)(x)), diffusers' conv_norm_out + conv_act (8 channels give 8 groups).
        double[] expected = { 1.0556145687708696, 0.3177053489785207, -0.2029541965059868, -0.2784596472898712, -0.27845199667251846, -0.20203802582108682, 0.32066642105065596, 1.0517571945429156 };
        var actual = y.ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 6);
    }

    [Fact(Timeout = 60000)]
    public async Task AttentionResolutions_AreDownsamplingFactors()
    {
        await Task.Yield();
        // LDM: level l (feature maps 2^l smaller) attends when 2^l is listed. Factors 4 and 1 of a four-level U-Net
        // with multipliers 1, 2, 4, 8 are the levels of width 8·4 = 32 and 8·1 = 8.
        var unet = Tiny(new[] { 1, 2, 4, 8 }, new[] { 4, 1 });
        var encoder = (System.Collections.Generic.List<UNetNoisePredictor<double>.UNetBlock>)Field(unet, "_encoderBlocks");
        var attended = encoder.Where(b => b.AttentionBlock is not null).Select(b => b.AttentionChannels).OrderBy(c => c).ToArray();
        Assert.Equal(new[] { 8, 32 }, attended);

        // 3 is not a downsampling factor, and 16 is deeper than a four-level U-Net reaches (its factors are 1..8).
        Assert.Throws<ArgumentOutOfRangeException>(() => Tiny(new[] { 1, 2, 4, 8 }, new[] { 3 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => Tiny(new[] { 1, 2, 4, 8 }, new[] { 16 }));
    }
}

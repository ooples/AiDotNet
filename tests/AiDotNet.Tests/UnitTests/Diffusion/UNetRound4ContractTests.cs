using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion;

/// <summary>
/// Contracts of the round-4 U-Net and VAE changes (#3117 review): sinusoid widths, the upsampler's unbatched layout,
/// the skip policy of caller-supplied decoders, and the VAE's copy of its multipliers.
/// </summary>
public class UNetRound4ContractTests
{
    private static UNetNoisePredictor<double> Unet(int baseChannels) =>
        new(inputChannels: 2, outputChannels: 2, baseChannels: baseChannels, channelMultipliers: new[] { 1 },
            numResBlocks: 1, attentionResolutions: Array.Empty<int>(), contextDim: 0, numHeads: 1, inputHeight: 8, seed: 3);

    [Theory(Timeout = 60000)]
    [InlineData(9)]
    [InlineData(8)]
    [InlineData(3)]
    [InlineData(2)]
    public async Task TimestepEmbedding_ScalarAndTensorOverloadsAgree_ForAnyWidth(int baseChannels)
    {
        await Task.Yield();
        var unet = Unet(baseChannels);
        var scalar = unet.GetTimestepEmbedding(37);
        var batched = unet.GetTimestepEmbedding(new Tensor<double>(new[] { 2 }, new Vector<double>(new[] { 37.0, 5.0 })));

        Assert.Equal(new[] { 1, baseChannels }, scalar.Shape.ToArray());
        Assert.Equal(new[] { 2, baseChannels }, batched.Shape.ToArray());
        for (int i = 0; i < baseChannels; i++)
        {
            Assert.False(double.IsNaN(scalar[0, i]) || double.IsInfinity(scalar[0, i]));
            Assert.Equal(scalar[0, i], batched[0, i], 10);
        }
        if (baseChannels % 2 == 1)
        {
            Assert.Equal(0.0, scalar[0, baseChannels - 1]);
            Assert.Equal(0.0, batched[1, baseChannels - 1]);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Upsampler_RunsTheUnbatchedLayoutItDeclares()
    {
        await Task.Yield();
        var layer = new UNetUpsample2DLayer<double>(2);
        var input = new Tensor<double>(new[] { 2, 3, 3 });
        for (int i = 0; i < input.Length; i++) input[i] = Math.Sin(i + 0.5);

        var unbatched = layer.Forward(input);
        var batched = layer.Forward(new Tensor<double>(new[] { 1, 2, 3, 3 }, new Vector<double>(input.ToArray())));

        Assert.Equal(new[] { 2, 6, 6 }, unbatched.Shape.ToArray());
        Assert.Equal(batched.ToArray(), unbatched.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task CustomDecoder_KeepsItsResidualBlockSkips_AndFullResolution()
    {
        await Task.Yield();
        const int b = 8, timeDim = 4 * b;
        var encoder = new List<UNetNoisePredictor<double>.UNetBlock>
        {
            new() { ResBlock = new DiffusionResBlock<double>(b, b, 8, timeDim, numGroups: 4), AttentionChannels = b },
            new()
            {
                Downsample = ConvolutionalLayer<double>.WithInputDepth(b, b, kernelSize: 3, stride: 2, padding: 1,
                    activationFunction: new IdentityActivation<double>()),
            },
            new() { ResBlock = new DiffusionResBlock<double>(b, 2 * b, 4, timeDim, numGroups: 4), AttentionChannels = 2 * b },
        };
        var middle = new List<UNetNoisePredictor<double>.UNetBlock>
        {
            new() { ResBlock = new DiffusionResBlock<double>(2 * b, 2 * b, 4, timeDim, numGroups: 4), AttentionChannels = 2 * b },
        };
        // Written for one skip per encoder residual block: 2b (deep) then b (full resolution).
        var decoder = new List<UNetNoisePredictor<double>.UNetBlock>
        {
            new() { ResBlock = new DiffusionResBlock<double>(4 * b, 2 * b, 4, timeDim, numGroups: 4), AttentionChannels = 2 * b },
            new() { Upsample = new UNetUpsample2DLayer<double>(2 * b) },
            new() { ResBlock = new DiffusionResBlock<double>(3 * b, b, 8, timeDim, numGroups: 4), AttentionChannels = b },
        };
        var unet = new UNetNoisePredictor<double>(inputChannels: 2, outputChannels: 2, baseChannels: b,
            channelMultipliers: new[] { 1, 2 }, numResBlocks: 1, attentionResolutions: Array.Empty<int>(), contextDim: 0,
            numHeads: 1, inputHeight: 8, encoderBlocks: encoder, middleBlocks: middle, decoderBlocks: decoder, seed: 3);

        var noisy = new Tensor<double>(new[] { 1, 2, 8, 8 });
        for (int i = 0; i < noisy.Length; i++) noisy[i] = Math.Cos(0.3 * i);
        var prediction = unet.PredictNoise(noisy, 10);

        Assert.Equal(new[] { 1, 2, 8, 8 }, prediction.Shape.ToArray());
    }

    [Fact(Timeout = 60000)]
    public async Task Vae_CopiesItsChannelMultipliers()
    {
        await Task.Yield();
        var multipliers = new[] { 1, 2 };
        var vae = new StandardVAE<double>(inputChannels: 3, latentChannels: 4, baseChannels: 8,
            channelMultipliers: multipliers, numResBlocksPerLevel: 1, seed: 1);
        multipliers[1] = 7;

        var field = typeof(StandardVAE<double>).GetField("_channelMultipliers", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new InvalidOperationException("_channelMultipliers");
        Assert.Equal(new[] { 1, 2 }, (int[])field.GetValue(vae)!);
    }
}

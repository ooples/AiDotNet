using System.Linq;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.NeuralNetworks;

/// <summary>
/// The InternImage encoder's normalization layout (Wang et al. 2023, official StemLayer, DownsampleLayer and
/// InternImageLayer): conv-LN-GELU-conv-LN stem, conv-LN downsamples, and a LayerNorm closing every stage. Without the
/// stage norms the residual stream grew through the 30 Tiny blocks and one optimizer step at the paper's rate raised
/// the loss.
/// </summary>
public class InternImageArchitectureTests
{
    private static ILayer<double>[] Encoder()
        => LayerHelper<double>.CreateInternImageEncoderLayers(3, 32, 32, [16, 32, 48, 64], [1, 1, 2, 1], 0.0).ToArray();

    private static bool IsChannelNorm(ILayer<double>[] layers, int start)
        => start + 2 < layers.Length
           && layers[start] is TransposeLayer<double>
           && layers[start + 1] is LayerNormalizationLayer<double>
           && layers[start + 2] is TransposeLayer<double>;

    [Fact]
    public void Stem_IsConvNormGeluConvNorm_WithNoActivationAfterTheSecondNorm()
    {
        var layers = Encoder();

        Assert.IsType<ConvolutionalLayer<double>>(layers[0]);
        Assert.True(IsChannelNorm(layers, 1));
        Assert.IsType<ActivationLayer<double>>(layers[4]);
        Assert.IsType<ConvolutionalLayer<double>>(layers[5]);
        Assert.True(IsChannelNorm(layers, 6));
        Assert.IsType<InternImageBlockLayer<double>>(layers[9]);
    }

    [Fact]
    public void EveryStage_EndsInALayerNorm_AndEveryDownsampleIsNormalized()
    {
        var layers = Encoder();
        int stageEnds = 0;
        for (int i = 0; i < layers.Length; i++)
        {
            if (layers[i] is not InternImageBlockLayer<double>) continue;
            if (i + 1 < layers.Length && layers[i + 1] is InternImageBlockLayer<double>) continue;

            Assert.True(IsChannelNorm(layers, i + 1), $"stage ending at layer {i} is not closed by a LayerNorm");
            stageEnds++;
            int downsample = i + 4;
            if (downsample < layers.Length)
            {
                Assert.IsType<ConvolutionalLayer<double>>(layers[downsample]);
                Assert.True(IsChannelNorm(layers, downsample + 1), $"downsample at layer {downsample} is not normalized");
            }
        }

        Assert.Equal(4, stageEnds);
        Assert.IsType<TransposeLayer<double>>(layers[^1]);
    }
}

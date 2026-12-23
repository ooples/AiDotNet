#nullable disable
using System;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.VisionLanguage.Unified;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.VisionLanguage;

/// <summary>
/// The documented prompt-conditioned calls of the vision-language models run in native mode: the prompt is embedded
/// through the learned prompt embedding and joined to the visual tokens on the sequence axis, and the decoder receives
/// a [tokens, DecoderDim] sequence. Before, the raw token ids were concatenated on the last axis (a rank mismatch that
/// threw), and the video, reasoning and action paths handed the decoder's attention a flat vector.
/// </summary>
public class PromptFusionIntegrationTests
{
    // The decoder width, and a different vision width: with equal widths a boundary that stops before the projection
    // to the decoder (or one layer into it) goes unnoticed.
    private const int Width = 16;
    private const int VisionWidth = 24;

    private static NeuralNetworkArchitecture<double> Architecture(int size) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
        inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: Width);

    private static Tensor<double> Image(int size, int seed)
    {
        var image = new Tensor<double>(new[] { 3, size, size });
        var random = RandomHelper.CreateSeededRandom(seed);
        for (int i = 0; i < image.Length; i++)
            image[i] = random.NextDouble();
        return image;
    }

    private static void AssertFinite(Tensor<double> output)
    {
        Assert.True(output.Length > 0);
        for (int i = 0; i < output.Length; i++)
            Assert.False(double.IsNaN(output[i]) || double.IsInfinity(output[i]), $"output[{i}] = {output[i]}");
    }

    private static bool Differ(Tensor<double> a, Tensor<double> b)
    {
        if (a.Length != b.Length) return true;
        for (int i = 0; i < a.Length; i++)
            if (a[i] != b[i]) return true;
        return false;
    }

    [Fact(Timeout = 120000)]
    public async Task SEEDX_GenerateFromImage_JoinsThePromptAtTheDecoderWidth()
    {
        await Task.Yield();
        var model = new SEEDX<double>(Architecture(32), new SEEDXOptions
        {
            ImageSize = 32, VisionDim = VisionWidth, DecoderDim = Width, NumVisionLayers = 1, NumDecoderLayers = 2,
            NumHeads = 2, VocabSize = 64, MaxSequenceLength = 16, DropoutRate = 0,
        });
        var image = Image(32, 7);

        var answer = model.GenerateFromImage(image, "Describe this image.");
        var other = model.GenerateFromImage(image, "What color is the sky?");

        AssertFinite(answer);
        Assert.Equal(Width, answer.Shape[answer.Rank - 1]);
        Assert.True(Differ(answer, other));
    }

}

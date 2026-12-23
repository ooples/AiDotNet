#nullable disable
using System;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.VisionLanguage.Unified;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.VisionLanguage;

/// <summary>Checks the native prompt contract when a connector produces hidden states.</summary>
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

    [Fact(Timeout = 120000)]
    public async Task SEEDX_GenerateFromImage_RejectsHiddenStatesAsText()
    {
        await Task.Yield();
        var model = new SEEDX<double>(Architecture(32), new SEEDXOptions
        {
            ImageSize = 32, VisionDim = VisionWidth, DecoderDim = Width, NumVisionLayers = 1, NumDecoderLayers = 2,
            NumHeads = 2, VocabSize = 64, MaxSequenceLength = 16, DropoutRate = 0,
        });
        var image = Image(32, 7);

        var error = Assert.Throws<NotSupportedException>(() => model.GenerateFromImage(image, "Describe this image."));
        Assert.Contains("vocabulary output layer", error.Message);
        Assert.Throws<NotSupportedException>(() => model.GenerateFromImage(image));
    }
}

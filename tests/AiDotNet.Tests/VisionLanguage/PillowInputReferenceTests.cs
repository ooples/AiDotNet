using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation.Referring;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Helpers;
using AiDotNet.Video.Options;
using AiDotNet.Video.Segmentation;
using AiDotNet.VisionLanguage.Grounding;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// The images that SAM 2's video model, LISA and GLaMM read, against Pillow's resize of the 8-bit image, which their official
/// code calls (tools/reference-data/pillow_inputs_reference.py). A resize in floating point misses it by up to 43 of 255.
/// </summary>
public sealed class PillowInputReferenceTests : IDisposable
{
    private static readonly double[] ClipMean = { 0.48145466, 0.4578275, 0.40821073 }, ClipStd = { 0.26862954, 0.26130258, 0.27577711 };
    private readonly VisualChatReference _reference = new("pillow_inputs_reference.json");

    public void Dispose() => _reference.Dispose();

    private static NeuralNetworkArchitecture<double> Architecture(NeuralNetworkTaskType task, int size, int outputs) => new(
        inputType: InputType.ThreeDimensional, taskType: task, inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: outputs);

    // Every reference image as a batch of one, through the model's input step.
    private void Matches(string expected, double[] mean, double[] deviation, Func<Tensor<double>, Tensor<double>> input)
    {
        int images = VisualChatReference.Get<JArray>(_reference.Fixture, "images").Count;
        Assert.True(images > 0);
        for (int i = 0; i < images; i++)
        {
            var image = _reference.Image(i);
            var bytes = VisualChatReference.Values(_reference.Case(i), expected);
            var values = bytes.Select((v, at) => (v / 255 - mean[at / (bytes.Length / 3)]) / deviation[at / (bytes.Length / 3)]).ToArray();
            VisualChatReference.Same(values, input(image.Reshape(new[] { 1, 3, image.Shape[1], image.Shape[2] })), $"image {i}");
        }
    }

    [Fact(Timeout = 600000)]
    public async Task Sam2VideoFrames_AreResizedAsPillowDoes()
    {
        await Task.Yield();
        var options = new SAM2Options
        {
            ModelSize = SAM2ModelSize.Tiny, ImageSize = 32, HieraEmbeddingDimension = 8, HieraStageDepths = new[] { 1, 1, 1, 1 },
            HieraInitialHeadCount = 1, HieraWindowSizes = new[] { 4, 4, 2, 1 }, HieraGlobalAttentionBlockIndexes = new[] { 2 },
            ModelDimension = 32, MemoryDimension = 16, DecoderHeadCount = 2, MaskDecoderMlpDimension = 32, MemoryAttentionLayerCount = 1,
            MemoryAttentionFeedForwardDimension = 32, MemoryFuserDimension = 32, MemoryBankSize = 3, DropPath = 0.0, Seed = 3,
        };
        var runtime = new Sam2Runtime<double>(AiDotNetEngine.Current, options, sizeIndex: 0, sam21: false, 32, new Sam2TrainingSettings(), null);
        Matches("sam2", new[] { 0.485, 0.456, 0.406 }, new[] { 0.229, 0.224, 0.225 }, frame => runtime.Preprocess(frame, video: true));
    }

    [Fact(Timeout = 600000)]
    public async Task LisaClipImages_AreResizedAsPillowDoes()
    {
        await Task.Yield();
        var options = new LISAOptions
        {
            NumClasses = 2, Seed = 5, ClipImageSize = 28, ClipPatchSize = 7, ClipHidden = 32, ClipLayers = 2, ClipHeads = 4, ClipIntermediate = 64,
            LlmVocabSize = 300, LlmHidden = 32, LlmLayers = 2, LlmHeads = 4, LlmIntermediate = 64, LoraRank = 4, LoraAlpha = 8, LoraDropout = 0,
            SamImageSize = 32, SamEncoderDim = 32, SamEncoderDepth = 2, SamEncoderHeads = 4, SamGlobalAttentionBlocks = new[] { 1 },
            SamPromptDimension = 32, SamDecoderMlpDimension = 64,
        };
        using var model = new LISA<double>(Architecture(NeuralNetworkTaskType.MultiClassClassification, 32, 2),
            new DeterministicTextEncoder<double>(), options: options);
        Matches("clip", ClipMean, ClipStd, model.Network.ClipInput);
    }

    [Fact(Timeout = 600000)]
    public async Task GlammClipImages_AreResizedAsPillowDoes()
    {
        await Task.Yield();
        using var model = new GLaMM<double>(Architecture(NeuralNetworkTaskType.ImageSegmentation, 28, 32), new GLaMMOptions
        {
            Seed = 7, TokenizerPieces = 300,
            ClipImageSize = 28, ClipPatchSize = 7, ClipHidden = 64, ClipLayers = 10, ClipHeads = 4, ClipIntermediate = 128,
            LlmHidden = 32, LlmLayers = 2, LlmHeads = 4, LlmKeyValueHeads = 4, LlmIntermediate = 64, LoraRank = 4, LoraAlpha = 8, LoraDropout = 0,
            RegionWidth = 32, SamImageSize = 64, SamPatchSize = 16, SamEncoderDim = 32, SamEncoderDepth = 2, SamEncoderHeads = 2, SamWindowSize = 2,
            SamGlobalAttention = new[] { 1 }, SamPromptDim = 16, SamMaskInChannels = 8, SamDecoderHeads = 2, SamDecoderMlpDim = 32, SamIouHiddenDim = 16,
            ModelMaxLength = 256,
        });
        Matches("clip", ClipMean, ClipStd, model.GlobalInput);
    }
}

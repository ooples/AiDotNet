using System;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Enhancement;
using AiDotNet.Video.FrameInterpolation;
using AiDotNet.Video.Inpainting;
using AiDotNet.Video.Options;
using AiDotNet.Video.Restoration;

namespace AiDotNet.Tests.UnitTests.Video;

/// <summary>
/// The configurations of the files in ReferenceData/saved-a3bc4b64974, and a batch each of them trains on.
/// </summary>
internal static class SavedVideoModels
{
    private const int Size = 16;

    internal static NeuralNetworkBase<float> Create(string name, int? seed = null)
    {
        // The master that wrote the files trained STTN at 32 x 32 only.
        int size = name == "STTN" ? 2 * Size : Size;
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 3) { RandomSeed = seed };
        return name switch
        {
            "RIFE" => new RIFE<float>(architecture, new RIFEOptions { NumFeatures = 8, NumFlowBlocks = 1 }),
            "E2FGVI" => new E2FGVI<float>(architecture, new E2FGVIOptions { NumFeatures = 8 }),
            "STTN" => new STTN<float>(architecture, new STTNOptions { NumFeatures = 8, NumTransformerLayers = 1, NumHeads = 2 }),
            "VideoGigaGAN" => new VideoGigaGAN<float>(architecture, new VideoGigaGANOptions
                { ScaleFactor = 2, NumFeatures = 8, NumResBlocks = 1, NumStyleLayers = 1, FlowPyramidLevels = 1 }),
            "VRT" => new VRT<float>(architecture, new VRTOptions { EmbedDim = 8, NumFrames = 2, NumBlocks = 4, ScaleFactor = 2 }),
            _ => throw new ArgumentOutOfRangeException(nameof(name)),
        };
    }

    internal static (Tensor<float> Input, Tensor<float> Target) Batch(string name)
    {
        var random = new Random(26);
        return name switch
        {
            "RIFE" => (Noise(6, Size, Size), Noise(3, Size, Size)),
            "VideoGigaGAN" or "VRT" => (Noise(2, 3, Size, Size), Noise(2, 3, 2 * Size, 2 * Size)),
            "STTN" => (Noise(2, 3, 2 * Size, 2 * Size), Noise(2, 3, 2 * Size, 2 * Size)),
            _ => (Noise(2, 3, Size, Size), Noise(2, 3, Size, Size)),
        };

        Tensor<float> Noise(params int[] shape)
        {
            var tensor = new Tensor<float>(shape);
            for (int i = 0; i < tensor.Length; i++) tensor[i] = (float)(255 * random.NextDouble());
            return tensor;
        }
    }
}

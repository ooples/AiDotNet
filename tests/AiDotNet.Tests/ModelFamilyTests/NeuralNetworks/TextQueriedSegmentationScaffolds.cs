using System;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.OpenVocabulary;
using AiDotNet.ComputerVision.Segmentation.Referring;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tests.Helpers;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.NeuralNetworks;

/// <summary>
/// Shared configuration for the manual scaffolds of the text-queried segmentation models. Each model
/// now takes a required <c>ITextEncoder&lt;T&gt;</c>, which the generator cannot supply, so these
/// scaffolds construct it with a <see cref="DeterministicTextEncoder{T}"/> standing in for CLIP.
/// </summary>
internal static class TextQueriedScaffold
{
    internal const int Channels = 3;
    internal const int Height = 64;
    internal const int Width = 64;
    internal const int NumClasses = 4;
    internal const int EmbeddingDimension = 16;

    internal static int[] InputShape => [Channels, Height, Width];

    internal static NeuralNetworkArchitecture<float> Architecture() => new(
        inputType: InputType.ThreeDimensional,
        taskType: NeuralNetworkTaskType.MultiClassClassification,
        inputHeight: Height,
        inputWidth: Width,
        inputDepth: Channels,
        outputSize: NumClasses);

    internal static DeterministicTextEncoder<float> Encoder() => new(EmbeddingDimension);

    /// <summary>
    /// The decoders emit their logits at the encoder's last stride, so the output shape is measured
    /// once from a real forward rather than restated per model.
    /// </summary>
    internal static int[] ProbeOutputShape(Func<INeuralNetworkModel<float>> create)
    {
        var network = create();
        try
        {
            var output = network.Predict(new Tensor<float>(InputShape));
            return output.Shape.ToArray();
        }
        finally
        {
            (network as IDisposable)?.Dispose();
        }
    }
}

/// <summary>Manual scaffold for CAT-Seg (Cho et al. 2024) at a tiny configuration of the paper architecture
/// (<see cref="OpenVocabularyTinyOptions"/>).</summary>
public class CATSegTests : SegmentationTestBase<float>
{
    private int[]? _outputShape;
    protected override int[] InputShape => TextQueriedScaffold.InputShape;
    protected override int[] OutputShape => _outputShape ??= TextQueriedScaffold.ProbeOutputShape(CreateNetwork);

    protected override string PartAFileCannotHold => "CATSeg's textEncoder";

    protected override INeuralNetworkModel<float> CreateNetwork()
        => new CATSeg<float>(TextQueriedScaffold.Architecture(), TextQueriedScaffold.Encoder(),
            options: OpenVocabularyTinyOptions.CatSeg(TextQueriedScaffold.NumClasses));
}

/// <summary>Manual scaffold for SAN (Xu et al. 2023) at a tiny configuration of the paper architecture
/// (<see cref="OpenVocabularyTinyOptions"/>).</summary>
public class SANTests : SegmentationTestBase<float>
{
    private int[]? _outputShape;
    protected override int[] InputShape => TextQueriedScaffold.InputShape;
    protected override int[] OutputShape => _outputShape ??= TextQueriedScaffold.ProbeOutputShape(CreateNetwork);

    protected override string PartAFileCannotHold => "SAN's textEncoder";

    protected override INeuralNetworkModel<float> CreateNetwork()
        => new SAN<float>(TextQueriedScaffold.Architecture(), TextQueriedScaffold.Encoder(),
            options: OpenVocabularyTinyOptions.San(TextQueriedScaffold.NumClasses));
}

/// <summary>Manual scaffold for SED (Xie et al. 2024) at a tiny configuration of the paper architecture
/// (<see cref="OpenVocabularyTinyOptions"/>).</summary>
public class SEDTests : SegmentationTestBase<float>
{
    private int[]? _outputShape;
    protected override int[] InputShape => TextQueriedScaffold.InputShape;
    protected override int[] OutputShape => _outputShape ??= TextQueriedScaffold.ProbeOutputShape(CreateNetwork);

    protected override string PartAFileCannotHold => "SED's textEncoder";

    protected override INeuralNetworkModel<float> CreateNetwork()
        => new SED<float>(TextQueriedScaffold.Architecture(), TextQueriedScaffold.Encoder(),
            options: OpenVocabularyTinyOptions.Sed(TextQueriedScaffold.NumClasses));
}

/// <summary>Manual scaffold for Mask-Adapter (Li et al. 2025) at a tiny configuration of the paper architecture
/// (<see cref="OpenVocabularyTinyOptions"/>).</summary>
public class MaskAdapterTests : SegmentationTestBase<float>
{
    private int[]? _outputShape;
    protected override int[] InputShape => TextQueriedScaffold.InputShape;
    protected override int[] OutputShape => _outputShape ??= TextQueriedScaffold.ProbeOutputShape(CreateNetwork);

    protected override string PartAFileCannotHold => "MaskAdapter's textEncoder";

    protected override INeuralNetworkModel<float> CreateNetwork()
        => new MaskAdapter<float>(TextQueriedScaffold.Architecture(), TextQueriedScaffold.Encoder(),
            options: OpenVocabularyTinyOptions.MaskAdapter(TextQueriedScaffold.NumClasses));
}

/// <summary>
/// Manual scaffold for Open-Vocabulary SAM (Yuan et al. 2024), at reduced RN50x16/SAM2CLIP
/// width and depth: the paper-default [384, 768, 1536, 3072] / [6, 8, 18, 8] backbone exhausts
/// per-test CPU memory and wall-clock budgets.
/// </summary>
public class OpenVocabSAMTests : SegmentationTestBase<float>
{
    private int[]? _outputShape;
    protected override int[] InputShape => TextQueriedScaffold.InputShape;
    protected override int[] OutputShape => _outputShape ??= TextQueriedScaffold.ProbeOutputShape(CreateNetwork);

    protected override string PartAFileCannotHold => "OpenVocabSAM's textEncoder";

    protected override INeuralNetworkModel<float> CreateNetwork()
        => new OpenVocabSAM<float>(TextQueriedScaffold.Architecture(), TextQueriedScaffold.Encoder(),
            options: new OpenVocabSAMOptions
            {
                NumClasses = TextQueriedScaffold.NumClasses,
                DropRate = 0.0,
                ChannelDimensions = new[] { 16, 32, 64, 128 },
                StageDepths = new[] { 1, 1, 1, 1 },
                NeckEmbeddingDimension = 32,
                DecoderDimension = 32,
                LearningRate = 1e-4,
                WeightDecay = 1e-4
            });
}

/// <summary>
/// Manual scaffold for LISA (Lai et al. 2024): the paper's CLIP tower, LLaMA with LoRA, text_hidden_fcs and SAM at
/// test width (the paper's 7B LLM, ViT-L and SAM ViT-H are far beyond a unit-test budget).
/// </summary>
public class LISATests : SegmentationTestBase<float>
{
    private int[]? _outputShape;
    protected override int[] InputShape => TextQueriedScaffold.InputShape;
    protected override int[] OutputShape => _outputShape ??= TextQueriedScaffold.ProbeOutputShape(CreateNetwork);

    protected override string PartAFileCannotHold => "LISA's textEncoder";

    protected override INeuralNetworkModel<float> CreateNetwork()
        => new LISA<float>(TextQueriedScaffold.Architecture(), TextQueriedScaffold.Encoder(),
            options: AiDotNet.Tests.ComputerVision.LisaFamilyArchitectureTests.TinyLisa(TextQueriedScaffold.NumClasses));
}

/// <summary>Manual scaffold for OMG-LLaVA (Zhang et al. 2024): the paper's network (OMG-Seg, InternLM2 with LoRA, the
/// projectors) at test width.</summary>
public class OMGLLaVATests : SegmentationTestBase<float>
{
    private int[]? _outputShape;
    protected override int[] InputShape => TextQueriedScaffold.InputShape;
    protected override int[] OutputShape => _outputShape ??= TextQueriedScaffold.ProbeOutputShape(CreateNetwork);

    protected override string PartAFileCannotHold => "OMGLLaVA's textEncoder";

    protected override INeuralNetworkModel<float> CreateNetwork()
        => new OMGLLaVA<float>(TextQueriedScaffold.Architecture(), TextQueriedScaffold.Encoder(),
            options: AiDotNet.Tests.ComputerVision.ODISEAndOMGLLaVAArchitectureTests.TinyOMGLLaVA(TextQueriedScaffold.NumClasses));
}

/// <summary>
/// Manual scaffold for PixelLM (Ren et al. 2024): the paper's CLIP tower, LLaMA with LoRA, codebook and multi-scale
/// pixel decoder at test width (the paper's 7B LLM and ViT-L are far beyond a unit-test budget).
/// </summary>
public class PixelLMTests : SegmentationTestBase<float>
{
    private int[]? _outputShape;
    protected override int[] InputShape => TextQueriedScaffold.InputShape;
    protected override int[] OutputShape => _outputShape ??= TextQueriedScaffold.ProbeOutputShape(CreateNetwork);

    protected override string PartAFileCannotHold => "PixelLM's textEncoder";

    protected override INeuralNetworkModel<float> CreateNetwork()
        => new PixelLM<float>(TextQueriedScaffold.Architecture(), TextQueriedScaffold.Encoder(),
            options: new PixelLMOptions
            {
                NumClasses = TextQueriedScaffold.NumClasses,
                DropRate = 0.0,
                OptimizerBatchSize = 1,
                ClipImageSize = 28,
                ClipPatchSize = 7,
                ClipHidden = 32,
                ClipLayers = 11,
                ClipHeads = 4,
                ClipIntermediate = 64,
                LlmVocabSize = 300,
                LlmHidden = 32,
                LlmLayers = 2,
                LlmHeads = 4,
                LlmIntermediate = 64,
                LoraRank = 4,
                LoraAlpha = 8,
                LoraDropout = 0,
                PromptDimension = 32,
                MaskDecoderDepth = 1,
                MaskDecoderMlpDimension = 64,
                MaskDecoderHeads = 2,
            });
}

/// <summary>
/// Manual scaffold for VideoLISA (Bai et al. 2024): LISA's network on a Phi-3-style LLM with fused-qkv LoRA, the
/// two-layer projector and Sparse Dense Sampling, at test width (the paper's 3.8B model is far beyond a unit-test budget).
/// </summary>
public class VideoLISATests : SegmentationTestBase<float>
{
    private int[]? _outputShape;
    protected override int[] InputShape => TextQueriedScaffold.InputShape;
    protected override int[] OutputShape => _outputShape ??= TextQueriedScaffold.ProbeOutputShape(CreateNetwork);

    protected override string PartAFileCannotHold => "VideoLISA's textEncoder";

    protected override INeuralNetworkModel<float> CreateNetwork()
        => new VideoLISA<float>(TextQueriedScaffold.Architecture(), TextQueriedScaffold.Encoder(),
            options: AiDotNet.Tests.ComputerVision.LisaFamilyArchitectureTests.TinyVideoLisa(TextQueriedScaffold.NumClasses));
}

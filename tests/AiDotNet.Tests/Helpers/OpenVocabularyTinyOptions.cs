using AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

namespace AiDotNet.Tests.Helpers;

/// <summary>
/// Tiny configurations of the open-vocabulary segmentation models (SAN, CAT-Seg, SED, Mask-Adapter) for tests: the same
/// architectures as the paper defaults with every width and depth shrunk, so a 64 x 64 image runs in milliseconds. The
/// paper configurations build 90M to 215M parameters and are never constructed by tests; their sizes are checked
/// analytically.
/// </summary>
internal static class OpenVocabularyTinyOptions
{
    /// <summary>SAN with a 3-block, 16-wide CLIP (patch 8) and a 3-block, 12-wide side adapter with 4 queries.</summary>
    internal static SANOptions San(int numClasses) => new()
    {
        NumClasses = numClasses,
        ClipWidth = 16,
        ClipLayers = 3,
        ClipHeads = 2,
        ClipPatchSize = 8,
        ClipPretrainingImageSize = 16,
        FeatureLastLayer = 2,
        SideAdapterWidth = 12,
        SideAdapterDepth = 3,
        SideAdapterHeads = 2,
        SideAdapterPatchSize = 8,
        NumQueries = 4,
        MaskDecoderChannels = 8,
    };

    /// <summary>CAT-Seg with a 3-block, 16-wide CLIP at 32 x 32 (a 4 x 4 grid) and a one-layer, 16-wide aggregator.</summary>
    internal static CATSegOptions CatSeg(int numClasses) => new()
    {
        NumClasses = numClasses,
        ClipWidth = 16,
        ClipLayers = 3,
        ClipHeads = 2,
        ClipPatchSize = 8,
        ClipPretrainingImageSize = 16,
        ClipResolution = 32,
        HiddenDim = 16,
        GuidanceDim = 8,
        AggregatorLayers = 1,
        AttentionHeads = 2,
        WindowSize = 2,
        PoolingSize = 2,
        ClassPaddingLength = 8,
        DecoderDims = new[] { 16, 16 },
        DecoderGuidanceDims = new[] { 8, 8 },
        DecoderGuidanceProjectionDims = new[] { 4, 4 },
    };

    /// <summary>SED with a one-block-per-stage ConvNeXt CLIP at 64 x 64 and a 16-wide decoder.</summary>
    internal static SEDOptions Sed(int numClasses) => new()
    {
        NumClasses = numClasses,
        ClipDims = new[] { 8, 16, 16, 16 },
        ClipDepths = new[] { 1, 1, 1, 1 },
        ClipResolution = 64,
        HiddenDim = 16,
        DecoderDims = new[] { 16, 16, 16 },
        DecoderGuidanceProjectionDims = new[] { 4, 4, 4 },
        AttentionHeads = 2,
        PoolingSize = 2,
        DecoderKernelSize = 3,
    };

    /// <summary>Mask-Adapter with a one-block-per-stage ConvNeXt CLIP at 64 x 64 and a one-block, 16-wide adapter.</summary>
    internal static MaskAdapterOptions MaskAdapter(int numClasses) => new()
    {
        NumClasses = numClasses,
        ClipDims = new[] { 8, 16, 16, 16 },
        ClipDepths = new[] { 1, 1, 1, 1 },
        ClipResolution = 64,
        MaskInChannels = 4,
        AdapterChannels = 16,
        NumOutputMaps = 2,
        AdapterBlocks = 1,
    };
}

using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Tests.UnitTests.Diffusion.SizeOptions;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion;

/// <summary>
/// The layers that start at zero in each model on the shared diffusion transformer. The expected values were read in the
/// initialization code of the repository each row names. The cross-attention of AuraFlow, CogVideoX, Cosmos, Latte, Pyramid Flow
/// and Lumina-T2X is the exception: their official blocks have none, or one behind a gate, and start as the identity, so the
/// ungated one of the shared network must start at zero here.
/// </summary>
public class DiTAdaptiveZeroStartModelTests
{
    private const TransformerZeroStart Dit = TransformerZeroStart.IdentityBlocksAndZeroOutput;

    private static readonly Dictionary<string, (TransformerZeroStart Start, string Source)> Published = new()
    {
        ["StableAudioModel"] = (TransformerZeroStart.CrossAttentionOutput | TransformerZeroStart.FeedForwardOutput, "Stability-AI/stable-audio-tools"),
        ["AuraFlowModel"] = (Dit, "cloneofsimo/minRF"),
        ["OmniGenModel"] = (TransformerZeroStart.OutputProjection | TransformerZeroStart.FinalModulation, "VectorSpaceLab/OmniGen"),
        ["PixArtModel"] = (TransformerZeroStart.OutputProjection | TransformerZeroStart.CrossAttentionOutput, "PixArt-alpha/PixArt-alpha"),
        ["PixArtSigmaModel"] = (TransformerZeroStart.OutputProjection | TransformerZeroStart.CrossAttentionOutput, "PixArt-alpha/PixArt-sigma"),
        ["PixArtDeltaModel"] = (TransformerZeroStart.OutputProjection | TransformerZeroStart.CrossAttentionOutput, "PixArt-alpha/PixArt-alpha"),
        ["PointEModel"] = (TransformerZeroStart.OutputProjection, "openai/point-e"),
        ["ShapEModel"] = (TransformerZeroStart.OutputProjection, "openai/shap-e"),
        ["TripoSRModel"] = (TransformerZeroStart.None, "VAST-AI-Research/TripoSR"),
        ["CogVideoX15Model"] = (TransformerZeroStart.BlockModulation | TransformerZeroStart.CrossAttentionOutput, "THUDM/CogVideo"),
        ["OpenSoraModel"] = (TransformerZeroStart.None, "hpcaitech/Open-Sora"),
        ["OpenSora13Model"] = (TransformerZeroStart.None, "hpcaitech/Open-Sora"),
        ["OpenSora2Model"] = (TransformerZeroStart.None, "hpcaitech/Open-Sora"),
        ["WanVideoModel"] = (TransformerZeroStart.OutputProjection, "Wan-Video/Wan2.1"),
        ["Wan21Model"] = (TransformerZeroStart.OutputProjection, "Wan-Video/Wan2.1"),
        ["Wan22Model"] = (TransformerZeroStart.OutputProjection, "Wan-Video/Wan2.2"),
        ["CosmosModel"] = (TransformerZeroStart.BlockModulation | TransformerZeroStart.CrossAttentionOutput, "nvidia-cosmos/cosmos-predict1"),
        ["DIAMONDModel"] = (TransformerZeroStart.OutputProjection, "eloialonso/diamond"),
        ["LatteModel"] = (Dit | TransformerZeroStart.FinalModulation, "Vchitect/Latte"),
        ["PyramidFlowModel"] = (Dit | TransformerZeroStart.FinalModulation, "jy0205/Pyramid-Flow"),
        ["LuminaT2XModel"] = (Dit | TransformerZeroStart.FinalModulation, "Alpha-VLLM/Lumina-T2X"),
    };

    public static TheoryData<string> Models()
    {
        var rows = new TheoryData<string>();
        foreach (var name in Published.Keys) rows.Add(name);
        return rows;
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void Model_StartsLikeItsOfficialCode(string name)
    {
        var type = DiffusionModelCatalog.ModelTypes.Single(t => t.Name == name + "`1");
        var model = Assert.IsAssignableFrom<LatentDiffusionModelBase<float>>(DiffusionModelCatalog.Build(type, options: null));
        var predictor = Assert.IsType<DiTNoisePredictor<float>>(model.NoisePredictor);
        var (start, source) = Published[name];
        Assert.True(start == predictor.ZeroStart, $"{name} starts with {predictor.ZeroStart}; {source} starts with {start}.");
    }
}

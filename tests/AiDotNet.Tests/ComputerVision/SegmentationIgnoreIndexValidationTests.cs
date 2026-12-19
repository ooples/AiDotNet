using System;
using System.Collections.Generic;
using AiDotNet.ComputerVision.Segmentation.OpenVocabulary;
using AiDotNet.ComputerVision.Segmentation.PointCloud;
using AiDotNet.ComputerVision.Segmentation.Referring;
using AiDotNet.ComputerVision.Segmentation.Semantic;
using AiDotNet.ComputerVision.Segmentation.Video;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// <see cref="AiDotNet.Models.Options.SegmentationModelOptions.IgnoreIndex"/> on models whose losses do not read class
/// labels: their constructors run the options validator, so an ignored label they cannot honour is rejected, in native
/// mode before any layer is built and in ONNX mode before the session opens (the path below does not exist). The
/// option survives copying through the Point Transformer V3 options' shared copy constructor.
/// </summary>
public class SegmentationIgnoreIndexValidationTests
{
    private const string MissingOnnx = "no-such-model.onnx";

    private static NeuralNetworkArchitecture<double> Arch()
        => new(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Deep, 0, 32, 32, 3, 0);

    public static IEnumerable<object[]> Constructions()
    {
        var c = new List<(string, Action)>
        {
            ("DiffCut", () => new DiffCut<double>(Arch(), options: new DiffCutOptions { IgnoreIndex = 255 })),
            ("DiffCut ONNX", () => new DiffCut<double>(Arch(), MissingOnnx, new DiffCutOptions { IgnoreIndex = 255 })),
            ("DiffSeg", () => new DiffSeg<double>(Arch(), options: new DiffSegOptions { IgnoreIndex = 255 })),
            ("DiffSeg ONNX", () => new DiffSeg<double>(Arch(), MissingOnnx, new DiffSegOptions { IgnoreIndex = 255 })),
            ("InternImage", () => new InternImage<double>(Arch(), options: new InternImageOptions { IgnoreIndex = 255 })),
            ("InternImage ONNX", () => new InternImage<double>(Arch(), MissingOnnx, new InternImageOptions { IgnoreIndex = 255 })),
            ("SegFormer", () => new SegFormer<double>(Arch(), options: new SegFormerOptions { IgnoreIndex = 255 })),
            ("SegFormer ONNX", () => new SegFormer<double>(Arch(), MissingOnnx, new SegFormerOptions { IgnoreIndex = 255 })),
            ("SegNeXt", () => new SegNeXt<double>(Arch(), options: new SegNeXtOptions { IgnoreIndex = 255 })),
            ("SegNeXt ONNX", () => new SegNeXt<double>(Arch(), MissingOnnx, new SegNeXtOptions { IgnoreIndex = 255 })),
            ("ViTAdapter", () => new ViTAdapter<double>(Arch(), options: new ViTAdapterOptions { IgnoreIndex = 255 })),
            ("ViTAdapter ONNX", () => new ViTAdapter<double>(Arch(), MissingOnnx, new ViTAdapterOptions { IgnoreIndex = 255 })),
            ("ViTCoMer", () => new ViTCoMer<double>(Arch(), options: new ViTCoMerOptions { IgnoreIndex = 255 })),
            ("ViTCoMer ONNX", () => new ViTCoMer<double>(Arch(), MissingOnnx, new ViTCoMerOptions { IgnoreIndex = 255 })),
            ("UniVS", () => new UniVS<double>(Arch(), options: new UniVSOptions { IgnoreIndex = 255 })),
            ("UniVS ONNX", () => new UniVS<double>(Arch(), MissingOnnx, new UniVSOptions { IgnoreIndex = 255 })),
            ("SAN", () => new SAN<double>(Arch(), textEncoder: null!, options: new SANOptions { IgnoreIndex = 255 })),
            ("SAN ONNX", () => new SAN<double>(Arch(), MissingOnnx, null!, new SANOptions { IgnoreIndex = 255 })),
            ("SED", () => new SED<double>(Arch(), textEncoder: null!, options: new SEDOptions { IgnoreIndex = 255 })),
            ("SED ONNX", () => new SED<double>(Arch(), MissingOnnx, null!, new SEDOptions { IgnoreIndex = 255 })),
            ("LISA", () => new LISA<double>(Arch(), textEncoder: null!, options: new LISAOptions { IgnoreIndex = 255 })),
            ("LISA ONNX", () => new LISA<double>(Arch(), MissingOnnx, null!, new LISAOptions { IgnoreIndex = 255 })),
            ("VideoLISA", () => new VideoLISA<double>(Arch(), textEncoder: null!, options: new VideoLISAOptions { IgnoreIndex = 255 })),
            ("VideoLISA ONNX", () => new VideoLISA<double>(Arch(), MissingOnnx, null!, new VideoLISAOptions { IgnoreIndex = 255 })),
            ("OMGLLaVA", () => new OMGLLaVA<double>(Arch(), textEncoder: null!, options: new OMGLLaVAOptions { IgnoreIndex = 255 })),
            ("OMGLLaVA ONNX", () => new OMGLLaVA<double>(Arch(), MissingOnnx, null!, new OMGLLaVAOptions { IgnoreIndex = 255 })),
            ("PixelLM", () => new PixelLM<double>(Arch(), textEncoder: null!, options: new PixelLMOptions { IgnoreIndex = 255 })),
            ("PixelLM ONNX", () => new PixelLM<double>(Arch(), MissingOnnx, null!, new PixelLMOptions { IgnoreIndex = 255 })),
        };
        foreach (var (name, construct) in c) yield return new object[] { name, construct };
    }

    [Theory]
    [MemberData(nameof(Constructions))]
    public void Constructor_RejectsAnIgnoredLabelTheLossCannotHonour(string model, Action construct)
    {
        var error = Assert.Throws<ArgumentException>(construct);
        Assert.Contains("IgnoreIndex", error.Message);
        Assert.Contains("does not read class labels", error.Message);
        Assert.False(string.IsNullOrEmpty(model));
    }

    [Fact]
    public void PointTransformerV3OptionCopies_KeepTheIgnoredLabel()
    {
        Assert.Equal(255, new PointTransformerV3Options(new PointTransformerV3Options { IgnoreIndex = 255 }).IgnoreIndex);
        Assert.Equal(255, new SonataOptions(new SonataOptions { IgnoreIndex = 255 }).IgnoreIndex);
        Assert.Equal(255, new ConcertoOptions(new ConcertoOptions { IgnoreIndex = 255 }).IgnoreIndex);
        Assert.Null(new SonataOptions(new SonataOptions()).IgnoreIndex);
    }
}

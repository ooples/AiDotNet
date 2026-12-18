using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// <see cref="PanopticSegmentationOptions.IgnoreIndex"/>: the panoptic models' semantic loss against Detectron2's
/// <c>F.cross_entropy(..., ignore_index=255)</c> (tools/reference-data/panoptic_ignore_index_reference.py), the loss each
/// model resolves, and the copy constructors of the eight panoptic options classes.
/// </summary>
public class PanopticIgnoreIndexReferenceTests
{
    private static JsonElement Fixture()
    {
        const string name = "panoptic_ignore_index_reference.json";
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    [Fact]
    public void SemanticLoss_MatchesTorchCrossEntropyWithIgnoreIndex_AndItsGradient()
    {
        var k = Fixture();
        var logits = new Tensor<double>(new[] { 2, 5, 3, 4 }, new Vector<double>(Values(k.GetProperty("logits"))));
        var labels = new Tensor<double>(new[] { 2, 3, 4 }, new Vector<double>(Values(k.GetProperty("labels"))));
        var loss = IgnoreIndexCrossEntropyLoss<double>.Resolve(null, 255, 5);
        Assert.IsType<IgnoreIndexCrossEntropyLoss<double>>(loss);

        Tensor<double> value;
        Dictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            value = loss.ComputeTapeLoss(logits, labels);
            grads = tape.ComputeGradients(value, sources: new[] { logits });
        }
        double expected = k.GetProperty("loss").GetDouble();
        Assert.True(Math.Abs(expected - value[0]) < 1e-12, $"{expected} vs {value[0]}");
        var expectedGrad = Values(k.GetProperty("grad"));
        var grad = grads[logits];
        for (int i = 0; i < expectedGrad.Length; i++)
            Assert.True(Math.Abs(expectedGrad[i] - grad[i]) < 1e-12, $"grad[{i}]: {expectedGrad[i]} vs {grad[i]}");
    }

    [Fact]
    public void Resolve_KeepsTheDefault_WithoutAnIgnoredLabel_AndWrapsAGivenLoss()
    {
        Assert.Null(IgnoreIndexCrossEntropyLoss<double>.Resolve(null, null, 5));
        var given = new CrossEntropyWithLogitsLoss<double>();
        Assert.Same(given, IgnoreIndexCrossEntropyLoss<double>.Resolve(given, null, 5));
        var wrapped = IgnoreIndexCrossEntropyLoss<double>.Resolve(given, 255, 5);
        var aware = Assert.IsAssignableFrom<IIgnoreIndexLoss>(wrapped);
        Assert.Equal(255, aware.IgnoreIndex);
        Assert.Same(given, Assert.IsType<IgnoreIndexMaskedLoss<double>>(wrapped).Inner);
    }

    [Fact]
    public void CopyConstructors_CopyTheIgnoredLabel()
    {
        var copies = new PanopticSegmentationOptions[]
        {
            new EoMTOptions(new EoMTOptions { IgnoreIndex = 255 }),
            new Mask2FormerOptions(new Mask2FormerOptions { IgnoreIndex = 255 }),
            new MaskDINOOptions(new MaskDINOOptions { IgnoreIndex = 255 }),
            new MixedQueryTransformerOptions(new MixedQueryTransformerOptions { IgnoreIndex = 255 }),
            new OMGSegOptions(new OMGSegOptions { IgnoreIndex = 255 }),
            new OneFormerOptions(new OneFormerOptions { IgnoreIndex = 255 }),
            new UNINEXTOptions(new UNINEXTOptions { IgnoreIndex = 255 }),
            new XDecoderOptions(new XDecoderOptions { IgnoreIndex = 255 }),
        };
        foreach (var copy in copies) Assert.Equal(255, copy.IgnoreIndex);
        Assert.Null(new Mask2FormerOptions().IgnoreIndex);
    }
}

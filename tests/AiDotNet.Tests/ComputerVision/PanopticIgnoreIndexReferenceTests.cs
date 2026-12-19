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
    public void SemanticLoss_BatchesASingleImagesLabelMask()
    {
        var k = Fixture();
        var all = Values(k.GetProperty("logits"));
        var labels = Values(k.GetProperty("labels")).Take(12).ToArray();
        var logits = new Tensor<double>(new[] { 1, 5, 3, 4 }, new Vector<double>(all.Take(60).ToArray()));
        var loss = new IgnoreIndexCrossEntropyLoss<double>(5, 255);
        double batched = loss.ComputeTapeLoss(logits, new Tensor<double>(new[] { 1, 3, 4 }, new Vector<double>(labels)))[0];
        double single = loss.ComputeTapeLoss(logits, new Tensor<double>(new[] { 3, 4 }, new Vector<double>(labels)))[0];
        Assert.Equal(batched, single);
    }

    [Fact]
    public void SemanticLoss_CountsTheScoredPixels_ForDistributedWeighting()
    {
        var loss = new IgnoreIndexCrossEntropyLoss<double>(3, 255);
        var logits = new Tensor<double>(new[] { 1, 3, 2, 2 });
        var labels = new Tensor<double>(new[] { 1, 2, 2 }, new Vector<double>(new double[] { 0, 255, 2, 255 }));
        MeanReductionRecord<double>? captured;
        using (var scope = MeanReductionCapture<double>.Begin())
        {
            loss.ComputeTapeLoss(logits, labels);
            captured = scope.Captured;
        }
        Assert.NotNull(captured);
        Assert.Same(loss, captured.Loss);
        Assert.Equal(2L, loss.CountMeanReductionElements(labels));
        Assert.Equal(2L, loss.CountMeanReductionElements(labels, captured.Layout));
        var ignored = new Tensor<double>(new[] { 1, 2, 2 }, new Vector<double>(new double[] { 255, 255, 255, 255 }));
        Assert.Equal(0L, loss.CountMeanReductionElements(ignored, captured.Layout));

        // A one-hot target scores every pixel.
        var oneHot = new Tensor<double>(new[] { 1, 3, 2, 2 }, new Vector<double>(new double[] { 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0 }));
        using (var scope = MeanReductionCapture<double>.Begin())
        {
            loss.ComputeTapeLoss(logits, oneHot);
            captured = scope.Captured;
        }
        Assert.NotNull(captured);
        Assert.Equal(4L, loss.CountMeanReductionElements(oneHot, captured.Layout));
        Assert.Equal(4L, loss.CountMeanReductionElements(oneHot));
    }

    [Fact]
    public void SemanticLoss_PromotesOneSamplesLabelMap_BesideABatchedPrediction()
    {
        // Training batches a single [C, H, W] image to [1, C, H, W] but leaves its [H, W] label map as it is: the loss
        // must score it as the same sample's [1, H, W] labels instead of rejecting the rank-2 target.
        var k = Fixture();
        var all = Values(k.GetProperty("logits"));
        var allLabels = Values(k.GetProperty("labels"));
        var logits = new Tensor<double>(new[] { 1, 5, 3, 4 }, new Vector<double>(all.Take(5 * 12).ToArray()));
        var labelValues = allLabels.Take(12).ToArray();
        var loss = IgnoreIndexCrossEntropyLoss<double>.Resolve(null, 255, 5)!;
        double batched = loss.ComputeTapeLoss(logits, new Tensor<double>(new[] { 1, 3, 4 }, new Vector<double>(labelValues)))[0];
        double single = loss.ComputeTapeLoss(logits, new Tensor<double>(new[] { 3, 4 }, new Vector<double>(labelValues)))[0];
        Assert.Equal(batched, single);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task XDecoder_TrainsOneImage_WithItsUnbatchedLabelMap()
    {
        var arch = new AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<float>(AiDotNet.Enums.InputType.ThreeDimensional,
            AiDotNet.Enums.NeuralNetworkTaskType.Regression, AiDotNet.Enums.NetworkComplexity.Deep, 0, 32, 32, 3, 0);
        var options = new XDecoderOptions { ModelSize = AiDotNet.Enums.XDecoderModelSize.Tiny, IgnoreIndex = 255 };
        var model = new XDecoder<float>(arch, options: options);
        var image = new Tensor<float>(new[] { 3, 32, 32 });
        for (int i = 0; i < image.Length; i++) image[i] = (float)Math.Sin(0.37 * i);
        var labels = new Tensor<float>(new[] { 32, 32 });
        for (int i = 0; i < labels.Length; i++) labels[i] = i % 7 == 0 ? 255f : i % options.NumClasses;
        await System.Threading.Tasks.Task.Run(() => model.Train(image, labels));
        float lastLoss = model.GetLastLoss();
        Assert.True(!float.IsNaN(lastLoss) && !float.IsInfinity(lastLoss), "training produced a nonfinite loss");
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

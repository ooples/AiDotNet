using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Mamba;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.ComputerVision.Segmentation.Semantic;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// <see cref="AiDotNet.Models.Options.SegmentationModelOptions.IgnoreIndex"/> against the references
/// (tools/reference-data/segmentation_ignore_index_reference.py): every label loss with an ignored label, where the
/// cross-entropy follows torch's <c>CrossEntropyLoss(ignore_index)</c> and the Dice terms MONAI's masked Dice, and nnU-Net's
/// loss is nnU-Net v2's own <c>DC_and_CE_loss(ignore_label)</c>. Also checks the label check, the option's validation and
/// its wiring into the default losses.
/// </summary>
public class SegmentationIgnoreIndexReferenceTests
{
    private const double Tolerance = 1e-10;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        const string name = "segmentation_ignore_index_reference.json";
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static JsonElement Case(string loss, string name) => Data.Value.GetProperty("losses").GetProperty(loss).GetProperty(name);

    private static int[] Ints(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    // The generator's inputs: logits 2 sin(0.37 i + 0.1); labels floor(j * 7 / 5) mod C over the flat pixel index j, with
    // the pixels j mod 4 == 1 (or every pixel) set to the ignored label.
    private static (Tensor<double> Logits, Tensor<double> Labels) Inputs(JsonElement data)
    {
        int[] shape = Ints(data.GetProperty("shape"));
        int ignore = data.GetProperty("ignore_index").GetInt32();
        bool everyPixel = data.GetProperty("all_ignored").GetBoolean();
        int count = shape.Aggregate(1, (a, b) => a * b);
        var logits = new double[count];
        for (int i = 0; i < count; i++) logits[i] = 2.0 * Math.Sin(0.37 * i + 0.1);
        var spatial = shape.Skip(2).ToArray();
        int pixels = shape[0] * spatial.Aggregate(1, (a, b) => a * b);
        var labels = new double[pixels];
        for (int j = 0; j < pixels; j++)
            labels[j] = everyPixel || j % 4 == 1 ? ignore : (long)j * 7 / 5 % shape[1];
        return (new Tensor<double>(logits, shape), new Tensor<double>(labels, new[] { shape[0] }.Concat(spatial).ToArray()));
    }

    private static void AssertClose(double expected, double actual, string what) =>
        Assert.True(Math.Abs(actual - expected) <= Tolerance * Math.Max(1.0, Math.Abs(expected)),
            $"{what}: reference {expected:R}, AiDotNet {actual:R}.");

    private static Tensor<double> WithChannelAxis(Tensor<double> labels) =>
        new(labels.ToArray(), new[] { labels.Shape[0], 1 }.Concat(labels.Shape.ToArray().Skip(1)).ToArray());

    [Theory]
    [InlineData("Ignore255")]
    [InlineData("IgnoreClass1")]
    public void TransUNetLoss_MatchesTorchIgnoreIndexAndMonaiMaskedDice(string name)
    {
        var data = Case("TransUNet", name);
        var (logits, labels) = Inputs(data);
        var loss = new TransUNetDiceCrossEntropyLoss<double>(logits.Shape[1], data.GetProperty("ignore_index").GetInt32());
        double expected = data.GetProperty("loss").GetDouble();
        AssertClose(expected, loss.ComputeTapeLoss(logits, labels).ToArray()[0], name);
        AssertClose(expected, loss.ComputeTapeLoss(logits, WithChannelAxis(labels)).ToArray()[0], name + " [B, 1, H, W]");
    }

    [Theory]
    [InlineData("Ignore255")]
    [InlineData("Volume")]
    public void SwinUNETRLoss_MatchesTorchIgnoreIndexAndMonaiMaskedDice(string name)
    {
        var data = Case("SwinUNETR", name);
        var (logits, labels) = Inputs(data);
        var loss = new SwinUNETRDiceCrossEntropyLoss<double>(logits.Rank - 2, logits.Shape[1], data.GetProperty("ignore_index").GetInt32());
        AssertClose(data.GetProperty("loss").GetDouble(), loss.ComputeTapeLoss(logits, labels).ToArray()[0], name);
    }

    [Theory]
    [InlineData("Ignore255")]
    [InlineData("IgnoreClass2")]
    [InlineData("AllIgnored")]
    public void NnUNetLoss_MatchesNnUNetIgnoreLabel(string name)
    {
        var data = Case("NnUNet", name);
        var (logits, labels) = Inputs(data);
        var loss = new NnUNetDiceCrossEntropyLoss<double>(2, logits.Shape[1], ignoreIndex: data.GetProperty("ignore_index").GetInt32());
        double expected = data.GetProperty("loss").GetDouble();
        AssertClose(expected, loss.ComputeTapeLoss(logits, WithChannelAxis(labels)).ToArray()[0], name);
        // One output under deep supervision is the plain loss.
        AssertClose(expected, loss.DeepSupervised(new[] { logits }, WithChannelAxis(labels)).ToArray()[0], name + " (deep supervision)");
    }

    [Theory]
    [InlineData("Sum")]
    [InlineData("Mean")]
    public void ChannelwiseDiceLoss_MatchesTorchEmDiceUnderMonaiMask(string name)
    {
        var data = Case("ChannelwiseDice", name);
        var (logits, labels) = Inputs(data);
        var probabilities = new Tensor<double>(logits.ToArray().Select(v => 1.0 / (1.0 + Math.Exp(-v))).ToArray(), logits.Shape.ToArray());
        var loss = new ChannelwiseDiceLoss<double>(averageChannels: data.GetProperty("reduce_channel").GetString() == "mean",
            ignoreIndex: data.GetProperty("ignore_index").GetInt32());
        AssertClose(data.GetProperty("loss").GetDouble(), loss.ComputeTapeLoss(probabilities, labels).ToArray()[0], name);
    }

    [Fact]
    public void WithoutIgnoreIndex_TheLossesAreUnchanged()
    {
        // Labels with nothing ignored give the same loss through the masked path as through the plain one.
        var (logits, _) = Inputs(Case("TransUNet", "Ignore255"));
        var labelValues = new double[2 * 4 * 5];
        for (int j = 0; j < labelValues.Length; j++) labelValues[j] = (long)j * 7 / 5 % 3;
        var labels = new Tensor<double>(labelValues, new[] { 2, 4, 5 });
        double plain = new TransUNetDiceCrossEntropyLoss<double>(3).ComputeTapeLoss(logits, labels).ToArray()[0];
        double masked = new TransUNetDiceCrossEntropyLoss<double>(3, 255).ComputeTapeLoss(logits, labels).ToArray()[0];
        AssertClose(plain, masked, "TransUNet");
    }

    [Fact]
    public void CustomLoss_SeesThePredictionAndTargetMaskedAtIgnoredPixels()
    {
        // MONAI's MaskedLoss: the wrapped loss gets the prediction and the one-hot target multiplied by the mask.
        var data = Case("TransUNet", "Ignore255");
        var (logits, labels) = Inputs(data);
        int[] shape = logits.Shape.ToArray();
        int classes = shape[1], plane = shape[2] * shape[3];
        var p = logits.ToArray();
        var l = labels.ToArray();
        var maskedPrediction = new double[p.Length];
        var maskedTarget = new double[p.Length];
        for (int b = 0; b < shape[0]; b++)
            for (int c = 0; c < classes; c++)
                for (int i = 0; i < plane; i++)
                {
                    double label = l[b * plane + i];
                    int at = (b * classes + c) * plane + i;
                    bool kept = label != 255;
                    maskedPrediction[at] = kept ? p[at] : 0.0;
                    maskedTarget[at] = kept && label == c ? 1.0 : 0.0;
                }
        var mse = new MeanSquaredErrorLoss<double>();
        double expected = mse.ComputeTapeLoss(new Tensor<double>(maskedPrediction, shape), new Tensor<double>(maskedTarget, shape)).ToArray()[0];
        var wrapped = IgnoreIndexMaskedLoss<double>.Apply(mse, 255, 2);
        Assert.IsType<IgnoreIndexMaskedLoss<double>>(wrapped);
        AssertClose(expected, wrapped?.ComputeTapeLoss(logits, labels).ToArray()[0] ?? double.NaN, "custom loss");
        // A loss that already ignores the same label is not wrapped again; nothing to ignore leaves the loss as it is.
        var aware = new ChannelwiseDiceLoss<double>(ignoreIndex: 255);
        Assert.Same(aware, IgnoreIndexMaskedLoss<double>.Apply(aware, 255, 2));
        Assert.Same(mse, IgnoreIndexMaskedLoss<double>.Apply(mse, null, 2));
        // Labels that name no class are still rejected.
        var bad = labels.ToArray();
        bad[0] = 7;
        Assert.Throws<ArgumentException>(() => wrapped?.ComputeTapeLoss(logits, new Tensor<double>(bad, labels.Shape.ToArray())));
    }

    [Fact]
    public void Model_WithCustomLoss_AppliesTheIgnoreIndexToIt()
    {
        var model = new TransUNet<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
                NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep, inputSize: 0, inputHeight: 32,
                inputWidth: 32, inputDepth: 1, outputSize: 3),
            lossFunction: new MeanSquaredErrorLoss<double>(),
            options: new TransUNetOptions { NumClasses = 3, HiddenSize = 32, TransformerLayers = 1, AttentionHeads = 4, MlpSize = 64, IgnoreIndex = 255 });
        var wrapped = Assert.IsType<IgnoreIndexMaskedLoss<double>>(model.DefaultLossFunction);
        Assert.IsType<MeanSquaredErrorLoss<double>>(wrapped.Inner);
        var input = new Tensor<double>(Enumerable.Range(0, 32 * 32).Select(i => 0.5 + 0.5 * Math.Sin(0.1 * i + 0.3)).ToArray(), new[] { 1, 1, 32, 32 });
        var labels = Enumerable.Range(0, 32 * 32).Select(i => i % 4 == 1 ? 255.0 : i * 7 / 5 % 3).ToArray();
        model.Train(input, new Tensor<double>(labels, new[] { 1, 32, 32 }));
        labels[5] = 3.0;
        Assert.Throws<ArgumentException>(() => model.Train(input, new Tensor<double>(labels, new[] { 1, 32, 32 })));
    }

    [Fact]
    public void ValidateClassLabels_AcceptsTheIgnoredLabelOnly()
    {
        var labels = new Tensor<double>(new[] { 0.0, 1.0, 255.0, 2.0 }, new[] { 1, 4 });
        Assert.Throws<ArgumentException>(() => SegmentationTargets.ValidateClassLabels(labels, 3, "target"));
        SegmentationTargets.ValidateClassLabels(labels, 3, "target", ignoreIndex: 255);
        var bad = new Tensor<double>(new[] { 0.0, 3.0, 255.0, 2.0 }, new[] { 1, 4 });
        Assert.Throws<ArgumentException>(() => SegmentationTargets.ValidateClassLabels(bad, 3, "target", ignoreIndex: 255));
    }

    [Fact]
    public void IgnoreIndex_IsRejectedWhereNoClassLabelLossReadsIt()
    {
        // The default is the published recipe: nothing ignored.
        Assert.Null(new TransUNetOptions().IgnoreIndex);
        new TransUNetOptions { IgnoreIndex = 255 }.Validate();
        new SwinUNETROptions { IgnoreIndex = 255 }.Validate();
        new NnUNetOptions { IgnoreIndex = 255 }.Validate();
        new ViMUNetOptions { NumClasses = 2, IgnoreIndex = 255 }.Validate();
        // A single class has no labels to ignore; a model whose loss reads no labels cannot honour it.
        Assert.Throws<ArgumentException>(() => new TransUNetOptions { NumClasses = 1, IgnoreIndex = 255 }.Validate());
        Assert.Throws<ArgumentException>(() => new SegFormerOptions { IgnoreIndex = 255 }.Validate());
        Assert.Throws<ArgumentException>(() => new MedNeXtOptions { IgnoreIndex = 255 }.Validate());
        // Copies keep it.
        Assert.Equal(255, new TransUNetOptions(new TransUNetOptions { IgnoreIndex = 255 }).IgnoreIndex);
    }

    [Fact]
    public void DefaultLosses_ReadTheOption()
    {
        var model = new TransUNet<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
                NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep, inputSize: 0, inputHeight: 32,
                inputWidth: 32, inputDepth: 1, outputSize: 3),
            options: new TransUNetOptions { NumClasses = 3, HiddenSize = 32, TransformerLayers = 1, AttentionHeads = 4, MlpSize = 64, IgnoreIndex = 255 });
        Assert.Equal(255, Assert.IsType<TransUNetDiceCrossEntropyLoss<double>>(model.DefaultLossFunction).IgnoreIndex);

        // A mask with ignored pixels trains; a label that names no class is still rejected.
        var input = new Tensor<double>(Enumerable.Range(0, 32 * 32).Select(i => 0.5 + 0.5 * Math.Sin(0.1 * i + 0.3)).ToArray(), new[] { 1, 1, 32, 32 });
        var labels = Enumerable.Range(0, 32 * 32).Select(i => i % 4 == 1 ? 255.0 : i * 7 / 5 % 3).ToArray();
        model.Train(input, new Tensor<double>(labels, new[] { 1, 32, 32 }));
        labels[5] = 3.0;
        Assert.Throws<ArgumentException>(() => model.Train(input, new Tensor<double>(labels, new[] { 1, 32, 32 })));
    }
}

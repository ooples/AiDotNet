using System;
using System.IO;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Mamba;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Layers.SSM;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Regression tests for the paper-architecture segmentation models (#3064): training runs the network graph, targets
/// are checked and normalized, restores keep the graph and the weights in step, and the numerical guards hold.
/// </summary>
public class MedicalUNetArchitectureRegressionTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int height, int width, int channels, int classes) =>
        new(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep,
            inputSize: 0, inputHeight: height, inputWidth: width, inputDepth: channels, outputSize: classes);

    private static Tensor<double> Pattern(params int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = 0.5 + 0.5 * Math.Sin(0.1 * i + 0.3);
        return new Tensor<double>(values, shape);
    }

    // Class indices floor(i * 7 / 5) % classes, with one value replaced.
    private static Tensor<double> Labels(int[] shape, int classes, double? bad = null)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = Math.Floor(i * 7.0 / 5.0) % classes;
        if (bad is double v) values[count / 2] = v;
        return new Tensor<double>(values, shape);
    }

    private static void AssertFinite(Tensor<double> tensor, string what)
    {
        foreach (var v in tensor.ToArray())
            Assert.True(!double.IsNaN(v) && !double.IsInfinity(v), $"{what} holds a non-finite value.");
    }

    private static AiDotNet.Tensors.Engines.IEngine Engine => AiDotNet.Tensors.Engines.AiDotNetEngine.Current;

    [Fact]
    public void MedNeXt_TrainRunsTheGraph()
    {
        var model = new MedNeXt<double>(Architecture(32, 32, 1, 2),
            options: new MedNeXtOptions { NumClasses = 2, ModelSize = MedNeXtModelSize.Small, SpatialDimensions = 2 });
        var input = Pattern(1, 1, 32, 32);
        var before = model.Predict(input).ToArray();
        model.Train(input, SegmentationTargets.OneHot(Engine, new[] { 1, 2, 32, 32 }, Labels(new[] { 1, 32, 32 }, 2)));
        Assert.NotEqual(before, model.Predict(input).ToArray());
    }

    [Theory]
    [InlineData(UMambaVariant.Bot)]
    [InlineData(UMambaVariant.Enc)]
    public void UMamba_TrainRunsTheGraph(UMambaVariant variant)
    {
        var model = new UMamba<double>(Architecture(32, 32, 1, 2),
            options: new UMambaOptions { NumClasses = 2, Variant = variant, SpatialDimensions = 2 });
        var input = Pattern(1, 1, 32, 32);
        var before = model.Predict(input).ToArray();
        Assert.Equal(2 * 32 * 32, before.Length);
        model.Train(input, SegmentationTargets.OneHot(Engine, new[] { 1, 2, 32, 32 }, Labels(new[] { 1, 32, 32 }, 2)));
        Assert.NotEqual(before, model.Predict(input).ToArray());
    }

    [Fact]
    public void NnUNet_TrainWithAnotherLossRunsTheGraph()
    {
        var model = new NnUNet<double>(Architecture(32, 32, 1, 2), lossFunction: new MeanSquaredErrorLoss<double>(),
            options: new NnUNetOptions { NumClasses = 2, ModelSize = NnUNetModelSize.UNet2D });
        var input = Pattern(1, 1, 32, 32);
        var target = model.Predict(input);
        model.Train(input, Engine.TensorMultiplyScalar(target, 0.5));
        AssertFinite(model.Predict(input), "nnU-Net after a step");
    }

    [Fact]
    public void UMamba_MambaBlocksApplyNoResidual()
    {
        var model = new UMamba<double>(Architecture(32, 32, 1, 2),
            options: new UMambaOptions { NumClasses = 2, Variant = UMambaVariant.Enc, SpatialDimensions = 2 });
        model.Predict(Pattern(1, 1, 32, 32));
        var blocks = model.Layers.OfType<MambaBlock<double>>().ToList();
        Assert.NotEmpty(blocks);
        Assert.All(blocks, b => Assert.False(((ISelfResidualLayer)b).AppliesOwnResidual));
    }

    [Fact]
    public void UMambaOptions_RejectAnUndefinedVariant()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new UMambaOptions { Variant = (UMambaVariant)42 }.Validate());
        new UMambaOptions { Variant = UMambaVariant.Enc }.Validate();
    }

    [Fact]
    public void NnUNetPlan_NeedsOneDownsampling()
    {
        Assert.Throws<ArgumentException>(() => PlainConvUNet<double>.Plan(2, new[] { 33, 33 }));
        var (features, _, _, _) = PlainConvUNet<double>.Plan(2, new[] { 8, 8 });
        Assert.Equal(2, features.Length);
    }

    [Fact]
    public void PlainConvUNetWrite_BumpsTheTensorVersion()
    {
        var tensor = new Tensor<double>(new[] { 2, 2 });
        int version = tensor.Version;
        UNetLayerFactory<double>.Write(new[] { 1.0, 2.0, 3.0, 4.0 }, tensor);
        Assert.True(tensor.Version > version, "Write did not bump the version.");
        Assert.Equal(new[] { 1.0, 2.0, 3.0, 4.0 }, tensor.ToArray());
    }

    [Fact]
    public void NnUNet_RejectsLabelsThatNameNoClass()
    {
        foreach (double bad in new[] { 3.0, -1.0, 0.5, double.NaN })
        {
            var model = new NnUNet<double>(Architecture(32, 32, 1, 3),
                options: new NnUNetOptions { NumClasses = 3, ModelSize = NnUNetModelSize.UNet2D });
            Assert.Throws<ArgumentException>(() => model.Train(Pattern(1, 1, 32, 32), Labels(new[] { 1, 32, 32 }, 3, bad)));
        }
    }

    [Fact]
    public void ViMUNet_TrainsOnClassIndexMasks_AndItsProbabilitiesAreTheSigmoidOutput()
    {
        var model = new ViMUNet<double>(Architecture(32, 32, 3, 2), options: new ViMUNetOptions { NumClasses = 2 });
        var image = Pattern(3, 32, 32);
        Assert.Equal(model.Predict(image).ToArray(), model.GetProbabilityMap(image).ToArray());
        model.Train(Pattern(1, 3, 32, 32), Labels(new[] { 1, 32, 32 }, 2));
        Assert.Throws<ArgumentException>(() => model.Train(Pattern(1, 3, 32, 32), Labels(new[] { 1, 32, 32 }, 2, 2.0)));
    }

    // ---- MedNeXt and U-Mamba train with nnU-Net's deep-supervised Dice + cross-entropy, as their trainers do ----

    [Fact]
    public void MedNeXt_DefaultObjective_IsTheDeepSupervisedNnUNetLoss()
    {
        var model = new MedNeXt<double>(Architecture(32, 32, 1, 3),
            options: new MedNeXtOptions { NumClasses = 3, ModelSize = MedNeXtModelSize.Small, SpatialDimensions = 2 });
        var loss = Assert.IsType<NnUNetDiceCrossEntropyLoss<double>>(model.DefaultLossFunction);
        Assert.Equal(2, loss.SpatialDims);
        Assert.True(loss.BatchDice);
        var input = Pattern(2, 1, 32, 32);
        var labels = Labels(new[] { 2, 1, 32, 32 }, 3);
        var outputs = model.Network.ForwardDeepSupervision(input);
        Assert.Equal(5, outputs.Count);
        double expected = loss.DeepSupervised(outputs, labels).ToArray()[0];
        double objective = ((ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(input, labels);
        Assert.Equal(expected, objective, 12);
        // Deep supervision changes the value: the full-resolution term alone differs.
        Assert.NotEqual(loss.ComputeTapeLoss(outputs[0], labels).ToArray()[0], objective, 6);
        Assert.Throws<ArgumentException>(() => model.Train(input, Labels(new[] { 2, 1, 32, 32 }, 3, 3.0)));
    }

    [Theory]
    [InlineData(UMambaVariant.Bot)]
    [InlineData(UMambaVariant.Enc)]
    public void UMamba_DefaultObjective_IsTheDeepSupervisedNnUNetLoss(UMambaVariant variant)
    {
        var model = new UMamba<double>(Architecture(32, 32, 1, 3),
            options: new UMambaOptions { NumClasses = 3, Variant = variant, SpatialDimensions = 2 });
        var loss = Assert.IsType<NnUNetDiceCrossEntropyLoss<double>>(model.DefaultLossFunction);
        var input = Pattern(2, 1, 32, 32);
        var labels = Labels(new[] { 2, 1, 32, 32 }, 3);
        var outputs = model.Network.ForwardDeepSupervision(input);
        Assert.True(outputs.Count > 1);
        double expected = loss.DeepSupervised(outputs, labels).ToArray()[0];
        Assert.Equal(expected, ((ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(input, labels), 12);
        Assert.Throws<ArgumentException>(() => model.Train(input, Labels(new[] { 2, 1, 32, 32 }, 3, -1.0)));
    }
}

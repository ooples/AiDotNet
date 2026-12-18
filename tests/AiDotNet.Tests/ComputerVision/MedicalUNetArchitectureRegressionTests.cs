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

    // double.IsFinite is not available on .NET Framework.
    private static bool IsFinite(double v) => !double.IsNaN(v) && !double.IsInfinity(v);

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

    // ---- Review fixes: scoring checks labels, volumes and slices are dispatched by the network's dimensionality ----

    [Fact]
    public void NnUNetLoss_ScoringAMaskDirectly_RejectsLabelsThatNameNoClass()
    {
        var loss = new NnUNetDiceCrossEntropyLoss<double>(2, 2);
        var logits = Pattern(1, 2, 4, 4);
        Assert.ThrowsAny<ArgumentException>(() => loss.ComputeTapeLoss(logits, Labels(new[] { 1, 4, 4 }, 2, 2.0)));
        var model = new NnUNet<double>(Architecture(32, 32, 1, 2),
            options: new NnUNetOptions { NumClasses = 2, ModelSize = NnUNetModelSize.UNet2D });
        Assert.ThrowsAny<ArgumentException>(() =>
            ((ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(Pattern(1, 1, 32, 32), Labels(new[] { 1, 32, 32 }, 2, 2.0)));
        Assert.True(IsFinite(loss.ComputeTapeLoss(logits, Labels(new[] { 1, 4, 4 }, 2)).ToArray()[0]));
    }

    [Fact]
    public void ChannelwiseDice_RejectsLabelsThatNameNoChannel_AndAcceptsTheIgnoredLabel()
    {
        var prediction = Pattern(1, 2, 1, 2);
        var loss = new ChannelwiseDiceLoss<double>(ignoreIndex: 255);
        Assert.ThrowsAny<ArgumentException>(() => loss.ComputeTapeLoss(prediction, new Tensor<double>(new[] { 2.0, 0.0 }, new[] { 1, 1, 2 })));
        Assert.True(IsFinite(loss.ComputeTapeLoss(prediction, new Tensor<double>(new[] { 255.0, 1.0 }, new[] { 1, 1, 2 })).ToArray()[0]));
        // A dense target of the prediction's shape holds no labels and is not checked.
        Assert.True(IsFinite(loss.ComputeTapeLoss(prediction, Pattern(1, 2, 1, 2)).ToArray()[0]));
    }

    [Fact]
    public void ViMUNet_CustomLossWithIgnoreIndex_TrainsOnOneImageAndItsUnbatchedLabels()
    {
        var model = new ViMUNet<double>(Architecture(32, 32, 3, 3), lossFunction: new MeanSquaredErrorLoss<double>(),
            options: new ViMUNetOptions { NumClasses = 3, IgnoreIndex = 255 });
        var labels = Labels(new[] { 32, 32 }, 3, 255.0);
        var image = Pattern(3, 32, 32);
        var before = model.Predict(image).ToArray();
        model.Train(image, labels);
        Assert.NotEqual(before, model.Predict(image).ToArray());
        Assert.ThrowsAny<ArgumentException>(() => model.Train(image, Labels(new[] { 32, 32 }, 3, 3.0)));
    }

    [Fact]
    public void VolumeResult_DecodesOneLogitPerVoxelAsABinaryMask()
    {
        var logits = new Tensor<double>(new[] { 2.0, -2.0, 0.5 }, new[] { 1, 1, 1, 3 });
        var result = MedicalUNetIO<double>.VolumeResult(logits);
        Assert.Equal(new[] { 1.0, 0.0, 1.0 }, result.Labels.ToArray());
        Assert.Equal(new[] { 2, 1, 1, 3 }, result.Probabilities.Shape.ToArray());
        double p = 1 / (1 + Math.Exp(-2.0));
        var probabilities = result.Probabilities.ToArray();
        Assert.Equal(1 - p, probabilities[0], 12);
        Assert.Equal(p, probabilities[3], 12);
        Assert.Equal(1 - p, probabilities[4], 12);
        Assert.ThrowsAny<ArgumentException>(() => MedicalUNetIO<double>.VolumeResult(Pattern(1, 2, 1, 1, 3)));
    }

    [Fact]
    public void ThreeDimensionalNetworks_SegmentOnlyOneVolume_AndReportNoSliceSupport()
    {
        var volumeModel = new NnUNet<double>(Architecture(16, 16, 1, 2), options: new NnUNetOptions { NumClasses = 2 });
        Assert.False(volumeModel.Supports2D);
        Assert.ThrowsAny<ArgumentException>(() => volumeModel.SegmentVolume(Pattern(2, 1, 16, 16, 16)));
        Assert.Equal(new[] { 16, 16, 16 }, volumeModel.SegmentVolume(Pattern(1, 16, 16, 16)).Labels.Shape.ToArray());
        Assert.True(new NnUNet<double>(Architecture(32, 32, 1, 2),
            options: new NnUNetOptions { NumClasses = 2, ModelSize = NnUNetModelSize.UNet2D }).Supports2D);
        Assert.False(new MedNeXt<double>(Architecture(16, 16, 1, 2), options: new MedNeXtOptions { NumClasses = 2 }).Supports2D);
        Assert.False(new UMamba<double>(Architecture(16, 16, 1, 2), options: new UMambaOptions { NumClasses = 2 }).Supports2D);
    }

    [Fact]
    public void ChangingTheOptionsAfterConstruction_KeepsTheBuiltDimensionality()
    {
        var options = new MedNeXtOptions { NumClasses = 2, ModelSize = MedNeXtModelSize.Small, SpatialDimensions = 2 };
        var model = new MedNeXt<double>(Architecture(32, 32, 1, 2), options: options);
        options.SpatialDimensions = 3;
        Assert.Equal(new[] { 2, 32, 32 }, model.Predict(Pattern(1, 32, 32)).Shape.ToArray());
        Assert.True(model.Supports2D);
    }

    [Fact]
    public void NetworksWithoutDropout_RejectADropRate()
    {
        Assert.ThrowsAny<ArgumentException>(() => new NnUNetOptions { DropRate = 0.5 }.Validate());
        Assert.ThrowsAny<ArgumentException>(() => new MedNeXtOptions { DropRate = 0.5 }.Validate());
        Assert.ThrowsAny<ArgumentException>(() => new UMambaOptions { DropRate = 0.5 }.Validate());
        Assert.ThrowsAny<ArgumentException>(() => new NnUNet<double>(Architecture(32, 32, 1, 2),
            options: new NnUNetOptions { NumClasses = 2, ModelSize = NnUNetModelSize.UNet2D, DropRate = 0.5 }));
    }

    [Fact]
    public void OnnxConstructors_RejectInvalidOptionsBeforeOpeningTheExport()
    {
        // The path does not exist: an options error proves the options were checked before the session was opened.
        string missing = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".onnx");
        var architecture = Architecture(32, 32, 1, 2);
        Assert.ThrowsAny<ArgumentException>(() => new NnUNet<double>(architecture, missing, new NnUNetOptions { NumClasses = 0 }));
        Assert.ThrowsAny<ArgumentException>(() => new MedNeXt<double>(architecture, missing, new MedNeXtOptions { SpatialDimensions = 4 }));
        Assert.ThrowsAny<ArgumentException>(() => new UMamba<double>(architecture, missing, new UMambaOptions { SpatialDimensions = 4 }));
        Assert.ThrowsAny<ArgumentException>(() => new ViMUNet<double>(architecture, missing, new ViMUNetOptions { NumClasses = 0 }));
    }

    [Fact]
    public void MedNeXt3D_SaveAndLoad_RestoresItsDepthwiseConvolutionsAndPredictions()
    {
        var options = new MedNeXtOptions { NumClasses = 2, ModelSize = MedNeXtModelSize.Small, SpatialDimensions = 3 };
        var model = new MedNeXt<double>(Architecture(16, 16, 1, 2), options: options);
        Assert.Contains(model.Layers, l => l is DepthwiseConv3DLayer<double>);
        var volume = Pattern(1, 16, 16, 16);
        model.Train(Pattern(1, 1, 16, 16, 16), Labels(new[] { 1, 16, 16, 16 }, 2));
        var expected = model.Predict(volume).ToArray();
        var restored = new MedNeXt<double>(Architecture(16, 16, 1, 2), options: new MedNeXtOptions(options));
        Assert.NotEqual(expected, restored.Predict(volume).ToArray());
        restored.Deserialize(model.Serialize());
        Assert.Equal(expected, restored.Predict(volume).ToArray());
    }
}

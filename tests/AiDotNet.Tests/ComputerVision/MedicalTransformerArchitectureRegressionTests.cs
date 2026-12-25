using System;
using System.IO;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Diffusion;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Regression tests for the medical transformer segmentation models (#3064 stage 3): targets are checked and
/// normalized, Swin UNETR keeps its construction-time settings, restores keep the graph and the weights in step, and
/// the numerical guards hold.
/// </summary>
public class MedicalTransformerArchitectureRegressionTests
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

    private static AiDotNet.Tensors.Engines.IEngine Engine => AiDotNet.Tensors.Engines.AiDotNetEngine.Current;

    // ---- target checks ----

    [Fact]
    public void TransUNet_RejectsLabelsThatNameNoClass()
    {
        var model = new TransUNet<double>(Architecture(32, 32, 1, 3),
            options: new TransUNetOptions { NumClasses = 3, HiddenSize = 32, TransformerLayers = 1, AttentionHeads = 4, MlpSize = 64 });
        Assert.Throws<ArgumentException>(() => model.Train(Pattern(1, 1, 32, 32), Labels(new[] { 1, 32, 32 }, 3, 3.0)));
        model.Train(Pattern(1, 1, 32, 32), Labels(new[] { 1, 32, 32 }, 3));
    }

    [Fact]
    public void SwinUNETR_NormalizesSingleImageTargets_AndRejectsLabelsThatNameNoClass()
    {
        var model = new SwinUNETR<double>(Architecture(32, 32, 1, 3),
            options: new SwinUNETROptions { NumClasses = 3, ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 2 });
        // A batched image with an unbatched mask, and an unbatched image with a batched one-hot mask.
        model.Train(Pattern(1, 1, 32, 32), Labels(new[] { 32, 32 }, 3));
        var oneHot = SegmentationTargets.OneHot(Engine, new[] { 1, 3, 32, 32 }, Labels(new[] { 1, 32, 32 }, 3));
        model.Train(Pattern(1, 32, 32), oneHot);
        Assert.Throws<ArgumentException>(() => model.Train(Pattern(1, 1, 32, 32), Labels(new[] { 1, 32, 32 }, 3, 3.0)));
    }

    // ---- SwinUNETR's construction-time settings ----

    [Fact]
    public void SwinUNETR_KeepsItsSpatialDimensions_AndReportsSliceSupport()
    {
        var options = new SwinUNETROptions { NumClasses = 2, ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 2 };
        var model = new SwinUNETR<double>(Architecture(32, 32, 1, 2), options: options);
        options.SpatialDimensions = 3;
        Assert.True(model.Supports2D);
        Assert.Equal(new[] { 2, 32, 32 }, model.Predict(Pattern(1, 32, 32)).Shape.ToArray());
        var volumeModel = new SwinUNETR<double>(Architecture(32, 32, 1, 2), options: options);
        Assert.False(volumeModel.Supports2D);
    }

    [Fact]
    public void SwinUNETR_ParametersAreAllThereBeforeTheFirstForward()
    {
        var model = new SwinUNETR<double>(Architecture(32, 32, 1, 2),
            options: new SwinUNETROptions { NumClasses = 2, ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 2 });
        long before = model.GetParameters().Length;
        model.Predict(Pattern(1, 1, 32, 32));
        Assert.Equal(model.GetParameters().Length, before);
        Assert.True(model.Layers.OfType<DenseLayer<double>>().All(d => d.GetWeights().Length > 0));
    }

    [Fact]
    public void SwinUNETR_KeepsOnlyTheCurrentSizesMasks()
    {
        var model = new SwinUNETR<double>(Architecture(64, 64, 1, 2),
            options: new SwinUNETROptions { NumClasses = 2, ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 2 });
        model.Predict(Pattern(1, 1, 64, 64));
        int alone = model.Network.CachedMaskCount;
        model.Predict(Pattern(1, 1, 32, 32));
        model.Predict(Pattern(1, 1, 64, 64));
        Assert.Equal(alone, model.Network.CachedMaskCount);
    }

    [Fact]
    public void SwinUNETR_SegmentVolumeTakesOneVolume()
    {
        var model = new SwinUNETR<double>(Architecture(32, 32, 1, 2),
            options: new SwinUNETROptions { NumClasses = 2, ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 3 });
        var result = model.SegmentVolume(Pattern(1, 1, 32, 32, 32));
        Assert.Equal(new[] { 32, 32, 32 }, result.Labels.Shape.ToArray());
        Assert.Equal(new[] { 2, 32, 32, 32 }, result.Probabilities.Shape.ToArray());
        Assert.Throws<ArgumentException>(() => model.SegmentVolume(Pattern(2, 1, 32, 32, 32)));
    }

    // ---- restores ----

    [Fact]
    public void TransUNet_RestoreRunsTheRestoredWeights_AndRejectsAnotherDepth()
    {
        TransUNet<double> Build(int depth, int seed) => new(Architecture(32, 32, 1, 3),
            options: new TransUNetOptions { NumClasses = 3, HiddenSize = 32, TransformerLayers = depth, AttentionHeads = 4, MlpSize = 64, Seed = seed });
        var input = Pattern(1, 1, 32, 32);
        var source = Build(2, 1);
        var expected = source.Predict(input).ToArray();
        var saved = source.Serialize();

        var target = Build(2, 2);
        Assert.NotEqual(expected, target.Predict(input).ToArray());
        target.Deserialize(saved);
        Assert.Equal(expected, target.Predict(input).ToArray());

        Assert.Throws<InvalidDataException>(() => Build(1, 3).Deserialize(saved));
    }

    // ---- numerical guards ----

    [Fact]
    public void UniverSegDice_IsFiniteForAnEmptySuppressedChannel()
    {
        var logits = new Tensor<float>(Enumerable.Repeat(-100f, 2 * 8 * 8).ToArray(), new[] { 1, 2, 8, 8 });
        var target = new Tensor<float>(new[] { 1, 2, 8, 8 });
        for (int i = 0; i < 64; i++) target[i] = 1f;
        float loss = new UniverSegSoftDiceLoss<float>().ComputeTapeLoss(logits, target).ToArray()[0];
        Assert.False(float.IsNaN(loss) || float.IsInfinity(loss), $"The loss is {loss}.");
        // Channel 0 misses its whole foreground (Dice ~0); channel 1 is empty and suppressed (Dice 0 under the floor).
        Assert.InRange(loss, 0.99f, 1.0f);
    }

    [Fact]
    public void SpatialConvolution_InitializesLikePyTorch()
    {
        var layer = new SpatialConvolutionLayer<double>(2, 2, 4, 3);
        double bound = 1.0 / Math.Sqrt(2 * 3 * 3);
        var parameters = layer.GetTrainableParameters().ToList();
        var weights = parameters[0].ToArray();
        var biases = parameters[1].ToArray();
        Assert.Equal(4 * 2 * 9, weights.Length);
        Assert.Equal(4, biases.Length);
        Assert.All(weights.Concat(biases), v => Assert.InRange(v, -bound, bound));
        Assert.Contains(biases, v => v != 0);
        // Uniform on [-b, b]: the mean square is b^2 / 3, far from a Xavier normal's 2 / (fan_in + fan_out).
        double meanSquare = weights.Average(v => v * v);
        Assert.InRange(meanSquare, bound * bound / 6, bound * bound / 2);
    }

    [Fact]
    public void SwinUNETR_RejectsACheckpointOfTheOtherSpatialDimensions()
    {
        SwinUNETR<double> Build(int dims) => new(Architecture(32, 32, 1, 2),
            options: new SwinUNETROptions { NumClasses = 2, ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = dims });
        var saved = Build(2).Serialize();
        Assert.Throws<InvalidDataException>(() => Build(3).Deserialize(saved));
        var image = Pattern(1, 1, 32, 32);
        var restored = Build(2);
        restored.Deserialize(saved);
        Assert.Equal(new[] { 1, 2, 32, 32 }, restored.Predict(image).Shape.ToArray());
    }

    [Fact]
    public void SpatialDimensions_StayAsBuilt_WhenTheReportedOptionsChange()
    {
        var model = new SwinUNETR<double>(Architecture(32, 32, 1, 2),
            options: new SwinUNETROptions { NumClasses = 2, ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 2 });
        ((SwinUNETROptions)model.GetOptions()).SpatialDimensions = 3;
        Assert.True(model.Supports2D);
        Assert.Equal(new[] { 2, 32, 32 }, model.Predict(Pattern(1, 32, 32)).Shape.ToArray());
    }

    // Shape settings are read only when the network is built, so changing them in the reported options must not reach a
    // copy or a saved model.
    private static void AssertCopiesKeepTheBuiltNetwork(NeuralNetworkBase<double> model, NeuralNetworkBase<double> target,
        Tensor<double> input, Action changeReportedOptions)
    {
        model.Predict(input);
        changeReportedOptions();
        var expected = model.Predict(input);
        void Same(Tensor<double> actual)
        {
            Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
            Assert.Equal(expected.ToArray(), actual.ToArray());
        }

        var deep = model.DeepCopy();
        Same(deep.Predict(input));
        Same(model.Clone().Predict(input));
        Same(((NeuralNetworkBase<double>)deep).DeepCopy().Predict(input));
        target.Deserialize(model.Serialize());
        Same(target.Predict(input));
    }

    [Fact]
    public void SwinUNETR_CopiesKeepTheBuiltNetwork_WhenTheReportedOptionsChange()
    {
        SwinUNETR<double> Build(int seed) => new(Architecture(32, 32, 1, 2),
            options: new SwinUNETROptions { NumClasses = 2, ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 2, Seed = seed });
        var model = Build(1);
        var options = (SwinUNETROptions)model.GetOptions();
        AssertCopiesKeepTheBuiltNetwork(model, Build(2), Pattern(1, 1, 32, 32), () =>
        {
            options.SpatialDimensions = 3;
            options.ModelSize = SwinUNETRModelSize.Small;
        });
        var copy = (SwinUNETR<double>)model.DeepCopy();
        Assert.True(copy.Supports2D);
        Assert.Equal(3, ((SwinUNETROptions)copy.GetOptions()).SpatialDimensions);
    }

    [Fact]
    public void TransUNet_CopiesKeepTheBuiltNetwork_WhenTheReportedOptionsChange()
    {
        TransUNet<double> Build(int seed) => new(Architecture(32, 32, 1, 3),
            options: new TransUNetOptions { NumClasses = 3, HiddenSize = 32, TransformerLayers = 1, AttentionHeads = 4, MlpSize = 64, Seed = seed });
        var model = Build(1);
        var options = (TransUNetOptions)model.GetOptions();
        AssertCopiesKeepTheBuiltNetwork(model, Build(2), Pattern(1, 1, 32, 32), () =>
        {
            options.HiddenSize = 64;
            options.TransformerLayers = 2;
        });
    }

    [Fact]
    public void UniverSeg_CopiesKeepTheBuiltNetwork_WhenTheReportedOptionsChange()
    {
        UniverSeg<double> Build(int seed) => new(Architecture(8, 8, 1, 1),
            options: new UniverSegOptions { NumClasses = 1, EncoderFeatures = new[] { 4, 4 }, DecoderFeatures = new[] { 4 }, Seed = seed });
        var model = Build(1);
        model.SetSupportSet(Pattern(2, 1, 8, 8), Labels(new[] { 2, 8, 8 }, 2));
        var options = (UniverSegOptions)model.GetOptions();
        AssertCopiesKeepTheBuiltNetwork(model, Build(2), Pattern(1, 1, 8, 8), () =>
        {
            options.EncoderFeatures = new[] { 8, 8, 8 };
            options.DecoderFeatures = new[] { 8, 8 };
        });
    }

    // ---- MedSegDiff-V2 ----

    [Fact]
    public void MedSegDiffV2_CopiesKeepTheBuiltNetwork_AndTheCurrentEnsembleSize()
    {
        MedSegDiffV2<double> Build(int ensemble) => new(Architecture(32, 32, 3, 1), options: new MedSegDiffV2Options
        {
            NumClasses = 1, ModelChannels = 32, ChannelMultipliers = new[] { 1, 2 }, ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = ensemble,
        });
        var model = Build(1);
        var options = (MedSegDiffV2Options)model.GetOptions();
        // The width was used once, to build the network; the ensemble size is read by every prediction, so copies follow it.
        AssertCopiesKeepTheBuiltNetwork(model, Build(2), Pattern(1, 3, 32, 32), () =>
        {
            options.ModelChannels = 64;
            options.EnsembleSize = 2;
        });
    }

    [Fact]
    public void MedSegDiffV2_AttentionLevelsFollowThePaddedSide()
    {
        var options = new MedSegDiffV2Options { NumClasses = 1, ModelChannels = 32, ChannelMultipliers = new[] { 1, 2 }, AttentionResolutions = new[] { 16 } };
        // A 31-pixel side is zero-padded to 32, so attention runs on the 16-pixel level in both.
        Assert.Equal(new[] { 2 }, MedSegDiffV2Settings.Configuration(options, 3, 1, 32, 0.0).AttentionRates);
        Assert.Equal(new[] { 2 }, MedSegDiffV2Settings.Configuration(options, 3, 1, 31, 0.0).AttentionRates);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MedSegDiffV2_NamesAnInvalidEnsembleSizeSetAfterBuilding(bool diffusionVariant)
    {
        var architecture = Architecture(32, 32, 3, 1);
        NeuralNetworkBase<double> model;
        if (diffusionVariant)
        {
            var segmentation = new MedSegDiffV2Segmentation<double>(architecture, options: new MedSegDiffV2SegmentationOptions
            {
                NumClasses = 1, ModelChannels = 32, ChannelMultipliers = new[] { 1, 2 }, ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = 1,
            });
            ((MedSegDiffV2SegmentationOptions)segmentation.GetOptions()).EnsembleSize = 0;
            model = segmentation;
        }
        else
        {
            var medical = new MedSegDiffV2<double>(architecture, options: new MedSegDiffV2Options
            {
                NumClasses = 1, ModelChannels = 32, ChannelMultipliers = new[] { 1, 2 }, ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = 1,
            });
            ((MedSegDiffV2Options)medical.GetOptions()).EnsembleSize = 0;
            model = medical;
        }

        var error = Assert.Throws<ArgumentException>(() => model.Predict(Pattern(1, 3, 32, 32)));
        Assert.Contains("EnsembleSize", error.Message);
    }

    [Fact]
    public void MedSegDiffV2_RejectsClassMapsThatNameNoClass_AndTooFewSteps()
    {
        var architecture = Architecture(32, 32, 3, 3);
        var options = new MedSegDiffV2Options { NumClasses = 3, ModelChannels = 32, ChannelMultipliers = new[] { 1, 2 }, ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = 1 };
        var model = new MedSegDiffV2<double>(architecture, options: options);
        Assert.Throws<ArgumentException>(() => model.Train(Pattern(1, 3, 32, 32), Labels(new[] { 1, 32, 32 }, 3, 3.0)));
        Assert.Throws<ArgumentException>(() => model.Train(Pattern(1, 3, 32, 32), Labels(new[] { 1, 32, 32 }, 3, 0.5)));
        model.Train(Pattern(1, 3, 32, 32), Labels(new[] { 1, 32, 32 }, 3));
        // The linear schedule ends at beta = 20 / steps: 20 steps end at 1, which empties alphas_cumprod.
        Assert.Throws<ArgumentException>(() => new MedSegDiffV2Options { DiffusionSteps = 20 }.Validate());
    }

    [Fact]
    public void SpatialConvolution_DescribesItsVolumeAndTransposedOutputs()
    {
        Assert.Equal(5, new SpatialConvolutionLayer<double>(3, 2, 4, 3, padding: 1).OutputAxesFor(5)?.Count);
        Assert.Equal(4, new SpatialConvolutionLayer<double>(2, 2, 4, 2, stride: 2, transposed: true).OutputAxesFor(4)?.Count);
        Assert.Null(new SpatialConvolutionLayer<double>(2, 2, 4, 3).OutputAxesFor(5));
    }
}

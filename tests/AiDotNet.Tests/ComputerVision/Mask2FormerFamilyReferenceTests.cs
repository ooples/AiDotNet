using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation.Panoptic;
using AiDotNet.ComputerVision.Segmentation.Video;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// The models built on the shared Mask2Former network (backbone, MSDeformAttn pixel decoder, masked-attention
/// transformer decoder): the paper configurations' parameter counts against the published ones, the analytic count
/// against the built network on reduced configurations, the output shape, and one training step.
/// </summary>
public class Mask2FormerFamilyReferenceTests
{
    private const int Size = 32;
    private const int Classes = 3;

    private static NeuralNetworkArchitecture<double> Architecture(params ILayer<double>[] layers) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.ImageSegmentation,
        inputHeight: Size, inputWidth: Size, inputDepth: 3, outputSize: Classes, layers: layers.Length == 0 ? null : layers.ToList());

    private static Mask2FormerNetworkConfiguration Tiny(MultiScaleBackboneConfiguration backbone) => new()
    {
        Backbone = backbone,
        Dim = 16,
        EncoderLayers = 2,
        EncoderFeedForward = 24,
        FeedForward = 32,
        DecoderLayers = 3,
        Queries = 5,
        Classes = Classes,
    };

    private static MultiScaleBackboneConfiguration TinySwin()
        => MultiScaleBackboneConfiguration.Swin(8, new[] { 1, 1, 2, 1 }, new[] { 1, 2, 2, 4 }, 2, Size, Size, 0.0);

    // The smallest torchvision ResNet the library's backbone builds (basic blocks 2, 2, 2, 2).
    private static MultiScaleBackboneConfiguration TinyResNet() => MultiScaleBackboneConfiguration.ResNet(new[] { 2, 2, 2, 2 }, bottleneck: false);

    private static Tensor<double> Image(int seed)
    {
        var random = new Random(seed);
        var x = new Tensor<double>(new[] { 1, 3, Size, Size });
        for (int i = 0; i < x.Length; i++) x[i] = random.NextDouble() * 2 - 1;
        return x;
    }

    /// <summary>A one-hot target: left half class 0, right half class 1, a bottom band class 2.</summary>
    private static Tensor<double> Target()
    {
        var y = new Tensor<double>(new[] { 1, Classes, Size, Size });
        for (int r = 0; r < Size; r++)
            for (int c = 0; c < Size; c++)
                y[0, r >= 3 * Size / 4 ? 2 : c < Size / 2 ? 0 : 1, r, c] = 1;
        return y;
    }

    private static void AssertTrainingStepMoves(Func<Tensor<double>, Tensor<double>> predict, Action<Tensor<double>, Tensor<double>> train)
    {
        var x = Image(3);
        var before = predict(x).ToArray();
        Assert.All(before, v => Assert.True((!double.IsNaN(v) && !double.IsInfinity(v))));
        train(x, Target());
        var after = predict(x).ToArray();
        Assert.All(after, v => Assert.True((!double.IsNaN(v) && !double.IsInfinity(v))));
        Assert.True(before.Zip(after, (a, b) => Math.Abs(a - b)).Max() > 1e-9, "The training step left the prediction unchanged.");
    }

    [Theory]
    [InlineData(Mask2FormerModelSize.R50, 100, 44.0)]
    [InlineData(Mask2FormerModelSize.R101, 100, 63.0)]
    [InlineData(Mask2FormerModelSize.SwinTiny, 100, 47.0)]
    [InlineData(Mask2FormerModelSize.SwinSmall, 100, 69.0)]
    [InlineData(Mask2FormerModelSize.SwinBase, 100, 107.0)]
    [InlineData(Mask2FormerModelSize.SwinLarge, 200, 216.0)]
    public void Mask2Former_PaperConfiguration_MatchesThePublishedParameterCount(Mask2FormerModelSize size, int queries, double millions)
    {
        // Cheng et al. 2022, Table 1 (COCO panoptic, 133 classes): #params of every backbone.
        long count = Mask2Former<double>.PaperConfiguration(size, 133, queries, 512, 512).ParameterCount();
        Assert.InRange(count / 1e6, millions - 0.5, millions + 0.5);
    }

    [Fact]
    public void Mask2Former_SwinTinyPaperConfiguration_HasTheExactReferenceCount()
    {
        // facebookresearch/Mask2Former maskformer2_swin_tiny_bs16_50ep (COCO panoptic): D2SwinTransformer 27,520,698,
        // MSDeformAttnPixelDecoder 5,421,504 and MultiScaleMaskedTransformerDecoder 14,493,062.
        var c = Mask2Former<double>.PaperConfiguration(Mask2FormerModelSize.SwinTiny, 133, 100, 512, 512);
        Assert.Equal(27_520_698, c.Backbone.ParameterCount());
        Assert.Equal(5_421_504, c.PixelDecoderParameterCount());
        Assert.Equal(14_493_062, c.DecoderSpec.ParameterCount());
        Assert.Equal(23_508_032, MultiScaleBackboneConfiguration.ResNet(new[] { 3, 4, 6, 3 }).ParameterCount()); // torchvision R50 without fc
        Assert.Equal(11_176_512, MultiScaleBackboneConfiguration.ResNet(new[] { 2, 2, 2, 2 }, bottleneck: false).ParameterCount()); // R18 without fc
    }

    [Fact]
    public void OneFormer_PaperConfiguration_MatchesThePublishedParameterCount()
    {
        // Jain et al. 2023, Table 2 (ADE20K): OneFormer Swin-L 219M (250 queries, 150 classes).
        long count = OneFormerNetwork<double>.ParameterCount(OneFormer<double>.PaperConfiguration(150, 250, 512, 512));
        Assert.InRange(count / 1e6, 218.5, 219.5);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Mask2Former_TinyConfiguration_CountShapeAndTrainingStep(bool resnet)
    {
        var configuration = Tiny(resnet ? TinyResNet() : TinySwin());
        var model = new Mask2Former<double>(Architecture(), options: new Mask2FormerOptions
        {
            NumClasses = Classes,
            NumQueries = configuration.Queries,
            ArchitectureOverride = configuration,
            Seed = 7,
        });
        // The library's BatchNorm layers keep their running statistics in the parameter vector (PyTorch buffers).
        Assert.Equal(configuration.ParameterCount() + configuration.BatchNormStatistics(), model.GetParameterCount());

        var output = model.Predict(Image(1));
        Assert.Equal(new[] { 1, Classes, Size, Size }, output.Shape.ToArray());
        AssertTrainingStepMoves(model.Predict, (x, y) => model.Train(x, y));
    }

    [Fact]
    public void Mask2Former_SemanticInference_IsTheQueryMixtureOfClassProbabilitiesAndMasks()
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        // Two queries, two classes (+ no-object), a 1 x 2 mask grid read at the same size.
        var classLogits = new Tensor<double>(new[] { 1, 2, 3 }, new Vector<double>(new[] { 1.0, 0.0, -1.0, 0.0, 2.0, 0.5 }));
        var maskLogits = new Tensor<double>(new[] { 1, 2, 2 }, new Vector<double>(new[] { 0.3, -1.2, 2.0, 0.1 }));
        var scores = Mask2FormerNetwork<double>.SemanticInference(engine, new Mask2FormerPrediction<double>(maskLogits, classLogits, 1, 2), 1, 2);
        Assert.Equal(new[] { 1, 2, 1, 2 }, scores.Shape.ToArray());
        static double[] Softmax(params double[] v) { var e = v.Select(Math.Exp).ToArray(); double s = e.Sum(); return e.Select(x => x / s).ToArray(); }
        static double Sigmoid(double v) => 1 / (1 + Math.Exp(-v));
        var p0 = Softmax(1.0, 0.0, -1.0);
        var p1 = Softmax(0.0, 2.0, 0.5);
        double[] m0 = { Sigmoid(0.3), Sigmoid(-1.2) }, m1 = { Sigmoid(2.0), Sigmoid(0.1) };
        for (int k = 0; k < 2; k++)
            for (int x = 0; x < 2; x++)
                Assert.Equal(p0[k] * m0[x] + p1[k] * m1[x], scores[0, k, 0, x], 12);
    }

    [Fact]
    public void StagingALegacyPayload_RejectsMissingLayoutsWithoutInvokingMigrations()
    {
        var state = new AiDotNet.Models.ModelStateRegistry<double>();
        bool migrated = false;
        state.DeclareLayoutVersion("segmentation", 1, _ => migrated = true);
        state.RefuseLayoutsBelow("segmentation", 1, version => $"unsupported layout {version}");
        var saved = AiDotNet.Models.ModelStateEnvelope.AppendOwned(state, Array.Empty<byte>());
        var invalidLength = (byte[])saved.Clone();
        BitConverter.GetBytes(-1).CopyTo(invalidLength, invalidLength.Length - 8);
        foreach (var file in new[] { Array.Empty<byte>(), new byte[16], invalidLength })
        {
            var error = Assert.Throws<System.IO.InvalidDataException>(() =>
                AiDotNet.Models.ModelStateEnvelope.Stage(state, file, out _, out _, out _));
            Assert.Contains("unsupported layout 0", error.Message);
            Assert.False(migrated);
        }
    }

    [Fact]
    public void Mask2Former_LegacyLayoutCheckpoint_IsRefusedBeforeTheModelChanges()
    {
        var configuration = Tiny(TinySwin());
        Mask2Former<double> Build(int seed) => new Mask2Former<double>(Architecture(), options: new Mask2FormerOptions
        {
            NumClasses = Classes,
            NumQueries = configuration.Queries,
            ArchitectureOverride = configuration,
            Seed = seed,
        });
        using var saved = Build(7);
        using var destination = Build(11);
        var image = Image(3);
        var prediction = destination.Predict(image);
        var parameters = destination.GetParameters().ToArray();
        int layers = destination.Layers.Count;

        // The earlier sequential releases wrote no layout entry: a payload without a declared-state block, and one
        // whose block lacks the entry (count 0), both read as layout version 0.
        var current = saved.Serialize();
        int blockLength = BitConverter.ToInt32(current, current.Length - 8);
        var inner = current.Take(current.Length - 8 - blockLength).ToArray();
        var magic = current.Skip(current.Length - 4).ToArray();
        var withoutBlock = inner;
        var withoutEntry = inner.Concat(BitConverter.GetBytes(0)).Concat(BitConverter.GetBytes(4)).Concat(magic).ToArray();

        foreach (var legacy in new[] { withoutBlock, withoutEntry })
        {
            var error = Assert.Throws<System.IO.InvalidDataException>(() => destination.Deserialize(legacy));
            Assert.Contains("saved by AiDotNet 0.237.1 or earlier", error.Message);
            Assert.Contains("layout version 0", error.Message);
            Assert.Contains("train the model again with this release", error.Message);
            Assert.Equal(layers, destination.Layers.Count);
            Assert.Equal(parameters, destination.GetParameters().ToArray());
            Assert.Equal(prediction.ToArray(), destination.Predict(image).ToArray());
        }

        // A current checkpoint still loads after the refusals.
        destination.Deserialize(current);
        Assert.Equal(saved.Predict(image).ToArray(), destination.Predict(image).ToArray());
    }

    /// <summary>The attention masks and reference points kept between predictions must still hold their values the next time.</summary>
    [Fact]
    public void Mask2Former_PredictingAgain_GivesTheSameAnswer()
    {
        var configuration = Tiny(TinySwin());
        var model = new Mask2Former<double>(Architecture(), options: new Mask2FormerOptions
        {
            NumClasses = Classes,
            NumQueries = configuration.Queries,
            ArchitectureOverride = configuration,
            Seed = 7,
        });
        var x = Image(3);
        var first = model.Predict(x).ToArray();
        Assert.Equal(first, model.Predict(x).ToArray());
        Assert.Equal(first, model.Predict(x).ToArray());
    }

    [Fact]
    public void Mask2Former_DeclaredObjective_IsTheSetPredictionLossTrainDescends()
    {
        var configuration = Tiny(TinySwin());
        Mask2Former<double> Build() => new Mask2Former<double>(Architecture(), options: new Mask2FormerOptions
        {
            NumClasses = Classes,
            NumQueries = configuration.Queries,
            ArchitectureOverride = configuration,
            Seed = 7,
        });
        var model = Build();
        var twin = Build();
        var objective = (AiDotNet.Interfaces.ITrainingObjectiveProvider<double>)model;
        var x = Image(3);
        var y = Target();
        model.SetTrainingMode(false);
        twin.SetTrainingMode(false);
        double before = objective.EvaluateTrainingObjective(x, y);
        // The loss samples its mask points from the model's seeded generator, so an identical model's first loss is equal.
        Assert.Equal(twin.SetPredictionLoss(x, y).ToArray()[0], before, 12);
        // The set loss sums the class CE, BCE and Dice of every prediction: far above a per-pixel CE of the inference.
        Assert.True(before > Math.Log(Classes + 1), $"The set-prediction objective {before} is below one class CE term.");

        for (int step = 0; step < 5; step++) model.Train(x, y);
        model.SetTrainingMode(false);
        double after = objective.EvaluateTrainingObjective(x, y);
        Assert.True(after < before, $"Training did not lower the declared objective ({before} -> {after}).");
    }

    [Fact]
    public void Mask2Former_EvaluatingTheObjectiveBetweenSteps_LeavesTheTrainingUnchanged()
    {
        // Swin with drop path 0.3: every training forward draws per-sample masks (the blocks' draw counters) and the
        // set-prediction loss samples its mask points from the model's seeded generator. Evaluating the objective
        // between steps draws both too, and must put them back, so the same seed trains to the same weights.
        var configuration = Tiny(MultiScaleBackboneConfiguration.Swin(8, new[] { 1, 1, 2, 1 }, new[] { 1, 2, 2, 4 }, 2, Size, Size, 0.3));
        Mask2Former<double> Build() => new Mask2Former<double>(Architecture(), options: new Mask2FormerOptions
        {
            NumClasses = Classes,
            NumQueries = configuration.Queries,
            ArchitectureOverride = configuration,
            Seed = 7,
        });
        const int Steps = 3;
        var plain = Build();
        var evaluated = Build();
        var objective = (AiDotNet.Interfaces.ITrainingObjectiveProvider<double>)evaluated;
        var x = Image(3);
        var y = Target();
        for (int step = 0; step < Steps; step++)
        {
            plain.SetTrainingMode(true);
            plain.Train(x, y);
            evaluated.SetTrainingMode(true);
            double value = objective.EvaluateTrainingObjective(x, y);
            Assert.False(double.IsNaN(value) || double.IsInfinity(value), $"The objective at step {step} is {value}.");
            evaluated.Train(x, y);
        }

        Assert.Equal(plain.GetParameters().ToArray(), evaluated.GetParameters().ToArray());
    }

    [Fact]
    public void Mask2Former_DeclaredObjective_WithAGivenLossFunction_IsTheStandardObjective()
    {
        var configuration = Tiny(TinySwin());
        var model = new Mask2Former<double>(Architecture(), lossFunction: new AiDotNet.LossFunctions.MeanSquaredErrorLoss<double>(),
            options: new Mask2FormerOptions
            {
                NumClasses = Classes,
                NumQueries = configuration.Queries,
                ArchitectureOverride = configuration,
                Seed = 7,
            });
        var objective = (AiDotNet.Interfaces.ITrainingObjectiveProvider<double>)model;
        var x = Image(3);
        var y = Target();
        model.SetTrainingMode(false);
        // Train takes the standard step on the given loss, so the declared objective is that step's objective.
        Assert.Equal(model.EvaluateTrainingObjective(x, y), objective.EvaluateTrainingObjective(x, y), 12);
    }

    /// <summary>
    /// The models that offer <see cref="CustomLayerRole"/> on reduced configurations, built with <paramref name="seed"/> and,
    /// when given, <paramref name="layers"/> in <paramref name="role"/> (null leaves the option at its default).
    /// </summary>
    private static NeuralNetworkBase<double> TinyModel(string name, int seed, CustomLayerRole? role = null, params ILayer<double>[] layers)
    {
        TOptions With<TOptions>(TOptions options)
        {
            if (role is not { } value) return options;
            switch (options)
            {
                case CustomBackboneSegmentationOptions shared: shared.CustomLayerRole = value; break;
                case U2SegOptions u2seg: u2seg.CustomLayerRole = value; break;
                case UniVSOptions univs: univs.CustomLayerRole = value; break;
                case DEVAOptions video: video.CustomLayerRole = value; break;
                default: throw new ArgumentException($"{typeof(TOptions).Name} has no CustomLayerRole.", nameof(options));
            }

            return options;
        }

        switch (name)
        {
            case "Mask2Former":
                var m2f = Tiny(TinyResNet());
                return new Mask2Former<double>(Architecture(layers), options: With(new Mask2FormerOptions
                { NumClasses = Classes, NumQueries = m2f.Queries, ArchitectureOverride = m2f, Seed = seed }));
            case "OneFormer":
                return new OneFormer<double>(Architecture(layers), options: With(new OneFormerOptions
                {
                    NumClasses = Classes, NumQueries = 4, DropRate = 0.0, ChannelDimensions = new[] { 8, 16, 32, 64 },
                    StageDepths = new[] { 1, 1, 1, 1 }, AttentionHeads = new[] { 1, 2, 4, 8 }, DecoderDimension = 16,
                    WindowSize = 4, MlpRatio = 2, Seed = seed,
                }));
            case "OMGSeg":
                var omg = Tiny(MultiScaleBackboneConfiguration.ConvNeXt(8, new[] { 1, 1, 2, 1 })) with
                { LinearClassHead = false, InputProjectionBias = false };
                return new OMGSeg<double>(Architecture(layers), options: With(new OMGSegOptions
                { NumClasses = Classes, NumQueries = omg.Queries, ArchitectureOverride = omg, TextDimOverride = 12, Seed = seed }));
            case "XDecoder":
                var xd = new XDecoderConfiguration
                {
                    Backbone = TinySwin(), Hidden = 16, EncoderLayers = 2, EncoderFeedForward = 24, FeedForward = 32,
                    DecoderLayers = 3, Queries = 6, TextDim = 12, Classes = Classes,
                };
                return new XDecoder<double>(Architecture(layers), options: With(new XDecoderOptions
                { NumClasses = Classes, NumQueries = xd.Queries, ArchitectureOverride = xd, Seed = seed }));
            case "DEVA":
                var deva = new DEVAConfiguration
                {
                    Image = Tiny(TinyResNet()),
                    Propagation = new DEVAPropagationConfiguration
                    { KeyEncoder = ResNetVariant.ResNet18, KeyDim = 8, ValueDim = 16, HiddenDim = 8, DecoderDim = 16, UpDim = 8 },
                };
                return new DEVA<double>(Architecture(layers), options: With(new DEVAOptions
                { NumClasses = Classes, ArchitectureOverride = deva, Seed = seed }));
            case "UniVS":
                return new UniVS<double>(Architecture(layers), options: With(new UniVSOptions
                { NumClasses = Classes, ArchitectureOverride = Tiny(TinyResNet()), Seed = seed }));
            case "U2Seg":
                return new U2Seg<double>(Architecture(layers), options: With(new U2SegOptions
                {
                    NumClasses = Classes, NumInstanceClasses = 0, Seed = seed,
                    ArchitectureOverride = new U2SegConfiguration
                    { Backbone = TinyResNet(), FpnDim = 16, SemanticDim = 8, Groups = 4, SemanticClasses = Classes, InstanceClasses = 0 },
                }));
            case "MaskDINO":
                return new MaskDINO<double>(Architecture(layers), options: With(new MaskDINOOptions
                {
                    NumClasses = Classes, Seed = seed,
                    ArchitectureOverride = MaskQueryTransformerArchitectureTests.TinyMaskDino(TinyResNet(), 4, 0, false),
                }));
            case "MixedQueryTransformer":
                return new MixedQueryTransformer<double>(Architecture(layers), options: With(new MixedQueryTransformerOptions
                {
                    NumClasses = Classes, Seed = seed,
                    ArchitectureOverride = MaskQueryTransformerArchitectureTests.TinyMaskDino(TinyResNet(), 4, 2, false) with { TextDim = 12 },
                }));
            case "UNINEXT":
                return new UNINEXT<double>(Architecture(layers), options: With(new UNINEXTOptions
                { NumClasses = Classes, Seed = seed, ArchitectureOverride = MaskQueryTransformerArchitectureTests.TinyUninext() }));
            default:
                throw new ArgumentOutOfRangeException(nameof(name));
        }
    }

    // UpdateParameters replaces the whole vector GetParameters lays out, the registered non-layer components (the
    // pixel decoder's encoder layers, cascade heads) included, not only the entries that belong to Layers.
    [Theory]
    [InlineData("Mask2Former")]
    [InlineData("OneFormer")]
    [InlineData("OMGSeg")]
    [InlineData("XDecoder")]
    [InlineData("DEVA")]
    public void SetPredictionModels_UpdateParameters_ReplacesTheWholeVector(string name)
    {
        var model = TinyModel(name, 29);
        var before = model.GetParameters();
        var changed = new double[before.Length];
        for (int i = 0; i < changed.Length; i++) changed[i] = before[i] + 1e-3 * ((i % 7) + 1);
        model.UpdateParameters(new AiDotNet.Tensors.LinearAlgebra.Vector<double>(changed));
        var after = model.GetParameters();
        Assert.Equal(changed.Length, after.Length);
        for (int i = 0; i < changed.Length; i++) Assert.Equal(changed[i], after[i], 12);
    }

    [Theory]
    [InlineData("Mask2Former")]
    [InlineData("OneFormer")]
    [InlineData("OMGSeg")]
    [InlineData("XDecoder")]
    [InlineData("DEVA")]
    public void SetPredictionModels_Clone_KeepsTheDeclaredObjective(string name)
    {
        var model = TinyModel(name, 23);
        var x = Image(4);
        var y = Target();
        model.Predict(x);
        var clone = (NeuralNetworkBase<double>)model.Clone();
        model.SetTrainingMode(false);
        clone.SetTrainingMode(false);
        // A clone built with NeuralNetworkBase.LossFunction's resolved default instead of the original null argument
        // trains (and declares) the per-pixel loss rather than the set-prediction loss.
        double original = ((AiDotNet.Interfaces.ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(x, y);
        double cloned = ((AiDotNet.Interfaces.ITrainingObjectiveProvider<double>)clone).EvaluateTrainingObjective(x, y);
        Assert.Equal(original, cloned, 10);
    }

    // ConfigureLossFunction reaches a built model through SetLossFunction: it must replace the set-prediction objective in
    // the model and in its clones, as a loss given to the constructor does.
    [Theory]
    [InlineData("Mask2Former")]
    [InlineData("OneFormer")]
    [InlineData("OMGSeg")]
    [InlineData("XDecoder")]
    [InlineData("DEVA")]
    [InlineData("UniVS")]
    [InlineData("MaskDINO")]
    [InlineData("MixedQueryTransformer")]
    [InlineData("UNINEXT")]
    public void SetPredictionModels_ALossSetAfterConstruction_ReplacesTheObjective(string name)
    {
        var model = TinyModel(name, 31);
        var x = Image(4);
        var y = Target();
        model.SetLossFunction(new AiDotNet.LossFunctions.MeanSquaredErrorLoss<double>());
        model.SetTrainingMode(false);
        double expected = model.EvaluateTrainingObjective(x, y);
        Assert.Equal(expected, ((AiDotNet.Interfaces.ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(x, y), 10);

        var clone = (NeuralNetworkBase<double>)model.Clone();
        clone.SetTrainingMode(false);
        Assert.Equal(expected, ((AiDotNet.Interfaces.ITrainingObjectiveProvider<double>)clone).EvaluateTrainingObjective(x, y), 10);
    }

    // An 8 x 8 target whose class 1 fills only column 1, which sampling every fourth pixel (columns 0 and 4) misses.
    private static Tensor<double> ThinClassTarget(bool withThinClass)
    {
        var y = new Tensor<double>(new[] { 1, 8, 8 });
        for (int r = 0; withThinClass && r < 8; r++) y[0, r, 1] = 1;
        return y;
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Mask2FormerSetLoss_SupervisesAClassThinnerThanTheMaskGrid(bool sampled)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var classLogits = new Tensor<double>(new[] { 1, 2, 3 }, new Vector<double>(new[] { 1.0, 0.0, -1.0, 0.0, 2.0, 0.5 }));
        var maskLogits = new Tensor<double>(new[] { 1, 2, 4 }, new Vector<double>(new[] { 0.3, -1.2, 2.0, 0.1, -0.4, 0.8, 0.2, -0.9 }));
        double Loss(bool thin) => Mask2FormerNetwork<double>.SetPredictionLoss(engine,
            new[] { new Mask2FormerPrediction<double>(maskLogits, classLogits, 2, 2) }, ThinClassTarget(thin), 2, null,
            sampled ? new Random(3) : null).ToArray()[0];
        Assert.True(Math.Abs(Loss(true) - Loss(false)) > 1e-3, "The thin class changed nothing in the set-prediction loss.");
    }

    [Fact]
    public void MaskDinoSetLoss_WithDenseMasks_SupervisesAClassThinnerThanTheMaskGrid()
    {
        var weights = MaskDinoLossWeights.Uninext with { SimOta = false, IouWeight = 0 };
        var prediction = new MaskDinoPrediction<double>(
            new Tensor<double>(new[] { 1, 2, 2 }, new Vector<double>(new[] { 1.0, -0.5, 0.2, 0.7 })),
            new Tensor<double>(new[] { 1, 2, 4 }, new Vector<double>(new[] { 0.3, -1.2, 2.0, 0.1, -0.4, 0.8, 0.2, -0.9 })),
            new Tensor<double>(new[] { 1, 2, 4 }, new Vector<double>(new[] { 0.5, 0.5, 0.9, 0.9, 0.2, 0.5, 0.2, 0.8 })), 2, 2);
        double Loss(bool thin) => MaskDinoSetLoss.Loss(new[] { prediction }, ThinClassTarget(thin), 2, null, weights).ToArray()[0];
        Assert.True(Math.Abs(Loss(true) - Loss(false)) > 1e-3, "The thin class changed nothing in the set-prediction loss.");
    }

    [Fact]
    public void MixedQueryTransformer_SuppliedLayers_TrainAtTheConfiguredRate()
    {
        var model = new MixedQueryTransformer<double>(Architecture(Conv(Classes, 1)),
            options: new MixedQueryTransformerOptions { NumClasses = Classes, LearningRate = 2e-5, Seed = 3 });
        var optimizer = model.TrainingOptimizer ?? throw new InvalidOperationException("The model built no optimizer.");
        var options = (AiDotNet.Models.Options.AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>)optimizer.GetOptions();
        Assert.Equal(2e-5, options.InitialLearningRate);
        Assert.Equal(0.05, options.WeightDecay);
    }

    // ---- CustomLayerRole: what the architecture's layers stand for ----

    private static ConvolutionalLayer<double> Conv(int channels, int stride)
        => new(channels, 3, stride, 1, (IActivationFunction<double>)new IdentityActivation<double>());

    // Three stride-2 convolutions: 16x16, 8x8 and 4x4 maps of a 32x32 image.
    private static NeuralNetworkBase<double> OnCustomBackbone(string name)
        => TinyModel(name, 31, CustomLayerRole.Backbone, Conv(4, 2), Conv(6, 2), Conv(8, 2));

    /// <summary>
    /// Layers in the Backbone role: the model builds its own network behind them, trains both, and survives save/load and
    /// cloning.
    /// </summary>
    [Theory]
    [InlineData("Mask2Former")]
    [InlineData("OneFormer")]
    [InlineData("OMGSeg")]
    [InlineData("MaskDINO")]
    [InlineData("MixedQueryTransformer")]
    [InlineData("UNINEXT")]
    [InlineData("XDecoder")]
    [InlineData("U2Seg")]
    [InlineData("UniVS")]
    [InlineData("DEVA")]
    public void CustomBackbone_PredictsTrainsClonesAndReloads(string name)
    {
        using var model = OnCustomBackbone(name);
        Assert.True(model.Layers.Count > 3, "The model built no network of its own behind the supplied layers.");
        var image = Image(3);
        var prediction = model.Predict(image);
        Assert.Equal(new[] { 1, Classes, Size, Size }, prediction.Shape.ToArray());

        using var restored = OnCustomBackbone(name);
        restored.Deserialize(model.Serialize());
        Assert.Equal(prediction.ToArray(), restored.Predict(image).ToArray());

        using var clone = (NeuralNetworkBase<double>)model.Clone();
        Assert.Equal(model.Layers.Count, clone.Layers.Count);
        Assert.Equal(prediction.ToArray(), clone.Predict(image).ToArray());

        // One step moves the supplied layers and the network behind them; the clone's step leaves the model alone.
        var supplied = clone.Layers[0].GetParameters().ToArray();
        var behind = clone.Layers.Skip(3).SelectMany(layer => layer.GetParameters().ToArray()).ToArray();
        AssertTrainingStepMoves(clone.Predict, (x, y) => clone.Train(x, y));
        Assert.NotEqual(supplied, clone.Layers[0].GetParameters().ToArray());
        Assert.NotEqual(behind, clone.Layers.Skip(3).SelectMany(layer => layer.GetParameters().ToArray()).ToArray());
        Assert.Equal(prediction.ToArray(), model.Predict(image).ToArray());
    }

    [Theory]
    [InlineData("UniVS")]
    [InlineData("DEVA")]
    public void CustomBackbone_VideoModels_TrackObjectsOverSeveralFrames(string name)
    {
        using var model = (VideoSegmentationBase<double>)OnCustomBackbone(name);
        var masks = new Tensor<double>(new[] { 2, Size, Size });
        for (int r = 0; r < Size / 2; r++)
            for (int c = 0; c < Size; c++)
                masks[c < Size / 2 ? 0 : 1, r, c] = 1;
        model.InitializeTracking(Image(9), masks, new[] { 1, 2 });
        for (int frame = 1; frame <= 6; frame++) // DEVA merges its image-level detections at the fifth
        {
            var result = model.PropagateToFrame(Image(9 + frame));
            Assert.Contains(1, result.ObjectIds);
            Assert.Contains(2, result.ObjectIds);
            Assert.Equal(new[] { result.ObjectIds.Length, Size, Size }, result.Masks.Shape.ToArray());
            Assert.All(result.Masks.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        }
    }

    /// <summary>
    /// The default role leaves custom layers as they were before the option: the only layers of the model, run as a chain.
    /// One model per options base (<see cref="CustomBackboneSegmentationOptions"/>, <see cref="SegmentationModelOptions"/>).
    /// A saved model does not record the role, so one saved before the option existed loads the same way.
    /// </summary>
    [Theory]
    [InlineData("Mask2Former")]
    [InlineData("U2Seg")]
    public void CustomLayers_ByDefault_AreTheWholeNetwork(string name)
    {
        NeuralNetworkBase<double> Build(CustomLayerRole? role) => TinyModel(name, 31, role, Conv(6, 1), Conv(Classes, 1));
        using var model = Build(null);
        var image = Image(3);
        var prediction = model.Predict(image).ToArray();
        Assert.Equal(2, model.Layers.Count);
        var chain = model.Layers[1].Forward(model.Layers[0].Forward(image)).ToArray();
        Assert.Equal(chain.Length, prediction.Length);
        for (int i = 0; i < chain.Length; i++) Assert.Equal(chain[i], prediction[i], 12);

        using var restored = Build(CustomLayerRole.WholeNetwork);
        restored.Deserialize(model.Serialize());
        Assert.Equal(prediction, restored.Predict(image).ToArray());

        using var clone = (NeuralNetworkBase<double>)model.Clone();
        Assert.Equal(2, clone.Layers.Count);
        Assert.Equal(prediction, clone.Predict(image).ToArray());
        AssertTrainingStepMoves(clone.Predict, (x, y) => clone.Train(x, y));
    }

    /// <summary>Options saved without the setting read back as the model's default, and a copy keeps a chosen role.</summary>
    [Theory]
    [InlineData(typeof(Mask2FormerOptions), CustomLayerRole.WholeNetwork)]
    [InlineData(typeof(OneFormerOptions), CustomLayerRole.WholeNetwork)]
    [InlineData(typeof(OMGSegOptions), CustomLayerRole.WholeNetwork)]
    [InlineData(typeof(MaskDINOOptions), CustomLayerRole.WholeNetwork)]
    [InlineData(typeof(MixedQueryTransformerOptions), CustomLayerRole.WholeNetwork)]
    [InlineData(typeof(UNINEXTOptions), CustomLayerRole.WholeNetwork)]
    [InlineData(typeof(XDecoderOptions), CustomLayerRole.WholeNetwork)]
    [InlineData(typeof(U2SegOptions), CustomLayerRole.WholeNetwork)]
    [InlineData(typeof(UniVSOptions), CustomLayerRole.WholeNetwork)]
    [InlineData(typeof(DEVAOptions), CustomLayerRole.WholeNetwork)]
    [InlineData(typeof(ODISEOptions), CustomLayerRole.Backbone)]
    public void CustomLayerRole_DefaultsWhenUnsaved_AndIsCopied(Type options, CustomLayerRole expected)
    {
        var property = options.GetProperty("CustomLayerRole") ?? throw new InvalidOperationException(options.Name);
        var unsaved = Newtonsoft.Json.JsonConvert.DeserializeObject("{\"NumClasses\": 3}", options)
            ?? throw new InvalidOperationException(options.Name);
        Assert.Equal(expected, property.GetValue(unsaved));

        var chosen = expected == CustomLayerRole.Backbone ? CustomLayerRole.WholeNetwork : CustomLayerRole.Backbone;
        property.SetValue(unsaved, chosen);
        Assert.Equal(chosen, property.GetValue(Activator.CreateInstance(options, unsaved)));
    }

    [Fact]
    public void CustomBackbone_KeepsTheSolversBackboneGroup_AndProbesInEvaluationMode()
    {
        var norm = new BatchNormalizationLayer<double>();
        using var model = (Mask2Former<double>)TinyModel("Mask2Former", 31, CustomLayerRole.Backbone, Conv(4, 2), norm);
        var network = model.Network ?? throw new InvalidOperationException("native network expected");
        Assert.Equal(2, network.PixelDecoderLayerStart); // the backbone's learning rate applies to the supplied layers
        model.GetParameterCount();                       // resolves every shape through a forward on a blank image
        Assert.All(norm.GetRunningVariance().ToArray(), v => Assert.Equal(1.0, v));

        using var mq = (MixedQueryTransformer<double>)OnCustomBackbone("MixedQueryTransformer");
        var backbone = (mq.Network ?? throw new InvalidOperationException("native network expected")).BackboneLayers;
        Assert.Equal(mq.Layers.Take(3), backbone);
    }

    [Fact]
    public void UNINEXT_ViTHuge_NamesTheOptionThatSuppliesItsBackbone()
    {
        var error = Assert.Throws<NotSupportedException>(() => new UNINEXT<double>(Architecture(),
            options: new UNINEXTOptions { NumClasses = Classes, ModelSize = UNINEXTModelSize.ViTHuge }));
        Assert.Contains("CustomLayerRole.Backbone", error.Message, StringComparison.Ordinal);
    }

    // The sampled loss draws its points from the model's generator, so a clone of a trained model continues that stream.
    [Fact]
    public void Mask2Former_Clone_ContinuesTheSampledLossStream()
    {
        using var model = (Mask2Former<double>)TinyModel("Mask2Former", 23);
        var x = Image(4);
        var y = Target();
        model.Train(x, y);
        using var clone = (Mask2Former<double>)model.Clone();
        model.SetTrainingMode(false);
        clone.SetTrainingMode(false);
        Assert.Equal(model.SetPredictionLoss(x, y)[0], clone.SetPredictionLoss(x, y)[0], 10);
    }

    [Fact]
    public void DetectronSolver_SwinRelativePositionTables_TakeNoWeightDecay()
    {
        var configuration = Tiny(TinySwin());
        var model = new Mask2Former<double>(Architecture(), options: new Mask2FormerOptions
        { NumClasses = Classes, NumQueries = configuration.Queries, ArchitectureOverride = configuration, Seed = 7 });
        model.Predict(Image(1));
        var network = model.Network ?? throw new InvalidOperationException("The native network was not built.");
        var solver = new DetectronSolver(1e-4, 0.05, BackboneMultiplier: 0.1, ClipValue: 0.01, NoNormDecay: true, NoEmbeddingDecay: true);
        var optimizer = network.CreateSolver(solver, model.CollectTrainableParameters(), model.Layers, model.LayersIncludingComponents());
        var options = (AiDotNet.Models.Options.AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>)optimizer.GetOptions();
        var parameters = options.MaskParameters ?? throw new InvalidOperationException("The solver set no parameter masks.");
        var decay = options.WeightDecayMask ?? throw new InvalidOperationException("The solver set no decay mask.");

        double DecayOf(Tensor<double> tensor)
        {
            int offset = 0;
            foreach (var p in parameters)
            {
                if (ReferenceEquals(p, tensor)) return decay[offset];
                offset += p.Length;
            }
            throw new InvalidOperationException("The tensor is not among the solver's parameters.");
        }

        var blocks = model.Layers.OfType<AiDotNet.NeuralNetworks.Layers.SwinTransformerBlockLayer<double>>().ToList();
        Assert.NotEmpty(blocks);
        foreach (var block in blocks)
        {
            var modules = block.ReferenceModules;
            Assert.Equal(0.0, DecayOf(modules.RelativePositionBiasTable));
            Assert.Equal(1.0, DecayOf(modules.Qkv.GetTrainableParameters().First()));
            Assert.Equal(1.0, DecayOf(modules.Projection.GetTrainableParameters().First()));
        }
    }

    [Fact]
    public void DetectronSolver_AfterFirstStep_GroupsEveryTrainableParameterOnce()
    {
        // The generated fixtures' networks: Mask2Former at the internal test scale, OneFormer's CI-scale Swin.
        var mask2Former = new Mask2Former<double>(Architecture(), options: new Mask2FormerOptions
        { NumClasses = Classes, NumQueries = 5, DropRate = 0.0, ArchitectureScale = new ArchitectureScale(16, 3) });
        AssertSolverGroups(mask2Former, (mask2Former.Network ?? throw new InvalidOperationException("No native network.")).PixelDecoderLayerStart);

        var oneFormer = new OneFormer<double>(Architecture(), options: new OneFormerOptions
        {
            NumClasses = Classes, NumQueries = 4, DropRate = 0.0,
            ChannelDimensions = new[] { 8, 16, 32, 64 }, StageDepths = new[] { 1, 1, 1, 1 },
            AttentionHeads = new[] { 1, 2, 4, 8 }, DecoderDimension = 16, WindowSize = 4, PatchSize = 4, MlpRatio = 2,
        });
        AssertSolverGroups(oneFormer, (oneFormer.Network ?? throw new InvalidOperationException("No native network.")).Image.PixelDecoderLayerStart);
    }

    /// <summary>
    /// After one training step, every trainable parameter of <paramref name="model"/> is in the default solver's mask
    /// list exactly once, and the first <paramref name="backboneLayers"/> layers' parameters train at the backbone
    /// multiplier while the rest do not.
    /// </summary>
    private static void AssertSolverGroups(SegmentationModelBase<double> model, int backboneLayers)
    {
        model.Train(Image(1), Target());
        var optimizer = model.TrainingOptimizer ?? throw new InvalidOperationException("The model built no optimizer.");
        var options = (AiDotNet.Models.Options.AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>)optimizer.GetOptions();
        var listed = options.MaskParameters ?? throw new InvalidOperationException("The default solver set no parameter masks.");
        var rates = options.LearningRateMask ?? throw new InvalidOperationException("The default solver set no rate mask.");

        var offsets = new System.Collections.Generic.Dictionary<Tensor<double>, int>(
            AiDotNet.Helpers.TensorReferenceComparer<Tensor<double>>.Instance);
        int offset = 0;
        foreach (var p in listed)
        {
            Assert.False(offsets.ContainsKey(p), "A parameter is listed twice in the solver's masks.");
            offsets[p] = offset;
            offset += p.Length;
        }
        Assert.Equal(offset, rates.Length);

        var trainable = model.CollectTrainableParameters();
        Assert.Equal(trainable.Count, listed.Count);
        foreach (var p in trainable)
            Assert.True(offsets.ContainsKey(p), "A trainable parameter of the model is in no solver group.");

        var backbone = new System.Collections.Generic.HashSet<Tensor<double>>(
            AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(model.Layers.Take(backboneLayers).ToList()),
            AiDotNet.Helpers.TensorReferenceComparer<Tensor<double>>.Instance);
        Assert.NotEmpty(backbone);
        foreach (var p in trainable)
        {
            double expected = backbone.Contains(p) ? 0.1 : 1.0;
            int start = offsets[p];
            for (int i = 0; i < p.Length; i++)
                Assert.Equal(expected, rates[start + i]);
        }
    }

    [Fact]
    public void OneFormer_TinyConfiguration_CountShapeAndTrainingStep()
    {
        var model = new OneFormer<double>(Architecture(), options: new OneFormerOptions
        {
            NumClasses = Classes,
            NumQueries = 4,
            DropRate = 0.0,
            ChannelDimensions = new[] { 8, 16, 32, 64 },
            StageDepths = new[] { 1, 1, 1, 1 },
            AttentionHeads = new[] { 1, 2, 4, 8 },
            DecoderDimension = 16,
            WindowSize = 4,
            MlpRatio = 2,
            Seed = 5,
        });
        var network = model.Network ?? throw new InvalidOperationException("The native network was not built.");
        Assert.Equal(OneFormerNetwork<double>.ParameterCount(network.Image.Configuration), model.GetParameterCount());

        var output = model.Predict(Image(2));
        Assert.Equal(new[] { 1, Classes, Size, Size }, output.Shape.ToArray());

        // The task token conditions the queries: the instance task gives a different prediction.
        var x = Image(4);
        var semantic = model.Predict(x).ToArray();
        var instance = model.Forward(x, OneFormerTask.Instance).ToArray();
        Assert.True(semantic.Zip(instance, (a, b) => Math.Abs(a - b)).Max() > 1e-9);

        AssertTrainingStepMoves(model.Predict, (x2, y) => model.Train(x2, y));
    }

    [Fact]
    public void OMGSeg_PaperConfiguration_MatchesThePublishedParameterCount()
    {
        // timm convnext_large without its classifier (197,767,336 - 1,537,000 - 3,072 head norm): 196,227,264.
        var c = OMGSeg<double>.PaperConfiguration(OMGSegModelSize.Large, 320, 300);
        Assert.Equal(196_227_264, c.Backbone.ParameterCount());
        // Li et al. 2024, Tab. 3/7: OMG-Seg ConvNeXt-L 221M. The count includes the whole CLIP visual tower, i.e. also
        // open_clip's convnext_large_d_320 head (LayerNorm(1536) + Mlp 1536 -> 1536 -> 768, the last bias-free), which the
        // segmenter does not use and does not build.
        long clipVisualHead = 2 * 1536 + (1536L * 1536 + 1536) + 1536L * 768;
        long count = OMGSegNetwork<double>.ParameterCount(c, 768) + clipVisualHead;
        Assert.InRange(count / 1e6, 220.5, 221.5);
    }

    [Fact]
    public void OMGSeg_EmbeddingsSurviveTrainingArenaReset()
    {
        var configuration = Tiny(MultiScaleBackboneConfiguration.ConvNeXt(8, new[] { 1, 1, 2, 1 })) with
        {
            LinearClassHead = false,
            InputProjectionBias = false,
        };
        using var model = new OMGSeg<double>(Architecture(), options: new OMGSegOptions
        {
            NumClasses = Classes,
            NumQueries = configuration.Queries,
            ArchitectureOverride = configuration,
            TextDimOverride = 12,
            Seed = 11,
        });

        var network = model.Network ?? throw new InvalidOperationException();
        using var arena = AiDotNet.Tensors.Helpers.TensorArena.Create();
        network.ClassEmbeddings = OMGSegNetwork<double>.FixedClassEmbeddings(Classes, 12, new Random(42));
        Assert.Null(AiDotNet.Tests.ModelFamilyTests.Base.ArenaResidency.Describe(network));
        var original = network.ClassEmbeddings.ToArray();
        arena.Reset();
        Assert.Equal(original, network.ClassEmbeddings.ToArray());

        var text = new Tensor<double>(new[] { Classes, 12 });
        for (int i = 0; i < Classes; i++) text[i, i % 12] = 2;
        network.SetClassTextEmbeddings(text);
        Assert.Null(AiDotNet.Tests.ModelFamilyTests.Base.ArenaResidency.Describe(network));
        var replacement = network.ClassEmbeddings.ToArray();
        Assert.NotEqual(original, replacement);
        arena.Reset();
        Assert.Equal(replacement, network.ClassEmbeddings.ToArray());
    }

    [Fact]
    public void OMGSeg_TinyConfiguration_CountShapeAndTrainingStep()
    {
        var configuration = Tiny(MultiScaleBackboneConfiguration.ConvNeXt(8, new[] { 1, 1, 2, 1 })) with
        {
            LinearClassHead = false,
            InputProjectionBias = false,
        };
        var model = new OMGSeg<double>(Architecture(), options: new OMGSegOptions
        {
            NumClasses = Classes,
            NumQueries = configuration.Queries,
            ArchitectureOverride = configuration,
            TextDimOverride = 12,
            Seed = 11,
        });
        Assert.Equal(OMGSegNetwork<double>.ParameterCount(configuration, 12), model.GetParameterCount());

        var output = model.Predict(Image(5));
        Assert.Equal(new[] { 1, Classes, Size, Size }, output.Shape.ToArray());
        AssertTrainingStepMoves(model.Predict, (x, y) => model.Train(x, y));
    }

    [Fact]
    public void U2Seg_PaperConfiguration_ParameterCount()
    {
        // U2Seg publishes no parameter count. Its u2seg_R50_800.yaml network, counted module by module from detectron2's
        // definitions (torchvision R50 trunk 23,508,032; FPN with bias-free convs + BN; SemSegFPNHead 128 wide with GN;
        // 28 semantic classes), is 28,481,884; the Cascade Mask R-CNN branch for 800 classes (StandardRPNHead with one
        // objectness logit per anchor, CascadeROIHeads, MaskRCNNConvUpsampleHead) is 47,584,670.
        var c = U2Seg<double>.PaperConfiguration(28);
        Assert.Equal(28_481_884, c.DenseParameterCount());
        Assert.Equal(47_584_670, c.InstanceParameterCount());
    }

    [Fact]
    public void U2Seg_CascadeBranch_CountMatchesTheBuiltHead()
    {
        var head = new AiDotNet.ComputerVision.Segmentation.Panoptic.CascadeMaskRCNNHead<float>(3);
        Assert.Equal(new U2SegConfiguration { InstanceClasses = 3 }.InstanceParameterCount(), head.ParameterCount);
    }

    [Fact]
    public void U2Seg_InPlaceRestoreRollsBackEarlierLayersWhenTheFinalClassifierShapeDiffers()
    {
        U2Seg<double> Build(int classes, int seed) => new(Architecture(), options: new U2SegOptions
        {
            NumClasses = classes, NumInstanceClasses = 0, Seed = seed,
            ArchitectureOverride = new U2SegConfiguration
            {
                Backbone = TinySwin(), FpnDim = 16, SemanticDim = 8, Groups = 4,
                SemanticClasses = classes, InstanceClasses = 0,
            }
        });

        using var destination = Build(Classes, 13);
        using var incompatible = Build(Classes + 1, 29);
        var image = Image(6);
        var prediction = destination.Predict(image).ToArray();
        Assert.Equal(new[] { 1, Classes + 1, Size, Size }, incompatible.Predict(image).Shape.ToArray());
        var parameters = destination.GetParameters().ToArray();
        var original = destination.Layers.ToArray();
        var last = original.Length - 1;
        Assert.Equal(original.Select(l => l.GetType()), incompatible.Layers.Select(l => l.GetType()));
        Assert.NotEqual(original[last].GetParameters().Length, incompatible.Layers[last].GetParameters().Length);
        Assert.True(original.Take(last).Select((layer, i) =>
            !layer.GetParameters().ToArray().SequenceEqual(incompatible.Layers[i].GetParameters().ToArray())).Any(changed => changed),
            "An earlier layer must carry different weights for the rollback check.");

        var checkpoint = incompatible.Serialize();
        var error = Assert.Throws<System.IO.InvalidDataException>(() => destination.Deserialize(checkpoint));
        Assert.Contains($"Checkpoint layer {last} cannot be restored", error.Message);
        Assert.Equal(original.Length, destination.Layers.Count);
        for (int i = 0; i < original.Length; i++) Assert.Same(original[i], destination.Layers[i]);
        Assert.Equal(parameters, destination.GetParameters().ToArray());
        Assert.Equal(prediction, destination.Predict(image).ToArray());
    }

    private sealed class DistributedClipProbe : FeedForwardNeuralNetwork<double>
    {
        private readonly Tensor<double> _extra = new Tensor<double>(new[] { 1.0 }, new[] { 1, 1 });

        protected override bool SupportsFusedCompiledTraining { get; }

        internal DistributedClipProbe(bool enableFused) : base(new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: 1, outputSize: 1, layers: new List<ILayer<double>> { new BiasFreeLinearLayer<double>(1, 1) }))
        {
            SupportsFusedCompiledTraining = enableFused;
            MaxGradNorm = 1.0;
        }

        protected override IEnumerable<Tensor<double>> GetExtraTrainableTensors()
        {
            yield return _extra;
        }

        /// <summary>The model-owned parameter's values.</summary>
        internal double[] Extra => _extra.ToArray();

        internal void Step(IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null)
        {
            var one = new Tensor<double>(new[] { 1.0 }, new[] { 1, 1 });
            TrainWithCustomObjective(one, one, (x, _) => Engine.TensorAdd(
                Engine.TensorMultiplyScalar(ForwardForTraining(x), 3.0),
                Engine.TensorMultiplyScalar(_extra, 4.0)), optimizer);
        }
    }

    // One SGD step of the custom objective moves the layer weight and the model-owned parameter by the same amounts
    // distributed (one rank) as in one process: both gradients (3 and 4, norm 5) are clipped together to MaxGradNorm.
    // The gradients do not depend on the weights, so the moves are compared. Before the owner's c0ee09d4a1, the reduced
    // clip covered the layer-owned tensor only, at MaxGradNormValue, and the model-owned parameter moved by its full
    // gradient.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DistributedCustomObjective_StepsAsOneProcessIncludingTheModelOwnedParameter(bool enableFused)
    {
        (double[] Layer, double[] Extra) Moves(bool distributed)
        {
            using var model = new DistributedClipProbe(enableFused);
            var optimizer = new AiDotNet.Optimizers.StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = 0.05,
                    UseAdaptiveLearningRate = false,
                });
            var layer = model.Layers[0].GetParameters().ToArray();
            var extra = model.Extra;
            var backend = distributed
                ? new AiDotNet.DistributedTraining.InMemoryCommunicationBackend<double>(0, 1, Guid.NewGuid().ToString("N"))
                : null;
            try
            {
                using var coordinator = backend is null
                    ? null
                    : new AiDotNet.DistributedTraining.DistributedTapeCoordinator<double>(backend, DistributedStrategy.DDP);
                model.DistributedCoordinator = coordinator;
                model.Step(optimizer);
                model.DistributedCoordinator = null;
            }
            finally
            {
                if (backend is { IsInitialized: true }) backend.Shutdown();
            }

            return (model.Layers[0].GetParameters().ToArray().Zip(layer, (after, before) => after - before).ToArray(),
                model.Extra.Zip(extra, (after, before) => after - before).ToArray());
        }

        var local = Moves(distributed: false);
        var reduced = Moves(distributed: true);
        Assert.Contains(local.Extra, v => v != 0);
        Assert.Equal(local.Layer, reduced.Layer, new ToleranceComparer(1e-12));
        Assert.Equal(local.Extra, reduced.Extra, new ToleranceComparer(1e-12));
    }

    private sealed class ToleranceComparer : IEqualityComparer<double>
    {
        private readonly double _tolerance;
        internal ToleranceComparer(double tolerance) => _tolerance = tolerance;
        public bool Equals(double a, double b) => Math.Abs(a - b) <= _tolerance * Math.Max(1.0, Math.Abs(a));
        public int GetHashCode(double value) => 0;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DistributedCustomObjective_ClipsModelAndLayerGradientsTogether(bool enableFused)
    {
        var backend = new AiDotNet.DistributedTraining.InMemoryCommunicationBackend<double>(0, 1, Guid.NewGuid().ToString("N"));
        try
        {
            using var model = new DistributedClipProbe(enableFused);
            using var coordinator = new AiDotNet.DistributedTraining.DistributedTapeCoordinator<double>(backend, DistributedStrategy.DDP);
            model.DistributedCoordinator = coordinator;
            var previous = coordinator.ReducedGradientClip;

            model.Step();

            // dL/dW = 3 for the layer, dL/dExtra = 4 for the model. Dropping the latter reports a norm of 3.
            Assert.Equal(5.0, model.TryGetLastGradientNorm(allowDeviceRead: true) ?? double.NaN, 10);
            Assert.Same(previous, coordinator.ReducedGradientClip);
        }
        finally
        {
            if (backend.IsInitialized) backend.Shutdown();
        }
    }

    [Fact]
    public void U2Seg_TinyConfiguration_CountShapeAndTrainingStep()
    {
        var configuration = new U2SegConfiguration
        {
            Backbone = TinyResNet(),
            FpnDim = 16,
            SemanticDim = 8,
            Groups = 4,
            SemanticClasses = Classes,
            InstanceClasses = 0,
        };
        var model = new U2Seg<double>(Architecture(), options: new U2SegOptions
        {
            NumClasses = Classes,
            NumInstanceClasses = 0,
            ArchitectureOverride = configuration,
            Seed = 13,
        });
        Assert.Equal(configuration.DenseParameterCount() + configuration.BatchNormStatistics(), model.GetParameterCount());

        var output = model.Predict(Image(6));
        Assert.Equal(new[] { 1, Classes, Size, Size }, output.Shape.ToArray());
        var predictor = model.Layers[model.Layers.Count - 1];
        var semanticWeights = predictor.GetParameters().ToArray();
        AssertTrainingStepMoves(model.Predict, (x, y) => model.Train(x, y));
        Assert.NotEqual(semanticWeights, predictor.GetParameters().ToArray());
    }

    // A U2Seg with the cascade branch: the library's cascade head reads 256-channel FPN levels, the rest is reduced.
    internal static U2Seg<float> TinyPanopticU2Seg() => new(new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.ImageSegmentation,
            inputHeight: Size, inputWidth: Size, inputDepth: 3, outputSize: Classes),
        options: new U2SegOptions
        {
            NumClasses = Classes,
            NumInstanceClasses = 2,
            Seed = 13,
            ArchitectureOverride = new U2SegConfiguration
            {
                Backbone = TinyResNet(),
                FpnDim = 256,
                SemanticDim = 8,
                Groups = 4,
                SemanticClasses = Classes,
                InstanceClasses = 2,
            },
        });

    internal static Tensor<float> FloatImage(int seed)
    {
        var random = new Random(seed);
        var x = new Tensor<float>(new[] { 1, 3, Size, Size });
        for (int i = 0; i < x.Length; i++) x[i] = (float)(random.NextDouble() * 2 - 1);
        return x;
    }

    /// <summary>
    /// A panoptic target <c>[1, Classes + 2, H, W]</c>: two touching objects (instance ids 1 and 2, cluster classes 0
    /// and 1) on semantic class 0 ("things"), stuff classes 1 (top) and 2 (bottom) elsewhere.
    /// </summary>
    internal static Tensor<float> PanopticTarget()
    {
        var y = new Tensor<float>(new[] { 1, Classes + 2, Size, Size });
        for (int r = 0; r < Size; r++)
        {
            for (int c = 0; c < Size; c++)
            {
                int id = r >= 8 && r < 24 && c >= 4 && c < 28 ? (c < 16 ? 1 : 2) : 0;
                y[0, id > 0 ? 0 : r < Size / 2 ? 1 : 2, r, c] = 1;
                y[0, Classes, r, c] = id;
                y[0, Classes + 1, r, c] = id == 2 ? 1 : 0;
            }
        }

        return y;
    }

    [Fact]
    public void U2Seg_ReportsOneThingClassAndTheStuffClusters()
    {
        using var model = TinyPanopticU2Seg();
        Assert.Equal(1, model.NumThingClasses);
        Assert.Equal(Classes - 1, model.NumStuffClasses);
    }

    [Fact]
    public void TargetsFromInstanceIds_SparseIds_GiveOneRowPerInstanceInIdOrder()
    {
        // Sized by the largest id, these would need billions of entries.
        var ids = new Tensor<float>(new float[] { 0, 2000000000, 2000000000, 5, -1, 5 }, new[] { 2, 3 });
        var classes = new Tensor<float>(new float[] { 0, 1, 1, 0, 1, 0 }, new[] { 2, 3 });
        var targets = AiDotNet.ComputerVision.Segmentation.Panoptic.CascadeMaskRCNNHead<float>.TargetsFromInstanceIds(ids, classes, 2);
        Assert.Equal(new[] { 0, 1 }, targets.Classes.ToArray());
        Assert.Equal(new[] { 2, 1, 2, 3 }, targets.Masks.Shape.ToArray());
        Assert.Equal(new float[] { 0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0 }, targets.Masks.ToArray());

        classes[0, 0] = 1000000000;
        Assert.Throws<ArgumentException>(() =>
            AiDotNet.ComputerVision.Segmentation.Panoptic.CascadeMaskRCNNHead<float>.TargetsFromInstanceIds(ids, classes, 2));
    }

    [Fact]
    public void U2Seg_CascadeParameters_ChangeThePanopticPrediction()
    {
        using var model = TinyPanopticU2Seg();
        var head = model.Network?.InstanceHead ?? throw new InvalidOperationException("No cascade head.");
        var image = FloatImage(5);
        var before = model.SegmentPanoptic(image);
        // Sharpen every cascade weight: the stage classifiers become confident, so detections pass the 0.5 combine score.
        var parameters = head.GetParameters();
        var scaled = new float[parameters.Length];
        for (int i = 0; i < scaled.Length; i++) scaled[i] = parameters[i] * 40f;
        head.SetParameters(new AiDotNet.Tensors.LinearAlgebra.Vector<float>(scaled));
        var after = model.SegmentPanoptic(image);
        Assert.NotEqual(before.PanopticMap.ToArray(), after.PanopticMap.ToArray());
        Assert.Contains(after.Segments, segment => segment.IsThing);
    }

    private sealed class PanopticEvaluationProbe : AiDotNet.Optimizers.GradientDescentOptimizer<float, Tensor<float>, Tensor<float>>
    {
        public PanopticEvaluationProbe(U2Seg<float> model) : base(model) { }

        public AiDotNet.Models.ModelEvaluationData<float, Tensor<float>, Tensor<float>> Score(
            U2Seg<float> model, Tensor<float> image, Tensor<float> target)
        {
            var data = new AiDotNet.Models.Inputs.OptimizationInputData<float, Tensor<float>, Tensor<float>>
            {
                XTrain = image, YTrain = target,
                XValidation = image, YValidation = target,
                XTest = image, YTest = target
            };
            // An epoch of a network is only scored. The statistics are added to the step the run returns.
            var step = EvaluateSolution(model, data);
            CreateOptimizationResult(step, data);
            return step.EvaluationData;
        }
    }

    [Fact]
    public void U2Seg_OptimizePublishesSemanticStatisticsForPanopticTargets()
    {
        using var model = TinyPanopticU2Seg();
        var optimizer = new AiDotNet.Optimizers.StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(
            model, new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 1e-3, MaxIterations = 1, BatchSize = 1,
            });
        var target = PanopticTarget();
        var result = optimizer.Optimize(new AiDotNet.Models.Inputs.OptimizationInputData<float, Tensor<float>, Tensor<float>>
        {
            XTrain = FloatImage(3), YTrain = target,
            XValidation = FloatImage(4), YValidation = target,
            XTest = FloatImage(5), YTest = target,
        });
        try
        {
            // The validation split collects full statistics. The training split only needs R².
            double[] semantic = target.ToArray().Take(Classes * Size * Size).Select(v => (double)v).ToArray();
            double mean = semantic.Average();
            double total = semantic.Sum(y => (y - mean) * (y - mean));
            Assert.Equal(mean, result.ValidationResult.ActualBasicStats.Mean, 1e-5);
            foreach (var split in new[] { result.ValidationResult, result.TrainingResult, result.TestResult })
            {
                var scores = split.Predictions.ToArray();
                Assert.Equal(semantic.Length, scores.Length);
                double residual = semantic.Zip(scores, (y, p) => (y - p) * (y - p)).Sum();
                double expected = 1.0 - residual / total;
                Assert.InRange(Math.Abs(expected - split.PredictionStats.R2), 0, 1e-4 * Math.Max(1.0, Math.Abs(expected)));
            }
        }
        finally
        {
            if (!ReferenceEquals(model, result.BestSolution)) result.BestSolution?.Dispose();
        }
    }

    [Fact]
    public void U2Seg_OptimizerScoresOnlySemanticPlanesForFullAndR2OnlyStatistics()
    {
        using var model = TinyPanopticU2Seg();
        var target = PanopticTarget();
        var expected = target.ToArray().Take(Classes * Size * Size).ToArray();
        var evaluation = new PanopticEvaluationProbe(model).Score(model, FloatImage(3), target);
        foreach (var set in new[] { evaluation.TrainingSet, evaluation.ValidationSet, evaluation.TestSet })
        {
            Assert.True(set.IsDataProvided);
            Assert.Equal(expected, set.Actual!.ToArray());
            var prediction = set.Predicted!.ToArray();
            Assert.Equal(expected.Length, prediction.Length);
            double mean = expected.Average();
            double total = expected.Sum(x => (x - mean) * (x - mean));
            double residual = expected.Zip(prediction, (x, y) => Math.Pow(x - y, 2)).Sum();
            double r2 = 1 - residual / total;
            Assert.InRange(Math.Abs(set.PredictionStats.R2 - r2), 0, 1e-4 * Math.Max(1, Math.Abs(r2)));
        }
    }

    [Fact]
    public void U2Seg_TrainedInstanceHead_SurvivesSerializationAndCloning()
    {
        using var model = TinyPanopticU2Seg();
        model.Train(FloatImage(3), PanopticTarget());
        var expected = model.Network!.InstanceHead!.GetParameters().ToArray();
        Assert.NotEmpty(expected);
        using var restored = TinyPanopticU2Seg();
        MaskQueryTransformerArchitectureTests.RestoreAfterComponentChecks(restored, model.Serialize());
        using var clone = Assert.IsType<U2Seg<float>>(model.Clone());
        Assert.Equal(expected, restored.Network!.InstanceHead!.GetParameters().ToArray());
        Assert.Equal(expected, clone.Network!.InstanceHead!.GetParameters().ToArray());
    }

    [Fact]
    public void U2Seg_PanopticTrainingStep_UpdatesTheCascadeHead()
    {
        using var model = TinyPanopticU2Seg();
        var head = model.Network?.InstanceHead ?? throw new InvalidOperationException("No cascade head.");
        var targets = AiDotNet.ComputerVision.Segmentation.Panoptic.CascadeMaskRCNNHead<float>.TargetsFromInstanceIds(
            new Tensor<float>(PanopticTarget().ToArray().Skip(Classes * Size * Size).Take(Size * Size).ToArray(), new[] { Size, Size }),
            new Tensor<float>(PanopticTarget().ToArray().Skip((Classes + 1) * Size * Size).Take(Size * Size).ToArray(), new[] { Size, Size }),
            2);
        Assert.Equal(new[] { 0, 1 }, targets.Classes.ToArray());
        Assert.Equal(new double[] { 4, 8, 16, 24 }, targets.Boxes[0]);
        Assert.Equal(new double[] { 16, 8, 28, 24 }, targets.Boxes[1]);

        var before = head.GetParameters().ToArray();
        var semanticBefore = model.Predict(FloatImage(3)).ToArray();
        var predictor = model.Layers[model.Layers.Count - 1];
        var semanticWeights = predictor.GetParameters().ToArray();
        model.Train(FloatImage(3), PanopticTarget());
        var after = head.GetParameters().ToArray();
        Assert.All(after, v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));
        int moved = before.Zip(after, (a, b) => a != b ? 1 : 0).Sum();
        Assert.True(moved > before.Length / 10, $"The panoptic step moved {moved} of {before.Length} cascade parameters.");
        Assert.NotEqual(semanticBefore, model.Predict(FloatImage(3)).ToArray());
        Assert.NotEqual(semanticWeights, predictor.GetParameters().ToArray());
    }

    [Fact]
    public void U2Seg_PanopticStepWithACallersOptimizer_UpdatesTheCascadeHead()
    {
        using var model = TinyPanopticU2Seg();
        var head = model.Network?.InstanceHead ?? throw new InvalidOperationException("No cascade head.");
        var optimizer = new AiDotNet.Optimizers.StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(model,
            new AiDotNet.Models.Options.StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 1e-3 });
        var before = head.GetParameters().ToArray();
        model.TrainStepWithOptimizer(FloatImage(3), PanopticTarget(), optimizer);
        var after = head.GetParameters().ToArray();
        Assert.All(after, v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));
        Assert.NotEqual(before, after);
    }

    [Fact]
    public void U2Seg_SegmentPanoptic_RunsInEvaluationModeAndRestoresTheMode()
    {
        using var model = TinyPanopticU2Seg();
        var image = FloatImage(5);
        model.Predict(image);
        model.SetTrainingMode(true);
        // The parameter vector includes BatchNorm's running statistics, which a training-mode forward updates.
        var before = model.GetParameters().ToArray();
        var first = model.SegmentPanoptic(image);
        Assert.Equal(before, model.GetParameters().ToArray());
        Assert.True(model.IsTrainingMode);
        model.SetTrainingMode(false);
        Assert.Equal(first.PanopticMap.ToArray(), model.SegmentPanoptic(image).PanopticMap.ToArray());
    }

    [Fact]
    public void U2Seg_SemanticOnlyTarget_LeavesTheCascadeHeadAlone()
    {
        using var model = TinyPanopticU2Seg();
        var head = model.Network?.InstanceHead ?? throw new InvalidOperationException("No cascade head.");
        var before = head.GetParameters().ToArray();
        var semantic = new Tensor<float>(PanopticTarget().ToArray().Take(Classes * Size * Size).ToArray(), new[] { 1, Classes, Size, Size });
        model.Predict(FloatImage(3));
        var predictor = model.Layers[model.Layers.Count - 1];
        var semanticWeights = predictor.GetParameters().ToArray();
        model.Train(FloatImage(3), semantic);
        Assert.NotEqual(semanticWeights, predictor.GetParameters().ToArray());
        Assert.Equal(before, head.GetParameters().ToArray());
    }

    [Fact]
    public void U2Seg_Combine_OnlyStuffCanFillUnclaimedRegionsAtAreaLimit()
    {
        using var model = TinyPanopticU2Seg();
        const int h = 64, w = 128;
        var logits = new Tensor<float>(new[] { 1, Classes, h, w });
        for (int row = 0; row < h; row++)
            for (int col = 0; col < w; col++)
                logits[0, col < w / 2 ? 0 : 1, row, col] = 5f;

        var result = model.CombinePanoptic(logits, new Tensor<int>(new[] { 1, h * w }),
            new[] { 0 }, new Tensor<float>(new[] { 0f }, new[] { 1 }));
        var stuff = Assert.Single(result.Segments);
        Assert.False(stuff.IsThing);
        Assert.Equal(1, stuff.ClassId);
    }

    [Fact]
    public void U2Seg_Combine_SeparatesTouchingSameClassObjectsThroughTheInstanceBranch()
    {
        using var model = TinyPanopticU2Seg();
        int hw = Size * Size;
        // The semantic head calls the whole 16x24 block "things" (class 0): connected components see one blob.
        var logits = new Tensor<float>(new[] { 1, Classes, Size, Size });
        var masks = new int[2 * hw];
        for (int r = 0; r < Size; r++)
        {
            for (int c = 0; c < Size; c++)
            {
                bool inBlock = r >= 8 && r < 24 && c >= 4 && c < 28;
                logits[0, inBlock ? 0 : 1, r, c] = 5f;
                if (inBlock) masks[(c < 16 ? 0 : 1) * hw + r * Size + c] = 1;
            }
        }

        var result = model.CombinePanoptic(logits, new Tensor<int>(masks, new[] { 2, hw }), new[] { 7, 7 },
            new Tensor<float>(new[] { 0.9f, 0.8f }, new[] { 2 }));
        var things = result.Segments.Where(segment => segment.IsThing).ToList();
        Assert.Equal(2, things.Count);
        Assert.All(things, segment => Assert.Equal(7, segment.ClassId));
        var instance = result.InstanceMap.ToArray();
        float left = instance[10 * Size + 15], right = instance[10 * Size + 16];
        Assert.NotEqual(0f, left);
        Assert.NotEqual(0f, right);
        Assert.NotEqual(left, right);
        // A 32x32 image has no stuff region of 4096 pixels: detectron2 leaves it void.
        Assert.DoesNotContain(result.Segments, segment => !segment.IsThing);
    }

    [Fact]
    public void XDecoder_PaperConfiguration_ParameterCount()
    {
        // microsoft/X-Decoder segvlp_focalt_lang.yaml counted module by module: TransformerEncoderPixelDecoder at 512
        // (6 encoder layers, FFN 2048) 31,456,256; the decoder (101 queries, 9 layers, hidden 512) 38,730,240;
        // class_embed + logit_scale 262,145; the 12-layer language encoder (not built) 63,428,096. The backbone is the
        // official focal_dw.py FocalNet-T (96, depths 2-2-6-2, levels 3, conv embedding, layer scale) with its four output
        // norms: sum(p.numel()) of the official FocalNet(...) built with segvlp_focalt_lang.yaml's settings is 29,922,288.
        // The built network is
        // 100,370,929 and the whole model 163.8M.
        var c = XDecoder<double>.PaperConfiguration(XDecoderModelSize.Tiny, 133, 101, 512, 512);
        Assert.Equal(MultiScaleBackboneKind.FocalNet, c.Backbone.Kind);
        Assert.Equal(29_922_288, c.Backbone.ParameterCount());
        Assert.Equal(31_456_256, c.PixelDecoderParameterCount());
        Assert.Equal(38_730_240, c.DecoderSpec.ParameterCount());
        Assert.Equal(262_145, c.ClassifierParameterCount());
        Assert.Equal(100_370_929, c.ParameterCount());
        Assert.Equal(63_428_096, c.LanguageEncoderParameterCount());
    }

    [Fact]
    public void XDecoder_LargeConfiguration_IsOfficialFocalNetL()
    {
        // microsoft/X-Decoder focall_unicl_lang.yaml (the released xdecoder_focall_last.pt): focal.py FocalNet-L (192,
        // depths 2-2-18-2, levels 4, windows 3, conv embedding, post-norm, layer scale, scaling modulator). sum(p.numel())
        // of the official FocalNet(...) built on CPU with those settings is 205,746,936. The pixel decoder's input
        // projections widen with the backbone (192..1536 channels: +1440 x 512 over Tiny); the decoder and classifier
        // do not depend on it.
        var c = XDecoder<double>.PaperConfiguration(XDecoderModelSize.Large, 133, 101, 512, 512);
        Assert.Equal(MultiScaleBackboneKind.FocalNet, c.Backbone.Kind);
        Assert.Equal(205_746_936, c.Backbone.ParameterCount());
        Assert.Equal(32_193_536, c.PixelDecoderParameterCount());
        Assert.Equal(38_730_240, c.DecoderSpec.ParameterCount());
        Assert.Equal(276_932_857, c.ParameterCount());
        Assert.Equal(0.3, c.Backbone.FocalConfiguration?.DropPathRate);
    }

    [Fact]
    public void XDecoder_BaseConfiguration_IsOfficialDaViTD3()
    {
        // microsoft/X-Decoder v2.0 configs/xdecoder/davitd3_unicl_lang.yaml with modeling/vision/backbone/davit.py (no
        // official X-Decoder Base checkpoint was released): patch kernels 7/2/2/2, strides 4/2/2/2, paddings 3/0/0/0,
        // widths 128/256/512/1024, depths 1/1/9/1, heads and groups 4/8/16/32, window 7, drop path 0.3. sum(p.numel()) of
        // the official DaViT built on CPU with those settings is 86,927,360 (tools/reference-data/davit_reference.py). The
        // pixel decoder's input projections take 128..1024 channels (+480 x 512 over Tiny).
        var c = XDecoder<double>.PaperConfiguration(XDecoderModelSize.Base, 133, 101, 512, 512);
        Assert.Equal(MultiScaleBackboneKind.DaViT, c.Backbone.Kind);
        var davit = c.Backbone.DaViTConfiguration ?? throw new InvalidOperationException("X-Decoder Base has no DaViT configuration.");
        Assert.Equal(new[] { 7, 2, 2, 2 }, davit.PatchSizes);
        Assert.Equal(new[] { 4, 2, 2, 2 }, davit.PatchStrides);
        Assert.Equal(new[] { 1, 1, 9, 1 }, davit.Depths);
        Assert.Equal(7, davit.WindowSize);
        Assert.Equal(0.3, davit.DropPathRate);
        Assert.Equal(new[] { 128, 256, 512, 1024 }, c.Backbone.Channels);
        var reference = SegmentationReferenceData.Load("davit_reference.json");
        Assert.Equal(reference.Case("davit_d3").GetProperty("parameter_count").GetInt64(), c.Backbone.ParameterCount());
        Assert.Equal(86_927_360, c.Backbone.ParameterCount());
        Assert.Equal(31_702_016, c.PixelDecoderParameterCount());
        Assert.Equal(38_730_240, c.DecoderSpec.ParameterCount());
        Assert.Equal(157_621_761, c.ParameterCount());
    }

    [Fact]
    public void DaViTBackbone_MatchesOfficialImplementation()
    {
        // tools/reference-data/davit_reference.py: the official davit.py (microsoft/X-Decoder v2.0) at a small
        // configuration with DaViT-d3's structure (kernels 7/2/2/2, strides 4/2/2/2, paddings 3/0/0/0, pre-norm
        // false/true/true/true, spatial and channel blocks), widths 8/16/32/64, depths 1/1/2/1, heads and groups 2/2/4/4,
        // window 3 (every stage padded to whole windows); weights from the shared formula, two images, float64, eval.
        var data = SegmentationReferenceData.Load("davit_reference.json");
        var expected = data.Case("small");
        var configuration = new DaViTConfiguration
        {
            EmbedDims = new[] { 8, 16, 32, 64 },
            Depths = new[] { 1, 1, 2, 1 },
            Heads = new[] { 2, 2, 4, 4 },
            Groups = new[] { 2, 2, 4, 4 },
            WindowSize = 3,
        };
        Assert.Equal(expected.GetProperty("parameter_count").GetInt64(), configuration.ParameterCount());
        var layers = new System.Collections.Generic.List<AiDotNet.NeuralNetworks.Layers.LayerBase<double>>();
        var backbone = new MultiScaleBackboneConfiguration
        {
            Kind = MultiScaleBackboneKind.DaViT,
            DaViTConfiguration = configuration,
            Depths = configuration.Depths,
            Widths = configuration.EmbedDims,
        };
        var network = (DaViTMultiScaleBackbone<double>)MultiScaleBackbones.Create(
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current, layers, backbone, new Random(0));
        Assert.Equal(configuration.ParameterCount(), layers.Sum(l => (long)l.TrainableParameterCount));
        network.Network.LoadTorchWeights(SegmentationReferenceData.Source(), "");
        foreach (var layer in layers) layer.SetTrainingMode(false);
        var stages = network.Forward(SegmentationReferenceData.Input(SegmentationReferenceData.Ints(expected.GetProperty("input_shape"))));
        for (int s = 0; s < 4; s++) data.AssertMatches($"res{s + 2}", expected.GetProperty($"res{s + 2}"), stages[s], 1e-9);
    }

    [Fact]
    public void XDecoder_TinyConfiguration_CountShapeAndTrainingStep()
    {
        var configuration = new XDecoderConfiguration
        {
            Backbone = TinySwin(),
            Hidden = 16,
            EncoderLayers = 2,
            EncoderFeedForward = 24,
            FeedForward = 32,
            DecoderLayers = 3,
            Queries = 6,
            TextDim = 12,
            Classes = Classes,
        };
        var model = new XDecoder<double>(Architecture(), options: new XDecoderOptions
        {
            NumClasses = Classes,
            NumQueries = configuration.Queries,
            ArchitectureOverride = configuration,
            Seed = 17,
        });
        Assert.Equal(configuration.ParameterCount(), model.GetParameterCount());

        var output = model.Predict(Image(7));
        Assert.Equal(new[] { 1, Classes, Size, Size }, output.Shape.ToArray());
        AssertTrainingStepMoves(model.Predict, (x, y) => model.Train(x, y));
    }

    private static XDecoderConfiguration TinyXDecoderConfiguration() => new()
    {
        Backbone = TinySwin(), Hidden = 16, EncoderLayers = 1, EncoderFeedForward = 24, FeedForward = 32,
        DecoderLayers = 2, Queries = 6, TextDim = 12, Classes = Classes,
    };

    private static XDecoder<double> TinyXDecoder(AiDotNet.Tests.Helpers.DeterministicTextEncoder<double>? encoder, string[]? names, int seed = 17)
    {
        var configuration = TinyXDecoderConfiguration();
        var options = new XDecoderOptions
        { NumClasses = Classes, NumQueries = configuration.Queries, ArchitectureOverride = configuration, Seed = seed, ClassNames = names };
        return encoder is null
            ? new XDecoder<double>(Architecture(), options: options)
            : new XDecoder<double>(Architecture(), encoder, null, null, options);
    }

    /// <summary>
    /// microsoft/X-Decoder <c>compute_similarity</c> written out independently: <c>exp(logit_scale)</c> times the
    /// cosine of <c>q @ class_embed</c> with each class embedding column.
    /// </summary>
    internal static double[] ReferenceTextSpaceLogits(double[] queries, int n, int d, double[] weights /* [d, e] */, int e,
        double[] table /* [e, c] */, int c, double logitScale)
    {
        var logits = new double[n * c];
        for (int i = 0; i < n; i++)
        {
            var v = new double[e];
            for (int j = 0; j < e; j++)
                for (int k = 0; k < d; k++) v[j] += queries[i * d + k] * weights[k * e + j];
            double norm = Math.Sqrt(v.Sum(x => x * x));
            for (int col = 0; col < c; col++)
            {
                double dot = 0;
                for (int j = 0; j < e; j++) dot += v[j] / norm * table[j * c + col];
                logits[i * c + col] = Math.Exp(logitScale) * dot;
            }
        }
        return logits;
    }

    [Fact]
    public void XDecoder_WithATextEncoder_ClassifiesAgainstThePromptedClassNamesAndBackground()
    {
        var encoder = new AiDotNet.Tests.Helpers.DeterministicTextEncoder<double>(12);
        var names = new[] { "sky-other-merged", "road", "car" };
        using var model = TinyXDecoder(encoder, names);
        var network = model.Network ?? throw new InvalidOperationException("native network expected");

        // The class table is the encoder's normalized embeddings of "a photo of a {name}." (suffixes stripped) and of
        // "A background in coco.", as columns.
        var texts = new[] { "a photo of a sky.", "a photo of a road.", "a photo of a car.", "A background in coco." };
        var table = network.ClassEmbeddings.ToArray();
        Assert.Equal(new[] { 12, Classes + 1 }, network.ClassEmbeddings.Shape.ToArray());
        for (int col = 0; col < texts.Length; col++)
        {
            var raw = encoder.EncodeText(texts[col]).ToArray();
            double norm = Math.Sqrt(raw.Sum(x => x * x));
            for (int j = 0; j < 12; j++) Assert.Equal(raw[j] / norm, table[j * (Classes + 1) + col], 12);
        }

        // The head's logits equal the reference formula on arbitrary query features.
        const int n = 5, d = 16;
        var random = new Random(3);
        var q = new Tensor<double>(new[] { 1, n, d });
        for (int i = 0; i < q.Length; i++) q[i] = random.NextDouble() * 2 - 1;
        var head = network.Classifier;
        head.LogitScale.SetParameters(new AiDotNet.Tensors.LinearAlgebra.Vector<double>(new[] { 0.7 }));
        var expected = ReferenceTextSpaceLogits(q.ToArray(), n, d, head.Projection.GetWeights().ToArray(), 12, table, Classes + 1, 0.7);
        var actual = head.Logits(q).ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 10);

        // class_embed [16, 12] and logit_scale: the frozen text encoder adds no parameters.
        Assert.Equal(16L * 12 + 1, TinyXDecoderConfiguration().ClassifierParameterCount());
        Assert.Equal(TinyXDecoderConfiguration().ParameterCount(), model.GetParameterCount());
    }

    [Fact]
    public void XDecoder_RenamingTheClasses_ChangesThePrediction()
    {
        var image = Image(5);
        using var a = TinyXDecoder(new AiDotNet.Tests.Helpers.DeterministicTextEncoder<double>(12), new[] { "sky", "road", "car" });
        using var b = TinyXDecoder(new AiDotNet.Tests.Helpers.DeterministicTextEncoder<double>(12), new[] { "sky", "road", "tree" });
        Assert.Equal(a.GetParameters().ToArray(), b.GetParameters().ToArray());
        Assert.NotEqual(a.Predict(image).ToArray(), b.Predict(image).ToArray());
    }

    [Fact]
    public void XDecoder_ClassEmbeddings_SurviveSerializationAndClone()
    {
        using var model = TinyXDecoder(new AiDotNet.Tests.Helpers.DeterministicTextEncoder<double>(12), new[] { "sky", "road", "car" });
        var image = Image(6);
        var embeddings = (model.Network ?? throw new InvalidOperationException()).ClassEmbeddings.ToArray();
        var prediction = model.Predict(image).ToArray();

        // A model built without an encoder holds the fixed table until the saved class embeddings replace it.
        using var restored = TinyXDecoder(null, null);
        Assert.NotEqual(embeddings, (restored.Network ?? throw new InvalidOperationException()).ClassEmbeddings.ToArray());
        restored.Deserialize(model.Serialize());
        Assert.Equal(embeddings, (restored.Network ?? throw new InvalidOperationException()).ClassEmbeddings.ToArray());
        Assert.Equal(prediction, restored.Predict(image).ToArray());

        using var clone = Assert.IsType<XDecoder<double>>(model.Clone());
        Assert.Equal(embeddings, (clone.Network ?? throw new InvalidOperationException()).ClassEmbeddings.ToArray());
        Assert.Equal(prediction, clone.Predict(image).ToArray());
    }

    [Fact]
    public void DEVA_PaperConfiguration_ParameterCount()
    {
        // DEVA's propagation model (XMem's network): ResNet-50 to layer3 8,543,296, ResNet-18 to layer3 on 5 channels
        // 2,789,056, key projection, CBAM fusion blocks, sensory updates and the mask decoder: 62,185,226 in all
        // (XMem is reported at 62.2M). The image-level model is Mask2Former R50 (44.0M for 133 classes).
        var c = DEVA<double>.PaperConfiguration(DEVAModelSize.Base, 133);
        Assert.Equal(62_185_226, c.Propagation.ParameterCount());
        Assert.InRange(c.Image.ParameterCount() / 1e6, 43.5, 44.5);
    }

    [Fact]
    public void DEVA_TinyConfiguration_CountShapeTrainingAndTracking()
    {
        var configuration = new DEVAConfiguration
        {
            Image = Tiny(TinyResNet()),
            Propagation = new DEVAPropagationConfiguration
            {
                KeyEncoder = ResNetVariant.ResNet18,
                KeyDim = 8,
                ValueDim = 16,
                HiddenDim = 8,
                DecoderDim = 16,
                UpDim = 8,
            },
        };
        var model = new DEVA<double>(Architecture(), options: new DEVAOptions
        {
            NumClasses = Classes,
            ArchitectureOverride = configuration,
            Seed = 19,
        });
        Assert.Equal(configuration.ParameterCount() + configuration.BatchNormStatistics(), model.GetParameterCount());

        var output = model.Predict(Image(8));
        Assert.Equal(new[] { 1, Classes, Size, Size }, output.Shape.ToArray());
        AssertTrainingStepMoves(model.Predict, (x, y) => model.Train(x, y));

        // One propagation training step: frame 0's two object masks propagated to frame 1.
        var frames = new Tensor<double>(new[] { 2, 3, Size, Size });
        var first = Image(9).ToArray();
        var second = Image(10).ToArray();
        for (int i = 0; i < first.Length; i++) { frames[i] = first[i]; frames[first.Length + i] = second[i]; }
        var masks = new Tensor<double>(new[] { 2, 2, Size, Size });
        for (int f = 0; f < 2; f++)
            for (int r = 0; r < Size; r++)
                for (int c = 0; c < Size; c++)
                    masks[f, c < Size / 2 + f ? 0 : 1, r, c] = r < Size / 2 ? 1 : 0;
        var before = model.GetParameters().ToArray();
        model.TrainPropagation(frames, masks);
        var after = model.GetParameters().ToArray();
        Assert.All(after, v => Assert.True((!double.IsNaN(v) && !double.IsInfinity(v))));
        Assert.True(before.Zip(after, (a, b) => Math.Abs(a - b)).Max() > 1e-12, "The propagation step left the parameters unchanged.");

        // Tracking: the propagation model carries the two objects to the next frame.
        var objectMasks = new Tensor<double>(new[] { 2, Size, Size });
        for (int r = 0; r < Size / 2; r++)
            for (int c = 0; c < Size; c++)
                objectMasks[c < Size / 2 ? 0 : 1, r, c] = 1;
        model.InitializeTracking(Image(9), objectMasks, new[] { 1, 2 });
        var result = model.PropagateToFrame(Image(10));
        Assert.Equal(new[] { 1, 2 }, result.ObjectIds);
        Assert.Equal(new[] { 2, Size, Size }, result.Masks.Shape.ToArray());
        Assert.All(result.Masks.ToArray(), v => Assert.True((!double.IsNaN(v) && !double.IsInfinity(v)) && v >= 0 && v <= 1));
    }

    private static DEVA<double> TinyDeva(DEVATrainingStage stage) => new(Architecture(), options: new DEVAOptions
    {
        NumClasses = Classes,
        Seed = 19,
        TrainingStage = stage,
        ArchitectureOverride = new DEVAConfiguration
        {
            Image = Tiny(TinyResNet()),
            Propagation = new DEVAPropagationConfiguration
            { KeyEncoder = ResNetVariant.ResNet18, KeyDim = 8, ValueDim = 16, HiddenDim = 8, DecoderDim = 16, UpDim = 8 },
        },
    });

    // Frame pair [2, 3, S, S] and two objects' masks in both frames [2, 2, S, S].
    private static (Tensor<double> Frames, Tensor<double> Masks) FramePair()
    {
        var frames = new Tensor<double>(new[] { 2, 3, Size, Size });
        var first = Image(9).ToArray();
        var second = Image(10).ToArray();
        for (int i = 0; i < first.Length; i++) { frames[i] = first[i]; frames[first.Length + i] = second[i]; }
        var masks = new Tensor<double>(new[] { 2, 2, Size, Size });
        for (int f = 0; f < 2; f++)
            for (int r = 0; r < Size; r++)
                for (int c = 0; c < Size; c++)
                    masks[f, c < Size / 2 + f ? 0 : 1, r, c] = r < Size / 2 ? 1 : 0;
        return (frames, masks);
    }

    private static Tensor<double> Batched(Tensor<double> pair)
        => new(new[] { 1 }.Concat(pair.Shape.ToArray()).ToArray(), new Vector<double>(pair.ToArray()));

    // DEVATrainingStage.TemporalPropagation routes Train to the propagation model: the same step as the internal
    // frame-pair entry, for one pair [2, C, H, W] and for a batch of pairs [N, 2, C, H, W]; the declared objective is
    // the propagation loss.
    [Fact]
    public void DEVA_TemporalPropagationStage_TrainsThePropagationModel()
    {
        var (frames, masks) = FramePair();
        var reference = TinyDeva(DEVATrainingStage.ImageSegmentation);
        reference.TrainPropagation(frames, masks);
        var expected = reference.GetParameters().ToArray();

        foreach (bool batched in new[] { false, true })
        {
            var model = TinyDeva(DEVATrainingStage.TemporalPropagation);
            var before = model.GetParameters().ToArray();
            double objective = ((AiDotNet.Interfaces.ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(
                batched ? Batched(frames) : frames, batched ? Batched(masks) : masks);
            Assert.True(!double.IsNaN(objective) && !double.IsInfinity(objective) && objective > 0, $"objective {objective}");
            model.Train(batched ? Batched(frames) : frames, batched ? Batched(masks) : masks);
            var after = model.GetParameters().ToArray();
            Assert.True(before.Zip(after, (a, b) => Math.Abs(a - b)).Max() > 1e-12, "The propagation step left the parameters unchanged.");
            Assert.Equal(expected.Length, after.Length);
            for (int i = 0; i < after.Length; i++) Assert.Equal(expected[i], after[i], 10);
        }

        var wrong = TinyDeva(DEVATrainingStage.TemporalPropagation);
        Assert.Throws<ArgumentException>(() => wrong.Train(Image(3), masks));
    }

    // Two builds at the same seed start from the same weights, the propagation model's nested key and value encoders
    // included, and take the same propagation step.
    [Fact]
    public void DEVA_SameSeed_BuildsAndTrainsThePropagationModelIdentically()
    {
        var (frames, masks) = FramePair();
        var first = TinyDeva(DEVATrainingStage.TemporalPropagation);
        var second = TinyDeva(DEVATrainingStage.TemporalPropagation);
        Assert.Equal(first.GetParameters().ToArray(), second.GetParameters().ToArray());
        first.TrainPropagation(frames, masks);
        second.TrainPropagation(frames, masks);
        Assert.Equal(first.GetParameters().ToArray(), second.GetParameters().ToArray());
    }

    // Through the facade: the builder trains DEVA's propagation model on batched frame pairs [N, 2, C, H, W].
    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task DEVA_TemporalPropagationStage_TrainsThroughTheBuilder()
    {
        var (frames, masks) = FramePair();
        var x = new Tensor<double>(new[] { 2, 2, 3, Size, Size });
        var y = new Tensor<double>(new[] { 2, 2, 2, Size, Size });
        var f = frames.ToArray();
        var m = masks.ToArray();
        for (int n = 0; n < 2; n++)
        {
            for (int i = 0; i < f.Length; i++) x[n * f.Length + i] = f[i];
            for (int i = 0; i < m.Length; i++) y[n * m.Length + i] = m[i];
        }
        var model = TinyDeva(DEVATrainingStage.TemporalPropagation);
        Assert.False(((ITrainingInputContract)model).TrainsOnPredictInputs);
        var before = model.GetParameters().ToArray();
        var epochLosses = new List<double>();
        var result = await new AiDotNet.AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(new AiDotNet.Data.Loaders.InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y))
            .ConfigureTrainingCallback(progress =>
            {
                epochLosses.Add(progress.Loss);
                return true;
            })
            .BuildAsync();
        Assert.NotNull(result);
        Assert.NotEmpty(epochLosses);
        Assert.All(epochLosses, loss => Assert.True(!double.IsNaN(loss) && !double.IsInfinity(loss)));
        var trained = (result.Model as NeuralNetworkBase<double>) ?? model;
        var after = trained.GetParameters().ToArray();
        Assert.Equal(before.Length, after.Length);
        Assert.All(after, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        Assert.True(before.Zip(after, (a, b) => Math.Abs(a - b)).Max() > 1e-12, "The builder left DEVA's parameters unchanged.");
    }

    // ---- DiNAT (tools/reference-data/dinat_reference.py) ----

    private static readonly Lazy<System.Text.Json.JsonElement> DiNATData = new(() =>
    {
        const string name = "dinat_reference.json";
        string relative = System.IO.Path.Combine("ComputerVision", "ReferenceData", name);
        var dir = new System.IO.DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !System.IO.File.Exists(System.IO.Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        string path = System.IO.Path.Combine(dir?.FullName ?? throw new System.IO.FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        return System.Text.Json.JsonDocument.Parse(System.IO.File.ReadAllText(path)).RootElement;
    });

    // The generator's tiny DiNAT: embed 8, depths 2-2-1-1, heads 1-2-2-4, kernel 3, per-block dilations, MLP ratio 2.
    private static MultiScaleBackboneConfiguration TinyDiNAT(double? layerScale) => new()
    {
        Kind = MultiScaleBackboneKind.DiNAT,
        Depths = new[] { 2, 2, 1, 1 },
        Widths = new[] { 8, 16, 32, 64 },
        Heads = new[] { 1, 2, 2, 4 },
        KernelSize = 3,
        Dilations = new[] { new[] { 1, 2 }, new[] { 2, 1 }, new[] { 1 }, new[] { 1 } },
        MlpRatio = 2,
        DropPathRate = 0.0,
        LayerScale = layerScale,
    };

    [Fact]
    public void DiNATLarge_MatchesTheOfficialParameterCount()
    {
        // SHI-Labs/OneFormer oneformer/modeling/backbone/dinat.py (D2DiNAT) with configs/ade20k/dinat/
        // oneformer_dinat_large_bs16_160k.yaml (embed 192, depths 3-4-18-5, heads 6-12-24-48, kernel 11, MLP ratio 2),
        // NATTEN's NeighborhoodAttention2D parameters (qkv, rpb [heads, 21, 21], proj): torch counts 199,609,938
        // (tools/reference-data/dinat_reference.py, built on the meta device with torch 2.15).
        var c = OneFormer<double>.PaperConfiguration(150, 250, 640, 640, modelSize: OneFormerModelSize.DiNATLarge);
        Assert.Equal(MultiScaleBackboneKind.DiNAT, c.Backbone.Kind);
        Assert.Equal(199_609_938, c.Backbone.ParameterCount());
        Assert.Equal(DiNATData.Value.GetProperty("paper_parameter_count").GetInt64(), c.Backbone.ParameterCount());

        // OneFormer's head is the same for both backbones: the totals differ by the backbones alone (Swin-L 195,201,204).
        var swin = OneFormer<double>.PaperConfiguration(150, 250, 640, 640);
        Assert.Equal(195_201_204, swin.Backbone.ParameterCount());
        long total = OneFormerNetwork<double>.ParameterCount(c);
        Assert.Equal(199_609_938 - 195_201_204, total - OneFormerNetwork<double>.ParameterCount(swin));
        // Jain et al. 2023, Table 2 (ADE20K): OneFormer DiNAT-L 223M (250 queries, 150 classes).
        Assert.InRange(total / 1e6, 222.5, 223.5);
    }

    [Theory]
    [InlineData("Plain", false)]
    [InlineData("LayerScale", true)]
    public void DiNAT_MatchesTheNattenReference(string name, bool layerScale)
    {
        var expected = DiNATData.Value.GetProperty("cases").GetProperty(name);
        int[] inputShape = DiNATData.Value.GetProperty("input_shape").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        int stride = DiNATData.Value.GetProperty("sample_stride").GetInt32();
        var configuration = TinyDiNAT(layerScale ? 0.5 : null);
        var layers = new System.Collections.Generic.List<AiDotNet.NeuralNetworks.Layers.LayerBase<double>>();
        var backbone = new DiNATMultiScaleBackbone<double>(AiDotNet.Tensors.Engines.AiDotNetEngine.Current, layers, configuration, new Random(1));
        backbone.LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource.From(DiNATWeights));
        foreach (var layer in layers) layer.SetTrainingMode(false);
        long count = layers.Sum(l => (long)l.ParameterCount);
        Assert.Equal(expected.GetProperty("parameter_count").GetInt64(), count);
        Assert.Equal(configuration.ParameterCount(), count);

        int total = inputShape.Aggregate(1, (a, b) => a * b);
        var input = new Tensor<double>(Enumerable.Range(0, total).Select(i => 0.5 + 0.5 * Math.Sin(0.1 * i + 0.3)).ToArray(), inputShape);
        var outputs = backbone.Forward(input);
        var references = expected.GetProperty("outputs").EnumerateArray().ToArray();
        Assert.Equal(references.Length, outputs.Count);
        for (int s = 0; s < outputs.Count; s++)
        {
            var reference = references[s];
            Assert.Equal(reference.GetProperty("shape").EnumerateArray().Select(v => v.GetInt32()).ToArray(), outputs[s].Shape.ToArray());
            double[] values = outputs[s].Contiguous().ToArray();
            double[] samples = reference.GetProperty("samples").EnumerateArray().Select(v => v.GetDouble()).ToArray();
            for (int k = 0; k < samples.Length; k++)
                Assert.True(Math.Abs(samples[k] - values[k * stride]) <= 1e-9,
                    $"{name} res{s + 2}[{k * stride}]: reference {samples[k]:R}, AiDotNet {values[k * stride]:R}.");
            double sum = reference.GetProperty("sum").GetDouble(), absSum = reference.GetProperty("abs_sum").GetDouble();
            Assert.True(Math.Abs(sum - values.Sum()) <= 1e-9 * Math.Max(1.0, absSum), $"{name} res{s + 2} sum: reference {sum:R}, AiDotNet {values.Sum():R}.");
        }
    }

    [Fact]
    public void NeighborhoodAttention_WindowsClampAtTheBorders()
    {
        // 7 wide, k = 3: the first and last queries see the window shifted inside the map (NATTEN), not a padded one;
        // with dilation 2 a query only meets its own residue class.
        var (keys, biases, padded) = NeighborhoodAttention2D<double>.Neighborhoods(1, 7, 3, 1);
        Assert.True(padded); // 1 row < k: the module pads the bottom
        Assert.Equal(new[] { 0, 1, 2 }, keys.Skip(0 * 9).Take(3).ToArray());
        Assert.Equal(new[] { 4, 5, 6 }, keys.Skip(6 * 9).Take(3).ToArray());
        Assert.Equal(new[] { 7, 7, 7 }, keys.Skip(6 * 9 + 3).Take(3).ToArray()); // the padded rows
        Assert.Equal(new[] { 2 * 5 + 2, 2 * 5 + 3, 2 * 5 + 4 }, biases.Skip(0).Take(3).ToArray());
        var (dilated, _, dilatedPadded) = NeighborhoodAttention2D<double>.Neighborhoods(7, 7, 3, 2);
        Assert.False(dilatedPadded);
        Assert.Equal(new[] { 15, 17, 19 }, Enumerable.Range(0, 3).Select(kj => dilated[1 * 9 + 3 + kj]).ToArray()); // query (0, 1), ki = 1: row 2, columns 1, 3, 5
        Assert.Equal(new[] { 0, 2, 4 }, Enumerable.Range(0, 3).Select(kj => dilated[0 * 9 + kj]).ToArray());
    }

    [Fact]
    public void OneFormer_DiNATLarge_BuildsDiNAT_CountAndTrainingStep()
    {
        var model = new OneFormer<double>(Architecture(), options: new OneFormerOptions
        {
            ModelSize = OneFormerModelSize.DiNATLarge,
            NumClasses = Classes,
            NumQueries = 4,
            DropRate = 0.1,
            ChannelDimensions = new[] { 8, 16, 32, 64 },
            StageDepths = new[] { 2, 2, 1, 1 },  // the paper dilations 1, 20 and 1, 5: padded and clamped windows
            AttentionHeads = new[] { 1, 2, 4, 8 },
            DecoderDimension = 16,
            Seed = 5,
        });
        var network = model.Network ?? throw new InvalidOperationException("The native network was not built.");
        var backbone = Assert.IsType<DiNATMultiScaleBackbone<double>>(network.Image.Backbone);
        Assert.Equal(new[] { 1, 20 }, backbone.Stages[0].Select(b => b.Attention.Dilation).ToArray());
        Assert.All(backbone.Stages.SelectMany(stage => stage), b => Assert.Equal(11, b.Attention.KernelSize));
        Assert.Equal(OneFormerNetwork<double>.ParameterCount(network.Image.Configuration), model.GetParameterCount());
        Assert.Equal("DiNATLarge", model.GetModelMetadata().AdditionalInfo["ModelSize"]);

        var output = model.Predict(Image(2));
        Assert.Equal(new[] { 1, Classes, Size, Size }, output.Shape.ToArray());
        AssertTrainingStepMoves(model.Predict, (x, y) => model.Train(x, y));
    }

    // The generator's value(): 1-D weights (norm scales) near 1, biases small, other tensors uniform with variance
    // 1 / fan_in, from a murmur3-style 32-bit mix of (flat index, sum((i + 1) * ord(c)) mod 9973 of the name).
    private static double[] DiNATWeights(string name, int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        int fanIn = shape.Length > 1 ? shape.Skip(1).Aggregate(1, (a, b) => a * b) : 1;
        long h = 0;
        for (int i = 0; i < name.Length; i++) h += (i + 1) * (long)name[i];
        uint hash = (uint)(h % 9973);
        bool scale = name.EndsWith(".weight", StringComparison.Ordinal) && shape.Length == 1;
        bool small = name.EndsWith(".bias", StringComparison.Ordinal);
        var values = new double[count];
        for (int j = 0; j < count; j++)
        {
            uint x = unchecked((uint)j * 0x9E3779B1u + hash * 0x85EBCA77u);
            x ^= x >> 16;
            x = unchecked(x * 0x85EBCA6Bu);
            x ^= x >> 13;
            x = unchecked(x * 0xC2B2AE35u);
            x ^= x >> 16;
            double u = x / 2147483648.0 - 1.0;
            values[j] = scale ? 1.0 + 0.2 * u : small ? 0.1 * u : Math.Sqrt(3.0 / fanIn) * u;
        }
        return values;
    }

    // ---- Model sizes: each size resolves to its published configuration through the static configuration path (no
    // network is built), and the test scale keeps the sizes distinct (the generated option fixtures build them scaled).

    private static string Describe(MultiScaleBackboneConfiguration b)
        => $"{b.Kind} widths [{string.Join(",", b.Kind == MultiScaleBackboneKind.ResNet ? b.ResNetWidths : b.Widths)}] depths [{string.Join(",", b.Depths)}]"
            + (b.Kind == MultiScaleBackboneKind.Swin ? $" heads [{string.Join(",", b.Heads)}] window {b.WindowSize}" : string.Empty)
            + (b.Kind == MultiScaleBackboneKind.ResNet ? $" bottleneck {b.Bottleneck}" : string.Empty);

    private static readonly ArchitectureScale TestScale = new(16, 3);

    [Theory]
    [InlineData(Mask2FormerModelSize.R50, "ResNet widths [64,128,256,512] depths [3,4,6,3] bottleneck True")]
    [InlineData(Mask2FormerModelSize.R101, "ResNet widths [64,128,256,512] depths [3,4,23,3] bottleneck True")]
    [InlineData(Mask2FormerModelSize.SwinTiny, "Swin widths [96,192,384,768] depths [2,2,6,2] heads [3,6,12,24] window 7")]
    [InlineData(Mask2FormerModelSize.SwinSmall, "Swin widths [96,192,384,768] depths [2,2,18,2] heads [3,6,12,24] window 7")]
    [InlineData(Mask2FormerModelSize.SwinBase, "Swin widths [128,256,512,1024] depths [2,2,18,2] heads [4,8,16,32] window 12")]
    [InlineData(Mask2FormerModelSize.SwinLarge, "Swin widths [192,384,768,1536] depths [2,2,18,2] heads [6,12,24,48] window 12")]
    public void Mask2Former_EachModelSize_ResolvesToItsPublishedConfiguration(Mask2FormerModelSize size, string backbone)
    {
        // facebookresearch/Mask2Former configs: the size's backbone; every size shares the 256-wide pixel decoder (6
        // MSDeformAttn layers, 1024 FFN, 8 heads) and the 9-layer masked-attention decoder (2048 FFN, 8 heads).
        var c = Mask2Former<double>.PaperConfiguration(size, 133, 100, 512, 512);
        Assert.Equal(backbone, Describe(c.Backbone));
        Assert.Equal((256, 6, 1024, 8, 9, 2048, 8), (c.Dim, c.EncoderLayers, c.EncoderFeedForward, c.EncoderHeads, c.DecoderLayers, c.FeedForward, c.Heads));
    }

    [Fact]
    public void Mask2Former_TestScale_KeepsEveryModelSizeDistinct()
    {
        var sizes = (Mask2FormerModelSize[])Enum.GetValues(typeof(Mask2FormerModelSize));
        var scaled = sizes.Select(s => Mask2Former<double>.PaperConfiguration(s, 4, 5, Size, Size).Scaled(TestScale)).ToArray();
        Assert.Equal(sizes.Length, scaled.Select(c => Describe(c.Backbone)).Distinct().Count());
        foreach (var c in scaled)
        {
            Assert.Equal((16, 2, 64, 3, 128), (c.Dim, c.EncoderLayers, c.EncoderFeedForward, c.DecoderLayers, c.FeedForward));
            if (c.Backbone.Kind == MultiScaleBackboneKind.Swin)
                Assert.All(c.Backbone.Widths.Zip(c.Backbone.Heads, (w, h) => w / h), perHead => Assert.Equal(2, perHead));
        }

        // ResNet keeps the variant's block counts and divides torchvision's widths (checkpoint layout unchanged at 1).
        var r101 = Mask2Former<double>.PaperConfiguration(Mask2FormerModelSize.R101, 4, 5, Size, Size).Scaled(TestScale).Backbone;
        Assert.Equal((16, 4), (r101.WidthDivisor, r101.ResNetStemWidth));
        Assert.Equal(new[] { 3, 4, 23, 3 }, r101.Depths);
        Assert.Equal(new[] { 16, 32, 64, 128 }, r101.Channels);
        Assert.Equal(new[] { 256, 512, 1024, 2048 }, Mask2Former<double>.PaperConfiguration(Mask2FormerModelSize.R101, 4, 5, Size, Size).Backbone.Channels);
    }

    [Theory]
    [InlineData(XDecoderModelSize.Tiny, "FocalNet widths [96,192,384,768] depths [2,2,6,2]")]
    [InlineData(XDecoderModelSize.Base, "DaViT widths [128,256,512,1024] depths [1,1,9,1]")]
    [InlineData(XDecoderModelSize.Large, "FocalNet widths [192,384,768,1536] depths [2,2,18,2]")]
    public void XDecoder_EachModelSize_ResolvesToItsPublishedConfiguration(XDecoderModelSize size, string backbone)
    {
        // microsoft/X-Decoder configs: the size's FocalNet-T / DaViT-B / FocalNet-L backbone with the 512-wide
        // transformer-encoder pixel decoder (6 layers), the 9-layer decoder and the 512-wide text space.
        var c = XDecoder<double>.PaperConfiguration(size, 133, 101, 512, 512);
        Assert.Equal(backbone, Describe(c.Backbone));
        Assert.Equal((512, 6, 9, 512), (c.Hidden, c.EncoderLayers, c.DecoderLayers, c.TextDim));

        // The test scale narrows the backbone's own configuration (the network is built from it), so the sizes stay distinct.
        var scaled = ((XDecoderModelSize[])Enum.GetValues(typeof(XDecoderModelSize)))
            .Select(s => XDecoder<double>.PaperConfiguration(s, 4, 6, Size, Size).Scaled(TestScale).Backbone).ToArray();
        Assert.Equal(scaled.Length, scaled.Select(Describe).Distinct().Count());
        foreach (var b in scaled)
        {
            int[] built = b.Kind == MultiScaleBackboneKind.DaViT
                ? (b.DaViTConfiguration ?? throw new InvalidOperationException("DaViT configuration")).EmbedDims
                : Enumerable.Range(0, 4).Select((b.FocalConfiguration ?? throw new InvalidOperationException("FocalNet configuration")).StageChannels).ToArray();
            Assert.Equal(b.Widths, built);
        }
    }

    [Theory]
    [InlineData(OMGSegModelSize.Base, "ConvNeXt widths [128,256,512,1024] depths [3,3,27,3]", 640)]
    [InlineData(OMGSegModelSize.Large, "ConvNeXt widths [192,384,768,1536] depths [3,3,27,3]", 768)]
    public void OMGSeg_EachModelSize_ResolvesToItsPublishedConfiguration(OMGSegModelSize size, string backbone, int textDim)
    {
        // OMG-Seg's omg_convl / omg_convb configs: the CLIP ConvNeXt trunk and its text-space width.
        var c = OMGSeg<double>.PaperConfiguration(size, 133, 300);
        Assert.Equal(backbone, Describe(c.Backbone));
        Assert.Equal(textDim, OMGSeg<double>.TextDim(size));
        Assert.Equal((256, 6, 9), (c.Dim, c.EncoderLayers, c.DecoderLayers));
        var scaled = ((OMGSegModelSize[])Enum.GetValues(typeof(OMGSegModelSize)))
            .Select(s => Describe(OMGSeg<double>.PaperConfiguration(s, 4, 5).Scaled(TestScale).Backbone));
        Assert.Equal(Enum.GetValues(typeof(OMGSegModelSize)).Length, scaled.Distinct().Count());
    }

    [Theory]
    [InlineData(EoMTModelSize.Small, 384, 12, 6, 3)]
    [InlineData(EoMTModelSize.Base, 768, 12, 12, 3)]
    [InlineData(EoMTModelSize.Large, 1024, 24, 16, 4)]
    public void EoMT_EachModelSize_ResolvesToItsPublishedConfiguration(EoMTModelSize size, int width, int depth, int heads, int queryBlocks)
    {
        // tue-mps/eomt configs/dinov2/coco/panoptic: the DINOv2 ViT-S/B/L with EoMT's query blocks.
        var c = EoMT<double>.Configuration(new EoMTOptions { ModelSize = size }, 640, 640, 3);
        Assert.Equal((width, depth, heads, queryBlocks, 16), (c.EmbedDim, c.Depth, c.Heads, c.QueryBlocks, c.PatchSize));

        // The test scale narrows and shortens each size and keeps its heads, so the three stay distinct.
        var scaled = ((EoMTModelSize[])Enum.GetValues(typeof(EoMTModelSize)))
            .Select(s => EoMT<double>.Configuration(new EoMTOptions { ModelSize = s, ArchitectureScale = TestScale }, Size, Size, 3))
            .Select(e => (e.EmbedDim, e.Depth, e.Heads, e.QueryBlocks)).ToArray();
        Assert.Equal(scaled.Length, scaled.Distinct().Count());
        Assert.All(scaled, e => Assert.True(e.EmbedDim % e.Heads == 0 && e.QueryBlocks <= e.Depth));
    }

    /// <summary>
    /// UniVS clips once, at configs/univs/Base.yaml's full-model CLIP_VALUE 0.01: the network and the detectron2 solver
    /// both take <c>MaxGradNorm</c>, so neither the library's 1.0 nor a second bound applies, and a user's value reaches both.
    /// </summary>
    [Theory]
    [InlineData(null, 0.01)]
    [InlineData(0.5, 0.5)]
    [InlineData(0.0, 0.0)]
    public void UniVS_GradientClip_IsOneNormOnTheNetworkAndTheSolver(double? userNorm, double expected)
    {
        var options = new UniVSOptions { NumClasses = Classes, ArchitectureOverride = Tiny(TinyResNet()), Seed = 3 };
        if (userNorm is { } norm) options.MaxGradNorm = norm;
        using var model = new UniVS<double>(Architecture(), options: options);
        AssertOneClipNorm(model, expected);
    }

    // The network's own clip, the default optimizer's clip, and the bound a tape step applies (the smaller positive one).
    private static void AssertOneClipNorm(SegmentationModelBase<double> model, double expected)
    {
        var optimizer = model.TrainingOptimizer as AiDotNet.Optimizers.GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>
            ?? throw new InvalidOperationException("The model built no gradient-based optimizer.");
        Assert.Equal(expected, model.MaxGradNormValue, 12);
        Assert.Equal(expected, optimizer.TapeStepGradientClipNorm, 12);
        Assert.Equal(expected, NeuralNetworkBase<double>.EffectiveGlobalGradNormClip(optimizer, model.MaxGradNormValue), 12);
    }
}

public sealed class SegmentationObjectiveContractTests
{
    [Fact]
    public void MatchedPoints_UseTheirOwnCoordinatesEvenForRepeatedSegments()
    {
        double[][] images = { new double[] { 1, 2, 3, 4, 5, 6, 7, 8 }, new double[] { 9, 10, 11, 12 } };
        var pairs = new[] { (0, 1), (1, 0), (0, 1) };
        double[] coords = { 0, 0, 0.25, 0.75, 0.5, 0.5, 1, 1, 0.75, 0.25, 0.75, 0.75 };
        double[] expanded = { 5, 6, 7, 8, 9, 10, 11, 12, 5, 6, 7, 8 };
        Assert.Equal(MaskPointSampling.Sample(expanded, 3, 2, 2, coords, 2, false),
            MaskPointSampling.SampleMatched(images, pairs, 2, 2, coords, 2));
    }

    [Fact]
    public void MaskDinoFamily_OptionCopiesKeepTheConfiguredGradientLimit()
    {
        var mask = new MaskDINOOptions { MaxGradNorm = 0.125 };
        var mixed = new MixedQueryTransformerOptions { MaxGradNorm = 0.25 };
        Assert.Equal(mask.MaxGradNorm, new MaskDINOOptions(mask).MaxGradNorm);
        Assert.Equal(mixed.MaxGradNorm, new MixedQueryTransformerOptions(mixed).MaxGradNorm);
    }

    [Fact]
    public void U2Seg_ExposesOnlySupportedHeadSettings()
    {
        var options = new U2SegOptions();
        Assert.Null(typeof(U2SegOptions).GetProperty("DropRate"));
        Assert.Null(typeof(U2SegOptions).GetProperty("IgnoreIndex"));
        Assert.Equal(28, options.NumClasses);
        Assert.Equal(800, options.NumInstanceClasses);
        options.Validate();
        var copy = new U2SegOptions(new U2SegOptions { NumClasses = 5, NumInstanceClasses = 0 });
        copy.Validate();
        Assert.Equal(5, copy.NumClasses);
        Assert.Equal(0, copy.NumInstanceClasses);
        Assert.Throws<ArgumentException>(() => new U2SegOptions { NumClasses = 0 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new U2SegOptions { NumInstanceClasses = -1 }.Validate());
    }
}

using System;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation.Video;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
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

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.ImageSegmentation,
        inputHeight: Size, inputWidth: Size, inputDepth: 3, outputSize: Classes);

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
    public void Mask2Former_DeclaredObjective_IsTheSetPredictionLossTrainDescends()
    {
        var configuration = Tiny(TinySwin());
        var model = new Mask2Former<double>(Architecture(), options: new Mask2FormerOptions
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
        double before = objective.EvaluateTrainingObjective(x, y);
        Assert.Equal(model.SetPredictionLoss(x, y).ToArray()[0], before, 12);
        // The set loss sums the class CE, BCE and Dice of every prediction: far above a per-pixel CE of the inference.
        Assert.True(before > Math.Log(Classes + 1), $"The set-prediction objective {before} is below one class CE term.");

        for (int step = 0; step < 5; step++) model.Train(x, y);
        model.SetTrainingMode(false);
        double after = objective.EvaluateTrainingObjective(x, y);
        Assert.True(after < before, $"Training did not lower the declared objective ({before} -> {after}).");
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

    /// <summary>The five set-prediction models on reduced configurations, built with <paramref name="seed"/>.</summary>
    private static NeuralNetworkBase<double> TinyModel(string name, int seed)
    {
        switch (name)
        {
            case "Mask2Former":
                var m2f = Tiny(TinyResNet());
                return new Mask2Former<double>(Architecture(), options: new Mask2FormerOptions
                { NumClasses = Classes, NumQueries = m2f.Queries, ArchitectureOverride = m2f, Seed = seed });
            case "OneFormer":
                return new OneFormer<double>(Architecture(), options: new OneFormerOptions
                {
                    NumClasses = Classes, NumQueries = 4, DropRate = 0.0, ChannelDimensions = new[] { 8, 16, 32, 64 },
                    StageDepths = new[] { 1, 1, 1, 1 }, AttentionHeads = new[] { 1, 2, 4, 8 }, DecoderDimension = 16,
                    WindowSize = 4, MlpRatio = 2, Seed = seed,
                });
            case "OMGSeg":
                var omg = Tiny(MultiScaleBackboneConfiguration.ConvNeXt(8, new[] { 1, 1, 2, 1 })) with
                { LinearClassHead = false, InputProjectionBias = false };
                return new OMGSeg<double>(Architecture(), options: new OMGSegOptions
                { NumClasses = Classes, NumQueries = omg.Queries, ArchitectureOverride = omg, TextDimOverride = 12, Seed = seed });
            case "XDecoder":
                var xd = new XDecoderConfiguration
                {
                    Backbone = TinySwin(), Hidden = 16, EncoderLayers = 2, EncoderFeedForward = 24, FeedForward = 32,
                    DecoderLayers = 3, Queries = 6, TextDim = 12, Classes = Classes,
                };
                return new XDecoder<double>(Architecture(), options: new XDecoderOptions
                { NumClasses = Classes, NumQueries = xd.Queries, ArchitectureOverride = xd, Seed = seed });
            case "DEVA":
                var deva = new DEVAConfiguration
                {
                    Image = Tiny(TinyResNet()),
                    Propagation = new DEVAPropagationConfiguration
                    { KeyEncoder = ResNetVariant.ResNet18, KeyDim = 8, ValueDim = 16, HiddenDim = 8, DecoderDim = 16, UpDim = 8 },
                };
                return new DEVA<double>(Architecture(), options: new DEVAOptions
                { NumClasses = Classes, ArchitectureOverride = deva, Seed = seed });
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
        // 28 semantic classes), is 28,481,884; the Cascade Mask R-CNN branch for 800 classes is 47,585,441 with the
        // library RPN's two-way objectness (detectron2's one-logit objectness is 771 fewer).
        var c = U2Seg<double>.PaperConfiguration(28);
        Assert.Equal(28_481_884, c.DenseParameterCount());
        Assert.Equal(47_585_441, c.InstanceParameterCount());
    }

    [Fact]
    public void U2Seg_CascadeBranch_CountMatchesTheBuiltHead()
    {
        var head = new AiDotNet.ComputerVision.Segmentation.Panoptic.CascadeMaskRCNNHead<float>(3);
        Assert.Equal(new U2SegConfiguration { InstanceClasses = 3 }.InstanceParameterCount(), head.ParameterCount);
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
            ArchitectureOverride = configuration,
            Seed = 13,
        });
        Assert.Equal(configuration.DenseParameterCount() + configuration.BatchNormStatistics(), model.GetParameterCount());

        var output = model.Predict(Image(6));
        Assert.Equal(new[] { 1, Classes, Size, Size }, output.Shape.ToArray());
        AssertTrainingStepMoves(model.Predict, (x, y) => model.Train(x, y));
    }

    [Fact]
    public void XDecoder_PaperConfiguration_ParameterCount()
    {
        // microsoft/X-Decoder segvlp_focalt_lang.yaml counted module by module: TransformerEncoderPixelDecoder at 512
        // (6 encoder layers, FFN 2048) 31,456,256; the decoder (101 queries, 9 layers, hidden 512) 38,730,240;
        // class_embed + logit_scale 262,145; the 12-layer language encoder (not built) 63,428,096. With Swin-T in place
        // of FocalNet-T the built network is 97,969,339 and the whole model 161.4M.
        var c = XDecoder<double>.PaperConfiguration(XDecoderModelSize.Tiny, 133, 101, 512, 512);
        Assert.Equal(27_520_698, c.Backbone.ParameterCount());
        Assert.Equal(31_456_256, c.PixelDecoderParameterCount());
        Assert.Equal(38_730_240, c.DecoderSpec.ParameterCount());
        Assert.Equal(262_145, c.ClassifierParameterCount());
        Assert.Equal(97_969_339, c.ParameterCount());
        Assert.Equal(63_428_096, c.LanguageEncoderParameterCount());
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
    [InlineData(XDecoderModelSize.Tiny, "Swin widths [96,192,384,768] depths [2,2,6,2] heads [3,6,12,24] window 7")]
    [InlineData(XDecoderModelSize.Base, "Swin widths [128,256,512,1024] depths [2,2,18,2] heads [4,8,16,32] window 12")]
    [InlineData(XDecoderModelSize.Large, "Swin widths [192,384,768,1536] depths [2,2,18,2] heads [6,12,24,48] window 12")]
    public void XDecoder_EachModelSize_ResolvesToItsPublishedConfiguration(XDecoderModelSize size, string backbone)
    {
        // microsoft/X-Decoder configs: the size's FocalT/Swin backbone with the 512-wide transformer-encoder pixel decoder
        // (6 layers), the 9-layer decoder and the 512-wide text space.
        var c = XDecoder<double>.PaperConfiguration(size, 133, 101, 512, 512);
        Assert.Equal(backbone, Describe(c.Backbone));
        Assert.Equal((512, 6, 9, 512), (c.Hidden, c.EncoderLayers, c.DecoderLayers, c.TextDim));
        var scaled = ((XDecoderModelSize[])Enum.GetValues(typeof(XDecoderModelSize)))
            .Select(s => Describe(XDecoder<double>.PaperConfiguration(s, 4, 6, Size, Size).Scaled(TestScale).Backbone));
        Assert.Equal(Enum.GetValues(typeof(XDecoderModelSize)).Length, scaled.Distinct().Count());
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
}

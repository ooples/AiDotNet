using System;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.OpenVocabulary;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tests.Helpers;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// The paper architectures of SAN (Xu et al. 2023), CAT-Seg (Cho et al. 2024), SED (Xie et al. 2024) and Mask-Adapter
/// (Li et al. 2025): analytic parameter counts of the official configurations against the counts of the official
/// PyTorch modules (image side; the text tower is the supplied encoder), the same count functions against tiny built
/// networks, output shapes, and a training step on the paper losses.
/// </summary>
/// <remarks>
/// The official counts were measured with torch 2.x, timm 0.9.16 and open_clip 2.24.0 by instantiating each
/// repository's modules (MendelXu/SAN, KU-CVLAB/CAT-Seg, xb534/SED, hustvl/MaskAdapter) at their default configs:
/// CLIP ViT-B/16 image tower 86,192,640; SAN side adapter with decoder 8,219,058 and background embedding 512; CAT-Seg
/// aggregator 2,308,961 and guidance upsamplers 2,359,680; ConvNeXt-B (convnext_base_w_320) 88,221,824 and SED's
/// decoder 1,376,396; ConvNeXt-L (convnext_large_d_320) 199,770,816, Mask-Adapter's head 14,907,568 and void embedding
/// 768. Paper-size networks are never built here.
/// </remarks>
public class OpenVocabularyArchitectureTests
{
    [Fact]
    public void ClassIndexMap_RequiresOneMaskPerImage()
    {
        var target = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { 4, 5 });
        Assert.Equal(new[] { 1, 4, 5 }, OpenVocabOps.ClassIndexMap(target, 1, 3).Shape.ToArray());
        Assert.Throws<ArgumentException>(() => OpenVocabOps.ClassIndexMap(target, 2, 3));
    }
    private const int Size = 64;
    private const int Classes = 3;
    private const int TextDim = 16;

    private static NeuralNetworkArchitecture<float> Arch(int size = Size) => new(
        InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep, 0, size, size, 3, Classes);

    private static DeterministicTextEncoder<float> Encoder() => new(TextDim);

    private static Tensor<float> Image(int seed, params int[] shape)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var data = new float[shape.Aggregate(1, (a, b) => a * b)];
        for (int i = 0; i < data.Length; i++) data[i] = (float)rng.NextDouble();
        return new Tensor<float>(shape, new Vector<float>(data));
    }

    private static Tensor<float> Labels(int seed, int classes, int size)
    {
        // Quadrants of distinct classes, so every class is present.
        var data = new float[size * size];
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
                data[y * size + x] = ((y < size / 2 ? 0 : 2) + (x < size / 2 ? 0 : 1) + seed) % classes;
        return new Tensor<float>(new[] { 1, size, size }, new Vector<float>(data));
    }

    // ---------------------------------------------------------------- paper parameter counts

    [Fact]
    public void SAN_PaperConfiguration_HasTheOfficialParameterCount()
        => Assert.Equal(86_192_640L + 8_219_058L + 512L, SAN<float>.AnalyticParameterCount(new SANOptions(), 512, 640, 640));

    [Fact]
    public void CATSeg_PaperConfiguration_HasTheOfficialParameterCount()
        => Assert.Equal(86_192_640L + 2_308_961L + 2_359_680L, CATSeg<float>.AnalyticParameterCount(new CATSegOptions(), 512));

    [Fact]
    public void SED_PaperConfiguration_HasTheOfficialParameterCount()
        => Assert.Equal(88_221_824L + 1_376_396L, SED<float>.AnalyticParameterCount(new SEDOptions(), 640));

    [Fact]
    public void MaskAdapter_PaperConfiguration_HasTheOfficialParameterCount()
        => Assert.Equal(199_770_816L + 14_907_568L + 768L, MaskAdapter<float>.AnalyticParameterCount(new MaskAdapterOptions(), 768));

    // ---------------------------------------------------------------- count functions vs built networks

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task SAN_CountFunction_MatchesTheBuiltNetwork()
    {
        await System.Threading.Tasks.Task.Yield();
        var options = OpenVocabularyTinyOptions.San(Classes);
        using var model = new SAN<float>(Arch(), Encoder(), options: options);
        Assert.Equal(SAN<float>.AnalyticParameterCount(options, TextDim, Size, Size), (long)model.GetParameterCount());
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task CATSeg_CountFunction_MatchesTheBuiltNetwork()
    {
        await System.Threading.Tasks.Task.Yield();
        var options = OpenVocabularyTinyOptions.CatSeg(Classes);
        using var model = new CATSeg<float>(Arch(), Encoder(), options: options);
        Assert.Equal(CATSeg<float>.AnalyticParameterCount(options, TextDim), (long)model.GetParameterCount());
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task SED_CountFunction_MatchesTheBuiltNetwork()
    {
        await System.Threading.Tasks.Task.Yield();
        var options = OpenVocabularyTinyOptions.Sed(Classes);
        using var model = new SED<float>(Arch(), Encoder(), options: options);
        Assert.Equal(SED<float>.AnalyticParameterCount(options, TextDim), (long)model.GetParameterCount());
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task MaskAdapter_CountFunction_MatchesTheBuiltNetwork()
    {
        await System.Threading.Tasks.Task.Yield();
        var options = OpenVocabularyTinyOptions.MaskAdapter(Classes);
        using var model = new MaskAdapter<float>(Arch(), Encoder(), options: options);
        Assert.Equal(MaskAdapter<float>.AnalyticParameterCount(options, TextDim), (long)model.GetParameterCount());
    }

    // ---------------------------------------------------------------- shapes

    private static OpenVocabSegmentationBase<float> Build(string model) => model switch
    {
        "SAN" => new SAN<float>(Arch(), Encoder(), options: OpenVocabularyTinyOptions.San(Classes)),
        "CATSeg" => new CATSeg<float>(Arch(), Encoder(), options: OpenVocabularyTinyOptions.CatSeg(Classes)),
        "SED" => new SED<float>(Arch(), Encoder(), options: OpenVocabularyTinyOptions.Sed(Classes)),
        "MaskAdapter" => new MaskAdapter<float>(Arch(), Encoder(), options: OpenVocabularyTinyOptions.MaskAdapter(Classes)),
        _ => throw new ArgumentOutOfRangeException(nameof(model)),
    };

    [Theory(Timeout = 120000)]
    [InlineData("SAN")]
    [InlineData("CATSeg")]
    [InlineData("SED")]
    [InlineData("MaskAdapter")]
    public async System.Threading.Tasks.Task Predict_GivesOneMapPerClassAtTheInputSize(string name)
    {
        await System.Threading.Tasks.Task.Yield();
        using var model = Build(name);
        var batched = model.Predict(Image(1, 2, 3, Size, Size));
        Assert.Equal(new[] { 2, Classes, Size, Size }, batched.Shape.ToArray());
        var single = model.Predict(Image(1, 3, Size, Size));
        Assert.Equal(new[] { Classes, Size, Size }, single.Shape.ToArray());
        Assert.All(batched.ToArray(), v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));

        // Querying other names gives one map per queried name.
        var result = model.SegmentWithText(Image(2, 3, Size, Size), new[] { "a", "b", "c", "d", "e" });
        Assert.Equal(5, result.Scores.Length);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task SAN_PredictsTheSumOverQueriesOfClassProbabilityTimesMask()
    {
        await System.Threading.Tasks.Task.Yield();
        // semantic_inference: sum_q softmax(class_q)[k] * sigmoid(mask_q), at most one per query.
        var options = OpenVocabularyTinyOptions.San(Classes);
        using var model = new SAN<float>(Arch(), Encoder(), options: options);
        var output = model.Predict(Image(3, 3, Size, Size));
        Assert.All(output.ToArray(), v => Assert.InRange(v, 0f, options.NumQueries + 1e-4f));
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task MaskAdapter_PredictsProbabilities()
    {
        await System.Threading.Tasks.Task.Yield();
        // One zero-shot mask per class partitions the pixels, so sum_m softmax(class_m)[k] * mask_m is at most one.
        using var model = Build("MaskAdapter");
        var output = model.Predict(Image(3, 3, Size, Size));
        Assert.All(output.ToArray(), v => Assert.InRange(v, 0f, 1f + 1e-5f));
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task CATSeg_MoreClassesThanThePaddingLength_KeepsTheHighestCostClasses()
    {
        await System.Threading.Tasks.Task.Yield();
        var options = OpenVocabularyTinyOptions.CatSeg(Classes);
        using var model = new CATSeg<float>(Arch(), Encoder(), options: options);
        var names = Enumerable.Range(0, options.ClassPaddingLength + 3).Select(i => "name " + i).ToArray();
        var result = model.SegmentWithText(Image(4, 3, Size, Size), names);
        Assert.Equal(names.Length, result.Scores.Length);
        // Three classes are rejected before aggregation: they win no pixel.
        Assert.True(result.Scores.Count(s => s == 0f) >= 3);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task SED_EarlyRejectionKeepingEveryClass_EqualsFullDecoding()
    {
        await System.Threading.Tasks.Task.Yield();
        var full = OpenVocabularyTinyOptions.Sed(Classes);
        var rejecting = OpenVocabularyTinyOptions.Sed(Classes);
        rejecting.EarlyRejectionTopK = Classes;
        using var a = new SED<float>(Arch(), Encoder(), options: full);
        using var b = new SED<float>(Arch(), Encoder(), options: rejecting);
        var image = Image(5, 1, 3, Size, Size);
        var x = a.Predict(image).ToArray();
        var y = b.Predict(image).ToArray();
        for (int i = 0; i < x.Length; i++) Assert.Equal(x[i], y[i], 4);

        // Top-1 rejection scores every rejected class -100.
        var top1 = OpenVocabularyTinyOptions.Sed(Classes);
        top1.EarlyRejectionTopK = 1;
        using var c = new SED<float>(Arch(), Encoder(), options: top1);
        Assert.All(c.Predict(image).ToArray(), v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));
    }

    // ---------------------------------------------------------------- training

    private static float[] ParametersOf(System.Collections.Generic.IEnumerable<ILayer<float>> layers)
        => layers.SelectMany(l => l.GetParameters().ToArray()).ToArray();

    private static void AssertTrainStepLearns(OpenVocabSegmentationBase<float> model, Func<float[]>? frozen)
    {
        var image = Image(6, 1, 3, Size, Size);
        var labels = Labels(0, Classes, Size);
        var before = model.Predict(image).ToArray();
        var frozenBefore = frozen?.Invoke();

        model.Train(image, labels);

        var parameters = model.GetParameters().ToArray();
        Assert.All(parameters, v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));
        var after = model.Predict(image).ToArray();
        Assert.All(after, v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));
        Assert.Contains(Enumerable.Range(0, before.Length), i => before[i] != after[i]);
        if (frozen is not null) Assert.Equal(frozenBefore, frozen());
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task SAN_TrainStep_LearnsWithCLIPFrozenExceptItsPositions()
    {
        await System.Threading.Tasks.Task.Yield();
        using var model = new SAN<float>(Arch(), Encoder(), options: OpenVocabularyTinyOptions.San(Classes));
        var clip = model.Network.Clip;
        AssertTrainStepLearns(model, () => ParametersOf(clip.AllLayers().Where(l => !ReferenceEquals(l, clip.PositionalEmbedding))));
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task CATSeg_TrainStep_LearnsWithCLIPFrozenExceptAttention()
    {
        await System.Threading.Tasks.Task.Yield();
        using var model = new CATSeg<float>(Arch(), Encoder(), options: OpenVocabularyTinyOptions.CatSeg(Classes));
        var clip = model.Network.Clip;
        // The key projections, MLPs and norms stay; the query and value weights train.
        AssertTrainStepLearns(model, () => ParametersOf(clip.Blocks.SelectMany(b => new ILayer<float>[] { b.Key, b.Fc, b.Projection, b.Norm1 })));
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task SED_TrainStep_Learns()
    {
        await System.Threading.Tasks.Task.Yield();
        using var model = new SED<float>(Arch(), Encoder(), options: OpenVocabularyTinyOptions.Sed(Classes));
        AssertTrainStepLearns(model, null);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task MaskAdapter_TrainStep_LearnsWithCLIPFrozen()
    {
        await System.Threading.Tasks.Task.Yield();
        using var model = new MaskAdapter<float>(Arch(), Encoder(), options: OpenVocabularyTinyOptions.MaskAdapter(Classes));
        var clip = model.Network.Clip;
        AssertTrainStepLearns(model, () => ParametersOf(clip.AllLayers()));
    }

    // Ignored pixels carry no class target (SAN: in no ground-truth segment; SED: an all-zero one-hot row, as the official
    // code's num_classes column that is dropped). So which value marks them cannot change the loss or the gradients,
    // while giving the same pixels a real class does.
    private static Tensor<float> WithRegion(Tensor<float> labels, float value)
    {
        var copy = new Tensor<float>(labels.Shape.ToArray(), new Vector<float>(labels.ToArray()));
        for (int y = 0; y < 8; y++)
            for (int x = 0; x < Size; x++) copy[0, y, x] = value;
        return copy;
    }

    private static void AssertIgnoredPixelsCarryNoTarget(
        Func<int, OpenVocabSegmentationBase<float>> build, Func<OpenVocabSegmentationBase<float>, Tensor<float>, Tensor<float>, Tensor<float>> loss)
    {
        var image = Image(8, 1, 3, Size, Size);
        var labels = Labels(0, Classes, Size);
        using var a = build(255);
        using var b = build(200);
        float lossA = loss(a, image, WithRegion(labels, 255))[0];
        float lossB = loss(b, image, WithRegion(labels, 200))[0];
        Assert.Equal(lossA, lossB);
        Assert.NotEqual(lossA, loss(a, image, WithRegion(labels, 1))[0]);

        // One training step from the same weights moves them identically: the gradients are the same.
        a.Train(image, WithRegion(labels, 255));
        b.Train(image, WithRegion(labels, 200));
        Assert.Equal(a.GetParameters().ToArray(), b.GetParameters().ToArray());
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task SAN_IgnoredPixels_CarryNoTarget()
    {
        await System.Threading.Tasks.Task.Yield();
        AssertIgnoredPixelsCarryNoTarget(ignore =>
        {
            var options = OpenVocabularyTinyOptions.San(Classes);
            options.IgnoreIndex = ignore;
            return new SAN<float>(Arch(), Encoder(), options: options);
        }, (m, x, y) => ((SAN<float>)m).SetPredictionLoss(x, y));
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task SED_IgnoredPixels_CarryNoTarget()
    {
        await System.Threading.Tasks.Task.Yield();
        AssertIgnoredPixelsCarryNoTarget(ignore =>
        {
            var options = OpenVocabularyTinyOptions.Sed(Classes);
            options.IgnoreIndex = ignore;
            return new SED<float>(Arch(), Encoder(), options: options);
        }, (m, x, y) => ((SED<float>)m).PaperLoss(x, y));
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task IgnoreIndex_IsAcceptedAndLeavesIgnoredPixelsOut()
    {
        await System.Threading.Tasks.Task.Yield();
        var options = OpenVocabularyTinyOptions.CatSeg(Classes);
        options.IgnoreIndex = 255;
        using var model = new CATSeg<float>(Arch(), Encoder(), options: options);
        var labels = Labels(1, Classes, Size);
        for (int i = 0; i < Size; i++) labels[0, 0, i] = 255;
        var image = Image(7, 1, 3, Size, Size);
        var loss = model.PaperLoss(image, labels);
        Assert.True(!float.IsNaN(loss[0]) && !float.IsInfinity(loss[0]));
    }

    // ---------------------------------------------------------------- forward parity with the official code

    // tools/reference-data/open_vocab_reference.py: the official modules of MendelXu/SAN (with open_clip 2.16's CLIP ViT
    // and timm's side ViT), KU-CVLAB/CAT-Seg, xb534/SED and hustvl/MaskAdapter (with timm's ConvNeXt under open_clip's
    // TimmModel), at small configurations, every tensor filled from the shared formula under the checkpoint's own name,
    // run in float64. The text towers are not run: the class embeddings are a fixed table on both sides.
    private const double ReferenceTolerance = 1e-8;

    private static readonly Lazy<SegmentationReferenceData> Reference = new(() => SegmentationReferenceData.Load("open_vocab_reference.json"));

    private static int[] Ints(System.Text.Json.JsonElement config, string name) => SegmentationReferenceData.Ints(config.GetProperty(name));

    private static int Int(System.Text.Json.JsonElement config, string name) => config.GetProperty(name).GetInt32();

    // The generator's text_table: normalize(uniform("text.embeddings")) as [classes, prompts, dim].
    private static Tensor<double> TextTable(int classes, int prompts, int dim)
    {
        uint hash = SegmentationReferenceData.NameHash("text.embeddings");
        var values = new double[classes * prompts * dim];
        for (int r = 0; r < classes * prompts; r++)
        {
            double norm = 0;
            for (int j = 0; j < dim; j++)
            {
                double u = SegmentationReferenceData.Uniform(hash, r * dim + j);
                values[r * dim + j] = u;
                norm += u * u;
            }
            norm = Math.Sqrt(norm);
            for (int j = 0; j < dim; j++) values[r * dim + j] /= norm;
        }
        return new Tensor<double>(values, new[] { classes, prompts, dim });
    }

    private static OpenVocabLayerFactory<double> Factory()
        => new(AiDotNetEngine.Current, new System.Collections.Generic.List<AiDotNet.NeuralNetworks.Layers.LayerBase<double>>(), new Random(1));

    private static SanConfiguration SanReferenceConfiguration(System.Text.Json.JsonElement config)
    {
        int depth = Int(config, "side_depth");
        return new SanConfiguration
        {
            Clip = new ClipVisionTransformerConfiguration
            {
                PatchSize = Int(config, "clip_patch"),
                Width = Int(config, "clip_width"),
                Layers = Int(config, "clip_layers"),
                Heads = Int(config, "clip_heads"),
                OutputDim = Int(config, "output_dim"),
                PositionGrid = Int(config, "position_grid"),
            },
            FeatureLastLayer = Int(config, "feature_last_layer"),
            ClipResolution = 0.5,
            SideWidth = Int(config, "side_width"),
            SideDepth = depth,
            SideHeads = Int(config, "side_heads"),
            SidePatchSize = Int(config, "side_patch"),
            ImageHeight = Int(config, "image_size"),
            ImageWidth = Int(config, "image_size"),
            Queries = Int(config, "queries"),
            FusionMap = new[] { (0, 0), (1, 1), (2, 2), (3, 3) },
            DeepSupervision = new[] { depth - 1, depth },
            DecoderChannels = Int(config, "decoder_channels"),
            DecoderLayers = 3,
        };
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task SAN_Network_MatchesTheOfficialImplementation()
    {
        await System.Threading.Tasks.Task.Yield();
        var data = Reference.Value;
        var san = data.Root.GetProperty("san");
        var config = san.GetProperty("config");
        var configuration = SanReferenceConfiguration(config);
        int dim = Int(config, "output_dim"), classes = Int(config, "classes"), size = Int(config, "image_size");
        Assert.Equal(san.GetProperty("parameter_count").GetInt64(),
            ClipVisionTransformer<double>.ParameterCount(configuration.Clip) + SanNetwork<double>.AdapterParameterCount(configuration, dim));

        var network = new SanNetwork<double>(Factory(), configuration, dim);
        network.LoadTorchWeights(SegmentationReferenceData.Source());
        var text = TextTable(classes, 1, dim).Reshape(new[] { classes, dim });
        var outputs = network.Forward(SegmentationReferenceData.Input(new[] { 2, 3, size, size }), text,
            san.GetProperty("logit_scale").GetDouble(), all: true);
        var masks = san.GetProperty("masks");
        var logits = san.GetProperty("class_logits");
        Assert.Equal(masks.GetArrayLength(), outputs.Count);
        for (int i = 0; i < outputs.Count; i++)
        {
            data.AssertMatches($"SAN masks {i}", masks[i], outputs[i].Masks, ReferenceTolerance);
            data.AssertMatches($"SAN class logits {i}", logits[i], outputs[i].ClassLogits, ReferenceTolerance);
        }
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task SAN_Predict_MatchesTheOfficialSemanticInference()
    {
        await System.Threading.Tasks.Task.Yield();
        var data = Reference.Value;
        var san = data.Root.GetProperty("san");
        var config = san.GetProperty("config");
        int dim = Int(config, "output_dim"), classes = Int(config, "classes"), size = Int(config, "image_size");
        var names = Enumerable.Range(0, classes).Select(k => $"class{k}").ToArray();
        // The official classifier caches each name's template-averaged embedding; every prompt of a name encodes to
        // that name's row here, so SAN's own prompt ensemble averages to the same table.
        var table = TextTable(classes, 1, dim).ToArray();
        var encoder = new DeterministicTextEncoder<double>(dim);
        for (int k = 0; k < classes; k++)
        {
            var row = table.Skip(k * dim).Take(dim).ToArray();
            encoder.With(names[k], row);
            foreach (var template in PromptEnsemble<double>.VildTemplates) encoder.With(template.Replace("{}", names[k]), row);
        }
        var options = new SANOptions
        {
            NumClasses = classes,
            ClassNames = names,
            Temperature = 1.0 / san.GetProperty("logit_scale").GetDouble(),
            ClipWidth = Int(config, "clip_width"),
            ClipLayers = Int(config, "clip_layers"),
            ClipHeads = Int(config, "clip_heads"),
            ClipPatchSize = Int(config, "clip_patch"),
            ClipPretrainingImageSize = Int(config, "position_grid") * Int(config, "clip_patch"),
            ClipResolutionScale = 0.5,
            FeatureLastLayer = Int(config, "feature_last_layer"),
            SideAdapterWidth = Int(config, "side_width"),
            SideAdapterDepth = Int(config, "side_depth"),
            SideAdapterHeads = Int(config, "side_heads"),
            SideAdapterPatchSize = Int(config, "side_patch"),
            NumQueries = Int(config, "queries"),
            MaskDecoderChannels = Int(config, "decoder_channels"),
        };
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep, 0, size, size, 3, classes);
        using var model = new SAN<double>(architecture, encoder, options: options);
        model.LoadTorchWeights(SegmentationReferenceData.Source());
        var output = model.Predict(SegmentationReferenceData.Input(new[] { 2, 3, size, size }));
        data.AssertMatches("SAN semantic", san.GetProperty("semantic"), output, ReferenceTolerance);
    }

    [Theory(Timeout = 300000)]
    [InlineData("padded")]
    [InlineData("truncated")]
    public async System.Threading.Tasks.Task CATSeg_Network_MatchesTheOfficialImplementation(string name)
    {
        await System.Threading.Tasks.Task.Yield();
        var data = Reference.Value;
        var catseg = data.Root.GetProperty("catseg");
        var config = catseg.GetProperty("config");
        int dim = Int(config, "output_dim");
        var configuration = new CatSegConfiguration
        {
            Clip = new ClipVisionTransformerConfiguration
            {
                PatchSize = Int(config, "clip_patch"),
                Width = Int(config, "clip_width"),
                Layers = Int(config, "clip_layers"),
                Heads = Int(config, "clip_heads"),
                OutputDim = dim,
                PositionGrid = Int(config, "position_grid"),
            },
            ClipResolution = Int(config, "clip_resolution"),
            GuidanceLayers = Ints(config, "guidance_layers"),
            Prompts = 1,
            Hidden = Int(config, "hidden"),
            TextGuidance = Int(config, "text_guidance"),
            AppearanceGuidance = Int(config, "appearance_guidance"),
            DecoderDims = Ints(config, "decoder_dims"),
            DecoderGuidanceDims = Ints(config, "decoder_guidance_dims"),
            DecoderGuidanceProjDims = Ints(config, "decoder_guidance_proj_dims"),
            Layers = Int(config, "layers"),
            Heads = Int(config, "heads"),
            Pooling = Int(config, "pooling"),
            Window = Int(config, "window"),
            PadLength = Int(config, "pad_length"),
        };
        Assert.Equal(catseg.GetProperty("parameter_count").GetInt64(),
            ClipVisionTransformer<double>.ParameterCount(configuration.Clip) + CatSegNetwork<double>.HeadParameterCount(configuration, dim));

        var network = new CatSegNetwork<double>(Factory(), configuration, dim);
        network.LoadTorchWeights(SegmentationReferenceData.Source());
        var c = catseg.GetProperty("cases").GetProperty(name);
        int batch = c.GetProperty("batch").GetInt32(), classes = c.GetProperty("classes").GetInt32(), size = c.GetProperty("image_size").GetInt32();
        var logits = network.Forward(SegmentationReferenceData.Input(new[] { batch, 3, size, size }), TextTable(classes, 1, dim));
        data.AssertMatches($"CAT-Seg {name}", c.GetProperty("logits"), logits, ReferenceTolerance);
    }

    private static ClipConvNeXtConfiguration ConvNeXtReferenceConfiguration(System.Text.Json.JsonElement config, bool mlpHead)
        => new() { Dims = Ints(config, "dims"), Depths = Ints(config, "depths"), OutputDim = Int(config, "output_dim"), MlpHead = mlpHead };

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task SED_Network_MatchesTheOfficialImplementation()
    {
        await System.Threading.Tasks.Task.Yield();
        var data = Reference.Value;
        var sed = data.Root.GetProperty("sed");
        var config = sed.GetProperty("config");
        var configuration = new SedConfiguration
        {
            Clip = ConvNeXtReferenceConfiguration(config, mlpHead: false),
            ClipResolution = Int(config, "clip_resolution"),
            Prompts = Int(config, "prompts"),
            Hidden = Int(config, "hidden"),
            DecoderDims = Ints(config, "decoder_dims"),
            DecoderGuidanceProjDims = Ints(config, "decoder_guidance_proj_dims"),
            Heads = Int(config, "heads"),
            Pooling = Int(config, "pooling"),
            KernelSizes = Ints(config, "kernel_sizes"),
        };
        Assert.Equal(sed.GetProperty("decoder_parameter_count").GetInt64(), SedNetwork<double>.DecoderParameterCount(configuration));
        Assert.Equal(sed.GetProperty("parameter_count").GetInt64(),
            ClipConvNeXt<double>.ParameterCount(configuration.Clip) + SedNetwork<double>.DecoderParameterCount(configuration));

        int dim = configuration.Clip.OutputDim, size = Int(config, "image_size");
        var network = new SedNetwork<double>(Factory(), configuration, dim);
        network.LoadTorchWeights(SegmentationReferenceData.Source());
        var outputs = network.Forward(SegmentationReferenceData.Input(new[] { 2, 3, size, size }),
            TextTable(Int(config, "classes"), configuration.Prompts, dim), withAuxiliary: true, rejectEarly: false);
        var expected = sed.GetProperty("outputs");
        Assert.Equal(expected.GetArrayLength(), outputs.Count);
        // The prediction, then the auxiliary maps at strides 32, 16 and 8 (the reference's mask_aux, mask_aux0, mask_aux1).
        for (int i = 0; i < outputs.Count; i++) data.AssertMatches($"SED output {i}", expected[i], outputs[i], ReferenceTolerance);
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task MaskAdapter_Network_MatchesTheOfficialImplementation()
    {
        await System.Threading.Tasks.Task.Yield();
        var data = Reference.Value;
        var reference = data.Root.GetProperty("mask_adapter");
        var config = reference.GetProperty("config");
        var configuration = new MaskAdapterConfiguration
        {
            Clip = ConvNeXtReferenceConfiguration(config, mlpHead: true),
            ClipResolution = Int(config, "clip_resolution"),
            MaskInChannels = Int(config, "mask_in_channels"),
            Channels = Int(config, "channels"),
            OutputMaps = Int(config, "output_maps"),
            Blocks = 3,
        };
        Assert.Equal(reference.GetProperty("parameter_count").GetInt64(),
            ClipConvNeXt<double>.ParameterCount(configuration.Clip) + MaskAdapterNetwork<double>.AdapterParameterCount(configuration));

        int dim = configuration.Clip.OutputDim, size = configuration.ClipResolution, n = Int(config, "masks"), m = Int(config, "mask_size");
        var network = new MaskAdapterNetwork<double>(Factory(), configuration, dim);
        network.LoadTorchWeights(SegmentationReferenceData.Source());
        var (features, dense) = network.Encode(SegmentationReferenceData.Input(new[] { 2, 3, size, size }));
        data.AssertMatches("Mask-Adapter dense embeddings", reference.GetProperty("dense"), dense, ReferenceTolerance);

        // The generator's soft masks: 0.5 + 0.5 cos(0.37 i + 0.1 floor(i / 32)) over the flat index.
        var maskValues = new double[2 * n * m * m];
        for (int i = 0; i < maskValues.Length; i++) maskValues[i] = 0.5 + 0.5 * Math.Cos(0.37 * i + 0.1 * (i / 32));
        var masks = new Tensor<double>(maskValues, new[] { 2, n, m, m });
        int classes = Int(config, "classes");
        var text = TextTable(classes, 1, dim).Reshape(new[] { classes, dim });
        var logits = network.Classify(features, dense, masks, text, reference.GetProperty("logit_scale").GetDouble());
        data.AssertMatches("Mask-Adapter logits", reference.GetProperty("logits"), logits, ReferenceTolerance);
    }
}

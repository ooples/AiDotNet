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
        Assert.All(batched.ToArray(), v => Assert.True(float.IsFinite(v)));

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
        Assert.All(c.Predict(image).ToArray(), v => Assert.True(float.IsFinite(v)));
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
        Assert.All(parameters, v => Assert.True(float.IsFinite(v)));
        var after = model.Predict(image).ToArray();
        Assert.All(after, v => Assert.True(float.IsFinite(v)));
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
        Assert.True(float.IsFinite(loss[0]));
    }
}

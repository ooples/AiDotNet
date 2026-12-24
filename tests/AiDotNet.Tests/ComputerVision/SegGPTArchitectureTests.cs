using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ActiveLearning.Core;
using AiDotNet.ActiveLearning.Data;
using AiDotNet.ActiveLearning.Strategies.Uncertainty;
using AiDotNet.ComputerVision.Segmentation.Interactive;
using AiDotNet.CurriculumLearning.DifficultyEstimators;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// SegGPT (Wang et al., ICCV 2023; baaivision/Painter, ported as HuggingFace <c>SegGptForImageSegmentation</c>) as the
/// paper builds it (#3064 stage 8): the parameter count of the published ViT-L from a count mirroring the construction,
/// the same count against the built network of a small configuration, fixed-weight equality with the HuggingFace model
/// (tools/reference-data/seggpt_reference.py), the masked half of the mask stream never being read, and a training step.
/// </summary>
public class SegGPTArchitectureTests
{
    private const double Tolerance = 1e-8;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        const string name = "seggpt_reference.json";
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    // The reference's small configuration: a 64x32 canvas of 8-pixel patches, 32 wide, 4 layers, 4 heads, MLP 64,
    // a 32-pixel position table, merged after layer 1, layers 2 and 3 decoded 16 wide.
    private static SegGPTOptions Small(double dropRate = 0.0) => new()
    {
        PatchSize = 8, HiddenSize = 32, NumLayers = 4, NumHeads = 4, MlpDim = 64, PretrainImageSize = 32, MergeIndex = 1,
        IntermediateLayerIndices = new[] { 2, 3 }, DecoderHiddenSize = 16, DropRate = dropRate,
    };

    private static NeuralNetworkArchitecture<double> Architecture(int height, int width) =>
        new(InputType.ThreeDimensional, NeuralNetworkTaskType.ImageSegmentation, NetworkComplexity.Deep,
            inputSize: 0, inputHeight: height, inputWidth: width, inputDepth: 3, outputSize: 3);

    private static Tensor<double> Pattern(Func<int, double> f, params int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = f(i);
        return new Tensor<double>(values, shape);
    }

    private static Tensor<double> Canvas(params int[] shape) => Pattern(i => 0.5 + 0.5 * Math.Sin(0.1 * i + 0.3), shape);

    /// <summary>
    /// The parameters of <c>SegGptForImageSegmentation</c>, counted as the network is built: five tokens, the position
    /// table (class token and pretraining grid), the patch convolution; per layer the relative tables (2·gh − 1 and
    /// 2·gw − 1 rows of the head width), qkv, the projection, the MLP and two LayerNorms; the final LayerNorm; the decoder
    /// embedding of the concatenated layers, the 3x3 convolution, its LayerNorm and the 1x1 head.
    /// </summary>
    private static long ParameterCount(int height, int width, int patch, int hidden, int layers, int heads, int mlp,
        int pretrainImageSize, int decodedLayers, int decoderHidden, int channels = 3)
    {
        long d = hidden, hd = hidden / heads, gh = height / patch, gw = width / patch, p = pretrainImageSize / patch;
        long embeddings = 5 * d + (p * p + 1) * d + (channels * patch * patch * d + d);
        long layer = (2 * gh - 1) * hd + (2 * gw - 1) * hd + (d * 3 * d + 3 * d) + (d * d + d) + (d * mlp + mlp) + (mlp * d + d) + 2 * (2 * d);
        long decoder = (decodedLayers * d * patch * patch * decoderHidden + patch * patch * decoderHidden)
            + (decoderHidden * decoderHidden * 9 + decoderHidden) + 2 * decoderHidden + (decoderHidden * channels + channels);
        return embeddings + layers * layer + 2 * d + decoder;
    }

    [Fact]
    public void ParameterCount_OfThePaperConfiguration_IsThePublishedModels()
    {
        // seggpt-vit-large (SegGptConfig defaults): torch counts 370,723,203 parameters.
        var o = new SegGPTOptions();
        long count = ParameterCount(896, 448, o.PatchSize, o.HiddenSize, o.NumLayers, o.NumHeads, o.MlpDim, o.PretrainImageSize,
            o.IntermediateLayerIndices.Length, o.DecoderHiddenSize);
        Assert.Equal(370_723_203L, count);
        Assert.Equal(Data.Value.GetProperty("paper_parameter_count").GetInt64(), count);
    }

    [Fact]
    public void ParameterCount_MatchesTheBuiltNetwork()
    {
        var model = new SegGPT<double>(Architecture(64, 32), options: Small());
        long expected = ParameterCount(64, 32, 8, 32, 4, 4, 64, 32, 2, 16);
        Assert.Equal(expected, model.ParameterCount);
        Assert.Equal(expected, (long)model.GetParameters().Length);
        Assert.Equal(Data.Value.GetProperty("cases").GetProperty("Batch1").GetProperty("parameter_count").GetInt64(), expected);
    }

    [Fact]
    public void Defaults_AreThePapers()
    {
        var o = new SegGPTOptions();
        Assert.Equal(SegGPTModelSize.ViTLarge, o.ModelSize);
        Assert.Equal((16, 1024, 24, 16, 4096, 224, 2, 64), (o.PatchSize, o.HiddenSize, o.NumLayers, o.NumHeads, o.MlpDim,
            o.PretrainImageSize, o.MergeIndex, o.DecoderHiddenSize));
        Assert.Equal(new[] { 5, 11, 17, 23 }, o.IntermediateLayerIndices);
        Assert.Equal(0.1, o.DropRate);
        Assert.Equal(3, o.NumClasses);
        Assert.Throws<ArgumentException>(() => new SegGPTOptions { NumClasses = 2 }.Validate());
        Assert.Throws<ArgumentException>(() => new SegGPTOptions { IntermediateLayerIndices = new[] { 2, 11 } }.Validate());
    }

    [Theory]
    [InlineData("Batch2")]
    [InlineData("Batch1")]
    public void SegGPT_MatchesHuggingFace(string name)
    {
        var expected = Data.Value.GetProperty("cases").GetProperty(name);
        int[] inputShape = expected.GetProperty("input_shape").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        var output = expected.GetProperty("output");
        int[] outputShape = output.GetProperty("shape").EnumerateArray().Select(v => v.GetInt32()).ToArray();

        var model = new SegGPT<double>(Architecture(64, 32), options: Small());
        model.LoadTorchWeights(TorchTensorSource.From(Weights));
        model.SetTrainingMode(false);
        var actual = model.Predict(Canvas(inputShape));

        Assert.Equal(outputShape, actual.Shape.ToArray());
        double[] values = actual.Contiguous().ToArray();
        int stride = Data.Value.GetProperty("sample_stride").GetInt32();
        double[] samples = output.GetProperty("samples").EnumerateArray().Select(v => v.GetDouble()).ToArray();
        for (int k = 0; k < samples.Length; k++)
            Assert.True(Math.Abs(samples[k] - values[k * stride]) <= Tolerance,
                $"{name}[{k * stride}]: reference {samples[k]:R}, AiDotNet {values[k * stride]:R}.");
        double sum = output.GetProperty("sum").GetDouble(), absSum = output.GetProperty("abs_sum").GetDouble();
        Assert.True(Math.Abs(sum - values.Sum()) <= Tolerance * Math.Max(1.0, absSum), $"{name} sum: reference {sum:R}, AiDotNet {values.Sum():R}.");

        // SegGptLoss: the mask canvas is the prompt mask over the labels, scored on the masked patches only.
        int b = inputShape[0];
        var canvas = Canvas(inputShape);
        var labels = Pattern(i => 0.5 + 0.5 * Math.Cos(0.07 * i), b, 3, 32, 32);
        var promptMasks = Slice(canvas, 3, 0, 32);
        var target = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorConcatenate(new[] { promptMasks, labels }, 2);
        double loss = new SegGPTInContextLoss<double>(8).ComputeTapeLoss(actual, target).ToArray()[0];
        double reference = expected.GetProperty("loss").GetDouble();
        Assert.True(Math.Abs(loss - reference) <= 1e-10, $"{name} loss: reference {reference:R}, AiDotNet {loss:R}.");
    }

    // canvas[:, firstChannel:firstChannel + 3, row:row + rows]
    private static Tensor<double> Slice(Tensor<double> canvas, int firstChannel, int row, int rows)
        => AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorSlice(canvas, new[] { 0, firstChannel, row, 0 },
            new[] { canvas.Shape[0], 3, rows, canvas.Shape[3] }).Contiguous();

    [Fact]
    public void Predict_ReturnsTheCanvas_AndNeverReadsTheMaskedHalfOfTheMaskStream()
    {
        var model = new SegGPT<double>(Architecture(64, 32), options: Small());
        var canvas = Canvas(1, 6, 64, 32);
        var output = model.Predict(canvas);
        Assert.Equal(new[] { 1, 3, 64, 32 }, output.Shape.ToArray());
        Assert.Equal(new[] { 3, 64, 32 }, model.Predict(Canvas(3, 64, 32)).Shape.ToArray());
        // Another size is resized to the canvas and back.
        var smaller = Canvas(2, 6, 48, 40);
        var resized = model.Predict(smaller);
        Assert.Equal(new[] { 2, 3, 48, 40 }, resized.Shape.ToArray());
        for (int c = 3; c < 6; c++)
            for (int x = 0; x < 40; x++) smaller[0, c, 24, x] = 100.0;
        Assert.Equal(resized.ToArray(), model.Predict(smaller).ToArray());

        var singleRow = Canvas(1, 6, 1, 32);
        var noPrompt = model.Predict(singleRow).ToArray();
        for (int c = 3; c < 6; c++)
            for (int x = 0; x < 32; x++) singleRow[0, c, 0, x] = 100.0;
        Assert.Equal(noPrompt, model.Predict(singleRow).ToArray());

        var altered = canvas.Clone();
        for (int c = 3; c < 6; c++)
            for (int y = 32; y < 64; y++)
                for (int x = 0; x < 32; x++) altered[0, c, y, x] = -7.0 + 0.01 * (x + y);
        Assert.Equal(output.ToArray(), model.Predict(altered).ToArray());
        var promptChanged = canvas.Clone();
        promptChanged[0, 3, 0, 0] = 5.0;
        Assert.NotEqual(output.ToArray(), model.Predict(promptChanged).ToArray());
    }

    [Fact]
    public void SampleScoring_IgnoresPromptErrorsAndMatchesTapeLoss()
    {
        using var model = new SegGPT<double>(Architecture(64, 32), options: Small());
        var scorer = Assert.IsAssignableFrom<ITensorSampleLoss<double>>(model.DefaultLossFunction);
        var loss = Assert.IsType<SegGPTInContextLoss<double>>(scorer);
        var predicted = new Tensor<double>(new[] { 1, 3, 64, 32 });
        var target = predicted.Clone();
        target[0, 0, 0, 0] = 1.0;
        Assert.Equal(0.0, scorer.Score(predicted, target));
        target[0, 0, 32, 0] = 1.0;
        double score = scorer.Score(predicted, target);
        Assert.True(score > 0);
        Assert.Equal(loss.ComputeTapeLoss(predicted, target).ToArray()[0], score);
        // Sample ranking can retain a batch of one on one side and remove it on the other.
        var unbatched = new Tensor<double>(target.ToArray(), new[] { 3, 64, 32 });
        Assert.Equal(score, scorer.Score(predicted, unbatched));
    }

    [Fact]
    public void Evaluate_NamesASampleItCannotScore_InsteadOfDroppingIt()
    {
        // 30 is not a whole number of 8-pixel patches, so the in-context loss cannot score the second sample. Skipping it
        // used to leave a zero in the average, reporting half the loss of the first sample without an error.
        using var model = new SegGPT<double>(Architecture(64, 32), options: Small());
        var learner = new ActiveLearner<double, Tensor<double>, Tensor<double>>(model,
            new UncertaintySamplingStrategy<double, Tensor<double>, Tensor<double>>());
        var aligned = Canvas(1, 6, 64, 32);
        var alignedTarget = Pattern(i => 0.3 * Math.Cos(0.05 * i), 1, 3, 64, 32);
        var unaligned = Canvas(1, 6, 30, 30);
        var unalignedTarget = Pattern(i => 0.3 * Math.Cos(0.05 * i), 1, 3, 30, 30);
        var mixed = new InMemoryDataset<double, Tensor<double>, Tensor<double>>(
            new[] { aligned, unaligned }, new[] { alignedTarget, unalignedTarget });
        var error = Assert.Throws<InvalidOperationException>(() => learner.Evaluate(mixed));
        Assert.Contains("test sample 1", error.Message);
        Assert.IsType<ArgumentException>(error.InnerException);
        Assert.Contains("whole number of 8-pixel patches", error.Message);

        // Every scored sample counts: the average is the mean of the per-sample scores.
        var scorer = Assert.IsAssignableFrom<ITensorSampleLoss<double>>(model.DefaultLossFunction);
        var second = Canvas(1, 6, 64, 32);
        second[0, 0, 0, 0] = 0.9;
        var secondTarget = Pattern(i => 0.2 * Math.Sin(0.07 * i), 1, 3, 64, 32);
        double expected = (scorer.Score(model.Predict(aligned), alignedTarget) + scorer.Score(model.Predict(second), secondTarget)) / 2;
        var scored = learner.Evaluate(new InMemoryDataset<double, Tensor<double>, Tensor<double>>(
            new[] { aligned, second }, new[] { alignedTarget, secondTarget }));
        Assert.Equal(expected, scored.Loss, 12);
    }

    [Fact]
    public void DifficultyEstimate_IsTheSame_ForTheModelLossGivenExplicitlyOrTakenAsTheDefault()
    {
        // The explicit loss used to take the flattened-vector path (every pixel, prompt half included), while the default
        // loss scored only the masked patches, so the same loss gave two difficulties.
        using var model = new SegGPT<double>(Architecture(64, 32), options: Small());
        var input = Canvas(1, 6, 64, 32);
        var target = Pattern(i => 0.3 * Math.Cos(0.05 * i), 1, 3, 64, 32);
        double byDefault = new LossBasedDifficultyEstimator<double, Tensor<double>, Tensor<double>>(normalize: false)
            .EstimateDifficulty(input, target, model);
        double explicitly = new LossBasedDifficultyEstimator<double, Tensor<double>, Tensor<double>>(model.DefaultLossFunction, normalize: false)
            .EstimateDifficulty(input, target, model);
        Assert.Equal(byDefault, explicitly);
        var scorer = Assert.IsAssignableFrom<ITensorSampleLoss<double>>(model.DefaultLossFunction);
        Assert.Equal(scorer.Score(model.Predict(input), target), byDefault);
    }

    [Fact]
    public void Options_AreCopied_SoTheCallersLaterChangesDoNotReachTheModel()
    {
        var options = Small();
        using var model = new SegGPT<double>(Architecture(40, 24), options: options);
        using var reference = new SegGPT<double>(Architecture(40, 24), options: Small());
        // A 16-pixel patch would round the 40x24 canvas to 64x32 instead of the network's 48x24.
        options.PatchSize = 16;
        options.Seed = 99;
        var canvas = Canvas(1, 6, 40, 24);
        Assert.Equal(reference.Predict(canvas).ToArray(), model.Predict(canvas).ToArray());
    }

    [Fact]
    public void TrainStep_ChangesPredictions_WithFiniteGradients()
    {
        var model = new SegGPT<double>(Architecture(32, 32),
            options: new SegGPTOptions
            {
                PatchSize = 8, HiddenSize = 16, NumLayers = 4, NumHeads = 2, MlpDim = 32, PretrainImageSize = 32, MergeIndex = 1,
                IntermediateLayerIndices = new[] { 2, 3 }, DecoderHiddenSize = 8, DropRate = 0.1,
            });
        var images = Canvas(2, 3, 32, 32);
        var masks = Pattern(i => i % 7 < 3 ? 1.0 : 0.0, 2, 3, 32, 32);
        var probe = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorConcatenate(new[] { images, masks }, 1);
        var before = model.Predict(probe).ToArray();
        model.Train(images, masks);
        var gradients = model.GetParameterGradients().ToArray();
        Assert.All(gradients, g => Assert.False(double.IsNaN(g) || double.IsInfinity(g)));
        Assert.Contains(gradients, g => g != 0.0);
        var after = model.Predict(probe).ToArray();
        Assert.All(after, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.NotEqual(before, after);
        Assert.IsType<SegGPTInContextLoss<double>>(model.DefaultLossFunction);
    }

    [Fact]
    public void SetImage_KeepsItsOwnCopy_WhenTheCallerReusesTheBuffer()
    {
        var model = new SegGPT<double>(Architecture(64, 32), options: Small());
        var promptable = (IPromptableSegmentation<double>)model;
        var frame = new Tensor<double>(Canvas(3, 20, 24).ToArray(), new[] { 1, 3, 20, 24 });
        var prompt = Pattern(i => i % 3 == 0 ? 1.0 : 0.0, 20, 24);
        promptable.SetImage(frame);
        var expected = promptable.SegmentFromMask(prompt).Masks.ToArray();

        // The next frame written into the same buffer without calling SetImage again.
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < 20; y++)
                for (int x = 0; x < 24; x++)
                    frame[0, c, y, x] = 1.0 - frame[0, c, y, x];
        Assert.Equal(expected, promptable.SegmentFromMask(prompt).Masks.ToArray());
    }

    [Fact]
    public void Prompts_SegmentInContext()
    {
        var model = new SegGPT<double>(Architecture(64, 32), options: Small());
        var query = Canvas(3, 20, 24);
        var mask = model.SegmentInContext(query, Canvas(3, 30, 30), Pattern(i => i % 5 < 2 ? 1.0 : 0.0, 30, 30));
        Assert.Equal(new[] { 3, 20, 24 }, mask.Shape.ToArray());

        var promptable = (IPromptableSegmentation<double>)model;
        promptable.SetImage(query);
        var fromMask = promptable.SegmentFromMask(Pattern(i => i % 3 == 0 ? 1.0 : 0.0, 20, 24));
        Assert.Equal(new[] { 1, 20, 24 }, fromMask.Masks.Shape.ToArray());
        Assert.Single(fromMask.Scores);
        var fromPoints = promptable.SegmentFromPoints(new Tensor<double>(new[] { 5.0, 6.0, 12.0, 3.0 }, new[] { 2, 2 }),
            new Tensor<double>(new[] { 1.0, 0.0 }, new[] { 2 }));
        Assert.Equal(new[] { 1, 20, 24 }, fromPoints.Masks.Shape.ToArray());
        var fromBox = promptable.SegmentFromBox(new Tensor<double>(new[] { 2.0, 2.0, 10.0, 12.0 }, new[] { 4 }));
        Assert.Equal(new[] { 1, 20, 24 }, fromBox.Masks.Shape.ToArray());
        Assert.Throws<NotSupportedException>(() => promptable.SegmentEverything());
    }

    [Fact]
    public void SegmentInContext_IsTheLowerHalfOfThePromptAboveTheQueryCanvas()
    {
        // A 64x32 canvas of patch 8 splits into two 32x32 halves, so 32x32 inputs are placed without resampling.
        var model = new SegGPT<double>(Architecture(64, 32), options: Small());
        var prompt = Pattern(i => 0.5 + 0.5 * Math.Sin(0.1 * i + 0.3), 3, 32, 32);
        var query = Pattern(i => 0.5 + 0.5 * Math.Cos(0.37 * i + 1.1), 3, 32, 32);
        var promptMask = Pattern(i => i % 5 < 2 ? 1.0 : 0.0, 3, 32, 32);

        var mask = model.SegmentInContext(query, prompt, promptMask);

        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var images = engine.TensorConcatenate(new[] { prompt, query }, 1);          // prompt above query, [3, 64, 32]
        var masks = engine.TensorConcatenate(new[] { promptMask, promptMask }, 1);  // the prompt mask in both halves
        var canvas = model.Predict(new Tensor<double>(engine.TensorConcatenate(new[] { images, masks }, 0).ToArray(),
            new[] { 1, 6, 64, 32 })).ToArray();
        var expected = new double[3 * 32 * 32];
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < 32; y++)
                for (int x = 0; x < 32; x++)
                    expected[(c * 32 + y) * 32 + x] = canvas[(c * 64 + 32 + y) * 32 + x];

        Assert.Equal(new[] { 3, 32, 32 }, mask.Shape.ToArray());
        var actual = mask.ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 9);
        // The swapped canvas (query above prompt) predicts a different lower half, so the order is observable.
        var swapped = model.Predict(new Tensor<double>(engine.TensorConcatenate(new[]
        {
            engine.TensorConcatenate(new[] { query, prompt }, 1), masks,
        }, 0).ToArray(), new[] { 1, 6, 64, 32 })).ToArray();
        Assert.Contains(Enumerable.Range(0, expected.Length),
            i => Math.Abs(swapped[(i / 1024 * 64 + 32 + i % 1024 / 32) * 32 + i % 32] - actual[i]) > 1e-9);
    }

    // ---- the generator's weights (tools/reference-data/seggpt_reference.py) ----

    // sum((i + 1) * ord(c)) mod 9973, as the generator's name_hash.
    private static uint NameHash(string name)
    {
        long h = 0;
        for (int i = 0; i < name.Length; i++) h += (i + 1) * (long)name[i];
        return (uint)(h % 9973);
    }

    // The generator's uniform(): a murmur3-style 32-bit mix of (index, name), mapped to [-1, 1).
    private static double Uniform(uint nameHash, int index)
    {
        uint x = unchecked((uint)index * 0x9E3779B1u + nameHash * 0x85EBCA77u);
        x ^= x >> 16;
        x = unchecked(x * 0x85EBCA6Bu);
        x ^= x >> 13;
        x = unchecked(x * 0xC2B2AE35u);
        x ^= x >> 16;
        return x / 2147483648.0 - 1.0;
    }

    // The generator's value(): 1-D weights (norm scales) near 1, biases and position embeddings small, other tensors
    // uniform with variance 1 / fan_in.
    private static double[] Weights(string name, int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        int fanIn = shape.Length > 1 ? shape.Skip(1).Aggregate(1, (a, b) => a * b) : 1;
        uint hash = NameHash(name);
        bool scale = name.EndsWith(".weight", StringComparison.Ordinal) && shape.Length == 1;
        bool small = name.EndsWith(".bias", StringComparison.Ordinal) || name.EndsWith("position_embeddings", StringComparison.Ordinal);
        var values = new double[count];
        for (int j = 0; j < count; j++)
        {
            double u = Uniform(hash, j);
            values[j] = scale ? 1.0 + 0.2 * u : small ? 0.1 * u : Math.Sqrt(3.0 / fanIn) * u;
        }
        return values;
    }
}

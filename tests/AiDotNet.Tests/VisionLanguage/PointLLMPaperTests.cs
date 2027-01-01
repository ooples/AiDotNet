using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ComputerVision;
using AiDotNet.VisionLanguage;
using AiDotNet.VisionLanguage.ThreeD;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// PointLLM against tools/reference-data/pointllm_reference.py: Point-BERT's official encoder, the paper's projector and
/// Hugging Face's LLaMA, joined as the paper describes (the authors' own code is non-commercial and was not used).
/// </summary>
public class PointLLMPaperTests
{
    private const int Points = 40, Channels = 6;

    private static JsonElement Fixture()
    {
        const string name = "pointllm_reference.json";
        string relative = Path.Combine("VisionLanguage", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static NeuralNetworkArchitecture<double> Architecture() => new(inputType: InputType.TwoDimensional,
        taskType: NeuralNetworkTaskType.TextGeneration, inputHeight: Points, inputWidth: Channels, outputSize: 32);

    internal static PointLLMOptions Small(PointLLMTrainingStage stage = PointLLMTrainingStage.InstructionTuning) => new()
    {
        Tokenizer = GlammTokenizerReferenceTests.TestTokenizer(),
        VocabSize = GlammTokenizerReferenceTests.TestTokenizer().Model.Count + 3, TrainingStage = stage, MaxPoints = Points, PointGroups = 8, PointGroupSize = 5,
        PointGroupDim = 48, PointEncoderDim = 32, PointEncoderLayers = 2, PointEncoderHeads = 4, ProjectorHiddenDims = new[] { 24, 40 },
        LlmHidden = 32, LlmLayers = 2, LlmHeads = 4, LlmKeyValueHeads = 4, LlmIntermediate = 64, MaxSequenceLength = 512, MaxGenerationLength = 6,
    };

    private static Tensor<double> Cloud(int points = Points)
        => new(new[] { points, Channels }, new Vector<double>(EastReferenceTests.Uniforms("points", points * Channels)));

    [Theory]
    [InlineData(9, 1, "MaxSequenceLength")]
    [InlineData(1, 1, "MaxSequenceLength")]
    [InlineData(512, 0, "MaxGenerationLength")]
    [InlineData(512, -1, "MaxGenerationLength")]
    public void ImpossibleTokenLimitsFailAtConstruction(int context, int generation, string parameter)
    {
        var options = Small();
        options.MaxSequenceLength = context;
        options.MaxGenerationLength = generation;
        Assert.Throws<ArgumentOutOfRangeException>(parameter, () => new PointLLM<double>(Architecture(), options));
    }

    private sealed class AlignmentProbe : PointLLM<double>
    {
        internal AlignmentProbe() : base(PointLLMPaperTests.Architecture(), Small(PointLLMTrainingStage.FeatureAlignment)) { }

        internal IReadOnlyList<Tensor<double>> Selected()
        {
            var candidates = new List<LayerBase<double>>(Network.Projector);
            candidates.AddRange(Network.LanguageLayers);
            return SelectTrainableParametersForTraining(AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(candidates));
        }
    }

    [Fact]
    public void AlignmentOptimizerOnlySeesTheProjectorAndTwoStableMarkerRows()
    {
        using var model = new AlignmentProbe();
        var projector = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(
            new List<LayerBase<double>>(model.Network.Projector));
        var selected = model.Selected();
        Assert.Equal(projector.Count + 1, selected.Count);
        for (int i = 0; i < projector.Count; i++) Assert.Same(projector[i], selected[i]);
        var markers = selected[projector.Count];
        Assert.Equal(new[] { 2, 32 }, markers.Shape.ToArray());
        Assert.Same(markers, model.Selected()[projector.Count]);
        Assert.DoesNotContain(selected, p => ReferenceEquals(p, model.Network.Llm.Embeddings?.Weights));
    }

    private static VisualConversation<double> Sample() => new(new[]
    {
        new VisualConversationTurn<double>("What is this?", "A small red couch.", new[] { Cloud() }),
        new VisualConversationTurn<double>("Is a dog on it?", "Sure, a dog sits on the couch."),
    });

    private static PointLLM<double> Loaded(PointLLMTrainingStage stage = PointLLMTrainingStage.InstructionTuning)
    {
        var model = new PointLLM<double>(Architecture(), Small(stage));
        model.LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource.From(GlammReferenceTests.Synthetic));
        return model;
    }

    private static double[] Numbers(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static void Close(double[] expected, double[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Close(expected[i], actual[i], $"{what} {i}");
    }

    private static void Close(double expected, double actual, string what)
        => Assert.True(Math.Abs(expected - actual) < 1e-9 * Math.Max(1, Math.Abs(expected)), $"{what}: {expected} vs {actual}");

    [Fact(Timeout = 600000)]
    public async Task TokensLossAndGreedyAnswer_MatchTheReference()
    {
        await Task.Yield();
        var k = Fixture();
        using var model = Loaded();
        string conversation = k.GetProperty("conversation").GetString() ?? "";
        var ids = model.Tokenizer.EncodeWithImage(conversation);
        Assert.Equal(k.GetProperty("ids").EnumerateArray().Select(v => v.GetInt32()), ids);
        Assert.Equal(k.GetProperty("labels").EnumerateArray().Select(v => v.GetInt32()), model.Tokenizer.MaskInstructions(conversation, ids));
        Close(Numbers(k.GetProperty("tokens")), model.EncodePoints(Cloud()).ToArray(), "point token");
        Close(k.GetProperty("loss").GetDouble(), model.EvaluateTrainingObjective(Sample()), "loss");
        var expected = k.GetProperty("answer").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        var logits = model.GenerateFrom3D(Cloud(), "What is this?");
        int vocabulary = model.Tokenizer.VocabularySize;
        Assert.Equal(new[] { expected.Length, vocabulary }, logits.Shape.ToArray());
        var scores = logits.ToArray();
        Close(Numbers(k.GetProperty("answer_logits")), scores, "answer logit");
        for (int step = 0; step < expected.Length; step++)
        {
            var row = scores.Skip(step * vocabulary).Take(vocabulary).ToArray();
            Assert.Equal(expected[step], Array.IndexOf(row, row.Max()));
        }
        Assert.False(string.IsNullOrEmpty(model.Chat(Cloud(), "What is this?")));
    }

    [Theory(Timeout = 600000)]
    [InlineData(PointLLMTrainingStage.FeatureAlignment, "loss_after_alignment_step")]
    [InlineData(PointLLMTrainingStage.InstructionTuning, "loss_after_instruction_step")]
    public async Task OneSgdStep_MatchesTheReference(PointLLMTrainingStage stage, string expected)
    {
        await Task.Yield();
        var engine = AiDotNetEngine.Current;
        var k = Fixture();
        using var model = Loaded(stage);
        var ids = k.GetProperty("ids").EnumerateArray().Select(v => v.GetInt32()).ToList();
        var labels = k.GetProperty("labels").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        var table = (model.Network.Llm.Embeddings ?? throw new InvalidOperationException("No token table.")).Weights;
        var layers = new List<LayerBase<double>>(model.Network.Projector);
        if (stage == PointLLMTrainingStage.InstructionTuning) layers.AddRange(model.Network.LanguageLayers);
        else layers.Add(model.Network.Llm.Embeddings);
        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(layers);
        var prepared = Prepared();
        Dictionary<Tensor<double>, Tensor<double>> gradients;
        using (var tape = new GradientTape<double>())
        {
            var tokens = model.Network.EncodePoints(prepared);
            var (embeddings, stretched) = model.Network.Sequence(ids, labels, engine.Reshape(tokens, new[] { tokens.Shape[1], tokens.Shape[2] }));
            var (_, logits) = model.Network.Llm.ForwardWithLogits(embeddings);
            var loss = model.Network.Llm.CausalLmLoss(logits, stretched ?? throw new InvalidOperationException("No labels."));
            Close(k.GetProperty("loss").GetDouble(), loss[0], "loss");
            gradients = tape.ComputeGradients(loss, sources: parameters);
        }
        foreach (var p in parameters)
        {
            if (!gradients.TryGetValue(p, out var g)) continue;
            // Feature alignment moves only <p_start> and <p_end>, the last two rows of the token table.
            int first = stage == PointLLMTrainingStage.FeatureAlignment && ReferenceEquals(p, table) ? p.Length - 2 * 32 : 0;
            for (int i = first; i < p.Length; i++) p[i] -= 0.001 * g[i];
            engine.InvalidatePersistentTensor(p);
        }
        Close(k.GetProperty(expected).GetDouble(), model.EvaluateTrainingObjective(Sample()), "loss after the step");
    }

    // The fixture's cloud as Point-BERT normalizes it: centred, scaled to the unit sphere, colours unchanged.
    private static Tensor<double> Prepared()
    {
        var v = EastReferenceTests.Uniforms("points", Points * Channels);
        for (int axis = 0; axis < 3; axis++)
        {
            double mean = Enumerable.Range(0, Points).Average(p => v[p * Channels + axis]);
            for (int p = 0; p < Points; p++) v[p * Channels + axis] -= mean;
        }
        double radius = Enumerable.Range(0, Points).Max(p => Math.Sqrt(Enumerable.Range(0, 3).Sum(axis => v[p * Channels + axis] * v[p * Channels + axis])));
        for (int p = 0; p < Points; p++)
            for (int axis = 0; axis < 3; axis++) v[p * Channels + axis] /= radius;
        return new Tensor<double>(new[] { 1, Points, Channels }, new Vector<double>(v));
    }

    [Theory(Timeout = 600000)]
    [InlineData(PointLLMTrainingStage.FeatureAlignment)]
    [InlineData(PointLLMTrainingStage.InstructionTuning)]
    public async Task Builder_TrainsOnConversations_AndOnlyThePartsOfTheStage(PointLLMTrainingStage stage)
    {
        await Task.Yield();
        var options = Small(stage);
        using var model = new PointLLM<double>(Architecture(), options);
        var otherStage = stage == PointLLMTrainingStage.FeatureAlignment
            ? PointLLMTrainingStage.InstructionTuning : PointLLMTrainingStage.FeatureAlignment;
        options.TrainingStage = otherStage;
        var own = Assert.IsType<PointLLMOptions>(model.GetOptions());
        Assert.Equal(stage, own.TrainingStage);
        var net = model.Network;
        double[] Values(IEnumerable<LayerBase<double>> layers) => layers.SelectMany(l => l.GetParameters().ToArray()).ToArray();
        var encoder = model.Layers.Take(model.Layers.Count - net.Projector.Count - net.LanguageLayers.Count).Cast<LayerBase<double>>().ToArray();
        double[] encoderBefore = Values(encoder), projectorBefore = Values(net.Projector), languageBefore = Values(net.LanguageLayers);
        var table = net.Llm.Embeddings ?? throw new InvalidOperationException("No token table.");
        double[] tableBefore = table.Weights.ToArray(), otherBefore = Values(net.LanguageLayers.Where(l => !ReferenceEquals(l, table)));
        double before = model.EvaluateTrainingObjective(Sample());

        new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new AiDotNet.Models.Options.SampleObjectiveTrainingOptions { Epochs = 8, ValidationFraction = 0, EarlyStoppingPatience = 0 })
            .Build(new[] { Sample() });

        double after = model.EvaluateTrainingObjective(Sample());
        Assert.True(after < before, $"{before} -> {after}");
        Assert.Equal(encoderBefore, Values(encoder));
        Assert.NotEqual(projectorBefore, Values(net.Projector));
        if (stage == PointLLMTrainingStage.FeatureAlignment)
        {
            // Only <p_start> and <p_end>, the last two rows of the token table, may move, and both must.
            const int width = 32;
            var tableAfter = table.Weights.ToArray();
            int first = tableBefore.Length - 2 * width;
            Assert.Equal(tableBefore.Take(first), tableAfter.Take(first));
            for (int row = 0; row < 2; row++)
                Assert.NotEqual(tableBefore.Skip(first + row * width).Take(width), tableAfter.Skip(first + row * width).Take(width));
            Assert.Equal(otherBefore, Values(net.LanguageLayers.Where(l => !ReferenceEquals(l, table))));
        }
        else
        {
            int changed = Values(net.LanguageLayers).Zip(languageBefore, (a, b) => a != b).Count(different => different);
            Assert.True(changed > languageBefore.Length / 2, $"{changed} of {languageBefore.Length} language weights moved");
        }

        // A change through GetOptions must not silently mix an existing optimizer and trainable set with a new stage.
        own.TrainingStage = otherStage;
        Assert.Throws<InvalidOperationException>(() => model.Train(Sample()));
        Assert.Equal(stage.ToString(), model.GetModelMetadata().AdditionalInfo["TrainingStage"]);
        Assert.Equal(after, model.EvaluateTrainingObjective(Sample()), 10);
        own.TrainingStage = stage;

        using var loaded = new PointLLM<double>(Architecture(), Small(stage));
        loaded.Deserialize(model.Serialize());
        using var clone = (PointLLM<double>)model.DeepCopy();
        Assert.Equal(after, loaded.EvaluateTrainingObjective(Sample()), 10);
        Assert.Equal(after, clone.EvaluateTrainingObjective(Sample()), 10);
        Assert.Equal(model.Predict(Cloud()).ToArray(), loaded.Predict(Cloud()).ToArray());
        Assert.Equal(model.Chat(Cloud(), "What is this?"), clone.Chat(Cloud(), "What is this?"));
    }

    [Fact]
    public void CompiledPointSampling_RecomputesTheCentresAndRadiusForEachCloud()
    {
        using var model = Loaded();
        var encoder = model.Network.Encoder;
        var first = new Tensor<double>(new[] { 2, 10, Channels });
        var next = new Tensor<double>(new[] { 2, 10, Channels });
        for (int i = 0; i < 10; i++)
        {
            first[0, i, 0] = i;
            first[1, i, 1] = i;
            next[0, i, 2] = i == 4 ? 100 : i;
            next[0, i, 3] = i;
            next[1, i, 3] = 7; // coincident positions, nonzero colour
        }
        var expected = encoder.Prepare(next, 8);
        Assert.Equal(4.0, expected[0, 1, 3]);
        Assert.Equal(0.0, expected[1, 0, 1]);
        Assert.Equal(7.0, expected[1, 0, 3]);

        using var cache = new AiDotNet.Tensors.Engines.Compilation.CompiledModelCache<double>();
        var plan = cache.GetOrCompileInference(first, () => encoder.Prepare(first, 8));
        var rebound = Assert.IsAssignableFrom<AiDotNet.Tensors.Engines.Compilation.ICompiledPlan<double>>(plan);
        rebound.SetInputs(new[] { next });
        Close(expected.ToArray(), plan.Execute().ToArray(), "resampled points");
    }

    // Independent scalar reference for the engine's farthest-point sampler.
    private static int[] ReferenceFarthestPoints(double[] points, int channels, int count)
    {
        int n = points.Length / channels;
        if (count > n) throw new ArgumentException($"{count} points were asked of a cloud of {n}.", nameof(count));
        var distance = new double[n];
        for (int i = 0; i < n; i++) distance[i] = double.PositiveInfinity;
        var chosen = new int[count];
        for (int k = 1; k < count; k++)
        {
            int last = chosen[k - 1] * channels, farthest = 0;
            for (int i = 0; i < n; i++)
            {
                double dx = points[i * channels] - points[last], dy = points[i * channels + 1] - points[last + 1], dz = points[i * channels + 2] - points[last + 2];
                double d = dx * dx + dy * dy + dz * dz;
                if (d < distance[i]) distance[i] = d;
                if (distance[i] > distance[farthest]) farthest = i;
            }
            chosen[k] = farthest;
        }
        return chosen;
    }

    [Fact]
    public void LargeClouds_AreReducedToSpreadOutPoints_AndPositionAndScaleDoNotMatter()
    {
        using var model = Loaded();
        var large = Cloud(100);
        var selected = ReferenceFarthestPoints(large.ToArray(), Channels, Points);
        Assert.NotEqual(Enumerable.Range(0, Points), selected);
        var reduced = new Tensor<double>(new[] { Points, Channels });
        for (int p = 0; p < Points; p++)
            for (int c = 0; c < Channels; c++) reduced[p, c] = large[selected[p], c];
        var encoded = model.EncodePoints(large);
        Assert.Equal(new[] { 9, 32 }, encoded.Shape.ToArray());
        Close(model.EncodePoints(reduced).ToArray(), encoded.ToArray(), "point tokens of the reduced cloud");
        var moved = Cloud();
        for (int p = 0; p < Points; p++)
            for (int axis = 0; axis < 3; axis++) moved[p, axis] = 4 * moved[p, axis] + 8;
        double[] still = model.EncodePoints(Cloud()).ToArray(), shifted = model.EncodePoints(moved).ToArray();
        for (int i = 0; i < still.Length; i++) Assert.Equal(still[i], shifted[i], 9);
        var locations = new Tensor<double>(new[] { 9, Channels });
        locations[1, 0] = 5;
        locations[2, 0] = 1;
        locations[3, 0] = 10;
        for (int i = 0; i < 9; i++) locations[i, 3] = i;
        var sampled = model.Network.Encoder.Prepare(locations, 8);
        Assert.Equal(new[] { 0.0, 3.0, 1.0 }, new[] { sampled[0, 0, 3], sampled[0, 1, 3], sampled[0, 2, 3] });
    }

    [Fact]
    public void WhatPointLlmCannotDo_SaysSo()
    {
        using var model = new PointLLM<double>(Architecture(), Small());
        Assert.Throws<ArgumentException>(() => model.EncodePoints(new Tensor<double>(new[] { Points, 3 })));
        Assert.Throws<ArgumentException>(() => model.EncodePoints(Cloud(6)));
        Assert.Throws<ArgumentException>(() => model.Chat(Cloud(), " "));
        Assert.Throws<NotSupportedException>(() => ((AiDotNet.VisionLanguage.Interfaces.IVisualEncoder<double>)model).EncodeImage(Cloud()));
        Assert.Throws<NotSupportedException>(() => model.Train(Cloud(), Cloud()));
        var later = new VisualConversationTurn<double>("And this?", "A dog.", new[] { Cloud() });
        Assert.Throws<ArgumentException>(() => model.Train(new VisualConversation<double>(Sample().Turns.Append(later).ToArray())));
        Assert.Throws<ArgumentException>(() => model.Train(new VisualConversation<double>(Sample().Turns.Skip(1).ToArray())));
        Assert.Throws<ArgumentException>(() => model.Chat(Cloud(), "What is this?", history: new[] { later }));
        var options = Small();
        options.VocabSize++;
        Assert.Contains("VocabSize", Assert.Throws<InvalidOperationException>(() => new PointLLM<double>(Architecture(), options)).Message);
        options.Tokenizer = null;
        using var mute = new PointLLM<double>(Architecture(), options);
        Assert.Contains("PointLLMOptions.Tokenizer", Assert.Throws<InvalidOperationException>(() => mute.Chat(Cloud(), "What is this?")).Message);
    }

    [Fact]
    public void Defaults_AreThePapers()
    {
        var o = new PointLLMOptions();
        Assert.Equal((8192, 6, 512, 384), (o.MaxPoints, o.PointChannels, o.PointGroups, o.PointEncoderDim));
        Assert.Equal(new[] { 1024, 2048 }, o.ProjectorHiddenDims);
        Assert.Equal((4096, 32, 32003), (o.LlmHidden, o.LlmLayers, o.VocabSize));
    }

    [Fact]
    public void FreshWeights_FollowTheReferenceInitialization()
    {
        using var model = new PointLLM<double>(Architecture(), Small());
        // PyTorch's Linear: uniform in +-1/sqrt(inputs), so a standard deviation of 1/sqrt(3 inputs).
        var weights = model.Network.Projector[1].GetParameters().ToArray().Take(24 * 40).ToArray();
        Assert.InRange(weights.Max(Math.Abs), 0.9 / Math.Sqrt(24), 1 / Math.Sqrt(24));
        Assert.InRange(Math.Sqrt(weights.Average(w => w * w)), 0.9 / Math.Sqrt(72), 1.1 / Math.Sqrt(72));
    }
}

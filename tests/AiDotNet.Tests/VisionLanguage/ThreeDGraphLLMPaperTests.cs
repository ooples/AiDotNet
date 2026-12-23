using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ComputerVision;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.VisionLanguage;
using AiDotNet.VisionLanguage.ThreeD;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// 3DGraphLLM against tools/reference-data/three_d_graph_llm_reference.py: the released scene layout, prompt and training
/// recipe over Hugging Face's Llama and peft's LoRA.
/// </summary>
public sealed class ThreeDGraphLLMPaperTests : IDisposable
{
    private const int Objects = 6, Points = 6, Images = 5, Relations = 4, Neighbors = 2, MaxObjects = 8;
    private const string Question = "What is <OBJ001> next to?", Reply = "It is <OBJ004>, a chair.";
    private readonly string _root = Path.Combine(Path.GetTempPath(), "aidn_3dgraphllm_" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }

    private static string FixturePath(string name)
    {
        string relative = Path.Combine("VisionLanguage", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (File.Exists(path)) return path;
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        return Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
    }

    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(FixturePath("three_d_graph_llm_reference.json"))));

    private static double Number(string name) => (double?)Fixture.Value[name] ?? throw new InvalidDataException(name);

    private static double[] Numbers(string name) => (Fixture.Value[name] ?? throw new InvalidDataException(name)).Select(v => (double)v).ToArray();

    private static NeuralNetworkArchitecture<double> Architecture() => new(InputType.TwoDimensional, NeuralNetworkTaskType.TextGeneration,
        inputHeight: Objects, inputWidth: Points + Images + 6 + Neighbors * Relations, outputSize: 110);

    private static CharacterTokenizer Letters() => CharacterTokenizer.CreateAscii();

    private static ThreeDGraphLLMOptions Small() => new()
    {
        PointFeatureDim = Points, ImageFeatureDim = Images, RelationFeatureDim = Relations, MaxObjects = MaxObjects, NumNeighbors = Neighbors,
        VocabSize = Letters().VocabularySize, DecoderDim = 32, NumDecoderLayers = 2, NumHeads = 4, NumKeyValueHeads = 2, FeedForwardDim = 64,
        LoraRank = 4, LoraAlpha = 16, LoraDropoutRate = 0, RelationDropoutRate = 0, LearningRate = 1e-3, MaxGenerationLength = 6,
        Tokenizer = Letters(),
    };

    private static ThreeDGraphLLM<double> Create(ThreeDGraphLLMOptions? options = null) => new(Architecture(), options ?? Small());

    // The reference generates every tensor, the frozen ones too, from its name in the released checkpoint.
    private static ThreeDGraphLLM<double> Loaded(ThreeDGraphLLMOptions? options = null)
    {
        var model = Create(options);
        model.Network.Load(null, TorchTensorSource.From(GlammReferenceTests.Synthetic), new Random(1));
        return model;
    }

    private static Tensor<double> Noise(string name, double shift, params int[] shape) => new(shape,
        new Vector<double>(EastReferenceTests.Uniforms(name, shape.Aggregate(1, (a, b) => a * b)).Select(v => v - shift).ToArray()));

    // The reference's boxes: the fourth is a duplicate of the last, and the third lies within a centimeter of the first.
    private static Tensor<double> Boxes()
    {
        var centers = EastReferenceTests.Uniforms("centers", Objects * 3);
        var sizes = EastReferenceTests.Uniforms("sizes", Objects * 3);
        var boxes = new Tensor<double>(new[] { Objects, 6 });
        for (int i = 0; i < Objects; i++)
            for (int axis = 0; axis < 3; axis++)
            {
                boxes[i, axis] = 4 * centers[i * 3 + axis];
                boxes[i, 3 + axis] = 0.5 + sizes[i * 3 + axis];
            }
        for (int c = 0; c < 6; c++) boxes[3, c] = boxes[5, c];
        for (int axis = 0; axis < 3; axis++) boxes[2, axis] = boxes[0, axis] + 0.002;
        return boxes;
    }

    private static Tensor<double> Scene(ThreeDGraphLLM<double> model) => model.Scene(Noise("points", 0.5, Objects, Points),
        Noise("images", 0.5, Objects, Images), Boxes(), Noise("relations", 0.5, Objects, Neighbors, Relations));

    private static VisualConversation<double> Sample(ThreeDGraphLLM<double> model) =>
        new(new[] { new VisualConversationTurn<double>(Question, Reply, new[] { Scene(model) }) });

    private static void Close(double expected, double actual, string what, double tolerance = 1e-9) =>
        Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1, Math.Abs(expected)), $"{what}: {expected:R} and {actual:R}");

    [Fact(Timeout = 600000)]
    public async Task SceneAnswerAndLoss_MatchTheReference()
    {
        await Task.Yield();
        using var model = Loaded();
        var near = (Fixture.Value["neighbors"] ?? throw new InvalidDataException()).Select(row => row.Select(v => (int)v).ToArray()).ToArray();
        Assert.Equal(near, model.Neighbors(Boxes()).Select(row => row.ToArray()).ToArray());
        double[] expected = Numbers("scene"), actual = model.Network.Tokens(Noise("points", 0.5, Objects, Points), Noise("images", 0.5, Objects, Images),
            Noise("relations", 0.5, Objects, Neighbors, Relations), near).ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Close(expected[i], actual[i], $"scene {i}");
        Close(Number("loss"), model.EvaluateTrainingObjective(Sample(model)), "loss");

        // The answer's first token, with every candidate's score.
        double[] scores = Numbers("log_probabilities");
        var first = model.AnswerAlternatives(new[] { Scene(model) }, Question, 1,
            new TextGenerationOptions { MaxNewTokens = 1, MinNewTokens = 0, BeamCount = 1, Sample = false, RepetitionPenalty = 1 })[0].Tokens[0];
        Assert.Equal(Array.IndexOf(scores, scores.Max()), first.Id);
        Close(scores.Max(), first.LogProbability, "score");
    }

    [Fact(Timeout = 600000)]
    public async Task TrainingSteps_MatchTheReference_AndMoveOnlyWhatTheReleaseTrains()
    {
        await Task.Yield();
        using var model = Loaded();
        model.DrawOrder = _ => new[] { 3, 0, 5, 1, 4, 2 };
        var table = (model.Network.Llm.Embeddings ?? throw new InvalidOperationException()).Weights;
        var before = table.ToArray();
        var sample = Sample(model);
        foreach (double loss in Numbers("steps")) Close(loss, model.Train(sample), "loss", 1e-7);
        Close(Number("after"), model.EvaluateTrainingObjective(sample), "loss after the steps", 1e-7);
        var after = table.ToArray();
        int published = Letters().VocabularySize * 32;
        Assert.Equal(before.Take(published), after.Take(published));
        Assert.NotEqual(before.Skip(published), after.Skip(published));
    }

    [Fact(Timeout = 600000)]
    public async Task Shuffling_RenumbersTheObjectsAndTheirNames()
    {
        await Task.Yield();
        using var model = Loaded();
        var sample = Sample(model);
        var fixedOrder = Small();
        fixedOrder.ShuffleObjects = false;
        using var plain = Loaded(fixedOrder);
        Close(Number("loss"), plain.Train(sample), "loss in the objects' own order");
        model.DrawOrder = n => Enumerable.Range(0, n).ToArray();
        Close(Number("loss"), model.Train(sample), "loss in the drawn own order");
        var missing = new VisualConversation<double>(new[] { new VisualConversationTurn<double>("Where is <OBJ007>?", Reply, new[] { Scene(model) }) });
        Assert.Contains("<OBJ007>", Assert.Throws<ArgumentException>(() => model.Train(missing)).Message);
    }

    [Fact(Timeout = 600000)]
    public async Task Builder_TrainsOnConversations_AndSavedAndClonedModelsAnswerTheSame()
    {
        await Task.Yield();
        using var model = Create();
        var sample = Sample(model);
        double before = model.EvaluateTrainingObjective(sample);
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new AiDotNet.Models.Options.SampleObjectiveTrainingOptions { Epochs = 8, ValidationFraction = 0, EarlyStoppingPatience = 0 })
            .Build(new[] { sample });
        double after = model.EvaluateTrainingObjective(sample);
        Assert.True(after < before, $"{before} -> {after}");

        // The file holds the tokenizer without the objects' names; opening it adds them again.
        var silent = Small();
        silent.Tokenizer = null;
        using var loaded = Create(silent);
        loaded.Deserialize(model.Serialize());
        using var clone = (ThreeDGraphLLM<double>)model.DeepCopy();
        string answer = model.Answer(new[] { Scene(model) }, Question);
        foreach (var copy in new[] { loaded, clone })
        {
            Assert.Equal(after, copy.EvaluateTrainingObjective(sample), 10);
            Assert.Equal(answer, copy.Answer(new[] { Scene(model) }, Question));
        }
    }

    [Fact(Timeout = 600000)]
    public async Task PublishedFiles_FillTheNetwork()
    {
        await Task.Yield();
        int vocabulary = Letters().VocabularySize;
        string language = Path.Combine(_root, "llama"), trained = Path.Combine(_root, "graph");
        Directory.CreateDirectory(language);
        Directory.CreateDirectory(trained);
        File.Copy(FixturePath("three_d_graph_llm.pth"), Path.Combine(trained, "3dgraphllm.pth"));
        File.WriteAllText(Path.Combine(language, "config.json"), new JObject
        {
            ["model_type"] = "llama", ["vocab_size"] = vocabulary, ["num_hidden_layers"] = 2, ["num_attention_heads"] = 4,
            ["num_key_value_heads"] = 2, ["rope_theta"] = 500000.0, ["rms_norm_eps"] = 1e-5,
        }.ToString());
        var shapes = new Dictionary<string, int[]>
        {
            ["model.embed_tokens.weight"] = new[] { vocabulary, 32 }, ["lm_head.weight"] = new[] { vocabulary, 32 }, ["model.norm.weight"] = new[] { 32 },
        };
        for (int layer = 0; layer < 2; layer++)
        {
            string at = $"model.layers.{layer}.";
            foreach (var (name, shape) in new (string, int[])[]
            {
                ("self_attn.q_proj", new[] { 32, 32 }), ("self_attn.k_proj", new[] { 16, 32 }), ("self_attn.v_proj", new[] { 16, 32 }), ("self_attn.o_proj", new[] { 32, 32 }),
                ("mlp.gate_proj", new[] { 64, 32 }), ("mlp.up_proj", new[] { 64, 32 }), ("mlp.down_proj", new[] { 32, 64 }),
                ("input_layernorm", new[] { 32 }), ("post_attention_layernorm", new[] { 32 }),
            }) shapes[at + name + ".weight"] = shape;
        }
        WriteSafetensors(Path.Combine(language, "model.safetensors"), shapes, "model.llama_model.base_model.model.");

        var options = Small();
        options.Pretrained = PretrainedSource.Safetensors(language);
        using (var extended = Create(options))
        {
            // The published rows of the table and the head, and small random ones for the objects' names.
            var rows = (extended.Network.Llm.Embeddings ?? throw new InvalidOperationException()).Weights.ToArray();
            var published = GlammReferenceTests.Synthetic("model.llama_model.base_model.model.model.embed_tokens.weight", new[] { vocabulary, 32 });
            Assert.Equal(published, rows.Take(published.Length));
            Assert.InRange(Math.Sqrt(rows.Skip(published.Length).Average(v => v * v)), 0.015, 0.025);
        }

        options = Small();
        options.Pretrained = PretrainedSource.Safetensors(language);
        options.Checkpoint = PretrainedSource.HuggingFace("wingrune/3DGraphLLM");
        Assert.Contains("wingrune/3DGraphLLM", options.Checkpoint.ToString());
        options.Checkpoint = PretrainedSource.Safetensors(trained);
        using var model = Create(options);
        using var reference = Loaded();
        double[] expected = reference.GetParameters().ToArray(), actual = model.GetParameters().ToArray();
        Assert.Equal(expected.Length, actual.Length);
        // The published file holds bfloat16 values: eight bits of precision.
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= Math.Abs(expected[i]) / 256, $"parameter {i}: {expected[i]} and {actual[i]}");
    }

    private static void WriteSafetensors(string path, Dictionary<string, int[]> shapes, string prefix)
    {
        var header = new JObject();
        var tensors = new List<double[]>();
        long offset = 0;
        foreach (var pair in shapes)
        {
            var values = GlammReferenceTests.Synthetic(prefix + pair.Key, pair.Value);
            header[pair.Key] = new JObject { ["dtype"] = "F64", ["shape"] = new JArray(pair.Value), ["data_offsets"] = new JArray(offset, offset + 8L * values.Length) };
            offset += 8L * values.Length;
            tensors.Add(values);
        }
        var bytes = System.Text.Encoding.UTF8.GetBytes(header.ToString(Formatting.None));
        using var writer = new BinaryWriter(File.Create(path));
        writer.Write((ulong)bytes.Length);
        writer.Write(bytes);
        foreach (var tensor in tensors)
            foreach (double value in tensor) writer.Write(value);
    }

    [Fact]
    public void WhatItCannotDo_SaysSo()
    {
        using var model = Create();
        var scene = Scene(model);
        Assert.Throws<ArgumentException>(() => model.Answer(new[] { new Tensor<double>(new[] { 3, 4 }) }, Question));
        Assert.Throws<ArgumentException>(() => model.Answer(new[] { scene, scene }, Question));
        Assert.Throws<ArgumentException>(() => model.Answer(Array.Empty<Tensor<double>>(), Question));
        Assert.Throws<ArgumentException>(() => model.Scene(new Tensor<double>(new[] { 9, Points }), new Tensor<double>(new[] { 9, Images }), new Tensor<double>(new[] { 9, 6 })));
        Assert.Throws<ArgumentException>(() => model.Scene(new Tensor<double>(new[] { 2, Points }), new Tensor<double>(new[] { 3, Images }), new Tensor<double>(new[] { 3, 6 })));
        Assert.Throws<ArgumentOutOfRangeException>(() => ThreeDGraphLLM<double>.ObjectName(1000));
        var options = Small();
        options.Checkpoint = PretrainedSource.Safetensors(_root);
        Assert.Contains("Pretrained", Assert.Throws<ArgumentException>(() => Create(options)).Message);
        options = Small();
        options.MaxObjects = 1001;
        Assert.Throws<ArgumentOutOfRangeException>(() => Create(options));
        options = Small();
        options.Tokenizer = null;
        using var mute = Create(options);
        Assert.Throws<InvalidOperationException>(() => mute.Answer(new[] { scene }, Question));
    }

    [Fact]
    public void AnObjectWithoutNeighborsOrRelations_IsStillAScene()
    {
        using var model = Create();
        var alone = model.Scene(Noise("points", 0.5, 1, Points), Noise("images", 0.5, 1, Images), Noise("sizes", 0, 1, 6));
        Assert.Empty(model.Neighbors(Noise("sizes", 0, 1, 6))[0]);
        Assert.False(double.IsNaN(model.EvaluateTrainingObjective(new VisualConversation<double>(
            new[] { new VisualConversationTurn<double>("What is <OBJ000>?", "A chair.", new[] { alone }) }))));
        var options = Small();
        options.NumNeighbors = 0;
        using var list = Create(options);
        Assert.NotEmpty(list.Predict(list.Scene(Noise("points", 0.5, 2, Points), Noise("images", 0.5, 2, Images), Noise("sizes", 0, 2, 6))).ToArray());
    }

    [Fact]
    public void Defaults_AreThePublishedModels()
    {
        var o = new ThreeDGraphLLMOptions();
        Assert.Equal((1024, 1024, 512, 150, 2), (o.PointFeatureDim, o.ImageFeatureDim, o.RelationFeatureDim, o.MaxObjects, o.NumNeighbors));
        Assert.Equal((128256, 4096, 32, 32, 8, 14336), (o.VocabSize, o.DecoderDim, o.NumDecoderLayers, o.NumHeads, o.NumKeyValueHeads, o.FeedForwardDim));
        Assert.Equal((16, 16.0, 0.05), (o.LoraRank, o.LoraAlpha, o.LoraDropoutRate));
        Assert.Equal((5e-6, 0.02, 0.01), (o.LearningRate, o.WeightDecay, o.MaxGradNorm));
        Assert.Equal((64, 5, 3.0), (o.MaxGenerationLength, o.BeamCount, o.RepetitionPenalty));
    }
}

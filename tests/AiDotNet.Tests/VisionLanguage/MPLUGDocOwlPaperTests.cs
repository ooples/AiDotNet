using System;
using System.IO;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using Newtonsoft.Json.Linq;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Helpers;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Models;
using AiDotNet.VisionLanguage.Document;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

public sealed class MPLUGDocOwlPaperTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int width) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.TextGeneration,
        inputHeight: 28, inputWidth: 28, inputDepth: 3, outputSize: width);

    private static MPLUGDocOwlOptions Settings(bool text = false) => new()
    {
        ImageSize = 28, VisionDim = 8, AbstractorDim = 8, DecoderDim = 8, NumHeads = 2,
        NumVisionLayers = 1, NumDecoderLayers = 1, NumAbstractorLayers = 1, VocabSize = text ? 102 : 32,
        Seed = 777, DropoutRate = 0, MaxOutputTokens = 3,
        Tokenizer = text ? CharacterTokenizer.CreateAscii(new SpecialTokens()) : null,
    };

    private static Tensor<double> Page() => new(
        Enumerable.Range(0, 3 * 28 * 28).Select(i => i % 256 / 255.0).ToArray(), new[] { 3, 28, 28 });

    private static AiModelResult<double, Tensor<double>, Tensor<double>> Inference(MPLUGDocOwl<double> model) =>
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).BuildForInference();

    // Parameter rule shared with tools/reference-data/mplug_docowl_reference.py. The independent
    // implementation recomputes the full sequence at each step, without a KV cache.
    internal static double[] Parameter(string name, int[] shape)
    {
        int key = name.Select((c, i) => (i + 1) * c).Sum();
        double scale = name.Contains("norm") && name.EndsWith("weight", StringComparison.Ordinal) ? 1 : 0;
        return Enumerable.Range(0, shape.Aggregate(1, (n, d) => n * d))
            .Select(i => scale + ((i * i + 71 * i + key) % 509 - 254) / 1400.0).ToArray();
    }

    [Fact]
    public void PagePrefixAndThreeCachedSteps_MatchTransformersAndTheMplugAbstractor()
    {
        using var reference = new VisualChatReference("mplug_docowl_reference.json");
        var settings = Settings();
        using var model = new MPLUGDocOwl<double>(Architecture(32), settings);
        model.RequireNetwork().LoadWeights(TorchTensorSource.From(Parameter));
        var result = Inference(model);
        var image = Page();
        var visual = model.EncodeImage(image);
        Assert.Equal(new[] { 65, 8 }, visual.Shape.ToArray());
        VisualChatReference.Same(VisualChatReference.Values(reference.Fixture, "visual"), visual, "visual");
        var rows = model.ExtractText(image);
        Assert.Equal(new[] { 1, 3, 32 }, rows.Shape.ToArray());
        double[] expected = VisualChatReference.Values(reference.Fixture, "logits");
        VisualChatReference.Same(expected, rows, "greedy logits");
        var first = result.Predict(image);
        Assert.Equal(new[] { 1, 32 }, first.Shape.ToArray());
        VisualChatReference.Same(expected.Take(32).ToArray(), first, "facade first token");
        var blank = new Tensor<double>(new[] { 3, 28, 28 });
        Assert.False(first.ToArray().SequenceEqual(result.Predict(blank).ToArray()));
        Assert.Contains("Tokenizer", Assert.Throws<InvalidOperationException>(
            () => result.AnswerQuestion(image, "Title?")).Message);
    }

    [Fact]
    public void Facade_PromptAndExplicitRequestsUseTheSameTokenStream()
    {
        var settings = Settings(text: true);
        using var model = new MPLUGDocOwl<double>(Architecture(settings.VocabSize), settings);
        var result = Inference(model);
        var image = Page();
        var question = "Year?";
        var scores = model.AnswerDocumentQuestion(image, question);
        var answer = Assert.Single(result.AnswerQuestionAlternatives(image, question, 1));
        Assert.Equal(result.AnswerQuestion(image, question), answer.Text);
        Assert.Equal(scores.Shape[1], answer.TokenCount);
        for (int step = 0; step < answer.TokenCount; step++)
        {
            double[] row = scores.ToArray().Skip(step * settings.VocabSize).Take(settings.VocabSize).ToArray();
            Assert.Equal(Array.IndexOf(row, row.Max()), answer.Tokens[step].Id);
        }
        Assert.False(scores.ToArray().SequenceEqual(model.AnswerDocumentQuestion(image, "Date?").ToArray()));
        var another = new TextGenerationOptions { Sample = false, MaxNewTokens = 4, StopTokenIds = Array.Empty<int>() };
        Assert.Equal(4, Assert.Single(result.AnswerQuestionAlternatives(image, question, 1, another)).TokenCount);
        Assert.Equal(3, model.MaxGenerationLength);
    }

    internal static OptionSensitivityOutcome? CheckVisualOption(string option)
    {
        if (option is not (nameof(MPLUGDocOwlOptions.MaxOutputTokens) or nameof(MPLUGDocOwlOptions.MaxGenerationLength)
            or nameof(MPLUGDocOwlOptions.MaxSequenceLength) or nameof(MPLUGDocOwlOptions.MaxPages))) return null;
        var image = Page();
        var settings = Settings(text: true);
        const string question = "Read";
        int Count(int pages = 1)
        {
            using var model = new MPLUGDocOwl<double>(Architecture(settings.VocabSize), settings);
            var result = Inference(model);
            return Assert.Single(result.AnswerQuestionAlternatives(Enumerable.Repeat(image, pages).ToArray(), question, 1,
                new TextGenerationOptions { Sample = false, StopTokenIds = Array.Empty<int>() })).TokenCount;
        }

        if (option == nameof(settings.MaxGenerationLength))
        {
            settings.MaxOutputTokens = 4096;
            settings.MaxGenerationLength = 3;
        }
        Assert.Equal(3, Count());
        switch (option)
        {
            case nameof(settings.MaxPages):
                Assert.Contains("MaxPages", Assert.Throws<ArgumentException>(() => Count(2)).Message);
                settings.MaxPages = 2;
                Assert.Equal(3, Count(2));
                return OptionSensitivityOutcome.Sensitive;
            case nameof(settings.MaxOutputTokens):
                settings.MaxOutputTokens = 1;
                break;
            case nameof(settings.MaxGenerationLength):
                settings.MaxGenerationLength = 1;
                break;
            default:
                // One BOS, the two prompt spans, 65 visual rows, one available answer token.
                settings.MaxSequenceLength = 1 + "Human: ".Length + 65 + $"\nHuman: {question}\nAI: ".Length + 1;
                break;
        }
        Assert.Equal(1, Count());
        return OptionSensitivityOutcome.Sensitive;
    }

    [Fact]
    public void DefaultAndExplicitBudgets_AreObservableThroughTheBuilder()
    {
        foreach (string key in new[] { "MaxPages", "MaxSequenceLength", "MaxGenerationLength", "MaxOutputTokens" })
            Assert.Equal(OptionSensitivityOutcome.Sensitive, CheckVisualOption(key));
        var settings = Settings();
        settings.MaxGenerationLength = 2;
        Assert.Contains("disagree", Assert.Throws<ArgumentException>(
            () => new MPLUGDocOwl<double>(Architecture(32), settings)).Message);
        settings.MaxOutputTokens = 0;
        Assert.Throws<ArgumentOutOfRangeException>(() => new MPLUGDocOwl<double>(Architecture(32), settings));
    }

    [Fact]
    public void Onnx_OnlyTheSequenceAxisIsLimited_EmbeddingGraphsRemainRawPredictions()
    {
        using var fixture = new OnnxVisionLanguageFixture();
        var settings = Settings();
        settings.MaxOutputTokens = 1;
        string Graph(OnnxVisionLanguageFixture.OutputKind output, int width = 32) =>
            fixture.WriteEncoder(OnnxVisionLanguageFixture.EncoderKind.Image, embedding: width, image: 28, outputKind: output);
        var page = new Tensor<double>(Enumerable.Range(0, 3).SelectMany(c => Enumerable.Repeat(settings.ImageMean[c], 28 * 28))
            .ToArray(), new[] { 1, 3, 28, 28 });
        using var scores = new MPLUGDocOwl<double>(Architecture(32),
            Graph(OnnxVisionLanguageFixture.OutputKind.BatchedTokenFeatures), settings);
        var answer = scores.GenerateFromImage(page);
        Assert.Equal(new[] { 2, 1, 32 }, answer.Shape.ToArray());
        Assert.Equal(Enumerable.Range(1, 32).Concat(Enumerable.Range(65, 32)).Select(i => (double)i), answer.ToArray());
        Assert.Equal(new[] { 2, 2, 32 }, Inference(scores).Predict(page).Shape.ToArray());
        Assert.Throws<NotSupportedException>(() => scores.AnswerDocumentQuestion(page, "number?"));
        using var embedding = new MPLUGDocOwl<double>(Architecture(32),
            Graph(OnnxVisionLanguageFixture.OutputKind.FixedEmbedding), settings);
        Assert.Equal(new[] { 1, 32 }, Inference(embedding).Predict(page).Shape.ToArray());
        Assert.Throws<NotSupportedException>(() => embedding.ExtractText(page));
        using var wrong = new MPLUGDocOwl<double>(Architecture(32),
            Graph(OnnxVisionLanguageFixture.OutputKind.FirstTokenEmbedding, 16), settings);
        Assert.Throws<NotSupportedException>(() => wrong.GenerateFromImage(page));
    }

    [Fact]
    public void LearningRateAndDecoupledWeightDecay_ChangeTheFirstStep()
    {
        double[] Train(double rate, double decay)
        {
            var settings = Settings();
            settings.LearningRate = rate;
            settings.WeightDecay = decay;
            using var model = new MPLUGDocOwl<double>(Architecture(32), settings);
            var target = new Tensor<double>(Enumerable.Range(0, 32).Select(i => i == 3 ? 1.0 : 0.0).ToArray(), new[] { 1, 32 });
            model.Train(Page().Reshape(new[] { 1, 3, 28, 28 }), target);
            return Inference(model).Predict(Page()).ToArray();
        }

        var control = Train(1e-4, 0.01);
        Assert.Equal(control, Train(1e-4, 0.01));
        Assert.False(control.SequenceEqual(Train(2e-4, 0.01)));
        Assert.False(control.SequenceEqual(Train(1e-4, 0.02)));
    }

    [Fact]
    public void FittingFirstTokenScores_ChangesTheSameOutputUsedForGeneration()
    {
        var settings = Settings();
        using var model = new MPLUGDocOwl<double>(Architecture(32), settings);
        var page = Page();
        var batch = page.Reshape(new[] { 1, 3, 28, 28 });
        var before = model.Predict(batch).ToArray();
        var target = new Tensor<double>(Enumerable.Range(0, 32).Select(i => i == 3 ? 1.0 : 0.0).ToArray(), new[] { 1, 32 });
        model.Train(batch, target);
        double peak = before.Max();
        double expectedLoss = peak + Math.Log(before.Sum(x => Math.Exp(x - peak))) - before[3];
        Assert.InRange(Math.Abs(expectedLoss - model.GetLastLoss()), 0, 1e-10);
        var after = Inference(model).Predict(batch).ToArray();
        Assert.All(after, x => Assert.True(!double.IsInfinity(x) && !double.IsNaN(x)));
        Assert.False(before.SequenceEqual(after));
        VisualChatReference.Same(after, new Tensor<double>(model.GenerateFromImage(page).ToArray().Take(32).ToArray(), new[] { 1, 32 }),
            "trained first token");
    }

    [Fact]
    public void Facade_Clone_KeepsTokenizerAndDecoder()
    {
        var settings = Settings(text: true);
        using var model = new MPLUGDocOwl<double>(Architecture(settings.VocabSize), settings);
        var result = Inference(model);
        var page = Page();
        var expected = result.Predict(page).ToArray();
        var answer = result.AnswerQuestion(page, "Name?");
        var clone = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(result.Clone());
        Assert.Equal(expected, clone.Predict(page).ToArray());
        Assert.Equal(answer, clone.AnswerQuestion(page, "Name?"));
    }

    [Fact]
    public void Facade_SaveLoad_KeepsTokenizerAndDecoder()
    {
        var settings = Settings(text: true);
        using var model = new MPLUGDocOwl<double>(Architecture(settings.VocabSize), settings);
        var result = Inference(model);
        var page = Page();
        var expected = result.Predict(page).ToArray();
        var answer = result.AnswerQuestion(page, "Name?");
        using var saved = new MemoryStream();
        result.SaveState(saved);
        saved.Position = 0;
        var different = Settings(text: true);
        different.Tokenizer = null;
        different.Seed = 41;
        using var target = new MPLUGDocOwl<double>(Architecture(different.VocabSize), different);
        var restored = Inference(target);
        restored.LoadState(saved);
        Assert.Equal(expected, restored.Predict(page).ToArray());
        Assert.Equal(answer, restored.AnswerQuestion(page, "Name?"));
    }

    [Fact]
    public void Builder_ReadsOriginalHeadInterleaving_AndObservedFeedForwardWidth()
    {
        using var fixture = Checkpoint();
        var source = fixture.Checkpoint();
        var result = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(source).BuildForInference();
        var prediction = result.Predict(Page());
        VisualChatReference.Same(VisualChatReference.Values(fixture.Fixture, "pretrained"), prediction, "checkpoint first token");
        Assert.Equal(prediction.ToArray(), result.Clone().Predict(Page()).ToArray());
        // The model can score a page without a tokenizer. Text must never be silently dropped.
        Assert.Throws<InvalidOperationException>(() => result.AnswerQuestion(Page(), "Date?"));

        // An explicit companion tokenizer is routed through the existing builder, with no model-specific entry point.
        string tokenizer = CompanionTokenizer(source);
        var reader = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(source.WithTokenizer(tokenizer)).BuildForInference();
        var answer = Assert.Single(reader.AnswerQuestionAlternatives(Page(), "Date?", 1,
            new TextGenerationOptions { MaxNewTokens = 2, StopTokenIds = Array.Empty<int>() }));
        Assert.Equal(2, answer.TokenCount);
        var cloned = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(reader.Clone());
        Assert.Equal(reader.AnswerQuestion(Page(), "Date?"), cloned.AnswerQuestion(Page(), "Date?"));
        File.WriteAllText(Path.Combine(source.Locator, "tokenizer_config.json"),
            new JObject { ["unk_token"] = "<unk>", ["bos_token"] = "</s>", ["eos_token"] = "<s>" }.ToString());
        Assert.Throws<ArgumentException>(() => new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(source));
    }

    [Fact]
    public void Builder_RefusesMissingExtraAndTransposedWeightsAndIncorrectAttention()
    {
        using var fixture = Checkpoint();
        void Load(PretrainedSource source) =>
            new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(source);
        foreach (string remove in new[] { "query_tokens", "language_model.lm_head.weight",
                     "vision_model.encoder.layers.0.self_attn.query_key_value.weight",
                     "abstractor.encoder.layers.0.crossattention.output.mlp.w3.weight" })
        {
            var source = fixture.Checkpoint(rename: key => key == remove ? null : key);
            Assert.Throws<InvalidDataException>(() => Load(source));
        }
        var incompatible = fixture.Checkpoint(config: config => config["vision_config"]!["num_attention_heads"] = 1);
        Assert.Throws<NotSupportedException>(() => Load(incompatible));

        var state = (JObject)fixture.Fixture["state"]!;
        var shapes = (JObject)fixture.Fixture["shapes"]!;
        const string additional = "abstractor.cut_patch_embedding_h.weight";
        state[additional] = new JArray(1.0);
        shapes[additional] = new JArray(1);
        Assert.Contains(additional, Assert.Throws<InvalidDataException>(() => Load(fixture.Checkpoint())).Message);
        state.Remove(additional);
        shapes.Remove(additional);
        shapes["language_model.lm_head.weight"] = new JArray(8, 32);
        Assert.Contains("lm_head", Assert.Throws<InvalidDataException>(() => Load(fixture.Checkpoint())).Message);
    }

    internal static string CompanionTokenizer(PretrainedSource source)
    {
        string tokenizer = Path.Combine(source.Locator, "tokenizer.json");
        File.WriteAllText(tokenizer, new JObject
        {
            ["model"] = new JObject
            {
                ["type"] = "WordLevel", ["unk_token"] = "<unk>",
                ["vocab"] = new JObject { ["<unk>"] = 0, ["<s>"] = 1, ["</s>"] = 2, ["Human:"] = 3, ["AI:"] = 4, ["Date?"] = 5 },
            },
        }.ToString());
        File.WriteAllText(Path.Combine(source.Locator, "tokenizer_config.json"),
            new JObject { ["unk_token"] = "<unk>", ["bos_token"] = "<s>", ["eos_token"] = "</s>" }.ToString());
        return tokenizer;
    }

    internal static VisualChatReference Checkpoint()
    {
        var fixture = new VisualChatReference("mplug_docowl_reference.json");
        // The released 7B checkpoint has an abstractor FFN width of 2816 at hidden = 1024.
        // Keep that ratio here (22 at hidden = 8). The reference class default would give 32.
        fixture.Fixture["config"] = new JObject
        {
            ["model_type"] = "mplug-owl", ["num_query_tokens"] = 64,
            ["vision_config"] = new JObject
            {
                ["image_size"] = 28, ["patch_size"] = 14, ["hidden_size"] = 8, ["intermediate_size"] = 32,
                ["num_hidden_layers"] = 1, ["num_attention_heads"] = 2, ["layer_norm_eps"] = 1e-6,
            },
            ["visual_abstractor_config"] = new JObject
            {
                ["hidden_size"] = 8, ["num_hidden_layers"] = 1, ["intermediate_size"] = 22, ["num_attention_heads"] = 2,
            },
            ["text_config"] = new JObject
            {
                ["model_type"] = "llama", ["hidden_size"] = 8, ["num_attention_heads"] = 2, ["num_hidden_layers"] = 1,
                ["intermediate_size"] = 256, ["max_position_embeddings"] = 256, ["vocab_size"] = 32,
                ["rms_norm_eps"] = 1e-6, ["bos_token_id"] = 1, ["eos_token_id"] = 2,
            },
        };
        var state = new JObject();
        var shapes = new JObject();
        void Add(string name, int[] shape, string? reference = null)
        {
            shapes[name] = new JArray(shape);
            state[name] = new JArray(Parameter(reference ?? name, shape));
        }
        void Linear(string name, int rows, int columns, string? reference = null)
        {
            Add(name + ".weight", new[] { rows, columns }, (reference ?? name) + ".weight");
            Add(name + ".bias", new[] { rows }, (reference ?? name) + ".bias");
        }
        void Norm(string name, string? reference = null, int width = 8)
        {
            Add(name + ".weight", new[] { width }, (reference ?? name) + ".weight");
            Add(name + ".bias", new[] { width }, (reference ?? name) + ".bias");
        }

        const string e = "vision_model.embeddings.", v = "vision_model.encoder.layers.0.";
        Add(e + "patch_embed.weight", new[] { 8, 3, 14, 14 }, e + "patch_embedding.weight");
        Add(e + "cls_token", new[] { 1, 1, 8 }, e + "class_embedding");
        Add(e + "position_embedding", new[] { 1, 5, 8 }, e + "position_embedding.weight");
        Norm(e + "pre_layernorm", "vision_model.pre_layrnorm");
        Norm(v + "input_layernorm", v + "layer_norm1");
        Norm(v + "post_attention_layernorm", v + "layer_norm2");
        Norm("vision_model.post_layernorm");
        foreach (string kind in new[] { "weight", "bias" })
        {
            int[] shape = kind == "weight" ? new[] { 8, 8 } : new[] { 8 };
            string key = v + "self_attn.query_key_value." + kind;
            var qkv = "qkv".Select(letter => Parameter(v + "self_attn." + letter + "_proj." + kind, shape)).ToArray();
            int part = qkv[0].Length / 2;
            state[key] = new JArray(Enumerable.Range(0, 2)
                .SelectMany(head => qkv.SelectMany(values => values.Skip(head * part).Take(part))));
            shapes[key] = kind == "weight" ? new JArray(24, 8) : new JArray(24);
        }
        Linear(v + "self_attn.dense", 8, 8, v + "self_attn.out_proj");
        Linear(v + "mlp.fc1", 32, 8);
        Linear(v + "mlp.fc2", 8, 32);

        const string a = "abstractor.encoder.layers.0.crossattention.";
        Add("query_tokens", new[] { 1, 64, 8 });
        foreach (var name in new[] { "norm1", "normk", "output.norm2" }) Norm(a + name);
        foreach (var name in new[] { "query", "key", "value" }) Linear(a + "attention." + name, 8, 8);
        Linear(a + "output.out_proj", 8, 8);
        Linear(a + "output.mlp.w1", 22, 8);
        Linear(a + "output.mlp.w2", 8, 22);
        Linear(a + "output.mlp.w3", 22, 8);
        Norm(a + "output.mlp.ffn_ln", width: 22);
        Linear("abstractor.visual_fc", 8, 8);
        Add("abstractor.vit_eos", new[] { 1, 1, 8 });

        const string l = "language_model.model.", layer = l + "layers.0.";
        Add(l + "embed_tokens.weight", new[] { 32, 8 });
        Add(layer + "input_layernorm.weight", new[] { 8 });
        Add(layer + "post_attention_layernorm.weight", new[] { 8 });
        foreach (char name in "qkvo") Add(layer + "self_attn." + name + "_proj.weight", new[] { 8, 8 });
        Add(layer + "mlp.gate_proj.weight", new[] { 256, 8 });
        Add(layer + "mlp.up_proj.weight", new[] { 256, 8 });
        Add(layer + "mlp.down_proj.weight", new[] { 8, 256 });
        Add(l + "norm.weight", new[] { 8 });
        Add("language_model.lm_head.weight", new[] { 32, 8 });
        fixture.Fixture["state"] = state;
        fixture.Fixture["shapes"] = shapes;
        return fixture;
    }
}

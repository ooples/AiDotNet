using AiDotNet.Data.Loaders;
using AiDotNet.Document.LayoutAware;
using AiDotNet.Document.Options;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Document;

/// <summary>
/// LiLT against Hugging Face's implementation with small random weights (tools/reference-data/lilt_reference.py).
/// </summary>
public sealed class LiLTPaperTests
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "UnitTests", "Document", "ReferenceData", "lilt_reference.json"))));

    public LiLTPaperTests() => TestModuleInitializer.EnsureInitialized();

    [Theory]
    [InlineData("tokens", LayoutDocumentTask.TokenClassification, 3)]
    [InlineData("question", LayoutDocumentTask.QuestionAnswering, 2)]
    [InlineData("page", LayoutDocumentTask.PageClassification, 4)]
    public void ScoresAndOneTrainingStep_MatchTheOfficialCode(string name, LayoutDocumentTask task, int classes)
    {
        var expected = (JObject)Value(Value(Fixture.Value, "cases"), name);
        using var model = new LiLT<double>(Architecture(), Small(task, classes), optimizer: Sgd((double)Value(Fixture.Value, "rate")));
        Load(model, (JObject)Value(expected, "head"));
        var input = Rows();
        var targets = Value(Value(Fixture.Value, "targets"), name);
        double[] labels = targets.SelectMany(t => t is JArray row ? row.Select(v => (double)v) : new[] { (double)t }).ToArray();
        var target = new Tensor<double>(labels, targets.First is JArray first ? new[] { 2, first.Count } : new[] { 2 });

        AssertScores(expected, "logits", model.Predict(input), task);
        model.Train(input, target);
        double loss = (double)Value(expected, "loss");
        Assert.True(Math.Abs(loss - model.GetLastLoss()) < 1e-7 * Math.Max(1, loss), $"loss {loss} vs {model.GetLastLoss()}");
        AssertScores(expected, "logits_after_step", model.Predict(input), task);
    }

    [Fact]
    public void Padding_ChangesNoScoreOfTheText()
    {
        using var model = new LiLT<double>(Architecture(), Small(LayoutDocumentTask.TokenClassification, 3));
        Load(model, (JObject)Value(Value(Value(Fixture.Value, "cases"), "tokens"), "head"));
        double[] all = Rows().ToArray().Skip(30).ToArray();
        var padded = model.Predict(new Tensor<double>(all, new[] { 1, 6, 5 }));
        var alone = model.Predict(new Tensor<double>(all.Take(20).ToArray(), new[] { 1, 4, 5 }));
        Assert.Equal(new[] { 1, 6, 3 }, padded.Shape.ToArray());
        for (int i = 0; i < alone.Length; i++) Assert.Equal(alone.GetFlat(i), padded.GetFlat(i), 8);
    }

    [Fact]
    public void Defaults_AreThePublishedCheckpoints()
    {
        var options = new LiLTOptions();
        Assert.Equal((50265, 514, 1024, 128, 128, 3072), (options.VocabSize, options.MaxPositionEmbeddings, options.MaxBoxPositionEmbeddings,
            options.CoordinateSize, options.ShapeSize, options.IntermediateDim));
        Assert.Equal((4, 1, 1e-5), (options.ChannelShrinkRatio, options.PaddingTokenId, options.LayerNormEpsilon));
        // lilt-infoxlm-base.
        Assert.Equal(250002, new LiLTOptions { TextBackbone = "infoxlm-base" }.VocabSize);
        Assert.Throws<ArgumentException>(() => new LiLTOptions { TextBackbone = "bert" });
    }

    [Fact]
    public void FreshWeights_StartLikeTheOfficialCode()
    {
        using var model = new LiLT<double>(Architecture(), new LiLTOptions { VocabSize = 500, HiddenDim = 96, NumHeads = 4, NumLayers = 1 });
        double[] words = model.GetParameters().ToArray().Take(500 * 96).ToArray();
        Assert.All(words.Skip(96).Take(96), value => Assert.Equal(0.0, value));   // The padding row.
        double[] drawn = words.Skip(192).ToArray();
        Assert.InRange(drawn.Average(), -5e-4, 5e-4);
        Assert.InRange(Math.Sqrt(drawn.Average(v => v * v)), 0.0195, 0.0205);
    }

    [Fact]
    public void Words_BecomeRowsWithTheirBoxes()
    {
        using var model = new LiLT<double>(Architecture(), Small(LayoutDocumentTask.TokenClassification, 3), Tokenizer());
        var rows = model.EncodeWords(new[] { "total", "cash" }, new Tensor<double>(new double[] { 1, 2, 30, 4, 32, 2, 60, 4 }, new[] { 2, 4 }));
        // <s> total cash </s>; The English checkpoint gives both special tokens an empty box.
        Assert.Equal(new double[] { 0, 0, 0, 0, 0, 5, 1, 2, 30, 4, 6, 32, 2, 60, 4, 2, 0, 0, 0, 0 }, rows.ToArray());
        var question = model.EncodeWords(new[] { "cash" }, new Tensor<double>(new double[] { 1, 2, 30, 4 }, new[] { 1, 4 }), "total");
        // <s> question </s></s> words </s>.
        Assert.Equal(new double[] { 0, 5, 2, 2, 6, 2 }, question.ToArray().Where((_, i) => i % 5 == 0));
    }

    [Fact]
    public void WordLabelsAndAnswers_FollowTheScores()
    {
        var words = new[] { "total", "cash", "tax" };
        var boxes = new Tensor<double>(new double[] { 1, 2, 30, 4, 32, 2, 60, 4, 1, 10, 30, 14 }, new[] { 3, 4 });
        using (var model = new LiLT<double>(Architecture(), Small(LayoutDocumentTask.TokenClassification, 3), Tokenizer()))
        {
            Load(model, (JObject)Value(Value(Value(Fixture.Value, "cases"), "tokens"), "head"));
            var labels = model.LabelWords(null, words, boxes);
            double[] scores = model.Predict(model.EncodeWords(words, boxes)).ToArray();
            Assert.Equal(words, labels.Select(l => l.Word));
            foreach (var label in labels)
            {
                double[] own = scores.Skip((label.Index + 1) * 3).Take(3).ToArray();
                Assert.Equal(Array.IndexOf(own, own.Max()), label.Label);
                Assert.Equal(Math.Exp(own.Max()) / own.Sum(Math.Exp), label.Confidence, 9);
            }
            Assert.Throws<InvalidOperationException>(() => model.AnswerQuestion(null, "tax", words, boxes));
        }
        using var reader = new LiLT<double>(Architecture(), Small(LayoutDocumentTask.QuestionAnswering, 2), Tokenizer());
        Load(reader, (JObject)Value(Value(Value(Fixture.Value, "cases"), "question"), "head"));
        var answer = reader.AnswerQuestion(null, "tax", words, boxes);
        double[] starts = reader.Predict(reader.EncodeWords(words, boxes, "tax")).ToArray();
        int length = starts.Length / 2;
        // <s> tax </s></s> puts the words at 4, 5 and 6.
        var best = (from s in Enumerable.Range(0, 3) from e in Enumerable.Range(s, 3 - s) orderby starts[4 + s] + starts[length + 4 + e] descending select (s, e)).First();
        Assert.Equal(string.Join(" ", words.Skip(best.s).Take(best.e - best.s + 1)), answer.Answer);
        Assert.InRange(answer.ConfidenceValue, 0.0, 1.0);
    }

    [Fact]
    public void WrongInput_IsRefused()
    {
        using var model = new LiLT<double>(Architecture(), Small(LayoutDocumentTask.TokenClassification, 3));
        Assert.Throws<ArgumentException>(() => model.Predict(new Tensor<double>(new double[] { 15 }, new[] { 1 })));
        Assert.Throws<ArgumentException>(() => model.Predict(new Tensor<double>(new[] { 9 })));
        Assert.Throws<ArgumentException>(() => model.Predict(new Tensor<double>(new double[] { 3, 0, 0, 64, 0 }, new[] { 1, 5 })));
        Assert.Throws<InvalidOperationException>(() => model.EncodeWords(new[] { "total" }, new Tensor<double>(new[] { 1, 4 })));
        Assert.Throws<NotSupportedException>(() => model.AnswerQuestion(new Tensor<double>(new[] { 3, 8, 8 }), "tax"));
        Assert.Throws<NotSupportedException>(() => model.Predict(new Tensor<double>(new[] { 3, 8, 8 })));
    }

    [Fact]
    public void ACheckpointThatIsNoFolder_IsRefusedInsteadOfDownloaded()
    {
        var options = Small(LayoutDocumentTask.TokenClassification, 3);
        options.PretrainedModelPath = "some-owner/some-model";
        Assert.Throws<DirectoryNotFoundException>(() => new LiLT<double>(Architecture(), options));
    }

    [Fact(Timeout = 300000)]
    public async Task ThroughTheBuilder_LearnsSavesAndClones()
    {
        await Task.Yield();
        // The class of a token is whether its box is in the left or the right half: only the layout tells them apart.
        const int pages = 48, length = 6, width = 5 * length;
        var random = new Random(11);
        double[] inputs = new double[pages * width], labels = new double[pages * length];
        for (int page = 0; page < pages; page++)
            for (int token = 0; token < length; token++)
            {
                int left = random.Next(0, 50), at = (page * width) + (5 * token);
                double[] row = { random.Next(3, 15), left, 5 * token, left + 10, (5 * token) + 4 };
                row.CopyTo(inputs, at);
                labels[(page * length) + token] = left < 25 ? 0 : 1;
            }
        var x = new Tensor<double>(inputs, new[] { pages, length, 5 });
        var y = new Tensor<double>(labels, new[] { pages, length });
        // Early stopping is off on purpose: the loss on the few held-out pages stays flat for more than ten epochs before the
        // model learns the layout. Hugging Face's LiLT does the same on this task: 55-61 % right with early stopping, 90-98 % without.
        var model = new LiLT<double>(Architecture(), Small(LayoutDocumentTask.TokenClassification, 2));
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.01, MaxIterations = 60, Seed = 5, UseEarlyStopping = false }))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();

        double[] scores = result.Predict(x).ToArray();
        Assert.Equal(pages * length * 2, scores.Length);
        double right = Enumerable.Range(0, labels.Length).Count(i => (scores[2 * i] < scores[(2 * i) + 1] ? 1 : 0) == labels[i]);
        Assert.InRange(right / labels.Length, 0.9, 1.0);

        double[] own = model.Predict(x).ToArray();
        using var clone = Assert.IsType<LiLT<double>>(model.Clone());
        Assert.Equal(own, clone.Predict(x).ToArray());
        using var loaded = new LiLT<double>(Architecture(), Small(LayoutDocumentTask.TokenClassification, 2));
        loaded.Deserialize(model.Serialize());
        Assert.Equal(own, loaded.Predict(x).ToArray());
    }

    private static LiLTOptions Small(LayoutDocumentTask task, int classes) => new()
    {
        Task = task,
        NumClasses = classes,
        VocabSize = 15,
        HiddenDim = 12,
        NumLayers = 2,
        NumHeads = 2,
        IntermediateDim = 18,
        ChannelShrinkRatio = 3,
        MaxSequenceLength = 8,
        MaxBoxPositionEmbeddings = 64,
        DropoutRate = 0,
        MaxGradNorm = 1e9,
    };

    private static NeuralNetworkArchitecture<double> Architecture() => new(InputType.OneDimensional,
        NeuralNetworkTaskType.MultiClassClassification, inputSize: 8, outputSize: 3);

    private static GradientDescentOptimizer<double, Tensor<double>, Tensor<double>> Sgd(double rate) => new(null,
        new GradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = rate,
            EnableGradientClipping = false,
            UseAdaptiveLearningRate = false,
        });

    // Ids as in the fixture's configuration: <s> 0, <pad> 1, </s> 2.
    private static ITokenizer Tokenizer() => new WordPieceTokenizer(new AiDotNet.Tokenization.Vocabulary.Vocabulary(new Dictionary<string, int>
    {
        ["<s>"] = 0, ["<pad>"] = 1, ["</s>"] = 2, ["<unk>"] = 3, ["<mask>"] = 4, ["total"] = 5, ["cash"] = 6, ["tax"] = 7,
    }, "<unk>"), new SpecialTokens
    {
        ClsToken = "<s>", BosToken = "<s>", PadToken = "<pad>", SepToken = "</s>", EosToken = "</s>", UnkToken = "<unk>", MaskToken = "<mask>",
    });

    private static Tensor<double> Rows()
    {
        var boxes = Value(Fixture.Value, "boxes").SelectMany(p => p).Select(b => b.Select(v => (double)v)).ToArray();
        double[] ids = Value(Fixture.Value, "ids").SelectMany(p => p).Select(v => (double)v).ToArray();
        return new Tensor<double>(ids.SelectMany((id, i) => boxes[i].Prepend(id)).ToArray(), new[] { 2, 6, 5 });
    }

    private static void Load(LiLT<double> model, JObject head)
    {
        var state = new Dictionary<string, Tensor<float>>();
        foreach (var part in new[] { (JObject)Value(Fixture.Value, "encoder"), head })
            foreach (var entry in part.Properties())
                state[entry.Name] = new Tensor<float>(Doubles(entry.Value, "values").Select(v => (float)v).ToArray(),
                    Value(entry.Value, "shape").Select(d => (int)d).ToArray());
        model.LoadTorchWeights(TorchTensorSource.From(state));
    }

    // The scores of padded text are not part of the output's meaning: the page's second text ends after four tokens.
    private static void AssertScores(JObject expected, string key, Tensor<double> actual, LayoutDocumentTask task)
    {
        double[] wanted = Doubles(expected, key);
        Assert.Equal(wanted.Length, actual.Length);
        int classes = actual.Shape[actual.Rank - 1];
        for (int i = 0; i < wanted.Length; i++)
        {
            if (task == LayoutDocumentTask.TokenClassification && i / classes >= 10) continue;
            Assert.True(Math.Abs(wanted[i] - actual.GetFlat(i)) < 1e-7 * Math.Max(1, Math.Abs(wanted[i])), $"{key} {i}: {wanted[i]} vs {actual.GetFlat(i)}");
        }
    }

    private static JToken Value(JToken parent, string name) => parent[name] ?? throw new InvalidDataException($"The fixture has no '{name}'.");

    private static double[] Doubles(JToken parent, string name) => Value(parent, name).Select(v => (double)v).ToArray();
}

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
/// LayoutLM against Hugging Face's implementation with small random weights (tools/reference-data/layoutlm_reference.py).
/// </summary>
public sealed class LayoutLMPaperTests
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "UnitTests", "Document", "ReferenceData", "layoutlm_reference.json"))));

    public LayoutLMPaperTests() => TestModuleInitializer.EnsureInitialized();

    [Theory]
    [InlineData("tokens", LayoutDocumentTask.TokenClassification, 3)]
    [InlineData("question", LayoutDocumentTask.QuestionAnswering, 2)]
    [InlineData("page", LayoutDocumentTask.PageClassification, 4)]
    public void ScoresAndOneTrainingStep_MatchTheOfficialCode(string name, LayoutDocumentTask task, int classes)
    {
        var expected = (JObject)Value(Value(Fixture.Value, "cases"), name);
        using var model = new LayoutLM<double>(Architecture(), Small(task, classes), optimizer: Sgd((double)Value(Fixture.Value, "rate")));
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
        using var model = new LayoutLM<double>(Architecture(), Small(LayoutDocumentTask.TokenClassification, 3));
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
        var options = new LayoutLMOptions();
        Assert.Equal((30522, 512, 1024, 768, 3072, 2), (options.VocabSize, options.MaxPositionEmbeddings, options.MaxBoxPositionEmbeddings,
            options.HiddenDim, options.IntermediateDim, options.TypeVocabSize));
        Assert.Equal((0, 1e-12), (options.PaddingTokenId, options.LayerNormEpsilon));
    }

    [Fact]
    public void FreshWeights_StartLikeTheOfficialCode()
    {
        using var model = new LayoutLM<double>(Architecture(), new LayoutLMOptions { VocabSize = 500, HiddenDim = 96, NumHeads = 4, NumLayers = 1 });
        double[] words = model.GetParameters().ToArray().Take(500 * 96).ToArray();
        Assert.All(words.Take(96), value => Assert.Equal(0.0, value));   // The padding row.
        double[] drawn = words.Skip(96).ToArray();
        Assert.InRange(drawn.Average(), -5e-4, 5e-4);
        Assert.InRange(Math.Sqrt(drawn.Average(v => v * v)), 0.0195, 0.0205);
    }

    [Fact]
    public void Words_BecomeRowsWithTheirBoxes()
    {
        using var model = new LayoutLM<double>(Architecture(), Small(LayoutDocumentTask.TokenClassification, 3), Tokenizer());
        var rows = model.EncodeWords(new[] { "total", "cash" }, new Tensor<double>(new double[] { 1, 2, 30, 4, 32, 2, 60, 4 }, new[] { 2, 4 }));
        // [CLS] total cash [SEP], whose box is the far corner.
        Assert.Equal(new double[] { 1, 0, 0, 0, 0, 5, 1, 2, 30, 4, 6, 32, 2, 60, 4, 2, 1000, 1000, 1000, 1000 }, rows.ToArray());
        var question = model.EncodeWords(new[] { "cash" }, new Tensor<double>(new double[] { 1, 2, 30, 4 }, new[] { 1, 4 }), "total");
        // [CLS] question [SEP] words [SEP].
        Assert.Equal(new double[] { 1, 5, 2, 6, 2 }, question.ToArray().Where((_, i) => i % 5 == 0));
    }

    [Fact]
    public void WordLabelsAndAnswers_FollowTheScores()
    {
        var words = new[] { "total", "cash", "tax" };
        var boxes = new Tensor<double>(new double[] { 1, 2, 30, 4, 32, 2, 60, 4, 1, 10, 30, 14 }, new[] { 3, 4 });
        using (var model = new LayoutLM<double>(Architecture(), WholeGrid(LayoutDocumentTask.TokenClassification, 3), Tokenizer()))
        {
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
        using var reader = new LayoutLM<double>(Architecture(), WholeGrid(LayoutDocumentTask.QuestionAnswering, 2), Tokenizer());
        var answer = reader.AnswerQuestion(null, "tax", words, boxes);
        double[] starts = reader.Predict(reader.EncodeWords(words, boxes, "tax")).ToArray();
        int length = starts.Length / 2;
        // [CLS] tax [SEP] puts the words at 3, 4 and 5.
        var best = (from s in Enumerable.Range(0, 3) from e in Enumerable.Range(s, 3 - s) orderby starts[3 + s] + starts[length + 3 + e] descending select (s, e)).First();
        Assert.Equal(string.Join(" ", words.Skip(best.s).Take(best.e - best.s + 1)), answer.Answer);
        Assert.InRange(answer.ConfidenceValue, 0.0, 1.0);
    }

    [Fact]
    public void WrongInput_IsRefused()
    {
        using var model = new LayoutLM<double>(Architecture(), Small(LayoutDocumentTask.TokenClassification, 3));
        Assert.Throws<ArgumentException>(() => model.Predict(new Tensor<double>(new double[] { 15 }, new[] { 1 })));
        Assert.Throws<ArgumentException>(() => model.Predict(new Tensor<double>(new[] { 9 })));
        Assert.Throws<ArgumentException>(() => model.Predict(new Tensor<double>(new double[] { 3, 0, 0, 64, 0 }, new[] { 1, 5 })));
        Assert.Throws<InvalidOperationException>(() => model.EncodeWords(new[] { "total" }, new Tensor<double>(new[] { 1, 4 })));
        Assert.Throws<NotSupportedException>(() => model.Predict(new Tensor<double>(new[] { 3, 8, 8 })));
    }

    [Fact]
    public void ACheckpointThatIsNoFolder_IsRefusedInsteadOfDownloaded()
    {
        var options = Small(LayoutDocumentTask.TokenClassification, 3);
        options.PretrainedModelPath = "some-owner/some-model";
        Assert.Throws<DirectoryNotFoundException>(() => new LayoutLM<double>(Architecture(), options));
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
        var model = new LayoutLM<double>(Architecture(), Small(LayoutDocumentTask.TokenClassification, 2));
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.01, MaxIterations = 60, Seed = 5 }))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();

        double[] scores = result.Predict(x).ToArray();
        Assert.Equal(pages * length * 2, scores.Length);
        double right = Enumerable.Range(0, labels.Length).Count(i => (scores[2 * i] < scores[(2 * i) + 1] ? 1 : 0) == labels[i]);
        Assert.InRange(right / labels.Length, 0.9, 1.0);

        double[] own = model.Predict(x).ToArray();
        using var clone = Assert.IsType<LayoutLM<double>>(model.Clone());
        Assert.Equal(own, clone.Predict(x).ToArray());
        using var loaded = new LayoutLM<double>(Architecture(), Small(LayoutDocumentTask.TokenClassification, 2));
        loaded.Deserialize(model.Serialize());
        Assert.Equal(own, loaded.Predict(x).ToArray());
    }

    // [SEP]'s box is the grid's far corner, 1000, which the fixture's 64 rows can't hold; fresh weights serve as well here.
    private static LayoutLMOptions WholeGrid(LayoutDocumentTask task, int classes)
    {
        var options = Small(task, classes);
        options.MaxBoxPositionEmbeddings = 1024;
        return options;
    }

    private static LayoutLMOptions Small(LayoutDocumentTask task, int classes) => new()
    {
        Task = task,
        NumClasses = classes,
        VocabSize = 15,
        HiddenDim = 12,
        NumLayers = 2,
        NumHeads = 2,
        IntermediateDim = 16,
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

    // Ids as in the fixture's configuration: [PAD] 0, [CLS] 1, [SEP] 2.
    private static ITokenizer Tokenizer() => new WordPieceTokenizer(new AiDotNet.Tokenization.Vocabulary.Vocabulary(new Dictionary<string, int>
    {
        ["[PAD]"] = 0, ["[CLS]"] = 1, ["[SEP]"] = 2, ["[UNK]"] = 3, ["[MASK]"] = 4, ["total"] = 5, ["cash"] = 6, ["tax"] = 7,
    }, "[UNK]"), new SpecialTokens
    {
        ClsToken = "[CLS]", PadToken = "[PAD]", SepToken = "[SEP]", UnkToken = "[UNK]", MaskToken = "[MASK]",
    });

    private static Tensor<double> Rows()
    {
        var boxes = Value(Fixture.Value, "boxes").SelectMany(p => p).Select(b => b.Select(v => (double)v)).ToArray();
        double[] ids = Value(Fixture.Value, "ids").SelectMany(p => p).Select(v => (double)v).ToArray();
        return new Tensor<double>(ids.SelectMany((id, i) => boxes[i].Prepend(id)).ToArray(), new[] { 2, 6, 5 });
    }

    private static void Load(LayoutLM<double> model, JObject head)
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

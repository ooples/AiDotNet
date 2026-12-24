using AiDotNet.Data.Loaders;
using AiDotNet.Document.Options;
using AiDotNet.Document.PixelToSequence;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Document;

/// <summary>
/// Pix2Struct against Hugging Face's implementation with small random weights (tools/reference-data/pix2struct_reference.py).
/// </summary>
public sealed class Pix2StructPaperTests
{
    private static readonly Lazy<JObject> Fixture = new(() => ReadFixture("pix2struct_reference.json"));

    public Pix2StructPaperTests() => TestModuleInitializer.EnsureInitialized();

    [Fact]
    public void ScoresAndOneTrainingStep_MatchTheOfficialCode()
    {
        using var model = new Pix2Struct<double>(Architecture(), Small(), optimizer: Sgd((double)Value(Fixture.Value, "rate")));
        Load(model);
        var pages = Pages();
        AssertClose("encoded", model.EncodeDocument(pages));
        var first = model.Predict(pages);
        Assert.Equal(new[] { 2, 1, 14 }, first.Shape.ToArray());
        AssertClose("first_scores", first);

        model.Train(pages, Labels());
        AssertClose("sgd_loss_0", model.GetLastLoss());
        AssertClose("sgd_scores", model.Predict(pages));
    }

    [Fact]
    public void DefaultOptimizer_TakesTheStepsOfThePublishedRecipe()
    {
        using var model = new Pix2Struct<double>(Architecture(), Small());
        Load(model);
        for (int step = 0; step < 2; step++)
        {
            model.Train(Pages(), Labels());
            AssertClose($"adafactor_loss_{step}", model.GetLastLoss());
        }
        AssertClose("adafactor_scores", model.Predict(Pages()));
    }

    [Fact]
    public void GeneratedText_IsTheOfficialGreedyText()
    {
        using var model = new Pix2Struct<double>(Architecture(), Small());
        Load(model);
        int[] expected = Value(Value(Fixture.Value, "expected"), "written").Select(v => (int)v).ToArray();
        Assert.Equal(expected, model.GenerateTokens(FirstPage(), new[] { 5 }, maxLength: 6));
        Assert.Equal(expected.Take(2), model.GenerateTokens(FirstPage(), new[] { 5 }, maxLength: 2));
        Assert.Equal(4, model.GenerateTokens(FirstPage(), new[] { 5 }, maxLength: 4, temperature: 0.5).Count(id => id != 1));
    }

    [Fact]
    public void ReadingTokenByToken_GivesTheScoresOfReadingAtOnce()
    {
        var layer = new Pix2StructTransformerLayer<double>(3, 4, 9, 12, 18, 6, 2, 1, 2, 14, 8, 20, 1e-6, 0.0);
        var page = layer.Encode(Pages());
        double[] ids = { 0, 5, 9, 3, 13, 0, 7, 2, 2, 8 };
        double[] whole = layer.Decode(new Tensor<double>(ids, new[] { 2, 5 }), page).ToArray();
        var state = layer.StartDecoding(page);
        for (int token = 0; token < 5; token++)
        {
            double[] step = layer.Step(new Tensor<double>(new[] { ids[token], ids[5 + token] }, new[] { 2, 1 }), state).ToArray();
            for (int text = 0; text < 2; text++)
                for (int c = 0; c < 14; c++)
                    Assert.Equal(whole[(((text * 5) + token) * 14) + c], step[(text * 14) + c], 10);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnExportedGraph_GivesTheSameScoresAndText(bool folder)
    {
        string directory = Path.Combine(Path.GetTempPath(), $"pix2struct-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        try
        {
            string path = Path.Combine(directory, "model.onnx");
            File.WriteAllBytes(path, Convert.FromBase64String((string?)Value(ReadFixture("pix2struct_onnx_reference.json"), "graph") ?? ""));
            if (folder)
            {
                Assert.Throws<FileNotFoundException>(() => new Pix2Struct<float>(ArchitectureOf<float>(), directory, options: Small()));
                return;
            }
            using var model = new Pix2Struct<float>(ArchitectureOf<float>(), path, options: Small());
            float[] scores = model.Predict(Pages().Cast<float>()).ToArray();
            double[] expected = Expected("first_scores");
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], scores[i], 3);
            Assert.Equal(Value(Value(Fixture.Value, "expected"), "written").Select(v => (int)v),
                model.GenerateTokens(FirstPage().Cast<float>(), new[] { 5 }, maxLength: 6));
            Assert.Throws<NotSupportedException>(() => model.EncodeDocument(FirstPage().Cast<float>()));
            Assert.Throws<NotSupportedException>(() => model.Train(Pages().Cast<float>(), Labels().Cast<float>()));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void QuestionHeader_IsDrawnAboveThePageAndResizedLikePillow()
    {
        double[] page = Value(Fixture.Value, "pages").Take(96).Select(v => (double)v).ToArray();
        var image = new Tensor<double>(page, new[] { 1, 1, 8, 12 });
        AssertClose("bicubic_smaller", Pix2Struct<double>.ResizeBicubic(image, 3, 5), 1e-5);
        AssertClose("bicubic_larger", Pix2Struct<double>.ResizeBicubic(image, 11, 17), 1e-5);

        var options = Small();
        options.WhiteLevel = 255;
        string? asked = null;
        options.QuestionRenderer = question =>
        {
            asked = question;
            return Tensor<double>.CreateDefault(new[] { 3, 4, 24 }, 1.0);
        };
        using var model = new Pix2Struct<double>(Architecture(), options);
        var gray = Tensor<double>.CreateDefault(new[] { 1, 8, 12 }, 51.0);
        var joined = model.AddQuestionHeader(gray, "total?");
        Assert.Equal("total?", asked);
        Assert.Equal(new[] { 1, 3, 20, 24 }, joined.Shape.ToArray());   // The page is widened to the header.
        Assert.Equal(255.0, joined[0, 1, 3, 20], 9);
        Assert.Equal(51.0, joined[0, 2, 4, 0], 9);

        options.QuestionRenderer = null;
        var drawn = model.AddQuestionHeader(gray, "what is the total amount of this invoice in euros, including the taxes and the shipping costs?");
        double[] pixels = drawn.ToArray();
        Assert.Contains(0.0, pixels);
        Assert.All(pixels, v => Assert.InRange(v, 0.0, 255.0));
        Assert.Throws<ArgumentException>(() => model.AddQuestionHeader(gray, " "));
    }

    [Fact]
    public void Questions_AreAnsweredWithTheTokenizer()
    {
        var options = Small();
        options.QuestionRenderer = _ => Tensor<double>.CreateDefault(new[] { 3, 4, 12 }, 1.0);
        using var model = new Pix2Struct<double>(Architecture(), options, Tokenizer());
        Load(model);
        var ids = model.GenerateTokens(model.AddQuestionHeader(FirstPage(), "total"));
        var answer = model.AnswerQuestion(FirstPage(), "total");
        Assert.Equal(ids.Count == 0 ? "[No answer found]" : Tokenizer().Decode(ids.ToList()).Trim(), answer.Answer);
        Assert.InRange(answer.ConfidenceValue, 0.0, 1.0);
        Assert.Equal(new double[] { 5, 6, 1, 7, 1, 0 }, model.EncodeTargets(new[] { "total cash", "tax" }).ToArray());

        using var silent = new Pix2Struct<double>(Architecture(), Small());
        Assert.Throws<InvalidOperationException>(() => silent.AnswerQuestion(FirstPage(), "total"));
        Assert.Throws<InvalidOperationException>(() => silent.ParseScreenshot(FirstPage()));
    }

    [Fact]
    public void WrongInput_IsRefused()
    {
        using var model = new Pix2Struct<double>(Architecture(), Small());
        Assert.Throws<ArgumentException>(() => model.GenerateTokens(Pages()));
        Assert.Throws<ArgumentException>(() => model.GenerateTokens(FirstPage(), new[] { 14 }));
        Assert.Throws<ArgumentException>(() => model.Train(Pages(), new Tensor<double>(new double[] { 5, 14 }, new[] { 2, 1 })));
        Assert.Throws<ArgumentException>(() => model.Train(Pages(), new Tensor<double>(new[] { 2, 9 })));
        var options = Small();
        options.PretrainedModelPath = "google/pix2struct-base";
        Assert.Throws<DirectoryNotFoundException>(() => new Pix2Struct<double>(Architecture(), options));
    }

    [Fact]
    public void Defaults_AreTheLargeModelAndItsTrainingSettings()
    {
        var large = new Pix2StructOptions();
        Assert.Equal((1536, 3968, 64, 24, 18, 18), (large.HiddenDim, large.FeedForwardDim, large.KeyValueDim, large.NumHeads, large.NumEncoderLayers, large.NumDecoderLayers));
        Assert.Equal((4096, 16, 50244, 4096, 128), (large.MaxPatches, large.PatchSize, large.VocabSize, large.MaxPositions, large.MaxSequenceLength));
        Assert.Equal((0.01, 1000, 10000, 1e-5, 1e-4, 0.0), (large.LearningRate, large.WarmupSteps, large.TrainingSteps, large.WeightDecay, large.ZLoss, large.DropoutRate));
        large.Validate();
    }

    [Fact]
    public void StartingWeights_FollowTheOfficialInitializers()
    {
        // Expected standard deviations from the t5x configuration, with the query scaled as in the published PyTorch weights.
        const int hidden = 64, heads = 4, width = 16, feedForward = 96, vocabulary = 500, positions = 200;
        var layer = new Pix2StructTransformerLayer<double>(3, 4, positions, hidden, feedForward, width, heads, 1, 1, vocabulary, 32, 128, 1e-6, 0.0) { RandomSeed = 7 };
        var tables = layer.GetSubLayers().OfType<DenseLayer<double>>().Select(part => part.GetWeights()).ToList();
        double[] expected =
        {
            1 / Math.Sqrt(48), 1 / Math.Sqrt(hidden), 1 / Math.Sqrt(hidden),                              // patches, rows, columns
            1 / Math.Sqrt(hidden * width), 1 / Math.Sqrt(hidden), 1 / Math.Sqrt(hidden), 1 / Math.Sqrt(heads * width),
            1 / Math.Sqrt(hidden), 1 / Math.Sqrt(hidden), 1 / Math.Sqrt(feedForward),
            1.0,                                                                                       // word pieces
            Math.Sqrt(2.0 / (32 + heads)),                                                             // relative positions
        };
        for (int i = 0; i < expected.Length; i++)
        {
            double[] values = tables[i].ToArray();
            double deviation = Math.Sqrt(values.Average(v => v * v));
            Assert.InRange(deviation / expected[i], 1 - (4 / Math.Sqrt(values.Length)), 1 + (4 / Math.Sqrt(values.Length)));
        }
        double[] projection = tables[0].ToArray();   // Cut at two of the wider normal's deviations.
        Assert.InRange(projection.Max(Math.Abs), 0.0, 2 / (Math.Sqrt(48) * 0.87962566103423978));
    }

    [Fact(Timeout = 300000)]
    public async Task ThroughTheBuilder_LearnsSavesAndClones()
    {
        await Task.Yield();
        // The text names the dark half of the page: 5 5 for the left one, 6 7 for the right one.
        const int count = 32;
        var random = new Random(4);
        double[] pixels = new double[count * 3 * 8 * 8], texts = new double[count * 3];
        for (int page = 0; page < count; page++)
        {
            bool left = page % 2 == 0;
            for (int i = 0; i < 192; i++) pixels[(page * 192) + i] = (i % 8 < 4 == left ? 0.1 : 0.9) + (0.1 * random.NextDouble());
            (left ? new double[] { 5, 5, 1 } : new double[] { 6, 7, 1 }).CopyTo(texts, page * 3);
        }
        var x = new Tensor<double>(pixels, new[] { count, 3, 8, 8 });
        var y = new Tensor<double>(texts, new[] { count, 3 });
        var options = Small();
        options.MaxPatches = 4;
        var model = new Pix2Struct<double>(Architecture(), options);
        await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.01, MaxIterations = 40, Seed = 5, UseEarlyStopping = false }))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();

        for (int page = 0; page < 4; page++)
        {
            var one = new Tensor<double>(pixels.Skip(page * 192).Take(192).ToArray(), new[] { 3, 8, 8 });
            Assert.Equal(page % 2 == 0 ? new[] { 5, 5 } : new[] { 6, 7 }, model.GenerateTokens(one));
        }
        double[] own = model.Predict(x).ToArray();
        using var clone = Assert.IsType<Pix2Struct<double>>(model.Clone());
        Assert.Equal(own, clone.Predict(x).ToArray());
        using var loaded = new Pix2Struct<double>(Architecture(), options);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(own, loaded.Predict(x).ToArray());
    }

    private static Pix2StructOptions Small() => Shrink(new Pix2StructOptions());

    internal static TOptions Shrink<TOptions>(TOptions options) where TOptions : Pix2StructFamilyOptions
    {
        options.PatchSize = 4;
        options.MaxPatches = 6;
        options.MaxPositions = 9;
        options.MaxSequenceLength = 8;
        options.VocabSize = 14;
        options.HiddenDim = 12;
        options.FeedForwardDim = 18;
        options.KeyValueDim = 6;
        options.NumHeads = 2;
        options.NumEncoderLayers = 2;
        options.NumDecoderLayers = 2;
        options.RelativeAttentionBuckets = 8;
        options.RelativeAttentionMaxDistance = 20;
        options.LearningRate = (double)Value(Fixture.Value, "peak");
        options.WarmupSteps = 0;
        options.TrainingSteps = (int)Value(Fixture.Value, "steps");
        options.WeightDecay = (double)Value(Fixture.Value, "decay");
        options.ZLoss = (double)Value(Fixture.Value, "z_loss");
        return options;
    }

    internal static NeuralNetworkArchitecture<double> Architecture() => ArchitectureOf<double>();

    private static NeuralNetworkArchitecture<TNumber> ArchitectureOf<TNumber>() => new(InputType.ThreeDimensional,
        NeuralNetworkTaskType.SequenceToSequence, inputHeight: 8, inputWidth: 12, inputDepth: 3, outputSize: 14);

    private static GradientDescentOptimizer<double, Tensor<double>, Tensor<double>> Sgd(double rate) => new(null,
        new GradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = rate,
            EnableGradientClipping = false,
            UseAdaptiveLearningRate = false,
        });

    // Ids as in T5's vocabularies: <pad> 0, </s> 1, <unk> 2.
    internal static ITokenizer Tokenizer() => new WordPieceTokenizer(new AiDotNet.Tokenization.Vocabulary.Vocabulary(new Dictionary<string, int>
    {
        ["<pad>"] = 0, ["</s>"] = 1, ["<unk>"] = 2, ["|"] = 3, ["a"] = 4, ["total"] = 5, ["cash"] = 6, ["tax"] = 7, ["b"] = 8, ["c"] = 9,
        ["d"] = 10, ["e"] = 11, ["f"] = 12, ["g"] = 13,
    }, "<unk>"), new SpecialTokens { PadToken = "<pad>", EosToken = "</s>", UnkToken = "<unk>", SepToken = "</s>", ClsToken = "<pad>" });

    private static Tensor<double> Pages() => new(Value(Fixture.Value, "pages").Select(v => (double)v).ToArray(), new[] { 2, 3, 8, 12 });

    internal static Tensor<double> FirstPage() => new(Pages().ToArray().Take(288).ToArray(), new[] { 3, 8, 12 });

    private static Tensor<double> Labels() => new(Value(Fixture.Value, "labels").SelectMany(row => row).Select(v => (double)v).ToArray(), new[] { 2, 4 });

    internal static void Load(Pix2StructModelBase<double> model) => model.LoadTorchWeights(TorchTensorSource.From(
        ((JObject)Value(Fixture.Value, "weights")).Properties().ToDictionary(entry => entry.Name, entry => new Tensor<float>(
            Value(entry.Value, "values").Select(v => (float)v).ToArray(), Value(entry.Value, "shape").Select(d => (int)d).ToArray()))));

    private static double[] Expected(string key) => Value(Value(Fixture.Value, "expected"), key).Select(v => (double)v).ToArray();

    private static void AssertClose(string key, Tensor<double> actual, double tolerance = 1e-7)
    {
        double[] expected = Expected(key), values = actual.ToArray();
        Assert.Equal(expected.Length, values.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - values[i]) < tolerance * Math.Max(1, Math.Abs(expected[i])), $"{key} {i}: {expected[i]} vs {values[i]}");
    }

    private static void AssertClose(string key, double actual)
    {
        double expected = (double)Value(Value(Fixture.Value, "expected"), key);
        Assert.True(Math.Abs(expected - actual) < 1e-7 * Math.Max(1, Math.Abs(expected)), $"{key}: {expected} vs {actual}");
    }

    private static JObject ReadFixture(string file) => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "UnitTests", "Document", "ReferenceData", file)));

    private static JToken Value(JToken parent, string name) => parent[name] ?? throw new InvalidDataException($"The fixture has no '{name}'.");
}

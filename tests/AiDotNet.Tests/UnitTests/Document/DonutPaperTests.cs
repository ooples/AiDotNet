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
/// Donut against Hugging Face's implementation with small random weights (tools/reference-data/donut_reference.py).
/// </summary>
public sealed class DonutPaperTests
{
    private const int Height = 16, Width = 12;

    internal static readonly Lazy<JObject> Fixture = new(() => ReadFixture("donut_reference.json"));

    public DonutPaperTests() => TestModuleInitializer.EnsureInitialized();

    [Fact]
    public void ScoresAndOneTrainingStep_MatchTheOfficialCode()
    {
        using var model = new Donut<double>(Architecture(), Small(), optimizer: new GradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new GradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = Number("rate"),
                EnableGradientClipping = false,
                UseAdaptiveLearningRate = false,
            }));
        Load(model, tied: true);
        AssertClose("encoded", model.EncodeDocument(Pages()));
        var first = model.Predict(Pages());
        Assert.Equal(new[] { 2, 1, 14 }, first.Shape.ToArray());
        AssertClose("first_scores", first);

        model.Train(Pages(), Texts());
        AssertClose("sgd_loss_0", model.GetLastLoss());
        AssertClose("sgd_scores", model.Predict(Pages()));
    }

    [Fact]
    public void DefaultOptimizer_TakesTheStepsOfTheAuthorsSettings()
    {
        var options = Small();
        options.LearningRate = Number("peak");
        options.WarmupSteps = (int)Number("warmup");
        options.TrainingSteps = (int)Number("steps");
        using var model = new Donut<double>(Architecture(), options);
        Load(model, tied: true);
        for (int step = 0; step < 3; step++)
        {
            model.Train(Pages(), Texts());
            AssertClose($"donut_loss_{step}", model.GetLastLoss());
        }
        AssertClose("donut_scores", model.Predict(Pages()));
    }

    [Fact]
    public void GeneratedText_IsTheOfficialGreedyText()
    {
        using var model = new Donut<double>(Architecture(), Small());
        Load(model, tied: true);
        int[] expected = Expected("written").Select(v => (int)v).ToArray();
        Assert.Equal(expected, model.GenerateTokens(FirstPage(), new[] { 0, 5 }));   // Stops where the position table ends.
        Assert.Equal(expected.Take(2), model.GenerateTokens(FirstPage(), new[] { 0, 5 }, maxLength: 2));
    }

    [Fact]
    public void ReadingTokenByToken_GivesTheScoresOfReadingAtOnce()
    {
        var layer = new DonutTransformerLayer<double>(3, 2, 4, new[] { 2, 2 }, new[] { 1, 2 }, 2, 2.0, 0.0, 12, 18, 2, 2, 14, 10, 0, 1, false, 1e-5, 0.0);
        var page = layer.Encode(Pages());
        double[] ids = { 0, 5, 9, 3, 13, 0, 7, 2, 1, 8 };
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

    [Fact]
    public void AnExportedGraph_GivesTheSameScoresAndText()
    {
        string directory = Path.Combine(Path.GetTempPath(), $"donut-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        try
        {
            Assert.Throws<FileNotFoundException>(() => new Donut<float>(ArchitectureOf<float>(), directory, options: Small()));
            string path = Path.Combine(directory, "model.onnx");
            File.WriteAllBytes(path, Convert.FromBase64String((string?)Value(ReadFixture("donut_onnx_reference.json"), "graph") ?? ""));
            using var model = new Donut<float>(ArchitectureOf<float>(), path, options: Small());
            float[] scores = model.Predict(Pages().Cast<float>()).ToArray();
            double[] expected = Expected("first_scores");
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], scores[i], 3);
            Assert.Equal(Expected("written").Select(v => (int)v), model.GenerateTokens(FirstPage().Cast<float>(), new[] { 0, 5 }));
            Assert.Throws<NotSupportedException>(() => model.EncodeDocument(FirstPage().Cast<float>()));
            Assert.Throws<NotSupportedException>(() => model.Train(Pages().Cast<float>(), Texts().Cast<float>()));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void Pages_AreScaledLikeTheOfficialCodeAndSetOnBlack()
    {
        double[] page = Value(Fixture.Value, "wide").Select(v => (double)v).ToArray();
        var wide = DonutModelBase<double>.ScaleInto(new Tensor<double>(page, new[] { 1, 1, 9, 20 }), Height, Width);
        var tall = DonutModelBase<double>.ScaleInto(new Tensor<double>(page, new[] { 1, 1, 20, 9 }), Height, Width);
        AssertClose("wide_scaled", wide, 1e-5);   // Pillow keeps float32 in between.
        AssertClose("tall_scaled", tall, 1e-5);

        using var model = new Donut<double>(Architecture(), Small());
        var white = model.PreprocessForInspection(Tensor<double>.CreateDefault(new[] { 1, 8, 12 }, 1.0));   // Half as high as the model's page.
        Assert.Equal(new[] { 1, 3, Height, Width }, white.Shape.ToArray());
        double black = -0.485 / 0.229, paper = (1 - 0.485) / 0.229;
        Assert.Equal(black, white[0, 0, 3, 5], 9);
        Assert.Equal(paper, white[0, 0, 4, 5], 9);
        Assert.Equal(paper, white[0, 0, 11, 5], 9);
        Assert.Equal(black, white[0, 0, 12, 5], 9);

        var turning = Small();
        turning.AlignLongAxis = true;
        using var turned = new Donut<double>(Architecture(), turning);
        double[] pixels = new double[16 * 12];
        pixels[0] = 1;   // The top left corner of a wide page ends up at the top right.
        var upright = turned.PreprocessForInspection(new Tensor<double>(pixels, new[] { 1, 12, 16 }));
        Assert.Equal(paper, upright[0, 0, 0, Width - 1], 9);
        Assert.Equal(1, upright.ToArray().Take(Height * Width).Count(v => v > 0));
    }

    [Fact]
    public void Json_IsWrittenAndReadLikeTheOfficialCode()
    {
        using var model = new Donut<double>(Architecture(), Small(), Tokenizer());
        string[] documents = Strings(Fixture.Value, "documents"), expected = Strings(Value(Fixture.Value, "expected"), "markup");
        Assert.Equal(expected, documents.Select(document => model.JsonToText(document)));
        Assert.Equal(Strings(Value(Fixture.Value, "expected"), "markup_in_order"), documents.Select(document => model.JsonToText(document, sortKeys: false)));
        Assert.Equal(Strings(Value(Fixture.Value, "expected"), "json"), Strings(Fixture.Value, "markups").Concat(expected).Select(model.TextToJson));
        Assert.Equal(new[] { "</s_a>", "</s_b>", "<s_a>", "<s_b>" }, Donut<double>.FieldTokens(new[] { "{\"b\":[{\"a\":1}]}", "{\"a\":2}" }));
    }

    [Fact]
    public void PromptsAndFields_UseTheTokenizer()
    {
        var options = Small();
        options.AdditionalTokens = new[] { "<s_new>", "</s_new>" };
        using var model = new Donut<double>(Architecture(), options, Tokenizer());
        // The prompt <s_new> is read but not scored: id 14 is stored as -15.
        Assert.Equal(new double[] { -15, 5, 6, 2, -1, 14, 7, 15 }, new[]
        {
            model.EncodeTargets(new[] { "total cash" }, new[] { "<s_new>" }), model.EncodeTargets(new[] { "<s_new>tax</s_new>" }),
        }.SelectMany(ids => ids.ToArray().Take(4)));
        Assert.Equal(10, model.EncodeTargets(new[] { string.Join(" ", Enumerable.Repeat("total", 40)) }).Shape[1]);
        Assert.Equal(new[] { 2, 1, 16 }, model.Predict(Pages()).Shape.ToArray());

        string json = model.ParseDocument(FirstPage(), "new");
        Assert.Equal(JTokenType.Object, JToken.Parse(json).Type);
        Assert.Throws<InvalidOperationException>(() => model.ParseDocument(FirstPage(), "unknown"));
        Assert.Throws<InvalidOperationException>(() => model.RecognizeText(FirstPage()));   // The tokenizer has no <s_synthdog>.
        Assert.Throws<ArgumentException>(() => model.RecognizeTextInRegion(FirstPage(), new Vector<double>(new[] { 0.5, 0, 0.2, 1 })));

        options.ReadingPrompt = "<s_new>";
        options.QuestionPrompt = "<s_new>{0}</s_new>";
        var read = model.RecognizeText(FirstPage());
        Assert.DoesNotContain("<s_", read.FullText);
        Assert.Equal(read.FullText, model.RecognizeTextInRegion(FirstPage(), new Vector<double>(new double[] { 0, 0, 1, 1 })).FullText);
        var answer = model.AnswerQuestion(FirstPage(), "total");
        Assert.DoesNotContain("<s_", answer.Answer);
        Assert.InRange(answer.ConfidenceValue, 0.0, 1.0);

        using var silent = new Donut<double>(Architecture(), Small());
        Assert.Throws<InvalidOperationException>(() => silent.AnswerQuestion(FirstPage(), "total"));
    }

    [Fact]
    public void AddedTokensAndAnotherTextLength_KeepTheCheckpointsWeights()
    {
        var options = Small();
        options.AdditionalTokens = new[] { "<s_new>" };
        options.MaxSequenceLength = 7;   // The checkpoint reads 10; the first rows stay as they are.
        using var model = new Donut<double>(Architecture(), options);
        Load(model, tied: true);
        double[] scores = model.Predict(Pages()).ToArray(), expected = Expected("first_scores");
        for (int page = 0; page < 2; page++)
            for (int c = 0; c < 14; c++) Assert.Equal(expected[(page * 14) + c], scores[(page * 15) + c], 7);

        using var tied = new Donut<double>(Architecture(), Small());
        var error = Assert.Throws<InvalidDataException>(() => Load(tied, tied: false));
        Assert.Contains("TieWordEmbeddings", error.Message);
    }

    [Fact]
    public void WrongInput_IsRefused()
    {
        using var model = new Donut<double>(Architecture(), Small());
        Assert.Throws<ArgumentException>(() => model.GenerateTokens(Pages()));
        Assert.Throws<ArgumentException>(() => model.GenerateTokens(FirstPage(), new[] { 14 }));
        Assert.Throws<ArgumentException>(() => model.GenerateTokens(FirstPage(), Enumerable.Repeat(5, 10).ToArray()));
        Assert.Throws<ArgumentException>(() => model.Train(Pages(), new Tensor<double>(new double[] { 0, 5, 0, 14 }, new[] { 2, 2 })));
        Assert.Throws<ArgumentException>(() => model.Train(Pages(), new Tensor<double>(new[] { 2, 1 })));
        var options = Small();
        options.PretrainedModelPath = "naver-clova-ix/donut-base";
        Assert.Throws<DirectoryNotFoundException>(() => new Donut<double>(Architecture(), options));
        options = Small();
        options.EncoderHeads = new[] { 1, 3 };
        Assert.Throws<ArgumentException>(() => new Donut<double>(Architecture(), options));
    }

    [Fact]
    public void Defaults_AreTheBaseModelAndTheAuthorsSettings()
    {
        var o = new DonutOptions();
        Assert.Equal((2560, 1920, 4, 128, 10), (o.ImageHeight, o.ImageWidth, o.PatchSize, o.EmbedDim, o.WindowSize));
        Assert.Equal(new[] { 2, 2, 14, 2 }, o.EncoderDepths);
        Assert.Equal(new[] { 4, 8, 16, 32 }, o.EncoderHeads);
        Assert.Equal((1024, 4096, 16, 4, 57525, 1536, true), (o.HiddenDim, o.FeedForwardDim, o.NumHeads, o.NumDecoderLayers, o.VocabSize, o.MaxSequenceLength, o.TieWordEmbeddings));
        Assert.Equal((3e-5, 300, 3000, 1.0), (o.LearningRate, o.WarmupSteps, o.TrainingSteps, o.MaxGradNorm));
        o.Validate();
    }

    [Fact]
    public void StartingWeights_FollowTheOfficialInitializers()
    {
        const int hidden = 64, vocabulary = 500, pad = 1;
        var layer = new DonutTransformerLayer<double>(3, 2, 16, new[] { 1, 1 }, new[] { 1, 2 }, 2, 4.0, 0.0, hidden, 128, 4, 1, vocabulary, 100, 0, pad, false, 1e-5, 0.0) { RandomSeed = 7 };
        var tables = layer.GetSubLayers().OfType<DenseLayer<double>>().Select(part => part.GetWeights()).ToList();
        int large = 0;
        foreach (var table in tables)
        {
            double[] values = table.ToArray();
            if (values.Length < 1000 || values.All(v => v == 0)) continue;   // Relative position tables start at zero.
            large++;
            double deviation = Math.Sqrt(values.Average(v => v * v)) / 0.02;
            Assert.InRange(deviation, 1 - (4 / Math.Sqrt(values.Length)), 1 + (4 / Math.Sqrt(values.Length)));
        }
        Assert.True(large >= 10, $"{large} tables");
        var words = tables.First(table => table.Shape[0] == vocabulary);
        Assert.All(Enumerable.Range(0, hidden), i => Assert.Equal(0.0, words[pad, i]));
    }

    [Fact(Timeout = 300000)]
    public async Task ThroughTheBuilder_LearnsSavesAndClones()
    {
        await Task.Yield();
        // The text names the dark half of the page: 5 5 for the left one, 6 7 for the right one.
        const int count = 32, size = 3 * Height * Width;
        var random = new Random(4);
        double[] pixels = new double[count * size], texts = new double[count * 4];
        for (int page = 0; page < count; page++)
        {
            bool left = page % 2 == 0;
            for (int i = 0; i < size; i++) pixels[(page * size) + i] = (i % Width < Width / 2 == left ? 0.1 : 0.9) + (0.1 * random.NextDouble());
            (left ? new double[] { -1, 5, 5, 2 } : new double[] { -1, 6, 7, 2 }).CopyTo(texts, page * 4);
        }
        var x = new Tensor<double>(pixels, new[] { count, 3, Height, Width });
        var y = new Tensor<double>(texts, new[] { count, 4 });
        var options = Small();
        var model = new Donut<double>(Architecture(), options);
        await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.01, MaxIterations = 60, Seed = 5, UseEarlyStopping = false }))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();

        for (int page = 0; page < 4; page++)
        {
            var one = new Tensor<double>(pixels.Skip(page * size).Take(size).ToArray(), new[] { 3, Height, Width });
            Assert.Equal(page % 2 == 0 ? new[] { 5, 5 } : new[] { 6, 7 }, model.GenerateTokens(one));
        }
        double[] own = model.Predict(x).ToArray();
        using var clone = Assert.IsType<Donut<double>>(model.Clone());
        Assert.Equal(own, clone.Predict(x).ToArray());
        using var loaded = new Donut<double>(Architecture(), options);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(own, loaded.Predict(x).ToArray());
    }

    private static DonutOptions Small()
    {
        var options = Shrink(new DonutOptions());
        options.WarmupSteps = 0;
        return options;
    }

    internal static TOptions Shrink<TOptions>(TOptions options) where TOptions : DonutFamilyOptions
    {
        options.ImageHeight = Height;
        options.ImageWidth = Width;
        options.PatchSize = 2;
        options.EmbedDim = 4;
        options.EncoderDepths = new[] { 2, 2 };
        options.EncoderHeads = new[] { 1, 2 };
        options.WindowSize = 2;
        options.MlpRatio = 2;
        options.HiddenDim = 12;
        options.FeedForwardDim = 18;
        options.NumHeads = 2;
        options.NumDecoderLayers = 2;
        options.VocabSize = 14;
        options.MaxSequenceLength = 10;
        options.DropoutRate = 0;
        options.DropPathRate = 0;
        options.MaxGradNorm = 0;
        options.RandomPadding = false;
        return options;
    }

    internal static NeuralNetworkArchitecture<double> Architecture() => ArchitectureOf<double>();

    private static NeuralNetworkArchitecture<TNumber> ArchitectureOf<TNumber>() => new(InputType.ThreeDimensional,
        NeuralNetworkTaskType.SequenceToSequence, inputHeight: Height, inputWidth: Width, inputDepth: 3, outputSize: 14);

    // Ids as in BART's vocabularies: <s> 0, <pad> 1, </s> 2, <unk> 3. A new one each time, since models add tokens to it.
    internal static ITokenizer Tokenizer() => new WordPieceTokenizer(new AiDotNet.Tokenization.Vocabulary.Vocabulary(new Dictionary<string, int>
    {
        ["<s>"] = 0, ["<pad>"] = 1, ["</s>"] = 2, ["<unk>"] = 3, ["a"] = 4, ["total"] = 5, ["cash"] = 6, ["tax"] = 7, ["<paid/>"] = 8, ["c"] = 9,
        ["d"] = 10, ["e"] = 11, ["f"] = 12, ["g"] = 13,
    }, "<unk>"), new SpecialTokens { PadToken = "<pad>", EosToken = "</s>", UnkToken = "<unk>", SepToken = "</s>", ClsToken = "<s>" });

    internal static Tensor<double> Pages() => new(Value(Fixture.Value, "pages").Select(v => (double)v).ToArray(), new[] { 2, 3, Height, Width });

    internal static Tensor<double> FirstPage() => new(Pages().ToArray().Take(3 * Height * Width).ToArray(), new[] { 3, Height, Width });

    internal static Tensor<double> Texts() => new(Value(Fixture.Value, "texts").SelectMany(row => row).Select(v => (double)v).ToArray(), new[] { 2, 5 });

    internal static void Load(DonutModelBase<double> model, bool tied) => model.LoadTorchWeights(TorchTensorSource.From(
        ((JObject)Value(Fixture.Value, "weights")).Properties().Where(entry => !tied || entry.Name != "decoder.lm_head.weight").ToDictionary(entry => entry.Name,
            entry => new Tensor<float>(Value(entry.Value, "values").Select(v => (float)v).ToArray(), Value(entry.Value, "shape").Select(d => (int)d).ToArray()))));

    internal static double Number(string key) => (double)Value(Fixture.Value, key);

    internal static double[] Expected(string key) => Value(Value(Fixture.Value, "expected"), key).Select(v => (double)v).ToArray();

    internal static string[] Strings(JToken parent, string key) => Value(parent, key).Select(v => (string?)v ?? "").ToArray();

    internal static void AssertClose(string key, Tensor<double> actual, double tolerance = 1e-7)
    {
        double[] expected = Expected(key), values = actual.ToArray();
        Assert.Equal(expected.Length, values.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - values[i]) < tolerance * Math.Max(1, Math.Abs(expected[i])), $"{key} {i}: {expected[i]} vs {values[i]}");
    }

    internal static void AssertClose(string key, double actual)
    {
        double expected = (double)Value(Value(Fixture.Value, "expected"), key);
        Assert.True(Math.Abs(expected - actual) < 1e-7 * Math.Max(1, Math.Abs(expected)), $"{key}: {expected} vs {actual}");
    }

    private static JObject ReadFixture(string file)
    {
        // Dates in the texts stay texts.
        using var reader = new Newtonsoft.Json.JsonTextReader(new StringReader(File.ReadAllText(Path.Combine(
            AppContext.BaseDirectory, "UnitTests", "Document", "ReferenceData", file)))) { DateParseHandling = Newtonsoft.Json.DateParseHandling.None };
        return JObject.Load(reader);
    }

    internal static JToken Value(JToken parent, string name) => parent[name] ?? throw new InvalidDataException($"The fixture has no '{name}'.");
}

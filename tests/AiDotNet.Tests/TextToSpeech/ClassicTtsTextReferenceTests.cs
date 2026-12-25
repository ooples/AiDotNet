using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.Classic;
using AiDotNet.TextToSpeech.EndToEnd;
using AiDotNet.TextToSpeech.FlowDiffusion;
using AiDotNet.TextToSpeech.FrontEnd;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>The classic models' text front ends against their official text code
/// (<c>tools/reference-data/classic_tts_text_reference.py</c>).</summary>
public sealed class ClassicTtsTextReferenceTests
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(
        Path.Combine(AppContext.BaseDirectory, "TextToSpeech", "ReferenceData", "classic_tts_text_reference.json"))));

    private static string[] Texts(string name) => Fixture.Value[name]?.ToObject<string[]>() ?? throw new InvalidDataException(name);
    private static int[][] Ids(string name) => Fixture.Value[name]?.ToObject<int[][]>() ?? throw new InvalidDataException(name);

    // The script's fake_phonemizer: it keeps enough of its input to show what the model hands to a phonemizer.
    private static string Phonemes(string text) => text.Replace("a", "\u0250").Replace("e", "\u025B").Replace("o", "o\u028A")
        .Replace("r", "\u0279").Replace(" t", " \u02C8t").Replace("-", "").Trim();

    private static TextTable Table(string[] symbols, bool blank = false) => new("Test", symbols, symbols.Length + (blank ? 1 : 0), 10_000, blank);

    private static List<int> Read(string model, string text) => model switch
    {
        "Tacotron" or "TransformerTTS" => ModelText.Tacotron(Table(TextSymbolTables.Tacotron), text, TextCleaner.English, false, end: true),
        "TacotronBasic" => ModelText.Tacotron(Table(TextSymbolTables.Tacotron), text, TextCleaner.Basic, false, end: true),
        "TacotronTransliteration" => ModelText.Tacotron(Table(TextSymbolTables.Tacotron), text, TextCleaner.Transliteration, false, end: true),
        "DeepVoice3" => ModelText.Tacotron(Table(TextSymbolTables.Tacotron), text, TextCleaner.English, false, end: true, endMark: true),
        "Tacotron2" => ModelText.Tacotron(Table(TextSymbolTables.Tacotron2), text, TextCleaner.English, false),
        "GlowTTS" => ModelText.Tacotron(Table(TextSymbolTables.Tacotron2), text, TextCleaner.English, true),
        "GlowTTSBlank" or "GradTTS" or "CoMoSpeech" => ModelText.Tacotron(Table(TextSymbolTables.Tacotron2, blank: true), text, TextCleaner.English, true),
        "SpeedySpeech" => ModelText.SpeedySpeech(Table(TextSymbolTables.SpeedySpeech), text),
        "VITS" => SymbolTextEncoder.Intersperse(ModelText.Vits(Table(TextSymbolTables.Vits), text, Phonemes), 0),
        "VITS2" => ModelText.Vits(Table(TextSymbolTables.Vits), text, Phonemes),
        "MatchaTTS" or "MatchaTTSBrackets" => SymbolTextEncoder.Intersperse(ModelText.Vits(Table(TextSymbolTables.Vits), text, Phonemes, removeBrackets: true), 0),
        "ForwardTacotron" => ModelText.ForwardTacotron(Table(TextSymbolTables.ForwardTacotron), text, Phonemes),
        "F5TTS" => ModelText.Pinyin(Table(PinyinCharacters.Symbols), text),
        _ => throw new ArgumentOutOfRangeException(nameof(model), model, null),
    };

    [Theory]
    [InlineData("Tacotron", "English")]
    [InlineData("TacotronBasic", "English")]
    [InlineData("TacotronTransliteration", "English")]
    [InlineData("DeepVoice3", "English")]
    [InlineData("TransformerTTS", "English")]
    [InlineData("Tacotron2", "English")]
    [InlineData("GlowTTS", "English")]
    [InlineData("GlowTTSBlank", "English")]
    [InlineData("GradTTS", "English")]
    [InlineData("CoMoSpeech", "English")]
    [InlineData("SpeedySpeech", "English")]
    [InlineData("VITS", "Phoneme")]
    [InlineData("VITS2", "Phoneme")]
    [InlineData("MatchaTTS", "Phoneme")]
    [InlineData("MatchaTTSBrackets", "Brackets")]
    [InlineData("ForwardTacotron", "English")]
    [InlineData("F5TTS", "Chinese")]
    public void TokenIds_MatchTheOfficialCode(string model, string texts)
    {
        var text = Texts(texts);
        var expected = Ids(model);
        Assert.Equal(text.Length, expected.Length);
        for (int i = 0; i < text.Length; i++)
        {
            if (WritesInAscii(model) && text[i].Any(c => c >= 128)) AssertAsciiStepIsRefused(() => Read(model, text[i]));
            else Assert.Equal(expected[i], Read(model, text[i]).ToArray());
        }
    }

    // The other models read text in any script.
    private static bool WritesInAscii(string model) => model is not ("TacotronBasic" or "SpeedySpeech" or "F5TTS");

    private static void AssertAsciiStepIsRefused(Func<object> read)
    {
        var error = Assert.Throws<NotSupportedException>(read);
        Assert.Contains("is not available in this version", error.Message);
        Assert.Contains("ASCII", error.Message);
    }

    [Fact]
    public void UnknownCharacters_CannotBecomeBlankOrEndOnlySequences()
    {
        var glow = Table(TextSymbolTables.Tacotron2, blank: true);
        var deepVoice = Table(TextSymbolTables.Tacotron);
        Assert.Empty(ModelText.Tacotron(glow, "\u2603", TextCleaner.None, dictionary: false));
        Assert.Empty(ModelText.Tacotron(deepVoice, "\u2603", TextCleaner.None, dictionary: false, end: true, endMark: true));
        Assert.Empty(SymbolTextEncoder.Intersperse(Array.Empty<int>(), 0));
        Assert.Equal(new[] { 0, 7, 0 }, SymbolTextEncoder.Intersperse(new[] { 7 }, 0));
    }

    [Fact]
    public void PortaSpeech_UsesLegacySpaceForUnmatchedVocabulariesAndSilenceForKnownPhones()
    {
        var symbols = TextSymbolTables.NatSpeech;
        Assert.Equal(new[] { 1, 1, 1 }, PortaSpeech<double>.InferWordLengths(
            new[] { 10, 32, 20 }, symbols, 256, LayerInputDomain.Indices(256)));
        Assert.Equal(new[] { 2, 1, 1, 1 }, PortaSpeech<double>.InferWordLengths(
            new[] { 6, 7, 5, 5, 8 }, symbols, 16, LayerInputDomain.Indices(5, 21)));
        Assert.Equal(new[] { 2, 1, 1 }, PortaSpeech<double>.InferWordLengths(
            new[] { 1, 2, 0, 1 }, new[] { "<EOS>", "AA", "B" }, 3, LayerInputDomain.Indices(3)));
    }

    [Fact]
    public void PinyinSymbols_MatchTheOfficialCode()
    {
        var expected = Fixture.Value["PinyinSymbols"]?.ToObject<string[][]>() ?? throw new InvalidDataException("PinyinSymbols");
        var text = Texts("Chinese");
        for (int i = 0; i < text.Length; i++) Assert.Equal(expected[i], PinyinCharacters.Convert(text[i]));
    }

    [Fact]
    public void OfficialTables_HaveTheOfficialSizes()
    {
        Assert.Equal(149, TextSymbolTables.Tacotron.Length);
        Assert.Equal(148, TextSymbolTables.Tacotron2.Length);
        Assert.Equal(78, TextSymbolTables.SpeedySpeech.Length);
        Assert.Equal(178, TextSymbolTables.Vits.Length);
        Assert.Equal(135, TextSymbolTables.ForwardTacotron.Length);
        Assert.Equal(159, TextSymbolTables.Piper.Length);
        Assert.Equal(2545, PinyinCharacters.Symbols.Length);
        Assert.Equal(TextSymbolTables.Tacotron.Length, new TacotronOptions().VocabSize);
        Assert.Equal(TextSymbolTables.Tacotron.Length, new DeepVoice3Options().VocabSize);
        Assert.Equal(TextSymbolTables.Tacotron.Length, new TransformerTTSOptions().VocabSize);
        Assert.Equal(TextSymbolTables.Tacotron2.Length, new Tacotron2Options().VocabSize);
        Assert.Equal(TextSymbolTables.Tacotron2.Length, new GlowTTSOptions().VocabSize);
        Assert.Equal(TextSymbolTables.Tacotron2.Length + 1, new GradTTSOptions().VocabSize);
        Assert.Equal(TextSymbolTables.Tacotron2.Length + 1, new CoMoSpeechOptions().VocabSize);
        Assert.Equal(TextSymbolTables.SpeedySpeech.Length, new SpeedySpeechOptions().VocabSize);
        Assert.Equal(TextSymbolTables.NatSpeech.Length, new PortaSpeechOptions().VocabSize);
        Assert.Equal(TextSymbolTables.NatSpeech.Length, new ProDiffOptions().VocabSize);
        Assert.Equal(TextSymbolTables.ForwardTacotron.Length, new ForwardTacotronOptions().VocabSize);
        Assert.Equal(TextSymbolTables.Vits.Length, new VITSOptions().VocabSize);
        Assert.Equal(TextSymbolTables.Vits.Length, new VITS2Options().VocabSize);
        Assert.Equal(TextSymbolTables.Vits.Length, new MatchaTTSOptions().VocabSize);
        Assert.Equal(PinyinCharacters.Symbols.Length, new F5TTSOptions().VocabSize);
        Assert.Equal(PinyinCharacters.Symbols.Length, new E2TTSOptions().VocabSize);
    }

    [Fact]
    public void Piper_DecomposesThePhonemes()
    {
        // piper-phonemize's map: "h" 20, "a" 14, combining tilde 141.
        var ids = ModelText.Piper(new TextTable("Test", TextSymbolTables.Piper, 256, 100), "x", _ => "h\u00E3");
        Assert.Equal(new[] { 20, 14, 141 }, ids.ToArray());
    }

    private static NeuralNetworkArchitecture<double> Architecture() => new(InputType.OneDimensional,
        NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: 8);

    private static MatchaTTS<double> Matcha(MatchaTTSOptions options)
    {
        options.HiddenDim = 16; options.NumHeads = 2; options.NumEncoderLayers = 1;
        return new MatchaTTS<double>(Architecture(), options);
    }

    private static PortaSpeech<double> CreatePortaSpeech(string[]? symbols, int vocabSize) => new(Architecture(), new PortaSpeechOptions
    {
        TextSymbols = symbols, VocabSize = vocabSize, HiddenDim = 8, EncoderDim = 8, NumHeads = 2, NumEncoderLayers = 1, NumWordEncoderLayers = 1,
        FilterChannels = 8, DurationPredictorDropout = 0, GeneratorChannels = 8, ProsodyDim = 2, GeneratorEncoderLayers = 1, GeneratorDecoderLayers = 1,
        PriorFlowSteps = 2, PriorFlowLayers = 1, PriorFlowChannels = 4, PostNetChannels = 8, PostNetLayers = 1, NumFlowLayers = 2,
        PostNetShareGroupSize = 1, MelChannels = 8,
    });

    [Fact]
    public void PortaSpeech_SavedThroughTheBuilder_KeepsTheWordsOfItsCharacterCodes()
    {
        using var trained = CreatePortaSpeech(null, 256);
        var result = ((AiModelBuilder<double, Tensor<double>, Tensor<double>>)new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(trained)).BuildForInference();
        using var created = CreatePortaSpeech(null, 256);
        string path = Path.Combine(Path.GetTempPath(), $"aidn-{Guid.NewGuid():N}.bin");
        AiDotNet.Models.Results.AiModelResult<double, Tensor<double>, Tensor<double>> loaded;
        try
        {
            result.SaveModel(path);
            loaded = AiDotNet.Models.Results.AiModelResult<double, Tensor<double>, Tensor<double>>.LoadModel(path, _ => created);
        }
        finally { File.Delete(path); }

        // 256 character codes have no symbol table: the space alone ends a word, as when the model was trained.
        var codes = new Tensor<double>("ab c.d".Select(c => (double)c).ToArray(), new[] { 6 });
        var expected = trained.Predict(codes);
        Assert.Equal(8, expected.Shape[1]);
        Assert.Equal(expected.ToArray(), loaded.Predict(codes).ToArray());
    }

    [Fact]
    public void YourTTS_GivesItsPhonemizerTheAccents()
    {
        string? seen = null;
        using var model = new YourTTS<double>(Architecture(), new YourTTSOptions
        {
            TextPhonemizer = text => { seen = text; return "a"; }, TextSymbols = new[] { "_", "a" }, VocabSize = 2, HiddenDim = 16, InterChannels = 8,
            FilterChannels = 32, NumHeads = 2, NumEncoderLayers = 1, PosteriorLayers = 1, FlowLayers = 1, NumFlowSteps = 2, DurationPredictorFlows = 2,
            UpsampleRates = [4, 4], UpsampleKernelSizes = [8, 8], UpsampleInitialChannels = 16, ResblockKernelSizes = [3], ResblockDilationSizes = [[1, 3]],
            DiscriminatorPeriods = [2], DiscriminatorWidthDivisor = 32, FftSize = 64, WindowSize = 64, HopSize = 16, SampleRate = 4000, MelChannels = 8,
            SegmentSize = 128, SpeakerEncoderDim = 8, SpeakerEncoderFilters = [8, 8, 8, 8],
        });
        model.TextToTokens("Av\u00F3  av\u00F4");
        Assert.Equal("av\u00F3  av\u00F4", seen);
    }

    [Theory]
    [InlineData("DeepVoice3")]
    [InlineData("ForwardTacotron")]
    [InlineData("GlowTTS")]
    [InlineData("GradTTS")]
    [InlineData("NonAttentiveTacotron")]
    [InlineData("ProDiff")]
    [InlineData("PromptTTS")]
    [InlineData("VITS")]
    [InlineData("CoMoSpeech")]
    [InlineData("E2TTS")]
    [InlineData("F5TTS")]
    [InlineData("MatchaTTS")]
    public void AWrongTable_IsRejectedBeforeTheOnnxFileIsOpened(string name)
    {
        // The file is no ONNX model: opening it would fail with another error.
        string path = Path.Combine(Path.GetTempPath(), $"aidn-{Guid.NewGuid():N}.onnx");
        File.WriteAllText(path, "not a model");
        var symbols = new[] { "_", "a" };
        try
        {
            var error = Assert.Throws<ArgumentException>(() =>
            {
                using IDisposable model = name switch
                {
                    "DeepVoice3" => new DeepVoice3<double>(Architecture(), path, new DeepVoice3Options { TextSymbols = symbols }),
                    "ForwardTacotron" => new ForwardTacotron<double>(Architecture(), path, new ForwardTacotronOptions { TextSymbols = symbols }),
                    "GlowTTS" => new GlowTTS<double>(Architecture(), path, new GlowTTSOptions { TextSymbols = symbols }),
                    "GradTTS" => new GradTTS<double>(Architecture(), path, new GradTTSOptions { TextSymbols = symbols }),
                    "NonAttentiveTacotron" => new NonAttentiveTacotron<double>(Architecture(), path, new NonAttentiveTacotronOptions { TextSymbols = symbols }),
                    "ProDiff" => new ProDiff<double>(Architecture(), path, new ProDiffOptions { TextSymbols = symbols }),
                    "PromptTTS" => new AiDotNet.TextToSpeech.DescriptionBased.PromptTTS<double>(Architecture(), path, new AiDotNet.TextToSpeech.DescriptionBased.PromptTTSOptions { TextSymbols = symbols }),
                    "VITS" => new VITS<double>(Architecture(), path, new VITSOptions { TextSymbols = symbols }),
                    "CoMoSpeech" => new CoMoSpeech<double>(Architecture(), path, new CoMoSpeechOptions { TextSymbols = symbols }),
                    "E2TTS" => new E2TTS<double>(Architecture(), path, new E2TTSOptions { TextSymbols = symbols }),
                    "F5TTS" => new F5TTS<double>(Architecture(), path, new F5TTSOptions { TextSymbols = symbols }),
                    _ => new MatchaTTS<double>(Architecture(), path, new MatchaTTSOptions { TextSymbols = symbols }),
                };
            });
            Assert.Contains("VocabSize", error.Message);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void AModelWithoutItsPhonemizer_SaysWhichOptionToSet()
    {
        using var model = Matcha(new MatchaTTSOptions());
        var error = Assert.Throws<InvalidOperationException>(() => model.TextToTokens("hello"));
        Assert.Contains("TextPhonemizer", error.Message);
        Assert.Contains("set it again after loading", error.Message);
    }

    [Fact]
    public void AModelReadsText_WithTheTableOfItsOptions()
    {
        using var model = Matcha(new MatchaTTSOptions { TextPhonemizer = Phonemes });
        string text = Texts("Phoneme")[0];
        Assert.Equal(Ids("MatchaTTS")[0].Select(id => (double)id), model.TextToTokens(text).ToArray());

        using var own = Matcha(new MatchaTTSOptions { TextPhonemizer = x => x, TextSymbols = new[] { "_", "o", "l", "h" }, VocabSize = 4 });
        Assert.Equal(new double[] { 0, 3, 0, 2, 0, 2, 0, 1, 0 }, own.TextToTokens("hello").ToArray());
        Assert.Throws<ArgumentException>(() => own.TextToTokens("xyz"));
    }

    [Fact]
    public void ATableOfAnotherLength_IsRejected()
    {
        var error = Assert.Throws<ArgumentException>(() => Matcha(new MatchaTTSOptions { TextSymbols = new[] { "_", "a" } }));
        Assert.Contains("VocabSize", error.Message);

        using var model = Matcha(new MatchaTTSOptions { VocabSize = 40, TextPhonemizer = x => x });
        Assert.Contains("TextSymbols", Assert.Throws<InvalidOperationException>(() => model.TextToTokens("hello")).Message);
    }

    [Fact]
    public void AnUnknownSymbol_IsReportedOnce()
    {
        using var output = new StringWriter();
        using var listener = new System.Diagnostics.TextWriterTraceListener(output);
        System.Diagnostics.Trace.Listeners.Add(listener);
        try
        {
            var encoder = new SymbolTextEncoder(nameof(AnUnknownSymbol_IsReportedOnce), new[] { "a", "b" });
            Assert.Equal(new[] { 0, 1 }, encoder.EncodeCharacters("a\u2603b\u2603").ToArray());
            encoder.EncodeCharacters("\u2603");
            listener.Flush();
        }
        finally
        {
            System.Diagnostics.Trace.Listeners.Remove(listener);
        }
        Assert.Equal(2, output.ToString().Split(new[] { nameof(AnUnknownSymbol_IsReportedOnce) }, StringSplitOptions.None).Length);
    }

    [Fact]
    public void OptionsCopies_KeepTheTextSettings()
    {
        Func<string, string> phonemizer = x => x;
        var matcha = new MatchaTTSOptions(new MatchaTTSOptions { TextPhonemizer = phonemizer, TextSymbols = new[] { "a" } });
        Assert.Same(phonemizer, matcha.TextPhonemizer);
        Assert.Equal(new[] { "a" }, matcha.TextSymbols);
        var vits = new VITSOptions(new VITSOptions { TextPhonemizer = phonemizer, TextSymbols = new[] { "a" } });
        Assert.Same(phonemizer, vits.TextPhonemizer);
        Assert.Equal(new[] { "a" }, vits.TextSymbols);
        var glow = new GlowTTSOptions(new GlowTTSOptions { TextCleaner = TextCleaner.Basic, UsePronunciationDictionary = false, AddBlank = true });
        Assert.Equal((TextCleaner.Basic, false, true), (glow.TextCleaner, glow.UsePronunciationDictionary, glow.AddBlank));
        Assert.DoesNotContain("TextPhonemizer", Newtonsoft.Json.JsonConvert.SerializeObject(vits));
    }

    [Fact]
    public void Transliteration_KeepsAsciiAndRefusesOtherCharacters()
    {
        Assert.Equal("cafe", EnglishTextCleaner.Clean("Cafe", TextCleaner.Transliteration));
        AssertAsciiStepIsRefused(() => EnglishTextCleaner.Clean("Москва", TextCleaner.Transliteration));
        AssertAsciiStepIsRefused(() => EnglishTextCleaner.Clean("café", TextCleaner.Transliteration));
        AssertAsciiStepIsRefused(() => EnglishTextCleaner.Clean("Straße", TextCleaner.Transliteration));
        Assert.Equal("Москва", EnglishTextCleaner.Clean("Москва", TextCleaner.None));
    }

    [Fact]
    public void CharacterEncoders_PreserveSupplementarySymbols()
    {
        var encoder = new SymbolTextEncoder("Unicode", new[] { "a", "\U00010400", "b" });
        Assert.Equal(new[] { 0, 1, 2 }, encoder.EncodeCharacters("a\U00010400b"));
        Assert.Equal(new[] { 0, 1, 2 }, encoder.EncodeTacotronText("a_\U00010400~b", TextCleaner.None, false));
    }

    [Fact]
    public void Pinyin_UsesTheConfiguredSpaceOrSkipsUnknownSymbols()
    {
        Assert.Equal(new[] { 1 }, ModelText.Pinyin(Table(new[] { "a", " ", "b" }), "c"));
        Assert.Empty(ModelText.Pinyin(Table(new[] { "a", "b" }), "c"));
        Assert.Equal(new[] { 0, 1, 2 }, ModelText.Pinyin(Table(new[] { "a", " ", "b" }), "acb"));
    }

    [Fact]
    public void MultilingualPhonemizer_ReceivesAccents()
    {
        var table = Table(new[] { "a", "v", "ó", "ô", "o" });
        Assert.Equal(new[] { 0, 1, 2 }, ModelText.Vits(table, "AVÓ", x => x, preserveAccents: true));
        Assert.Equal(new[] { 0, 1, 3 }, ModelText.Vits(table, "avô", x => x, preserveAccents: true));
        // Without the accents the text needs ASCII letters, which this version does not write for other scripts.
        Assert.Throws<NotSupportedException>(() => ModelText.Vits(table, "avô", x => x));
    }

    [Fact]
    public void SpeedySpeech_TokenizesTheWholeSentence()
    {
        // g2p_en 2.1.0, nltk.tokenize.TweetTokenizer on the normalized text.
        Assert.Equal(new[] { "hello", ",", "world", "!" }, G2pEn.SentenceTokens("hello,world!"));
        Assert.Equal(new[] { "don't", "re-enter", "...", "example.com", "?", "?", "?" },
            G2pEn.SentenceTokens("Don't re-enter... example.com????"));
        string[] phones = { "HH", "AH0", "L", "OW1", " ", ",", " ", "W", "ER1", "L", "D", " ", "!" };
        var symbols = TextSymbolTables.SpeedySpeech;
        Assert.Equal(phones.Select(phone => Array.IndexOf(symbols, phone)), ModelText.SpeedySpeech(Table(symbols), "hello,world!"));
    }

    [Fact]
    public void InvalidTextTables_AreRejectedBeforeOpeningAnOnnxSession()
    {
        // A real path to a non-ONNX file distinguishes option validation from loading the model.
        string path = typeof(ClassicTtsTextReferenceTests).Assembly.Location;
        string[] empty = Array.Empty<string>();
        Assert.Throws<ArgumentException>("symbols", () => new SpeedySpeech<double>(Architecture(), path, new SpeedySpeechOptions { TextSymbols = empty }));
        Assert.Throws<ArgumentException>("symbols", () => new Tacotron<double>(Architecture(), path, new TacotronOptions { TextSymbols = empty }));
        Assert.Throws<ArgumentException>("symbols", () => new Tacotron2<double>(Architecture(), path, new Tacotron2Options { TextSymbols = empty }));
        Assert.Throws<ArgumentException>("symbols", () => new TransformerTTS<double>(Architecture(), path, new TransformerTTSOptions { TextSymbols = empty }));
    }
}

/// <summary>Symbol tables for test models whose text embedding is smaller than the official one.</summary>
internal static class TinyTextTable
{
    private const string Characters = " abcdefghijklmnopqrstuvwxyz.,!?'";

    /// <summary>A table of <paramref name="count"/> symbols: the space, letters and punctuation, then symbols no text has.</summary>
    internal static string[] Letters(int count) => Enumerable.Range(0, count)
        .Select(i => i < Characters.Length ? Characters[i].ToString() : $"<{i}>").ToArray();

    /// <summary>Keeps a test's own table as long as its embedding, and the embedding as long as the blank needs.</summary>
    internal static void Reconcile(object options, string option)
    {
        if (options is not AiDotNet.TextToSpeech.TtsModelOptions tts) return;
        var symbols = options.GetType().GetProperty("TextSymbols");
        if (option == "VocabSize" && tts.VocabSize > 0 && symbols?.GetValue(options) is string[] table && table.Length != tts.VocabSize)
            symbols.SetValue(options, Letters(tts.VocabSize));
        if (option == "AddBlank" && options is AiDotNet.TextToSpeech.Classic.GlowTTSOptions or AiDotNet.TextToSpeech.Classic.GradTTSOptions
            or AiDotNet.TextToSpeech.FlowDiffusion.CoMoSpeechOptions)
            tts.VocabSize += options.GetType().GetProperty(option)?.GetValue(options) is true ? 1 : -1;
    }
}

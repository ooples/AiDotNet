using System;
using System.IO;
using System.Linq;
using AiDotNet.NeuralNetworks;
using AiDotNet.TextToSpeech.FrontEnd;
using AiDotNet.TextToSpeech.Latest;
using AiDotNet.Tokenization.Algorithms;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>
/// IndexTTS2's text front end against the release's <c>front.py</c> on Linux
/// (tools/reference-data/indextts2_frontend_reference.py): normalization, BPE pieces and ids, and segments.
/// </summary>
/// <remarks>The BPE model is IndexTeam/IndexTTS-2's <c>bpe.model</c>; set <c>INDEXTTS2_DIR</c> to the release directory.
/// Normalization and segmentation run even without the BPE vocabulary.</remarks>
public class IndexTts2FrontEndReferenceTests
{
    private static JObject Fixture()
    {
        const string fileName = "indextts2_frontend_reference.json";
        string path = Path.Combine(AppContext.BaseDirectory, "TextToSpeech", "ReferenceData", fileName);
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); !File.Exists(path) && dir is not null; dir = dir.Parent)
            path = Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", "TextToSpeech", "ReferenceData", fileName);
        return JObject.Parse(File.ReadAllText(path));
    }

    private static bool Annotated(string text) =>
        System.Text.RegularExpressions.Regex.IsMatch(text, @"<[^<>|\r\n]+\|[^<>|\r\n]+>");

    // IndexTTS 1.5 sends hyphenated terms directly to the normalizer. Only these two cases
    // differ from the IndexTTS2 text fixture. Source of all their values: index-tts v1.5.0
    // (Apache-2.0), indextts/utils/front.py, TextNormalizer and TextTokenizer, run with the
    // IndexTTS-1.5 bpe.model and the WeTextProcessing 1.0.4.1 grammars in FrontEnd/Resources.
    private static (string? Normalized, string[] Pieces, int[] Ids) Expected(JToken c) =>
        (string?)c["text"] switch
        {
            "约瑟夫·高登-莱维特（Joseph Gordon-Levitt is an American actor）" =>
                ("约瑟夫-高登-莱维特'Joseph Gordon减Levitt is an American actor'",
                 new[] { "▁", "约", "▁", "瑟", "▁", "夫", "▁", "-", "▁", "高", "▁", "登", "▁", "-", "▁", "莱", "▁", "维", "▁", "特", "▁",
                         "'", "JO", "SE", "P", "H", "▁GO", "R", "DON", "▁", "减", "▁", "LE", "VI", "T", "T", "▁IS", "▁AN",
                         "▁AMERICAN", "▁ACT", "OR", "'" },
                 new[] { 10201, 4421, 10201, 3684, 10201, 1223, 10201, 11901, 10201, 6755, 10201, 3876, 10201, 11901, 10201,
                         5034, 10201, 4495, 10201, 3514, 10201, 10206, 11802, 10556, 10549, 10539, 10284, 10364, 11623, 10201,
                         432, 10201, 10678, 11362, 10224, 10224, 10218, 10273, 11018, 11398, 10391, 10206 }),
            "GPT-5-nano and F5-TTS are tech terms; CosyVoice-2 too." =>
                ("GPT negative five-nano and F five-TTS are tech terms, CosyVoice negative two too.",
                 new[] { "▁", "G", "P", "T", "▁NEGATIVE", "▁FIVE", "-", "NA", "NO", "▁AND", "▁", "F", "▁FIVE", "-", "T", "T",
                         "S", "▁ARE", "▁", "TECH", "▁TERMS", ",", "▁", "CO", "S", "Y", "V", "O", "ICE", "▁NEGATIVE", "▁TWO",
                         "▁TOO", "." },
                 new[] { 10201, 10381, 10549, 10224, 11139, 10352, 11901, 10971, 10612, 10205, 10201, 10421, 10352, 11901, 10224,
                         10224, 10208, 10236, 10201, 11883, 10785, 10209, 10201, 10720, 10208, 10344, 10508, 10395, 11218, 11139,
                         10270, 10376, 10216 }),
            _ => ((string?)c["normalized"], c["pieces"]!.Select(v => (string)v!).ToArray(), c["ids"]!.Select(v => (int)v).ToArray())
        };

    // Version 1.5 splits an overflowing buffer immediately, then joins adjacent segments
    // that fit. Keep the fixture's boundaries wherever that produces the same result. Source
    // of the other sizes: split_sentences_by_token of the same front.py.
    private static int[] SegmentSizes(JToken c, int limit)
    {
        if (limit == 120)
        {
            if (c["text"]!.ToString() == "约瑟夫·高登-莱维特（Joseph Gordon-Levitt is an American actor）") return new[] { 42 };
            if (c["text"]!.ToString() == "GPT-5-nano and F5-TTS are tech terms; CosyVoice-2 too.") return new[] { 33 };
            return c["segments"]!.Select(s => s.Count()).ToArray();
        }

        return (string?)c["text"] switch
        {
            "共465篇，约315万字" =>
                new[] { 12, 1, 12, 6 },
            "2002年的第一场雪，下在了2003年" =>
                new[] { 12, 9, 5, 11 },
            "他这条裤子是2012年买的，花了200块钱" =>
                new[] { 12, 1, 12, 1, 12, 1 },
            "电话：135-4567-8900" =>
                new[] { 5, 8, 12, 2 },
            "约瑟夫·高登-莱维特（Joseph Gordon-Levitt is an American actor）" =>
                new[] { 8, 5, 12, 1, 12, 4 },
            "蒂莫西·唐纳德·库克（英文名：Timothy Donald Cook），通称蒂姆·库克（Tim Cook），美国商业经理、工业工程师和工业开发商，现任苹果公司首席执行官。" =>
                new[] { 8, 8, 10, 3, 10, 12, 1, 12, 1, 12, 1, 12, 10, 4, 12, 7 },
            "GPT-5-nano and F5-TTS are tech terms; CosyVoice-2 too." =>
                new[] { 7, 6, 9, 11 },
            "We'll meet on Jan. 5, 2024 -- don't be late!" =>
                new[] { 12, 5, 9, 4 },
            "这是第一句。这是第二句！这是第三句？还有第四句，以及第五句……最后一句。" =>
                new[] { 11, 12, 11, 11, 2, 12, 7 },
            "Mr. Smith paid 1,234 dollars; Dr. Brown paid 99.9% of it (roughly)." =>
                new[] { 12, 6, 8, 11 },
            _ => c["segments12"]!.Select(s => s.Count()).ToArray()
        };
    }

    [Theory]
    [InlineData("Say <left> | <right>.")]
    [InlineData("Say <|reading>.")]
    [InlineData("Say <word|>.")]
    public void IncompleteAnnotations_AreOrdinaryText(string text)
    {
        Assert.NotEmpty(new IndexTtsTextNormalizer().Normalize(text));
    }

    [Fact]
    public void PronunciationAnnotation_GivesAClearError()
    {
        var error = Assert.Throws<NotSupportedException>(() => new IndexTtsTextNormalizer().Normalize("我<行|hang2>"));
        Assert.Contains("pinyin", error.Message);
    }

    [Fact]
    public void Normalization_MatchesRelease()
    {
        var normalizer = new IndexTtsTextNormalizer();
        foreach (var c in Fixture()["cases"]!)
        {
            if (c["normalized"]!.Type == JTokenType.Null) continue;
            string text = (string?)c["text"] ?? "";
            if (Annotated(text)) Assert.Throws<NotSupportedException>(() => normalizer.Normalize(text));
            else Assert.Equal(Expected(c).Normalized, normalizer.Normalize(text));
        }
    }

    [Fact]
    public void Tokenization_AndSegments_MatchRelease()
    {
        string? dir = Environment.GetEnvironmentVariable("INDEXTTS2_DIR");
        string model = dir is null ? "" : Path.Combine(dir, "bpe.model");
        var tokenizer = File.Exists(model)
            ? new IndexTtsTokenizer(new SentencePieceModel(File.ReadAllBytes(model)), new IndexTtsTextNormalizer())
            : null;
        foreach (var c in Fixture()["cases"]!)
        {
            string text = (string?)c["text"] ?? "";
            if (Annotated(text)) continue;
            var (_, pieces, ids) = Expected(c);
            if (tokenizer is not null)
            {
                var actualPieces = tokenizer.Tokenize(text);
                Assert.Equal(pieces, actualPieces);
                Assert.Equal(ids, tokenizer.ToIds(actualPieces));
            }

            // The stored examples have no repeated quote at a boundary. Checking both the sizes
            // and every flattened piece fixes each segment independently of the local vocabulary.
            foreach (int max in new[] { 120, 12 })
            {
                var actual = IndexTtsTokenizer.SplitSegments(pieces, max);
                Assert.Equal(SegmentSizes(c, max), actual.Select(segment => segment.Count));
                Assert.Equal(pieces, actual.SelectMany(segment => segment));
            }
        }
    }

    [Fact]
    public void SegmentSplit_IsPureAndKeepsTheReleaseQuirks()
    {
        // A quote after a sentence mark joins that segment and also starts the next (the release's no-op "i += 1").
        var tokens = new[] { "▁A", "▁B", "▁C", ".", "'", "▁D", "▁E", "▁F", "." };
        var segments = IndexTtsTokenizer.SplitSegments(tokens, 4);
        Assert.Equal(new[] { "▁A", "▁B", "▁C", ".", "'" }, segments[0]);
        Assert.Equal("'", segments[1][0]);
    }

    [Fact]
    public void SegmentSplit_CutsAtCommasThenHyphensThenLength_OnlyPastTheLimit()
    {
        // Within the limit a comma does not cut; the segments that fit together are merged.
        Assert.Equal(new[] { 5 }, IndexTtsTokenizer.SplitSegments(new[] { "a", ",", "b", "c", "." }, 6).Select(s => s.Count));
        Assert.Equal(new[] { 4, 3 }, IndexTtsTokenizer.SplitSegments(new[] { "a", "b", "c", ",", "d", "e", "f" }, 4).Select(s => s.Count));
        Assert.Equal(new[] { 4, 3 }, IndexTtsTokenizer.SplitSegments(new[] { "a", "b", "c", "-", "d", "e", "f" }, 4).Select(s => s.Count));
        Assert.Equal(new[] { 4, 1, 4 }, IndexTtsTokenizer.SplitSegments(new[] { "a", "b", "c", "d", "e", "f", "g", "h", "i" }, 4).Select(s => s.Count));
        Assert.Empty(IndexTtsTokenizer.SplitSegments(Array.Empty<string>(), 4));
    }

    [Theory]
    [InlineData(0, 1)]
    [InlineData(1, 0)]
    [InlineData(0, 120)]
    [InlineData(120, 1)]
    [InlineData(-1, -1)]
    public void SegmentSplit_UnusableDelimitersFallBackToLength(int comma, int hyphen)
    {
        var tokens = Enumerable.Range(0, 2000).Select(i => $"piece{i}").ToArray();
        if (comma >= 0) tokens[comma] = ",";
        if (hyphen >= 0) tokens[hyphen] = "-";
        var segments = IndexTtsTokenizer.SplitSegments(tokens);
        Assert.Equal(tokens, segments.SelectMany(segment => segment));
        Assert.All(segments, segment => Assert.InRange(segment.Count, 1, 120));
        Assert.Equal(120, segments[0].Count);
    }

    [Fact]
    public void SegmentSplit_SkipsUnusableCommasAndFindsALaterHyphen()
    {
        var tokens = new[] { ",", "b", "-", "d", "e" };
        var segments = IndexTtsTokenizer.SplitSegments(tokens, 4);
        Assert.Equal(new[] { 3, 2 }, segments.Select(segment => segment.Count));
        Assert.Equal(tokens, segments.SelectMany(segment => segment));
        Assert.Throws<ArgumentOutOfRangeException>(() => IndexTtsTokenizer.SplitSegments(tokens, 0));
    }

    /// <summary>Models saved by earlier versions name the layer groups <c>_t2eLayers</c> and <c>_trainingAdapter</c>, and
    /// loading refuses a group the model does not declare. The saved data must keep both names, and load.</summary>
    [Fact]
    public void SavedModel_KeepsTheLayerGroupsOfEarlierVersionsAndLoads()
    {
        using var saved = SmallModel(1);
        using var loaded = SmallModel(2);
        var values = saved.GetParameters();
        for (int i = 0; i < values.Length; i++) values[i] = values[i] * 1.01 + 1e-4 * Math.Sin(i);
        saved.SetParameters(values);
        var expected = saved.GetParameters().ToArray();
        Assert.NotEqual(expected, loaded.GetParameters().ToArray());

        byte[] data = saved.Serialize();
        string text = System.Text.Encoding.GetEncoding("iso-8859-1").GetString(data);
        Assert.Contains("IndexTTS2<T>::_t2eLayers", text);
        Assert.Contains("IndexTTS2<T>::_trainingAdapter", text);

        loaded.Deserialize(data);
        Assert.Equal(expected, loaded.GetParameters().ToArray());
    }

    private static IndexTTS2<double> SmallModel(int seed) => new(
        new NeuralNetworkArchitecture<double>(inputType: AiDotNet.Enums.InputType.OneDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1),
        new IndexTTS2Options
        {
            Seed = seed,
            HiddenDim = 16, NumHeads = 2, Layers = 1, MaxTextLength = 16, MaxMelTokens = 64, VocabSize = 64, MelCodes = 34,
            ConditionLatents = 4, ConditionDim = 8, ConditionLinearUnits = 16, ConditionHeads = 2, ConditionBlocks = 1,
            EmotionConditionDim = 8, EmotionConditionLinearUnits = 16, EmotionConditionHeads = 2, EmotionConditionBlocks = 1,
            SemanticHiddenSize = 32, SemanticHeads = 4, SemanticIntermediateSize = 64, SemanticLayer = 2,
            SemanticCodebookSize = 32, SemanticCodebookDim = 4, SemanticCodecDim = 16, SemanticCodecIntermediate = 32,
            SemanticCodecLayers = 1, MelChannels = 16, DitHidden = 16, DitHeads = 2, DitDepth = 3, StyleDim = 16,
            RegulatorChannels = 16, RegulatorStages = 1, WavenetHidden = 16, WavenetLayers = 2, DiffusionSteps = 2,
            SpeakerEncoderGrowthRate = 8, SpeakerEncoderChannels = 16, VocoderInitialChannels = 64,
            VocoderResBlockKernels = new[] { 3 }, VocoderResBlockDilations = new[] { new[] { 1 } }, MaxGeneratedTokens = 8,
        });
}

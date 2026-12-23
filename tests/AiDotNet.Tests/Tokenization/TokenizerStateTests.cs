using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.CodeTokenization;
using AiDotNet.Tokenization.Core;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.Tokenization.Specialized;
using AiDotNet.Tokenization.Vocabulary;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.Tokenization;

/// <summary>A tokenizer stored with a model comes back giving the same tokens, ids and text.</summary>
public sealed class TokenizerStateTests : IDisposable
{
    private const string Text = "The cat's hat, 12 caf\u00e9s\n  and a <mark>cat</mark>!";
    private readonly string _root = Path.Combine(Path.GetTempPath(), "aidn_tokenizer_state_" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }

    private static ITokenizer Stored(ITokenizer tokenizer) => TokenizerState.FromBytes(TokenizerState.From(tokenizer).ToBytes()).ToTokenizer();

    private static void ComesBack(ITokenizer tokenizer, string text = Text)
    {
        var stored = Stored(tokenizer);
        Assert.Equal(tokenizer.GetType(), stored.GetType());
        Assert.Equal(tokenizer.Tokenize(text), stored.Tokenize(text));
        var ids = tokenizer.Encode(text).TokenIds;
        Assert.NotEmpty(ids);
        Assert.Equal(ids, stored.Encode(text).TokenIds);
        Assert.Equal(tokenizer.Decode(ids), stored.Decode(ids));
        Assert.Equal(tokenizer.Decode(ids, skipSpecialTokens: false), stored.Decode(ids, skipSpecialTokens: false));
        Assert.Equal(tokenizer.Vocabulary.TokenToId.OrderBy(p => p.Value), stored.Vocabulary.TokenToId.OrderBy(p => p.Value));
        Assert.Equal(JsonConvert.SerializeObject(tokenizer.SpecialTokens), JsonConvert.SerializeObject(stored.SpecialTokens));
        // Stored a second time, as when a loaded model is saved again.
        Assert.Equal(ids, Stored(stored).Encode(text).TokenIds);
    }

    private static Vocabulary Words(params string[] tokens) => new(tokens.Select((token, id) => (token, id)).ToDictionary(p => p.token, p => p.id), tokens[0]);

    private static Vocabulary Characters(params string[] first) => Words(first.Concat(Text.Distinct().Select(c => c.ToString()))
        .Concat(new[] { "\u2581", "at", "cat", "\u2581cat", "##at", "c", "h" }).Distinct().ToArray());

    private static SpecialTokens Specials() => new()
    {
        UnkToken = "<unk>", PadToken = "", ClsToken = "", SepToken = "", MaskToken = "", BosToken = "<s>", EosToken = "</s>",
        AdditionalSpecialTokens = new List<string> { "<mark>" },
    };

    private string Folder(params (string Name, string Text)[] files)
    {
        string folder = Path.Combine(_root, Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        foreach (var (name, text) in files) File.WriteAllText(Path.Combine(folder, name), text);
        return folder;
    }

    // Byte-level pieces of the text's ASCII part, two merges, and added tokens, as a Qwen- or Llama-style file has them.
    private static string TokenizerJson()
    {
        var vocabulary = new JObject();
        foreach (var piece in Enumerable.Range(33, 94).Select(c => ((char)c).ToString()).Concat(new[] { "\u0120", "\u010a", "\u00c3", "\u00a9", "at", "cat" }))
            vocabulary[piece] = vocabulary.Count;
        JObject Added(int id, string content) => new()
        {
            ["id"] = id, ["content"] = content, ["special"] = true, ["single_word"] = false, ["lstrip"] = false, ["rstrip"] = false, ["normalized"] = false,
        };
        return new JObject
        {
            ["version"] = "1.0",
            ["added_tokens"] = new JArray(Added(vocabulary.Count, "<mark>"), Added(vocabulary.Count + 1, "</s>")),
            ["normalizer"] = new JObject { ["type"] = "NFC" },
            ["pre_tokenizer"] = new JObject { ["type"] = "ByteLevel", ["add_prefix_space"] = false, ["trim_offsets"] = false, ["use_regex"] = true },
            ["decoder"] = new JObject { ["type"] = "ByteLevel" },
            ["model"] = new JObject { ["type"] = "BPE", ["vocab"] = vocabulary, ["merges"] = new JArray("a t", "c at") },
        }.ToString();
    }

    [Fact]
    public void TokenizersReadFromFiles_ComeBackWithoutTheFiles()
    {
        string folder = Folder(("tokenizer.json", TokenizerJson()), ("tokenizer_config.json", "{\"eos_token\": \"</s>\", \"tokenizer_class\": \"Qwen2Tokenizer\"}"));
        var tokenizer = AutoTokenizer.FromPretrained(folder);
        var byName = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(Path.Combine(folder, "tokenizer.json"));
        Directory.Delete(folder, recursive: true);
        ComesBack(tokenizer);
        ComesBack(byName);
        Assert.Contains("cat", tokenizer.Tokenize(Text));

        // What was added or changed after loading comes back as well.
        int id = tokenizer.Vocabulary.AddToken("<image>");
        tokenizer.SpecialTokens.PadToken = "<image>";
        ComesBack(tokenizer);
        Assert.Equal(id, Stored(tokenizer).Vocabulary.GetTokenId("<image>"));

        string merges = Folder(("vocab.json", JObject.Parse(TokenizerJson())["model"]?["vocab"]?.ToString() ?? string.Empty), ("merges.txt", "#version: 0.2\na t\nc at\n"),
            ("tokenizer_config.json", "{\"tokenizer_class\": \"GPT2Tokenizer\", \"unk_token\": \"!\", \"eos_token\": \"!\"}"));
        ComesBack(AutoTokenizer.FromPretrained(merges));
        ComesBack(AutoTokenizer.FromPretrained(Folder(("vocab.txt", "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nthe\ncat\nhat\n,\n!\na\nand\n"),
            ("tokenizer_config.json", "{\"tokenizer_class\": \"BertTokenizer\"}"))));
    }

    [Fact]
    public void TokenizersBuiltFromAVocabulary_ComeBack()
    {
        ComesBack(new WordPieceTokenizer(Characters("<unk>", "<s>", "</s>"), Specials(), "##", 12, lowercase: true, stripAccents: true));
        ComesBack(new CharacterTokenizer(Characters("<unk>", "<s>", "</s>"), Specials(), false, true));
        var pieces = Characters("<unk>", "<s>", "</s>", "<mark>");
        var scores = pieces.TokenToId.ToDictionary(p => p.Key, p => -1.0 / 3 * p.Value);
        ComesBack(new SentencePieceTokenizer(pieces, scores, Specials(), true));
        ComesBack(new UnigramTokenizer(pieces, scores, Specials(), maxTokenLength: 3));
        var merges = new Dictionary<(string, string), int> { [("a", "t")] = 4, [("c", "at")] = 9 };
        ComesBack(new BpeTokenizer(pieces, merges, Specials(), @"\S+|\s", byteLevel: false, new[] { "<mark>" }, addBosToken: true, bosToken: "<s>"));
        ComesBack(new BpeTokenizer(pieces, merges, Specials()));
        ComesBack(new CodeTokenizer(new CharacterTokenizer(pieces, Specials(), false, true), ProgrammingLanguage.Python, splitIdentifiers: false), "def cat_hat(a): return a");
        ComesBack(MidiTokenizer.CreateREMI(ticksPerBeat: 96, numVelocityBins: 8), "NOTE:60:480:100;REST:240;BAR");
        ComesBack(PhonemeTokenizer.CreateARPAbet(), "the cat sat");
    }

    [Fact]
    public void SentencePieceModels_ComeBackWithTheirAddedTokens()
    {
        const string t5 = "AiDotNet.Tokenization.t5_spiece.model.gz";
        using var stream = AiDotNet.Helpers.EmbeddedData.Open(t5) ?? throw new InvalidDataException(t5);
        var model = SentencePieceModel.FromGzip(stream);
        ComesBack(new SentencePieceModelTokenizer(model, new SpecialTokens
        {
            UnkToken = "<unk>", PadToken = "<pad>", EosToken = "</s>", BosToken = "", ClsToken = "", SepToken = "", MaskToken = "",
        }, extraIds: 100, prependBos: false, appendEos: true, addedTokens: new[]
        {
            new SentencePieceAddedToken("<mark>", 32100, special: true), new SentencePieceAddedToken("</mark>", 32101, special: false),
        }));
    }

    private sealed class OwnTokenizer : TokenizerBase
    {
        public OwnTokenizer() : base(Words("<unk>", "cat"), Specials()) { }

        public override List<string> Tokenize(string text) => text.Split(' ').ToList();

        protected override string CleanupTokens(List<string> tokens) => string.Join(" ", tokens);
    }

    // A subclass can split text otherwise, so it is not stored as its base class.
    private sealed class OwnCharacters : CharacterTokenizer
    {
        public OwnCharacters() : base(Words("<unk>", "c"), Specials()) { }
    }

    [Fact]
    public void ATokenizerOfTheUsersOwn_IsNamedButNotStored()
    {
        foreach (ITokenizer own in new ITokenizer[] { new OwnTokenizer(), new OwnCharacters(), new CodeTokenizer(new OwnTokenizer()) })
        {
            var record = TokenizerState.FromBytes(TokenizerState.Record(own).ToBytes());
            Assert.True(record.IsCustom);
            Assert.Contains(own.GetType().Name, record.CustomType);
            Assert.Empty(record.TokenToId);
            Assert.Throws<InvalidOperationException>(() => record.ToTokenizer());
            Assert.Throws<NotSupportedException>(() => TokenizerState.From(own));
        }
    }

    [Fact]
    public void RecordsOfEarlierReleases_AreRead_AndDamagedOnesRefused()
    {
        // The members release 0.236.1 wrote; it knew no Settings and no Files.
        var record = JsonConvert.DeserializeObject<TokenizerState>("""
            {"Kind":"WordPiece","TokenToId":{"[UNK]":0,"ca":1,"##t":2},"VocabularyUnkToken":"[UNK]","UnkToken":"[UNK]","PadToken":"","ClsToken":"",
             "SepToken":"","MaskToken":"","BosToken":"","EosToken":"","AdditionalSpecialTokens":[],"PieceScores":{},"TreatWhitespaceAsSpecialToken":false,
             "ContinuingSubwordPrefix":"##","MaxInputCharsPerWord":100,"Lowercase":true,"StripAccents":false,"IncludeWhitespace":false}
            """) ?? throw new InvalidDataException();
        Assert.Equal(new[] { "ca", "##t" }, record.ToTokenizer().Tokenize("Cat"));

        Assert.Throws<InvalidDataException>(() => TokenizerState.FromBytes(new byte[] { 1, 2, 3 }));
        record.Kind = "System.Diagnostics.Process";
        Assert.Throws<InvalidOperationException>(() => record.ToTokenizer());
        record.Kind = "Bpe";
        Assert.Throws<InvalidDataException>(() => record.ToTokenizer());
    }
}

// Regression tests for #2947: tokenization against the Hugging Face transformers fast tokenizers. Each test
// writes a small tokenizer in the exact file layout of the cited checkpoint (roberta-base, gpt2,
// hf-internal-testing/llama-tokenizer, t5-small, bert-base-uncased) so the expected ids follow from the HF
// algorithm by hand.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tests.Helpers;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.Tokenization.Vocabulary;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Tokenization;

public class HuggingFaceTokenizerReferenceFixTests : IDisposable
{
    private const string G = "Ġ"; // GPT-2 byte-level space
    private const string Sp = "▁"; // SentencePiece word boundary

    private readonly string _root;

    public HuggingFaceTokenizerReferenceFixTests()
    {
        _root = Path.Combine(Path.GetTempPath(), "hf_ref_fix_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_root);
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_root)) Directory.Delete(_root, true);
        }
        catch (IOException)
        {
            // best-effort cleanup
        }
    }

    private string NewDir(string name)
    {
        var dir = Path.Combine(_root, name);
        Directory.CreateDirectory(dir);
        return dir;
    }

    // ---------------------------------------------------------------- byte-level BPE (gpt2 / roberta-base layout)

    private static readonly string[] ByteLevelMerges =
    {
        "H e", "He l", "Hel l", "Hell o",
        G + " w", G + "w o", G + "wo r", G + "wor l", G + "worl d",
        G + " Hello",
    };

    private static JObject ByteLevelVocab()
    {
        var tokens = new List<string> { "<s>", "<pad>", "</s>", "<unk>", "H", "e", "l", "o", G, "w", "r", "d", "!" };
        tokens.AddRange(new[] { "He", "Hel", "Hell", "Hello", G + "w", G + "wo", G + "wor", G + "worl", G + "world", G + "Hello" });
        var vocab = new JObject();
        for (int i = 0; i < tokens.Count; i++) vocab[tokens[i]] = i;
        return vocab;
    }

    private static int Id(JObject vocab, string token) => vocab[token]?.Value<int>() ?? throw new InvalidOperationException(token);

    private string WriteByteLevelTokenizerJson(string name, JObject postProcessor, IEnumerable<string> addedTokens)
    {
        var vocab = ByteLevelVocab();
        var added = new JArray(addedTokens.Select(t => new JObject
        {
            ["id"] = Id(vocab, t), ["content"] = t, ["single_word"] = false, ["lstrip"] = false, ["rstrip"] = false,
            ["normalized"] = false, ["special"] = true,
        }));
        var json = new JObject
        {
            ["version"] = "1.0",
            ["added_tokens"] = added,
            ["normalizer"] = null,
            ["pre_tokenizer"] = new JObject { ["type"] = "ByteLevel", ["add_prefix_space"] = false, ["trim_offsets"] = true, ["use_regex"] = true },
            ["post_processor"] = postProcessor,
            ["decoder"] = new JObject { ["type"] = "ByteLevel", ["add_prefix_space"] = true, ["trim_offsets"] = true, ["use_regex"] = true },
            ["model"] = new JObject
            {
                ["type"] = "BPE", ["dropout"] = null, ["unk_token"] = null, ["continuing_subword_prefix"] = "",
                ["end_of_word_suffix"] = "", ["fuse_unk"] = false, ["byte_fallback"] = false,
                ["vocab"] = vocab, ["merges"] = new JArray(ByteLevelMerges),
            },
        };
        var path = Path.Combine(NewDir(name), "tokenizer.json");
        File.WriteAllText(path, json.ToString());
        return path;
    }

    private string WriteRobertaTokenizerJson() => WriteByteLevelTokenizerJson(
        "roberta",
        new JObject
        {
            ["type"] = "RobertaProcessing", ["sep"] = new JArray("</s>", 2), ["cls"] = new JArray("<s>", 0),
            ["trim_offsets"] = true, ["add_prefix_space"] = false,
        },
        new[] { "<s>", "<pad>", "</s>", "<unk>" });

    private string WriteGpt2TokenizerJson() => WriteByteLevelTokenizerJson(
        "gpt2",
        new JObject { ["type"] = "ByteLevel", ["add_prefix_space"] = true, ["trim_offsets"] = false, ["use_regex"] = true },
        Array.Empty<string>());

    [Fact(Timeout = 60000)]
    public async Task RobertaTokenizerJson_AddsClsAndSep_FromRobertaProcessing()
    {
        await Task.Yield();
        var vocab = ByteLevelVocab();
        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(WriteRobertaTokenizerJson());

        // HF roberta-base: "Hello world!" -> [0, 31414, 232, 328, 2], i.e. <s> Hello Ġworld ! </s>.
        var expected = new List<int> { 0, Id(vocab, "Hello"), Id(vocab, G + "world"), Id(vocab, "!"), 2 };
        Assert.Equal(expected, tokenizer.Encode("Hello world!").TokenIds);
        Assert.Equal("Hello world!", tokenizer.Decode(expected));
    }

    [Theory(Timeout = 60000)]
    [InlineData("RobertaTokenizer", false)]
    [InlineData("", true)]
    public async Task RobertaDirectoryWithoutTokenizerJson_AddsClassDefaultSpecials(string tokenizerClass, bool modelTypeOnly)
    {
        await Task.Yield();
        var dir = NewDir("roberta-dir-" + (modelTypeOnly ? "config" : "class"));
        var vocab = ByteLevelVocab();
        File.WriteAllText(Path.Combine(dir, "vocab.json"), vocab.ToString());
        File.WriteAllLines(Path.Combine(dir, "merges.txt"), new[] { "#version: 0.2" }.Concat(ByteLevelMerges));
        var config = new JObject();
        if (tokenizerClass.Length > 0) config["tokenizer_class"] = tokenizerClass;
        File.WriteAllText(Path.Combine(dir, "tokenizer_config.json"), config.ToString());
        if (modelTypeOnly)
            File.WriteAllText(Path.Combine(dir, "config.json"), new JObject { ["model_type"] = "roberta" }.ToString());

        var tokenizer = HuggingFaceTokenizerLoader.LoadFromDirectory(dir);

        var expected = new List<int> { 0, Id(vocab, "Hello"), Id(vocab, G + "world"), Id(vocab, "!"), 2 };
        Assert.Equal(expected, tokenizer.Encode("Hello world!").TokenIds);
    }

    [Fact(Timeout = 60000)]
    public async Task ReturnOffsets_ByteLevel_MatchHuggingFaceOffsetMapping()
    {
        await Task.Yield();
        var options = new EncodingOptions { AddSpecialTokens = false, ReturnOffsets = true };

        // HF gpt2 return_offsets_mapping: [(0,5),(5,11),(11,12)] (trim_offsets false keeps the space of "Ġworld").
        var gpt2 = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(WriteGpt2TokenizerJson());
        Assert.Equal(new List<(int, int)> { (0, 5), (5, 11), (11, 12) }, gpt2.Encode("Hello world!", options).Offsets);

        // HF roberta-base: [(0,0),(0,5),(6,11),(11,12),(0,0)] (trim_offsets true; specials get (0,0)).
        var roberta = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(WriteRobertaTokenizerJson());
        Assert.Equal(
            new List<(int, int)> { (0, 0), (0, 5), (6, 11), (11, 12), (0, 0) },
            roberta.Encode("Hello world!", new EncodingOptions { ReturnOffsets = true }).Offsets);
    }

    [Fact(Timeout = 60000)]
    public async Task ReturnOffsets_WordPiece_MatchHuggingFaceOffsetMapping()
    {
        await Task.Yield();
        var vocab = new Vocabulary("[UNK]");
        vocab.AddTokens(new[] { "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "wor", "##ld", "!" });
        var bert = new WordPieceTokenizer(vocab, SpecialTokens.Bert());

        // HF bert-base-uncased (with "world" split as wor ##ld): offsets exclude the space, and a ## piece covers only
        // the characters after its prefix; specials and padding get (0,0).
        var result = bert.Encode("Hello world!", new EncodingOptions { ReturnOffsets = true, Padding = true, MaxLength = 8 });
        Assert.Equal(new List<string> { "[CLS]", "hello", "wor", "##ld", "!", "[SEP]", "[PAD]", "[PAD]" }, result.Tokens);
        Assert.Equal(
            new List<(int, int)> { (0, 0), (0, 5), (6, 9), (9, 11), (11, 12), (0, 0), (0, 0), (0, 0) },
            result.Offsets);
    }

    [Fact(Timeout = 60000)]
    public async Task ReturnOffsets_StayPairedWithTokensUnderTruncation()
    {
        await Task.Yield();
        var gpt2 = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(WriteGpt2TokenizerJson());
        var left = gpt2.Encode("Hello world!", new EncodingOptions
        {
            Truncation = true, MaxLength = 2, TruncationSide = "left", ReturnOffsets = true,
        });
        Assert.Equal(new List<(int, int)> { (5, 11), (11, 12) }, left.Offsets);
    }

    [Fact(Timeout = 60000)]
    public async Task Truncation_ReservesOnlyTheSpecialTokensTheTokenizerAdds()
    {
        await Task.Yield();
        var vocab = ByteLevelVocab();
        const string text = "Hello world! Hello world! Hello";
        int hello = Id(vocab, "Hello"), world = Id(vocab, G + "world"), bang = Id(vocab, "!"), spaceHello = Id(vocab, G + "Hello");

        // GPT-2 adds no special tokens, so MaxLength = 4 keeps 4 tokens (it kept 2, reserving [CLS]/[SEP] room).
        var gpt2 = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(WriteGpt2TokenizerJson());
        Assert.Equal(
            new List<int> { hello, world, bang, spaceHello },
            gpt2.Encode(text, new EncodingOptions { Truncation = true, MaxLength = 4 }).TokenIds);
        Assert.Equal(
            new List<int> { spaceHello, world, bang, spaceHello },
            gpt2.Encode(text, new EncodingOptions { Truncation = true, MaxLength = 4, TruncationSide = "left" }).TokenIds);

        // RoBERTa keeps <s> + 2 + </s>.
        var roberta = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(WriteRobertaTokenizerJson());
        Assert.Equal(
            new List<int> { 0, hello, world, 2 },
            roberta.Encode(text, new EncodingOptions { Truncation = true, MaxLength = 4 }).TokenIds);
    }

    // ---------------------------------------------------------------- Llama / Mistral SentencePiece-BPE tokenizer.json

    private static JObject LlamaVocab()
    {
        var tokens = new List<string> { "<unk>", "<s>", "</s>" };
        for (int b = 0; b < 256; b++) tokens.Add($"<0x{b:X2}>");
        tokens.AddRange(new[] { Sp, "H", "e", "l", "o", "w", "r", "d", "!", "t", "a", "b", "s", "n" });
        tokens.AddRange(new[]
        {
            Sp + "H", Sp + "He", Sp + "Hel", Sp + "Hell", Sp + "Hello",
            Sp + "w", Sp + "wo", Sp + "wor", Sp + "worl", Sp + "world",
            Sp + "t", Sp + "ta", Sp + "tab", Sp + "tabs", "an", "and",
        });
        var vocab = new JObject();
        for (int i = 0; i < tokens.Count; i++) vocab[tokens[i]] = i;
        return vocab;
    }

    private string WriteLlamaTokenizerJson()
    {
        var vocab = LlamaVocab();
        var merges = new JArray(
            Sp + " H", Sp + "H e", Sp + "He l", Sp + "Hel l", Sp + "Hell o",
            Sp + " w", Sp + "w o", Sp + "wo r", Sp + "wor l", Sp + "worl d",
            Sp + " t", Sp + "t a", Sp + "ta b", Sp + "tab s", "a n", "an d");
        var added = new JArray(new[] { "<unk>", "<s>", "</s>" }.Select((t, i) => new JObject
        {
            ["id"] = i, ["content"] = t, ["single_word"] = false, ["lstrip"] = false, ["rstrip"] = false,
            ["normalized"] = false, ["special"] = true,
        }));
        // The layout of hf-internal-testing/llama-tokenizer/tokenizer.json.
        var json = new JObject
        {
            ["version"] = "1.0",
            ["added_tokens"] = added,
            ["normalizer"] = new JObject
            {
                ["type"] = "Sequence",
                ["normalizers"] = new JArray(
                    new JObject { ["type"] = "Prepend", ["prepend"] = Sp },
                    new JObject { ["type"] = "Replace", ["pattern"] = new JObject { ["String"] = " " }, ["content"] = Sp }),
            },
            ["pre_tokenizer"] = null,
            ["post_processor"] = new JObject
            {
                ["type"] = "TemplateProcessing",
                ["single"] = new JArray(
                    new JObject { ["SpecialToken"] = new JObject { ["id"] = "<s>", ["type_id"] = 0 } },
                    new JObject { ["Sequence"] = new JObject { ["id"] = "A", ["type_id"] = 0 } }),
            },
            ["decoder"] = new JObject
            {
                ["type"] = "Sequence",
                ["decoders"] = new JArray(
                    new JObject { ["type"] = "Replace", ["pattern"] = new JObject { ["String"] = Sp }, ["content"] = " " },
                    new JObject { ["type"] = "ByteFallback" },
                    new JObject { ["type"] = "Fuse" },
                    new JObject { ["type"] = "Strip", ["content"] = " ", ["start"] = 1, ["stop"] = 0 }),
            },
            ["model"] = new JObject
            {
                ["type"] = "BPE", ["dropout"] = null, ["unk_token"] = "<unk>", ["continuing_subword_prefix"] = null,
                ["end_of_word_suffix"] = null, ["fuse_unk"] = true, ["byte_fallback"] = true,
                ["vocab"] = vocab, ["merges"] = merges,
            },
        };
        var path = Path.Combine(NewDir("llama"), "tokenizer.json");
        File.WriteAllText(path, json.ToString());
        return path;
    }

    [Fact(Timeout = 60000)]
    public async Task LlamaTokenizerJson_AppliesNormalizerAndByteFallback()
    {
        await Task.Yield();
        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(WriteLlamaTokenizerJson());

        // HF llama-tokenizer: "Hello world!" -> <s> ▁Hello ▁world !, "Hello  world" -> <s> ▁Hello ▁ ▁world,
        // "tabs\tand\n" -> <s> ▁tabs <0x09> and <0x0A> (byte pieces, never <unk>).
        Assert.Equal(new List<string> { "<s>", Sp + "Hello", Sp + "world", "!" }, tokenizer.Encode("Hello world!").Tokens);
        Assert.Equal(new List<string> { "<s>", Sp + "Hello", Sp, Sp + "world" }, tokenizer.Encode("Hello  world").Tokens);
        Assert.Equal(new List<string> { "<s>", Sp + "tabs", "<0x09>", "and", "<0x0A>" }, tokenizer.Encode("tabs\tand\n").Tokens);
        Assert.Equal(new List<string> { "<s>", Sp, "<0xC3>", "<0xA9>" }, tokenizer.Encode("é").Tokens);

        var vocab = LlamaVocab();
        var ids = tokenizer.Encode("tabs\tand\n").TokenIds;
        Assert.Equal(new List<int> { 1, Id(vocab, Sp + "tabs"), 3 + 0x09, Id(vocab, "and"), 3 + 0x0A }, ids);
        Assert.DoesNotContain(0, ids);
    }

    [Fact(Timeout = 60000)]
    public async Task LlamaTokenizerJson_DecodersRoundTrip_AndOffsetsFollowTheNormalizer()
    {
        await Task.Yield();
        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(WriteLlamaTokenizerJson());

        foreach (var text in new[] { "Hello world!", "Hello  world", "tabs\tand\n", "é" })
            Assert.Equal(text, tokenizer.Decode(tokenizer.Encode(text).TokenIds));

        // HF: [(0,0),(0,5),(5,11),(11,12)] — "▁world" covers the space it replaced, the prepended "▁" none.
        Assert.Equal(
            new List<(int, int)> { (0, 0), (0, 5), (5, 11), (11, 12) },
            tokenizer.Encode("Hello world!", new EncodingOptions { ReturnOffsets = true }).Offsets);

        // A BOS-only template reserves one position under truncation.
        Assert.Equal(3, tokenizer.Encode("Hello world!", new EncodingOptions { Truncation = true, MaxLength = 3 }).TokenIds.Count);
    }

    [Fact(Timeout = 120000)]
    public async Task LlamaDirectoryWithTokenizerModel_LoadsTheSentencePieceModel()
    {
        await Task.Yield();
        var dir = NewDir("llama-spm");
        const string resource = "AiDotNet.Tokenization.megatron-gpt-256k.model.gz";
        using (var compressed = AiDotNet.Helpers.EmbeddedData.Open(resource) ?? throw new InvalidDataException(resource))
        using (var gzip = new GZipStream(compressed, CompressionMode.Decompress))
        using (var file = File.Create(Path.Combine(dir, "tokenizer.model")))
            gzip.CopyTo(file);
        File.WriteAllText(Path.Combine(dir, "tokenizer_config.json"), new JObject { ["tokenizer_class"] = "LlamaTokenizer" }.ToString());

        var tokenizer = HuggingFaceTokenizerLoader.LoadFromDirectory(dir);
        var spm = Assert.IsType<SentencePieceModelTokenizer>(tokenizer);

        // The slow LlamaTokenizer: BOS (add_bos_token defaults to true), then sp_model.encode(text).
        const string text = "Hello world!";
        Assert.InRange(spm.Model.BosId, 0, spm.Model.Count - 1);
        var expected = new List<int> { spm.Model.BosId };
        expected.AddRange(spm.Model.Encode(text));
        Assert.Equal(expected, tokenizer.Encode(text).TokenIds);
    }

    // ---------------------------------------------------------------- T5 tokenizer.json (model section without "type")

    [Fact(Timeout = 60000)]
    public async Task T5TokenizerJson_WithoutModelType_LoadsAsUnigram()
    {
        await Task.Yield();
        var pieces = new (string Piece, double Score)[]
        {
            ("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0), (Sp + "Hello", -1.0), (Sp + "world", -1.5), ("!", -2.0),
            (Sp, -3.0), ("H", -6.0), ("e", -6.0), ("l", -6.0), ("o", -6.0), ("w", -6.0), ("r", -6.0), ("d", -6.0),
        };
        var json = new JObject
        {
            ["version"] = "1.0",
            ["added_tokens"] = new JArray(new[] { "<pad>", "</s>", "<unk>" }.Select((t, i) => new JObject
            {
                ["id"] = i, ["content"] = t, ["single_word"] = false, ["lstrip"] = false, ["rstrip"] = false,
                ["normalized"] = false, ["special"] = true,
            })),
            ["normalizer"] = null,
            ["pre_tokenizer"] = new JObject
            {
                ["type"] = "Sequence",
                ["pretokenizers"] = new JArray(
                    new JObject { ["type"] = "WhitespaceSplit" },
                    new JObject { ["type"] = "Metaspace", ["replacement"] = Sp, ["prepend_scheme"] = "always", ["split"] = true }),
            },
            ["post_processor"] = new JObject
            {
                ["type"] = "TemplateProcessing",
                ["single"] = new JArray(
                    new JObject { ["Sequence"] = new JObject { ["id"] = "A", ["type_id"] = 0 } },
                    new JObject { ["SpecialToken"] = new JObject { ["id"] = "</s>", ["type_id"] = 0 } }),
            },
            ["decoder"] = new JObject { ["type"] = "Metaspace", ["replacement"] = Sp, ["prepend_scheme"] = "always", ["split"] = true },
            // The official t5-small/tokenizer.json model section: no "type" key.
            ["model"] = new JObject
            {
                ["unk_id"] = 2,
                ["vocab"] = new JArray(pieces.Select(p => new JArray(p.Piece, p.Score))),
            },
        };
        var path = Path.Combine(NewDir("t5"), "tokenizer.json");
        File.WriteAllText(path, json.ToString());

        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(path);

        Assert.IsType<UnigramTokenizer>(tokenizer);
        // HF t5-small: "Hello world!" -> ▁Hello ▁world ! </s>.
        Assert.Equal(new List<int> { 3, 4, 5, 1 }, tokenizer.Encode("Hello world!").TokenIds);
    }

    [Fact(Timeout = 60000)]
    public async Task TokenizerJson_WithoutModelType_VocabObjectWithoutWordPieceFields_LoadsAsWordLevel()
    {
        await Task.Yield();
        // tokenizers deserializes an untagged model whose vocab is an object without WordPiece fields as WordLevel:
        // whole words map to ids (no ## subword splitting), unknown words to unk_token.
        var json = new JObject
        {
            ["version"] = "1.0",
            ["added_tokens"] = new JArray(),
            ["normalizer"] = null,
            ["pre_tokenizer"] = new JObject { ["type"] = "Whitespace" },
            ["post_processor"] = null,
            ["decoder"] = null,
            ["model"] = new JObject
            {
                ["vocab"] = new JObject { ["[UNK]"] = 0, ["hello"] = 1, ["world"] = 2, ["!"] = 3, ["hell"] = 4 },
                ["unk_token"] = "[UNK]",
            },
        };
        var path = Path.Combine(NewDir("wordlevel"), "tokenizer.json");
        File.WriteAllText(path, json.ToString());

        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(path);

        Assert.Equal(new List<int> { 1, 2, 3 }, tokenizer.Encode("hello world!").TokenIds);
        Assert.Equal(new List<int> { 0, 2 }, tokenizer.Encode("hellos world").TokenIds);
    }

    // ---------------------------------------------------------------- review follow-ups

    private string WriteCharBpeJson(string name, JObject vocab, JArray merges, JToken normalizer, JToken decoder, bool fuseUnk)
    {
        var json = new JObject
        {
            ["version"] = "1.0",
            ["added_tokens"] = new JArray(),
            ["normalizer"] = normalizer,
            ["pre_tokenizer"] = null,
            ["post_processor"] = null,
            ["decoder"] = decoder,
            ["model"] = new JObject
            {
                ["type"] = "BPE", ["unk_token"] = "<unk>", ["fuse_unk"] = fuseUnk, ["byte_fallback"] = false,
                ["vocab"] = vocab, ["merges"] = merges,
            },
        };
        var path = Path.Combine(NewDir(name), "tokenizer.json");
        File.WriteAllText(path, json.ToString());
        return path;
    }

    [Fact(Timeout = 60000)]
    public async Task FuseUnk_EmitsTheUnknownToken_NotTheFusedRawText()
    {
        await Task.Yield();
        // tokenizers BPE with fuse_unk: "ab" with no merges and no "a"/"b" pieces is ONE <unk> (id 0), never "ab" (id 1).
        var path = WriteCharBpeJson("fuse", new JObject { ["<unk>"] = 0, ["ab"] = 1, ["c"] = 2 }, new JArray(), JValue.CreateNull(), JValue.CreateNull(), true);
        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(path);

        var result = tokenizer.Encode("abc", new EncodingOptions { ReturnOffsets = true });
        Assert.Equal(new List<int> { 0, 2 }, result.TokenIds);
        Assert.Equal(new List<(int, int)> { (0, 2), (2, 3) }, result.Offsets);
    }

    [Fact(Timeout = 60000)]
    public async Task DecoderSequence_ByteLevelThenReplace_RunsBothStages()
    {
        await Task.Yield();
        var vocab = ByteLevelVocab();
        var json = JObject.Parse(File.ReadAllText(WriteGpt2TokenizerJson()));
        json["decoder"] = new JObject
        {
            ["type"] = "Sequence",
            ["decoders"] = new JArray(
                new JObject { ["type"] = "ByteLevel" },
                new JObject { ["type"] = "Replace", ["pattern"] = new JObject { ["String"] = "world" }, ["content"] = "there" }),
        };
        var path = Path.Combine(NewDir("bytelevel-replace"), "tokenizer.json");
        File.WriteAllText(path, json.ToString());

        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(path);
        Assert.Equal("Hello there!", tokenizer.Decode(new List<int> { Id(vocab, "Hello"), Id(vocab, G + "world"), Id(vocab, "!") }));
    }

    [Fact(Timeout = 60000)]
    public async Task Truncation_MaxLengthBelowTheSpecialTokens_IsRejected()
    {
        await Task.Yield();
        var vocab = new Vocabulary("[UNK]");
        vocab.AddTokens(new[] { "[PAD]", "[CLS]", "[SEP]", "[MASK]", "hello" });
        var bert = new WordPieceTokenizer(vocab, SpecialTokens.Bert());

        // tokenizers: TruncationError::MaxLengthTooLow rather than a sequence longer than max_length.
        Assert.Throws<ArgumentException>(() => bert.Encode("", new EncodingOptions { Truncation = true, MaxLength = 1 }));
        Assert.Throws<ArgumentException>(() => bert.Encode("hello", new EncodingOptions { Truncation = true, MaxLength = 1 }));
        Assert.Equal(2, bert.Encode("hello", new EncodingOptions { Truncation = true, MaxLength = 2 }).TokenIds.Count);
    }

    [Fact(Timeout = 60000)]
    public async Task Offsets_InputContainingTheBosText_KeepItsOwnSpan()
    {
        await Task.Yield();
        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(WriteLlamaTokenizerJson());

        // HF: the template's BOS is (0,0); the literal "<s>" of the input keeps (0,3).
        var result = tokenizer.Encode("<s>", new EncodingOptions { ReturnOffsets = true });
        Assert.Equal(new List<string> { "<s>", "<s>" }, result.Tokens);
        Assert.Equal(new List<(int, int)> { (0, 0), (0, 3) }, result.Offsets);
    }

    [Fact(Timeout = 60000)]
    public async Task Offsets_UnknownWordAndStrippedAccent_CoverTheirSourceText()
    {
        await Task.Yield();
        var vocab = new Vocabulary("[UNK]");
        vocab.AddTokens(new[] { "[PAD]", "[CLS]", "[SEP]", "[MASK]", "hello", "e" });
        var bert = new WordPieceTokenizer(vocab, SpecialTokens.Bert());
        var options = new EncodingOptions { AddSpecialTokens = false, ReturnOffsets = true };

        // HF bert-base-uncased: [UNK] covers the word it replaced, and a stripped accent stays in its letter's span.
        var unknown = bert.Encode("xyz hello", options);
        Assert.Equal(new List<string> { "[UNK]", "hello" }, unknown.Tokens);
        Assert.Equal(new List<(int, int)> { (0, 3), (4, 9) }, unknown.Offsets);

        var accent = bert.Encode("e\u0301", options);
        Assert.Equal(new List<string> { "e" }, accent.Tokens);
        Assert.Equal(new List<(int, int)> { (0, 2) }, accent.Offsets);
    }

    [Fact(Timeout = 60000)]
    public async Task Normalizers_ZeroLengthReplace_SupplementaryLowercase_AndHangulNfc()
    {
        await Task.Yield();
        var vocab = new JObject { ["<unk>"] = 0, ["x"] = 1, ["a"] = 2, ["\U00010428"] = 3, ["\uAC00"] = 4 };
        var normalizer = new JObject
        {
            ["type"] = "Sequence",
            ["normalizers"] = new JArray(
                new JObject { ["type"] = "Replace", ["pattern"] = new JObject { ["Regex"] = "^" }, ["content"] = "x" },
                new JObject { ["type"] = "Lowercase" },
                new JObject { ["type"] = "NFC" }),
        };
        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(
            WriteCharBpeJson("normalizers", vocab, new JArray(), normalizer, JValue.CreateNull(), false));

        // Replace "^" -> "x" inserts at the start; U+10400 lowercases to U+10428; U+1100 U+1161 composes to U+AC00.
        Assert.Equal(new List<int> { 1, 2 }, tokenizer.Encode("a").TokenIds);
        Assert.Equal(new List<int> { 1, 3 }, tokenizer.Encode("\U00010400").TokenIds);
        Assert.Equal(new List<int> { 1, 4 }, tokenizer.Encode("\u1100\u1161").TokenIds);
    }

    [Theory(Timeout = 60000)]
    [InlineData("MergedWithPrevious", "-|ab-|-|c-|d")]
    [InlineData("MergedWithNext", "-ab|-|-c|-d")]
    [InlineData("Isolated", "-|ab|-|-|c|-|d")]
    [InlineData("Contiguous", "-|ab|--|c|-|d")]
    [InlineData("Removed", "ab|c|d")]
    public async Task SplitOnAString_CutsAsTheTokenizersLibrary(string behavior, string words)
    {
        await Task.Yield();
        // Every pair merges, so the tokens are the words themselves. Expected values: tokenizers' Split on "-ab--c-d".
        var expected = words.Split('|');
        var vocab = new JObject { ["<unk>"] = 0 };
        var merges = new JArray();
        foreach (var word in expected)
            for (int end = 1; end <= word.Length; end++)
            {
                if (vocab[word.Substring(end - 1, 1)] is null) vocab[word.Substring(end - 1, 1)] = vocab.Count;
                if (end == 1 || vocab[word.Substring(0, end)] is not null) continue;
                vocab[word.Substring(0, end)] = vocab.Count;
                merges.Add(new JArray(word.Substring(0, end - 1), word.Substring(end - 1, 1)));
            }
        string path = WriteCharBpeJson("split-" + behavior, vocab, merges, JValue.CreateNull(), JValue.CreateNull(), false);
        var json = JObject.Parse(File.ReadAllText(path));
        json["pre_tokenizer"] = new JObject
        {
            ["type"] = "Split", ["pattern"] = new JObject { ["String"] = "-" }, ["behavior"] = behavior, ["invert"] = false,
        };
        File.WriteAllText(path, json.ToString());
        Assert.Equal(expected, HuggingFaceTokenizerLoader.LoadFromTokenizerJson(path).Encode("-ab--c-d").Tokens);
    }

    [Theory(Timeout = 60000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ClipSuffix_IsPartOfTheLastSymbolBeforeMerging(bool byteLevel)
    {
        await Task.Yield();
        // The published CLIP vocabulary distinguishes "a" (64) from word-final "a</w>" (320).
        var vocab = new JObject { ["<unk>"] = 0, ["a"] = 64, ["a</w>"] = 320, ["d</w>"] = 323, ["ad</w>"] = 500 };
        var path = WriteCharBpeJson("clip", vocab, new JArray("a d</w>"), JValue.CreateNull(), JValue.CreateNull(), false);
        var json = JObject.Parse(File.ReadAllText(path));
        var stages = new JArray(new JObject
        {
            ["type"] = "Split", ["pattern"] = new JObject { ["Regex"] = @"\p{L}+" }, ["behavior"] = "Removed", ["invert"] = true,
        });
        if (byteLevel)
            stages.Add(new JObject { ["type"] = "ByteLevel", ["add_prefix_space"] = false, ["use_regex"] = false });
        json["pre_tokenizer"] = new JObject { ["type"] = "Sequence", ["pretokenizers"] = stages };
        var model = Assert.IsType<JObject>(json["model"]);
        model["end_of_word_suffix"] = "</w>";
        File.WriteAllText(path, json.ToString());

        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(path);
        var result = tokenizer.Encode("a ad", new EncodingOptions { ReturnOffsets = true });
        Assert.Equal(new[] { 320, 500 }, result.TokenIds);
        Assert.Equal(new[] { (0, 1), (2, 4) }, result.Offsets);
    }

    /// <summary>The end-of-word marker becomes a space for CLIP and through a BPEDecoder. Any other decoder leaves it.</summary>
    [Theory(Timeout = 60000)]
    [InlineData("{\"type\":\"Fuse\"}", "a</w>ad</w>")]
    [InlineData("{\"type\":\"BPEDecoder\",\"suffix\":\"</w>\"}", "a ad")]
    [InlineData("{\"type\":\"ByteLevel\"}", "a ad")]
    public async Task EndOfWordMarker_IsDecodedByTheFilesDecoders(string decoder, string expected)
    {
        await Task.Yield();
        var vocab = new JObject { ["<unk>"] = 0, ["a</w>"] = 1, ["ad</w>"] = 2 };
        var path = WriteCharBpeJson("suffix-decoder", vocab, new JArray(), JValue.CreateNull(), JValue.CreateNull(), false);
        var json = JObject.Parse(File.ReadAllText(path));
        json["decoder"] = JObject.Parse(decoder);
        Assert.IsType<JObject>(json["model"])["end_of_word_suffix"] = "</w>";
        File.WriteAllText(path, json.ToString());
        Assert.Equal(expected, HuggingFaceTokenizerLoader.LoadFromTokenizerJson(path).Decode(new List<int> { 1, 2 }));
    }

    [Fact(Timeout = 60000)]
    public async Task SplitSequence_RefinesEachSpanWithoutCrossBoundaryMerges()
    {
        await Task.Yield();
        var vocab = new JObject
        {
            ["<unk>"] = 0, ["a"] = 1, ["b"] = 2, ["1"] = 3, ["2"] = 4, ["-"] = 5,
            ["ab"] = 6, ["ab1"] = 7, ["ab12"] = 8, ["12"] = 9,
        };
        var path = WriteCharBpeJson("split-sequence", vocab, new JArray("a b", "ab 1", "ab1 2", "1 2"),
            JValue.CreateNull(), JValue.CreateNull(), false);
        var json = JObject.Parse(File.ReadAllText(path));
        json["pre_tokenizer"] = new JObject
        {
            ["type"] = "Sequence",
            ["pretokenizers"] = new JArray(
                new JObject { ["type"] = "Split", ["pattern"] = new JObject { ["String"] = "-" }, ["behavior"] = "Isolated" },
                new JObject { ["type"] = "Split", ["pattern"] = new JObject { ["Regex"] = "[A-Za-z]+|[0-9]" }, ["behavior"] = "Isolated" }),
        };
        File.WriteAllText(path, json.ToString());

        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(path);
        var result = tokenizer.Encode("ab12-ab", new EncodingOptions { ReturnOffsets = true });
        Assert.Equal(new[] { "ab", "1", "2", "-", "ab" }, result.Tokens);
        Assert.Equal(new[] { (0, 2), (2, 3), (3, 4), (4, 5), (5, 7) }, result.Offsets);
    }

    [Fact(Timeout = 60000)]
    public async Task Unigram_NormalizationAndByteFallback_PreserveOffsetsAndDecodeInSequence()
    {
        await Task.Yield();
        var metaspace = new JObject { ["type"] = "Metaspace", ["replacement"] = Sp, ["prepend_scheme"] = "always", ["split"] = true };
        var json = new JObject
        {
            ["normalizer"] = new JObject { ["type"] = "Replace", ["pattern"] = new JObject { ["String"] = "x" }, ["content"] = "a" },
            ["pre_tokenizer"] = metaspace,
            ["decoder"] = new JObject
            {
                ["type"] = "Sequence", ["decoders"] = new JArray(new JObject { ["type"] = "ByteFallback" }, metaspace.DeepClone()),
            },
            ["model"] = new JObject
            {
                ["type"] = "Unigram", ["unk_id"] = 0, ["byte_fallback"] = true,
                ["vocab"] = new JArray(new JArray("<unk>", 0), new JArray("a", -1), new JArray("x", -1),
                    new JArray(Sp, -1), new JArray("<0xC3>", -1), new JArray("<0xA9>", -1)),
            },
        };
        var path = Path.Combine(NewDir("unigram-offsets"), "tokenizer.json");
        File.WriteAllText(path, json.ToString());

        // tokenizers fuses the adjacent unknowns before byte fallback. Each of the four bytes covers both characters.
        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(path);
        var result = tokenizer.Encode("xéé x", new EncodingOptions { ReturnOffsets = true });
        Assert.Equal(new[] { 3, 1, 4, 5, 4, 5, 3, 1 }, result.TokenIds);
        Assert.Equal(new[] { (0, 1), (0, 1), (1, 3), (1, 3), (1, 3), (1, 3), (3, 4), (4, 5) }, result.Offsets);
        Assert.Equal("aéé a", tokenizer.Decode(result.TokenIds));
    }

    [Theory(Timeout = 60000)]
    [InlineData(0, true, true)]
    [InlineData(2, true, false)]
    [InlineData(3, true, false)]
    [InlineData(0, false, false)]
    public async Task Precompiled_RequiresAddressableZeroTerminatedReplacements(int offset, bool terminated, bool valid)
    {
        await Task.Yield();
        // A one-rule SentencePiece trie. From the root, 'x' visits unit 1, whose leaf value is in unit 2.
        var units = new uint[] { 12, ('x' ^ 1u) << 10, 'x' | (1u << 8) | (3u << 10), (1u << 31) | (uint)offset };
        var map = new byte[16 + (terminated ? 2 : 1)];
        Buffer.BlockCopy(units, 0, map, 0, 16);
        map[16] = (byte)'a';
        var normalizer = new JObject { ["type"] = "Precompiled", ["precompiled_charsmap"] = Convert.ToBase64String(map) };
        var path = WriteCharBpeJson("charsmap", new JObject { ["<unk>"] = 0, ["a"] = 1 }, new JArray(), normalizer, JValue.CreateNull(), false);
        var tokenizer = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(path);
        if (valid)
            Assert.Equal(new[] { 1 }, tokenizer.Encode("x").TokenIds);
        else
            Assert.Throws<InvalidDataException>(() => tokenizer.Encode("x"));
    }

    [Fact(Timeout = 60000)]
    public async Task UnsupportedOrInvalidStages_AreRejected_NotSilentlyDropped()
    {
        await Task.Yield();
        var vocab = new JObject { ["<unk>"] = 0, ["a"] = 1 };
        var precompiled = new JObject { ["type"] = "Precompiled", ["precompiled_charsmap"] = "" };
        // The stage is supported, but an empty character map is damaged.
        Assert.Throws<InvalidDataException>(() => HuggingFaceTokenizerLoader.LoadFromTokenizerJson(
            WriteCharBpeJson("precompiled", vocab, new JArray(), precompiled, JValue.CreateNull(), false)));

        var badRegex = new JObject { ["type"] = "Replace", ["pattern"] = new JObject { ["Regex"] = "(" }, ["content"] = "" };
        Assert.Throws<NotSupportedException>(() => HuggingFaceTokenizerLoader.LoadFromTokenizerJson(
            WriteCharBpeJson("bad-regex", vocab, new JArray(), badRegex, JValue.CreateNull(), false)));

        var ctc = new JObject { ["type"] = "CTC" };
        Assert.Throws<NotSupportedException>(() => HuggingFaceTokenizerLoader.LoadFromTokenizerJson(
            WriteCharBpeJson("ctc", vocab, new JArray(), JValue.CreateNull(), ctc, false)));

        // BertNormalizer is applied (lowercase), not dropped.
        var bertNormalizer = new JObject { ["type"] = "BertNormalizer", ["lowercase"] = true };
        var lowered = HuggingFaceTokenizerLoader.LoadFromTokenizerJson(
            WriteCharBpeJson("bert-normalizer", vocab, new JArray(), bertNormalizer, JValue.CreateNull(), false));
        Assert.Equal(new List<int> { 1 }, lowered.Encode("A").TokenIds);
    }

    [Fact(Timeout = 60000)]
    public async Task CacheCompleteness_TokenizerModelNextToMerges_IsNotComplete()
    {
        await Task.Yield();
        var dir = NewDir("cache");
        File.WriteAllText(Path.Combine(dir, "tokenizer_config.json"), "{}");
        File.WriteAllBytes(Path.Combine(dir, "tokenizer.model"), new byte[] { 0 });
        Assert.True(HuggingFaceTokenizerLoader.HasCompleteTokenizer(dir));

        // LoadFromDirectory would read vocab.json + merges.txt here, so the vocabulary is still missing.
        File.WriteAllText(Path.Combine(dir, "merges.txt"), "#version: 0.2");
        Assert.False(HuggingFaceTokenizerLoader.HasCompleteTokenizer(dir));
    }

    [Fact(Timeout = 60000)]
    public async Task MalformedModelConfig_KeepsTheEmptyFamilyFallback()
    {
        await Task.Yield();
        var dir = NewDir("bad-config");
        File.WriteAllText(Path.Combine(dir, "vocab.json"), ByteLevelVocab().ToString());
        File.WriteAllLines(Path.Combine(dir, "merges.txt"), new[] { "#version: 0.2" }.Concat(ByteLevelMerges));
        File.WriteAllText(Path.Combine(dir, "tokenizer_config.json"), "{}");
        File.WriteAllText(Path.Combine(dir, "config.json"), "{ not json");

        var tokenizer = HuggingFaceTokenizerLoader.LoadFromDirectory(dir);
        Assert.NotEmpty(tokenizer.Encode("Hello").TokenIds);
    }

    // ---------------------------------------------------------------- empty input

    [Fact(Timeout = 60000)]
    public async Task WordPiece_EmptyText_EncodesToClsSep()
    {
        await Task.Yield();
        var vocab = new Vocabulary("[UNK]");
        vocab.AddTokens(new[] { "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello" });
        ITokenizer bert = new WordPieceTokenizer(vocab, SpecialTokens.Bert());

        // HF bert-base-uncased: tokenizer("").input_ids == [101, 102], i.e. [CLS] [SEP].
        var expected = new List<int> { vocab.GetTokenId("[CLS]"), vocab.GetTokenId("[SEP]") };
        Assert.Equal(expected, bert.Encode("").TokenIds);
        Assert.Equal(new List<int> { 1, 1 }, bert.Encode("").AttentionMask);

        var batch = bert.EncodeBatch(new List<string> { "hello", "" });
        Assert.Equal(expected, batch[1].TokenIds);
        Assert.Empty(bert.Encode("", new EncodingOptions { AddSpecialTokens = false }).TokenIds);
    }
}

/// <summary>
/// CLIP's tokenizer gives the ids and texts of Hugging Face's <c>CLIPTokenizer</c>, however it is loaded: from vocab.json
/// and merges.txt, from a directory with them, and from tokenizer.json. The ids are those of OpenAI CLIP's published
/// vocabulary, of which the reference keeps the tokens and merges its 62 texts use
/// (<c>tools/reference-data/siglip_tokenizer_reference.py --clip</c>).
/// </summary>
public class ClipTokenizerReferenceTests
{
    private static JsonElement Reference()
    {
        const string name = "clip_tokenizer_reference.json";
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        string path = Path.Combine(dir.FullName, "Tokenization", "ReferenceData", name);
        while (!File.Exists(path))
        {
            dir = dir?.Parent ?? throw new FileNotFoundException(name);
            path = Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", "Tokenization", "ReferenceData", name);
        }
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static int[] Ids(JsonElement c, string name) => c.GetProperty(name).EnumerateArray().Select(e => e.GetInt32()).ToArray();

    /// <summary>A vocabulary whose words don't end in CLIP's marker is not CLIP's: its words are looked up as they are.</summary>
    [Fact(Timeout = 120000)]
    public async Task AVocabularyWithoutTheMarker_KeepsItsWords()
    {
        await Task.Yield();
        string folder = Path.Combine(Path.GetTempPath(), "clip-tokenizer-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            string vocab = Path.Combine(folder, "vocab.json"), merges = Path.Combine(folder, "merges.txt");
            File.WriteAllText(vocab, "{\"<|startoftext|>\":0,\"<|endoftext|>\":1,\"c\":2,\"a\":3,\"t\":4,\"ca\":5,\"cat\":6}");
            File.WriteAllLines(merges, new[] { "#version: 0.2", "c a", "ca t" });
            var ids = ClipTokenizerFactory.FromPretrained(vocab, merges).Encode("cat cat").TokenIds;
            Assert.Equal(new[] { 0, 6, 6 }, ids);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    /// <summary>Special tokens the configuration names replace CLIP's own; the others stay CLIP's.</summary>
    [Fact(Timeout = 120000)]
    public async Task ConfiguredSpecialTokens_AreUsed()
    {
        await Task.Yield();
        string folder = Path.Combine(Path.GetTempPath(), "clip-tokenizer-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            File.WriteAllText(Path.Combine(folder, "vocab.json"),
                "{\"[START]\":0,\"[STOP]\":1,\"[FILL]\":2,\"<|endoftext|>\":3,\"c\":4,\"a\":5,\"t</w>\":6,\"at</w>\":7,\"cat</w>\":8,\"[PICTURE]\":9}");
            File.WriteAllLines(Path.Combine(folder, "merges.txt"), new[] { "#version: 0.2", "a t</w>", "c at</w>" });
            File.WriteAllText(Path.Combine(folder, "tokenizer_config.json"),
                "{\"tokenizer_class\":\"CLIPTokenizer\",\"bos_token\":\"[START]\",\"eos_token\":\"[STOP]\",\"pad_token\":\"[FILL]\","
                + "\"additional_special_tokens\":[\"[PICTURE]\"]}");
            var tokenizer = HuggingFaceTokenizerLoader.LoadFromDirectory(folder);
            Assert.Equal(new[] { 0, 8, 9, 8, 1 }, tokenizer.Encode("cat[PICTURE]cat").TokenIds);
            Assert.Equal(new[] { 0, 8, 1, 2, 2 }, tokenizer.Encode("cat", new EncodingOptions { Padding = true, MaxLength = 5 }).TokenIds);
            Assert.Equal("<|endoftext|>", tokenizer.SpecialTokens.UnkToken);
            Assert.Equal("cat cat", tokenizer.Decode(new List<int> { 0, 8, 8, 1 }));
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Fact]
    public void ExplicitClipFiles_RestoreTheirWordEndsWithoutAccessToTheOriginalPaths()
    {
        var reference = Reference();
        string folder = Path.Combine(Path.GetTempPath(), "clip-tokenizer-" + Guid.NewGuid().ToString("N"));
        string rules = Path.Combine(folder, "rules");
        Directory.CreateDirectory(rules);
        byte[] saved;
        try
        {
            string vocab = Path.Combine(folder, "tokens.json");
            string merges = Path.Combine(rules, "pairs.txt");
            File.WriteAllText(vocab, reference.GetProperty("vocab").GetRawText());
            File.WriteAllLines(merges, reference.GetProperty("merges").EnumerateArray().Select(m => m.GetString() ?? ""));
            // Loading the pair must never select another tokenizer just because the directory contains it.
            File.WriteAllText(Path.Combine(folder, "tokenizer.json"), "unrelated");
            saved = TokenizerState.From(ClipTokenizerFactory.FromPretrained(vocab, merges)).ToBytes();
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }

        var restored = TokenizerState.FromBytes(saved).ToTokenizer();
        foreach (var c in reference.GetProperty("cases").EnumerateArray())
        {
            var expected = Ids(c, "ids");
            Assert.Equal(expected, restored.Encode(c.GetProperty("text").GetString() ?? "").TokenIds);
            Assert.Equal(c.GetProperty("decoded").GetString(), restored.Decode(expected.ToList()));
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData("factory")]
    [InlineData("directory")]
    [InlineData("tokenizer.json")]
    public async Task EveryCase_MatchesHuggingFace(string source)
    {
        await Task.Yield();
        var reference = Reference();
        string folder = Path.Combine(Path.GetTempPath(), "clip-tokenizer-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            string vocab = Path.Combine(folder, "vocab.json"), merges = Path.Combine(folder, "merges.txt");
            if (source == "tokenizer.json")
            {
                File.WriteAllText(Path.Combine(folder, "tokenizer.json"), reference.GetProperty("tokenizer_json").GetRawText());
            }
            else
            {
                File.WriteAllText(vocab, reference.GetProperty("vocab").GetRawText());
                File.WriteAllLines(merges, new[] { "#version: 0.2" }.Concat(reference.GetProperty("merges").EnumerateArray().Select(m => m.GetString() ?? "")));
            }
            File.WriteAllText(Path.Combine(folder, "tokenizer_config.json"),
                "{\"tokenizer_class\":\"CLIPTokenizer\",\"bos_token\":\"<|startoftext|>\",\"eos_token\":\"<|endoftext|>\","
                + "\"unk_token\":\"<|endoftext|>\",\"pad_token\":\"<|endoftext|>\"}");

            ITokenizer tokenizer = source == "factory"
                ? ClipTokenizerFactory.FromPretrained(vocab, merges)
                : HuggingFaceTokenizerLoader.LoadFromDirectory(folder);
            var options = ClipTokenizerFactory.GetDefaultEncodingOptions();
            var cases = reference.GetProperty("cases").EnumerateArray().ToList();
            Assert.True(cases.Count >= 50);
            Assert.Contains(cases, c => c.GetProperty("ids").GetArrayLength() > 77);
            foreach (var c in cases)
            {
                string text = c.GetProperty("text").GetString() ?? "";
                var expected = Ids(c, "ids");
                Assert.Equal(expected, tokenizer.Encode(text).TokenIds);
                var padded = tokenizer.Encode(text, options);
                Assert.Equal(Ids(c, "ids77"), padded.TokenIds);
                Assert.Equal(Ids(c, "mask77"), padded.AttentionMask);
                Assert.Equal(c.GetProperty("decoded").GetString(), tokenizer.Decode(expected.ToList()));
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }
}

/// <summary>
/// A file of an earlier version, whose header lacks the marker, loads with the same weights and says that its CLIP token
/// ids change; a file of this version, or a model without CLIP's vocabulary, loads silently.
/// </summary>
[Collection("License")]
public class ClipTokenIdNoticeTests : IDisposable
{
    private const string Marker = ",\"clip_word_ends\":true";

    private readonly string? _license = Environment.GetEnvironmentVariable("AIDOTNET_LICENSE_KEY");
    private readonly string _folder = Path.Combine(Path.GetTempPath(), "clip-notice-" + Guid.NewGuid().ToString("N"));

    public ClipTokenIdNoticeTests()
    {
        Environment.SetEnvironmentVariable("AIDOTNET_LICENSE_KEY", LicenseTestSupport.ValidOfflineKey("clipnotice"));
        Directory.CreateDirectory(_folder);
    }

    public void Dispose()
    {
        Environment.SetEnvironmentVariable("AIDOTNET_LICENSE_KEY", _license);
        Directory.Delete(_folder, recursive: true);
    }

    [Theory(Timeout = 120000)]
    [InlineData(true, true, 1)]
    [InlineData(true, false, 0)]
    [InlineData(false, true, 0)]
    public async Task AnEarlierFile_LoadsAndGivesTheNotice(bool earlier, bool clipVocabulary, int notices)
    {
        await Task.Yield();
        using var saved = Network(null, seed: 1);
        string path = Save(saved, earlier);

        using var loaded = Network(Tokenizer(clipVocabulary), seed: 2);
        Assert.NotEqual(saved.GetParameters().ToArray(), loaded.GetParameters().ToArray());
        Assert.Equal(notices, NoticesDuring(() => loaded.LoadModel(path)));
        Assert.Equal(saved.GetParameters().ToArray(), loaded.GetParameters().ToArray());
    }

    [Theory(Timeout = 120000)]
    [InlineData(true, 1)]
    [InlineData(false, 0)]
    public async Task ThroughTheBuilder_TheConfiguredTokenizerCounts(bool earlier, int notices)
    {
        await Task.Yield();
        using var saved = Network(null, seed: 1);
        string path = Save(saved, earlier);
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
        builder.ConfigureTokenizer(Tokenizer(clipVocabulary: true));
        double[] weights = Array.Empty<double>();
        Assert.Equal(notices, NoticesDuring(() =>
            weights = Assert.IsType<TransformerEmbeddingNetwork<double>>(builder.LoadModel(path).Model).GetParameters().ToArray()));
        Assert.Equal(saved.GetParameters().ToArray(), weights);
    }

    private static TransformerEmbeddingNetwork<double> Network(ITokenizer? tokenizer, int seed)
    {
        var network = new TransformerEmbeddingNetwork<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: 8),
            new TransformerEmbeddingOptions { VocabSize = 16, EmbeddingDimension = 8, MaxSequenceLength = 8, NumLayers = 1, NumHeads = 2, FeedForwardDim = 16, Seed = seed },
            tokenizer);
        network.Predict(new Tensor<double>(new[] { 1, 8 }));
        var values = network.GetParameters();
        network.UpdateParameters(new Vector<double>(values.Select((v, i) => v + 0.001 * seed * (i % 7)).ToArray()));
        return network;
    }

    private string Save(TransformerEmbeddingNetwork<double> network, bool earlier)
    {
        string path = Path.Combine(_folder, "model.aimf");
        network.SaveModel(path);
        // Latin-1 maps every byte to one character and back. Spaces keep the header's length, and JSON ignores them.
        var latin = System.Text.Encoding.GetEncoding("ISO-8859-1");
        string content = latin.GetString(File.ReadAllBytes(path));
        int marker = content.IndexOf(Marker, StringComparison.Ordinal);
        Assert.True(marker > 0);
        if (earlier)
            File.WriteAllBytes(path, latin.GetBytes(content.Substring(0, marker) + new string(' ', Marker.Length) + content.Substring(marker + Marker.Length)));
        return path;
    }

    private ITokenizer Tokenizer(bool clipVocabulary)
    {
        string vocab = Path.Combine(_folder, "vocab.json"), merges = Path.Combine(_folder, "merges.txt");
        string end = clipVocabulary ? "</w>" : "";
        File.WriteAllText(vocab, "{\"<|startoftext|>\":0,\"<|endoftext|>\":1,\"a\":2,\"b" + end + "\":3,\"ab" + end + "\":4}");
        File.WriteAllLines(merges, new[] { "#version: 0.2", "a b" + end });
        return ClipTokenizerFactory.FromPretrained(vocab, merges);
    }

    private static int NoticesDuring(Action action)
    {
        var listener = new Listener();
        Trace.Listeners.Add(listener);
        try
        {
            action();
        }
        finally
        {
            Trace.Listeners.Remove(listener);
        }
        lock (listener.Messages) return listener.Messages.Count(m => m == ClipTokenIdNotice.Text);
    }

    private sealed class Listener : TraceListener
    {
        public List<string> Messages { get; } = new();

        public override void TraceEvent(TraceEventCache? eventCache, string source, TraceEventType eventType, int id, string? message)
        {
            lock (Messages) Messages.Add(message ?? "");
        }

        public override void Write(string? message)
        {
        }

        public override void WriteLine(string? message)
        {
        }
    }
}

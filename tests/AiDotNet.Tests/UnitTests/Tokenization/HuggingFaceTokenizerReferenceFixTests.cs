// Regression tests for #2947: tokenization against the Hugging Face transformers fast tokenizers. Each test
// writes a small tokenizer in the exact file layout of the cited checkpoint (roberta-base, gpt2,
// hf-internal-testing/llama-tokenizer, t5-small, bert-base-uncased) so the expected ids follow from the HF
// algorithm by hand.

using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Threading.Tasks;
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

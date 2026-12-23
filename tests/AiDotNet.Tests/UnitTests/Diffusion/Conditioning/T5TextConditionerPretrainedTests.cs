using System;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Specialized;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Conditioning;

/// <summary>
/// <see cref="T5TextConditionerOptions.Pretrained"/> with its own default model name. The T5 v1.1 repositories ship a
/// SentencePiece <c>spiece.model</c> and a <c>tokenizer_config.json</c> naming no tokenizer class -- no tokenizer.json,
/// vocab or merges -- and the loader looked for <c>vocab.txt</c>, so the default failed with "vocab.txt not found".
/// </summary>
/// <remarks>
/// The offline tests seed the cache with exactly what the hub serves for <c>google/t5-v1_1-base</c>: its
/// <c>spiece.model</c> is byte-identical to the t5-base model embedded for <see cref="T5TextTokenizer"/> (SHA-256
/// d60acb12...ea86), and its config is reproduced below. The download itself is covered by an opt-in network test.
/// </remarks>
public sealed class T5TextConditionerPretrainedTests : IDisposable
{
    private const string DefaultModel = "google/t5-v1_1-base";
    private readonly string _cacheDir = Path.Combine(Path.GetTempPath(), "aidotnet-t5-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_cacheDir)) Directory.Delete(_cacheDir, recursive: true);
    }

    /// <summary>Writes google/t5-v1_1-base's tokenizer files into a hub cache directory and returns that directory.</summary>
    private string SeedHubCache(string modelName, Action<JObject>? editConfig = null)
    {
        var dir = Path.Combine(_cacheDir, modelName.Replace("/", "--"));
        Directory.CreateDirectory(dir);
        const string resource = "AiDotNet.Tokenization.t5_spiece.model.gz";
        using (var compressed = AiDotNet.Helpers.EmbeddedData.Open(resource) ?? throw new InvalidDataException(resource))
        using (var gzip = new GZipStream(compressed, CompressionMode.Decompress))
        using (var file = File.Create(Path.Combine(dir, "spiece.model")))
            gzip.CopyTo(file);

        var config = new JObject
        {
            ["eos_token"] = "</s>",
            ["unk_token"] = "<unk>",
            ["pad_token"] = "<pad>",
            ["extra_ids"] = 100,
            ["additional_special_tokens"] = new JArray(Enumerable.Range(0, 100).Select(i => (object)$"<extra_id_{i}>").ToArray()),
            ["model_max_length"] = 512,
            ["name_or_path"] = "t5-small",
        };
        editConfig?.Invoke(config);
        File.WriteAllText(Path.Combine(dir, "tokenizer_config.json"), config.ToString());
        return dir;
    }

    [Fact(Timeout = 120000)]
    public async Task Pretrained_WithoutATokenizer_ReadsThePublishedOne()
    {
        await Task.Yield();
        var source = AiDotNet.ModelLoading.Pretrained.PretrainedSource.Safetensors(SeedHubCache(DefaultModel));
        var published = TextEncoderCheckpoint.Tokenizer(null, new T5TextConditionerOptions { Pretrained = source });
        Assert.Throws<FileNotFoundException>(() => new T5TextConditioner<float>(options: new T5TextConditionerOptions { Pretrained = source }));

        var conditioner = new T5TextConditioner<float>(published);

        // 32,000 SentencePiece pieces and T5's 100 sentinels.
        Assert.Equal(32100, conditioner.VocabSize);
        const string prompt = "A cat sitting on a couch";
        var expected = new T5TextTokenizer().Encode(prompt);
        var tokens = conditioner.Tokenize(prompt);
        Assert.Equal(new[] { 1, conditioner.MaxSequenceLength }, tokens.Shape.ToArray());
        var ids = tokens.ToArray().Select(v => (int)v).ToArray();
        Assert.Equal(expected, ids.Take(expected.Length).ToArray());
        Assert.Equal(1, expected[expected.Length - 1]); // </s>
        Assert.All(ids.Skip(expected.Length), id => Assert.Equal(0, id)); // <pad>
    }

    [Fact(Timeout = 120000)]
    public async Task AutoTokenizer_SentencePieceDirectory_MatchesReferenceT5Ids()
    {
        await Task.Yield();
        var dir = SeedHubCache(DefaultModel);
        Assert.True(AutoTokenizer.IsCached(DefaultModel, _cacheDir));

        var tokenizer = Assert.IsType<SentencePieceModelTokenizer>(AutoTokenizer.FromPretrained(dir));
        var reference = new T5TextTokenizer();
        foreach (var text in new[] { "Hello world", "Translate English to German: That is good.", "The <extra_id_0> walks in <extra_id_1> park", "naïve café — 3.14" })
            Assert.Equal(reference.Encode(text), tokenizer.Encode(text).TokenIds.ToArray());

        // transformers' T5Tokenizer: "Hello world" is [8774, 296, 1]; sentinels count down from 32099.
        Assert.Equal(new[] { 8774, 296, 1 }, tokenizer.Encode("Hello world").TokenIds.ToArray());
        Assert.Equal(new[] { 32099, 32000 }, tokenizer.ConvertTokensToIds(new() { "<extra_id_0>", "<extra_id_99>" }).ToArray());
        Assert.Equal("Hello world", tokenizer.Decode(tokenizer.Encode("Hello world").TokenIds));
    }

    /// <summary>
    /// Downloads the default model from the hub. Skipped by default so CI does not depend on hub
    /// availability; opt in with <c>AIDOTNET_RUN_NETWORK_TESTS=1</c>, as the CLIP conditioner's network test does.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task Pretrained_DownloadsTheEncoderFromTheHub()
    {
        await Task.Yield();
        if (Environment.GetEnvironmentVariable("AIDOTNET_RUN_NETWORK_TESTS") != "1")
            return;

        var conditioner = new T5TextConditioner<float>(options: new T5TextConditionerOptions
        {
            Pretrained = AiDotNet.ModelLoading.Pretrained.PretrainedSource.HuggingFace(DefaultModel).WithCacheDirectory(_cacheDir),
        });
        Assert.Equal(32100, conditioner.VocabSize);
        var expected = new T5TextTokenizer().Encode("A cat sitting on a couch");
        var ids = conditioner.Tokenize("A cat sitting on a couch").ToArray().Select(v => (int)v).Take(expected.Length);
        Assert.Equal(expected, ids.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task SentencePieceTokenizer_EmptyPromptTruncationAndDecode_MatchTransformers()
    {
        await Task.Yield();
        var tokenizer = Assert.IsType<SentencePieceModelTokenizer>(AutoTokenizer.FromPretrained(SeedHubCache(DefaultModel)));

        // transformers: T5Tokenizer("") is [1] -- the unconditional prompt is </s>, then padding.
        Assert.Equal(new[] { 1 }, tokenizer.Encode(string.Empty).TokenIds.ToArray());
        var padded = tokenizer.Encode(string.Empty, new AiDotNet.Tokenization.Models.EncodingOptions { Padding = true, MaxLength = 4 });
        Assert.Equal(new[] { 1, 0, 0, 0 }, padded.TokenIds.ToArray());
        Assert.Empty(tokenizer.Encode(string.Empty, new AiDotNet.Tokenization.Models.EncodingOptions { AddSpecialTokens = false }).TokenIds);

        // T5 adds one special token, so a 3-token budget holds "Hello world" and </s> whole; 2 truncates one piece.
        var options = new AiDotNet.Tokenization.Models.EncodingOptions { Truncation = true, MaxLength = 3 };
        Assert.Equal(new[] { 8774, 296, 1 }, tokenizer.Encode("Hello world", options).TokenIds.ToArray());
        options.MaxLength = 2;
        Assert.Equal(new[] { 8774, 1 }, tokenizer.Encode("Hello world", options).TokenIds.ToArray());

        // Sentinels are special: skipped when asked, kept otherwise. Kept control pieces are written as they are.
        Assert.Equal(string.Empty, tokenizer.Decode(new() { 32099 }, skipSpecialTokens: true));
        Assert.Equal("<extra_id_0>", tokenizer.Decode(new() { 32099 }, skipSpecialTokens: false));
        Assert.Equal("<pad></s>", tokenizer.Decode(new() { 0, 1 }, skipSpecialTokens: false));
        Assert.Equal("Hello world</s>", tokenizer.Decode(new() { 8774, 296, 1 }, skipSpecialTokens: false));
    }

    [Fact(Timeout = 120000)]
    public async Task SentencePieceTokenizer_GeneratedSentinelsAreSkippedWithoutBeingConfigured()
    {
        await Task.Yield();
        var model = new SentencePieceModel(ReadEmbeddedT5Model());
        var tokenizer = new SentencePieceModelTokenizer(
            model, AiDotNet.Tokenization.Models.SpecialTokens.T5(), extraIds: 100, appendEos: true);
        Assert.Equal(new[] { 32099 }, tokenizer.Encode("<extra_id_0>", new AiDotNet.Tokenization.Models.EncodingOptions { AddSpecialTokens = false }).TokenIds.ToArray());
        Assert.Equal(string.Empty, tokenizer.Decode(new() { 32099 }, skipSpecialTokens: true));
    }

    [Fact(Timeout = 120000)]
    public async Task SentencePieceTokenizer_KeepsAddedTokenIdsFromTheConfig()
    {
        await Task.Yield();
        // The decoder map numbers <task_a> 32100 and <task_b> 32101; additional_special_tokens lists <task_b> first.
        var dir = SeedHubCache(DefaultModel, config =>
        {
            config["additional_special_tokens"] = new JArray("<task_b>", "<task_a>");
            config["added_tokens_decoder"] = new JObject
            {
                ["32100"] = new JObject { ["content"] = "<task_a>", ["special"] = true },
                ["32101"] = new JObject { ["content"] = "<task_b>", ["special"] = true },
            };
        });
        var tokenizer = Assert.IsType<SentencePieceModelTokenizer>(AutoTokenizer.FromPretrained(dir));

        Assert.Equal(new[] { 32100, 32101, 32099 }, tokenizer.ConvertTokensToIds(new() { "<task_a>", "<task_b>", "<extra_id_0>" }).ToArray());
        Assert.Equal(new[] { 32101, 8774, 1 }, tokenizer.Encode("<task_b>Hello").TokenIds.ToArray());
        Assert.Equal("Hello", tokenizer.Decode(new() { 32101, 8774, 1 }));
    }

    [Theory(Timeout = 120000)]
    [InlineData("AlbertTokenizer")]
    [InlineData("XLNetTokenizer")]
    public async Task SentencePieceDirectory_WithANonT5Class_IsRejected(string tokenizerClass)
    {
        await Task.Yield();
        var dir = SeedHubCache("albert/albert-base-v2", config =>
        {
            config.Remove("extra_ids");
            config.Remove("additional_special_tokens");
            config["tokenizer_class"] = tokenizerClass;
            config["cls_token"] = "[CLS]";
            config["sep_token"] = "[SEP]";
        });
        var ex = Assert.Throws<NotSupportedException>(() => AutoTokenizer.FromPretrained(dir));
        Assert.Contains(tokenizerClass, ex.Message);
    }

    private static byte[] ReadEmbeddedT5Model()
    {
        const string resource = "AiDotNet.Tokenization.t5_spiece.model.gz";
        using var compressed = AiDotNet.Helpers.EmbeddedData.Open(resource) ?? throw new InvalidDataException(resource);
        using var gzip = new GZipStream(compressed, CompressionMode.Decompress);
        using var buffer = new MemoryStream();
        gzip.CopyTo(buffer);
        return buffer.ToArray();
    }
}

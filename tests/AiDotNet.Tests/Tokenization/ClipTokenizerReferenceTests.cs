using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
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
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using Xunit;

namespace AiDotNet.Tests.Tokenization;

/// <summary>
/// CLIP's tokenizer gives the ids and texts of Hugging Face's <c>CLIPTokenizer</c>, however it is loaded: from vocab.json
/// and merges.txt, from a directory with them, and from tokenizer.json. The ids are those of OpenAI CLIP's published
/// vocabulary, of which the reference keeps the tokens and merges its 62 texts use
/// (<c>tools/reference-data/clip_tokenizer_reference.py</c>).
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
        var latin = Encoding.GetEncoding("ISO-8859-1");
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

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tests.Helpers;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
using Xunit;

namespace AiDotNet.Tests.Tokenization;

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

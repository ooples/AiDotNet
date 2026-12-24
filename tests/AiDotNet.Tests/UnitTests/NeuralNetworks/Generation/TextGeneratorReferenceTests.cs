using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Serving.ContinuousBatching;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Interfaces;
using Moq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Generation;

/// <summary>
/// The shared text generator on a small Llama against Hugging Face's generate
/// (tools/reference-data/text_generation_reference.py): the same tokens, scores and log-probabilities for greedy and beam
/// search under every setting, and the same distribution to sample from.
/// </summary>
public class TextGeneratorReferenceTests
{
    private static readonly JsonElement Fixture = Load();

    private static JsonElement Load()
    {
        const string name = "text_generation_reference.json";
        string relative = Path.Combine("NeuralNetworks", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static double[] Numbers(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();
    private static int[] Ids(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static LlamaNetwork<double> Network() => Network<double>();

    private static LlamaNetwork<T> Network<T>()
    {
        var network = new LlamaNetwork<T>(AiDotNetEngine.Current, new List<LayerBase<T>>(), new LlamaConfiguration
        {
            VocabSize = 40, Hidden = 16, Layers = 2, Heads = 4, KeyValueHeads = 2, Intermediate = 32, RopeTheta = 10000, RmsEpsilon = 1e-5,
        });
        var state = Fixture.GetProperty("state");
        network.LoadTorchWeights((name, _) => Numbers(state.GetProperty(name)));
        return network;
    }

    private static LlamaDecodingState<T> State<T>(LlamaNetwork<T> network, int[] prompt, bool keepHidden = false)
    {
        var ids = new int[1, prompt.Length];
        for (int i = 0; i < prompt.Length; i++) ids[0, i] = prompt[i];
        return new LlamaDecodingState<T>(network, AiDotNetEngine.Current, network.Embed(ids), keepHidden: keepHidden);
    }

    private static TextGenerator Generator(IDecodingState state, TextDecoding decoding, int[] prompt) =>
        new(state, decoding, prompt, decoding.StopTokenIds, ids => string.Join(" ", ids), TextGenerator.RandomFor(decoding.Seed));

    public static IEnumerable<object[]> Cases() =>
        Fixture.GetProperty("cases").EnumerateArray().Select(c => new object[] { c.GetProperty("name").GetString() ?? string.Empty });

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task Search_MatchesTheReference(string name)
    {
        await Task.Yield();
        Search<double>(name, "sequences", 1e-9);
    }

    // The precision models usually run in, against the unchanged float32 classes.
    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task SearchInSinglePrecision_MatchesTheReference(string name)
    {
        await Task.Yield();
        Search<float>(name, "single", 1e-4);
    }

    private static void Search<T>(string name, string sequences, double tolerance)
    {
        var k = Fixture.GetProperty("cases").EnumerateArray().Single(c => c.GetProperty("name").GetString() == name);
        var settings = k.GetProperty("settings");
        double Setting(string key, double otherwise) => settings.TryGetProperty(key, out var v) ? v.GetDouble() : otherwise;
        var decoding = new TextDecoding
        {
            MaxNewTokens = (int)Setting("max_new_tokens", 0),
            MinNewTokens = (int)Setting("min_new_tokens", 0),
            BeamCount = (int)Setting("num_beams", 1),
            LengthPenalty = Setting("length_penalty", 1),
            StopBeamsEarly = settings.TryGetProperty("early_stopping", out var early) && early.GetBoolean(),
            RepetitionPenalty = Setting("repetition_penalty", 1),
            NoRepeatNGramSize = (int)Setting("no_repeat_ngram_size", 0),
            StopTokenIds = Ids(k.GetProperty("eos")),
            AlternativeTokenCount = 3,
        };
        var prompt = Ids(Fixture.GetProperty("prompt"));
        var expected = k.GetProperty(sequences).EnumerateArray().ToArray();

        var found = Generator(State(Network<T>(), prompt), decoding, prompt).Generate(expected.Length, s => string.Join(" ", s.Tokens));

        Assert.Equal(expected.Length, found.Count);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(Ids(expected[i].GetProperty("tokens")), found[i].Tokens);
            var log = Numbers(expected[i].GetProperty("log_probabilities"));
            for (int t = 0; t < log.Length; t++)
            {
                Assert.InRange(found[i].LogProbabilities[t], log[t] - tolerance, log[t] + tolerance);
                var others = found[i].Alternatives[t];
                Assert.Equal(3, others.Length);
                Assert.DoesNotContain(others, o => o.Id == found[i].Tokens[t]);
                Assert.Equal(others.OrderByDescending(o => o.LogProbability).Select(o => o.Id), others.Select(o => o.Id));
            }
            bool ended = decoding.StopTokenIds.Contains(found[i].Tokens[found[i].Tokens.Length - 1]);
            Assert.Equal(ended ? StopReason.EndOfSequence : StopReason.MaxLength, found[i].StopReason);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Sampling_DrawsFromTheReferenceDistribution()
    {
        await Task.Yield();
        var k = Fixture.GetProperty("sampling");
        var prompt = Ids(Fixture.GetProperty("prompt"));
        var written = Ids(k.GetProperty("written"));
        foreach (var warp in k.GetProperty("warps").EnumerateArray())
        {
            var decoding = new TextDecoding
            {
                Sample = true,
                Temperature = warp.GetProperty("temperature").GetDouble(),
                TopK = warp.GetProperty("top_k").GetInt32(),
                TopP = warp.GetProperty("top_p").GetDouble(),
                RepetitionPenalty = warp.GetProperty("repetition_penalty").GetDouble(),
                NoRepeatNGramSize = warp.GetProperty("no_repeat_ngram_size").GetInt32(),
            };
            var generator = Generator(new FixedState(Numbers(k.GetProperty("logits"))), decoding, prompt);
            var scores = Numbers(k.GetProperty("logits"));
            generator.Restrict(scores, written);
            generator.Warp(scores, keepAtLeast: 1);
            double max = scores.Max(), total = scores.Sum(v => Math.Exp(v - max));
            var expected = Numbers(warp.GetProperty("probabilities"));
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], Math.Exp(scores[i] - max) / total, 9);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Sampling_FollowsItsDistribution_AndItsSeed()
    {
        await Task.Yield();
        var logits = new[] { Math.Log(0.5), Math.Log(0.3), Math.Log(0.2) };
        int[] Draws(int seed) => Enumerable.Range(0, 1)
            .SelectMany(_ => Generator(new FixedState(logits), new TextDecoding { Sample = true, MaxNewTokens = 20000, Seed = seed }, Array.Empty<int>())
                .Generate(1, _ => string.Empty)[0].Tokens).ToArray();
        var first = Draws(5);
        Assert.Equal(first, Draws(5));
        Assert.NotEqual(first, Draws(6));
        // Five standard deviations of a share over 20000 draws are below 0.018.
        for (int id = 0; id < 3; id++) Assert.InRange(first.Count(t => t == id) / 20000.0 - Math.Exp(logits[id]), -0.018, 0.018);
    }

    [Fact(Timeout = 120000)]
    public async Task ParallelSamples_MatchEachRowReadOnItsOwn()
    {
        await Task.Yield();
        var network = Network();
        var prompt = Ids(Fixture.GetProperty("prompt"));
        int end = Ids(Fixture.GetProperty("cases")[0].GetProperty("sequences")[0].GetProperty("tokens"))[4];
        var decoding = new TextDecoding { Sample = true, Temperature = 2.0, MaxNewTokens = 9, Seed = 3, StopTokenIds = new[] { end } };
        var state = State(network, prompt, keepHidden: true);
        var found = Generator(state, decoding, prompt).Generate(5, s => string.Join(" ", s.Tokens));
        Assert.Equal(5, found.Select(s => string.Join(" ", s.Tokens)).Distinct().Count());
        foreach (var sequence in found)
        {
            var all = prompt.Concat(sequence.Tokens).ToArray();
            var ids = new int[1, all.Length];
            for (int i = 0; i < all.Length; i++) ids[0, i] = all[i];
            var (hidden, logits) = network.ForwardWithLogits(network.Embed(ids));
            var log = AiDotNetEngine.Current.TensorLogSoftmax(logits, 2);
            for (int t = 0; t < sequence.Tokens.Length; t++)
                Assert.Equal(log[0, prompt.Length - 1 + t, sequence.Tokens[t]], sequence.LogProbabilities[t], 9);
        }
        // One text with its hidden states: row t is what token t was chosen from.
        var single = Generator(state, decoding with { Seed = 9 }, prompt).Generate(1, _ => string.Empty)[0];
        var states = state.HiddenStates(single);
        var whole = prompt.Concat(single.Tokens).ToArray();
        var row = new int[1, whole.Length];
        for (int i = 0; i < whole.Length; i++) row[0, i] = whole[i];
        var direct = network.Forward(network.Embed(row)).Hidden;
        Assert.Equal(new[] { single.Tokens.Length, 16 }, states.Shape.ToArray());
        for (int t = 0; t < single.Tokens.Length; t++)
            for (int d = 0; d < 16; d++) Assert.Equal(direct[0, prompt.Length - 1 + t, d], states[t, d], 9);
    }

    [Fact(Timeout = 120000)]
    public async Task Streaming_GivesTheSameTokens()
    {
        await Task.Yield();
        var prompt = Ids(Fixture.GetProperty("prompt"));
        var expected = Fixture.GetProperty("cases")[2];
        var decoding = new TextDecoding { MaxNewTokens = 12, StopTokenIds = Ids(expected.GetProperty("eos")) };
        var steps = Generator(State(Network(), prompt), decoding, prompt).Stream().ToList();
        Assert.Equal(Ids(expected.GetProperty("sequences")[0].GetProperty("tokens")), steps.Select(s => s.Token));
        Assert.Equal(StopReason.EndOfSequence, steps[steps.Count - 1].Ended);
        Assert.All(steps.Take(steps.Count - 1), s => Assert.Null(s.Ended));
    }

    [Fact(Timeout = 60000)]
    public async Task TooFewDifferentTexts_IsAnError_ThatSaysHowMany()
    {
        await Task.Yield();
        var logits = new[] { 0.0, 0.0, double.NegativeInfinity };
        var decoding = new TextDecoding { Sample = true, MaxNewTokens = 1, Seed = 1 };
        var error = Assert.Throws<InvalidOperationException>(() =>
            Generator(new FixedState(logits), decoding, Array.Empty<int>()).Generate(3, s => string.Join(" ", s.Tokens)));
        Assert.Contains("Only 2", error.Message);
        Assert.Contains("30 draws", error.Message);
    }

    [Fact(Timeout = 60000)]
    public async Task ScoresThatAreNotNumbers_AreAnError()
    {
        await Task.Yield();
        Assert.Throws<InvalidOperationException>(() =>
            Generator(new FixedState(new[] { 1.0, double.NaN }), new TextDecoding(), Array.Empty<int>()).Generate(1, _ => string.Empty));
    }

    [Fact(Timeout = 60000)]
    public async Task Settings_AreResolvedAgainstThePublishedOnes()
    {
        await Task.Yield();
        var published = new TextGenerationOptions { MaxNewTokens = 100, Sample = false, Temperature = 0.2, TopP = 0.9, BeamCount = 1 };
        TextDecoding Resolve(TextGenerationOptions? o, int count = 1, int room = 1000) =>
            TextDecoding.Resolve(o, published, new[] { 2 }, count, room, reportsTokens: false);

        Assert.False(Resolve(null).Sample);
        Assert.Equal(100, Resolve(null).MaxNewTokens);
        Assert.Equal(30, Resolve(null, room: 30).MaxNewTokens);
        Assert.Equal(new[] { 2 }, Resolve(null).StopTokenIds);
        Assert.Empty(Resolve(new TextGenerationOptions { StopTokenIds = Array.Empty<int>() }).StopTokenIds);
        var drawn = Resolve(new TextGenerationOptions { Sample = true });
        Assert.True(drawn.Sample);
        Assert.Equal(0.2, drawn.Temperature);
        Assert.Equal(0.9, drawn.TopP);
        Assert.True(Resolve(new TextGenerationOptions { TopK = 5 }).Sample);
        Assert.False(Resolve(new TextGenerationOptions { Temperature = 0 }).Sample);
    }

    public static IEnumerable<object[]> Refused() => new (string Setting, TextGenerationOptions Options, int Count)[]
    {
        ("MaxNewTokens", new() { MaxNewTokens = 0 }, 1),
        ("MaxNewTokens", new() { MaxNewTokens = 60 }, 1),
        ("MinNewTokens", new() { MinNewTokens = 21 }, 1),
        ("Temperature", new() { Temperature = -1 }, 1),
        ("Temperature", new() { Temperature = 0, Sample = true }, 1),
        ("TopK", new() { TopK = 5, Sample = false }, 1),
        ("TopP", new() { TopP = 0 }, 1),
        ("Seed", new() { Seed = 1 }, 1),
        ("LengthPenalty", new() { LengthPenalty = 2 }, 1),
        ("StopBeamsEarly", new() { StopBeamsEarly = true }, 1),
        ("RepetitionPenalty", new() { RepetitionPenalty = 0 }, 1),
        ("NoRepeatNGramSize", new() { NoRepeatNGramSize = -1 }, 1),
        ("StopSequences", new() { StopSequences = new[] { "" } }, 1),
        ("StopTokenIds", new() { StopTokenIds = new[] { -1 } }, 1),
        ("AlternativeTokenCount", new() { AlternativeTokenCount = 2 }, 1),
        ("BeamCount", new() { BeamCount = 2 }, 3),
        ("BeamCount", new(), 2),
    }.Select(r => new object[] { r.Setting, r.Options, r.Count });

    [Theory(Timeout = 60000)]
    [MemberData(nameof(Refused))]
    public async Task SettingsWithoutEffectOrOutOfRange_AreErrors(string setting, TextGenerationOptions options, int count)
    {
        await Task.Yield();
        var error = Assert.Throws<ArgumentException>(() => TextDecoding.Resolve(
            options, new TextGenerationOptions { MaxNewTokens = 20 }, new[] { 2 }, count, room: 50, reportsTokens: false));
        Assert.Contains(setting, error.Message);
    }

    [Fact(Timeout = 60000)]
    public async Task BeamAlternatives_SkipDuplicateTextsBeforePruning()
    {
        await Task.Yield();
        var decoding = new TextDecoding { MaxNewTokens = 1, BeamCount = 2, StopTokenIds = new[] { 0, 1 } };
        var generator = Generator(new FixedState(new[] { 4.0, 3, 2, 1 }), decoding, Array.Empty<int>());
        var distinct = generator.Generate(2, s => s.EndsWithStopToken ? string.Empty : s.Tokens[0].ToString());
        Assert.Equal(new[] { 0, 2 }, distinct.Select(s => s.Tokens[0]));
        var all = generator.Generate(2, s => s.Tokens[0].ToString());
        Assert.Equal(new[] { 0, 1 }, all.Select(s => s.Tokens[0]));
    }

    [Fact(Timeout = 60000)]
    public async Task SampledBeams_RejectAnUndersizedResult()
    {
        await Task.Yield();
        var decoding = new TextDecoding
        {
            MaxNewTokens = 1, BeamCount = 4, Sample = true, TopK = 1, Seed = 7, StopTokenIds = new[] { 5 }
        };
        var generator = Generator(new FixedState(new[] { 3.0, 2, 1, 0, -1, -2 }), decoding, Array.Empty<int>());
        var error = Assert.Throws<InvalidOperationException>(() => generator.Generate(4, s => s.Tokens[0].ToString()));
        Assert.Contains("2 distinct texts for 4 requested", error.Message);
    }

    [Fact(Timeout = 60000)]
    public async Task TokenSpans_TrackSplitUtf8AcrossWindowsAndTrimInLinearWork()
    {
        await Task.Yield();
        var bytes = System.Text.Encoding.UTF8.GetBytes(" " + new string('a', 10) + "🙂🙂" + new string('b', 32768) + " END");
        int work = 0;
        var tokenizer = new Mock<ITokenizer>();
        tokenizer.Setup(t => t.Decode(It.IsAny<List<int>>(), true)).Returns((List<int> ids, bool _) =>
        {
            work += ids.Count;
            return System.Text.Encoding.UTF8.GetString(ids.Select(id => (byte)id).ToArray());
        });
        var sequence = new GeneratedSequence(bytes.Select(b => (int)b).ToArray(), new double[bytes.Length],
            Enumerable.Repeat(Array.Empty<(int, double)>(), bytes.Length).ToArray(), new int[bytes.Length], StopReason.MaxLength, false);
        var result = GeneratedTextBuilder.Build(sequence, tokenizer.Object, new[] { "END" }, trim: true);
        Assert.Equal(new string('a', 10) + "🙂🙂" + new string('b', 32768), result.Text);
        Assert.Equal(0, result.Tokens[0].TextLength);
        Assert.Equal(new[] { 0, 0, 0, 2 }, result.Tokens.Skip(15).Take(4).Select(t => t.TextLength));
        Assert.Equal(14, result.Tokens[19].TextStart);
        Assert.Equal(1, result.Tokens[19].TextLength);
        Assert.Equal(result.Text.Length, result.Tokens.Sum(t => t.TextLength));
        Assert.All(result.Tokens.Skip(bytes.Length - 4), t => Assert.Equal(0, t.TextLength));
        Assert.InRange(work, bytes.Length, 18 * bytes.Length);
    }

    [Fact(Timeout = 60000)]
    public async Task TokenSpans_GiveAWrittenReplacementCharacterToItsOwnToken()
    {
        await Task.Yield();
        var tokenizer = new Mock<ITokenizer>();
        tokenizer.Setup(t => t.Decode(It.IsAny<List<int>>(), true)).Returns((List<int> ids, bool _) =>
            System.Text.Encoding.UTF8.GetString(ids.Select(id => (byte)id).ToArray()));
        // Before and after the decoding window is full.
        foreach (int letters in new[] { 0, 1, 12, 13, 14, 15, 16, 40 })
        {
            string written = new string('x', letters) + "\uFFFDab\uFFFDc";
            var bytes = System.Text.Encoding.UTF8.GetBytes(written);
            var result = GeneratedTextBuilder.Build(new GeneratedSequence(bytes.Select(b => (int)b).ToArray(), new double[bytes.Length],
                Enumerable.Repeat(Array.Empty<(int, double)>(), bytes.Length).ToArray(), new int[bytes.Length], StopReason.MaxLength, false),
                tokenizer.Object, Array.Empty<string>(), trim: true);
            Assert.Equal(written, result.Text);
            Assert.Equal(Enumerable.Repeat(1, letters).Concat(new[] { 0, 0, 1, 1, 1, 0, 0, 1, 1 }), result.Tokens.Select(t => t.TextLength));
        }
    }

    [Fact(Timeout = 60000)]
    public async Task TokenSpans_SkippedTokensDoNotClaimReplacementCharacters()
    {
        await Task.Yield();
        const int special = 256;
        var tokenizer = new Mock<ITokenizer>();
        tokenizer.Setup(t => t.Decode(It.IsAny<List<int>>(), true)).Returns((List<int> ids, bool _) =>
            System.Text.Encoding.UTF8.GetString(ids.Where(id => id != special).Select(id => (byte)id).ToArray()));

        // A special token can occur inside the UTF-8 encoding of U+FFFD or immediately after it.
        // In both cases the last byte of the character owns its span, even at the window boundary.
        foreach (int prefix in new[] { 0, 13 })
        {
            var ids = Enumerable.Repeat((int)'x', prefix)
                .Concat(new[] { 0xef, 0xbf, 0xbd, special, 'a', 0xef, 0xbf, special, 0xbd, special }).ToArray();
            var sequence = new GeneratedSequence(ids, new double[ids.Length],
                Enumerable.Repeat(Array.Empty<(int, double)>(), ids.Length).ToArray(), new int[ids.Length], StopReason.MaxLength, false);
            var result = GeneratedTextBuilder.Build(sequence, tokenizer.Object, Array.Empty<string>(), trim: false);
            Assert.Equal(new string('x', prefix) + "\uFFFDa\uFFFD", result.Text);
            Assert.Equal(Enumerable.Repeat(1, prefix).Concat(new[] { 0, 0, 1, 0, 1, 0, 0, 0, 1, 0 }),
                result.Tokens.Select(t => t.TextLength));
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Sampling_RescalingExtremeScoresAndTemperatureKeepsTheSameDraws()
    {
        await Task.Yield();
        int[] Draws(double scale) => Generator(new FixedState(new[] { scale, -scale }),
            new TextDecoding { MaxNewTokens = 128, Sample = true, Temperature = scale, Seed = 23, StopTokenIds = Array.Empty<int>() },
            Array.Empty<int>()).Generate(1, _ => "")[0].Tokens;
        var expected = Draws(1);
        Assert.Contains(1, expected);
        Assert.Equal(expected, Draws(double.MaxValue));
    }

    [Fact(Timeout = 60000)]
    public async Task ExtremeScoresAndTemperatures_KeepTheirProbabilities()
    {
        await Task.Yield();
        var cold = new TextDecoding { MaxNewTokens = 3, Sample = true, Temperature = 1e-310, StopTokenIds = Array.Empty<int>() };
        Assert.Equal(new[] { 0, 0, 0 }, Generator(new FixedState(new[] { 3.0, 2, 1 }), cold, Array.Empty<int>()).Generate(1, _ => "")[0].Tokens);
        var greedy = new TextDecoding { MaxNewTokens = 1, StopTokenIds = Array.Empty<int>() };
        var huge = Generator(new FixedState(new[] { 1e16, 1e16 }), greedy, Array.Empty<int>()).Generate(1, _ => "")[0];
        Assert.Equal(-Math.Log(2), huge.LogProbabilities[0], 12);
    }

    // The same scores at every step.
    private sealed class FixedState : IDecodingState
    {
        private readonly double[] _logits;
        public FixedState(double[] logits) { _logits = logits; Logits = new[] { logits }; }
        public IReadOnlyList<double[]> Logits { get; private set; }
        public void Restart() => Logits = new[] { _logits };
        public void Advance(IReadOnlyList<int> sources, IReadOnlyList<int> tokens) => Logits = sources.Select(_ => _logits).ToArray();
    }
}

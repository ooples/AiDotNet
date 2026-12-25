using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.Tokenization.Algorithms;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>
/// Orpheus against its release: Llama 3 / Orpheus tokenization (tools/reference-data/orpheus_tokenizer_reference.py), the
/// notebook's training sequences, the package's prompts and streaming windows (tools/reference-data/orpheus_reference.py),
/// and a tiny model's synthesis and training step.
/// </summary>
public class OrpheusTTSModelTests
{
    private static JsonElement Load(string name)
    {
        string relative = Path.Combine("TextToSpeech", "ReferenceData", name);
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static int[] Ints(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static string? Voice(JsonElement e) => e.GetProperty("voice").ValueKind == JsonValueKind.Null ? null : e.GetProperty("voice").GetString();

    // canopylabs/orpheus-3b-0.1-ft's tokenizer.json, where AIDOTNET_TOKENIZER_DIR has it as orpheus/tokenizer.json.
    private static ByteLevelBpeTokenizer ReleaseTokenizer()
    {
        var path = SmallLlamaTokenizer.ReleaseFile("orpheus/tokenizer.json");
        Skip.If(path is null, "Set AIDOTNET_TOKENIZER_DIR to a directory containing orpheus/tokenizer.json.");
        return ByteLevelBpeTokenizer.FromJson(File.ReadAllText(path!));
    }

    [Fact(Timeout = 120000)]
    public async Task PromptAndTrainingSequence_WrapTheText()
    {
        await Task.Yield();
        var tokenizer = SmallLlamaTokenizer.OrpheusTokenizer;
        var text = tokenizer.Encode("tara: Hello there.");
        var human = new[] { OrpheusTokens.StartOfHuman, 128000 }.Concat(text)
            .Concat(new[] { OrpheusTokens.EndOfText, OrpheusTokens.EndOfHuman, OrpheusTokens.StartOfAi, OrpheusTokens.StartOfSpeech }).ToArray();
        Assert.Equal(new[] { 128000 }.Concat(human), OrpheusTokens.Prompt(tokenizer, "Hello there.", "tara"));
        Assert.Equal(new[] { 128000 }.Concat(human), OrpheusTokens.Prompt(text));
        var frame = new[] { 1, 2, 3, 4, 5, 6, 7 };
        Assert.Equal(human.Concat(frame.Select((code, slot) => 128266 + 4096 * slot + code)).Concat(new[] { OrpheusTokens.EndOfSpeech, OrpheusTokens.EndOfAi }),
            OrpheusTokens.TrainingSequence(tokenizer, "Hello there.", "tara", new[] { frame }));
    }

    [Fact(Timeout = 300000)]
    public async Task WithoutATokenizer_TextGivesAClearError_AndTokenIdsWorkWithoutAVoice()
    {
        await Task.Yield();
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1) { RandomSeed = 3 };
        using var voiced = new OrpheusTTS<double>(architecture, TinyOptions());
        var tokenizer = SmallLlamaTokenizer.OrpheusTokenizer;
        var ids = tokenizer.Encode("Hello there.");
        var input = new Tensor<double>(new[] { ids.Length }, new Vector<double>(ids.Select(id => (double)id).ToArray()));
        foreach (var act in new Action[] { () => voiced.Synthesize("Hello."), () => voiced.Predict(input) })
        {
            string message = Assert.Throws<InvalidOperationException>(act).Message;
            Assert.Contains("LoadTokenizer", message);
            Assert.Contains("tokenizer.json of canopylabs/orpheus-3b-0.1-ft", message);
        }
        var options = TinyOptions();
        options.Voice = null;
        using var model = new OrpheusTTS<double>(architecture, options);
        var audio = model.Predict(input).ToArray();
        Assert.NotEmpty(audio);
        Assert.Equal(CreateModel(options).Synthesize("Hello there.").ToArray(), audio);
        Assert.Throws<InvalidDataException>(() => model.LoadTokenizer(SmallLlamaTokenizer.CsmPath));
    }

    [Fact(Timeout = 300000)]
    public async Task LoadedTokenizer_IsClonedAndSavedWithTheModel()
    {
        await Task.Yield();
        using var model = CreateModel();
        var expected = model.Synthesize("Hello there.").ToArray();
        using var clone = Assert.IsType<OrpheusTTS<double>>(model.Clone());
        Assert.Equal(expected, clone.Synthesize("Hello there.").ToArray());
        using var restored = new OrpheusTTS<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 1, outputSize: 1), TinyOptions());
        restored.Deserialize(model.Serialize());
        Assert.Equal(expected, restored.Synthesize("Hello there.").ToArray());
    }

    [SkippableFact(Timeout = 120000)]
    public async Task Tokenizer_MatchesOrpheus()
    {
        await Task.Yield();
        var tokenizer = ReleaseTokenizer();
        foreach (var c in Load("llama3_tokenizer_reference.json").GetProperty("cases").EnumerateArray())
        {
            var text = c.GetProperty("text").GetString() ?? "";
            var actual = new[] { 128000 }.Concat(tokenizer.Encode(text)).ToArray();
            Assert.Equal(Ints(c.GetProperty("ids")), actual);
        }
    }

    [SkippableFact(Timeout = 120000)]
    public async Task TrainingSequences_MatchTheNotebook()
    {
        await Task.Yield();
        var tokenizer = ReleaseTokenizer();
        foreach (var c in Load("orpheus_reference.json").GetProperty("training").EnumerateArray())
        {
            var codes = c.GetProperty("codes").EnumerateArray().Select(Ints).ToArray();
            var frames = OrpheusTokens.RemoveDuplicateFrames(OrpheusTokens.Frames(codes));
            Assert.True(frames.Count < codes[0].Length, "the case should drop a repeated frame");
            var ids = OrpheusTokens.TrainingSequence(tokenizer, c.GetProperty("text").GetString() ?? "", Voice(c), frames);
            Assert.Equal(Ints(c.GetProperty("ids")), ids);
        }
    }

    [SkippableFact(Timeout = 120000)]
    public async Task Prompts_MatchThePackage()
    {
        await Task.Yield();
        var tokenizer = ReleaseTokenizer();
        foreach (var c in Load("orpheus_reference.json").GetProperty("prompts").EnumerateArray())
            Assert.Equal(Ints(c.GetProperty("ids")), OrpheusTokens.Prompt(tokenizer, c.GetProperty("text").GetString() ?? "", Voice(c)));
    }

    [Fact(Timeout = 120000)]
    public async Task StreamingWindows_MatchThePackage()
    {
        await Task.Yield();
        var reference = Load("orpheus_reference.json");
        var codes = OrpheusTokens.ReadCodes(Ints(reference.GetProperty("stream")));
        var windows = new List<int[][]>();
        int skipped = 0;
        for (int count = 28; count <= codes.Count; count += 7)
        {
            var window = OrpheusTokens.WholeFrames(codes.GetRange(count - 28, 28));
            if (window.All(OrpheusTokens.IsValid)) windows.Add(OrpheusTokens.Codes(window));
            else skipped++;
        }
        Assert.True(skipped > 0, "the stream should spoil some windows");
        var expected = reference.GetProperty("windows").EnumerateArray().Select(w => w.EnumerateArray().Select(Ints).ToArray()).ToList();
        Assert.Equal(expected.Count, windows.Count);
        for (int w = 0; w < expected.Count; w++)
            for (int q = 0; q < 3; q++) Assert.Equal(expected[w][q], windows[w][q]);
    }

    [Fact(Timeout = 120000)]
    public async Task ReadCodes_KeepsCodeZero_AndSkipsOrdinaryTokens()
    {
        await Task.Yield();
        // The package keeps codes above 0; a code of 0 is a real code.
        var codes = OrpheusTokens.ReadCodes(new[] { 128266, 1234, 128266 + 4096 + 7, OrpheusTokens.EndOfAi, 128266 + 3 });
        // The marker and the slot-2 token of slot 0's code come out negative and are not read.
        Assert.Equal(new[] { 0, 7 }, codes);
    }

    // ---------------------------------------------------------------- a tiny model

    private static OrpheusTTSOptions TinyOptions() => new()
    {
        HiddenDim = 16, Layers = 1, Heads = 2, KeyValueHeads = 1, HeadDim = 8, Intermediate = 32, MaxNewTokens = 35,
        ConstrainToAudioTokens = true, CodecEncoderDim = 2, CodecDecoderDim = 32, CodecCodebookDim = 2, LearningRate = 1e-3,
    };

    private static OrpheusTTS<double> CreateModel(OrpheusTTSOptions? options = null) => SmallLlamaTokenizer.Load(new OrpheusTTS<double>(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1)
        { RandomSeed = 3 },
        options ?? TinyOptions()));

    private static Tensor<double> Recording(int n) =>
        new(new[] { n }, new Vector<double>(Enumerable.Range(0, n).Select(i => 0.3 * Math.Sin(0.02 * i) + 0.1 * Math.Sin(0.11 * i)).ToArray()));

    [Fact(Timeout = 300000)]
    public async Task Synthesis_DecodesTheGeneratedFrames()
    {
        await Task.Yield();
        var model = CreateModel();
        var prompt = OrpheusTokens.Prompt(model.Tokenizer, "Hello there.", "tara");
        var generated = model.Generate(prompt);
        int frames = OrpheusTokens.ReadCodes(generated).Count / 7;
        Assert.True(frames >= 4, $"the constrained model wrote {frames} frames");
        var audio = model.Synthesize("Hello there.");
        Assert.Equal(frames * 2048, audio.Length);
        Assert.All(audio.ToArray(), v => Assert.True(Math.Abs(v) <= 1));
        Assert.Equal(audio.ToArray(), model.Synthesize("Hello there.").ToArray());

        var streaming = TinyOptions();
        streaming.Decoding = OrpheusDecoding.Streaming;
        Assert.Equal((frames - 3) * 2048, CreateModel(streaming).Synthesize("Hello there.").Length);
    }

    [Fact(Timeout = 300000)]
    public async Task UnconstrainedSynthesis_DropsMalformedFrames()
    {
        await Task.Yield();
        var options = TinyOptions();
        options.ConstrainToAudioTokens = false;
        var model = CreateModel(options);
        var generated = model.Generate(OrpheusTokens.Prompt(model.Tokenizer, "Hello there.", "tara"));
        int valid = OrpheusTokens.WholeFrames(OrpheusTokens.ReadCodes(generated)).Count(OrpheusTokens.IsValid);
        Assert.Equal(valid * 2048, model.Synthesize("Hello there.").Length);
    }

    [Fact(Timeout = 300000)]
    public async Task TrainingStep_UpdatesTheLanguageModelOnly()
    {
        await Task.Yield();
        var model = CreateModel();
        var audio = Recording(6000);
        var tokens = model.TextToTokens("Hello there.");
        var sample = new TtsTrainingSample<double> { Tokens = tokens, Audio = audio };
        var fromCodes = new TtsTrainingSample<double> { Tokens = tokens, CodecTokens = model.EncodeToTokens(audio) };
        Assert.Equal(model.TrainingIds(sample), model.TrainingIds(fromCodes));

        double before = model.EvaluateTrainingObjective(sample);
        var codecBefore = model.CodecLayers.SelectMany(l => l.GetParameters().ToArray()).ToArray();
        var lmBefore = model.LanguageModelLayers.SelectMany(l => l.GetParameters().ToArray()).ToArray();
        double loss = model.Train(sample);
        Assert.Equal(before, loss, 9);
        var codecAfter = model.CodecLayers.SelectMany(l => l.GetParameters().ToArray()).ToArray();
        var lmAfter = model.LanguageModelLayers.SelectMany(l => l.GetParameters().ToArray()).ToArray();
        Assert.Equal(codecBefore, codecAfter);
        Assert.NotEqual(lmBefore, lmAfter);
        Assert.True(model.EvaluateTrainingObjective(sample) < before, "one step should lower the objective on its own sample");
    }
}

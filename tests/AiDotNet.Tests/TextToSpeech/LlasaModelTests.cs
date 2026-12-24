using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.Tokenization.Algorithms;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>
/// Llasa against its release (tools/reference-data/llasa_reference.py): Llasa-1B's tokenizer, the model card's chat
/// prompts and reading of the generated codes, the recipe's training rows (ids, labels and attention mask), and a tiny
/// model's synthesis and training step.
/// </summary>
public class LlasaModelTests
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

    // HKUSTAudio/Llasa-1B's tokenizer.json, where AIDOTNET_TOKENIZER_DIR has it as llasa/tokenizer.json.
    private static ByteLevelBpeTokenizer ReleaseTokenizer()
    {
        var path = SmallLlamaTokenizer.ReleaseFile("llasa/tokenizer.json");
        Skip.If(path is null, "Set AIDOTNET_TOKENIZER_DIR to a directory containing llasa/tokenizer.json.");
        return ByteLevelBpeTokenizer.FromJson(File.ReadAllText(path!));
    }

    [Fact(Timeout = 120000)]
    public async Task PromptAndTrainingRow_WrapTheTextInTheChat()
    {
        await Task.Yield();
        var tokenizer = SmallLlamaTokenizer.LlasaTokenizer;
        const string chat = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n"
            + "Today Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nConvert the text to speech:"
            + "<|TEXT_UNDERSTANDING_START|>Hello there.<|TEXT_UNDERSTANDING_END|><|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            + "<|SPEECH_GENERATION_START|>";
        var prompt = LlasaTokens.Prompt(tokenizer, "Hello there.", "26 Jul 2024", new[] { 5, 9 });
        Assert.Equal(chat + "<|s_5|><|s_9|>", tokenizer.Decode(prompt));
        Assert.Equal(LlasaTokens.SpeechGenerationStart, prompt[prompt.Length - 3]);

        var row = LlasaTokens.TrainingRow(tokenizer, "Hello there.", "26 Jul 2024", new[] { 5, 9 }, 2048);
        Assert.Equal(prompt.Concat(new[] { LlasaTokens.SpeechGenerationEnd, LlasaTokens.EndOfTurn }), row.Ids);
        int start = prompt.Length - 3;
        Assert.Equal(row.Ids.Select((id, i) => i >= start && id != LlasaTokens.EndOfTurn ? id : -100), row.Labels);
        Assert.Equal(row.Ids.Select(id => id != LlasaTokens.EndOfTurn), row.Mask);
    }

    [Fact(Timeout = 300000)]
    public async Task WithoutATokenizer_TextAndTokenIdsGiveAClearError()
    {
        await Task.Yield();
        using var model = new Llasa<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 1, outputSize: 1), TinyOptions());
        foreach (var act in new Action[] { () => model.Synthesize("Hello."), () => model.Predict(new Tensor<double>(new[] { 1 }, new Vector<double>(new[] { 5.0 }))) })
        {
            string message = Assert.Throws<InvalidOperationException>(act).Message;
            Assert.Contains("LoadTokenizer", message);
            Assert.Contains("tokenizer.json of HKUSTAudio/Llasa-1B", message);
        }
        Assert.Throws<InvalidDataException>(() => model.LoadTokenizer(SmallLlamaTokenizer.CsmPath));
    }

    [SkippableFact(Timeout = 120000)]
    public async Task Tokenizer_MatchesLlasa()
    {
        await Task.Yield();
        var reference = Load("llasa_reference.json");
        Assert.Equal(reference.GetProperty("base").GetInt32(), LlasaTokens.FirstSpeechToken);
        var tokenizer = ReleaseTokenizer();
        foreach (var c in reference.GetProperty("encodings").EnumerateArray())
            Assert.Equal(Ints(c.GetProperty("ids")), tokenizer.Encode(c.GetProperty("text").GetString() ?? ""));
    }

    [SkippableFact(Timeout = 120000)]
    public async Task Prompts_MatchTheModelCard()
    {
        await Task.Yield();
        var reference = Load("llasa_reference.json");
        var tokenizer = ReleaseTokenizer();
        string date = reference.GetProperty("date").GetString()!;
        foreach (var c in reference.GetProperty("prompts").EnumerateArray())
            Assert.Equal(Ints(c.GetProperty("ids")),
                LlasaTokens.Prompt(tokenizer, c.GetProperty("text").GetString() ?? "", date, Ints(c.GetProperty("prefix"))));
    }

    [SkippableFact(Timeout = 120000)]
    public async Task TrainingRows_MatchTheRecipe()
    {
        await Task.Yield();
        var reference = Load("llasa_reference.json");
        var tokenizer = ReleaseTokenizer();
        string date = reference.GetProperty("date").GetString()!;
        foreach (var c in reference.GetProperty("training").EnumerateArray())
        {
            var row = LlasaTokens.TrainingRow(tokenizer, c.GetProperty("text").GetString() ?? "", date, Ints(c.GetProperty("codes")), 2048);
            Assert.Equal(Ints(c.GetProperty("ids")), row.Ids);
            Assert.Equal(Ints(c.GetProperty("labels")), row.Labels);
            Assert.Equal(Ints(c.GetProperty("mask")).Select(v => v == 1).ToArray(), row.Mask);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ReadCodes_MatchTheModelCard()
    {
        await Task.Yield();
        var reference = Load("llasa_reference.json");
        Assert.Equal(Ints(reference.GetProperty("codes")), LlasaTokens.ReadCodes(Ints(reference.GetProperty("stream"))));
    }

    [Fact(Timeout = 120000)]
    public async Task TrainingRow_CropsToTheMaximumLength()
    {
        await Task.Yield();
        var row = LlasaTokens.TrainingRow(SmallLlamaTokenizer.LlasaTokenizer, "Hello.", "26 Jul 2024", Enumerable.Range(0, 100).ToArray(), 64);
        Assert.Equal(64, row.Ids.Length);
        Assert.InRange(row.Ids[63], LlasaTokens.FirstSpeechToken, LlasaTokens.FirstSpeechToken + LlasaTokens.CodebookSize - 1);
        Assert.DoesNotContain(LlasaTokens.SpeechGenerationEnd, row.Ids);
    }

    // ---------------------------------------------------------------- a tiny model

    [Theory]
    [InlineData("NumHeads", 4)]
    [InlineData("NumEncoderLayers", 3)]
    [InlineData("NumDecoderLayers", 2)]
    public void SharedArchitecture_ChangesPhysicalCodecOrLlamaLayers(string property, int value)
    {
        var options = TinyOptions();
        typeof(LlasaOptions).GetProperty(property)!.SetValue(options, value);
        using var control = CreateModel();
        using var changed = CreateModel(options);
        switch (property)
        {
            case "NumHeads":
                Assert.Equal(value, changed.LanguageModel.Configuration.Heads);
                Assert.NotEqual(control.GetParameters().Length, changed.GetParameters().Length);
                break;
            case "NumEncoderLayers":
                Assert.Equal(value, changed.Codec.Configuration.SemanticLayer);
                Assert.True(changed.CodecLayers.Count > control.CodecLayers.Count);
                break;
            default:
                Assert.Equal(value, changed.LanguageModel.Layers.Count);
                Assert.NotEqual(control.GetParameters().Length, changed.GetParameters().Length);
                break;
        }
    }

    [Theory]
    [InlineData("Heads", "NumHeads", 2)]
    [InlineData("Layers", "NumDecoderLayers", 1)]
    [InlineData("SemanticLayer", "NumEncoderLayers", 2)]
    public void SavedNativeDimensions_WinSharedAliasesInEitherOrder(string native, string alias, int value)
    {
        foreach (string json in new[] { $"{{\"{native}\":{value},\"{alias}\":99}}", $"{{\"{alias}\":99,\"{native}\":{value}}}" })
        {
            var options = Newtonsoft.Json.JsonConvert.DeserializeObject<LlasaOptions>(json)!;
            Assert.Equal(value, typeof(LlasaOptions).GetProperty(alias)!.GetValue(options));
            Assert.Equal(value, typeof(LlasaOptions).GetProperty(alias)!.GetValue(new LlasaOptions(options)));
        }
        var legacy = Newtonsoft.Json.JsonConvert.DeserializeObject<LlasaOptions>($"{{\"{alias}\":{value}}}")!;
        Assert.Equal(value, typeof(LlasaOptions).GetProperty(native)!.GetValue(legacy));
    }

    [Theory]
    [InlineData(.1)]
    [InlineData(-.1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void ReleasedLlama_RejectsUnsupportedGenericDropout(double rate)
    {
        var options = TinyOptions(); options.DropoutRate = rate;
        Assert.Throws<ArgumentException>(() => CreateModel(options));
    }

    [Fact(Timeout = 300000)]
    public async Task ActualTrainingBatches_AdvanceWarmupAndCosineToThePaperFloor()
    {
        await Task.Yield();
        var options = TinyOptions();
        options.TrainingSteps = 4; options.Epochs = 1; options.WarmupEpochFraction = .5;
        options.LearningRate = .001; options.FinalLearningRateFraction = .1;
        using var model = CreateModel(options);
        var ids = model.Tokenizer.Encode("a");
        var sample = new TtsTrainingSample<double>
        {
            Text = "a", Tokens = new Tensor<double>(new[] { ids.Length }, new Vector<double>(ids.Select(id => (double)id).ToArray())),
            CodecTokens = model.EncodeToTokens(Recording(1000)),
        };
        var field = typeof(Llasa<double>).GetField("_optimizer", BindingFlags.Instance | BindingFlags.NonPublic)!;
        var expected = new[] { .0005, .001, .00055, .0001 };
        for (int step = 0; step < expected.Length; step++)
        {
            Assert.True(AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(model.Train(sample)));
            var optimizer = Assert.IsType<AdamWOptimizer<double, Tensor<double>, Tensor<double>>>(field.GetValue(model));
            var configured = Assert.IsType<AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>>(optimizer.GetOptions());
            var scheduler = Assert.IsType<LinearWarmupScheduler>(configured.LearningRateScheduler);
            Assert.Equal(step + 1, scheduler.CurrentStep);
            Assert.Equal(expected[step], scheduler.CurrentLearningRate, 12);
        }
    }

    private static LlasaOptions TinyOptions() => new()
    {
        HiddenDim = 16, Layers = 1, Heads = 2, KeyValueHeads = 1, HeadDim = 8, Intermediate = 32, MaxLength = 80, ChatDate = "26 Jul 2024",
        ConstrainToSpeechTokens = true, CodecEncoderDim = 2, CodecAcousticDim = 32, CodecSemanticDim = 32, CodecDecoderDim = 32,
        CodecDecoderDepth = 1, CodecDecoderHeads = 4, SemanticHiddenSize = 32, SemanticHeads = 4, SemanticIntermediateSize = 64,
        SemanticLayer = 2, LearningRate = 1e-3,
    };

    private static Llasa<double> CreateModel(LlasaOptions? options = null) => SmallLlamaTokenizer.Load(new Llasa<double>(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1)
        { RandomSeed = 3 },
        options ?? TinyOptions()));

    private static Tensor<double> Recording(int n) =>
        new(new[] { n }, new Vector<double>(Enumerable.Range(0, n).Select(i => 0.3 * Math.Sin(0.02 * i) + 0.1 * Math.Sin(0.11 * i)).ToArray()));

    [Fact(Timeout = 300000)]
    public async Task Synthesis_DecodesTheGeneratedCodes()
    {
        await Task.Yield();
        var model = CreateModel();
        var prompt = LlasaTokens.Prompt(model.Tokenizer, "Hello there.", "26 Jul 2024", Array.Empty<int>());
        var generated = model.Generate(prompt);
        Assert.Equal(80 - prompt.Length, generated.Count);
        int codes = LlasaTokens.ReadCodes(generated).Count;
        Assert.Equal(generated.Count, codes);
        var audio = model.Synthesize("Hello there.");
        Assert.Equal(codes * 320, audio.Length);
        Assert.Equal(audio.ToArray(), model.Synthesize("Hello there.").ToArray());
    }

    [Fact(Timeout = 300000)]
    public async Task PromptedSynthesis_KeepsOrCutsThePrompt()
    {
        await Task.Yield();
        var model = CreateModel();
        var prompt = Recording(1000);
        int promptCodes = model.EncodeToTokens(prompt).Shape[0];
        Assert.Equal(4, promptCodes);                             // 1000 samples padded to 1280
        var full = model.SynthesizeWithPrompt("General Kenobi.", prompt, "Hello there.");
        Assert.True(full.Length > promptCodes * 320, "the model should continue after the prompt's codes");
        Assert.Equal(0, full.Length % 320);

        var options = TinyOptions();
        options.IncludePromptAudio = false;
        var cut = CreateModel(options).SynthesizeWithPrompt("General Kenobi.", prompt, "Hello there.");
        Assert.Equal(full.Length - 1000, cut.Length);
        Assert.Equal(full.ToArray().Skip(1000).ToArray(), cut.ToArray());
    }

    [Fact(Timeout = 300000)]
    public async Task TrainingStep_UpdatesTheLanguageModelOnly()
    {
        await Task.Yield();
        var model = CreateModel();
        var audio = Recording(3200);
        var tokens = model.TextToTokens("Hello there.");
        var sample = new TtsTrainingSample<double> { Tokens = tokens, Audio = audio };
        var fromCodes = new TtsTrainingSample<double> { Tokens = tokens, CodecTokens = model.EncodeToTokens(audio) };
        Assert.Equal(model.TrainingRow(sample).Ids, model.TrainingRow(fromCodes).Ids);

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

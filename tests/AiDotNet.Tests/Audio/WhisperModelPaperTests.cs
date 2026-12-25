using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Audio.Whisper;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// <see cref="WhisperModel{T}"/> against openai-whisper 20240930 (tools/reference-data/openai_whisper_beam_reference.py), on
/// the tiny random model of <see cref="OpenAiWhisperTests"/>: beam search, transcription and translation of a recording with
/// its language detected, and two training steps with the paper's AdamW.
/// </summary>
public class WhisperModelPaperTests
{
    private static readonly Lazy<JObject> Expected = new(() => OpenAiWhisperTests.Reference("openai_whisper_beam_reference.json"));

    private static double[] Audio() => OpenAiWhisperTests.Floats(OpenAiWhisperTests.Reference()["audio"]!);

    private static Tensor<double> Wave(double[] samples) => new(new[] { samples.Length }, new Vector<double>(samples));

    private static NeuralNetworkArchitecture<double> Architecture(List<AiDotNet.Interfaces.ILayer<double>>? layers = null) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.SequenceToSequence, inputSize: 32000, outputSize: 51865, layers: layers);

    private static WhisperModel<double> ReferenceModel(WhisperOptions options, AdamWOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null)
    {
        options.NumMels = 128;
        var model = new WhisperModel<double>(Architecture(), options, _ => OpenAiWhisperTests.Dimensions(), optimizer);
        OpenAiWhisperTests.Load(model.Recognizer.Network);
        return model;
    }

    private static void Close(double expected, double actual, double tolerance, string what) =>
        Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1, Math.Abs(expected)), $"{what}: reference {expected:R}, port {actual:R}");

    [Theory(Timeout = 900000)]
    [InlineData("transcribe", false)]
    [InlineData("translate", false)]
    [InlineData("short", false)]
    [InlineData("ending", false)]
    [InlineData("short", true)]
    [InlineData("ending", true)]
    public async Task BeamSearch_MatchesOpenAiWhisper(string name, bool withoutCache)
    {
        await Task.Yield();
        var engine = AiDotNetEngine.Current;
        var expected = Expected.Value["decode_" + name]!;
        var network = new OpenAiWhisperNetwork<double>(engine, new List<LayerBase<double>>(), OpenAiWhisperTests.Dimensions(), new Random(0));
        OpenAiWhisperTests.Load(network, (tensor, values) =>
        {
            if (name != "ending" || tensor != "decoder.token_embedding.weight") return;
            int width = network.Dimensions.TextState, frequent = (int)expected["frequent"]!;
            for (int i = 0; i < width; i++) values[50257 * width + i] = 1.02 * values[frequent * width + i];
        });
        // An exported or caller-supplied decoder reads all tokens at every step; the search is the same.
        IWhisperNetwork<double> model = !withoutCache ? network : new WhisperLayerBackend<double>(engine, network.Dimensions, network.Encode,
            (ids, audio) => engine.TensorExpandDims(network.Logits(ids.ToArray().Select(t => (int)t).ToArray(), audio), 0));
        var transcriber = new OpenAiWhisperTranscriber<double>(engine, model)
        {
            BeamSize = 5, TranslateToEnglish = name == "translate", SampleLength = name == "short" ? 12 : null,
        };
        var mel = OpenAiWhisperTranscriber<double>.LogMelSpectrogram(Audio(), 128, OpenAiWhisperTranscriber<double>.ChunkSamples);
        var result = transcriber.Decode(OpenAiWhisperTranscriber<double>.Window(mel, 0, 3000), 0.0, "en", null, new Random(0));
        Assert.Equal(expected["tokens"]!.Select(t => (int)t), result.Tokens);
        Assert.Equal((string)expected["text"]!, result.Text);
        Close((double)expected["avg_logprob"]!, result.AvgLogprob, 1e-9, "avg_logprob");
        Close((double)expected["no_speech_prob"]!, result.NoSpeechProb, 1e-9, "no_speech_prob");
        Close((double)expected["compression_ratio"]!, result.CompressionRatio, 1e-9, "compression_ratio");
    }

    [Theory(Timeout = 900000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Transcribe_MatchesOpenAiWhisper_WithTheLanguageDetected(bool translate)
    {
        await Task.Yield();
        var expected = Expected.Value[translate ? "transcribe_translate" : "transcribe_transcribe"]!;
        using var model = ReferenceModel(new WhisperOptions { Translate = translate });
        // One temperature, as the reference: the random model's text would otherwise be redrawn at higher ones.
        var result = model.Recognizer.Transcriber.TranscribeAudio(Audio(), new[] { 0.0 }, false, null, new Random(0));
        Assert.Equal((string)expected["language"]!, result.Language);
        Assert.Equal((string)expected["text"]!, result.Text);
        var segments = expected["segments"]!.ToArray();
        Assert.Equal(segments.Length, result.Segments.Count);
        for (int i = 0; i < segments.Length; i++)
        {
            Assert.Equal(segments[i]["tokens"]!.Select(t => (int)t), result.Segments[i].Tokens);
            Close((double)segments[i]["start"]!, result.Segments[i].Start, 1e-9, "start");
            Close((double)segments[i]["end"]!, result.Segments[i].End, 1e-9, "end");
            Close((double)segments[i]["avg_logprob"]!, result.Segments[i].AvgLogprob, 1e-9, "avg_logprob");
        }
    }

    // Every parameter element's name and index in the PyTorch tensor, read by loading each element's own number.
    private static Dictionary<string, (int Tensor, int Element)[]> Places(out int tensors)
    {
        var layers = new List<LayerBase<double>>();
        var network = new OpenAiWhisperNetwork<double>(AiDotNetEngine.Current, layers, OpenAiWhisperTests.Dimensions(), new Random(0));
        var starts = new List<(string Name, int Start, int Length)>();
        int next = 0;
        OpenAiWhisperTests.Load(network, (name, values) =>
        {
            starts.Add((name, next, values.Length));
            for (int i = 0; i < values.Length; i++) values[i] = next++;
        });
        var at = new (int, int)[next];
        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(layers);
        for (int p = 0; p < parameters.Count; p++)
        {
            var values = parameters[p].ToArray();
            for (int i = 0; i < values.Length; i++) at[(int)values[i]] = (p, i);
        }
        tensors = parameters.Count;
        return starts.ToDictionary(s => s.Name, s => at.Skip(s.Start).Take(s.Length).ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task TrainingLoss_AndEveryGradient_MatchPyTorch()
    {
        await Task.Yield();
        var step = Expected.Value["training_step"]!;
        var layers = new List<LayerBase<double>>();
        var recognizer = new WhisperRecognizer<double>(AiDotNetEngine.Current, layers, OpenAiWhisperTests.Dimensions(), 0);
        OpenAiWhisperTests.Load(recognizer.Network);
        var transcript = recognizer.Transcriber.Encode(" Hello, world.");
        Assert.Equal(step["transcript"]!.Select(t => (int)t), transcript);
        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(layers);
        var window = recognizer.Window(Audio());
        double[]?[] gradients;
        using (var tape = new GradientTape<double>())
        {
            var loss = recognizer.TranscriptLoss(window, transcript, "en");
            Close((double)step["loss"]!, loss[0], 1e-10, "loss");
            var found = tape.ComputeGradients(loss, sources: parameters);
            gradients = parameters.Select(p => found.TryGetValue(p, out var g) ? g.ToArray() : null).ToArray();
        }
        var places = Places(out _);
        var expected = (JObject)step["gradients"]!;
        foreach (var pair in expected)
        {
            var own = places[pair.Key].Select(at => gradients[at.Tensor]?[at.Element] ?? 0.0).ToArray();
            Close((double)pair.Value!["norm"]!, Math.Sqrt(own.Sum(g => g * g)), 1e-8, pair.Key + " norm");
            var head = pair.Value["head"]!.Select(v => (double)v).ToArray();
            for (int i = 0; i < head.Length; i++) Close(head[i], own[i], 1e-9, $"{pair.Key}[{i}]");
        }
    }

    [Fact(Timeout = 900000)]
    public async Task Train_TakesPyTorchsSteps_AndEachStepReadsItsOwnTranscript()
    {
        await Task.Yield();
        var step = Expected.Value["training_step"]!;
        using var model = ReferenceModel(new WhisperOptions { Language = "en" }, new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 1e-3, Beta1 = 0.9, Beta2 = 0.98, Epsilon = 1e-6, WeightDecay = 0.1, EnableGradientClipping = true, MaxGradientNorm = 1.0,
            }));
        var places = Places(out _);
        var audio = Wave(Audio());
        void Train(JToken transcript) => model.Train(audio, Wave(transcript.Select(t => (double)t).ToArray()));
        void Same(JToken expected, string when)
        {
            var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(model.Layers.OfType<LayerBase<double>>().ToList());
            foreach (var pair in (JObject)expected)
            {
                var head = pair.Value!.Select(v => (double)v).ToArray();
                for (int i = 0; i < head.Length; i++)
                {
                    var (tensor, element) = places[pair.Key][i];
                    Close(head[i], parameters[tensor][element], 1e-7, $"{pair.Key}[{i}] after the {when} step");
                }
            }
        }
        Train(step["transcript"]!);
        Same(step["updated"]!, "first");
        Train(step["second"]!["transcript"]!);
        Same(step["second"]!["updated"]!, "second");
    }

    [Fact(Timeout = 120000)]
    public async Task Defaults_AreTheReleasedCheckpoints()
    {
        await Task.Yield();
        var options = new WhisperOptions();
        Assert.Equal((80, 16000, 30, 224, 5, 0.0), (options.NumMels, options.SampleRate, options.MaxAudioLengthSeconds, options.MaxTokens, options.BeamSize, options.Temperature));
        Assert.Equal(128, new WhisperOptions { ModelSize = WhisperModelSize.LargeV3 }.NumMels);
        Assert.Equal(128, new WhisperOptions(new WhisperOptions { ModelSize = WhisperModelSize.LargeV3 }).NumMels);
        Assert.Equal(2, new WhisperOptions(new WhisperOptions { EncoderLayerCount = 2 }).EncoderLayerCount);
        Assert.Throws<ArgumentException>(() => new WhisperOptions { NumMels = 64 }.Validate());
        Assert.Throws<ArgumentException>(() => new WhisperOptions { MaxTokens = 449 }.Validate());
        using var tiny = new WhisperModel<float>(new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.SequenceToSequence,
            inputSize: 32000, outputSize: 51865), new WhisperOptions { ModelSize = WhisperModelSize.Tiny });
        // openai-whisper's own count; its 576,000 encoder positions are a buffer, not parameters.
        Assert.Equal(37184640, AiDotNet.Training.TapeTrainingStep<float>.CollectParameters(tiny.Layers).Sum(p => (long)p.Length));
        Assert.Equal(99, tiny.SupportedLanguages.Count);
        Assert.Equal(6, tiny.Recognizer.Network.AlignmentHeads.Count);
        Assert.True(tiny.SupportsWordTimestamps);
    }

    private static WhisperModel<double> Small(WhisperOptions options, NeuralNetworkArchitecture<double>? architecture = null) =>
        new(architecture ?? Architecture(), options, _ => new WhisperDimensions(80, 100, 16, 2, 1, 51865, 448, 16, 2, 1));

    [Theory]
    [InlineData(3000, 80, true)]
    [InlineData(80, 3000, false)]
    [InlineData(-1, 80, true)]
    [InlineData(80, -1, false)]
    [InlineData(-1, -1, true)]
    public void OnnxEncoder_UsesTheExportedLayout(int first, int second, bool frameMajor)
    {
        Assert.Equal(frameMajor, WhisperModel<double>.IsFrameMajorEncoder(new[] { -1, first, second }, 80, 3000));
    }

    [Fact]
    public void OnnxEncoder_RefusesIncompatibleWindowDimensions()
    {
        Assert.Throws<InvalidOperationException>(() => WhisperModel<double>.IsFrameMajorEncoder(new[] { 1, 80, 1600 }, 80, 3000));
        Assert.Throws<InvalidOperationException>(() => WhisperModel<double>.IsFrameMajorEncoder(new[] { 2, 3000, 80 }, 80, 3000));
    }

    [Fact]
    public void SingleRecordingCalls_RejectMultipleRows_WhilePredictKeepsThemSeparate()
    {
        using var model = Small(new WhisperOptions { Language = "en", Seed = 4 });
        var rows = new Tensor<double>(new[] { 2, 1600 });
        Assert.Throws<ArgumentException>(() => model.Transcribe(rows));
        Assert.Throws<ArgumentException>(() => model.DetectLanguage(rows));
        Assert.Throws<ArgumentException>(() => model.DetectLanguageProbabilities(rows));
        Assert.Equal(new[] { 2, 4, 51865 }, model.Predict(rows).Shape.ToArray());
    }

    [Fact]
    public void TimestampFilters_RespectTheEncoderWindowAfterTheFirstToken()
    {
        using var model = Small(new WhisperOptions { Seed = 4 });
        var transcriber = model.Recognizer.Transcriber;
        int start = transcriber.TimestampBegin;
        int last = start + model.Recognizer.Network.Dimensions.AudioContext;
        var initial = transcriber.SotSequence("en");
        var tokens = initial.Concat(new[] { start, 2425 }).ToArray();
        var scores = new double[model.Recognizer.Vocabulary];
        scores[last] = 25;
        scores[start + 500] = 100;
        transcriber.ApplyFilters(scores, tokens, initial.Length, maxInitialTimestampIndex: 50);
        Assert.Equal(25.0, scores[last]);
        Assert.All(scores.Skip(last + 1), value => Assert.True(double.IsNegativeInfinity(value)));
    }

    private sealed class CustomTranscriptLoss : AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<double>
    {
        public override Tensor<double> ComputeTapeLoss(Tensor<double> predicted, Tensor<double> target) => target;
    }

    [Fact(Timeout = 600000)]
    public async Task TranscriptLoss_UsesTheConfiguredCrossEntropyOverride()
    {
        await Task.Yield();
        using var model = Small(new WhisperOptions { Seed = 4 });
        var recognizer = model.Recognizer;
        var (input, labels) = recognizer.TeacherForcing(new[] { 2425 }, "en");
        Assert.Same(labels, recognizer.TranscriptLoss(recognizer.Window(Audio()), input, labels, new CustomTranscriptLoss()));
    }

    [Fact(Timeout = 600000)]
    public async Task Load_RefusesAFileWithAnotherNetworksLayers()
    {
        await Task.Yield();
        using var other = Small(new WhisperOptions { Language = "en", Seed = 4 });
        other.Layers[0] = new DenseLayer<double>(4);
        other.Layers[0].Forward(new Tensor<double>(new[] { 1, 3 }));
        using var model = Small(new WhisperOptions { Language = "en", Seed = 5 });
        var error = Assert.ThrowsAny<Exception>(() => model.Deserialize(other.Serialize()));
        Assert.Contains("a different Whisper network", error.Message, StringComparison.Ordinal);
    }

    [Fact(Timeout = 600000)]
    public async Task Transcribe_ReadsTheWholeRecording_NotOnlyItsFirstWindow()
    {
        await Task.Yield();
        using var model = Small(new WhisperOptions { Language = "en", BeamSize = 1, MaxTokens = 8, Seed = 4 });
        var result = model.Recognizer.Transcriber.TranscribeAudio(Audio(), new[] { 0.0 }, false, "en", new Random(0));
        // Windows of 2 seconds over 7 seconds of audio.
        Assert.True(result.Segments.Max(s => s.Seek) >= 400, $"last window at frame {result.Segments.Max(s => s.Seek)}");
        var whole = model.Transcribe(Wave(Audio()), includeTimestamps: true);
        Assert.True(model.SupportsWordTimestamps);
        Assert.Equal(7.0, whole.DurationSeconds, 9);
        Assert.NotEmpty(whole.Segments);
        var temperatures = Enumerable.Range(0, 6).Select(i => 0.2 * i).ToArray();
        var words = model.Recognizer.Transcribe(Audio(), "en", wordTimestamps: true, temperatures);
        Assert.Equal(words.Segments.Select(s => (s.Text, s.StartTime, s.EndTime)),
            whole.Segments.Select(s => (s.Text, s.StartTime, s.EndTime)));
        Assert.Empty(model.Transcribe(Wave(Audio())).Segments);
        using var timed = Small(new WhisperOptions { Language = "en", BeamSize = 1, MaxTokens = 8, Seed = 4, ReturnTimestamps = true });
        Assert.NotEmpty(timed.Transcribe(Wave(Audio())).Segments);
    }

    [Fact(Timeout = 600000)]
    public async Task SampleRate_IsTheRecordings_AndTranslateChangesTheTask()
    {
        await Task.Yield();
        double[] Tone(int rate) => Enumerable.Range(0, 2 * rate).Select(i => 0.4 * Math.Sin(2 * Math.PI * 440 * i / rate)).ToArray();
        using var at16 = Small(new WhisperOptions { Seed = 4 });
        using var at48 = Small(new WhisperOptions { Seed = 4, SampleRate = 48000 });
        using var translating = Small(new WhisperOptions { Seed = 4, Translate = true });
        var logits = at16.Predict(Wave(Tone(16000)));
        Assert.Equal(new[] { 4, 51865 }, logits.Shape.ToArray());
        var resampled = at48.Predict(Wave(Tone(48000)));
        double largest = 0, translated = 0;
        for (int i = 0; i < logits.Length; i++) largest = Math.Max(largest, Math.Abs(logits.GetFlat(i) - resampled.GetFlat(i)));
        Assert.True(largest < 0.05, $"the same tone at 48 kHz moves the logits by {largest}");
        var other = translating.Predict(Wave(Tone(16000)));
        for (int i = 0; i < logits.Length; i++) translated = Math.Max(translated, Math.Abs(logits.GetFlat(i) - other.GetFlat(i)));
        Assert.True(translated > 0.01, "the translate token changes nothing");
        Assert.Equal(new[] { 50258, 50259, 50358, 50363 }, translating.Recognizer.Prompt("en"));
    }

    [Fact(Timeout = 600000)]
    public async Task SavedLoadedAndClonedModels_TranscribeIdentically()
    {
        await Task.Yield();
        WhisperOptions Options() => new() { Language = "en", BeamSize = 2, MaxTokens = 8, Seed = 4, Translate = true };
        using var model = Small(Options());
        model.Train(Wave(Audio()), Wave(new double[] { 2425, 11, 1002, 13 }));
        var audio = Wave(Audio());
        var logits = model.Predict(audio).ToArray();
        string text = model.Transcribe(audio).Text;
        using var clone = Assert.IsType<WhisperModel<double>>(model.DeepCopy());
        using var loaded = Small(Options());
        Assert.NotEqual(logits, loaded.Predict(audio).ToArray());
        loaded.Deserialize(model.Serialize());
        foreach (var copy in new[] { clone, loaded })
        {
            Assert.Equal(logits, copy.Predict(audio).ToArray());
            Assert.Equal(text, copy.Transcribe(audio).Text);
        }
    }

    [Fact(Timeout = 900000)]
    public async Task AiModelBuilder_TrainsAndPredicts()
    {
        await Task.Yield();
        const int clips = 10, samples = 16000;
        var features = new Tensor<double>(new[] { clips, samples });
        var labels = new Tensor<double>(new[] { clips, 4 });
        for (int c = 0; c < clips; c++)
        {
            for (int i = 0; i < samples; i++) features[c, i] = 0.4 * Math.Sin(2 * Math.PI * (200 + (60 * c)) * i / 16000);
            var tokens = new double[] { 2425, 11, 1002, 13 };
            for (int i = 0; i < tokens.Length; i++) labels[c, i] = tokens[i];
        }
        var untrained = Small(new WhisperOptions { Language = "en", BeamSize = 1, MaxTokens = 8, Seed = 4 });
        var one = Wave(Enumerable.Range(0, samples).Select(i => features[0, i]).ToArray());
        var before = untrained.Predict(one).ToArray();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(untrained)
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(features, labels))
            .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(untrained,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-3, MaxIterations = 2, BatchSize = 4 }))
            .BuildAsync();
        var predicted = result.Predict(one).ToArray();
        Assert.All(predicted, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        Assert.NotEqual(before, predicted);
        // It learned to write the transcript, which only the teacher-forced loss measures.
        double Loss(WhisperModel<double> model) => ((ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(one, Wave(new double[] { 2425, 11, 1002, 13 }));
        using var start = Small(new WhisperOptions { Language = "en", BeamSize = 1, MaxTokens = 8, Seed = 4 });
        double learned = Loss(Assert.IsType<WhisperModel<double>>(result.Model)), unlearned = Loss(start);
        Assert.True(learned < unlearned, $"{unlearned} -> {learned}");
        // The trained model's own state; AiModelResult.LoadModel cannot yet rebuild a network without an empty constructor.
        var built = Assert.IsType<WhisperModel<double>>(result.Model);
        // The builder's result predicts through a compiled graph, which may round the last digits differently.
        var direct = built.Predict(one).ToArray();
        for (int i = 0; i < direct.Length; i++) Assert.Equal(direct[i], predicted[i], 9);
        using var restored = Small(new WhisperOptions { Language = "en", BeamSize = 1, MaxTokens = 8, Seed = 9 });
        Assert.NotEqual(direct, restored.Predict(one).ToArray());
        restored.Deserialize(built.Serialize());
        Assert.Equal(direct, restored.Predict(one).ToArray());
    }

    [Fact]
    public void DistributionTargets_KeepTheirProbabilityMass()
    {
        using var model = Small(new WhisperOptions { Language = "en", Seed = 4 });
        var objective = (ITrainingObjectiveProvider<double>)model;
        var wave = Wave(Audio().Take(16000).ToArray());
        var target = new Tensor<double>(new[] { 1, 51865 });
        target[0, 2425] = 1;
        double hard = objective.EvaluateTrainingObjective(wave, Wave(new double[] { 2425 }));
        Assert.Equal(hard, objective.EvaluateTrainingObjective(wave, target), 9);
        target[0, 2425] = 0.75;
        target[0, 1002] = 0.25;
        Assert.NotEqual(hard, objective.EvaluateTrainingObjective(wave, target));
    }

    // After the three prompt tokens emit <|0.00|>, " Hello", <|0.50|>, end of text.
    private sealed class GreetingHead : DenseLayer<double>
    {
        public GreetingHead() : base(51865) { }

        protected override Tensor<double> ForwardTraced(Tensor<double> input)
        {
            int count = input.Length / input.Shape[^1];
            var logits = new Tensor<double>(new[] { 1, count, 51865 });
            for (int t = 0; t < count; t++)
                logits[0, t, t switch { 2 => 50364, 3 => 2425, 4 => 50389, _ => 50257 }] = 100;
            return logits;
        }
    }

    [Fact(Timeout = 600000)]
    public async Task SuppliedLayers_AreTranscribedToo()
    {
        await Task.Yield();
        var layers = AiDotNet.Helpers.LayerHelper<double>.CreateDefaultWhisperLayers(modelDim: 16, numEncoderLayers: 1, numDecoderLayers: 1, numHeads: 2,
            ffDim: 32, numMels: 80, maxFrames: 100, maxTokens: 16, vocabSize: 51865, dropoutRate: 0.0).ToList();
        layers[^1] = new GreetingHead();
        using var model = new WhisperModel<double>(Architecture(layers), new WhisperOptions
        {
            ModelSize = WhisperModelSize.Tiny, MaxAudioLengthSeconds = 1, MaxTokens = 4, BeamSize = 2, Language = "en",
        });
        var probabilities = model.DetectLanguageProbabilities(Wave(Audio()));
        Assert.Equal(99, probabilities.Count);
        Close(1.0, probabilities.Values.Sum(), 1e-9, "the probabilities' sum");
        Assert.False(model.SupportsWordTimestamps);
        var result = model.Transcribe(Wave(Audio().Take(16000).ToArray()), includeTimestamps: true);
        Assert.Single(result.Segments);
        Assert.Equal("en", result.Language);
        Assert.Equal("Hello", result.Text);
        Assert.Throws<ArgumentOutOfRangeException>(() => new WhisperModel<double>(Architecture(layers), new WhisperOptions { EncoderLayerCount = layers.Count }));
        // The split the default finds, given explicitly, is the same model; another split is not.
        int split = layers.FindIndex(l => l is EmbeddingLayer<double>);
        double English(int count) => new WhisperModel<double>(Architecture(layers), new WhisperOptions
        {
            ModelSize = WhisperModelSize.Tiny, MaxAudioLengthSeconds = 1, EncoderLayerCount = count,
        }).DetectLanguageProbabilities(Wave(Audio()))["en"];
        Assert.Equal(probabilities["en"], English(split), 12);
        Assert.ThrowsAny<Exception>(() => English(split + 1));
    }
}

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Audio.Whisper;
using AiDotNet.ComputerVision.Weights;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// The openai-whisper port against openai-whisper 20240930 (tools/reference-data/openai_whisper_reference.py), a tiny
/// random model of large-v3-turbo's layout: log-mel, encoder, decoder, language detection, the decoding logit filters,
/// greedy decoding, DTW word timing (English with punctuation, Chinese per character), add_word_timestamps and a whole
/// transcribe with word timestamps.
/// </summary>
public class OpenAiWhisperTests
{
    private static JObject? _fixture;

    internal static JObject Reference() => _fixture ??= Reference("openai_whisper_reference.json");

    internal static JObject Reference(string fileName)
    {
        string output = Path.Combine(AppContext.BaseDirectory, "Audio", "ReferenceData", fileName);
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); !File.Exists(output) && dir is not null; dir = dir.Parent)
            output = Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", "Audio", "ReferenceData", fileName);
        return JObject.Parse(File.ReadAllText(output));
    }

    private static double[] Values(JToken token) => token.Select(v => (double)v).ToArray();

    internal static double[] Floats(JToken token)
    {
        var bytes = Convert.FromBase64String((string)token!);
        return Enumerable.Range(0, bytes.Length / 4).Select(i => (double)BitConverter.ToSingle(bytes, 4 * i)).ToArray();
    }

    private static double[] Doubles(JToken token)
    {
        var bytes = Convert.FromBase64String((string)token!);
        return Enumerable.Range(0, bytes.Length / 8).Select(i => BitConverter.ToDouble(bytes, 8 * i)).ToArray();
    }

    private static void Close(double[] expected, double[] actual, string what, double tolerance = 1e-8)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * Math.Max(1, Math.Abs(expected[i])),
                $"{what}[{i}]: reference {expected[i]:R}, port {actual[i]:R}.");
    }

    internal static WhisperDimensions Dimensions()
    {
        var dims = Reference()["dims"]!;
        return new WhisperDimensions((int)dims["n_mels"]!, (int)dims["n_audio_ctx"]!, (int)dims["n_audio_state"]!, (int)dims["n_audio_head"]!,
            (int)dims["n_audio_layer"]!, (int)dims["n_vocab"]!, (int)dims["n_text_ctx"]!, (int)dims["n_text_state"]!, (int)dims["n_text_head"]!,
            (int)dims["n_text_layer"]!);
    }

    private static (OpenAiWhisperNetwork<double> Model, OpenAiWhisperTranscriber<double> Transcriber) Model()
    {
        var engine = AiDotNetEngine.Current;
        var model = new OpenAiWhisperNetwork<double>(engine, new List<LayerBase<double>>(), Dimensions(), new Random(0));
        Load(model);
        return (model, new OpenAiWhisperTranscriber<double>(engine, model));
    }

    /// <summary>Loads the reference model's weights, every one of them, as <paramref name="change"/> leaves them.</summary>
    internal static void Load(OpenAiWhisperNetwork<double> model, Action<string, double[]>? change = null)
    {
        var f = Reference();
        string path = Path.Combine(Path.GetTempPath(), $"whisper_{Guid.NewGuid():N}.safetensors");
        File.WriteAllBytes(path, Convert.FromBase64String((string)f["safetensors_base64"]!));
        var weights = new WeightLoader().LoadWeights(path);
        File.Delete(path);
        var used = new HashSet<string>();
        model.LoadTorchWeights((name, shape) =>
        {
            Assert.True(weights.ContainsKey(name), $"no tensor {name}");
            used.Add(name);
            var v = weights[name].ToVector().Select(x => (double)x).ToArray();
            Assert.Equal(shape.Aggregate(1, (a, b) => a * b), v.Length);
            change?.Invoke(name, v);
            return v;
        });
        Assert.Empty(weights.Keys.Where(k => !used.Contains(k)));
    }

    private static Tensor<double> Window(double[] audio, int mels)
    {
        var mel = OpenAiWhisperTranscriber<double>.LogMelSpectrogram(audio, mels, OpenAiWhisperTranscriber<double>.ChunkSamples);
        return OpenAiWhisperTranscriber<double>.Window(mel, 0, OpenAiWhisperTranscriber<double>.ChunkFrames);
    }

    private static void SameWords(JToken expected, IReadOnlyList<WhisperWordTiming> actual, string what)
    {
        var e = expected.ToArray();
        Assert.True(e.Length == actual.Count, $"{what}: {e.Length} words vs {actual.Count}: {string.Join("|", actual.Select(w => w.Word))}");
        for (int i = 0; i < e.Length; i++)
        {
            Assert.Equal((string)e[i]["word"]!, actual[i].Word);
            Assert.True(Math.Abs((double)e[i]["start"]! - actual[i].Start) < 1e-9 && Math.Abs((double)e[i]["end"]! - actual[i].End) < 1e-9,
                $"{what} '{actual[i].Word}': {(double)e[i]["start"]!}-{(double)e[i]["end"]!} vs {actual[i].Start}-{actual[i].End}");
            Close(new[] { (double)e[i]["probability"]! }, new[] { actual[i].Probability }, what + " probability");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task LogMel_MatchesOpenAiWhisper()
    {
        await Task.Yield();
        var f = Reference();
        int mels = (int)f["dims"]!["n_mels"]!;
        var mel = OpenAiWhisperTranscriber<double>.LogMelSpectrogram(Floats(f["short_audio"]!), mels);
        Assert.Equal(mels, mel.Shape[0]);
        Close(Values(f["short_mel"]!), mel.Contiguous().ToArray(), "mel");
    }

    [Fact(Timeout = 600000)]
    public async Task Network_MatchesOpenAiWhisper()
    {
        await Task.Yield();
        var f = Reference();
        var (model, transcriber) = Model();
        using var _ = new NoGradScope<double>();
        var features = model.Encode(Window(Floats(f["audio"]!), model.Dimensions.Mels));
        Close(Values(f["encoder"]!), features.ToArray().Take(40 * model.Dimensions.AudioState).ToArray(), "encoder");
        Close(new[] { (double)f["encoder_sum"]! }, new[] { features.ToArray().Sum() }, "encoder sum");
        var tokens = f["decoder_tokens"]!.Select(v => (int)v).ToArray();
        var logits = model.Logits(tokens, features);
        int v = model.Dimensions.Vocabulary;
        Close(Doubles(f["decoder_last_logits"]!), Enumerable.Range(0, v).Select(i => logits[tokens.Length - 1, i]).ToArray(), "logits");
        var probs = transcriber.DetectLanguage(features);
        foreach (var pair in (JObject)f["language_probs"]!) Close(new[] { (double)pair.Value! }, new[] { probs[pair.Key] }, "language " + pair.Key);
    }

    [Fact(Timeout = 120000)]
    public async Task LogitFilters_MatchDecodingTask()
    {
        await Task.Yield();
        var f = Reference();
        var (model, transcriber) = Model();
        var initial = transcriber.SotSequence("en");
        int k = 0;
        foreach (var c in f["filters"]!)
        {
            var sampled = c["sampled"]!.Select(x => (int)x).ToList();
            var scores = Enumerable.Range(0, model.Dimensions.Vocabulary).Select(i => 4 * Math.Sin(i * 0.618034 + k)).ToArray();
            transcriber.ApplyFilters(scores, initial.Concat(sampled).ToList(), initial.Length, 50);
            var runs = new List<int[]>();
            int? start = null;
            for (int i = 0; i <= scores.Length; i++)
            {
                bool allowed = i < scores.Length && !double.IsNegativeInfinity(scores[i]);
                if (allowed && start is null) start = i;
                if (!allowed && start is not null) { runs.Add(new[] { start.Value, i }); start = null; }
            }
            var expected = c["allowed"]!.Select(r => r.Select(x => (int)x).ToArray()).ToList();
            Assert.True(expected.Count == runs.Count && expected.Zip(runs, (a, b) => a.SequenceEqual(b)).All(x => x),
                $"case {k}: expected {string.Join(" ", expected.Take(6).Select(r => $"[{r[0]},{r[1]})"))}, got {string.Join(" ", runs.Take(6).Select(r => $"[{r[0]},{r[1]})"))}");
            k++;
        }
    }

    [Fact(Timeout = 600000)]
    public async Task DecodingAndWordTiming_MatchOpenAiWhisper()
    {
        await Task.Yield();
        var f = Reference();
        var (model, transcriber) = Model();
        var window = Window(Floats(f["audio"]!), model.Dimensions.Mels);
        var result = transcriber.Decode(window, 0.0, "en", null, new Random(0));
        var d = f["decode"]!;
        Assert.Equal(d["tokens"]!.Select(x => (int)x).ToList(), result.Tokens);
        Assert.Equal((string)d["text"]!, result.Text);
        Close(new[] { (double)d["avg_logprob"]!, (double)d["no_speech_prob"]! }, new[] { result.AvgLogprob, result.NoSpeechProb }, "decode");
        Close(new[] { (double)d["compression_ratio"]! }, new[] { result.CompressionRatio }, "compression ratio");
        SameWords(f["alignment_en"]!, transcriber.FindAlignment("en", f["alignment_en_tokens"]!.Select(x => (int)x).ToList(), window, 700), "english");
        SameWords(f["alignment_zh"]!, transcriber.FindAlignment("zh", f["alignment_zh_tokens"]!.Select(x => (int)x).ToList(), window, 700), "chinese");
        SameWords(f["alignment_decoded"]!, transcriber.FindAlignment("en", f["alignment_decoded_tokens"]!.Select(x => (int)x).ToList(), window, 700), "decoded");
        var segments = f["word_segments_in"]!.Select(s => new WhisperTranscriptSegment
        {
            Seek = (int)s["seek"]!, Start = (double)s["start"]!, End = (double)s["end"]!, Tokens = s["tokens"]!.Select(x => (int)x).ToList(),
        }).ToList();
        transcriber.AddWordTimestamps(segments, "en", window, 700, 0.0);
        var expected = f["word_timestamps"]!.ToArray();
        for (int i = 0; i < segments.Count; i++)
        {
            Assert.True(Math.Abs((double)expected[i]["start"]! - segments[i].Start) < 1e-9 && Math.Abs((double)expected[i]["end"]! - segments[i].End) < 1e-9,
                $"segment {i}: {(double)expected[i]["start"]!}-{(double)expected[i]["end"]!} vs {segments[i].Start}-{segments[i].End}");
            SameWords(expected[i]["words"]!, segments[i].Words, $"segment {i}");
        }
    }

    [Fact(Timeout = 900000)]
    public async Task Transcribe_MatchesOpenAiWhisper()
    {
        await Task.Yield();
        var f = Reference();
        var (_, transcriber) = Model();
        var result = transcriber.TranscribeAudio(Floats(f["audio"]!), new[] { 0.0 }, true, null, new Random(0));
        var t = f["transcribe"]!;
        Assert.Equal((string)t["language"]!, result.Language);
        Assert.Equal((string)t["text"]!, result.Text);
        var segments = t["segments"]!.ToArray();
        Assert.Equal(segments.Length, result.Segments.Count);
        for (int i = 0; i < segments.Length; i++)
        {
            var e = segments[i];
            var a = result.Segments[i];
            Assert.Equal((int)e["seek"]!, a.Seek);
            Assert.Equal((string)e["text"]!, a.Text);
            Assert.Equal(e["tokens"]!.Select(x => (int)x).ToList(), a.Tokens);
            Assert.True(Math.Abs((double)e["start"]! - a.Start) < 1e-9 && Math.Abs((double)e["end"]! - a.End) < 1e-9, $"segment {i} bounds");
            Close(new[] { (double)e["avg_logprob"]!, (double)e["no_speech_prob"]!, (double)e["compression_ratio"]! },
                new[] { a.AvgLogprob, a.NoSpeechProb, a.CompressionRatio }, $"segment {i}");
            SameWords(e["words"]!, a.Words, $"segment {i}");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task TeacherForcing_PreservesAdjacentIdsInHalfAndFloat()
    {
        await Task.Yield();
        CheckTrainingIds<Half>();
        CheckTrainingIds<float>();
    }

    private static void CheckTrainingIds<T>()
    {
        var engine = new CpuEngine();
        var dims = Dimensions();
        var recognizer = new WhisperRecognizer<T>(engine, new List<LayerBase<T>>(), dims, seed: 1);
        int[] prompt = { 50258, 50259, 50360, 50364 };
        int[] transcript = { 50000, 50001 };
        Assert.Equal(prompt, recognizer.Prompt("en"));
        var expected = prompt.Concat(transcript).ToArray();
        (Tensor<int> input, Tensor<T> labels) = recognizer.TeacherForcing(transcript, "en");
        Assert.Equal(expected, input.ToArray());
        Assert.Equal(new[] { 50000, 50001, 50257 }, engine.TensorArgMax(labels, 1).ToArray());

        var scalar = new Tensor<int>(transcript, new[] { 2 }).Cast<T>();
        var custom = new WhisperLayerBackend<T>(engine, dims, t => t, (ids, _) => ids);
        if (typeof(T) == typeof(Half))
        {
            Assert.Throws<ArgumentException>(() => recognizer.TranscriptTokens(scalar));
            Assert.Throws<NotSupportedException>(() => custom.DecoderInput(input));
        }
        else
        {
            Assert.Equal(expected, recognizer.TeacherForcingTarget(scalar, "en").Input.ToArray());
            Assert.Equal(expected, custom.DecoderInput(input).Cast<int>().ToArray());
        }

        // Keep the distribution for the loss even though the decoder uses its integer argmax.
        var probabilities = new float[2 * dims.Vocabulary];
        probabilities[50000] = probabilities[dims.Vocabulary + 50001] = 0.75f;
        probabilities[50001] = probabilities[dims.Vocabulary + 50000] = 0.25f;
        var soft = new Tensor<float>(probabilities, new[] { 2, dims.Vocabulary }).Cast<T>();
        Assert.Equal(expected, recognizer.TeacherForcingTarget(soft, "en").Input.ToArray());
        var (prefix, targets) = recognizer.TrainingRows(soft, "en");
        Assert.Equal(new[] { prompt.Length, dims.Vocabulary }, prefix.Shape.ToArray());
        Assert.Equal(soft.ToArray(), engine.TensorSlice(targets, new[] { 0, 0 }, soft.Shape.ToArray()).ToArray());

        // Distinct prompt and transcript rows contribute 1+2*2+3+2*7 = 22. A same-shape
        // transcript swap must change the compiled loss to 1+2*2+7+2*3 = 18 on replay.
        var table = new float[dims.Vocabulary];
        table[50258] = 1;
        table[50259] = 2;
        table[50000] = 3;
        table[50001] = 7;
        var weights = new Tensor<float>(table, new[] { dims.Vocabulary, 1 }).Cast<T>();
        var factors = new Tensor<int>(new[] { 1, 2, 0, 0, 1, 2 }, new[] { expected.Length, 1 }).Cast<T>();
        Tensor<T> Loss()
        {
            var rows = recognizer.DecoderRows(prefix, targets, prompt.Length);
            var embedded = recognizer.Network.TrainingEmbeddings(weights, rows);
            return engine.Reshape(engine.ReduceSum(engine.TensorMultiply(embedded, factors), null), new[] { 1 });
        }

        using var cache = new AiDotNet.Tensors.Engines.Compilation.CompiledModelCache<T>();
        var plan = cache.GetOrCompileTraining(soft.Shape.ToArray(), Loss, new[] { weights });
        Assert.Equal(22f, Loss().Cast<float>()[0]);
        Assert.Equal(22f, plan.Step().Cast<float>()[0]);
        var reverse = recognizer.TeacherForcing(new[] { 50001, 50000 }, "en").Labels;
        reverse.AsSpan().CopyTo(targets.AsWritableSpan());
        Assert.Equal(18f, Loss().Cast<float>()[0]);
        Assert.Equal(18f, plan.Step().Cast<float>()[0]);

        probabilities[50000] = probabilities[50001] = 0.5f;
        var tied = new Tensor<float>(probabilities, new[] { 2, dims.Vocabulary }).Cast<T>();
        var (selectors, tiedTargets) = recognizer.TrainingRows(tied, "en");
        var tiedRows = recognizer.DecoderRows(selectors, tiedTargets, prompt.Length);
        Assert.Equal(expected, engine.TensorArgMax(tiedRows, 1).ToArray());
        Assert.Equal(tied.ToArray(), engine.TensorSlice(tiedTargets, new[] { 0, 0 }, tied.Shape.ToArray()).ToArray());
    }

    // whisper clamps the mel power at 1e-10 before log10, so silence reads (log10(1e-10) + 4) / 4 = -1.5 in every
    // frame. In Half the scaled floor 1e-10 / s^2 rounds to 0 and log10(0) is -inf, so the floor must be applied as
    // -10 after the log; the double result is the same.
    [Fact(Timeout = 120000)]
    public async Task LogMel_SilenceReadsWhispersFloor_InHalfAndDouble()
    {
        await Task.Yield();
        var half = OpenAiWhisperTranscriber<Half>.LogMelSpectrogram(new double[1600], 80);
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<Half>();
        Assert.Equal(80, half.Shape[0]);
        Assert.Equal(10, half.Shape[1]);
        foreach (var v in half.Contiguous().ToArray()) Assert.Equal(-1.5, ops.ToDouble(v));
        var full = OpenAiWhisperTranscriber<double>.LogMelSpectrogram(new double[1600], 80);
        foreach (var v in full.Contiguous().ToArray()) Assert.Equal(-1.5, v);
    }

    // The log-mel is a feature of the waveform: the array code it replaced never reached the gradient tape, and on a
    // tape the backward of log10 at a silent frame (mel power 0) is NaN, all the way back to the samples. Half of
    // this recording is silence.
    [Fact(Timeout = 120000)]
    public async Task LogMel_IsComputedOffTheGradientTape()
    {
        await Task.Yield();
        var samples = new double[3200];
        for (int i = 0; i < 1600; i++) samples[i] = 0.3 * Math.Sin(2 * Math.PI * 440 * i / 16000.0);
        var audio = new Tensor<double>(new[] { samples.Length }, new Vector<double>(samples));
        using var tape = new GradientTape<double>();
        var mel = OpenAiWhisperTranscriber<double>.LogMelSpectrogram(audio, 80);
        Assert.Equal(0, tape.EntryCount);
        Assert.Equal(new[] { 80, 20 }, mel.Shape.ToArray());
        Assert.All(mel.Contiguous().ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    // whisper keeps every mel power down to eight decades below the loudest (the max - 8 clip). This recording's
    // second half is the same 1 kHz tone 68 dB quieter, 6.8 decades of power below the first, so whisper reads it
    // above the clip. Scaling each STFT component by the peak (to at most 1) put that frame's weighted power under
    // Half's smallest subnormal, and Half read the quiet frames as the clip floor, 0.3 below double; with the
    // components scaled to at most 128 Half follows double.
    [Fact(Timeout = 120000)]
    public async Task LogMel_InHalf_KeepsAQuietToneWhisperKeeps()
    {
        await Task.Yield();
        var samples = new double[16000];
        for (int i = 0; i < samples.Length; i++)
            samples[i] = (i < 8000 ? 0.5 : 2e-4) * Math.Sin(2 * Math.PI * 1000 * i / 16000.0);
        var full = OpenAiWhisperTranscriber<double>.LogMelSpectrogram(samples, 80).Contiguous();
        var half = OpenAiWhisperTranscriber<Half>.LogMelSpectrogram(samples, 80).Contiguous();
        Assert.Equal(new[] { 80, 100 }, full.Shape.ToArray());
        Assert.Equal(new[] { 80, 100 }, half.Shape.ToArray());
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<Half>();
        int band = 0;
        for (int m = 1; m < 80; m++) if (full[m, 75] > full[band, 75]) band = m;
        double clip = full.ToArray().Min();
        // Frames 52 to 98 see only the quiet tone; the tone's band sits well above whisper's clip there.
        Assert.True(full[band, 75] - clip > 0.1, $"fixture: quiet band {full[band, 75]} vs clip {clip}");
        for (int f = 55; f <= 95; f++)
        {
            double h = ops.ToDouble(half[band, f]);
            Assert.True(Math.Abs(h - full[band, f]) <= 0.02, $"frame {f}, band {band}: Half {h} vs double {full[band, f]} (clip {clip})");
        }
    }
}

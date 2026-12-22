using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Weights;
using AiDotNet.Audio.Pitch;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tests.ModelDone;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.StyleEmotion;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>
/// EmotiVoice has no paper: its released code (netease-youdao/EmotiVoice) is the reference. A tiny JETSGenerator built by
/// that code (tools/reference-data/emotivoice_reference.py) fixes the teacher-forced training pass, inference, the data
/// features and SimBERT's pooled output.
/// </summary>
public class EmotiVoicePaperTests
{
    private static JObject Reference(string fileName = "emotivoice_reference.json")
    {
        string output = Path.Combine(AppContext.BaseDirectory, "TextToSpeech", "ReferenceData", fileName);
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); !File.Exists(output) && dir is not null; dir = dir.Parent)
            output = Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", "TextToSpeech", "ReferenceData", fileName);
        return JObject.Parse(File.ReadAllText(output));
    }

    private static JToken At(JToken token, object key) => token[key] ?? throw new InvalidDataException($"The fixture has no '{key}'.");

    private static double[] Values(JToken token) => token.Select(v => (double)v).ToArray();

    private static Tensor<double> Vec(double[] values) => new(new[] { values.Length }, new Vector<double>(values));

    private static int[] Ints(JToken token) => token.Select(v => (int)v).ToArray();

    private static void Close(double[] expected, double[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-8 * Math.Max(1, Math.Abs(expected[i])),
                $"{what}[{i}]: reference {expected[i]:R}, port {actual[i]:R}.");
    }

    private static void Close(double[] expected, Tensor<double> actual, string what) => Close(expected, actual.ToArray(), what);

    private static Tensor<double> Row(double[] values) => new(new[] { 1, values.Length }, new Vector<double>(values));

    private static (EmotiVoice<double> Model, JObject Fixture) Model(Action<EmotiVoiceOptions>? configure = null,
        Func<string, double[], double[]>? change = null)
    {
        var fixture = Reference();
        var options = new EmotiVoiceOptions
        {
            SampleRate = 16000, HopSize = 16, FftSize = 64, WindowLength = 64, MelChannels = 10, HiddenDim = 16, VocabSize = 20,
            SpeakerCount = 3, Heads = 2, EncoderLayers = 2, DecoderLayers = 2, VarianceChannels = 16, UpsampleRates = new[] { 4, 4 },
            UpsampleKernels = new[] { 8, 8 }, UpsampleInitialChannels = 16, SegmentFrames = 4,
            StyleBert = new BertConfiguration { VocabSize = 30, Hidden = 8, Layers = 2, Heads = 2, Intermediate = 16, MaxPositions = 32 },
        };
        configure?.Invoke(options);
        var model = new EmotiVoice<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 1, outputSize: 1), options);
        model.SetTrainingMode(false);
        var (stored, unused) = Weights(fixture, "safetensors_base64");
        TorchReader read = (name, shape) => change is null ? stored(name, shape) : change(name, stored(name, shape));
        model.LoadReferenceWeights(read, name => Tensors(fixture, "safetensors_base64").ContainsKey(name) ? read(name, Array.Empty<int>()) : null);
        Assert.Empty(unused());
        string bert = Path.Combine(Path.GetTempPath(), $"emotivoice_bert_{Guid.NewGuid():N}.safetensors");
        File.WriteAllBytes(bert, Convert.FromBase64String((string)fixture["bert_safetensors_base64"]!));
        model.LoadStyleEncoderWeights(bert);
        File.Delete(bert);
        return (model, fixture);
    }

    private static readonly Dictionary<string, Dictionary<string, Tensor<float>>> Cache = new();

    private static Dictionary<string, Tensor<float>> Tensors(JObject fixture, string key)
    {
        string blob = (string)fixture[key]!;
        lock (Cache)
        {
            if (Cache.TryGetValue(blob, out var cached)) return cached;
            string path = Path.Combine(Path.GetTempPath(), $"emotivoice_{Guid.NewGuid():N}.safetensors");
            File.WriteAllBytes(path, Convert.FromBase64String(blob));
            var weights = new WeightLoader().LoadWeights(path);
            File.Delete(path);
            return Cache[blob] = weights;
        }
    }

    /// <summary>A reader over the fixture's weights that records which tensors were read (shape checked when given).</summary>
    private static (TorchReader Read, Func<IEnumerable<string>> Unused) Weights(JObject fixture, string key)
    {
        var weights = Tensors(fixture, key);
        var used = new HashSet<string>();
        TorchReader read = (name, shape) =>
        {
            Assert.True(weights.ContainsKey(name), $"The reference has no tensor '{name}'.");
            if (shape.Length > 0) Assert.Equal(shape.Aggregate(1, (a, b) => a * b), weights[name].Length);
            used.Add(name);
            return weights[name].ToVector().Select(v => (double)v).ToArray();
        };
        return (read, () => weights.Keys.Where(k => !used.Contains(k)).ToList());
    }

    [Fact(Timeout = 300000)]
    public async Task TrainingPass_MatchesJetsGenerator()
    {
        await Task.Yield();
        var (model, f) = Model();
        int frames = (int)f["frames"]!, mels = (int)f["config"]!["n_mels"]!, hop = (int)f["hop"]!, segment = (int)f["config"]!["segment_size"]!;
        var mel = Values(f["mel"]!);
        var target = new Tensor<double>(new[] { frames, mels });
        for (int t = 0; t < frames; t++)
            for (int m = 0; m < mels; m++) target[t, m] = mel[m * frames + t];
        int start = (int)f["segment_start"]!;
        var real = Values(f["real_wave"]!).Skip(start * hop).Take(segment * hop).ToArray();
        var step = new EmotiVoice<double>.Step
        {
            Phonemes = Ints(f["phonemes"]!), Speaker = (int)f["speaker"]!, Style = Row(Values(f["style"]!)), Content = Row(Values(f["content"]!)),
            Mel = target, Pitch = Vec(Values(f["pitch_frames"]!)), Energy = Vec(Values(f["energy_frames"]!)), Start = start,
            Wave = new Tensor<double>(new[] { real.Length }, new Vector<double>(real)),
        };
        var pass = model.Generate(step, training: false, withLosses: true, adversarialTerms: false);
        Close(Values(f["conditioned"]!), pass.Conditioned, "conditioned");
        Close(Values(f["log_p_attn"]!), pass.LogP, "log_p_attn");
        Assert.Equal(Ints(f["durations"]!), pass.Durations);
        Close(Values(f["bin_loss"]!), pass.Binarization!, "binarization loss");
        Close(Values(f["forward_sum"]!), pass.ForwardSum!, "forward-sum loss");
        Close(Values(f["pitch_targets"]!), pass.PitchTargets, "pitch targets");
        Close(Values(f["energy_targets"]!), pass.EnergyTargets, "energy targets");
        Close(Values(f["pitch_predictions"]!), pass.PitchOut, "pitch predictions");
        Close(Values(f["energy_predictions"]!), pass.EnergyOut, "energy predictions");
        Close(Values(f["log_duration_predictions"]!), pass.DurationOut, "log-duration predictions");
        var losses = Values(f["prosody_losses"]!);
        Close(new[] { losses[0] }, pass.Duration!, "duration loss");
        Close(new[] { losses[1] }, pass.Pitch!, "pitch loss");
        Close(new[] { losses[2] }, pass.Energy!, "energy loss");
        Close(Values(f["latent"]!), pass.Latent, "latent");
        Close(Values(f["wave"]!), pass.Wave, "segment waveform");
        Close(Values(f["training_mel"]!), model.TrainingMel(pass.Wave), "training mel");
        Close(Values(f["mel_loss"]!), pass.Mel!, "mel loss");
    }

    [Fact(Timeout = 300000)]
    [Trait("Category", "ModelDone")]
    public async Task Inference_MatchesJetsGenerator()
    {
        await Task.Yield();
        var (model, f) = Model();
        var wave = model.SynthesizeWave(Ints(f["phonemes"]!), (int)f["speaker"]!, Row(Values(f["style"]!)), Row(Values(f["content"]!)), new Random(0));
        Close(Values(f["inference_wave"]!), wave, "inference waveform");
        var evidence = new ModelDoneEvidence(GetType(), typeof(EmotiVoice<>), ModelDonePoint.Output, ModelReferenceKind.Official,
            "tests/AiDotNet.Tests/TextToSpeech/ReferenceData/emotivoice_reference.json");
        evidence.Compare("output", f["inference_wave"] is { } stored ? Values(stored) : Array.Empty<double>(), wave.ToArray());
        evidence.Complete();
    }

    /// <summary>One trained tensor: its PyTorch name, our tensor, and whether ours is the transposed matrix.</summary>
    private sealed class Trained
    {
        public string Name = "";
        public Tensor<double> Tensor = new(new[] { 0 });
        public int Rows, Columns;
        public bool Transposed;

        /// <summary>Values laid out like ours, in PyTorch's order.</summary>
        public double[] InTorchOrder(double[] values)
        {
            if (!Transposed) return values;
            var result = new double[values.Length];
            for (int r = 0; r < Rows; r++)
                for (int c = 0; c < Columns; c++) result[r * Columns + c] = values[c * Rows + r];
            return result;
        }
    }

    // emotivoice_training_reference.py's digest: two projections, the norm and two values.
    private static double[] Digest(double[] v)
    {
        double cos = 0, sin = 0, squares = 0;
        for (int i = 0; i < v.Length; i++)
        {
            cos += v[i] * Math.Cos(i + 1);
            sin += v[i] * Math.Sin(2 * i + 1);
            squares += v[i] * v[i];
        }
        return new[] { cos, sin, Math.Sqrt(squares), v[0], v[v.Length / 2] };
    }

    // Finds each reference tensor among the model's parameters by its loaded values, which are all different.
    private static List<Trained> Match(List<Tensor<double>> parameters, Dictionary<string, (double[] Values, int[] Shape)> loaded)
    {
        var remaining = new List<Tensor<double>>(parameters);
        var result = new List<Trained>();
        foreach (var name in loaded.Keys.OrderBy(k => k, StringComparer.Ordinal))
        {
            var (values, shape) = loaded[name];
            bool matrix = shape.Length == 2 && shape[0] > 1 && shape[1] > 1;
            var plain = new Trained { Name = name };
            var transposed = new Trained { Name = name, Transposed = true, Rows = shape.Length > 0 ? shape[0] : 1, Columns = matrix ? shape[1] : 1 };
            var found = new List<Trained>();
            foreach (var parameter in remaining.Where(p => p.Length == values.Length && p[0] == values[0]))
            {
                var ours = parameter.ToArray();
                var match = plain.InTorchOrder(ours).SequenceEqual(values) ? plain
                    : matrix && transposed.InTorchOrder(ours).SequenceEqual(values) ? transposed : null;
                if (match is null) continue;
                match.Tensor = parameter;
                found.Add(match);
            }
            Assert.True(found.Count == 1, $"{name} matches {found.Count} parameters.");
            remaining.RemoveAll(p => ReferenceEquals(p, found[0].Tensor));
            result.Add(found[0]);
        }
        return result;
    }

    [Fact(Timeout = 600000)]
    [Trait("Category", "ModelDone")]
    [Covers(typeof(EmotiVoice<>), nameof(EmotiVoice<double>.Train))]
    public async Task TwoUpdates_MatchTheReleasedTrainingScript()
    {
        await Task.Yield();
        const string fileName = "emotivoice_training_reference.json";
        var reference = Reference(fileName);
        int frames = (int)At(reference, "frames"), segment = 4;
        var starts = Ints(At(reference, "starts"));

        // The reference fixes the two random segments. This looks for the sampling seed that draws the same two.
        int Start(int seed) => (int)(AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed).NextDouble() * (frames - segment));
        int samplingSeed = -1, firstDraw = 0;
        for (int seed = 0; seed < 3_000_000 && samplingSeed < 0; seed++)
        {
            var draws = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
            firstDraw = draws.Next();
            if (Start(firstDraw) == starts[0] && Start(draws.Next()) == starts[1]) samplingSeed = seed;
        }
        Assert.True(samplingSeed >= 0, "No sampling seed draws the reference's segments.");

        // The generator's weights, each tensor shifted by its own sine as in the script.
        var loaded = new Dictionary<string, (double[] Values, int[] Shape)>();
        string Released(string name) => name.Replace("parametrizations.weight.original0", "weight_g").Replace("parametrizations.weight.original1", "weight_v");
        var generatorTensors = Tensors(Reference(), "safetensors_base64");
        var order = generatorTensors.Keys.OrderBy(k => k, StringComparer.Ordinal).ToList();
        foreach (var name in order)
        {
            int k = order.IndexOf(name);
            loaded["g." + Released(name)] = (generatorTensors[name].ToArray().Select((v, i) => v + 0.01 * Math.Sin(1 + 31 * k + i)).ToArray(),
                generatorTensors[name].Shape.ToArray());
        }
        var (model, f) = Model(o =>
        {
            o.DropoutRate = 0;
            o.DurationDropout = 0;
            o.VarianceDropout = 0;
            o.DiscriminatorWidthDivisor = (int)At(reference, "divisor");
            o.SamplingSeed = samplingSeed;
        }, (name, _) => loaded["g." + Released(name)].Values);

        // The release keeps the period and scale discriminators apart; ours are numbered through.
        var discriminatorTensors = Tensors(reference, "discriminators_base64");
        model.Discriminators.LoadTorch(TorchTensorSource.From(discriminatorTensors).WithNames(name =>
        {
            var parts = name.Split('.');
            int k = int.Parse(parts[1], System.Globalization.CultureInfo.InvariantCulture);
            parts[0] = k < 5 ? "mpd.discriminators" : "msd.discriminators";
            parts[1] = (k < 5 ? k : k - 5).ToString(System.Globalization.CultureInfo.InvariantCulture);
            return string.Join(".", parts);
        }), scalesFirst: false);
        foreach (var pair in discriminatorTensors)
        {
            // A spectrally normalized convolution's weight_u and weight_v are state, not weights.
            bool spectral = discriminatorTensors.ContainsKey(pair.Key.Substring(0, pair.Key.LastIndexOf('.')) + ".weight_orig");
            if (spectral && (pair.Key.EndsWith(".weight_u", StringComparison.Ordinal) || pair.Key.EndsWith(".weight_v", StringComparison.Ordinal))) continue;
            loaded["d." + pair.Key] = (pair.Value.ToArray().Select(v => (double)v).ToArray(), pair.Value.Shape.ToArray());
        }

        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(model.LayersIncludingComponents()).ToList();
        var trained = Match(parameters, loaded);
        var voice = Values(At(f, "voice"));
        var sample = new TtsTrainingSample<double>
        {
            Tokens = Vec(Ints(At(f, "phonemes")).Select(v => (double)v).ToArray()), Audio = Vec(voice), SpeakerId = (int)At(f, "speaker"),
            Description = Vec(Ints(At(f, "style_ids")).Select(v => (double)v).ToArray()),
            Transcript = Vec(Ints(At(reference, "content_ids")).Select(v => (double)v).ToArray()),
        };

        var zeroGradient = new HashSet<string>(At(reference, "zero_gradient").Select(v => v.ToString()));
        var evidence = new ModelDoneEvidence(GetType(), typeof(EmotiVoice<>), ModelDonePoint.TrainingStep, ModelReferenceKind.Official,
            "tests/AiDotNet.Tests/TextToSpeech/ReferenceData/" + fileName);
        var wrong = new List<string>();
        void CompareAll(string quantity, string what, JToken expected, Func<Trained, double[]> values)
        {
            var want = new List<double>();
            var have = new List<double>();
            foreach (var tensor in trained.Where(t => !zeroGradient.Contains(t.Name)))
            {
                var stored = expected[tensor.Name] is { } token ? Values(token) : Array.Empty<double>();
                Assert.True(stored.Length == 5, $"The reference has no {what} of {tensor.Name}.");
                var ours = Digest(tensor.InTorchOrder(values(tensor)));
                want.AddRange(stored);
                have.AddRange(ours);
                double error = Enumerable.Range(0, 5).Max(i => Math.Abs(stored[i] - ours[i]) / Math.Max(1, Math.Abs(stored[i])));
                if (!(error <= ModelDoneEvidence.Tolerance)) wrong.Add($"{what} of {tensor.Name}: {error:R}");
            }
            evidence.Compare(quantity, want, have);
        }

        // Both objectives' gradients at the start, with the discriminators' power iterations at rest.
        Assert.Equal(frames, model.Prepare(sample, firstDraw, training: true).Mel.Shape[0]);
        var startLosses = new double[2];
        var gradients = new Dictionary<string, double[]>();
        void Gradients(string prefix, int index, Func<Tensor<double>> objective)
        {
            var owned = trained.Where(t => t.Name.StartsWith(prefix, StringComparison.Ordinal)).ToList();
            using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>();
            var loss = objective();
            startLosses[index] = loss[0];
            var computed = tape.ComputeGradients(loss, sources: owned.Select(t => t.Tensor).ToList());
            foreach (var tensor in owned)
            {
                Assert.True(computed.TryGetValue(tensor.Tensor, out var gradient) && gradient is not null, $"{tensor.Name} has no gradient.");
                gradients[tensor.Name] = computed[tensor.Tensor].ToArray();
            }
        }
        model.SetTrainingMode(false);
        var step = model.Prepare(sample, firstDraw, training: true);
        Assert.Equal(starts[0], step.Start);
        var generated = Vec(model.Generate(step, training: false, withLosses: false).Wave.ToArray());
        Gradients("d.", 0, () => model.DiscriminatorLoss(model.Discriminators.Forward(step.Wave), model.Discriminators.Forward(generated)));
        Gradients("g.", 1, () => model.Generate(step, training: false, withLosses: true).Loss
            ?? throw new InvalidOperationException("The generator returned no loss."));
        evidence.Compare("loss", Values(At(reference, "start_losses")), startLosses);
        CompareAll("gradients", "gradient", At(reference, "gradients"), t => gradients[t.Name]);
        foreach (var name in zeroGradient)
            Assert.All(gradients[name], v => Assert.True(Math.Abs(v) < 1e-12, $"{name} has the gradient {v:R}; the reference has none."));

        // Two real updates through the public entry point.
        double rate = (double)At(At(reference, "optimizer"), "lr");
        var frozen = parameters.Where(p => !trained.Any(t => ReferenceEquals(t.Tensor, p))).Select(p => (Parameter: p, Before: p.ToArray())).ToList();
        Assert.NotEmpty(frozen);   // SimBERT and its classifiers
        model.SetTrainingMode(true);
        for (int update = 0; update < starts.Length; update++)
        {
            var before = trained.ToDictionary(t => t.Name, t => t.Tensor.ToArray());
            double loss = model.Train(sample);
            evidence.Compare("loss", new[] { (double)At(At(reference, "losses"), update) }, new[] { loss });
            double[] Change(Trained t) => t.Tensor.ToArray().Zip(before[t.Name], (after, old) => (after - old) / rate).ToArray();
            CompareAll("weights", $"update {update + 1}", At(At(reference, "updates"), update), Change);
            // Adam turns the rounding left in these gradients (below 1e-12) into at most 1e-12 / epsilon of a step.
            foreach (var tensor in trained.Where(t => zeroGradient.Contains(t.Name)))
                Assert.All(Change(tensor), v => Assert.True(Math.Abs(v) < 1e-3, $"{tensor.Name} moved by {v:R} steps; the reference leaves it."));
        }

        foreach (var (parameter, before) in frozen) Assert.Equal(before, parameter.ToArray());
        Assert.True(wrong.Count == 0, $"{wrong.Count} tensors differ:\n  " + string.Join("\n  ", wrong.Take(40)));
        evidence.Complete();
    }

    [Fact(Timeout = 300000)]
    [Trait("Category", "ModelDone")]
    [Covers(typeof(EmotiVoice<>), nameof(EmotiVoice<double>.StyleEmbedding))]
    public async Task StyleEncoder_MatchesBertPooler()
    {
        await Task.Yield();
        var (model, f) = Model();
        Close(Values(f["pooled"]!), model.StyleEmbedding(Ints(f["style_ids"]!)), "pooled");
    }

    [Fact(Timeout = 300000)]
    [Trait("Category", "ModelDone")]
    [Covers(typeof(EmotiVoice<>), nameof(EmotiVoice<double>.StyleTokens))]
    public async Task StyleTokens_MatchSimBertTokenizer()
    {
        await Task.Yield();
        var f = Reference();
        var prompts = f["prompts"]!.Select(v => (string)v!).ToArray();
        var expected = f["prompt_tokens"]!.Select(Ints).ToArray();
        var model = new EmotiVoice<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 1, outputSize: 1), new EmotiVoiceOptions { HiddenDim = 16, Heads = 2, EncoderLayers = 1, DecoderLayers = 1, VarianceChannels = 16,
            UpsampleRates = new[] { 16, 16 }, UpsampleKernels = new[] { 32, 32 }, UpsampleInitialChannels = 16, DiscriminatorWidthDivisor = 16,
            StyleBertHidden = 8, StyleBertLayers = 1, StyleBertHeads = 2, StyleBertIntermediate = 16 });
        for (int i = 0; i < prompts.Length; i++)
            Assert.Equal(expected[i], model.StyleTokens(prompts[i]));
    }

    [Fact(Timeout = 300000)]
    public async Task DataFeatures_MatchTheLoader()
    {
        await Task.Yield();
        var (model, f) = Model();
        int sr = (int)f["sr"]!, fft = (int)f["fft"]!, hop = (int)f["hop"]!, mels = (int)f["config"]!["n_mels"]!;
        var voice = Vec(Values(f["voice"]!));
        var mel = new TacotronSpectrogram(sr, fft, hop, fft, mels, 0, 8000).LogMel(voice);   // [frames, mels], row-major
        Close(Values(f["target_mel"]!), mel, "target mel");
        var f0 = new WorldPitchDetector<double>(sr).EstimateF0(voice, 1000.0 * hop / sr).F0;
        Close(Values(f["pitch"]!), EmotiVoice<double>.ContinuousPitch(f0), "pitch");
        Close(Values(f["energy"]!), model.FrameEnergy(voice), "energy");
        Close(Values(f["trimmed"]!), model.Trim(voice), "trimmed");
    }
}

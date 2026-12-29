using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Audio.MusicGen;
using AiDotNet.Data.Audio;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.Classic;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>
/// A text-to-speech model its paper trains on <see cref="TtsTrainingSample{T}"/> supervision trains through
/// <c>AiModelBuilder.Build(samples)</c>: the facade runs the epochs on the model's own objective, holds samples out,
/// and reports the per-epoch losses on the result.
/// </summary>
/// <remarks>
/// FastSpeech 2 is the subject because it refuses token/mel training (it needs forced-alignment durations), so the
/// ordinary <c>Build(features, labels)</c> cannot train it; before <c>Build(samples)</c> the only route was calling
/// <c>Train(TtsTrainingSample)</c> on the model, past the facade.
/// </remarks>
public class SampleObjectiveFacadeTrainingTests
{
    private static FastSpeech2<double> CreateModel() =>
        new FastSpeech2<double>(Architecture(), SmallOptions(), Adam());

    private static NeuralNetworkArchitecture<double> Architecture() =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 16, outputSize: 80);

    // Plain Adam at 1e-3: the paper's Noam schedule warms up over 4000 steps and would barely move in a test.
    private static AiDotNet.Optimizers.AdamOptimizer<double, Tensor<double>, Tensor<double>> Adam() => new(null);

    private static FastSpeech2Options SmallOptions()
    {
        return new FastSpeech2Options
        {
            EncoderDim = 32,
            HiddenDim = 32,
            NumHeads = 2,
            NumEncoderLayers = 1,
            NumDecoderLayers = 1,
            FftFilterSize = 64,
            VariancePredictorFilterSize = 32,
            VariancePredictorDropout = 0.0,
            DropoutRate = 0.0,
            // The energy target is raw frame energy whose MSE needs thousands of steps; ablated as in FastSpeech2PaperTests.
            UseEnergyPredictor = false,
        };
    }

    /// <summary>
    /// FastSpeech 2 whose held-out objective follows a script, one value per epoch, and which records its parameters
    /// at each epoch's evaluation (after that epoch's training steps).
    /// </summary>
    private sealed class ScriptedObjectiveFastSpeech2 : FastSpeech2<double>
    {
        private readonly double[] _script;
        private int _evaluations;

        public ScriptedObjectiveFastSpeech2(double[] script)
            : base(Architecture(), SmallOptions(), Adam()) => _script = script;

        public List<Vector<double>> ParametersAtEvaluation { get; } = new();

        // State outside the parameters that training changes, as running statistics do: it travels only through the
        // serialized model, so a parameters-only restore would leave it at the last epoch's value.
        public int Buffer { get; private set; }

        public override double EvaluateTrainingObjective(TtsTrainingSample<double> sample)
        {
            Buffer++;
            ParametersAtEvaluation.Add(GetParameters().Clone());
            return _script[_evaluations++];
        }

        protected override void SerializeNetworkSpecificData(BinaryWriter writer)
        {
            base.SerializeNetworkSpecificData(writer);
            writer.Write(Buffer);
        }

        protected override void DeserializeNetworkSpecificData(BinaryReader reader)
        {
            base.DeserializeNetworkSpecificData(reader);
            Buffer = reader.ReadInt32();
        }
    }

    /// <summary>Without one comparable held-out score, the last epoch is returned and the result says so.</summary>
    [Fact(Timeout = 180000)]
    public async Task Build_WithoutAFiniteHeldOutScore_ReportsTheLastEpoch()
    {
        await Task.Yield();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(new ScriptedObjectiveFastSpeech2(new[] { double.NaN, double.PositiveInfinity }))
            .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 2, EarlyStoppingPatience = 0 })
            .BuildAsync(Enumerable.Range(0, 10).Select(Sample).ToList());

        Assert.Equal(2, result.ReturnedEpoch);
        Assert.Contains("no epoch had a finite validation score", Assert.Single(result.TrainingNotices));
    }

    [Theory(Timeout = 180000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Build_EarlyStopping_ReturnsTheBestHeldOutEpochsModel(bool restoreBestModel)
    {
        await Task.Yield();
        // Ten samples hold one out, so each epoch evaluates once. The objective is best at epoch 2 (1.0) and does
        // not improve for the next two, so patience 2 stops after epoch 4.
        var model = new ScriptedObjectiveFastSpeech2(new[] { 3.0, 1.0, 2.0, 2.0, 2.0, 2.0 });
        var samples = Enumerable.Range(0, 10).Select(Sample).ToList();

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions
            {
                Epochs = 6,
                EarlyStoppingPatience = 2,
                RestoreBestModel = restoreBestModel,
            })
            .BuildAsync(samples);

        Assert.Equal(new[] { 3.0, 1.0, 2.0, 2.0 }, result.GetTrainingMetricsHistory()!["validation_loss"]);
        Assert.Equal(4, model.ParametersAtEvaluation.Count);
        var best = model.ParametersAtEvaluation[1].ToArray();
        var last = model.ParametersAtEvaluation[3].ToArray();
        Assert.NotEqual(best, last);   // training moved the parameters, so the check below can tell them apart
        Assert.Equal(restoreBestModel ? best : last, model.GetParameters().ToArray());
        Assert.Equal(restoreBestModel ? 2 : 4, model.Buffer);
        Assert.Same(model, result.Model);
    }

    [Fact(Timeout = 180000)]
    public async Task Build_AStoppingCriterionAlone_StopsTraining()
    {
        await Task.Yield();
        var criterion = new StopAtSecondEpoch();
        var result = await ((AiModelBuilder<double, Tensor<double>, Tensor<double>>)
                new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                    .ConfigureModel(new ScriptedObjectiveFastSpeech2(new[] { 5.0, 4.0, 3.0, 2.0 }))
                    .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 4 })
                    .ConfigureStoppingCriterion(criterion))
            .BuildAsync(Enumerable.Range(0, 10).Select(Sample).ToList());

        Assert.Equal(2, criterion.Asked);
        Assert.Equal(new[] { 5.0, 4.0 }, result.GetTrainingMetricsHistory()?["validation_loss"]);
    }

    private sealed class StopAtSecondEpoch : AiDotNet.ActiveLearning.Interfaces.IStoppingCriterion<double>
    {
        public int Asked { get; private set; }

        public string Name => "Second epoch";

        public string Description => "Stops at the second epoch.";

        public bool ShouldStop(AiDotNet.ActiveLearning.Interfaces.ActiveLearningContext<double> context) => ++Asked == 2;

        public double GetProgress(AiDotNet.ActiveLearning.Interfaces.ActiveLearningContext<double> context) => 0.0;

        public void Reset() => Asked = 0;
    }

    [Fact(Timeout = 180000)]
    public async Task Build_EarlyStopping_RestoringTheBestEpoch_KeepsTheTrainingMode()
    {
        await Task.Yield();
        async Task<bool> TrainingModeAfterBuild(bool restoreBestModel)
        {
            var model = new ScriptedObjectiveFastSpeech2(new[] { 3.0, 1.0, 2.0, 2.0, 2.0, 2.0 });
            await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(model)
                .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions
                {
                    Epochs = 6,
                    EarlyStoppingPatience = 2,
                    RestoreBestModel = restoreBestModel,
                })
                .BuildAsync(Enumerable.Range(0, 10).Select(Sample).ToList());
            return model.IsTrainingMode;
        }

        // Restoring deserializes the model, which can leave a network in inference mode; the restored model ends in
        // the mode a build without the restore ends in.
        Assert.Equal(await TrainingModeAfterBuild(false), await TrainingModeAfterBuild(true));
    }

    private static Tensor<double> Recording(double baseHz)
    {
        const int fs = 22050;
        const double seconds = 0.3;
        int n = (int)(fs * seconds);
        var x = new Tensor<double>(new[] { n });
        double phase = 0;
        for (int i = 0; i < n; i++)
        {
            double t = (double)i / fs;
            phase += 2 * Math.PI * (baseHz + 100.0 * t / seconds) / fs;
            double v = 0;
            for (int h = 1; h < 6; h++) v += 0.3 * Math.Sin(h * phase) / h;
            x[i] = v;
        }
        return x;
    }

    private static TtsTrainingSample<double> Sample(int seed)
    {
        var audio = Recording(110.0 + 10 * seed);
        int frames = new TacotronSpectrogram().FrameCount(audio.Length);
        const int count = 8;
        var tokens = new Tensor<double>(new[] { count });
        for (int i = 0; i < count; i++) tokens[i] = 10 + (i * 7 + seed * 3) % 60;
        return new TtsTrainingSample<double>
        {
            Tokens = tokens,
            Audio = audio,
            Durations = Enumerable.Range(0, count).Select(i => frames / count + (i < frames % count ? 1 : 0)).ToArray(),
        };
    }

    [Fact(Timeout = 180000)]
    public async Task Build_TrainsASampleObjectiveModel_WithFallingLoss()
    {
        await Task.Yield();
        var model = CreateModel();
        var samples = new List<TtsTrainingSample<double>> { Sample(0) };

        var result = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 30 })
            .Build(samples);

        var history = result.GetTrainingMetricsHistory();
        Assert.NotNull(history);
        var losses = history!["train_loss"];
        Assert.Equal(30, losses.Count);
        Assert.All(losses, loss => Assert.True(AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(loss), $"Non-finite loss {loss}."));
        Assert.True(losses[losses.Count - 1] < losses[0] * 0.5,
            $"The FastSpeech 2 objective did not halve through the facade: {losses[0]} -> {losses[losses.Count - 1]}.");
        Assert.False(history.ContainsKey("validation_loss"), "One sample cannot be split; nothing should be held out.");
    }

    [Fact(Timeout = 180000)]
    public async Task Build_WithDefaults_HoldsSamplesOutAndMeasuresThem()
    {
        await Task.Yield();
        var model = CreateModel();
        var samples = Enumerable.Range(0, 10).Select(Sample).ToList();

        // Only the epoch count changes; the held-out fraction, shuffling and early stopping keep their defaults.
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 3 })
            .BuildAsync(samples);

        var history = result.GetTrainingMetricsHistory();
        Assert.NotNull(history);
        Assert.Equal(3, history!["train_loss"].Count);
        Assert.Equal(3, history["validation_loss"].Count);
        Assert.All(history["validation_loss"], loss => Assert.True(AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(loss)));
        Assert.True(history["validation_loss"][2] < history["validation_loss"][0],
            $"The held-out objective did not fall: {string.Join(", ", history["validation_loss"])}.");
        Assert.Same(model, result.Model);
    }

    [Fact(Timeout = 60000)]
    public async Task Build_RejectsSamplesTheModelDoesNotTrainOn()
    {
        await Task.Yield();
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(CreateModel());
        var samples = new List<MusicGenTrainingSample<double>> { new() { Audio = new Tensor<double>(new[] { 16 }) } };

        var error = Assert.Throws<InvalidOperationException>(() => builder.Build(samples));
        Assert.Contains("MusicGenTrainingSample", error.Message);
    }

    [Fact(Timeout = 60000)]
    public async Task ConfigureSampleObjectiveTraining_RejectsOutOfRangeSettings()
    {
        await Task.Yield();
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            builder.ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            builder.ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { ValidationFraction = 1.0 }));
    }

    private static GlowTTS<double> SmallGlow(
        AiDotNet.Interfaces.IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: 8) { RandomSeed = 11 },
        new GlowTTSOptions
        {
            EncoderDim = 16, HiddenDim = 16, NumHeads = 2, NumEncoderLayers = 1, FilterChannels = 32, PrenetDropout = 0.0,
            DropoutRate = 0.0, DurationPredictorFilterChannels = 16, NumFlowBlocks = 2, DecoderHiddenChannels = 16,
            CouplingLayers = 2, DecoderDropout = 0.0, MelChannels = 8, UsePronunciationDictionary = false,
        },
        optimizer ?? Adam());

    // Tones of different lengths, each with a short text.
    private static void WithSpeechFolder(Action<string> use)
    {
        string folder = Path.Combine(Path.GetTempPath(), "speech-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            string[] texts = { "a cat", "the dog", "a red hat" };
            for (int i = 0; i < texts.Length; i++)
            {
                var tone = Recording(110.0 + 40 * i).ToArray();
                var longer = Enumerable.Range(0, i + 2).SelectMany(_ => tone).ToArray();
                AiDotNet.Helpers.AudioHelper<double>.SaveWav(new Tensor<double>(longer, new[] { 1, 1, longer.Length }),
                    Path.Combine(folder, $"{i}.wav"), 22050);
            }

            File.WriteAllLines(Path.Combine(folder, "metadata.csv"), texts.Select((text, i) => $"{i}|{text}"));
            use(folder);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static AiDotNet.Models.Results.AiModelResult<double, Tensor<double>, Tensor<double>> TrainOn(
        GlowTTS<double> model, IReadOnlyList<TtsTrainingSample<double>> samples, int epochs, CancellationToken stop = default) =>
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = epochs, Seed = 3 })
            .BuildAsync(samples, stop).GetAwaiter().GetResult();

    [Fact(Timeout = 300000)]
    public async Task Build_OnAFolderOfRecordings_LearnsRepeatsAndReopens()
    {
        await Task.Yield();
        WithSpeechFolder(folder =>
        {
            using var model = SmallGlow();
            var result = TrainOn(model, new SpeechFolder<double>(model, folder), epochs: 15);
            var losses = result.GetTrainingMetricsHistory()?["train_loss"] ?? new List<double>();
            Assert.Equal(15, losses.Count);
            Assert.All(losses, loss => Assert.True(AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(loss)));
            Assert.True(losses[14] < losses[0], $"The likelihood loss did not fall: {losses[0]} -> {losses[14]}.");

            using var again = SmallGlow();
            TrainOn(again, new SpeechFolder<double>(again, folder), epochs: 15);
            Assert.Equal(model.GetParameters().ToArray(), again.GetParameters().ToArray());

            using var reopened = SmallGlow();
            reopened.Deserialize(model.Serialize());
            var tokens = model.TextToTokens("the cat");
            Assert.Equal(model.Predict(tokens).ToArray(), reopened.Predict(tokens).ToArray());
        });
    }

    [Fact(Timeout = 300000)]
    public async Task Build_OnAFolderOfRecordings_UsesTheConfiguredOptimizer()
    {
        await Task.Yield();
        static AiDotNet.Optimizers.GradientDescentOptimizer<double, Tensor<double>, Tensor<double>> Descent() =>
            new(null, new GradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-3 });
        WithSpeechFolder(folder =>
        {
            double[] Trained(GlowTTS<double> model, AiDotNet.Interfaces.IOptimizer<double, Tensor<double>, Tensor<double>>? configured)
            {
                using (model)
                {
                    var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                        .ConfigureModel(model)
                        .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 2, Seed = 3 });
                    if (configured is not null) builder.ConfigureOptimizer(configured);
                    builder.Build(new SpeechFolder<double>(model, folder));
                    return model.GetParameters().ToArray();
                }
            }

            var own = Trained(SmallGlow(Descent()), null);
            Assert.Equal(own, Trained(SmallGlow(), Descent()));
            Assert.NotEqual(own, Trained(SmallGlow(), null));

            var refused = Assert.Throws<InvalidOperationException>(() => Trained(SmallGlow(),
                new AiDotNet.Optimizers.GeneticAlgorithmOptimizer<double, Tensor<double>, Tensor<double>>(null)));
            Assert.Contains("gradient-based", refused.Message);
        });
    }

    [Fact(Timeout = 180000)]
    public async Task Build_OnAFolderOfRecordings_StopsBetweenTwoRecordings()
    {
        await Task.Yield();
        WithSpeechFolder(folder =>
        {
            using var model = SmallGlow();
            using var stop = new CancellationTokenSource();
            // Every recording is read once to check it and once per epoch: the stop comes during the second epoch.
            var samples = new StoppingSamples(new SpeechFolder<double>(model, folder), stop, reads: 7);
            var result = TrainOn(model, samples, epochs: 50, stop.Token);
            Assert.Equal(7, samples.Reads);
            Assert.Single(result.GetTrainingMetricsHistory()?["train_loss"] ?? new List<double>());
            Assert.Contains("cancelled", result.StopReason);
        });
    }

    private sealed class StoppingSamples(IReadOnlyList<TtsTrainingSample<double>> samples, CancellationTokenSource stop, int reads)
        : IReadOnlyList<TtsTrainingSample<double>>
    {
        public int Reads { get; private set; }

        public int Count => samples.Count;

        public TtsTrainingSample<double> this[int index]
        {
            get
            {
                if (++Reads == reads) stop.Cancel();
                return samples[index];
            }
        }

        public IEnumerator<TtsTrainingSample<double>> GetEnumerator() => samples.GetEnumerator();

        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }

    [Fact(Timeout = 180000)]
    public async Task AlignTts_MeasuresHeldOutRecordings()
    {
        await Task.Yield();
        using var model = new AlignTTS<double>(Architecture(), new AlignTTSOptions
        {
            EncoderDim = 16, HiddenDim = 16, MelChannels = 8, NumEncoderLayers = 1, NumDecoderLayers = 1, NumHeads = 2,
            FftFilterSize = 32, DurationPredictorDim = 8, DurationPredictorLayers = 1, MixDensityHiddenSize = 16, DropoutRate = 0.0,
        }, Adam());
        WithSpeechFolder(folder =>
        {
            var sample = new SpeechFolder<double>(model, folder)[0];
            double before = model.EvaluateTrainingObjective(sample);
            for (int step = 0; step < 10; step++) model.Train(sample);
            Assert.True(model.EvaluateTrainingObjective(sample) < before);
        });
    }
}

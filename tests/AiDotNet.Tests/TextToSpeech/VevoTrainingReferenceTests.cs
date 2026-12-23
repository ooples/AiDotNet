using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tests.ModelDone;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.CodecBased;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.ModelDone.TrainingStepComparison;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>Vevo's three training objectives against the release's own trainers
/// (tools/reference-data/vevo_training_reference.py).</summary>
public class VevoTrainingReferenceTests
{
    private const string Folder = "tests/AiDotNet.Tests/TextToSpeech/ReferenceData/";

    [Fact(Timeout = 600000)]
    [Trait("Category", "ModelDone")]
    [Covers(typeof(Vevo<>), nameof(Vevo<double>.Train))]
    public async Task EveryStage_MatchesTheReleasedTrainers()
    {
        await Task.Yield();
        var evidence = new ModelDoneEvidence(GetType(), typeof(Vevo<>), ModelDonePoint.TrainingStep, ModelReferenceKind.Official,
            Folder + "vevo_training_reference.json");
        Compare(evidence, VevoStage.TextToContentStyle, "ar_tts");
        Compare(evidence, VevoStage.ContentToContentStyle, "ar_vc");
        Compare(evidence, VevoStage.Acoustic, "fmt");
        evidence.Complete();
    }

    [Fact(Timeout = 600000)]
    [Trait("Category", "ModelDone")]
    public async Task Weights_StartAsTheReleasedTrainersStartThem()
    {
        await Task.Yield();
        var released = Fixture(Folder + "vevo_reference.json");
        static IReadOnlyList<Tensor<double>> Weights(Vevo<double> model) =>
            AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(model.LayersIncludingComponents()).ToList();
        ModelDoneEvidence.Start(GetType(), typeof(Vevo<>), Folder + "vevo_training_reference.json",
            seed =>
            {
                using var model = new Vevo<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
                    NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1) { RandomSeed = seed }, VevoPaperTests.Options());
                return Weights(model);
            },
            tags =>
            {
                using var model = VevoPaperTests.Load(released, VevoPaperTests.Options(), change: (key, values) => tags(key) ?? values);
                return Weights(model);
            });
    }

    private static void Compare(ModelDoneEvidence evidence, VevoStage stage, string network)
    {
        var released = Fixture(Folder + "vevo_reference.json");
        var reference = Fixture(Folder + "vevo_training_reference.json");
        var expected = At(reference, network);
        double rate = (double)At(At(reference, "rates"), network);
        var options = VevoPaperTests.Options();
        options.CurrentStage = stage;
        options.WarmupSteps = (int)At(reference, "warmup");

        // Every trained tensor is shifted by its own sine, as in the script.
        var shapes = ((JObject)At(released, "shapes")).Properties().Select(p => p.Name).ToList();
        var loaded = new Dictionary<string, (double[] Values, int[] Shape)>();
        double[] Shift(string key, double[] values)
        {
            string prefix = key.Substring(0, key.IndexOf('.') + 1);
            int number = Array.IndexOf(new[] { "ar_tts.", "ar_vc.", "fmt." }, prefix);
            if (number < 0) return values;
            int k = 100 * number + shapes.Where(n => n.StartsWith(prefix, StringComparison.Ordinal)).OrderBy(n => n, StringComparer.Ordinal).ToList().IndexOf(key);
            var shifted = values.Select((v, i) => v + 0.01 * Math.Sin(1 + 31 * k + i)).ToArray();
            if (prefix == network + ".") loaded[key] = (shifted, Ints(At(At(released, "shapes"), key)));
            return shifted;
        }

        using var model = VevoPaperTests.Load(released, options, change: Shift);
        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(model.LayersIncludingComponents()).ToList();
        var comparison = new TrainingStepComparison(evidence, parameters, loaded);
        var trained = comparison.Tensors();
        var frozen = parameters.Where(p => !trained.Any(t => ReferenceEquals(t, p))).Select(p => (Parameter: p, Before: p.ToArray())).ToList();
        Assert.NotEmpty(frozen);   // HuBERT, the tokenizers, the vocoder and the other two networks

        var sample = new TtsTrainingSample<double> { Tokens = Vec(Ints(At(reference, "phones"))), Audio = Vec(Values(At(released, "wave24k"))) };
        int frames = At(released, "content_style_codes").Count();
        var draws = new ScriptedRandom();
        draws.Install(model, "_trainingRandom");
        void Script(int index)
        {
            if (stage == VevoStage.ContentToContentStyle) draws.Real((double)At(At(reference, "tasks"), index));
            if (stage != VevoStage.Acoustic) return;
            var step = At(At(reference, "steps"), index);
            int low = Math.Min(frames / 4, 5), high = (int)(frames * 0.4);
            draws.Real((double)At(step, "t"));
            draws.Real((double)At(step, "drop"));
            draws.Integer(high - low, Math.Max((int)At(step, "prompt") - low, 0));
            int uniforms = 2 * frames * options.MelChannels;
            for (int i = 0; i < uniforms; i++) draws.Real((0.5 + (uniforms * index + i + 1) * 0.6180339887498949) % 1.0);
        }

        JObject Prefixed(JToken tensors) => new(((JObject)tensors).Properties().Select(p => new JProperty(network + "." + p.Name, p.Value)));
        model.SetTrainingMode(true);
        Script(0);
        double start = comparison.Gradients(Prefixed(At(expected, "gradients")), () => model.Objective(sample, draws, training: true)());
        var losses = Values(At(expected, "losses"));
        evidence.Compare("loss", new[] { losses[0] }, new[] { start });
        for (int index = 0; index < losses.Length; index++)
        {
            Script(index);
            double loss = comparison.Update(Prefixed(At(At(expected, "updates"), index)), rate, $"update {index + 1}", () => model.Train(sample));
            evidence.Compare("loss", new[] { losses[index] }, new[] { loss });
            Assert.Equal(0, draws.Remaining);
        }

        foreach (var (parameter, before) in frozen) Assert.Equal(before, parameter.ToArray());
        comparison.Check();
    }
}

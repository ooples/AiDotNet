using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Audio.Generation;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tests.ModelDone;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.CodecBased;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.ModelDone.TrainingStepComparison;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>Pheme's two training objectives against PolyAI-LDN/pheme's own datasets, models and optimizers
/// (tools/reference-data/pheme_training_reference.py).</summary>
public class PhemeTrainingReferenceTests
{
    private const string Folder = "tests/AiDotNet.Tests/TextToSpeech/ReferenceData/";

    /// <summary>A model of the fixtures' sizes, without dropout.</summary>
    private static Pheme<double> Model(JObject reference, int seed = 7)
    {
        var config = At(At(reference, "text"), "config");
        int warmup = (int)At(reference, "warmup"), total = (int)At(reference, "total");
        return new Pheme<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 1, outputSize: 1) { RandomSeed = seed }, new PhemeOptions
        {
            TextModelDim = (int)At(config, "d_model"), TextFeedForwardDim = (int)At(config, "d_ff"), TextKeyValueDim = (int)At(config, "d_kv"),
            NumHeads = (int)At(config, "num_heads"), NumEncoderLayers = (int)At(config, "num_layers"),
            NumDecoderLayers = (int)At(config, "num_decoder_layers"), HiddenDim = 16, AcousticLayers = 1, AcousticHeads = 2, AcousticHeadDim = 64,
            AcousticCodebooks = 2, CodebookSize = 16, SemanticCodes = 16, DropoutRate = 0, SpeakerEmbeddingDropout = 0, LearningRate = (double)At(reference, "peak"),
            TextWarmupSteps = warmup, TextTrainingSteps = total, AcousticWarmupSteps = warmup, AcousticTrainingSteps = total,
            SpeechTokenizer = new SpeechTokenizerOptions
            {
                Filters = 4, Dimension = 8, SemanticDimension = 6, LstmLayers = 1, NumQuantizers = 3, CodebookSize = 16, TargetBandwidthKbps = 0.6,
            },
        });
    }

    /// <summary>The two networks Pheme trains. Its speaker encoder and codec are pretrained and frozen.</summary>
    [Fact(Timeout = 600000)]
    [Trait("Category", "ModelDone")]
    public async Task Weights_StartAsTheReleasedTrainersStartThem()
    {
        await Task.Yield();
        var reference = Fixture(Folder + "pheme_training_reference.json");
        var released = Fixture(Folder + "pheme_s2a_reference.json");
        static IReadOnlyList<Tensor<double>> Trained(Pheme<double> model)
        {
            static IEnumerable<Tensor<double>> Weights(IEnumerable<ILayer<double>> layers) =>
                AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(layers.ToList());
            var pretrained = new HashSet<Tensor<double>>(Weights(model.SpeakerEncoderLayers.Append(Assert.IsType<AudioCodecLayer<double>>(model.CodecLayer))),
                AiDotNet.Helpers.TensorReferenceComparer<Tensor<double>>.Instance);
            return Weights(model.LayersIncludingComponents()).Where(weight => !pretrained.Contains(weight)).ToList();
        }

        ModelDoneEvidence.Start(GetType(), typeof(Pheme<>), Folder + "pheme_training_reference.json",
            seed =>
            {
                using var model = Model(reference, seed);
                return Trained(model);
            },
            tags =>
            {
                using var model = Model(reference);
                Safetensors(Replaced(At(reference, "text_safetensors_base64"), name => tags("t." + name)), model.LoadTextToSemanticWeights);
                Safetensors(Replaced(At(released, "safetensors_base64"), name => tags("a." + name)), model.LoadSemanticToAcousticWeights);
                return Trained(model);
            });
    }

    [Fact(Timeout = 600000)]
    [Trait("Category", "ModelDone")]
    public async Task BothNetworks_MatchTheReleasedModels()
    {
        await Task.Yield();
        var reference = Fixture(Folder + "pheme_training_reference.json");
        var released = Fixture(Folder + "pheme_s2a_reference.json");
        var text = At(reference, "text");
        using var pheme = Model(reference);
        Safetensors(At(reference, "text_safetensors_base64"), pheme.LoadTextToSemanticWeights);
        Safetensors(At(released, "safetensors_base64"), pheme.LoadSemanticToAcousticWeights);
        pheme.SetTrainingMode(false);

        var textEvidence = new ModelDoneEvidence(GetType(), typeof(Pheme<>), ModelDonePoint.Output, ModelReferenceKind.Official,
            Folder + "pheme_training_reference.json");
        // T5 reads the labels shifted right behind its start token, 0.
        var labels = Ints(At(text, "labels"));
        var decoderIds = new[] { 0 }.Concat(labels).Take(labels.Length);
        var memory = pheme.TextToSemantic.Encode(Vec(Ints(At(text, "input_ids"))), training: false, new Random(0));
        textEvidence.Compare("output", Values(At(text, "logits")),
            pheme.TextToSemantic.Decode(Vec(decoderIds), memory, training: false, new Random(0)).ToArray());
        textEvidence.Complete();

        var acousticEvidence = new ModelDoneEvidence(GetType(), typeof(Pheme<>), ModelDonePoint.Output, ModelReferenceKind.Official,
            Folder + "pheme_s2a_reference.json");
        var rows = At(released, "acoustic").Select(Ints).ToArray();
        var acoustic = new int[2, rows.Length];
        for (int frame = 0; frame < rows.Length; frame++)
            for (int level = 0; level < 2; level++) acoustic[level, frame] = rows[frame][level];
        for (int level = 0; level < 2; level++)
        {
            var masked = new bool[rows.Length];
            foreach (int frame in Ints(At(At(released, "masked"), level))) masked[frame] = true;
            acousticEvidence.Compare("output", Values(At(At(released, "logits"), level)), pheme.AcousticLogits(acoustic,
                Ints(At(released, "semantic")), level, masked, Vec(Values(At(released, "speaker"))), training: false, new Random(0)).ToArray());
        }

        acousticEvidence.Complete();
    }

    [Fact(Timeout = 600000)]
    [Trait("Category", "ModelDone")]
    [Covers(typeof(Pheme<>), nameof(Pheme<double>.Train))]
    [Covers(typeof(Pheme<>), nameof(Pheme<double>.CurrentStage))]
    public async Task BothStages_MatchTheReleasedTrainingCode()
    {
        await Task.Yield();
        var reference = Fixture(Folder + "pheme_training_reference.json");
        var acousticWeights = Fixture(Folder + "pheme_s2a_reference.json");
        var text = At(reference, "text");
        double peak = (double)At(reference, "peak");
        using var pheme = Model(reference);

        // The speaker network is frozen and has its own reference test: here it answers with the fixture's embedding.
        var embedding = pheme.SpeakerEncoderLayers.OfType<DenseLayer<double>>().Single();
        var constant = new double[embedding.GetParameters().Length];
        var speaker = Values(At(reference, "speaker"));
        Array.Copy(speaker, 0, constant, constant.Length - speaker.Length, speaker.Length);
        embedding.SetParameters(new Vector<double>(constant));

        var loaded = new Dictionary<string, (double[] Values, int[] Shape)>();
        foreach (var pair in Safetensors(At(reference, "text_safetensors_base64"), pheme.LoadTextToSemanticWeights)) loaded["t." + pair.Key] = pair.Value;
        foreach (var pair in Safetensors(At(acousticWeights, "safetensors_base64"), pheme.LoadSemanticToAcousticWeights)) loaded["a." + pair.Key] = pair.Value;
        var evidence = new ModelDoneEvidence(GetType(), typeof(Pheme<>), ModelDonePoint.TrainingStep, ModelReferenceKind.Official,
            Folder + "pheme_training_reference.json");
        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(pheme.LayersIncludingComponents()).ToList();
        var comparison = new TrainingStepComparison(evidence, parameters, loaded);

        var codes = At(reference, "codes").Select(Ints).ToArray();
        var sample = new TtsTrainingSample<double>
        {
            Tokens = Vec(pheme.EncodePhonemes(At(reference, "phonemes").Select(p => p.ToString()))),
            CodecTokens = new Tensor<double>(new[] { codes.Length, 3 }, new Vector<double>(codes.SelectMany(c => c).Select(c => (double)c).ToArray())),
            SpeakerReference = Vec(Enumerable.Range(0, 8000).Select(i => 0.4 * Math.Sin(2 * Math.PI * 180.0 * i / 16000))),
        };
        var draws = new ScriptedRandom();
        draws.Install(pheme, "_trainingRandom");
        void Script(int step)
        {
            var entry = At(At(reference, "script"), step);
            int start = (int)At(entry, "start"), frames = codes.Length + 1;       // the reference puts the speaker token first
            draws.Integer(2, (int)At(entry, "level"));
            draws.Integer(frames - 2, start - 1);
            draws.Real((double)At(entry, "ratio"));
            foreach (double uniform in Values(At(reference, "uniforms")).Take(frames - start)) draws.Real(uniform);
        }

        foreach (var (stage, prefix, expected) in new[]
        {
            (PhemeTrainingStage.TextToSemantic, "t.", text), (PhemeTrainingStage.SemanticToAcoustic, "a.", At(reference, "acoustic")),
        })
        {
            pheme.CurrentStage = stage;
            bool acoustic = stage == PhemeTrainingStage.SemanticToAcoustic;
            JObject Prefixed(JToken tensors) => new(((JObject)tensors).Properties().Select(p => new JProperty(prefix + p.Name, p.Value)));
            if (acoustic) Script(0);
            double start = comparison.Gradients(Prefixed(At(expected, "gradients")),
                () => pheme.BuildObjective(sample, draws, training: true)(sample.Tokens, sample.Tokens), prefix);
            evidence.Compare("loss", new[] { (double)At(expected, "start_loss") }, new[] { start });
            Assert.Equal(0, draws.Remaining);

            var updates = At(expected, "updates");
            for (int step = 0; step < updates.Count(); step++)
            {
                if (acoustic) Script(step);
                // The other network's tensors are not in this stage's fixture, so they must not move.
                double loss = comparison.Update(Prefixed(At(updates, step)), peak, $"{stage} update {step + 1}", () => pheme.Train(sample));
                evidence.Compare("loss", new[] { (double)At(At(expected, "losses"), step) }, new[] { loss });
                Assert.Equal(0, draws.Remaining);
            }
        }

        comparison.Check();
        evidence.Complete();
    }
}

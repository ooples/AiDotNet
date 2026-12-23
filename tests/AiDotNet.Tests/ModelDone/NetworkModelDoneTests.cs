using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Audio.Generation;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tests.TextToSpeech;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.StyleEmotion;
using Xunit;

namespace AiDotNet.Tests.ModelDone;

/// <summary>
/// The recorded networks through <c>AiModelBuilder</c>: built twice, saved, loaded and cloned, then trained once more. Every
/// comparison is bit-exact, because each side runs the same code on the same numbers. The step after loading also needs the
/// optimizer's moments, its schedule and the training random state, not only the weights.
/// </summary>
[Trait("Category", "ModelDone")]
public class NetworkModelDoneTests
{
    [Fact(Timeout = 900000)]
    public async Task EmotiVoice_Builder()
    {
        await Task.Yield();
        var sample = new TtsTrainingSample<double>
        {
            Tokens = Ids(3, 7, 11, 4, 9, 2, 5, 8), Audio = Tone(512, 16000), SpeakerId = 1, Description = Ids(2, 5, 8, 4), Transcript = Ids(3, 6, 2),
        };
        EmotiVoice<double> Create()
        {
            var model = new EmotiVoice<double>(Sequence(), new EmotiVoiceOptions
            {
                HopSize = 16, FftSize = 64, WindowLength = 64, MelChannels = 10, HiddenDim = 16, SpeakerCount = 4, Heads = 2,
                EncoderLayers = 2, DecoderLayers = 2, VarianceChannels = 16, UpsampleRates = new[] { 4, 4 }, UpsampleKernels = new[] { 8, 8 },
                UpsampleInitialChannels = 16, SegmentFrames = 8, DiscriminatorWidthDivisor = 16,
                StyleBertHidden = 8, StyleBertLayers = 1, StyleBertHeads = 2, StyleBertIntermediate = 16,
            });
            model.Voice = model.CreateVoice(1, "happy");
            return model;
        }
        RoundTrip(typeof(EmotiVoice<>), Create, m => Samples(m, sample), m => ((EmotiVoice<double>)m).Train(sample), sample.Tokens, nameof(EmotiVoice_Builder));
    }

    [Fact(Timeout = 900000)]
    public async Task Pheme_Builder()
    {
        await Task.Yield();
        var codes = new Tensor<double>(new[] { 6, 3 });
        for (int f = 0; f < 6; f++)
            for (int q = 0; q < 3; q++) codes[f, q] = (3 * f + 5 * q) % 16;
        var sample = new TtsTrainingSample<double> { Tokens = Ids(3, 7, 11, 4, 9), CodecTokens = codes, SpeakerReference = Tone(8000, 16000) };
        Pheme<double> Create()
        {
            var model = new Pheme<double>(Sequence(), new PhemeOptions
            {
                HiddenDim = 16, TextModelDim = 16, TextFeedForwardDim = 32, TextKeyValueDim = 8, NumHeads = 2, NumEncoderLayers = 1, NumDecoderLayers = 1,
                AcousticLayers = 1, AcousticHeads = 2, AcousticHeadDim = 8, AcousticCodebooks = 2, CodebookSize = 16, SemanticCodes = 16,
                MaxNewSemanticTokens = 6, TopK = 8, MaskGitSteps = 3, LearningRate = 3e-3, TextWarmupSteps = 0, AcousticWarmupSteps = 0,
                UseSpeakerEmbedding = false,
                SpeechTokenizer = new SpeechTokenizerOptions
                {
                    Filters = 4, Dimension = 8, SemanticDimension = 6, LstmLayers = 1, NumQuantizers = 3, CodebookSize = 16,
                    TargetBandwidthKbps = 3 * 50 * Math.Log(16, 2) / 1000.0,
                },
            });
            model.Voice = model.CreateVoice(sample.SpeakerReference!, "a prompt");
            return model;
        }
        RoundTrip(typeof(Pheme<>), Create, m => Samples(m, sample), m => ((Pheme<double>)m).Train(sample), sample.Tokens, nameof(Pheme_Builder));
    }

    [Fact(Timeout = 900000)]
    public async Task Vevo_Builder()
    {
        await Task.Yield();
        var sample = new TtsTrainingSample<double> { Tokens = Ids(3, 7, 11, 4), Audio = VevoOptionFixture.Recording<double>() };
        Vevo<double> Create()
        {
            var options = VevoPaperTests.Options();
            // The decoding budget includes reference audio codes, reference phones and input phones.
            options.MaxLength = 64;
            options.WarmupSteps = 0;
            options.MinNewTokens = 4;
            options.ConstrainToContentStyleTokens = true;
            var model = new Vevo<double>(Sequence(), options);
            // This recording already has the model's sample rate. Use VevoPaperTests' prompt phones in
            // the fixture's 20-token vocabulary, independent of a system installation of eSpeak.
            model.Voice = new TtsVoice<double> { ReferenceAudio = sample.Audio, ReferenceTokens = Ids(5, 1, 8) };
            return model;
        }

        RoundTrip(typeof(Vevo<>), Create, m => Samples(m, sample), m => ((Vevo<double>)m).Train(sample), sample.Tokens, nameof(Vevo_Builder));
    }

    [Fact(Timeout = 900000)]
    public async Task MedicalSAM2_Builder()
    {
        await Task.Yield();
        // Keep enough frames for a four-frame prompt-training batch after the facade holds out validation and test rows.
        const int frames = 8;
        var images = new Tensor<double>(new[] { frames, 3, 32, 32 });
        for (int i = 0; i < images.Length; i++) images[i] = 0.5 + 0.5 * Math.Sin(0.29 * i);
        var masks = new Tensor<double>(new[] { frames, 32, 32 });
        for (int t = 0; t < frames; t++)
            for (int y = 8; y < 20; y++)
                for (int x = 10 + t; x < 22 + t; x++) masks[t, y, x] = 1;
        MedicalSAM2<double> Create() => new(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.BinaryClassification,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 1) { RandomSeed = 7 }, options: new MedicalSAM2Options
        {
            ImageSize = 32, MemoryBankCapacity = 3, HieraEmbeddingDimension = 8, HieraStageDepths = new[] { 1, 1, 1, 1 },
            HieraInitialHeadCount = 1, HieraWindowSizes = new[] { 4, 4, 2, 1 }, HieraGlobalAttentionBlockIndexes = new[] { 2 },
            ModelDimension = 32, MemoryDimension = 16, DecoderHeadCount = 2, MaskDecoderMlpDimension = 32, MemoryAttentionLayerCount = 1,
            MemoryAttentionFeedForwardDimension = 32, MemoryFuserDimension = 32, MemoryBankSize = 3, Seed = 5, WarmupSteps = 0,
            LearningRate = 1e-3, ImageEncoderLearningRate = 1e-3, CorrectionPoints = 1,
        });
        AiModelResult<double, Tensor<double>, Tensor<double>> Build(IFullModel<double, Tensor<double>, Tensor<double>> model) =>
            new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureDataLoader(DataLoaders.FromTensors(images, masks))
                .ConfigureModel(model)
                // The prompt simulation changes its graph between batches. Keep AdamW state
                // with the optimizer across the graph breaks and the subsequent train step.
                .ConfigureCompilation(CompilationOptions.Eager)
                .ConfigureOptimizer(new AiDotNet.Optimizers.AdamWOptimizer<double, Tensor<double>, Tensor<double>>(model,
                    new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
                    {
                        InitialLearningRate = 1e-3, MaxIterations = 2, BatchSize = 4,
                    }))
                .BuildAsync().GetAwaiter().GetResult();
        RoundTrip(typeof(MedicalSAM2<>), Create, Build, m => m.Train(images, masks), images, nameof(MedicalSAM2_Builder));
    }

    private static AiModelResult<double, Tensor<double>, Tensor<double>> Samples(
        IFullModel<double, Tensor<double>, Tensor<double>> model, TtsTrainingSample<double> sample) =>
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 2, ValidationFraction = 0.0 })
            .Build(new[] { sample });

    private void RoundTrip(Type model, Func<IFullModel<double, Tensor<double>, Tensor<double>>> create,
        Func<IFullModel<double, Tensor<double>, Tensor<double>>, AiModelResult<double, Tensor<double>, Tensor<double>>> build,
        Action<IFullModel<double, Tensor<double>, Tensor<double>>> step, Tensor<double> input, string test)
    {
        var untrained = Parameters(create());
        var trainingModel = create();
        var voice = (trainingModel as TtsModelBase<double>)?.Voice;
        var result = build(trainingModel);
        var evidence = new ModelDoneEvidence(GetType(), model, ModelDonePoint.Builder, test: test);

        var trained = Parameters(Model(result));
        Assert.False(untrained.SequenceEqual(trained), "Building through the facade changed no parameter.");
        evidence.RequireIdentical("train", trained, Parameters(Model(build(create()))));
        double[] Predict(AiModelResult<double, Tensor<double>, Tensor<double>> candidate)
        {
            // The speaker or prompt recording is inference input, supplied equally to every restored network.
            if (Model(candidate) is TtsModelBase<double> speech) speech.Voice ??= voice;
            return candidate.Predict(input).ToArray();
        }

        var output = Predict(result);
        evidence.RequireIdentical("predict", output, Predict(result));

        string path = Path.Combine(Path.GetTempPath(), $"model-done-{Guid.NewGuid():N}.model");
        AiModelResult<double, Tensor<double>, Tensor<double>> loaded;
        try
        {
            using (ModelPersistenceGuard.InternalOperation())
            {
                result.SaveModel(path);
                loaded = AiModelResult<double, Tensor<double>, Tensor<double>>.LoadModel(path, _ => create());
            }
        }
        finally
        {
            File.Delete(path);
        }

        evidence.RequireIdentical("saveLoad", trained, Parameters(Model(loaded)));
        evidence.RequireIdentical("saveLoad", output, Predict(loaded));

        var clone = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(result.Clone());
        evidence.RequireIdentical("clone", trained, Parameters(Model(clone)));
        evidence.RequireIdentical("clone", output, Predict(clone));

        // A model save and a clone start fresh optimizers. Compare them at the same training step.
        // The live optimizer already has moments from the builder. Continuing it requires a checkpoint.
        step(Model(loaded));
        var restoredStep = Parameters(Model(loaded));
        Assert.False(trained.SequenceEqual(restoredStep), "Training the loaded model changed no parameter.");
        evidence.RequireIdentical("clone", trained, Parameters(Model(clone)));
        evidence.RequireIdentical("saveLoad", trained, Parameters(Model(result)));
        step(Model(clone));
        evidence.RequireIdentical("trainAfterLoad", restoredStep, Parameters(Model(clone)));
        evidence.RequireIdentical("trainAfterLoad", Predict(loaded), Predict(clone));
        evidence.RequireIdentical("clone", trained, Parameters(Model(result)));
        step(Model(result));
        Assert.False(trained.SequenceEqual(Parameters(Model(result))), "Continuing the live optimizer changed no parameter.");
        evidence.RequireIdentical("trainAfterLoad", restoredStep, Parameters(Model(loaded)));
        evidence.RequireIdentical("trainAfterLoad", restoredStep, Parameters(Model(clone)));
        evidence.Complete();
    }

    private static IFullModel<double, Tensor<double>, Tensor<double>> Model(AiModelResult<double, Tensor<double>, Tensor<double>> result) =>
        result.Model ?? throw new InvalidOperationException("The result holds no model.");

    private static double[] Parameters(IFullModel<double, Tensor<double>, Tensor<double>> model) => model.GetParameters().ToArray();

    private static NeuralNetworkArchitecture<double> Sequence() =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1) { RandomSeed = 7 };

    private static Tensor<double> Ids(params int[] ids) => new(new[] { ids.Length }, new Vector<double>(ids.Select(i => (double)i).ToArray()));

    private static Tensor<double> Tone(int samples, int rate)
    {
        var audio = new Tensor<double>(new[] { samples });
        for (int i = 0; i < samples; i++)
            audio[i] = 0.4 * Math.Sin(2 * Math.PI * 180.0 * i / rate) + 0.2 * Math.Sin(2 * Math.PI * 470.0 * i / rate);
        return audio;
    }
}

using System;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Audio.Classification;
using AiDotNet.Audio.Emotion;
using AiDotNet.Audio.Speaker;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>The rebuilt audio models, trained and used through <see cref="AiModelBuilder{T, TInput, TOutput}"/>.</summary>
public class AudioModelsThroughTheBuilderTests
{
    private static NeuralNetworkBase<double> Create(string model, int seed) => model switch
    {
        "AudioSep" => AudioSepPaperTests.Create(("Seed", seed)),
        "PyAnnote" => PyAnnotePaperTests.Create(("Seed", seed)),
        "WebRTCVad" => WebRTCVadPaperTests.Create(("Seed", seed)),
        "Tempogram" => TempogramPaperTests.Create(("Seed", seed)),
        "NeuralFP" => NeuralFPPaperTests.Create(("Seed", seed)),
        "GraFPrint" => GraFPrintPaperTests.Create(("Seed", seed)),
        "AudioSuperResolution" => AudioSuperResolutionPaperTests.Create(("Seed", seed)),
        "CRNNEventDetector" => CRNNEventDetectorPaperTests.Create(("Seed", seed)),
        "Emotion2Vec" => Emotion2VecPaperTests.Create(("Seed", seed)),
        "HuBERTSER" => HuBERTSERPaperTests.Create(("Seed", seed)),
        "WavLMSER" => WavLMSERPaperTests.Create(("Seed", seed)),
        "WavLMSpeaker" => WavLMSpeakerPaperTests.Create(("Seed", seed)),
        "PANNs" => PANNsPaperTests.Create(("Seed", seed)),
        "BEATs" => BEATsPaperTests.Create(("Seed", seed)),
        "EAT" => EATPaperTests.Create(("Seed", seed)),
        "HTSAT" => HTSATPaperTests.Create(("Seed", seed)),
        "FDYSED" => FDYSEDPaperTests.Create(("Seed", seed)),
        "AudioEventDetector" => AudioEventDetectorPaperTests.Small(seed: seed),
        "AudioMAE" => new AudioMAE<double>(new NeuralNetworkArchitecture<double>(inputFeatures: 16, outputSize: 3) { RandomSeed = seed }, new AudioMAEOptions
        {
            SampleRate = 1000, FftSize = 64, HopLength = 16, NumMels = 16, FMax = 500, EncoderEmbeddingDim = 16, NumEncoderLayers = 1,
            NumEncoderHeads = 2, DropoutRate = 0, CustomLabels = new[] { "bell", "dog", "speech" }, WindowSize = 1,
        }),
        _ => throw new ArgumentException(model),
    };

    [Theory]
    [InlineData("Emotion2Vec")]
    [InlineData("HuBERTSER")]
    [InlineData("WavLMSER")]
    [InlineData("WavLMSpeaker")]
    public void NativeFactory_ReturnsLayersInModelOrder(string name)
    {
        using var model = Create(name, 4);
        var architecture = new NeuralNetworkArchitecture<double>(inputFeatures: 1, outputSize: 5);
        var sequence = model.GetOptions() switch
        {
            Emotion2VecOptions options => LayerHelper<double>.CreateDefaultEmotion2VecLayers(architecture, options),
            HuBERTSEROptions options => LayerHelper<double>.CreateDefaultHuBERTSERLayers(architecture, options),
            WavLMSEROptions options => LayerHelper<double>.CreateDefaultWavLMSERLayers(architecture, options),
            WavLMSpeakerOptions options => LayerHelper<double>.CreateDefaultWavLMSpeakerLayers(architecture, options),
            _ => throw new ArgumentException(name),
        };
        var layers = sequence.ToArray();
        try
        {
            Assert.NotEmpty(layers);
            Assert.Equal(model.Layers.Select(layer => layer.GetType()), layers.Select(layer => layer.GetType()));
        }
        finally
        {
            foreach (var layer in layers.OfType<IDisposable>()) layer.Dispose();
        }
    }

    [Theory]
    [InlineData("Emotion2Vec")]
    [InlineData("HuBERTSER")]
    [InlineData("WavLMSER")]
    [InlineData("WavLMSpeaker")]
    public void ArchitectureSeed_TakesPrecedenceOverTheOptionsSeed(string name)
    {
        double[] Parameters(int architectureSeed, int optionsSeed)
        {
            using var template = Create(name, optionsSeed);
            var architecture = new NeuralNetworkArchitecture<double>(inputFeatures: 1, outputSize: 5) { RandomSeed = architectureSeed };
            using NeuralNetworkBase<double> model = template.GetOptions() switch
            {
                Emotion2VecOptions options => new Emotion2Vec<double>(architecture, options),
                HuBERTSEROptions options => new HuBERTSER<double>(architecture, options),
                WavLMSEROptions options => new WavLMSER<double>(architecture, options),
                WavLMSpeakerOptions options => new WavLMSpeaker<double>(architecture, options),
                _ => throw new ArgumentException(name),
            };
            return model.GetParameters().ToArray();
        }

        var first = Parameters(7, 42);
        Assert.NotEmpty(first);
        Assert.Equal(first, Parameters(7, 11));
        Assert.NotEqual(first, Parameters(8, 42));
    }

    // A layerless model exercises the ONNX feature-selection behavior without loading an external graph.
    private sealed class LayerlessSpeaker : WavLMSpeaker<double>
    {
        public LayerlessSpeaker() : base(new NeuralNetworkArchitecture<double>(inputFeatures: 1, outputSize: 5)) { }
        protected override void InitializeLayers() { }
    }

    private sealed class SelectionProbe : GradientDescentOptimizer<double, Tensor<double>, Tensor<double>>
    {
        private SelectionProbe() : base(model: null) { }

        public static bool UsesSequenceInput(NeuralNetworkBase<double> model) => HasNonFlatNeuralInput(model);
    }

    [Fact]
    public void AudioFeatureSelection_ValidatesIndicesAndRetainsLayerlessSelections()
    {
        using var layerless = new LayerlessSpeaker();
        using var waveform = Create("Emotion2Vec", 3);
        foreach (var model in new NeuralNetworkBase<double>[] { layerless, waveform })
        {
            Assert.Throws<ArgumentNullException>(() => model.SetActiveFeatureIndices(global::AiDotNet.Tests.TestNull.Of<int[]>()));
            Assert.Throws<ArgumentOutOfRangeException>(() => model.SetActiveFeatureIndices(new[] { -1 }));
        }
        layerless.SetActiveFeatureIndices(new[] { 0 });
        Assert.True(layerless.IsFeatureUsed(0));
        // A sample index is not a dense feature column in a native waveform model.
        Assert.Throws<NotSupportedException>(() => waveform.SetActiveFeatureIndices(new[] { 0 }));
        Assert.Throws<NotSupportedException>(() => waveform.SetActiveFeatureIndices(new[] { 10000 }));

        // The optimizer must keep all samples even when the first layer alone looks tabular.
        Assert.False(SelectionProbe.UsesSequenceInput(layerless));
        using var flatFirst = new LayerlessSpeaker();
        flatFirst.Layers.Add(new AiDotNet.NeuralNetworks.Layers.DenseLayer<double>(5));
        Assert.Single(flatFirst.Layers[0].GetInputShape());
        Assert.True(SelectionProbe.UsesSequenceInput(flatFirst));
    }

    private static Tensor<double> Filled(int[] shape, Func<int, double> value)
    {
        var x = new Tensor<double>(shape);
        for (int i = 0; i < x.Length; i++) x.SetFlat(i, value(i));
        return x;
    }

    /// <summary>
    /// Recordings <c>[clips, samples]</c> of a tone that is low in the even clips and high in the odd ones, each with its own
    /// loudness, phase and noise.
    /// </summary>
    private static Tensor<double> Tones(int clips, int samples, int seed)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var x = new Tensor<double>(new[] { clips, samples });
        for (int c = 0; c < clips; c++)
        {
            double pitch = (c % 2 == 0 ? 0.05 : 0.2) * (0.97 + (0.06 * random.NextDouble()));
            double loudness = 0.3 + (0.4 * random.NextDouble()), phase = 2 * Math.PI * random.NextDouble();
            for (int i = 0; i < samples; i++)
                x[c, i] = (loudness * Math.Sin((2 * Math.PI * pitch * i) + phase)) + (0.01 * (random.NextDouble() - 0.5));
        }
        return x;
    }

    private static Tensor<double> Row(Tensor<double> batch, int row)
    {
        var shape = batch.Shape.ToArray().Skip(1).ToArray();
        int length = batch.Length / batch.Shape[0];
        return new Tensor<double>(batch.ToArray().Skip(row * length).Take(length).ToArray(), shape);
    }

    private static Tensor<double> Spectrograms(NeuralNetworkBase<double> model, Tensor<double> input)
    {
        var convert = typeof(AudioClassifierBase<double>).GetMethod("ToSpectrograms", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new InvalidOperationException("AudioClassifierBase has no ToSpectrograms.");
        return Assert.IsAssignableFrom<Tensor<double>>(convert.Invoke(model, new object[] { input }));
    }

    private static void AssertClose(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i] - expected[i], -1e-8, 1e-8);
    }

    [Theory]
    [InlineData("PANNs", 1000, 16)]
    [InlineData("BEATs", 4000, 16)]
    [InlineData("EAT", 4000, 16)]
    [InlineData("HTSAT", 1000, 16)]
    [InlineData("FDYSED", 1000, 16)]
    [InlineData("AudioMAE", 1000, 16)]
    [InlineData("AudioEventDetector", 4000, 16)]
    [InlineData("CRNNEventDetector", 4000, 20)]
    public void Recordings_InABatchAnswerAsTheyDoAlone(string name, int samples, int mels)
    {
        using var model = Create(name, 4);
        var recordings = Tones(3, samples, 1);

        var batch = model.Predict(recordings);
        var spectrograms = Spectrograms(model, recordings);

        Assert.Equal(3, batch.Shape[0]);
        Assert.Equal((3, 3, mels), (spectrograms.Rank, spectrograms.Shape[0], spectrograms.Shape[2]));
        for (int r = 0; r < 3; r++)
        {
            var expected = Row(batch, r).ToArray();
            AssertClose(expected, model.Predict(Row(recordings, r)).ToArray());
            // The recording's own spectrogram gives the same answer.
            AssertClose(expected, model.Predict(Row(spectrograms, r)).ToArray());
        }
        AssertClose(batch.ToArray(), model.Predict(recordings.Reshape(3, 1, samples)).ToArray());
        AssertClose(batch.ToArray(), model.Predict(spectrograms).ToArray());
        // The recordings differ, and so do their answers.
        Assert.NotEqual(Row(batch, 0).ToArray(), Row(batch, 1).ToArray());
    }

    [Theory]
    [InlineData("PANNs", 16)]
    [InlineData("BEATs", 16)]
    [InlineData("EAT", 16)]
    [InlineData("HTSAT", 16)]
    [InlineData("FDYSED", 16)]
    [InlineData("AudioMAE", 16)]
    [InlineData("AudioEventDetector", 16)]
    [InlineData("CRNNEventDetector", 20)]
    public void Inputs_AreSpectrogramsOnlyWithTheConfiguredBands(string name, int mels)
    {
        using var model = Create(name, 4);
        foreach (var shape in new[] { new[] { 40, mels }, new[] { 2, 40, mels }, new[] { 2, 1, 40, mels } })
        {
            var spectrogram = new Tensor<double>(shape);
            Assert.Same(spectrogram, Spectrograms(model, spectrogram));
        }

        // Too few samples, another band count, the axes exchanged, two channels.
        foreach (var shape in new[] { new[] { 7 }, new[] { 2, 7 }, new[] { 2, 40, mels + 1 }, new[] { mels, 40 }, new[] { 2, 2, 5000 }, new[] { 2, 2, 40, mels } })
        {
            var refused = Assert.ThrowsAny<ArgumentException>(() => model.Predict(new Tensor<double>(shape)));
            Assert.Contains($"[{string.Join(", ", shape)}]", refused.Message);
            Assert.ThrowsAny<ArgumentException>(() => model.ForwardForTraining(new Tensor<double>(shape)));
        }
    }

    [Fact]
    public void FlattenedSpectrograms_OfTheDeclaredSizeAreReadInABatch()
    {
        using var model = new AudioMAE<double>(new NeuralNetworkArchitecture<double>(inputFeatures: 48, outputSize: 3) { RandomSeed = 4 },
            new AudioMAEOptions
            {
                SampleRate = 1000, FftSize = 64, HopLength = 16, NumMels = 16, FMax = 500, EncoderEmbeddingDim = 16, NumEncoderLayers = 1,
                NumEncoderHeads = 2, DropoutRate = 0, CustomLabels = new[] { "bell", "dog", "speech" }, WindowSize = 1,
            });
        var spectrograms = Filled(new[] { 2, 3, 16 }, i => Math.Sin(0.7 * i));

        AssertClose(model.Predict(spectrograms).ToArray(), model.Predict(spectrograms.Reshape(2, 48)).ToArray());
    }

    [Theory(Timeout = 600000)]
    [InlineData("PANNs", 1000)]
    [InlineData("BEATs", 4000)]
    [InlineData("EAT", 4000)]
    [InlineData("HTSAT", 1000)]
    [InlineData("FDYSED", 1000)]
    [InlineData("AudioMAE", 1000)]
    [InlineData("AudioEventDetector", 4000)]
    [InlineData("CRNNEventDetector", 4000)]
    public async Task RecordingBatches_TeachTheModelToTellTwoPitchesApart(string name, int samples)
    {
        await Task.Yield();
        const int clips = 24;
        using var model = Create(name, 4);
        var x = Tones(clips, samples, 1);
        var untrained = model.Predict(x);
        // Class 0 is the low tone and class 1 the high one, in every frame of a detector that answers per frame.
        int classes = untrained.Shape[untrained.Rank - 1], perClip = untrained.Length / clips;
        var y = Filled(untrained.Shape.ToArray(), i => i % classes == i / perClip % 2 ? 1 : 0);

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(x, y))
            .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 3e-3, MaxIterations = 30, BatchSize = 4 }))
            .BuildAsync();

        double Error(Tensor<double> output) => output.ToArray().Zip(y.ToArray(), (a, b) => (a - b) * (a - b)).Average();
        double before = Error(untrained), after = Error(result.Predict(x));
        Assert.True(after < before, $"the error went from {before} to {after}");

        // Tones the model has not heard: each class scores higher on its own pitch.
        const int unheard = 6;
        var scores = result.Predict(Tones(unheard, samples, 2)).ToArray();
        double Score(int pitch, int label) => Enumerable.Range(0, scores.Length)
            .Where(i => i / perClip % 2 == pitch && i % classes == label).Average(i => scores[i]);
        Assert.True(Score(0, 0) > Score(1, 0), $"low tone: {Score(0, 0)} against {Score(1, 0)}");
        Assert.True(Score(1, 1) > Score(0, 1), $"high tone: {Score(1, 1)} against {Score(0, 1)}");
    }

    [Theory(Timeout = 300000)]
    [InlineData("AudioSep", new[] { 75 })]
    [InlineData("PyAnnote", new[] { 8000 })]
    [InlineData("WebRTCVad", new[] { 480 })]
    [InlineData("Tempogram", new[] { 3000 })]
    [InlineData("NeuralFP", new[] { 32, 32 })]
    [InlineData("GraFPrint", new[] { 1, 16, 8 })]
    [InlineData("AudioSuperResolution", new[] { 32 })]
    [InlineData("CRNNEventDetector", new[] { 6, 20 })]
    [InlineData("Emotion2Vec", new[] { 300 })]
    [InlineData("HuBERTSER", new[] { 6000 })]
    [InlineData("WavLMSER", new[] { 6000 })]
    [InlineData("WavLMSpeaker", new[] { 6000 })]
    public async Task Model_TrainsPredictsAndCarriesItsStateOver(string name, int[] clip)
    {
        await Task.Yield();
        const int clips = 12;
        using var model = Create(name, 4);
        var x = Filled(new[] { clips }.Concat(clip).ToArray(), i => (0.3 * Math.Sin(0.13 * i)) + (0.2 * Math.Cos((0.37 * i) + (0.001 * i * (i % 7)))));
        var untrained = model.Predict(x);
        // PyAnnote's labels say who of three talks; the other models learn an output of their own shape.
        var y = name == "PyAnnote"
            ? Filled(new[] { clips, untrained.Shape[1], 3 }, i => i % 3 == 0 ? 1 : 0)
            : Filled(untrained.Shape.ToArray(), i => i % 2);
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(x, y))
            .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-2, MaxIterations = 3, BatchSize = 4 }))
            .BuildAsync();
        var trained = result.Predict(x);
        Assert.Equal(untrained.Shape.ToArray(), trained.Shape.ToArray());
        Assert.All(trained.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.NotEqual(untrained.ToArray(), trained.ToArray());

        var built = Assert.IsAssignableFrom<NeuralNetworkBase<double>>(result.Model);
        // The builder's result predicts through a compiled graph with merged layers, which may round the last digits differently.
        var direct = built.Predict(x);
        for (int i = 0; i < direct.Length; i++) Assert.Equal(direct.GetFlat(i), trained.GetFlat(i), 10);
        using var restored = Create(name, 9);
        restored.Deserialize(built.Serialize());
        Assert.Equal(direct.ToArray(), restored.Predict(x).ToArray());
        using var clone = (NeuralNetworkBase<double>)built.DeepCopy();
        Assert.Equal(direct.ToArray(), clone.Predict(x).ToArray());
    }
}

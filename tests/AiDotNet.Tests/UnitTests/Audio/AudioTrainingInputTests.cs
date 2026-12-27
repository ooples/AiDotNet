using System;
using System.Linq;
using AiDotNet.Audio;
using AiDotNet.Audio.Emotion;
using AiDotNet.Audio.Enhancement;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Audio;

/// <summary>
/// A model that predicts from the spectrum of a recording is trained on that spectrum. Two models trained on the samples
/// themselves, and their first dense layer was then cut or extended for the spectrum at the first prediction.
/// </summary>
public class AudioTrainingInputTests
{
    private const int Samples = 8960;

    [Theory]
    [InlineData("NoiseReducer", 1)]
    [InlineData("NoiseReducer", 3)]
    [InlineData("Emotion", 1)]
    [InlineData("Emotion", 3)]
    public void TrainingAndPrediction_ReadTheSameInput(string kind, int recordings)
    {
        using var model = Create(kind);
        int outputs = kind == "Emotion" ? 4 : 129;
        var target = new Tensor<double>(new[] { recordings, outputs });
        for (int row = 0; row < recordings; row++) target[row, row] = 1;
        for (int step = 0; step < 2; step++) model.Train(Recordings(step, recordings), target);
        model.SetTrainingMode(false);

        var weights = model.GetParameters().ToArray();
        Assert.Equal(outputs, model.Predict(Recordings(9, 1)).Length);
        Assert.Equal(weights, model.GetParameters().ToArray());
    }

    /// <summary>
    /// The emotion model takes a waveform or a ready-made spectrogram, [recordings, frames, mels] or
    /// [recordings, 1, frames, mels]. Training read such a spectrogram as samples, while prediction used it as it is.
    /// </summary>
    [Theory]
    [InlineData(1, false)]
    [InlineData(3, false)]
    [InlineData(1, true)]
    [InlineData(3, true)]
    public void TheEmotionModel_TrainsOnAWaveformAndOnAReadyMadeSpectrogram(int recordings, bool withChannelAxis)
    {
        // As many frames as the waveform gives (one per 256 samples and one more): trained weights refuse another length.
        const int frames = Samples / 256 + 1, mels = 64;
        var random = new Random(4);
        var spectrogram = new Tensor<double>(
            withChannelAxis ? new[] { recordings, 1, frames, mels } : new[] { recordings, frames, mels },
            new Vector<double>(Enumerable.Range(0, recordings * frames * mels).Select(_ => random.NextDouble() - 0.5).ToArray()));
        var target = new Tensor<double>(new[] { recordings, 4 });
        for (int row = 0; row < recordings; row++) target[row, row] = 1;

        using var model = Create("Emotion");
        model.Train(Recordings(0, recordings), target);
        var afterTheWaveform = model.GetParameters().ToArray();
        model.Train(spectrogram, target);
        model.SetTrainingMode(false);
        var weights = model.GetParameters().ToArray();
        Assert.Equal(afterTheWaveform.Length, weights.Length);
        Assert.NotEqual(afterTheWaveform, weights);

        var probabilities = model.Predict(spectrogram).ToArray();
        Assert.Equal(recordings * 4, probabilities.Length);
        for (int row = 0; row < recordings; row++) Assert.Equal(1.0, probabilities.Skip(row * 4).Take(4).Sum(), 6);

        Assert.Equal(4, model.Predict(Recordings(9, 1)).Length);
        Assert.Equal(weights, model.GetParameters().ToArray());
    }

    /// <summary>Each recording of a training batch has its own row, as if it were trained on alone.</summary>
    [Fact]
    public void ABatch_HasARowPerRecording()
    {
        using var model = Create("NoiseReducer");
        var batch = Recordings(5, 3);
        var together = model.Predict(batch).ToArray();
        Assert.Equal(3 * 129, together.Length);
        for (int row = 0; row < 3; row++)
        {
            var alone = model.Predict(new Tensor<double>(new[] { 1, Samples },
                new Vector<double>(batch.ToArray().Skip(row * Samples).Take(Samples).ToArray()))).ToArray();
            for (int i = 0; i < alone.Length; i++) Assert.Equal(alone[i], together[row * 129 + i], 10);
        }
    }

    private static AudioNeuralNetworkBase<double> Create(string kind) => kind == "Emotion"
        ? new SpeechEmotionRecognizer<double>(
            new NeuralNetworkArchitecture<double>(InputType.TwoDimensional, NeuralNetworkTaskType.Regression,
                inputHeight: 64, inputWidth: 32, inputDepth: 1, outputSize: 4),
            options: new SpeechEmotionRecognizerOptions
            {
                SampleRate = 16000, NumMels = 64, NFft = 1024, HopLength = 256, InputDurationSeconds = 0.56,
                NumConvBlocks = 2, BaseFilters = 8, HiddenDim = 32, DropoutRate = 0.0,
                EmotionLabels = new[] { "neutral", "happy", "sad", "angry" }, IncludeArousalValence = false
            })
        : new NeuralNoiseReducer<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                NetworkComplexity.Simple, inputSize: 129, outputSize: 129),
            new NeuralNoiseReducerOptions { FftSize = 256, HopSize = 128, NumStages = 2, BottleneckDim = 16 });

    private static Tensor<double> Recordings(int seed, int count)
    {
        var random = new Random(seed);
        return new Tensor<double>(new[] { count, Samples },
            new Vector<double>(Enumerable.Range(0, count * Samples).Select(_ => random.NextDouble() - 0.5).ToArray()));
    }
}

using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// Issue #3032: AudioVisualEventLocalizationNetwork fuses audio and visual features as a token sequence, so the
/// fused methods run and ClassifyEvent returns a distribution, and its audio front end is VGGish's log-mel. The
/// log-mel reference is torchvggish 0.2's <c>mel_features.log_mel_spectrogram</c> with <c>vggish_params</c>.
/// </summary>
[Collection("FusedTrainingSerial")]
public class AudioVisualEventLocalizationIssue3032Tests
{
    private static AudioVisualEventLocalizationNetwork<double> Model() =>
        new(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
                inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 4),
            new AudioVisualEventLocalizationOptions
            {
                EmbeddingDimension = 8, NumEncoderLayers = 1, AudioEmbeddingFullyConnectedWidth = 16, AudioEmbeddingSize = 8,
            },
            new[] { "dog", "car", "music" }, null, null, 1);

    private static Tensor<double> Frame(int offset)
    {
        var values = new double[3 * 32 * 32];
        for (int i = 0; i < values.Length; i++) values[i] = 0.5 + 0.4 * Math.Sin(0.37 * (i + offset));
        return new Tensor<double>(new[] { 3, 32, 32 }, new Vector<double>(values));
    }

    private static Tensor<double> Waveform(int length) =>
        new(new[] { length }, new Vector<double>(Enumerable.Range(0, length)
            .Select(i => 0.5 * Math.Sin(2 * Math.PI * 440 * i / 16000.0) + 0.1 * Math.Sin(0.3 + 0.7548776662466927 * i)).ToArray()));

    [Fact(Timeout = 120000)]
    public async Task ClassifyEvent_ReturnsADistributionOverTheCandidates()
    {
        await Task.Yield();
        var model = Model();
        var frames = new[] { Frame(0), Frame(7) };

        var probabilities = model.ClassifyEvent(Waveform(16000), frames, new[] { "dog", "car" });

        Assert.Equal(new[] { "dog", "car" }, probabilities.Keys.ToArray());
        Assert.All(probabilities.Values, p => Assert.InRange(p, 0.0, 1.0));
        Assert.Equal(1.0, probabilities.Values.Sum(), 12);
        Assert.Throws<ArgumentException>(() => model.ClassifyEvent(Waveform(16000), frames, new[] { "cat" }));

        Assert.NotNull(model.DetectEvents(Waveform(16000), frames, 2.0).ToList());
    }

    // The VGGish patch was cut from the log-mel outside the engine, so compiled training heard the first waveform on every
    // step. 4000 samples fill less than one patch (the last frame repeats), 32000 make two segments.
    [Theory]
    [InlineData(4000)]
    [InlineData(32000)]
    public void CompiledTraining_HearsTheWaveformOfEachStep(int length)
    {
        int outputs = Model().Predict(Waveform(length)).Length;
        UnitTests.Video.VideoClipTrainingTests.AssertCompiledTrainingReadsEveryBatch(Model, Enumerable.Range(1, 3).Select(k =>
        {
            var wave = new Vector<double>(Enumerable.Range(0, length).Select(i => 0.5 * Math.Sin(2 * Math.PI * 300 * k * i / 16000.0)).ToArray());
            var target = new Vector<double>(Enumerable.Range(0, outputs).Select(i => i % 3 == k - 1 ? 1.0 : 0.0).ToArray());
            return (new Tensor<double>(new[] { length }, wave), new Tensor<double>(new[] { outputs }, target));
        }).ToArray());
    }

    [Fact(Timeout = 60000)]
    public async Task AudioFrontEnd_IsVGGishLogMel()
    {
        await Task.Yield();
        var mel = new VGGishLogMelSpectrogram<double>().Forward(Waveform(4000));

        // torchvggish: 1 + (4000 - 400) / 160 = 23 frames of 64 bands, values in [-4.6050235322437585, 4.08917493435081].
        Assert.Equal(new[] { 23, 64 }, mel.Shape.ToArray());
        var values = mel.ToArray();
        Assert.Equal(-4.6050235322437585, values.Min(), 8);
        Assert.Equal(4.08917493435081, values.Max(), 8);

        int[] bands = { 0, 5, 10, 20, 40, 63 };
        double[][] expected =
        {
            new[] { -3.735620072403004, -0.347503886114046, 1.7921014866730633, -4.227360880484551, -4.522059935608686, -4.603516939754752 },
            new[] { -3.7722377133696052, -0.34923222228541123, 1.792255563788538, -4.203442809534762, -4.524070300509212, -4.6034273280259645 },
            new[] { -3.840865963376245, -0.3520522850270517, 1.7925061740298485, -4.171022131632368, -4.521789793605661, -4.603332436138524 },
        };
        int[] frameIndex = { 0, 11, 22 };
        for (int f = 0; f < frameIndex.Length; f++)
            for (int b = 0; b < bands.Length; b++)
                Assert.Equal(expected[f][b], mel[frameIndex[f], bands[b]], 8);
    }
}

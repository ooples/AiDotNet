using System;
using System.Linq;
using System.Threading.Tasks;
using System.Reflection;
using AiDotNet.Audio.AudioGen;
using AiDotNet.Audio.Emotion;
using AiDotNet.Audio.Enhancement;
using AiDotNet.Audio.Features;
using AiDotNet.Audio.LanguageIdentification;
using AiDotNet.Audio.MusicAnalysis;
using AiDotNet.Audio.StableAudio;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// Issue #3030: audio front ends and samplers against librosa, numpy and diffusers.
/// Probe values use w(k, a) = a·sin(0.7548776662466927k + 0.3).
/// </summary>
public class AudioIssue3030Tests
{
    private static double W(int k, double a) => a * Math.Sin(0.7548776662466927 * k + 0.3);

    private static Tensor<double> Probe(int offset, int length)
    {
        var values = new double[length];
        for (int i = 0; i < length; i++) values[i] = W(offset + i, 1.0);
        return new Tensor<double>(new[] { length }, new Vector<double>(values));
    }

    [Fact(Timeout = 60000)]
    public async Task StableAudioEulerStep_MatchesFlowMatchEulerDiscreteScheduler()
    {
        await Task.Yield();
        var x = Probe(5000, 16);
        var v = Probe(6000, 16);

        // From sigma 0.5 on the 10-step schedule sigmas = 1 - i/10.
        var next = AiDotNet.Audio.StableAudio.StableAudioModel<double>.EulerStep(AiDotNetEngine.Current, x, v, 0.5, 10);

        // diffusers 0.43 FlowMatchEulerDiscreteScheduler(sigmas=[1 - i/10]).step(v, t_5, x).prev_sample
        // diffusers runs the step in float32 (it upcasts the sample to float32 and its sigmas are float32), so the
        // reference carries float32 rounding (about 2e-8 here). It is compared within an absolute 1e-7: rounding both
        // values to 6 places fails whenever they straddle a rounding boundary (element 11 differs by 1e-8 yet rounds to
        // 0.393332 against 0.393331).
        double[] expected =
        {
            -0.9405672948324572, -0.6968644797156256, -0.07456265077787835, 0.5882482412974499, 0.9314701720725099,
            0.7686343800127855, 0.18820777692797255, -0.4944701035754486, -0.9085076527935824, -0.828962808794729,
            -0.2990513347183955, 0.3933315010542642, 0.8720215392172601, 0.8769516820951032, 0.40544337113491635,
            -0.2863379653952613,
        };
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], next[i], 1e-7);
    }

    private static Tensor<double> ProbeSignal(int length, int sampleRate)
    {
        var values = new double[length];
        for (int i = 0; i < length; i++)
            values[i] = 0.5 * Math.Sin(2 * Math.PI * 440 * i / sampleRate) + 0.2 * Math.Sin(2 * Math.PI * 1234.5 * i / sampleRate)
                + 0.05 * (((7919L * i) % 1000) / 1000.0 - 0.5);
        return new Tensor<double>(new[] { length }, new Vector<double>(values));
    }

    [Fact(Timeout = 60000)]
    public async Task Stft_ReflectPadsWithoutRepeatingTheEdge_AndUsesThePeriodicHann()
    {
        await Task.Yield();
        var stft = new ShortTimeFourierTransform<double>(nFft: 32, hopLength: 8);

        var magnitude = stft.Magnitude(ProbeSignal(96, 8000));

        // numpy.abs(librosa.stft(x, n_fft=32, hop_length=8, window='hann', center=True, pad_mode='reflect')).T,
        // librosa 0.11. Frames 0 and 1 test the leading reflection; every frame tests the periodic window.
        var expected = new (int Frame, double[] Values)[]
        {
            (0, new[] { 4.492864829783771, 3.698236588155331, 0.3505153431619035, 1.2775622739869454, 0.08450464510202571, 0.5050222433342829, 1.354653026209555, 0.8610998027308525, 0.5285439234449092, 0.42994132843949623, 0.3469761498464947, 0.31885296554548387, 0.27608023324253617, 0.26595461789284536, 0.2517443942402558, 0.2398033562254247, 0.2469093523441277 }),
            (1, new[] { 1.1752692765893045, 3.4824512805771994, 3.033396679952723, 1.6201419609408085, 0.869744816981737, 1.2622142486725054, 1.097017127932531, 0.309425386156025, 0.2830883728520341, 0.22320057683430775, 0.1616509170603043, 0.17590677815568773, 0.12089538746733565, 0.14153837394505386, 0.131767533161474, 0.10584475897914562, 0.14039087433020558 }),
            (6, new[] { 0.3723108100634547, 2.707100325269951, 3.8666372695529367, 1.321174632102021, 0.819657376781347, 1.5729557876349787, 0.6951300786140783, 0.035870232769160966, 0.043238413489042844, 0.02832315941964121, 0.02822686142383094, 0.03573006867624933, 0.017791711950610904, 0.031271721415338904, 0.026024181559393598, 0.018875410652277772, 0.03282129594848973 }),
            (12, new[] { 0.04966626495743613, 2.398958453721122, 4.04391177225896, 1.8976049980517187, 0.1400942196605177, 1.2352016522601053, 1.1098849592114821, 0.2999491488954049, 0.11664930744649421, 0.08056623969324454, 0.0984333937410196, 0.07834204612092074, 0.03382884258884053, 0.04348989152493592, 0.06968736338549215, 0.048276861722370654, 0.02215819914559221 }),
        };
        Assert.Equal(new[] { 13, 17 }, magnitude.Shape.ToArray());
        foreach (var (frame, values) in expected)
            for (int f = 0; f < values.Length; f++)
                Assert.True(Math.Abs(magnitude[frame, f] - values[f]) < 1e-9,
                    $"frame {frame} bin {f}: {magnitude[frame, f]:G17} vs librosa {values[f]:G17}");
    }

    private static TResult Private<TResult>(object model, string member, params object[] args) where TResult : class
    {
        var type = model.GetType();
        while (type is not null)
        {
            var method = type.GetMethod(member, BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.DeclaredOnly);
            if (method is not null) return method.Invoke(model, args) as TResult ?? throw new InvalidOperationException(member + " returned null.");
            var field = type.GetField(member, BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.DeclaredOnly);
            if (field is not null) return field.GetValue(model) as TResult ?? throw new InvalidOperationException(member + " is null.");
            type = type.BaseType;
        }
        throw new InvalidOperationException(member + " not found.");
    }

    [Fact(Timeout = 60000)]
    public async Task Mfcc_RejectsMoreCoefficientsThanMelBands()
    {
        await Task.Yield();
        // A DCT-II over 40 bands has 40 independent coefficients: c40 = 0 and c(80 - k) = -c(k).
        Assert.Throws<ArgumentOutOfRangeException>(() => new MfccExtractor<double>(new MfccOptions { NumCoefficients = 80, NumMels = 40 }));
    }

    [Fact(Timeout = 120000)]
    public async Task VoxLingua107_ComputesEightyMfccsOverEightyMelBands_WithoutAliases()
    {
        await Task.Yield();
        var lid = new VoxLingua107Identifier<double>(new NeuralNetworkArchitecture<double>(inputFeatures: 80, outputSize: 107),
            new VoxLingua107Options());
        var extractor = Private<MfccExtractor<double>>(lid, "_mfccExtractor");

        var features = extractor.Extract(ProbeSignal(16000, 16000));

        // 80 coefficients per frame (no deltas). Over 40 bands, column 40 was ~1e-13 and c(80 - k) = -c(k).
        Assert.Equal(80, features.Shape[features.Shape.Length - 1]);
        int frames = features.Shape[0];
        double column40 = 0, aliasGap = double.MaxValue;
        for (int t = 0; t < frames; t++) column40 = Math.Max(column40, Math.Abs(features[t, 40]));
        for (int k = 41; k < 80; k++)
        {
            double gap = 0;
            for (int t = 0; t < frames; t++) gap = Math.Max(gap, Math.Abs(features[t, k] + features[t, 80 - k]));
            aliasGap = Math.Min(aliasGap, gap);
        }
        Assert.True(column40 > 1e-3, $"coefficient 40 is {column40:G6} in every frame: it is an alias.");
        Assert.True(aliasGap > 1e-6, $"some coefficient k > 40 equals -c(80 - k) (gap {aliasGap:G6}).");
    }

    [Fact(Timeout = 120000)]
    public async Task SpeechEmotionRecognizer_StandardizesEachUtteranceOnItsOwn()
    {
        await Task.Yield();
        var ser = new SpeechEmotionRecognizer<double>(
            new NeuralNetworkArchitecture<double>(inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.Regression,
                inputHeight: 64, inputWidth: 32, inputDepth: 1, outputSize: 4),
            options: new SpeechEmotionRecognizerOptions
            {
                SampleRate = 16000, NumMels = 64, NFft = 1024, HopLength = 256, InputDurationSeconds = 0.56,
                NumConvBlocks = 2, BaseFilters = 8, HiddenDim = 32, DropoutRate = 0.0,
                EmotionLabels = new[] { "neutral", "happy", "sad", "angry" }, IncludeArousalValence = false,
            });
        var x = ProbeSignal(8960, 16000);
        var quiet = new Tensor<double>(new[] { 8960 });
        for (int i = 0; i < 8960; i++) quiet[i] = 0.3 * x[i];
        var batch = new Tensor<double>(new[] { 2, 8960 });
        for (int i = 0; i < 8960; i++) { batch[0, i] = x[i]; batch[1, i] = quiet[i]; }

        var together = Private<Tensor<double>>(ser, "PreprocessAudio", batch);
        var aloneLoud = Private<Tensor<double>>(ser, "PreprocessAudio", x);
        var aloneQuiet = Private<Tensor<double>>(ser, "PreprocessAudio", quiet);

        // Each clip's z-scored features are the clip's own: the same in the batch as alone.
        int per = aloneLoud.Length;
        Assert.Equal(2 * per, together.Length);
        for (int i = 0; i < per; i++)
        {
            Assert.Equal(aloneLoud[i], together[i], 9);
            Assert.Equal(aloneQuiet[i], together[per + i], 9);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task MusicStructureAnalyzer_FrontEndUsesItsMelFftAndHopOptions()
    {
        await Task.Yield();
        var options = new MusicStructureAnalyzerOptions { NumMels = 64, FftSize = 1024, HopLength = 256 };
        var analyzer = new MusicStructureAnalyzer<double>(new NeuralNetworkArchitecture<double>(inputFeatures: 64, outputSize: 8), options);

        var mel = Private<Tensor<double>>(analyzer, "PreprocessAudio", ProbeSignal(22050, 22050));

        // librosa.feature.melspectrogram(y, sr=22050, n_fft=1024, hop_length=256, n_mels=64).T has shape (87, 64).
        Assert.Equal(87 * 64, mel.Length);
        Assert.Equal(64, mel.Shape[mel.Shape.Length - 1]);
    }

    [Theory(Timeout = 60000)]
    [InlineData(48000, 960, 32, new[] { 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 5, 5, 7, 7, 8, 10, 12, 13, 15, 18, 20, 24, 28, 31, 37, 42, 50, 56, 67 })]
    [InlineData(48000, 1024, 32, new[] { 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 5, 6, 6, 8, 9, 11, 12, 14, 17, 18, 22, 26, 29, 34, 39, 45, 52, 61, 71 })]
    [InlineData(16000, 512, 24, new[] { 2, 2, 2, 2, 2, 2, 2, 3, 4, 4, 6, 6, 7, 8, 9, 11, 13, 15, 18, 20, 23, 27, 31, 38 })]
    public async Task DeepFilterNet_ErbBands_MatchLibDf(int sampleRate, int fftSize, int bands, int[] expected)
    {
        await Task.Yield();
        // libDF (deepfilterlib 0.5.6): DF(sr, fft_size, hop_size=fft_size // 2, nb_bands, min_nb_erb_freqs=2).erb_widths()
        Assert.Equal(expected, DeepFilterNet<double>.ErbBandWidths(sampleRate, fftSize, bands, 2));
    }

    private static AudioGenModel<double> TinyAudioGen() => new(
        new NeuralNetworkArchitecture<double>(inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.Generative,
            inputHeight: 64, inputWidth: 32, inputDepth: 1, outputSize: 4),
        options: new AudioGenOptions
        {
            SampleRate = 8000, DurationSeconds = 0.1, MaxDurationSeconds = 0.1, TextHiddenDim = 32, LmHiddenDim = 32,
            NumLmLayers = 1, NumHeads = 2, NumCodebooks = 4, CodebookSize = 64, MaxTextLength = 8, Seed = 3,
        });

    [Fact(Timeout = 300000)]
    public async Task AudioGen_GeneratesWithFourCodebooks()
    {
        await Task.Yield();
        var model = TinyAudioGen();

        // Threw "Cannot reshape tensor with 512 elements to shape [64, 32]" in the decoder's cross-attention.
        var audio = model.GenerateAudio("a dog barking", durationSeconds: 0.1, seed: 3);

        Assert.True(audio.Length > 0);
        for (int i = 0; i < audio.Length; i++) Assert.False(double.IsNaN(audio[i]) || double.IsInfinity(audio[i]));
    }

    [Fact(Timeout = 300000)]
    public async Task AudioGen_LanguageModelInput_IsTheSumOfTheCodebookEmbeddings()
    {
        await Task.Yield();
        var model = TinyAudioGen();
        var composite = Assert.IsAssignableFrom<AutoregressiveEncoderDecoderLayer<double>>(model.Layers[0]);
        // Inference mode: the decoder's dropout would otherwise draw a different mask for each of the two decodes.
        composite.SetTrainingMode(false);
        var embedding = composite.GetSubLayers().OfType<EmbeddingLayer<double>>().Last();
        var memory = composite.Encode(new Tensor<double>(new[] { 1, 5 }, new Vector<double>(new double[] { 3, 1, 4, 1, 5 })));

        // Codes [1, K = 4, n = 3]; AudioCraft's LM input is sum_k emb_k(codes_k), emb_k = the shared table at k·64.
        var codes = new Tensor<double>(new[] { 1, 4, 3 });
        for (int i = 0; i < codes.Length; i++) codes[i] = (7 * i + 2) % 64;
        Tensor<double>? summed = null;
        for (int k = 0; k < 4; k++)
        {
            var ids = new Tensor<double>(new[] { 1, 3 });
            for (int t = 0; t < 3; t++) ids[0, t] = codes[0, k, t] + 64 * k;
            var e = embedding.Forward(ids);
            summed = summed is null ? e : AiDotNetEngine.Current.TensorAdd(summed, e);
        }
        var expected = composite.DecodeEmbedded(memory, summed ?? throw new InvalidOperationException());

        var actual = composite.DecodeStreams(memory, codes, 64);

        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 10);
    }
}

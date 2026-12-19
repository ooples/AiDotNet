using System;
using System.Threading.Tasks;
using AiDotNet.Audio;
using AiDotNet.Audio.Classification;
using AiDotNet.Audio.Fingerprinting;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// Regression tests for the audio bugs of issue #3011 (Wav2Vec2 language-ID normalization, PANNs log-mel front end).
/// </summary>
public class AudioIssue3011Tests
{
    private const int Samples = 8000;

    private static double[] Clip(double amplitude, double frequency, double offset)
    {
        var x = new double[Samples];
        for (int i = 0; i < Samples; i++) x[i] = amplitude * Math.Sin(2 * Math.PI * frequency * i / 16000.0) + offset;
        return x;
    }

    /// <summary>
    /// Issue #3011 bug 6: Wav2Vec2LanguageIdentifier standardized the flattened [B, samples] batch with one mean and
    /// std, so a clip's features depended on the other clips (row 0 of a 2-clip batch: mean 0.398, std 0.161). Each
    /// utterance is normalized on its own, as Wav2Vec2FeatureExtractor(do_normalize=True) does.
    /// </summary>
    /// <remarks>
    /// Expected values from transformers 5.27.1 (F:/refvenv, float32 output):
    /// <code>
    /// t = np.arange(8000) / 16000.0
    /// a = 0.1 * np.sin(2 * np.pi * 220 * t) + 0.05; b = 0.8 * np.sin(2 * np.pi * 700 * t) - 0.3
    /// fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True)
    /// out = fe([a, b], sampling_rate=16000, return_tensors="np")["input_values"]
    /// out[:, [0, 1, 100, 4000, 7999]]
    /// # a: [0.0, 0.122026138007641, 0.999989986419678, 0.0, -0.122026138007641]
    /// # b: [0.0, 0.383874714374542, 0.99999988079071, 0.0, -0.383874714374542]
    /// </code>
    /// </remarks>
    [Fact(Timeout = 60000)]
    public async Task Wav2Vec2Normalization_IsPerUtterance_AsWav2Vec2FeatureExtractor()
    {
        await Task.Yield();
        var a = Clip(0.1, 220, 0.05);
        var b = Clip(0.8, 700, -0.3);
        var batch = new Tensor<double>(new[] { 2, Samples });
        for (int i = 0; i < Samples; i++)
        {
            batch[0, i] = a[i];
            batch[1, i] = b[i];
        }
        var single = new Tensor<double>(a, new[] { 1, Samples });

        var engine = AiDotNetEngine.Current;
        var both = AudioEngineOps.ZeroMeanUnitVarianceRows(engine, batch);
        var alone = AudioEngineOps.ZeroMeanUnitVarianceRows(engine, single);

        int[] at = { 0, 1, 100, 4000, 7999 };
        double[] expectedA = { 0.0, 0.122026138007641, 0.999989986419678, 0.0, -0.122026138007641 };
        double[] expectedB = { 0.0, 0.383874714374542, 0.99999988079071, 0.0, -0.383874714374542 };
        for (int j = 0; j < at.Length; j++)
        {
            // The reference is float32; agree to its precision.
            Assert.True(Math.Abs(expectedA[j] - both[0, at[j]]) <= 2e-6, $"a[{at[j]}] = {both[0, at[j]]:R}");
            Assert.True(Math.Abs(expectedB[j] - both[1, at[j]]) <= 2e-6, $"b[{at[j]}] = {both[1, at[j]]:R}");
        }
        for (int i = 0; i < Samples; i++) Assert.True(Math.Abs(alone[0, i] - both[0, i]) <= 1e-12, $"row 0 [{i}] depends on row 1");
    }

    // 1 s at 32 kHz: 0.5 sin(2 pi 440 t) + 0.2 sin(2 pi 1234.5 t) + 0.05 ((i * 7919 mod 1000) / 1000 - 0.5).
    private static Tensor<double> PannsSignal()
    {
        var x = new Tensor<double>(new[] { 32000 });
        for (int i = 0; i < 32000; i++)
            x[i] = 0.5 * Math.Sin(2 * Math.PI * 440 * i / 32000.0) + 0.2 * Math.Sin(2 * Math.PI * 1234.5 * i / 32000.0)
                   + 0.05 * ((i * 7919L % 1000) / 1000.0 - 0.5);
        return x;
    }

    private static Tensor<double> Preprocess(object model, Tensor<double> audio)
    {
        var method = model.GetType().GetMethod("PreprocessAudio",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public)
            ?? throw new InvalidOperationException("PreprocessAudio not found.");
        return (Tensor<double>)(method.Invoke(model, new object[] { audio }) ?? throw new InvalidOperationException("null"));
    }

    // librosa 1.0.1 (F:/refvenv), the torchlibrosa recipe PANNs uses:
    //   S = np.abs(librosa.stft(x, n_fft=1024, hop_length=320, window='hann', center=True, pad_mode='reflect'))**2
    //   fb = librosa.filters.mel(sr=32000, n_fft=1024, n_mels=64, fmin=50, fmax=14000)   # Slaney scale and norm
    //   mel = 10 * np.log10(np.maximum(fb @ S, 1e-10)).T                                   # (101, 64)
    private static readonly (int Frame, int Bin, double Db)[] LibrosaLogMel =
    {
        (50, 4, -26.942711668291956), (50, 5, 13.738624052389), (50, 6, 24.85592391724292),
        (50, 7, 20.992234434888886), (50, 8, -15.537264839231035), (50, 9, -33.65382639336249),
        (10, 0, -36.3307885741556), (10, 20, 15.548762124558582), (10, 40, -39.53808152422945),
        (10, 63, -29.877290018685247), (100, 5, 20.542894916958563), (100, 30, -21.084601538437305),
    };

    /// <summary>
    /// Issue #3011 bug 1: PANNs built a generic HTK, unit-area mel filterbank with a -80 dB floor; PANNs' front end is
    /// torchlibrosa's, i.e. librosa's Slaney filterbank and 10 log10(max(x, 1e-10)) (up to 69 dB off before).
    /// </summary>
    [Fact(Timeout = 300000)]
    public async Task PANNs_LogMel_MatchesLibrosaSlaney()
    {
        await Task.Yield();
        var model = new PANNs<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputSize: 32000, outputSize: 527));
        var mel = Preprocess(model, PannsSignal());

        Assert.Equal(new[] { 101, 64 }, mel.Shape.ToArray());
        foreach (var (frame, bin, db) in LibrosaLogMel)
            Assert.True(Math.Abs(db - mel[frame, bin]) <= 1e-6, $"[{frame}, {bin}] = {mel[frame, bin]:R}, librosa {db:R}");
    }

    /// <summary>
    /// Issue #3011 bug 2: PANNsModel reshaped the engine's [batch, mels, frames] output to [batch, 1, frames, mels]
    /// without permuting it (87 dB from the reference), with the HTK filterbank. It now feeds CNN14 the
    /// librosa/torchlibrosa log-mel laid out [batch, 1, frames, mels].
    /// </summary>
    [Fact(Timeout = 300000)]
    public async Task PANNsModel_LogMel_IsFramesByMels_AndMatchesLibrosaSlaney()
    {
        await Task.Yield();
        var model = new PANNsModel<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputSize: 32000, outputSize: 527));
        var mel = Preprocess(model, PannsSignal());

        Assert.Equal(new[] { 1, 1, 101, 64 }, mel.Shape.ToArray());
        foreach (var (frame, bin, db) in LibrosaLogMel)
            Assert.True(Math.Abs(db - mel[0, 0, frame, bin]) <= 1e-6, $"[{frame}, {bin}] = {mel[0, 0, frame, bin]:R}, librosa {db:R}");
    }
}

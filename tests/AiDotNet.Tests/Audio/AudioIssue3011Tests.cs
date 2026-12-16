using System;
using System.Threading.Tasks;
using AiDotNet.Audio;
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
}

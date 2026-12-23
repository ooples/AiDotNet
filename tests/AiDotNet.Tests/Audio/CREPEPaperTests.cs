using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Audio.MusicAnalysis;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// CREPE (Kim et al. 2018) against the authors' network and decoder, <c>marl/crepe</c>'s <c>crepe/core.py</c>.
/// </summary>
public class CREPEPaperTests
{
    // torch 2.16 (float64): core.py's layers (Keras "same" padding, batch-norm epsilon 1e-3) with capacity multiplier 1,
    // every weight set to Weight(name, i), input Sample(row, i). The same code with the published "tiny" weights hears a
    // 220 Hz tone as 220.2 to 220.6 Hz. Every 45th of the 360 bins, for both rows.
    private static readonly double[] Expected =
    {
        0.5204436695657682, 0.5918235101303838, 0.49834998861638186, 0.5667648444147073,
        0.4194056394824197, 0.492830068200314, 0.49988167207111744, 0.49461716865689104,
        0.5212855710834328, 0.5924166344866261, 0.4978236081352044, 0.566519802716126,
        0.41961958765619095, 0.4932124616064105, 0.4991625990998527, 0.494592446550422,
    };

    private static double Sample(int row, int i) => Math.Sin(0.05 * i * (row + 1)) + (0.3 * Math.Cos(0.31 * i));

    private static double[] Weight(string name, int count)
    {
        long h = 0;
        foreach (char ch in name) h = ((h * 131) + ch) % 2147483647;
        double phase = (h % 10007) * 0.001;
        return Enumerable.Range(0, count).Select(k =>
        {
            double v = Math.Sin(phase + (0.7548776662466927 * k) + (0.0137 * k * (k % 97)));
            return name.EndsWith("kernel", StringComparison.Ordinal) ? 0.05 * v
                : name.EndsWith("gamma", StringComparison.Ordinal) ? 1 + (0.2 * v)
                : name.EndsWith("moving_mean", StringComparison.Ordinal) ? 0.1 * v
                : name.EndsWith("moving_variance", StringComparison.Ordinal) ? 0.75 + (0.25 * v)
                : (0.3 * v) + 0.2;
        }).ToArray();
    }

    private static CREPE<double> Model(int capacity, Action<CREPEOptions>? configure = null)
    {
        var options = new CREPEOptions { CapacityMultiplier = capacity };
        configure?.Invoke(options);
        return new CREPE<double>(new NeuralNetworkArchitecture<double>(inputFeatures: options.FrameSize, outputSize: options.NumBins), options);
    }

    /// <summary>Copies weights named as in Keras, convolutions as [out, in, width] and the classifier as [in, out].</summary>
    internal static void Load(CREPE<double> model, Func<string, int, double[]> weight)
    {
        model.Predict(new Tensor<double>(new[] { 1, 1024 }));   // sizes the lazy layers
        var layers = model.Layers;
        int channels = 1;
        for (int i = 1; i <= 6; i++)
        {
            var block = Assert.IsType<CREPEConvBlockLayer<double>>(layers[i - 1]);
            int output = block.Normalization.GetRunningMean().Length, width = i == 1 ? 512 : 64;
            double[] Read(string part, int count) => weight($"conv{i}{part}", count);
            block.Convolution.SetParameters(new Vector<double>(Read("/kernel", output * channels * width).Concat(Read("/bias", output)).ToArray()));
            block.Normalization.SetParameters(new Vector<double>(Read("-BN/gamma", output).Concat(Read("-BN/beta", output))
                .Concat(Read("-BN/moving_mean", output)).Concat(Read("-BN/moving_variance", output)).ToArray()));
            channels = output;
        }

        layers[6].SetParameters(new Vector<double>(
            weight("classifier/kernel", 4 * channels * 360).Concat(weight("classifier/bias", 360)).ToArray()));
    }

    [Fact]
    public void Activation_MatchesTheAuthorsNetwork()
    {
        var model = Model(1);
        Load(model, Weight);
        var input = new Tensor<double>(new[] { 2, 1024 });
        for (int b = 0; b < 2; b++)
            for (int i = 0; i < 1024; i++) input[b, i] = Sample(b, i);

        var activation = model.Predict(input);

        Assert.Equal(new[] { 2, 360 }, activation.Shape.ToArray());
        var picked = Enumerable.Range(0, 16).Select(k => activation[k / 8, (k % 8) * 45]).ToArray();
        for (int k = 0; k < 16; k++) Assert.Equal(Expected[k], picked[k], 9);
    }

    [Theory]
    [InlineData(4, 487_096)]
    [InlineData(32, 22_244_328)]
    public void ParameterCount_MatchesThePublishedModels(int capacity, long expected)
    {
        // Keras's total for core.py's "tiny" and "full" models.
        int[] filters = { 32, 4, 4, 4, 8, 16 };
        long count = 0, channels = 1;
        for (int i = 0; i < 6; i++)
        {
            long output = filters[i] * capacity;
            count += (output * channels * (i == 0 ? 512 : 64)) + (5 * output);   // bias, gamma, beta, moving mean and variance
            channels = output;
        }

        count += ((4 * channels) + 1) * 360;
        Assert.Equal(expected, count);
        var model = Model(capacity);
        model.Predict(new Tensor<double>(new[] { 1, 1024 }));
        Assert.Equal(expected, (long)model.GetParameters().Length);
    }

    [Fact]
    public void Training_UpdatesEveryConvolution()
    {
        var model = Model(1);
        var input = new Tensor<double>(new[] { 2, 1024 });
        for (int b = 0; b < 2; b++)
            for (int i = 0; i < 1024; i++) input[b, i] = Sample(b, i);
        var target = new Tensor<double>(new[] { 2, 360 });
        target[0, 100] = 1;
        target[1, 200] = 1;
        model.Predict(input);
        double[][] Snapshot() => model.Layers.Take(6).Select(l => ((CREPEConvBlockLayer<double>)l).Convolution.GetParameters().ToArray()).ToArray();
        var before = Snapshot();

        for (int i = 0; i < 3; i++) model.Train(input, target);

        var after = Snapshot();
        for (int l = 0; l < 6; l++) Assert.False(before[l].SequenceEqual(after[l]), $"convolution {l + 1} did not train");
    }

    [Fact]
    public void ViterbiPath_RepairsSingleFrameJumps()
    {
        // hmmlearn's path for crepe.core.to_viterbi_cents' transition and emission probabilities.
        var path = CREPE<double>.ViterbiPath(new[] { 100, 101, 102, 162, 103, 104, 104, 20, 105 }, 360);
        Assert.Equal(new[] { 100, 101, 102, 102, 103, 104, 104, 104, 105 }, path);
    }

    [Fact]
    public void Contour_CentersFramesAndDecodesTheNineBinsAroundThePeak()
    {
        // A constant activation peaking at bin 171: the classifier's bias alone decides it.
        var model = Model(1, o => o.VoicingThreshold = 0.5);
        double Logit(int bin) => Math.Max(-6, 2 - Math.Abs(bin - 171.25));
        Load(model, (name, count) => name == "classifier/bias" ? Enumerable.Range(0, count).Select(Logit).ToArray()
            : name == "classifier/kernel" ? new double[count] : Weight(name, count));
        double weighted = 0, total = 0;
        for (int b = 167; b <= 175; b++)
        {
            double s = 1 / (1 + Math.Exp(-Logit(b)));
            weighted += s * b;
            total += s;
        }

        double expected = 10 * Math.Pow(2, (1997.3794084376191 + (20 * weighted / total)) / 1200);

        var contour = model.ExtractDetailedPitchContour(new Tensor<double>(new[] { 1600 }));

        Assert.Equal(11, contour.Count);   // 1 + 1600 / 160: the first frame is centered on time 0
        // Without a path the frames are decoded one by one, here across two batches.
        var direct = Model(1, o => { o.VoicingThreshold = 0.5; o.UseViterbiDecoding = !o.UseViterbiDecoding; });
        Load(direct, (name, count) => name == "classifier/bias" ? Enumerable.Range(0, count).Select(Logit).ToArray()
            : name == "classifier/kernel" ? new double[count] : Weight(name, count));
        var other = direct.ExtractDetailedPitchContour(new Tensor<double>(new[] { 6400 }));
        Assert.Equal(41, other.Count);
        Assert.Equal(0.4, other[40].Time, 9);
        Assert.All(other, frame => Assert.Equal(expected, frame.Pitch, 4));
        for (int f = 0; f < contour.Count; f++)
        {
            Assert.Equal(f * 0.01, contour[f].Time, 9);
            Assert.True(contour[f].IsVoiced);
            Assert.Equal(expected, contour[f].Pitch, 4);
            Assert.Equal(1 / (1 + Math.Exp(-Logit(171))), contour[f].Confidence, 9);
        }
    }

    [Fact]
    public void Contour_FollowsEachDecodingOption()
    {
        // The classifier's bias alone decides the activation: a peak at bin 171 of confidence sigmoid(1.75) = 0.85.
        static double Logit(int bin) => Math.Max(-6, 2 - Math.Abs(bin - 171.25));
        static IReadOnlyList<PitchFrame<double>> Contour(Action<CREPEOptions> change)
        {
            var model = Model(1, change);
            Load(model, (name, count) => name == "classifier/bias" ? Enumerable.Range(0, count).Select(Logit).ToArray()
                : name == "classifier/kernel" ? new double[count] : Weight(name, count));
            return model.ExtractDetailedPitchContour(new Tensor<double>(new[] { 1600 }));
        }

        static double Pitch(double first, double cents)
        {
            var around = Enumerable.Range(167, 9).Select(b => (Bin: b, Salience: 1 / (1 + Math.Exp(-Logit(b))))).ToArray();
            double center = around.Sum(b => b.Bin * b.Salience) / around.Sum(b => b.Salience);
            return first * Math.Pow(2, center * cents / 1200);
        }

        Assert.All(Contour(o => o.MinFrequency = 40), f => Assert.Equal(Pitch(40, 20), f.Pitch, 6));
        Assert.All(Contour(o => o.CentsPerBin = 10), f => Assert.Equal(Pitch(31.7, 10), f.Pitch, 6));
        Assert.All(Contour(o => o.MaxFrequency = Pitch(31.7, 20) + 1), f => Assert.True(f.IsVoiced));
        Assert.All(Contour(o => o.MaxFrequency = Pitch(31.7, 20) - 1), f => Assert.False(f.IsVoiced));
        Assert.All(Contour(o => o.VoicingThreshold = 0.8), f => Assert.True(f.IsVoiced));
        Assert.All(Contour(o => o.VoicingThreshold = 0.9), f => Assert.False(f.IsVoiced));

        // Ten milliseconds are 80 samples at 8 kHz.
        var slow = Contour(o => o.SampleRate = 8000);
        Assert.Equal(1 + (1600 / 80), slow.Count);
        Assert.Equal(0.2, slow[20].Time, 9);
    }

    [Fact]
    public void Contour_WithViterbi_SmoothsJumps()
    {
        const int Low = 100, High = 250, Bins = 360;
        static IReadOnlyList<PitchFrame<double>> Contour(bool viterbi, double high, double middle)
        {
            var model = Model(1, o => { o.UseViterbiDecoding = viterbi; o.VoicingThreshold = 0; o.MaxFrequency = 1e6; });
            Load(model, (name, count) => name switch
            {
                "classifier/bias" => Enumerable.Range(0, count).Select(b => b == Low ? -middle : b == High && high != 0 ? middle : -50).ToArray(),
                "classifier/kernel" => Weight(name, count).Select((_, i) => (i % Bins == Low ? 1 : i % Bins == High ? high : 0) * Math.Cos(i / Bins)).ToArray(),
                _ => Weight(name, count),
            });
            var random = new Random(3);
            return model.ExtractDetailedPitchContour(new Tensor<double>(Enumerable.Range(0, 4800).Select(_ => random.NextDouble() - 0.5).ToArray(), new[] { 4800 }));
        }

        static double Travel(IReadOnlyList<PitchFrame<double>> contour)
            => contour.Zip(contour.Skip(1), (a, b) => Math.Abs(Math.Log(b.Pitch / a.Pitch))).Sum();
        // What the lower bin alone answers to each frame of the noise. Against the middle of that, the frames peak at one of two bins far apart.
        var answers = Contour(false, 0, 0).Select(f => { double c = Convert.ToDouble(f.Confidence); return Math.Log(c / (1 - c)); }).ToArray();
        double middle = (answers.Max() + answers.Min()) / 2;
        var jumping = Contour(false, -1, middle);
        var smooth = Contour(true, -1, middle);

        Assert.Equal(jumping.Count, smooth.Count);
        Assert.Equal(jumping.Select(f => f.Confidence), smooth.Select(f => f.Confidence));
        Assert.True(Travel(smooth) < 0.5 * Travel(jumping), $"{Travel(smooth)} against {Travel(jumping)}");
    }

    [Fact]
    public void FrameSize_CutsTheRecordingIntoFramesOfThatSize()
    {
        static long Parameters(int frameSize)
        {
            var model = Model(1, o => o.FrameSize = frameSize);
            Assert.Equal(11, model.ExtractDetailedPitchContour(new Tensor<double>(new[] { 1600 })).Count);
            return model.ParameterCount;
        }

        // Six poolings and a stride of four leave 4 steps of a 1024-sample frame and 8 of a 2048-sample one, each with
        // 16 channels into 360 bins.
        Assert.Equal(4 * 16 * 360, Parameters(2048) - Parameters(1024));
    }

    [Fact]
    public void Detection_IgnoresLoudnessAndOffset()
    {
        // core.py standardizes every frame.
        var model = Model(1, o => o.VoicingThreshold = 0);
        Load(model, Weight);
        var quiet = new Tensor<double>(new[] { 1024 });
        var loud = new Tensor<double>(new[] { 1024 });
        for (int i = 0; i < 1024; i++)
        {
            quiet[i] = Sample(0, i);
            loud[i] = (40 * Sample(0, i)) + 3;
        }

        var a = model.DetectPitchWithConfidence(quiet);
        var b = model.DetectPitchWithConfidence(loud);

        Assert.NotNull(a);
        Assert.NotNull(b);
        Assert.Equal(a!.Value.Pitch, b!.Value.Pitch, 6);
        Assert.Equal(a.Value.Confidence, b.Value.Confidence, 9);
    }
}

using System;
using System.Linq;
using AiDotNet.Audio.MusicAnalysis;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>The tempogram and the predominant local pulse against the paper's equations written out in torch.</summary>
public class TempogramPaperTests
{
    // Clicks every 400 samples: 150 beats per minute at 1000 Hz.
    private static double[] Clicks(int samples, int first = 150, int every = 400)
    {
        var x = new double[samples];
        for (int t = 0; t < samples; t++)
        {
            for (int c = first; c <= t; c += every) x[t] += .6 * Math.Exp(-(t - c) / 25.0) * Math.Sin(.9 * (t - c));
            x[t] += .01 * Math.Sin(1.7 * t);
        }

        return x;
    }

    internal static Tempogram<double> Create(params (string Option, object Value)[] changes)
    {
        var options = BandSplitRNNReference.Changed(new TempogramOptions
        {
            SampleRate = 1000, FftSize = 64, HopLength = 10, TempoWindowFrames = 200, MinBPM = 60, MaxBPM = 300, NumTempoBins = 24,
        }, changes);
        return new Tempogram<double>(new NeuralNetworkArchitecture<double>(inputFeatures: 3000, outputSize: options.NumTempoBins), options);
    }

    [Fact]
    public void Tempogram_MatchesTheEquationsAndTheirGradients()
    {
        var layer = new PulseTempogramLayer<double>(1000, 64, 10, 200, 60, 300, 24);
        var parameters = layer.GetTrainableParameters().ToArray();
        parameters[1][1, 0] = .7;
        parameters[1][2, 0] = 1.2;
        var other = Enumerable.Range(0, 3000).Select(t => .3 * Math.Sin((.4 * t) + (4 * Math.Sin(.02 * t))));
        var x = new Tensor<double>(Clicks(3000).Concat(other).ToArray(), new[] { 2, 3000 });
        var novelty = layer.Novelty(x);
        Assert.Equal(new[] { 2, 301 }, novelty.Shape.ToArray());
        double[] rises = { 1.2704590802846552, 0.14738894625406251, 0, 0, 0, 0 };
        for (int i = 0; i < 6; i++) Assert.InRange(novelty[0, 14 + i] - rises[i], -1e-11, 1e-11);

        double[] expected =
        {
            0.008085032734412183, 0.0704301896873548, 0.0690499198892349, 0.008112039941691658,
            0.0015932909026232676, 0.0018697459923851805, 0.0029845893869814293, 0.002317463927705419,
        };
        using var tape = new GradientTape<double>();
        var y = layer.Forward(x);
        for (int i = 0; i < 8; i++) Assert.InRange(y[i / 4, i % 4 * 6] - expected[i], -1e-12, 1e-12);
        var target = new Tensor<double>(new[] { 2, 24 });
        for (int i = 0; i < 48; i++) target[i / 24, i % 24] = .3 * (i % 24) / 23;
        var gradients = tape.ComputeGradients(new MeanSquaredErrorLoss<double>().ComputeTapeLoss(y, target), sources: parameters);
        // Per unit of the compression, and of its logarithm here.
        Assert.InRange(gradients[parameters[0]].ToArray()[0] / (1000 * -8.991242303115904e-07), 1 - 1e-7, 1 + 1e-7);
        double[] weights = { -0.0027784741533797472, -0.0021239565898463274, 0, 0, 0 };
        for (int i = 0; i < 5; i++) Assert.InRange(gradients[parameters[1]].ToArray()[i] - weights[i], -1e-11, 1e-11);
    }

    [Fact]
    public void Channels_AreMixedIntoOneRecording()
    {
        using var model = Create();
        var mono = new Tensor<double>(Clicks(3000), new[] { 3000 });
        var stereo = new Tensor<double>(Clicks(3000).Concat(Clicks(3000)).ToArray(), new[] { 2, 3000 });
        Assert.Equal(model.ComputeOnsetStrength(mono).ToArray(), model.ComputeOnsetStrength(stereo).ToArray());
        Assert.Equal(model.Track(mono).BeatTimes, model.Track(stereo).BeatTimes);
    }

    [Fact]
    public void Track_FindsTheTempoAndTheBeats()
    {
        using var model = Create();
        var x = new Tensor<double>(Clicks(3000), new[] { 3000 });
        var result = model.Track(x);
        Assert.Equal(150, result.Tempo, 9);
        Assert.Equal(0.4, result.BeatInterval, 9);
        // The peaks of the equations' pulse, 10 ms apart.
        int[] frames = { 14, 53, 93, 133, 173, 213, 253, 293 };
        Assert.Equal(frames.Length, result.BeatTimes.Count);
        for (int i = 0; i < frames.Length; i++) Assert.Equal(frames[i] * .01, result.BeatTimes[i], 9);
        Assert.InRange(result.BeatConfidences[0] / result.BeatConfidences[2] / (63.839361076007265 / 99.87693518878358), 1 - 1e-9, 1 + 1e-9);
        Assert.All(result.BeatConfidences, c => Assert.InRange(c, 0.1, 1));
        Assert.InRange(result.TempoConfidence, 0.5, 1);
        Assert.Equal(150, model.EstimateTempo(x), 9);
        var hypotheses = model.GetTempoHypotheses(x);
        Assert.Equal(150, hypotheses[0].Tempo, 9);
        Assert.All(hypotheses.Skip(1), h => Assert.True(h.Confidence < 1));
        Assert.Equal(301, model.ComputeOnsetStrength(x).Length);

        // Another tempo, and silence.
        Assert.Equal(100, model.EstimateTempo(new Tensor<double>(Clicks(6000, 80, 600), new[] { 6000 })), 9);
        var nothing = model.Track(new Tensor<double>(new[] { 3000 }));
        Assert.Empty(nothing.BeatTimes);
        Assert.Equal(0, nothing.TempoConfidence);
        Assert.Throws<ArgumentException>(() => model.Track(new Tensor<double>(new[] { 20 })));
    }

    [Fact]
    public void Downbeats_AreTheStrongestOfEveryFour()
    {
        using var model = Create();
        var x = Clicks(6000);
        // The third click and every fourth after it are louder.
        for (int c = 150 + 800; c < 6000; c += 1600)
            for (int t = c; t < 6000; t++) x[t] += 1.8 * Math.Exp(-(t - c) / 25.0) * Math.Sin(.9 * (t - c));
        var audio = new Tensor<double>(x, new[] { 6000 });
        var beats = model.Track(audio);
        var downbeats = model.DetectDownbeats(audio, beats).DownbeatTimes;
        Assert.InRange(downbeats[0], 0.92, 0.97);
        Assert.InRange(downbeats[1] - downbeats[0], 1.57, 1.63);
    }

    [Fact]
    public void Training_ChangesTheCurve_AndCopiesKeepIt()
    {
        using var model = Create(("LearningRate", 0.05));
        var x = new Tensor<double>(Clicks(3000), new[] { 1, 3000 });
        var target = new Tensor<double>(model.Predict(x).ToArray().Select(v => .5 * v).ToArray(), new[] { 1, 24 });
        double Error() => model.Predict(x).ToArray().Zip(target.ToArray(), (a, b) => (a - b) * (a - b)).Sum();
        double before = Error();
        for (int i = 0; i < 60; i++) model.Train(x, target);
        Assert.True(Error() < 0.1 * before);
        using var copy = Assert.IsType<Tempogram<double>>(model.DeepCopy());
        Assert.Equal(model.Predict(x).ToArray(), copy.Predict(x).ToArray());
    }
}

using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Audio.MusicAnalysis;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// Basic Pitch (Bittner et al. 2022) against Spotify's <c>basic_pitch</c>: <c>models.py</c>, <c>layers/nnaudio.py</c> and
/// <c>note_creation.py</c>.
/// </summary>
public class BasicPitchPaperTests
{
    // torch (float64) copies of models.py and nnaudio.py's CQT2010v2, which reproduce the published nmp.onnx to about 1e-5
    // from audio to outputs. Network: every weight set to Weight(name, i); every 331st output.
    private static readonly double[] ExpectedOutput =
    {
        0.4058479400701944, 0.4705746613955756, 0.5150218497546784, 0.5176602851053905,
        0.38335663140671433, 0.5899530171281336, 0.4530428505344899, 0.5719888308930976,
        0.40233625671850143, 0.5168515819777761, 0.5373207110539446, 0.5645645887054207,
        0.38357656288002845, 0.5250955039969744, 0.43336588342277593, 0.57743201524733,
    };

    // The scaled constant-Q transform of Recording(); every 4001st value.
    private static readonly double[] ExpectedTransform =
    {
        0.5658335259067802, 0.5021034283024078, 0.5284590886515826, 0.49317452884171004,
        0.49704611848128455, 0.5430226695883225, 0.5241219564308899, 0.5514842018674525,
        0.49962643894986547, 0.43019632047556006, 0.5392536947892125, 0.5414875008128556,
        0.4234233123972662, 0.664903102661241,
    };

    // note_creation.py output_to_notes_polyphonic, run unchanged on the activations the test builds: start frame, end frame, MIDI note, amplitude.
    private static readonly (int Start, int End, int Midi, double Amplitude)[] ExpectedNotes =
    {
        (5, 40, 60, 0.7000257318896137),
        (10, 55, 64, 0.4993774006528875),
        (12, 50, 108, 0.5996737551178007),
        (15, 60, 23, 0.45072659962838185),
        (30, 75, 81, 0.5488860283414935),
        (40, 70, 60, 0.5979925979339584),
    };

    // models.py's Keras losses with label smoothing 0.2 and onset weight 0.95.
    private const double ExpectedLoss = 2.6969667388306173;

    internal static double[] Weight(string name, int count)
    {
        long h = 0;
        foreach (char ch in name) h = ((h * 131) + ch) % 2147483647;
        double phase = (h % 10007) * 0.001;
        return Enumerable.Range(0, count).Select(k =>
        {
            double v = Math.Sin(phase + (0.7548776662466927 * k) + (0.0137 * k * (k % 97)));
            return name.EndsWith("kernel", StringComparison.Ordinal) ? 0.05 * v
                : name.EndsWith("gamma", StringComparison.Ordinal) ? 1 + (0.2 * v)
                : name.EndsWith("mean", StringComparison.Ordinal) ? 0.1 * v
                : name.EndsWith("variance", StringComparison.Ordinal) ? 0.75 + (0.25 * v)
                : 0.3 * v;
        }).ToArray();
    }

    private static BasicPitch<double> Model(Action<BasicPitchOptions>? configure = null)
    {
        var options = new BasicPitchOptions();
        configure?.Invoke(options);
        return new BasicPitch<double>(new NeuralNetworkArchitecture<double>(inputFeatures: 309, outputSize: 440), options);
    }

    private static BasicPitchNetworkLayer<double> Network(BasicPitch<double> model)
        => Assert.IsType<BasicPitchNetworkLayer<double>>(Assert.Single(model.Layers));

    private static Tensor<double> Features(int batch, int frames)
        => new(Enumerable.Range(0, batch * frames * 309).Select(i => 0.5 + (0.5 * Math.Sin((0.37 * i) + (0.0021 * (i % 309) * (i % 309))))).ToArray(),
            new[] { batch, frames, 309 });

    private static double[] Recording() => Enumerable.Range(0, 43844).Select(i =>
    {
        double t = i / 22050.0;
        return (0.4 * Math.Sin(2 * Math.PI * 220 * t)) + (t > 0.8 ? 0.3 * Math.Sin(2 * Math.PI * 329.6275569128699 * t) : 0)
            + (0.02 * Math.Sin((double)i * i * 0.01));
    }).ToArray();

    [Fact]
    public void Network_MatchesSpotifysNetwork()
    {
        using var model = Model();
        model.Predict(Features(1, 6));
        var network = Network(model);
        var convolutions = new[] { "contour1", "contour2", "note1", "note2", "onset1", "onset2" };
        for (int i = 0; i < convolutions.Length; i++)
        {
            var layer = network.Convolutions[i];
            int filters = layer.Kernel.Shape[0];
            layer.SetParameters(new Vector<double>(
                Weight(convolutions[i] + "/kernel", layer.Kernel.Length).Concat(Weight(convolutions[i] + "/bias", filters)).ToArray()));
        }

        var norms = new[] { ("input", 1), ("contour1", 8), ("onset1", 32) };
        for (int i = 0; i < norms.Length; i++)
        {
            var (name, channels) = norms[i];
            network.Normalizations[i].SetParameters(new Vector<double>(new[] { "/gamma", "/beta", "/moving_mean", "/moving_variance" }
                .SelectMany(part => Weight(name + part, channels)).ToArray()));
        }

        var output = model.Predict(Features(2, 6));

        Assert.Equal(new[] { 2, 6, 440 }, output.Shape.ToArray());
        var actual = output.ToArray();
        for (int i = 0; i < ExpectedOutput.Length; i++) Assert.Equal(ExpectedOutput[i], actual[i * 331], 9);
    }

    [Fact]
    public void Transform_MatchesSpotifysConstantQTransform()
    {
        var frontEnd = new BasicPitchFrontEnd(22050, 256, 27.5, 36, 309);

        var transform = frontEnd.Transform(AiDotNetEngine.Current, new Tensor<double>(Recording(), new[] { 1, 43844 }));

        Assert.Equal(new[] { 1, 172, 309 }, transform.Shape.ToArray());
        var actual = transform.ToArray();
        for (int i = 0; i < ExpectedTransform.Length; i++) Assert.Equal(ExpectedTransform[i], actual[i * 4001], 8);
    }

    [Fact]
    public void LowSampleRates_AddNoFrames()
    {
        // At 16 kHz a two-second window is less than the lowest octave needs.
        var frontEnd = new BasicPitchFrontEnd(16000, 256, 27.5, 36, 294);
        int samples = 32000 - 256;
        Assert.True(samples < frontEnd.MinimumSamples);
        var audio = new Tensor<double>(new[] { 1, frontEnd.MinimumSamples });
        for (int i = 0; i < samples; i++) audio[0, i] = 0.4 * Math.Sin(2 * Math.PI * 220 * i / 16000.0);

        var transform = frontEnd.Transform(AiDotNetEngine.Current, audio, samples);

        Assert.Equal(new[] { 1, 1 + (samples / 256), 294 }, transform.Shape.ToArray());
        Assert.Equal(0, transform.ToArray().Min(), 12);
        Assert.Equal(1, transform.ToArray().Max(), 12);
    }

    [Fact]
    public void Notes_MatchSpotifysDecoder()
    {
        const int Frames = 90;
        var notes = new double[Frames * 88];
        var onsets = new double[Frames * 88];
        for (int t = 0; t < Frames; t++)
        {
            for (int n = 0; n < 88; n++)
            {
                notes[(t * 88) + n] = 0.03 + (0.02 * Math.Sin((0.9 * t) + (1.7 * n)));
                onsets[(t * 88) + n] = 0.05 + (0.03 * Math.Sin((1.3 * t) + (0.7 * n)));
            }
        }

        // Start, end, row, activation and onset: a repeated note, a chord, one too short, one with no onset, the top note.
        foreach (var (start, end, n, level, onset) in new[]
        {
            (5, 40, 39, 0.7, 0.9), (40, 70, 39, 0.6, 0.8), (10, 55, 43, 0.5, 0.7), (20, 28, 50, 0.8, 0.9),
            (30, 75, 60, 0.55, 0.0), (12, 50, 87, 0.6, 0.8), (15, 60, 2, 0.45, 0.6),
        })
        {
            for (int t = start; t < end; t++) notes[(t * 88) + n] = level + (0.05 * Math.Sin(t));
            if (onset > 0) onsets[(start * 88) + n] = onset;
        }

        using var model = Model();
        var found = model.ExtractNotes(new Tensor<double>(notes, new[] { Frames, 88 }), new Tensor<double>(onsets, new[] { Frames, 88 }), 0.3, 0.5);

        Assert.Equal(ExpectedNotes.Length, found.Count);
        for (int i = 0; i < found.Count; i++)
        {
            Assert.Equal(ExpectedNotes[i].Midi, found[i].MidiNote);
            Assert.Equal(ExpectedNotes[i].Start * 256 / 22050.0, found[i].StartTime, 9);
            Assert.Equal(ExpectedNotes[i].End * 256 / 22050.0, found[i].EndTime, 9);
            Assert.Equal(ExpectedNotes[i].Amplitude, found[i].Confidence, 9);
        }

        // A frequency limit removes the notes outside it, and keeps the one on it.
        using var limited = Model(o => o.MaxFrequencyHz = 440.0 * Math.Pow(2, -5 / 12.0));
        Assert.Equal(new[] { 23, 60, 60, 64 }, limited.ExtractNotes(new Tensor<double>(notes, new[] { Frames, 88 }),
            new Tensor<double>(onsets, new[] { Frames, 88 }), 0.3, 0.5).Select(n => n.MidiNote).OrderBy(m => m));
    }

    [Fact]
    public void Loss_MatchesSpotifysLosses()
    {
        var predicted = Enumerable.Range(0, 3 * 440).Select(i => 1 / (1 + Math.Exp(-2 * Math.Sin(0.7 * i)))).ToArray();
        var target = Enumerable.Range(0, 3 * 440).Select(i => i * 7 % 11 == 0 ? 1.0 : 0.0).ToArray();

        Assert.Equal(ExpectedLoss, new BasicPitchLoss<double>(88, 264).CalculateLoss(new Vector<double>(predicted), new Vector<double>(target)), 9);
    }

    [Fact]
    public void Network_HasThePapersWeightCount()
    {
        using var model = Model();
        model.Predict(Features(1, 6));

        // 16,782 trained weights, plus the running mean and variance of 1 + 8 + 32 normalized channels.
        Assert.Equal(16782 + (2 * 41), model.GetParameters().Length);
    }

    [Fact]
    public void Training_ChangesEveryLayerAndKeepsKernelsAtUnitNorm()
    {
        using var model = Model();
        var input = Features(1, 6);
        var target = new Tensor<double>(Enumerable.Range(0, 6 * 440).Select(i => i % 13 == 0 ? 1.0 : 0.0).ToArray(), new[] { 1, 6, 440 });
        model.Train(input, target);
        var network = Network(model);
        var before = network.Convolutions.Select(c => c.GetParameters().ToArray()).ToArray();

        model.Train(input, target);

        for (int i = 0; i < before.Length; i++)
        {
            var layer = network.Convolutions[i];
            Assert.True(before[i].Zip(layer.GetParameters().ToArray(), (a, b) => Math.Abs(a - b)).Max() > 1e-6, $"Convolution {i} did not train.");
            int filters = layer.Kernel.Shape[0], size = layer.Kernel.Length / filters;
            var kernel = layer.Kernel.ToArray();
            for (int f = 0; f < filters; f++)
                Assert.Equal(1.0, Math.Sqrt(kernel.Skip(f * size).Take(size).Sum(v => v * v)), 5);
        }
    }

    [Theory]
    [InlineData(1e-3)]
    [InlineData(1e-2)]
    public void Training_StepsAtTheLearningRateInTheOptions(double learningRate)
    {
        using var model = Model(o => o.LearningRate = learningRate);
        model.Predict(Features(1, 6));

        model.Train(Features(1, 6), new Tensor<double>(new[] { 1, 6, 440 }));

        // Adam's first step moves every weight by the learning rate; the biases start at zero and are not renormalized.
        var bias = Network(model).Convolutions[1].GetParameters().ToArray().Last();
        Assert.Equal(learningRate, Math.Abs(bias), learningRate * 0.01);
    }

    [Fact]
    public void Recording_GivesOneRowPerFrameWhateverItsLength()
    {
        using var model = Model();
        var tone = Enumerable.Range(0, 66150).Select(i => 0.4 * Math.Sin(2 * Math.PI * 220 * i / 22050.0)).ToArray();

        // Three seconds are 66,150 / 36,164 windows of 142 frames.
        Assert.Equal(new[] { 259, 88 }, model.GetFrameActivations(new Tensor<double>(tone, new[] { tone.Length })).Shape.ToArray());
        Assert.Equal(new[] { 19, 88 }, model.GetOnsetActivations(new Tensor<double>(tone.Take(5000).ToArray(), new[] { 5000 })).Shape.ToArray());
    }

    [Fact]
    public void LinkedSizes_ChangeTogether()
    {
        // Two contour bins per note, then fewer notes.
        foreach (var (notes, perOctave) in new[] { (88, 24), (60, 36) })
        {
            int contourBins = notes * perOctave / 12;
            using var model = Model(o => { o.NumMidiNotes = notes; o.BinsPerOctave = perOctave; o.NumHarmonicBins = contourBins; });

            Assert.Equal(new[] { 1, 6, (2 * notes) + contourBins }, model.Predict(Features(1, 6)).Shape.ToArray());
            Assert.Equal(new[] { 19, notes }, model.GetFrameActivations(new Tensor<double>(Recording().Take(5000).ToArray(), new[] { 5000 })).Shape.ToArray());
        }
    }

    [Fact]
    public void AudioAndNoteOptions_ChangeTheNotes()
    {
        // One 20-frame note at row 39 (middle C) with an onset, among silence.
        const int Frames = 60;
        var notes = new double[Frames * 88];
        var onsets = new double[Frames * 88];
        for (int t = 10; t < 30; t++) notes[(t * 88) + 39] = 0.6;
        onsets[(10 * 88) + 39] = 0.8;
        IReadOnlyList<AiDotNet.Interfaces.TranscribedNote<double>> Extract(Action<BasicPitchOptions>? configure = null)
        {
            using var model = Model(configure);
            return model.ExtractNotes(new Tensor<double>(notes, new[] { Frames, 88 }), new Tensor<double>(onsets, new[] { Frames, 88 }));
        }

        var note = Assert.Single(Extract());
        Assert.Equal(60, note.MidiNote);
        Assert.Equal(10 * 256 / 22050.0, note.StartTime, 9);
        Assert.Equal(30 * 256 / 22050.0, note.EndTime, 9);
        Assert.Equal(48, Assert.Single(Extract(o => { o.MidiOffset = 9; o.MinFrequencyHz = 1; })).MidiNote);
        Assert.Equal(10 * 512 / 22050.0, Assert.Single(Extract(o => o.HopLength = 512)).StartTime, 9);
        Assert.Equal(10 * 256 / 44100.0, Assert.Single(Extract(o => { o.SampleRate = 44100; o.MinNoteDurationSec = 0.05; })).StartTime, 9);
        Assert.Empty(Extract(o => o.MinNoteDurationSec = 0.3));
        Assert.Empty(Extract(o => o.MinFrequencyHz = 300));
        Assert.Empty(Extract(o => o.MaxFrequencyHz = 200));

        // Transcribe takes its thresholds from the options, and the transform its hop.
        var audio = new Tensor<double>(Recording(), new[] { 43844 });
        int Count(double noteThreshold, double onsetThreshold)
        {
            using var model = Model(o => { o.NoteThreshold = noteThreshold; o.OnsetThreshold = onsetThreshold; });
            model.Predict(Features(1, 6));
            var network = Network(model);
            foreach (var convolution in network.Convolutions)
                convolution.SetParameters(new Vector<double>(Weight("fixed/kernel", convolution.GetParameters().Length).Select(w => 4 * w).ToArray()));
            return model.Transcribe(audio).Count;
        }

        Assert.True(Count(0.0, 0.0) > 0);
        Assert.Equal(0, Count(1.0, 0.0));
        Assert.True(Count(0.0, 1.0) < Count(0.0, 0.0));
        using var coarse = Model(o => o.HopLength = 512);
        Assert.Equal(1 + ((44100 - 512) / 512) - 30, coarse.GetFrameActivations(new Tensor<double>(Recording().Take(28228).ToArray(), new[] { 28228 })).Shape[0]);
    }

    [Fact]
    public void SizesThatDoNotFitTogether_AreRejected()
    {
        Assert.Throws<ArgumentException>(() => Model(o => o.NumHarmonicBins = 265));
        Assert.Throws<ArgumentException>(() => Model(o => o.BinsPerOctave = 24));
        using var model = Model(o => o.HopLength = 200);
        Assert.Throws<ArgumentException>(() => model.GetFrameActivations(new Tensor<double>(new[] { 50000 })));
    }

    [Fact]
    public void NoteTimes_FollowTheJoinedWindows()
    {
        // 16 kHz: every window keeps 95 of its 125 frames and starts 24,064 samples after the one before.
        const int Rows = 9600;
        var notes = new double[Rows * 88];
        var onsets = new double[Rows * 88];
        for (int t = 9500; t < 9530; t++) notes[(t * 88) + 39] = 0.6;
        onsets[(9500 * 88) + 39] = 0.8;
        using var model = Model(o => o.SampleRate = 16000);
        var note = Assert.Single(model.ExtractNotes(new Tensor<double>(notes, new[] { Rows, 88 }), new Tensor<double>(onsets, new[] { Rows, 88 })));
        Assert.Equal(150.4, note.StartTime, 9);
    }
}

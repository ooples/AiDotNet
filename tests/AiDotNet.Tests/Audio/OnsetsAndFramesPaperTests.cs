using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Audio.MusicAnalysis;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// Onsets and Frames (Hawthorne et al. 2018) against the Magenta 0.3.6 code the paper's checkpoint was trained with:
/// <c>model.py</c>, <c>data.py</c>, <c>tf_utils.py</c> and <c>infer_util.py</c>.
/// </summary>
public class OnsetsAndFramesPaperTests
{
    // A torch (float64) copy of model.py, which gives the paper's checkpoint sensible piano rolls. 32 acoustic units and 16
    // LSTM units; every weight set to Weight(name, i); every 151st output.
    private static readonly double[] ExpectedOutput =
    {
        0.452635593400239, 0.5197006928066692, 0.5676925903510261, 0.5708132027811776,
        0.6496684478677573, 0.5279875742354769, 0.5399272848189033, 0.4871366281718461,
        0.5146951178933702, 0.507433923850937, 0.49447567582718216, 0.39746536285534195,
        0.43346259208609544, 0.5967988768916505, 0.45401298982184607, 0.4196987235986263,
        0.31005942855739993,
    };

    // librosa.power_to_db(librosa.feature.melspectrogram(...)) of Recording(); every 457th value.
    private static readonly double[] ExpectedSpectrogram =
    {
        10.722063737022136, -21.681399880778972, -22.92007746757077, -24.062759614433475,
        -22.08995085504979, -25.17493748248409, -22.30939229360964, -20.337113587697733,
        -22.667817545061318, -22.664425610915814, -21.637085744795268, -21.555760050392088,
        -26.595579699358435, -21.493474561971183, -26.06770460750614, -22.869845202740628,
        -21.457845536305086,
    };

    // Equations 1 to 4 with tf_utils.log_loss.
    private const double ExpectedLoss = 1.8476987181896405;

    internal static double[] Weight(string name, int count)
    {
        long h = 0;
        foreach (char ch in name) h = ((h * 131) + ch) % 2147483647;
        double phase = (h % 10007) * 0.001;
        return Enumerable.Range(0, count).Select(k =>
        {
            double v = Math.Sin(phase + (0.7548776662466927 * k) + (0.0137 * k * (k % 97)));
            return name.EndsWith("gamma", StringComparison.Ordinal) ? 1 + (0.2 * v)
                : name.EndsWith("mean", StringComparison.Ordinal) ? 0.1 * v
                : name.EndsWith("variance", StringComparison.Ordinal) ? 0.75 + (0.25 * v)
                : 0.3 * v;
        }).ToArray();
    }

    private static OnsetsAndFrames<double> Model(Action<OnsetsAndFramesOptions>? configure = null)
    {
        var options = new OnsetsAndFramesOptions { AcousticModelDim = 32, LstmHiddenSize = 16 };
        configure?.Invoke(options);
        return new OnsetsAndFrames<double>(
            new NeuralNetworkArchitecture<double>(inputFeatures: options.NumMels, outputSize: 2 * options.NumMidiNotes), options);
    }

    private static OnsetsAndFramesNetworkLayer<double> Network(OnsetsAndFrames<double> model)
        => Assert.IsType<OnsetsAndFramesNetworkLayer<double>>(Assert.Single(model.Layers));

    private static Tensor<double> Features(int batch, int frames)
        => new(Enumerable.Range(0, batch * frames * 229).Select(i => (-20 + (15 * Math.Sin((0.37 * i) + (0.0021 * (i % 229) * (i % 229))))) / 20).ToArray(),
            new[] { batch, frames, 229 });

    private static Tensor<double> Recording(int samples = 16000) => new(Enumerable.Range(0, samples).Select(i =>
    {
        double t = i / 16000.0;
        return (0.4 * Math.Sin(2 * Math.PI * 220 * t) * Math.Exp(-3 * t))
            + (t > 0.4 ? 0.3 * Math.Sin(2 * Math.PI * 659.2551138257398 * t) : 0) + (0.01 * Math.Sin((double)i * i * 0.01));
    }).ToArray(), new[] { samples });

    /// <summary>Loads weights named and laid out as in Magenta's checkpoint, but with convolution kernels as [out, in, 3, 3].</summary>
    internal static void Load(OnsetsAndFramesNetworkLayer<double> network, Func<string, int, double[]> weight, int acousticUnits, int lstmUnits, int notes = 88)
    {
        void Set(LayerBase<double> layer, params double[][] parts) => layer.SetParameters(new Vector<double>(parts.SelectMany(p => p).ToArray()));
        void Dense(DenseLayer<double> layer, string name, int input, int output)
            => Set(layer, weight(name + "/weights", input * output), weight(name + "/biases", output));
        void Stack(OnsetsAndFramesConvStackLayer<double> stack, string name)
        {
            int a = acousticUnits / 16, b = acousticUnits / 8;
            Set(stack.First, weight(name + "/conv1/weights", a * 9), weight(name + "/conv1/biases", a));
            Set(stack.Second, weight(name + "/conv2/weights", a * a * 9));
            Set(stack.Norm, new[] { "gamma", "beta", "moving_mean", "moving_variance" }.Select(p => weight(name + "/conv2/BatchNorm/" + p, a)).ToArray());
            Set(stack.Third, weight(name + "/conv3/weights", a * b * 9), weight(name + "/conv3/biases", b));
            Dense(stack.Dense, name + "/fc5", 57 * b, acousticUnits);
        }

        // TensorFlow keeps one [input + units, 4 x units] kernel with the gates input, candidate, forget, output, and adds 1 to
        // the forget gate as it runs; LSTMLayer keeps [units, input] and [units, units] per gate, forget gate first.
        void Lstm(LSTMLayer<double> layer, string name, int input)
        {
            int u = lstmUnits / 2, width = 4 * u;
            var kernel = weight(name + "/lstm_cell/kernel", (input + u) * width);
            var bias = weight(name + "/lstm_cell/bias", width);
            var gates = new[] { 2, 0, 1, 3 };
            double[] Block(int gate, int from, int count)
                => Enumerable.Range(0, u).SelectMany(h => Enumerable.Range(from, count).Select(i => kernel[(i * width) + (gate * u) + h])).ToArray();
            Set(layer, gates.Select(g => Block(g, 0, input)).Concat(gates.Select(g => Block(g, input, u)))
                .Concat(gates.Select(g => bias.Skip(g * u).Take(u).Select(b => g == 2 ? b + 1 : b).ToArray())).ToArray());
        }

        void Pair(OnsetsAndFramesBiLstmLayer<double> pair, string name, int input)
        {
            Lstm(pair.Ahead, name + "/bidirectional_rnn/fw", input);
            Lstm(pair.Behind, name + "/bidirectional_rnn/bw", input);
        }

        Stack(network.OnsetStack, "onsets");
        Pair(Assert.Single(network.OnsetLstms), "onsets", acousticUnits);
        Dense(network.OnsetOutput, "onsets/onset_probs", lstmUnits, notes);
        Stack(network.FrameStack, "frame");
        Dense(network.ActivationOutput, "frame/activation_probs", acousticUnits, notes);
        Pair(Assert.Single(network.FrameLstms), "frame", 2 * notes);
        Dense(network.FrameOutput, "frame/frame_probs", lstmUnits, notes);
    }

    [Fact]
    public void Network_MatchesMagentasNetwork()
    {
        using var model = Model();
        model.Predict(Features(1, 7));
        Load(Network(model), Weight, 32, 16);

        var output = model.Predict(Features(2, 7));

        Assert.Equal(new[] { 2, 7, 176 }, output.Shape.ToArray());
        var actual = output.ToArray();
        for (int i = 0; i < ExpectedOutput.Length; i++) Assert.Equal(ExpectedOutput[i], actual[i * 151], 9);
    }

    [Fact]
    public void Network_HasTheCheckpointsWeightCount()
    {
        using var model = Model(o => { o.AcousticModelDim = 512; o.LstmHiddenSize = 256; });
        model.Predict(Features(1, 2));

        // model.ckpt-50002 holds 4,851,784 trained weights. Ours adds a gain per normalized channel, which the published
        // batch normalization leaves out, and counts the running means and variances: 32 channels in each acoustic model.
        Assert.Equal(4851784 + (3 * 2 * 32), model.GetParameters().Length);
    }

    [Fact]
    public void Spectrogram_MatchesLibrosa()
    {
        var frontEnd = new AiDotNet.Audio.Features.SlaneyLogMelFrontEnd<double>(16000, 2048, 512, 229, 30, 8000);
        var expected = frontEnd.LogMel(AiDotNetEngine.Current, new Tensor<double>(Recording().ToArray(), new[] { 1, 16000 }));

        Assert.Equal(new[] { 1, 32, 229 }, expected.Shape.ToArray());
        var actual = expected.ToArray();
        for (int i = 0; i < ExpectedSpectrogram.Length; i++) Assert.InRange(actual[i * 457] - ExpectedSpectrogram[i], -1e-6, 1e-6);
    }

    [Fact]
    public void Loss_WeighsTheStartOfEachNote()
    {
        const int Frames = 20;
        var target = new double[2 * Frames * 176];
        // Recording, start, end of the onset, end, note: a repeated note, one from the first frame, the top note, a long one.
        foreach (var (b, start, onsetEnd, end, n) in new[] { (0, 2, 4, 15, 10), (0, 15, 17, 20, 10), (0, 0, 1, 9, 40), (1, 5, 7, 8, 87), (1, 3, 3, 12, 20) })
        {
            for (int t = start; t < onsetEnd; t++) target[(((b * Frames) + t) * 176) + n] = 1;
            for (int t = start; t < end; t++) target[(((b * Frames) + t) * 176) + 88 + n] = 1;
        }

        var shape = new[] { 2, Frames, 176 };
        var predicted = Enumerable.Range(0, target.Length).Select(i => 1 / (1 + Math.Exp(-2 * Math.Sin(0.7 * i)))).ToArray();

        var loss = new OnsetsAndFramesLoss<double>(88).ComputeTapeLoss(new Tensor<double>(predicted, shape), new Tensor<double>(target, shape));

        Assert.Equal(ExpectedLoss, loss.ToArray()[0], 9);
    }

    [Fact]
    public void Notes_MatchMagentasDecoder()
    {
        const int Frames = 60;
        var frames = new double[Frames * 88];
        var onsets = new double[Frames * 88];
        for (int t = 0; t < Frames; t++)
        {
            for (int n = 0; n < 88; n++)
            {
                frames[(t * 88) + n] = 0.3 + (0.35 * Math.Sin((0.31 * t) + (1.7 * n)));
                onsets[(t * 88) + n] = 0.2 + (0.4 * Math.Sin((0.53 * t) + (2.3 * n)));
            }
        }

        using var model = Model(o => o.MinNoteDurationSec = 0.1);
        var found = model.ExtractNotes(new Tensor<double>(frames, new[] { Frames, 88 }), new Tensor<double>(onsets, new[] { Frames, 88 }))
            .Select(n => (Start: (int)Math.Round(n.StartTime * 31.25), End: (int)Math.Round(n.EndTime * 31.25), n.MidiNote)).ToArray();

        // infer_util.pianoroll_to_note_sequence, run unchanged on the same values: the first notes, and a sum over all of them.
        Assert.Equal(123, found.Length);
        Assert.Equal(new[] { (1, 10, 43), (1, 10, 54), (1, 11, 65), (1, 8, 84), (1, 8, 95), (1, 9, 106), (2, 9, 21), (2, 9, 32) }, found.Take(8));
        Assert.Equal(174173, found.Sum(n => (n.Start * 7) + (n.End * 11) + (n.MidiNote * 13)));
    }

    [Fact]
    public void Training_ChangesEveryLayerAndLowersTheLoss()
    {
        using var model = Model(o => { o.DropoutRate = 0; o.LearningRate = 3e-3; });
        var input = Features(1, 8);
        var target = new Tensor<double>(Enumerable.Range(0, 8 * 176).Select(i => i % 176 % 13 == 0 ? 1.0 : 0.0).ToArray(), new[] { 1, 8, 176 });
        model.Predict(input);
        var network = Network(model);
        var layers = new LayerBase<double>[]
        {
            network.OnsetStack.First, network.OnsetStack.Second, network.OnsetStack.Norm, network.OnsetStack.Third, network.OnsetStack.Dense,
            network.OnsetLstms[0].Ahead, network.OnsetLstms[0].Behind, network.OnsetOutput,
            network.FrameStack.First, network.FrameStack.Second, network.FrameStack.Norm, network.FrameStack.Third, network.FrameStack.Dense,
            network.ActivationOutput, network.FrameLstms[0].Ahead, network.FrameLstms[0].Behind, network.FrameOutput,
        };
        var before = layers.Select(l => l.GetParameters().ToArray()).ToArray();
        var loss = new OnsetsAndFramesLoss<double>(88);
        double Loss() => loss.ComputeTapeLoss(model.Predict(input), target).ToArray()[0];
        double first = Loss();

        for (int step = 0; step < 25; step++) model.Train(input, target);

        for (int i = 0; i < layers.Length; i++)
            Assert.True(before[i].Zip(layers[i].GetParameters().ToArray(), (a, b) => Math.Abs(a - b)).Max() > 1e-5, $"Layer {i} did not train.");
        Assert.True(Loss() < 0.8 * first, $"The loss went from {first} to {Loss()}.");
    }

    [Theory]
    [InlineData(6e-4)]
    [InlineData(6e-3)]
    public void Training_StepsAtTheLearningRateInTheOptions(double learningRate)
    {
        using var model = Model(o => o.LearningRate = learningRate);
        model.Predict(Features(1, 7));

        model.Train(Features(1, 7), new Tensor<double>(new[] { 1, 7, 176 }));

        // Adam's first step moves every weight by the learning rate, and the output biases start at zero.
        Assert.Equal(learningRate, Math.Abs(Network(model).FrameOutput.GetParameters().ToArray().Last()), learningRate * 0.01);
    }

    [Fact]
    public void Sizes_FollowTheOptions()
    {
        using var model = Model(o => { o.NumMels = 40; o.NumMidiNotes = 24; o.NumLstmLayers = 2; });
        Assert.Equal(new[] { 1 + (16000 / 512), 24 }, model.GetOnsetActivations(Recording()).Shape.ToArray());
        Assert.Equal(new[] { 2, 24 }, model.GetFrameActivations(Recording(600)).Shape.ToArray());
        Assert.Equal(2, Network(model).OnsetLstms.Count);
        Assert.Throws<ArgumentException>(() => Model(o => o.LstmHiddenSize = 15));
        Assert.Throws<ArgumentException>(() => model.GetFrameActivations(new Tensor<double>(new[] { 2, 16000 })));
    }

    [Fact]
    public void AudioAndNoteOptions_ChangeTheNotes()
    {
        // One 20-frame note at row 39 (middle C), struck twice, and a frame-only note that no onset supports.
        const int Frames = 60;
        var frames = new double[Frames * 88];
        var onsets = new double[Frames * 88];
        for (int t = 10; t < 30; t++) frames[(t * 88) + 39] = frames[(t * 88) + 50] = 0.6;
        onsets[(10 * 88) + 39] = onsets[(25 * 88) + 39] = 0.8;
        List<AiDotNet.Interfaces.TranscribedNote<double>> Extract(Action<OnsetsAndFramesOptions>? configure = null)
        {
            using var model = Model(configure);
            return model.ExtractNotes(new Tensor<double>(frames, new[] { Frames, 88 }), new Tensor<double>(onsets, new[] { Frames, 88 })).ToList();
        }

        var notes = Extract();
        Assert.Equal(new[] { (60, 0.32, 0.8), (60, 0.8, 0.96) }, notes.Select(n => (n.MidiNote, Math.Round(n.StartTime, 9), Math.Round(n.EndTime, 9))));
        Assert.Equal(0.7, notes[0].Confidence, 9);
        Assert.Equal(48, Extract(o => o.MidiOffset = 9)[0].MidiNote);
        Assert.Equal(0.64, Extract(o => o.HopLength = 1024)[0].StartTime, 9);
        Assert.Equal(0.16, Extract(o => o.SampleRate = 32000)[0].StartTime, 9);
        Assert.Single(Extract(o => o.MinNoteDurationSec = 0.2));

        // Transcribe takes its thresholds from the options.
        int Count(double frameThreshold, double onsetThreshold)
        {
            using var model = Model(o => { o.FrameThreshold = frameThreshold; o.OnsetThreshold = onsetThreshold; });
            model.Predict(Features(1, 7));
            Load(Network(model), (name, count) => Weight(name, count).Select(w => w / 20).ToArray(), 32, 16);
            return model.Transcribe(Recording()).Count;
        }

        Assert.Equal(88, Count(0.0, 0.0));
        Assert.Equal(0, Count(0.0, 1.0));

        // Each audio setting changes the spectrogram, so the probabilities.
        double[] Onsets(Action<OnsetsAndFramesOptions>? configure = null)
        {
            using var model = Model(configure);
            model.Predict(Features(1, 7));
            Load(Network(model), Weight, 32, 16);
            return model.GetOnsetActivations(Recording()).ToArray().Take(88).ToArray();
        }

        var published = Onsets();
        foreach (var change in new Action<OnsetsAndFramesOptions>[]
        {
            o => o.SampleRate = 22050, o => o.FftSize = 1024, o => o.HopLength = 256, o => o.FMin = 60, o => o.FMax = 4000,
        })
            Assert.True(published.Zip(Onsets(change), (a, b) => Math.Abs(a - b)).Max() > 1e-6);
    }
}

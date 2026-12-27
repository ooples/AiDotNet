using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Audio.Classification;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// FDY-SED (Nam et al. 2022). The expected values come from the authors' code, github.com/frednam93/FDY-SED, in torch (float64) with 16 mel
/// bands, 3 events and every parameter set to a formula of its name.
/// </summary>
public class FDYSEDPaperTests
{
    // Every 4th value of [2, 5, 3].
    private static readonly double[] Inference =
    {
        0.5822386263931788, 0.2216248810669735, 0.2551214796786082, 0.5977174184057868, 0.19713326409578816, 0.2547573358287369,
        0.5999126080571127, 0.3434578178567351,
    };

    private static readonly double[] Training =
    {
        0.6056914870485084, 0.19659101049755492, 0.2619809134199256, 0.5668396394586555, 0.17694983709471354, 0.22557204862980815,
        0.5784767764072899, 0.3026842186786013,
    };

    private static readonly double[] ClipProbabilities =
    {
        0.5933626231977818, 0.2536455201825435, 0.26791010367390816, 0.5946166341232263, 0.2552557036286754, 0.268610243022192,
    };

    private static readonly string[] Events = { "bell", "dog", "speech" };

    internal static FDYSED<double> Create(params (string Option, object Value)[] changes)
    {
        var options = BandSplitRNNReference.Changed(new FDYSEDOptions
        {
            NumMels = 16, CNNChannels = new[] { 8, 12, 16, 20 }, NumFrequencyGroups = 3, RNNHiddenSize = 6, DropoutRate = 0, CustomLabels = Events,
            SampleRate = 1000, FMax = 500, FftSize = 64, HopLength = 16, DetectionWindowSize = 1,
        }, changes);
        return new(new NeuralNetworkArchitecture<double>(inputFeatures: options.NumMels, outputSize: 3), options);
    }

    private static FrequencyDynamicNetworkLayer<double> Network(FDYSED<double> model) => Assert.IsType<FrequencyDynamicNetworkLayer<double>>(Assert.Single(model.Layers));

    private static Tensor<double> Clips(int batch = 2)
    {
        var x = new Tensor<double>(new[] { batch, 20, 16 });
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < 20; t++)
                for (int k = 0; k < 16; k++)
                    x[b, t, k] = 0.5 + (0.5 * Math.Sin((0.3 * t * (b + 1)) + (0.21 * k)) * Math.Cos(0.11 * k * t));
        return x;
    }

    private static Tensor<double> FrameLabels(int batch = 2)
    {
        var y = new Tensor<double>(new[] { batch, 5, 3 });
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < 5; t++)
                for (int c = 0; c < 3; c++)
                    y[b, t, c] = (t + (2 * c) + (3 * b)) % 5 < 2 ? 1 : 0;
        return y;
    }

    private static double[] Weight(string name, int count)
    {
        bool gain = name.EndsWith("running_var") || (name.EndsWith(".weight") && (name.Contains("batchnorm") || name.Contains(".bn.")));
        var values = BandSplitRNNReference.Weight(name, count, gain);
        return gain ? values : values.Select(v => v * (0.5 / 0.12)).ToArray();
    }

    /// <summary>Sets every weight of a network that has already run once. <paramref name="of"/> gives a torch tensor by name and size.</summary>
    internal static void Load(FrequencyDynamicNetworkLayer<double> network, Func<string, int, double[]> of)
    {
        void Set(Tensor<double> to, string name)
        {
            of(name, to.Length).AsSpan().CopyTo(to.AsWritableSpan());
            AiDotNetEngine.Current.InvalidatePersistentTensor(to);
        }

        void SetAll(IReadOnlyList<Tensor<double>> to, params string[] names)
        {
            Assert.Equal(to.Count, names.Length);
            for (int i = 0; i < names.Length; i++) Set(to[i], names[i]);
        }

        for (int i = 0; i < network.Blocks.Count; i++)
        {
            var block = network.Blocks[i];
            string conv = $"cnn.cnn.conv{i}.", gate = $"cnn.cnn.cg{i}.linear.";
            if (block.Dynamic)
                SetAll(block.Weights, conv + "weight", conv + "attention.conv1d1.weight", conv + "attention.conv1d2.weight", conv + "attention.conv1d2.bias", gate + "weight", gate + "bias");
            else
                SetAll(block.Weights, conv + "weight", conv + "bias", gate + "weight", gate + "bias");
            for (int n = 0; n < block.Norms.Count; n++)
            {
                string norm = n == 0 ? $"cnn.cnn.batchnorm{i}." : conv + "attention.bn.";
                Set(block.Norms[n].GetTrainableParameters()[0], norm + "weight");
                Set(block.Norms[n].GetTrainableParameters()[1], norm + "bias");
                Set(block.Norms[n].GetRunningMean(), norm + "running_mean");
                Set(block.Norms[n].GetRunningVariance(), norm + "running_var");
            }
        }

        for (int l = 0; l < network.Gru.Count; l++)
            SetAll(network.Gru[l].Weights, new[] { "", "_reverse" }.SelectMany(way => new[] { "weight_ih", "weight_hh", "bias_ih", "bias_hh" }.Select(kind => $"rnn.rnn.{kind}_l{l}{way}")).ToArray());
        for (int h = 0; h < 2; h++)
        {
            // [in, out] here and [out, in] in torch.
            string name = h == 0 ? "dense" : "dense_softmax";
            var kernel = network.Heads[h].GetTrainableParameters()[0];
            int inputs = kernel.Shape[0], outputs = kernel.Shape[1];
            var w = of(name + ".weight", inputs * outputs);
            network.Heads[h].SetParameters(new Vector<double>(Enumerable.Range(0, w.Length).Select(k => w[((k % outputs) * inputs) + (k / outputs)])
                .Concat(of(name + ".bias", outputs)).ToArray()));
        }
    }

    private static T[][] Snapshot<T>(FrequencyDynamicNetworkLayer<T> network)
        => network.Blocks.SelectMany(b => b.Weights.Concat(b.Norms.SelectMany(n => n.GetTrainableParameters())))
            .Concat(network.Gru.SelectMany(g => g.Weights)).Concat(network.Heads.SelectMany(h => h.GetTrainableParameters())).Select(t => t.ToArray()).ToArray();

    [Fact]
    public void Probabilities_MatchTheReference()
    {
        using var model = Create();
        model.Predict(Clips());   // sizes the lazy layers
        Load(Network(model), Weight);

        var frames = model.Predict(Clips());
        Network(model).SetTrainingMode(false);
        var clip = FrequencyDynamicNetworkLayer<double>.Clip(Network(model).Forward(Clips().Reshape(2, 1, 20, 16)));

        Assert.Equal(new[] { 2, 5, 3 }, frames.Shape.ToArray());
        for (int k = 0; k < Inference.Length; k++) Assert.InRange(frames.ToArray()[k * 4] - Inference[k], -1e-8, 1e-8);
        for (int k = 0; k < ClipProbabilities.Length; k++)
        {
            Assert.InRange(clip.Present.ToArray()[k] - ClipProbabilities[k], -1e-8, 1e-8);
            Assert.Equal(1, clip.Present.ToArray()[k] + clip.Absent.ToArray()[k], 12);
        }
    }

    [Fact]
    public void Training_MatchesTheReference()
    {
        using var model = Create();
        model.Predict(Clips());
        var network = Network(model);
        Load(network, Weight);
        network.SetTrainingMode(true);
        var expected = new (Tensor<double> Weight, double Norm)[]
        {
            (network.Blocks[1].Weights[0], 0.10726637934927952), (network.Blocks[2].Weights[1], 0.0009289665669864283), (network.Blocks[0].Weights[2], 0.06707155610583974),
            (network.Gru[0].Weights[5], 0.01763360473944772), (network.Heads[1].GetTrainableParameters()[0], 0.01213309139507405),
        };

        using var tape = new GradientTape<double>();
        var output = network.Forward(Clips().Reshape(2, 1, 20, 16));
        var loss = new FDYSEDLoss<double>().ComputeTapeLoss(output, FrameLabels());
        var gradients = tape.ComputeGradients(loss, sources: expected.Select(e => e.Weight).ToArray());

        var frames = AiDotNetEngine.Current.Sigmoid(FrequencyDynamicNetworkLayer<double>.Frames(output)).ToArray();
        for (int k = 0; k < Training.Length; k++) Assert.InRange(frames[k * 4] - Training[k], -1e-8, 1e-8);
        Assert.Equal(1.2836148445163178, loss.ToArray()[0], 8);
        Assert.All(expected, e => Assert.InRange((Math.Sqrt(gradients[e.Weight].ToArray().Sum(g => g * g)) / e.Norm) - 1, -1e-6, 1e-6));
        Assert.Equal(0.3121333990197919, network.Blocks[1].Norms[0].GetRunningVariance().ToArray()[0], 7);
        Assert.Equal(0.759417251516689, network.Blocks[1].Norms[1].GetRunningVariance().ToArray()[0], 7);

        // Labels for whole clips only train the clips' probabilities.
        var clips = AiDotNetEngine.Current.ReduceMax(FrameLabels(), new[] { 1 }, keepDims: false);
        Assert.Equal(0.5591257066655724, new FDYSEDLoss<double>().ComputeTapeLoss(output, clips).ToArray()[0], 8);
    }

    [Fact]
    public void DefaultNetwork_HasTheReleasedSize()
    {
        var o = new FDYSEDOptions { CustomLabels = Enumerable.Range(0, 10).Select(i => $"event {i}").ToArray() };
        Assert.Equal((2048, 256, 128, 4, 31.0, 2, 256, 2, 0.5), (o.FftSize, o.HopLength, o.NumMels, o.NumFrequencyGroups, o.AttentionTemperature,
            o.NumTimePoolings, o.RNNHiddenSize, o.NumRNNLayers, o.DropoutRate));
        Assert.Equal(new[] { 32, 64, 128, 256, 256, 256, 256 }, o.CNNChannels);
        using var model = new FDYSED<float>(new NeuralNetworkArchitecture<float>(inputFeatures: 128, outputSize: 10), o);
        Assert.Equal(new[] { 1, 1, 10 }, model.Predict(new Tensor<float>(new[] { 1, 4, 128 })).Shape.ToArray());
        Assert.Equal(11061468, Snapshot(Assert.IsType<FrequencyDynamicNetworkLayer<float>>(Assert.Single(model.Layers))).Sum(t => (long)t.Length));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void Training_UpdatesEveryTensor(int batch)
    {
        using var model = Create(("Seed", 3), ("DropoutRate", 0.2));
        model.Predict(Clips(batch));
        var before = Snapshot(Network(model));

        for (int i = 0; i < 3; i++) model.Train(Clips(batch), FrameLabels(batch));

        var after = Snapshot(Network(model));
        Assert.All(after, t => Assert.All(t, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v))));
        for (int l = 0; l < before.Length; l++) Assert.False(before[l].SequenceEqual(after[l]), $"tensor {l} did not train");
    }

    [Fact]
    public void ClipLabels_TeachTheModelWhatOccurs()
    {
        using var model = Create(("Seed", 3), ("LearningRate", 0.01));
        var labels = new Tensor<double>(new[] { 1.0, 0, 0, 0, 1, 1 }, new[] { 2, 3 });
        for (int i = 0; i < 60; i++) model.Train(Clips(), labels);
        Network(model).SetTrainingMode(false);
        var present = FrequencyDynamicNetworkLayer<double>.Clip(Network(model).Forward(Clips().Reshape(2, 1, 20, 16))).Present.ToArray();
        for (int k = 0; k < present.Length; k++) Assert.Equal(labels.ToArray()[k] > 0.5, present[k] > 0.5);
    }

    [Fact]
    public void LabelSmoothing_MovesTheLabels()
    {
        var output = new Tensor<double>(Enumerable.Range(0, 24).Select(i => Math.Sin(i)).ToArray(), new[] { 1, 4, 6 });
        var labels = new Tensor<double>(Enumerable.Range(0, 12).Select(i => i % 3 == 0 ? 1.0 : 0).ToArray(), new[] { 1, 4, 3 });
        var smoothed = new Tensor<double>(labels.ToArray().Select(v => (0.8 * v) + 0.1).ToArray(), new[] { 1, 4, 3 });
        Assert.Equal(new FDYSEDLoss<double>().ComputeTapeLoss(output, smoothed).ToArray()[0], new FDYSEDLoss<double>(0.2).ComputeTapeLoss(output, labels).ToArray()[0], 12);
    }

    [Fact]
    public void Detect_GivesEachEventItsOwnTime()
    {
        // A tone from 0.4 to 0.7 s, learned from its own frames: 4 x 16 samples each at 1 kHz.
        var audio = new Tensor<double>(Enumerable.Range(0, 1000).Select(n => (n is >= 400 and < 700 ? Math.Sin(2 * Math.PI * 0.2 * n) : 0) + (0.01 * Math.Sin(1.7 * n * n))).ToArray(), new[] { 1000 });
        using var model = Create(("Seed", 3), ("LearningRate", 0.01), ("Threshold", 0.5), ("WindowOverlap", 0.0));
        var features = model.Features(audio);
        int frames = model.Predict(features).Shape[0];
        var labels = new Tensor<double>(new[] { frames, 3 });
        for (int t = 0; t < frames; t++) labels[t, 1] = (t + 0.5) * 0.064 is >= 0.4 and < 0.7 ? 1 : 0;
        for (int i = 0; i < 150; i++) model.Train(features, labels);

        var found = Assert.Single(model.Detect(audio).Events);

        Assert.Equal("dog", found.EventType);
        Assert.InRange(found.StartTime, 0.3, 0.5);
        Assert.InRange(found.EndTime, 0.6, 0.8);
        Assert.InRange(found.PeakTime, found.StartTime, found.EndTime);
        Assert.Equal(new[] { 1, 3 }, model.GetEventProbabilities(audio).Shape.ToArray());
    }

    [Theory]
    [InlineData(1, new[] { 0, 1, 0, 1, 1, 1, 0, 1 }, new[] { 0, 1, 0, 1, 1, 1, 0, 1 })]
    [InlineData(3, new[] { 0, 1, 0, 1, 1, 1, 0, 1 }, new[] { 0, 0, 1, 1, 1, 1, 1, 1 })]
    [InlineData(5, new[] { 1, 0, 0, 0, 0, 1, 1, 1 }, new[] { 0, 0, 0, 0, 0, 1, 1, 1 })]
    public void MedianFilter_IgnoresShortChanges(int length, int[] given, int[] expected)
        => Assert.Equal(expected.Select(v => v == 1), AudioEventDetectionOps.MedianFiltered(given.Select(v => v == 1).ToArray(), length));

    [Fact]
    public void Events_AfterTheRecordingAreLeftOut()
    {
        List<AiDotNet.Interfaces.AudioEvent<double>> Found(double duration) => AudioEventDetectionOps.EventsInFrames<double>(
            new[] { 0.5 }, new[] { 0.1, 0.1, 0.9, 0.9 }, new[] { "dog" }, 0, 0.1, duration, 0.5, 1).ToList();
        Assert.Empty(Found(0.15));
        var cut = Assert.Single(Found(0.3));
        Assert.Equal((0.2, 0.3), (Math.Round(cut.StartTime, 9), Math.Round(cut.EndTime, 9)));
    }

    [Fact]
    public void LayersBuiltBeforehand_StartFromTheModelsSeed()
    {
        double[] Start(int seed)
        {
            var network = new FrequencyDynamicNetworkLayer<double>(16, new[] { 8, 12 }, 3, 31, 1, 6, 2, 3, 0) { RandomSeed = seed };
            return network.Gru.SelectMany(g => g.Weights).Concat(network.Blocks.SelectMany(b => b.Weights)).SelectMany(t => t.ToArray()).ToArray();
        }

        Assert.Equal(Start(5), Start(5));
        Assert.NotEqual(Start(5), Start(6));
    }

    [Fact]
    public void Copies_GiveTheSameResult()
    {
        using var model = Create(("Seed", 3));
        model.Train(Clips(), FrameLabels());   // moves the batch statistics too
        var expected = model.Predict(Clips()).ToArray();
        using var copy = Assert.IsType<FDYSED<double>>(model.DeepCopy());
        Assert.Equal(expected, copy.Predict(Clips()).ToArray());
    }

    [Fact]
    public void AudioOptions_ChangeTheFeatures()
    {
        double[] Features(params (string Option, object Value)[] changes)
        {
            using var model = Create(changes);
            return model.Features(BandSplitRNNReference.Recording(800)).ToArray();
        }

        var expected = Features();
        Assert.All(expected, v => Assert.InRange(v, 0, 1));
        Assert.NotEqual(expected, Features(("HopLength", 8)));
        Assert.NotEqual(expected, Features(("FftSize", 128)));
        Assert.NotEqual(expected, Features(("FMin", 50)));
        Assert.NotEqual(expected, Features(("FMax", 400)));
    }

    [Fact]
    public void Events_TakeTheirConfidenceFromTheRecording()
    {
        // The third frame starts after the end.
        var heard = Assert.Single(AudioEventDetectionOps.EventsInFrames<double>(
            new[] { 0.9 }, new[] { 0.6, 0.6, 0.99 }, new[] { "dog" }, 0, 0.1, 0.15, 0.5, 1));
        Assert.Equal((0.0, 0.15, 0.6), (heard.StartTime, heard.EndTime, heard.Confidence));
    }

    [Fact]
    public void EventTimes_FollowTheBlocksThatPoolTime()
    {
        double[] Peaks(int poolings)
        {
            using var model = Create(("Seed", 3), ("CNNChannels", new[] { 8 }), ("NumTimePoolings", poolings), ("Threshold", 0.0));
            return model.Detect(BandSplitRNNReference.Recording(8000)).Events.Select(e => e.PeakTime).ToArray();
        }

        // One block pools time once, however often it is asked to.
        Assert.NotEmpty(Peaks(1));
        Assert.Equal(Peaks(1), Peaks(2));
    }
}

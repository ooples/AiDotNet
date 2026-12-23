using System;
using System.Linq;
using AiDotNet.Audio.Fingerprinting;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// The neural audio fingerprinter (Chang et al. 2021). The expected values come from the authors' TensorFlow network and loss (float64) with four
/// blocks, a fingerprint of four values and every parameter set to a formula of its name; the spectrogram's from numpy and librosa's filters.
/// </summary>
public class NeuralFPPaperTests
{
    private static readonly double[] Embeddings =
    {
        -0.5452075942616135, 0.7548733532345357, -0.3560849159544743, 0.07822040888161144, -0.5886758925026131, 0.6749076869161516, -0.4409124023255904, 0.05963691141582015,
        -0.6237956332544272, 0.74854442074051, -0.22150929828471688, -0.03865085877926712, -0.41663602930464205, 0.8460853650743926, -0.3323931109276951, -0.008294208823159425,
    };

    internal static NeuralFP<double> Create(params (string Option, object Value)[] changes) => new(
        new NeuralNetworkArchitecture<double>(inputFeatures: 32, outputSize: 4),
        BandSplitRNNReference.Changed(new NeuralFPOptions { NumMels = 32, EmbeddingDim = 4, NumConvBlocks = 4, BaseFilters = 4, SliceHiddenDim = 5 }, changes));

    private static Tensor<double> Spectrograms(int from, int count)
    {
        var x = new Tensor<double>(new[] { count, 32, 32 });
        for (int b = 0; b < count; b++)
            for (int j = 0; j < 32; j++)
                for (int i = 0; i < 32; i++) x[b, j, i] = Math.Sin((0.3 * i * (from + b + 1)) + (0.7 * j) + from + b) + (0.4 * Math.Cos((0.21 * i * j) + from + b));
        return x;
    }

    private static double[] Weight(string name, int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        bool gain = name.EndsWith("gamma");
        var values = BandSplitRNNReference.Weight(name, count, gain);
        return gain ? values : values.Select(v => v * (0.5 / 0.12)).ToArray();
    }

    private static double[][] Snapshot(NeuralFP<double> model)
        => model.Layers.SelectMany(l => ((LayerBase<double>)l).GetTrainableParameters()).Select(t => t.ToArray()).ToArray();

    [Fact]
    public void Fingerprints_MatchTheReference()
    {
        using var model = Create();
        model.LoadKerasWeights(Weight);
        var y = model.Predict(Spectrograms(0, 4));
        Assert.Equal(new[] { 4, 4 }, y.Shape.ToArray());
        for (int k = 0; k < Embeddings.Length; k++) Assert.InRange(y.ToArray()[k] - Embeddings[k], -1e-9, 1e-9);
    }

    [Fact]
    public void ContrastiveLoss_MatchesTheReference()
    {
        using var model = Create();
        model.LoadKerasWeights(Weight);
        // The authors add the loss of both directions, each a mean over the segments, in single precision.
        Assert.InRange((2 * model.ComputeContrastiveLoss(Spectrograms(0, 2), Spectrograms(2, 2))) - 2.3887141942977905, -1e-6, 1e-6);
    }

    [Fact]
    public void Gradients_MatchTheReference()
    {
        using var model = Create();
        model.LoadKerasWeights(Weight);
        var expected = new (Tensor<double> Weight, double Norm)[]
        {
            (model.Convolutions[0].Weights, 2.2911956013266996), (model.Convolutions[3].Weights, 1.5102887464378463), (model.Convolutions[7].Gain, 0.8035194770831624),
        };
        using var tape = new GradientTape<double>();
        var y = model.ForwardForTraining(Spectrograms(0, 4));
        var loss = new AiDotNet.SelfSupervisedLearning.Losses.NTXentLoss<double>(0.05).ComputeLoss(
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorSlice(y, new[] { 0, 0 }, new[] { 2, 4 }),
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorSlice(y, new[] { 2, 0 }, new[] { 2, 4 }));
        var gradients = tape.ComputeGradients(loss, sources: expected.Select(e => e.Weight).ToArray());
        for (int i = 0; i < expected.Length; i++)
        {
            double norm = 2 * Math.Sqrt(gradients[expected[i].Weight].ToArray().Sum(g => g * g));
            Assert.True(Math.Abs((norm / expected[i].Norm) - 1) < 1e-5, $"gradient {i}: {norm}, expected {expected[i].Norm}");
        }
    }

    [Fact]
    public void Spectrogram_MatchesTheReference()
    {
        double[] expected =
        {
            -1.5313586671491446, -2.3173837380352715, -2.370050437133008, -2.3784880082921407, -2.37250809249423, -2.3784894869868074, -2.3709478307144285,
            -2.378490194588786, -2.377442765820558, -2.328919574123987, -2.3784011049010734, -2.3780858716714226, -2.378480705306252, -2.3784149044608136,
            -2.378489739300229, -2.3784699800658418, -0.07211952534386779, -2.378455557122971, -2.377689919576887, -2.3777182513656396, -2.1516132005258237,
        };
        using var model = Create(("NumMels", 256));
        var audio = new Tensor<double>(new[] { 1, 8000 });
        for (int t = 0; t < 8000; t++) audio[0, t] = (0.5 * Math.Sin(2 * Math.PI * 440 * t / 8000)) + (0.2 * Math.Sin(2 * Math.PI * 1500 * (t / 8000.0) * (t / 8000.0)));
        var mel = model.Spectrograms(audio);
        Assert.Equal(new[] { 1, 32, 256 }, mel.Shape.ToArray());
        for (int k = 0; k < expected.Length; k++) Assert.InRange(mel.ToArray()[401 * k] - expected[k], -1e-9, 1e-9);
    }

    [Fact]
    public void Defaults_AreThePublishedModel()
    {
        using var model = new NeuralFP<float>(new NeuralNetworkArchitecture<float>(inputFeatures: 256, outputSize: 128));
        // The authors' network has 16,939,008.
        Assert.Equal(16939008, model.Layers.Sum(l => ((LayerBase<float>)l).GetTrainableParameters().Sum(t => (long)t.Length)));
        Assert.Equal(128, model.FingerprintLength);
    }

    [Fact]
    public void Contrast_BringsReplicasTogether()
    {
        using var model = Create(("Seed", 3), ("LearningRate", 3e-3));
        var before = Snapshot(model);
        var originals = Spectrograms(0, 4);
        var replicas = originals.Clone();
        for (int k = 0; k < replicas.Length; k++) replicas.SetFlat(k, originals.GetFlat(k) + (0.3 * Math.Sin(1.7 * k)));
        double first = model.ComputeContrastiveLoss(originals, replicas);
        for (int i = 0; i < 30; i++) model.TrainContrastive(originals, replicas);
        var after = Snapshot(model);
        for (int k = 0; k < before.Length; k++) Assert.False(before[k].SequenceEqual(after[k]), $"tensor {k} did not train");
        double last = model.ComputeContrastiveLoss(originals, replicas);
        Assert.True(last < 0.5 * first, $"{first} to {last}");
        using var copy = Assert.IsType<NeuralFP<double>>(model.DeepCopy());
        Assert.Equal(model.Predict(originals).ToArray(), copy.Predict(originals).ToArray());
    }

    [Theory]
    [InlineData("FMin", 600.0)]
    [InlineData("FMax", 2000.0)]
    [InlineData("SegmentHopSec", 0.25)]
    [InlineData("Temperature", 0.1)]
    public void Options_ChangeWhatTheProbeCannotSee(string option, double value)
    {
        using var model = Create(("Seed", 3));
        using var changed = Create(("Seed", 3), (option, value));
        var recording = new Tensor<double>(new[] { 16000 });
        for (int t = 0; t < 16000; t++) recording[t] = Math.Sin((0.05 + (0.00003 * t)) * t);
        double[] Observe(NeuralFP<double> m) => option == "Temperature"
            ? new[] { m.ComputeContrastiveLoss(Spectrograms(0, 2), Spectrograms(2, 2)) }
            : m.Fingerprint(recording).Data;
        double[] before = Observe(model), after = Observe(changed);
        if (option == "SegmentHopSec") Assert.Equal((3 * 4, 5 * 4), (before.Length, after.Length));
        else Assert.Contains(before.Zip(after, (a, b) => Math.Abs(a - b)), d => d > 1e-6);
    }

    [Fact]
    public void Recordings_AreFoundByTheirSegments()
    {
        using var model = Create(("Seed", 3));
        // Three seconds are five segments that start half a second apart; an excerpt from 1 s on starts with the third.
        var recording = new Tensor<double>(new[] { 24000 });
        for (int t = 0; t < 24000; t++) recording[t] = Math.Sin((0.05 + (0.00003 * t)) * t) + (0.4 * Math.Sin(0.9 * t * (1 + (t / 24000))));
        var excerpt = new Tensor<double>(recording.ToArray().Skip(8000).Take(12000).ToArray(), new[] { 12000 });
        var (whole, part) = (model.Fingerprint(recording), model.Fingerprint(excerpt));
        Assert.Equal((5, 20), (whole.FrameCount, whole.Data.Length));
        Assert.Equal((2, 8), (part.FrameCount, part.Data.Length));
        for (int k = 0; k < 8; k++) Assert.Equal(whole.Data[8 + k], part.Data[k], 6);
        Assert.Equal(1, model.ComputeSimilarity(part, part), 9);
        var match = Assert.Single(model.FindMatches(part, whole, 2), m => m.Confidence > 1 - 1e-9);
        Assert.Equal(1.0, match.ReferenceStartTime, 6);
        // Two segments of a second, half a second apart.
        Assert.Equal(1.5, match.Duration, 6);
        // A loaded graph's fingerprints get length one too.
        var raw = model.Normalized(new Tensor<double>(new[] { .5, 0, 0, 0, 3, 4, 0, 0 }, new[] { 2, 4 })).ToArray();
        Assert.Equal(new[] { 1, 0, 0, 0, .6, .8, 0, 0 }, raw.Select(v => Math.Round(v, 12)));
        // Less than a second is one segment, filled up with silence.
        Assert.Equal(4, model.Fingerprint(new Tensor<double>(new[] { 3000 })).Data.Length);
    }

    [Fact]
    public void EmbeddingDim_IsTheWidthUnlessTheArchitectureGivesOne()
    {
        foreach (var (output, option, width) in new[] { (4, 8, 4), (0, 8, 8) })
        {
            using var model = new NeuralFP<double>(new NeuralNetworkArchitecture<double>(inputFeatures: 32, outputSize: output),
                new NeuralFPOptions { EmbeddingDim = option, NumMels = 32, NumConvBlocks = 4, BaseFilters = 4, SliceHiddenDim = 8 });
            Assert.Equal(width, model.FingerprintLength);
            Assert.Equal(width, model.Fingerprint(new Tensor<double>(new[] { 8000 })).Data.Length / model.Fingerprint(new Tensor<double>(new[] { 8000 })).FrameCount);
        }
    }
}

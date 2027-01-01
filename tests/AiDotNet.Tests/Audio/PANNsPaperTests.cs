using System;
using System.Linq;
using AiDotNet.Audio.Classification;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// CNN14 (Kong et al. 2020). The expected values come from the authors' layers in torch (float64) with 16 mel bands, two blocks and every
/// parameter set to a formula of its name.
/// </summary>
public class PANNsPaperTests
{
    private static readonly double[] Expected =
    {
        0.3979463367524307, 0.8280086828543874, 0.3327620533372943, 0.42552796199011417, 0.8377709988462209, 0.30140662428073456,
    };

    internal static PANNs<double> Create(params (string Option, object Value)[] changes) => new(
        new NeuralNetworkArchitecture<double>(inputFeatures: 16, outputSize: 3),
        BandSplitRNNReference.Changed(new PANNsOptions
        {
            NumMels = 16, BaseChannels = 4, NumBlocks = 2, EmbeddingDim = 12, DropoutRate = 0, TimeMaskWidth = 0, FrequencyMaskWidth = 0,
            CustomLabels = new[] { "bell", "dog", "speech" }, SampleRate = 1000, FMin = 0, FMax = 500, FftSize = 64, HopLength = 16, WindowSize = 1,
        }, changes));

    private static Tensor<double> Clips(int batch = 2)
    {
        var x = new Tensor<double>(new[] { batch, 22, 16 });
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < 22; t++)
                for (int k = 0; k < 16; k++)
                    x[b, t, k] = (1.5 * Math.Sin((0.07 * t * (b + 1)) + (0.41 * k)) * Math.Cos(0.013 * k * t)) + (0.1 * k);
        return x;
    }

    private static Tensor<double> Labels() => new(new[] { 1.0, 0, 1, 0, 1, 0 }, new[] { 2, 3 });

    private static double[] Weight(string name, int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        bool gain = name.EndsWith("running_var") || (name.Contains("bn") && name.EndsWith(".weight"));
        var values = BandSplitRNNReference.Weight(name, count, gain);
        return gain ? values : values.Select(v => v * (0.5 / 0.12)).ToArray();
    }

    [Fact]
    public void Probabilities_MatchTheReference()
    {
        using var model = Create();
        model.LoadTorchWeights(Weight);
        var clips = Clips();
        var y = model.Predict(clips);
        Assert.Equal(new[] { 2, 3 }, y.Shape.ToArray());
        for (int k = 0; k < Expected.Length; k++) Assert.InRange(y.ToArray()[k] - Expected[k], -1e-7, 1e-7);

        // An unbatched [frames, mel] patch must retain its own label vector when batched with another.
        for (int row = 0; row < 2; row++)
        {
            var patch = new Tensor<double>(clips.ToArray().Skip(row * 22 * 16).Take(22 * 16).ToArray(), new[] { 22, 16 });
            var single = model.Predict(patch);
            Assert.Equal(new[] { 1, 3 }, single.Shape.ToArray());
            for (int k = 0; k < 3; k++) Assert.Equal(y[row, k], single[0, k], 9);
        }
    }

    [Fact]
    public void Gradients_MatchTheReference()
    {
        using var model = Create();
        model.LoadTorchWeights(Weight);
        model.SetTrainingMode(true);
        var convolutions = model.Layers.OfType<ConvolutionalLayer<double>>().ToArray();
        var norms = model.Layers.OfType<BatchNormalizationLayer<double>>().ToArray();
        var dense = model.Layers.OfType<DenseLayer<double>>().ToArray();
        // The reference has no dropout at the head.
        var layers = model.Layers.Where(l => l is not DropoutLayer<double>).ToArray();
        var expected = new (Tensor<double> Weight, double Norm)[]
        {
            (norms[0].GetTrainableParameters()[0], 0.12989728852922963), (convolutions[0].GetTrainableParameters()[0], 0.7500582242835112),
            (norms[4].GetTrainableParameters()[1], 0.1120491188368652), (convolutions[3].GetTrainableParameters()[0], 0.20520750496575307),
            (dense[0].GetTrainableParameters()[0], 0.39570623042222236), (dense[1].GetTrainableParameters()[0], 0.11936052102763879),
        };

        using var tape = new GradientTape<double>();
        var x = AiDotNetEngine.Current.Reshape(Clips(), new[] { 2, 1, 22, 16 });
        foreach (var layer in layers) x = layer.Forward(x);
        var loss = model.DefaultLossFunction.ComputeTapeLoss(x, Labels());
        Assert.Equal(0.7268009203933444, loss.ToArray()[0], 6);
        var gradients = tape.ComputeGradients(loss, sources: expected.Select(e => e.Weight).ToArray());
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs((Math.Sqrt(gradients[expected[i].Weight].ToArray().Sum(g => g * g)) / expected[i].Norm) - 1) < 1e-5, $"gradient {i}");

        double[] mean = { 0.3348021309937142, 0.025838022374350705, -0.2576144377079456 }, variance = { 1.2571908295086598, 1.2005870156440903, 1.176019945192993 };
        for (int k = 0; k < 3; k++)
        {
            Assert.Equal(mean[k], norms[0].GetRunningMean()[k], 6);
            Assert.Equal(variance[k], norms[4].GetRunningVariance()[k], 6);
        }
    }

    [Fact]
    public void Defaults_AreCnn14()
    {
        var o = new PANNsOptions();
        Assert.Equal((32000, 1024, 320, 64, 50, 14000), (o.SampleRate, o.FftSize, o.HopLength, o.NumMels, o.FMin, o.FMax));
        Assert.Equal((64, 6, 2048, 0.2), (o.BaseChannels, o.NumBlocks, o.EmbeddingDim, o.DropoutRate));
        Assert.Equal((64, 8, 1e-3), (o.TimeMaskWidth, o.FrequencyMaskWidth, o.LearningRate));
        using var model = new PANNs<float>(new NeuralNetworkArchitecture<float>(inputFeatures: 64, outputSize: 527), o);
        Assert.Equal(new[] { 1, 527 }, model.Predict(new Tensor<float>(new[] { 1, 32, 64 })).Shape.ToArray());
        // Every parameter of the released model; its convolutions have no bias.
        Assert.Equal(80753615, model.Layers.Sum(l => ((LayerBase<float>)l).GetTrainableParameters().Sum(t => (long)t.Length)));
    }

    [Fact]
    public void Training_UpdatesEveryTensor()
    {
        using var model = Create(("Seed", 3), ("DropoutRate", 0.2), ("TimeMaskWidth", 6), ("FrequencyMaskWidth", 3));
        model.Predict(Clips());
        double[][] Weights() => model.Layers.SelectMany(l => ((LayerBase<double>)l).GetTrainableParameters()).Select(t => t.ToArray()).ToArray();
        var before = Weights();
        for (int i = 0; i < 10; i++) model.Train(Clips(), Labels());
        var after = Weights();
        Assert.Equal(before.Length, after.Length);
        Assert.All(after, t => Assert.All(t, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v))));
        for (int l = 0; l < before.Length; l++) Assert.False(before[l].SequenceEqual(after[l]), $"tensor {l} did not train");
    }

    [Fact]
    public void Copies_GiveTheSameResult()
    {
        using var model = Create();
        model.LoadTorchWeights(Weight);
        using var copy = Assert.IsType<PANNs<double>>(model.DeepCopy());
        Assert.Equal(model.Predict(Clips()).ToArray(), copy.Predict(Clips()).ToArray());
    }

    [Fact]
    public void Overlap_MustLeaveAStep()
        => Assert.Throws<ArgumentOutOfRangeException>(() => Create(("WindowOverlap", 1.0)));
}

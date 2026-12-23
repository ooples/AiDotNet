using System;
using System.Linq;
using AiDotNet.Audio.Effects;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// Audio super-resolution (Kuleshov, Enam and Ermon 2017). The expected values come from the authors' network, objective and spline (float64) with
/// three blocks and every parameter set to a formula of its name.
/// </summary>
public class AudioSuperResolutionPaperTests
{
    internal static AudioSuperResolution<double> Create(params (string Option, object Value)[] changes) => new(
        new NeuralNetworkArchitecture<double>(inputFeatures: 32, outputSize: 32),
        BandSplitRNNReference.Changed(new AudioSuperResolutionOptions { NumResBlocks = 3, Filters = [4, 6, 8], KernelSizes = [9, 5, 3, 3] }, changes));

    private static double[] Weight(string name, int[] shape) => BandSplitRNNReference.Weight(name, shape.Aggregate(1, (a, b) => a * b), false);

    private static Tensor<double> Wave(Func<int, int, double> value, int clips = 2, int length = 32)
    {
        var x = new Tensor<double>(new[] { clips, length });
        for (int b = 0; b < clips; b++)
            for (int t = 0; t < length; t++) x[b, t] = value(b, t);
        return x;
    }

    private static Tensor<double> Input() => Wave((b, t) => Math.Sin((0.37 * t * (b + 1)) + b) + (0.3 * Math.Cos((0.05 * t * t) + b)));

    [Fact]
    public void Output_MatchesTheReference()
    {
        double[] expected =
        {
            0.39961456144439744, 1.3137591132510875, 0.6573875599837384, -0.3864853530358108, -0.7052485242398563, -0.47010550700811904, 0.11537120763493616, 0.7655555970070951,
            0.18752685996422128, -0.40750660435051733, -0.7912730764852104, 0.9744221435462349, -0.0014170245351054628, -1.0669220758569065, 1.2541040872999427, -0.4651307105042913,
            -0.10131454447811111, 0.9827720724174356, -0.9591887404998325, -0.20504185140459302, 1.29118877264971, -1.0190128271770413,
        };
        using var model = Create();
        model.LoadKerasWeights(Weight);
        var y = model.Predict(Input());
        Assert.Equal(new[] { 2, 32 }, y.Shape.ToArray());
        for (int k = 0; k < expected.Length; k++) Assert.InRange(y[k / 11, 3 * (k % 11)] - expected[k], -1e-12, 1e-12);
    }

    [Fact]
    public void ObjectiveAndGradients_MatchTheReference()
    {
        using var model = Create();
        model.LoadKerasWeights(Weight);
        model.SetTrainingMode(false);
        var kernels = new[] { 0, 3, 5 }.Select(i => model.Convolutions[i].GetTrainableParameters()[0]).ToArray();
        double[] expected = { 0.11869619782755851, 0.0004421451239260994, 0.008176343408598638 };
        using var tape = new GradientTape<double>();
        var loss = new ClipDistanceLoss<double>().ComputeTapeLoss(model.ForwardForTraining(Input()), Wave((b, t) => Math.Cos((0.29 * t) + b)));
        Assert.InRange(loss[0] - 0.7680792965297308, -1e-10, 1e-10);
        var gradients = tape.ComputeGradients(loss, sources: kernels);
        for (int i = 0; i < kernels.Length; i++)
            Assert.InRange(Math.Sqrt(gradients[kernels[i]].ToArray().Sum(g => g * g)) / expected[i], 1 - 1e-8, 1 + 1e-8);
    }

    [Fact]
    public void Spline_MatchesTheReference()
    {
        double[] expected =
        {
            0, 0.3070150390564206, 0.5721730643485268, 0.7970762848732403, 0.9833269096274837, 1.1325271476081789, 1.2462792078122475, 1.3261852992366125, 1.373847630878195,
            1.3870133545570222, 1.348009393385538, 1.2353076132992908, 1.0273798802338299, 0.715895447934302, 0.34531312138425097, -0.02671090662318132, -0.3425204432948523,
            -0.5567568004767451, -0.6732513085713439, -0.708132802620258, -0.6775301176650967, -0.5983519356055964, -0.4906263257739989, -0.3751612043606728, -0.2727644875559868,
            -0.197574812007882, -0.1370536961945889, -0.0719933790519106, 0.016813900484349928, 0.1485759034783896, 0.3425003909944054, 0.6177951240965943, 0.9936678638491533,
            1.4893263713162792, 2.1239784075621695, 2.9168317336510206,
        };
        using var model = Create();
        var y = model.Upsampled(Wave((_, i) => Math.Sin(0.9 * i) + (0.2 * i % 0.7), clips: 1, length: 9));
        Assert.Equal(new[] { 1, 36 }, y.Shape.ToArray());
        for (int k = 0; k < 36; k++) Assert.InRange(y[0, k] - expected[k], -1e-12, 1e-12);
    }

    [Fact]
    public void Enhance_GivesTheHigherRate()
    {
        using var model = Create(("UpsampleFactor", 2));
        model.LoadKerasWeights(Weight);
        // Any length: 50 samples become 100, which the network pads to 112.
        var low = Wave((_, t) => Math.Sin(0.4 * t), clips: 1, length: 50);
        var high = model.Enhance(low);
        Assert.Equal(new[] { 1, 100 }, high.Shape.ToArray());
        Assert.Equal(new[] { 100 }, model.Enhance(new Tensor<double>(low.ToArray(), new[] { 50 })).Shape.ToArray());
        var spline = model.Upsampled(low);
        Assert.Contains(high.ToArray().Zip(spline.ToArray(), (a, b) => Math.Abs(a - b)), d => d > 1e-3);
        model.EnhancementStrength = 0;
        Assert.Equal(spline.ToArray(), model.Enhance(low).ToArray());
    }

    [Fact]
    public void Defaults_AreThePublishedModel()
    {
        var options = new AudioSuperResolutionOptions();
        Assert.Equal(new[] { 128, 384, 512, 512, 512, 512, 512, 512 }, options.Filters);
        Assert.Equal(new[] { 65, 33, 17, 9, 9, 9, 9, 9, 9 }, options.KernelSizes);
        Assert.Equal((8, 0.5, 4, 1e-4), (options.NumResBlocks, options.DropoutRate, options.UpsampleFactor, options.LearningRate));
        Assert.Equal(options.OutputSampleRate, options.InputSampleRate * options.UpsampleFactor);
    }

    [Fact]
    public void Training_BringsBackTheMissingBand()
    {
        using var model = Create(("Seed", 3), ("LearningRate", 3e-3), ("DropoutRate", 0.0));
        // The low-rate clip lost its fast wave, which always goes with the slow one.
        var low = Wave((b, t) => Math.Sin((0.2 * t) + b), clips: 4);
        var high = Wave((b, t) => Math.Sin((0.2 * t) + b) + (0.5 * Math.Sin((1.6 * t) + (8 * b))), clips: 4);
        double Distance() => new ClipDistanceLoss<double>().ComputeTapeLoss(model.Predict(low), high)[0];
        double[][] Weights() => model.Layers.SelectMany(l => ((LayerBase<double>)l).GetTrainableParameters()).Select(p => p.ToArray()).ToArray();
        var before = Weights();
        double first = Distance();
        for (int i = 0; i < 200; i++) model.Train(low, high);
        Assert.All(before.Zip(Weights(), (a, b) => a.SequenceEqual(b)), Assert.False);
        double last = Distance();
        Assert.True(last < 0.7 * first, $"{first} to {last}");
        using var copy = Assert.IsType<AudioSuperResolution<double>>(model.DeepCopy());
        Assert.Equal(model.Predict(low).ToArray(), copy.Predict(low).ToArray());
    }
}

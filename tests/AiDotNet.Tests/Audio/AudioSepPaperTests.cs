using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Audio.Classification;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// AudioSep (Liu et al. 2024) against the authors' blocks (Audio-AGI/AudioSep, MIT; PyTorch float64) with three narrow levels, a frame of 32
/// samples and every parameter set to a formula of its name.
/// </summary>
public class AudioSepPaperTests
{
    private static readonly string[] Labels = { "dog", "rain" };

    internal static AudioSep<double> Create(params (string Option, object Value)[] changes) => new(
        new NeuralNetworkArchitecture<double>(inputFeatures: 75, outputSize: 75),
        BandSplitRNNReference.Changed(new AudioSepOptions
        {
            FftSize = 32, HopLength = 8, EncoderChannels = [3, 4, 5], CLAPEmbeddingDim = 6, WarmupSteps = 0, SampleRate = 1000,
            DetectionWindowSize = 0.1, CustomLabels = Labels, NumMels = 8, FMax = 500,
        }, changes));

    private static Tensor<double> Rows(int columns, Func<int, int, double> value)
    {
        var x = new Tensor<double>(new[] { 2, columns });
        for (int b = 0; b < 2; b++)
            for (int n = 0; n < columns; n++) x[b, n] = value(b, n);
        return x;
    }

    private static Tensor<double> Mixture() => Rows(75, (b, n) => Math.Sin((0.31 * n * (b + 1)) + (0.4 * Math.Sin(0.05 * n))) + (0.3 * Math.Cos((1.7 * n) + b)));

    private static Tensor<double> Queries() => Rows(6, (b, i) => Math.Sin((1.3 * i) + b));

    private static Tensor<double> Sound() => Rows(75, (b, n) => 0.5 * Math.Sin(0.31 * n * (b + 1)));

    private static double[] Read(string name, int[] shape)
    {
        bool positive = name.EndsWith("running_var", StringComparison.Ordinal)
            || new[] { "bn0.weight", "bn1.weight", "bn2.weight" }.Any(end => name.EndsWith(end, StringComparison.Ordinal));
        return BandSplitRNNReference.Weight(name, shape.Aggregate(1, (a, b) => a * b), false).Select(v => (positive ? 1 : 0) + (5 * v)).ToArray();
    }

    private static void Near(double[] expected, Tensor<double> actual)
    {
        var values = actual.ToArray();
        for (int k = 0; k < expected.Length; k++) Assert.InRange(values[(k / 9 * 75) + (k % 9 * 9)] - expected[k], -1e-9, 1e-9);
    }

    [Fact]
    public void Separation_MatchesTheAuthorsNetwork()
    {
        double[] expected =
        {
            -0.2706362570657301, -0.16259438126858938, 0.24132992658949226, -0.021669068538788968, -0.05963816187457042, -0.29201652472893186, 0.19461243512858556,
            0.24747414629395462, -0.2539272525640917, 0.23036741630004043, 0.3214118589921428, 0.2607030945506818, 0.015144285779467533, 0.1754573493925261,
            -0.11215833159919837, 0.1401742109786985, 0.3958938551155873, -0.04503683510861569,
        };
        using var model = Create();
        model.LoadTorchWeights(Read);
        var separated = model.Separate(Mixture(), Queries());
        Assert.Equal(new[] { 2, 75 }, separated.Shape.ToArray());
        Near(expected, separated);
        // One recording and one query at a time.
        var alone = model.Separate(new Tensor<double>(Mixture().ToArray().Skip(75).ToArray(), new[] { 75 }),
            new Tensor<double>(Queries().ToArray().Skip(6).ToArray(), new[] { 6 }));
        Assert.Equal(new[] { 75 }, alone.Shape.ToArray());
        for (int n = 0; n < 75; n++) Assert.Equal(separated[1, n], alone[n], 9);
    }

    [Fact]
    public void TrainingLossAndGradients_MatchTheAuthorsNetwork()
    {
        double[] expected =
        {
            0.08686826490133734, 0.20297625532587826, -0.22782608005945157, 0.1266236588035468, -0.4510326414302723, 0.12508031302396302, 0.2844547091469949,
            -0.35323426201052177, 0.2911805546297108, 0.09772631709686153, 0.4094636691342546, -0.1746964315605482, 0.3563392112531978, 0.23019935844164932,
            0.6171595065094451, 0.23329635967096327, -0.17507520406439886, -0.3785810394890287,
        };
        (string Name, double Norm)[] norms =
        {
            ("base.pre_conv.weight", 0.05043442313580362), ("base.encoder_block2.conv_block1.shortcut.weight", 0.01195784478298751),
            ("base.decoder_block1.conv1.weight", 0.004403863501882398), ("base.after_conv.bias", 0.13664257406321167),
            ("film.encoder_block3->conv_block1->beta2.weight", 0.006091713371117309), ("film.decoder_block3->beta1.weight", 0.009299315445875696),
        };
        using var model = Create();
        model.LoadTorchWeights(Read);
        model.SetQuery(Queries());
        model.SetTrainingMode(true);
        using var tape = new GradientTape<double>();
        var separated = model.ForwardForTraining(Mixture());
        Near(expected, separated);
        var loss = new MeanAbsoluteErrorLoss<double>().ComputeTapeLoss(separated, Sound());
        Assert.InRange(loss[0] - 0.41606077697294436, -1e-9, 1e-9);
        var parameters = ((LayerBase<double>)model.Layers[0]).GetTrainableParameters();
        var sources = norms.Select(n =>
        {
            // The parameter that holds this name's values.
            return parameters.Single(p => p.Length > 2 && p.ToArray().SequenceEqual(Read(n.Name, p.Shape.ToArray())));
        }).ToArray();
        var gradients = tape.ComputeGradients(loss, sources: sources);
        for (int i = 0; i < sources.Length; i++)
            Assert.InRange(Math.Sqrt(gradients[sources[i]].ToArray().Sum(g => g * g)) / norms[i].Norm, 1 - 1e-6, 1 + 1e-6);
    }

    [Fact]
    public void Defaults_AreTheReleasedModel()
    {
        var o = new AudioSepOptions();
        Assert.Equal(new[] { 32, 64, 128, 256, 384, 384 }, o.EncoderChannels);
        Assert.Equal((32000, 2048, 320, 512, 1e-3, 10000), (o.SampleRate, o.FftSize, o.HopLength, o.CLAPEmbeddingDim, o.LearningRate, o.WarmupSteps));
        using var model = new AudioSep<float>(new NeuralNetworkArchitecture<float>(inputFeatures: 32000, outputSize: 32000), o);
        // The authors' count, less the normalization and the query layer of each of six blocks that their forward pass never uses.
        int[] from = { 384, 384, 384, 256, 128, 64 };
        long unused = from.Sum(c => (2L * c) + (513L * c));
        Assert.Equal(26_447_941 - unused, ((LayerBase<float>)model.Layers[0]).GetTrainableParameters().Sum(p => (long)p.Length)
            + model.Layers[0].GetSubLayers().Sum(l => ((LayerBase<float>)l).GetTrainableParameters().Sum(p => (long)p.Length)));
    }

    [Fact]
    public void Training_LearnsToSeparateTheQueriedSound()
    {
        using var model = Create(("Seed", 3), ("LearningRate", 5e-3));
        double Loss() => new MeanAbsoluteErrorLoss<double>().ComputeTapeLoss(model.Separate(Mixture(), Queries()), Sound())[0];
        for (int i = 0; i < 5; i++) model.TrainSeparation(Mixture(), Queries(), Sound());
        double first = Loss();
        for (int i = 0; i < 200; i++) model.TrainSeparation(Mixture(), Queries(), Sound());
        double last = Loss();
        Assert.True(last < 0.6 * first, $"{first} to {last}");
        using var copy = Assert.IsType<AudioSep<double>>(model.DeepCopy());
        Assert.Equal(model.Separate(Mixture(), Queries()).ToArray(), copy.Separate(Mixture(), Queries()).ToArray());
    }

    [Fact]
    public void WarmupSteps_StartTheLearningRateLow()
    {
        double Moved(int warmup)
        {
            using var model = Create(("Seed", 3), ("WarmupSteps", warmup));
            var weight = ((LayerBase<double>)model.Layers[0]).GetTrainableParameters()[0];
            var before = weight.ToArray();
            for (int i = 0; i < 3; i++) model.TrainSeparation(Mixture(), Queries(), Sound());
            return ((LayerBase<double>)model.Layers[0]).GetTrainableParameters()[0].ToArray().Zip(before, (a, b) => Math.Abs(a - b)).Max();
        }

        double warmed = Moved(1000);
        Assert.True(warmed > 0);
        Assert.True(warmed <= 0.05 * Moved(0));
    }

    [Fact]
    public void Silence_WithoutAQuery_LeavesTheWeightsFinite()
    {
        using var model = Create(("Seed", 3));
        model.TrainSeparation(Rows(75, (_, _) => 0), Rows(6, (_, _) => 0), Sound());
        Assert.All(((LayerBase<double>)model.Layers[0]).GetTrainableParameters(), p => Assert.All(p.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v))));
    }

    [Fact]
    public void Events_AreScoredByTheShareOfTheSoundTheirQueryKeeps()
    {
        using var model = Create();
        model.LoadTorchWeights(Read);
        var audio = new Tensor<double>(new[] { 100 });
        for (int n = 0; n < 100; n++) audio[n] = Math.Sin(0.31 * n);
        Assert.Throws<InvalidOperationException>(() => model.GetEventProbabilities(audio));

        model.SetEventQueries(new[] { "bird", "bell" }, Queries());
        Assert.Equal(new[] { "bird", "bell" }, model.EventLabels);
        var scores = model.GetEventProbabilities(audio);
        double Level(Tensor<double> x) => Math.Sqrt(x.ToArray().Sum(v => v * v));
        for (int i = 0; i < 2; i++)
        {
            var query = new Tensor<double>(Queries().ToArray().Skip(6 * i).Take(6).ToArray(), new[] { 6 });
            Assert.Equal(Math.Min(1, Level(model.Separate(audio, query)) / Level(audio)), scores[0, i], 9);
        }

        Assert.Equal(2, model.Detect(audio, 0).DetectedEventTypes.Count);
        Assert.Empty(model.Detect(new Tensor<double>(new[] { 100 }), 0.1).Events);
        Assert.Throws<ArgumentException>(() => model.SetEventQueries(new[] { "bird" }, Queries()));
    }

    [Theory]
    [InlineData("WindowOverlap", 1.0)]
    [InlineData("WindowOverlap", 1.5)]
    [InlineData("WindowOverlap", -0.1)]
    [InlineData("WindowOverlap", double.NaN)]
    [InlineData("DetectionWindowSize", 0.0)]
    public void AWindowThatNeverAdvances_IsRejected(string option, double value) =>
        Assert.Contains(option, Assert.ThrowsAny<Exception>(() => Create((option, value))).GetBaseException().Message);

    [Fact]
    public void ShortRecordingsAndEveryShape_KeepTheirShape()
    {
        using var model = Create();
        foreach (var shape in new[] { new[] { 5 }, new[] { 16 }, new[] { 17 }, new[] { 3, 40 }, new[] { 2, 1, 33 } })
        {
            var x = new Tensor<double>(shape);
            for (int i = 0; i < x.Length; i++) x.SetFlat(i, Math.Sin(i));
            var y = model.Predict(x);
            Assert.Equal(shape, y.Shape.ToArray());
            Assert.All(y.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        }

        Assert.Throws<ArgumentException>(() => model.SetQuery(new Tensor<double>(new[] { 5 })));
    }

    [Fact]
    public void CallersOwnLayers_KeepClassifyingMelBands()
    {
        double[] Scores(params (string, object)[] changes)
        {
            var layers = new List<ILayer<double>> { new FullyConnectedLayer<double>(2, (IActivationFunction<double>)new IdentityActivation<double>()) };
            var options = BandSplitRNNReference.Changed(new AudioSepOptions
            {
                FftSize = 64, HopLength = 20, NumMels = 8, FMax = 500, SampleRate = 1000, DetectionWindowSize = 0.1, CustomLabels = Labels, Seed = 3,
            }, changes);
            using var model = new AudioSep<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiLabelClassification,
                inputSize: 6 * options.NumMels, outputSize: 2, layers: layers), options);
            var weights = ((LayerBase<double>)layers[0]);
            var audio = new Tensor<double>(new[] { 100 });
            for (int n = 0; n < 100; n++) audio[n] = Math.Sin(0.31 * n) + (0.2 * Math.Sin(2 * n));
            Assert.Throws<NotSupportedException>(() => model.SetQuery(Queries()));
            model.GetEventProbabilities(audio);
            foreach (var weight in weights.GetTrainableParameters())
                for (int k = 0; k < weight.Length; k++) weight.SetFlat(k, 0.01 * Math.Cos(k));
            return model.GetEventProbabilities(audio).ToArray();
        }

        var published = Scores();
        // Two labels for each of two windows, the second of which starts halfway.
        Assert.Equal(4, published.Length);
        Assert.NotEqual(published, Scores(("NumMels", 6)));
        Assert.NotEqual(published, Scores(("FMin", 60)));
        Assert.NotEqual(published, Scores(("FMax", 400)));
    }
}

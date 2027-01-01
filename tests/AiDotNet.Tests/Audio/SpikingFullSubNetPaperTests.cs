using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Audio.Enhancement;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// Spiking-FullSubNet (Hao et al. 2024). The expected values come from the authors' code, github.com/haoxiangsnr/spiking-fullsubnet, in torch
/// (float64) with 33 frequencies and every parameter set to a formula of its name.
/// </summary>
public class SpikingFullSubNetPaperTests
{
    // Every 157th value of [2, 2, 33, 12]: at inference and in training, with shared and with separate gate weights.
    public static IEnumerable<object[]> Reference()
    {
        yield return new object[]
        {
            true,
            new[] { -0.07304177857368005, -0.4913636955666852, 0.045833370696582255, -2.137496980411612, -0.7031604554854336, 0.6796264209006484, -0.0873075786788462, 0.8548339707610139, -1.1256736154122566, -0.22144466010899103, 0.1761409767221683 },
            new[] { -0.07193300346854485, -1.2349532080002934, 0.359230572064137, -1.584487963691929, 1.3947493960061519, 0.6796264209006484, 0.33688048834852313, -0.14591822820523898, -1.2752791741106733, 0.43671657246843476, -0.3758789377584272 },
            984.7083333333333,
            new[] { 23.6093665405568, 0.4926651678407358, 5.91414854204135, 5.752706874368165 },
            new[] { 1.141600892773911, 2.1829626957539396, 1.0868674250504173 },
        };
        yield return new object[]
        {
            false,
            new[] { -0.2646552287676953, -0.5221430720867424, -0.09647159619226237, -0.983295966255771, -0.2882719998583374, 0.6796264209006484, 0.5400469081275068, 0.02556273057934997, -0.8662321845384704, -0.131076501956685, -0.05133492845969815 },
            new[] { 0.11155945766949044, -0.806603932365679, 0.19925207926103575, -1.5805614777685755, 0.2995816303956301, 0.6796264209006484, -0.04764731673255651, 0.26355167068502183, -1.8899209165433766, -0.2413438480105197, 0.15322773367790526 },
            2020.2916666666667,
            new[] { 0.005886980912280849, 0.2203590437171538, 13.003719182286689, 7.11979448190173 },
            new[] { 1.0373556244052609, 1.6636620576920016, 0.8254845271934923 },
        };
    }

    private static SpikingFullSubNet<double> Create(params (string Option, object Value)[] changes)
    {
        var options = BandSplitRNNReference.Changed(new SpikingFullSubNetOptions
        {
            FftSize = 64, HopLength = 16, FullBandHiddenSize = 12, SubBandHiddenSize = 10, BandEdges = new[] { 0, 8, 16, 32 },
            BandGroupSizes = new[] { 2, 4, 16 }, BandFilterFrames = new[] { 3, 2, 1 }, NumNeighborFrequencies = 3, SampleRate = 1000,
        }, changes);
        return new(new NeuralNetworkArchitecture<double>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins), options);
    }

    private static SpikingFullSubNetNetworkLayer<double> Network(SpikingFullSubNet<double> model)
        => Assert.IsType<SpikingFullSubNetNetworkLayer<double>>(Assert.Single(model.Layers));

    private static Tensor<double> Mixture(double shift, int batch = 2, int frames = 12)
    {
        var x = new Tensor<double>(new[] { batch, 2, 33, frames });
        for (int b = 0; b < batch; b++)
            for (int c = 0; c < 2; c++)
                for (int k = 0; k < 33; k++)
                    for (int t = 0; t < frames; t++)
                        x[b, c, k, t] = Math.Sin((0.3 * t * (b + 1)) + (0.7 * c) + (0.21 * k) + shift) + (0.2 * Math.Cos((1.3 * t * (c + 1)) - (0.4 * k)));
        return x;
    }

    private static double[] Weight(string name, int count)
    {
        bool gain = name.EndsWith("batchnorm.weight") || name.EndsWith("layer_norm.weight") || name.EndsWith("running_var");
        var values = BandSplitRNNReference.Weight(name, count, gain);
        return gain ? values : values.Select(v => v * (0.5 / 0.12)).ToArray();
    }

    /// <summary>Sets every weight of a network that has already run once. <paramref name="of"/> gives a torch tensor by name and size.</summary>
    internal static void Load(SpikingFullSubNetNetworkLayer<double> network, int fullLayers, Func<string, int, double[]> of)
    {
        void Set(Tensor<double> to, string name)
        {
            of(name, to.Length).AsSpan().CopyTo(to.AsWritableSpan());
            AiDotNetEngine.Current.InvalidatePersistentTensor(to);
        }

        int models = network.Norms.Count, layers = (network.Neurons.Count - fullLayers) / (models - 1);
        for (int m = 0; m < models; m++)
        {
            string name = m == 0 ? "fb_model" : $"sb_model.sb_models.{m - 1}";
            Set(network.Norms[m].GetTrainableParameters()[0], name + ".pre_layer_norm.weight");
            Set(network.Norms[m].GetTrainableParameters()[1], name + ".pre_layer_norm.bias");
            for (int i = 0; i < (m == 0 ? fullLayers : layers); i++)
            {
                var neurons = network.Neurons[m == 0 ? i : fullLayers + ((m - 1) * layers) + i];
                string cell = $"{name}.sequence_model.layers.{i}.cell.";
                Set(neurons.Weights[0], cell + "weight_ih");
                Set(neurons.Weights[1], cell + "weight_hh");
                Set(neurons.Weights[2], cell + "bias_ih");
                Set(neurons.Norm.GetTrainableParameters()[0], cell + "batchnorm.weight");
                Set(neurons.Norm.GetTrainableParameters()[1], cell + "batchnorm.bias");
                Set(neurons.Norm.GetRunningMean(), cell + "batchnorm.running_mean");
                Set(neurons.Norm.GetRunningVariance(), cell + "batchnorm.running_var");
            }

            // [in, out] here and [out, in] in torch.
            var kernel = network.Projections[m].GetTrainableParameters()[0];
            int inputs = kernel.Shape[0], outputs = kernel.Shape[1];
            var w = of(name + ".proj.weight", inputs * outputs);
            network.Projections[m].SetParameters(new Vector<double>(Enumerable.Range(0, w.Length).Select(k => w[((k % outputs) * inputs) + (k / outputs)])
                .Concat(of(name + ".proj.bias", outputs)).ToArray()));
        }
    }

    private static T[][] Snapshot<T>(SpikingFullSubNetNetworkLayer<T> network)
        => network.Norms.Select(l => l.GetParameters().ToArray())
            .Concat(network.Neurons.SelectMany(n => n.Weights.Select(w => w.ToArray()).Append(n.Norm.GetTrainableParameters()[0].ToArray()).Append(n.Norm.GetTrainableParameters()[1].ToArray())))
            .Concat(network.Projections.Select(l => l.GetParameters().ToArray())).ToArray();

    [Theory]
    [MemberData(nameof(Reference))]
    public void Network_MatchesTheReference(bool shared, double[] inference, double[] training, double operations, double[] gradientNorms, double[] variance)
    {
        using var model = Create(("ShareGateWeights", shared));
        var input = Mixture(0);
        model.Predict(input);   // sizes the lazy layers
        var network = Network(model);
        Load(network, 2, Weight);

        var clean = model.Predict(input);
        Assert.Equal(new[] { 2, 2, 33, 12 }, clean.Shape.ToArray());
        for (int k = 0; k < inference.Length; k++) Assert.InRange(clean.ToArray()[k * 157] - inference[k], -1e-7, 1e-7);

        network.SetTrainingMode(true);
        var engine = AiDotNetEngine.Current;
        var sources = new[]
        {
            network.Neurons[0].Weights[0], network.Neurons[1].Weights[1], network.Neurons[2].Weights[2], network.Norms[2].GetTrainableParameters()[0],
        };
        using var tape = new GradientTape<double>();
        var output = network.Forward(input);
        var spikes = network.TakeOperations();
        Assert.NotNull(spikes);
        Assert.Null(network.TakeOperations());
        var loss = engine.TensorAdd(
            engine.ReduceSum(engine.Reshape(engine.TensorMultiply(output, Mixture(1.3)), new[] { output.Length }), new[] { 0 }, keepDims: false),
            engine.TensorMultiplyScalar(spikes, 1e-3));
        var gradients = tape.ComputeGradients(loss, sources: sources);

        for (int k = 0; k < training.Length; k++) Assert.InRange(output.ToArray()[k * 157] - training[k], -1e-7, 1e-7);
        Assert.Equal(operations, spikes.ToArray()[0], 6);
        for (int k = 0; k < sources.Length; k++)
        {
            double actualNorm = Math.Sqrt(gradients[sources[k]].ToArray().Sum(g => g * g));
            double tol = Math.Max(1e-7, 1e-6 * gradientNorms[k]);
            Assert.InRange(actualNorm - gradientNorms[k], -tol, tol);
        }
        for (int k = 0; k < variance.Length; k++) Assert.Equal(variance[k], network.Neurons[1].Norm.GetRunningVariance().ToArray()[k], 7);
    }

    [Fact]
    public void TrainingLoss_MatchesTheReference()
    {
        const int samples = 128 * 30;
        Tensor<double> Recordings(int s) => new(Enumerable.Range(0, 2 * samples).Select(i =>
        {
            int b = i / samples, t = i % samples;
            return Math.Sin((0.05 * (s + 1) * t) + b) + (0.4 * Math.Sin(0.00007 * (s + 1) * t * t)) + (0.2 * Math.Sin((2.1 * t) + s));
        }).ToArray(), new[] { 2, 1, samples });

        Assert.Equal(14.105028923362635, new SpikingFullSubNetLoss<double>(512, 128).Compare(Recordings(0), Recordings(1)).ToArray()[0], 6);
    }

    [Fact]
    public void DefaultNetwork_HasTheReleasedSize()
    {
        var o = new SpikingFullSubNetOptions();
        Assert.Equal((512, 128, 257, 64, 320, 2, 224, 2, 15), (o.FftSize, o.HopLength, o.NumFreqBins, o.FullBandInputSize, o.FullBandHiddenSize,
            o.NumFullBandLayers, o.SubBandHiddenSize, o.NumSubBandLayers, o.NumNeighborFrequencies));
        Assert.Equal(new[] { 0, 32, 128, 256 }, o.BandEdges);
        Assert.Equal(new[] { 8, 32, 64 }, o.BandGroupSizes);
        Assert.Equal(new[] { 5, 3, 1 }, o.BandFilterFrames);
        using var model = new SpikingFullSubNet<float>(new NeuralNetworkArchitecture<float>(inputFeatures: 257, outputSize: 257), o);
        model.Predict(new Tensor<float>(new[] { 1, 2, 257, 1 }));
        Assert.Equal(965220, Snapshot(Assert.IsType<SpikingFullSubNetNetworkLayer<float>>(Assert.Single(model.Layers))).Sum(t => (long)t.Length));
    }

    [Theory]
    [InlineData(64)]
    [InlineData(100)]
    [InlineData(400)]
    [InlineData(1024)]
    public void Bands_FollowTheTransform(int fft)
    {
        var options = new SpikingFullSubNetOptions { FftSize = fft, HopLength = fft / 4, FullBandHiddenSize = 4, SubBandHiddenSize = 4 };
        using var model = new SpikingFullSubNet<float>(new NeuralNetworkArchitecture<float>(inputFeatures: (fft / 2) + 1, outputSize: (fft / 2) + 1), options);
        Assert.Equal(new[] { 1, 2, (fft / 2) + 1, 2 }, model.Predict(new Tensor<float>(new[] { 1, 2, (fft / 2) + 1, 2 })).Shape.ToArray());
    }

    [Theory]
    [InlineData(true, 1)]
    [InlineData(true, 2)]
    [InlineData(false, 2)]
    public void Training_UpdatesEveryTensor(bool shared, int batch)
    {
        using var model = Create(("Seed", 3), ("ShareGateWeights", shared));
        model.Predict(Mixture(0, batch));
        var before = Snapshot(Network(model));

        for (int i = 0; i < 3; i++) model.Train(Mixture(0, batch), Mixture(1.3, batch));

        var after = Snapshot(Network(model));
        Assert.All(after, t => Assert.All(t, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v))));
        for (int l = 0; l < before.Length; l++) Assert.False(before[l].SequenceEqual(after[l]), $"tensor {l} did not train");
    }

    [Fact]
    public void SynapticOperationWeight_MakesTheNeuronsFireLess()
    {
        double Operations(double weight)
        {
            using var model = Create(("Seed", 3), ("SynapticOperationWeight", weight), ("LearningRate", 0.01));
            for (int i = 0; i < 20; i++) model.Train(Mixture(0), Mixture(1.3));
            Network(model).SetTrainingMode(true);
            Network(model).Forward(Mixture(0));
            return Assert.IsType<Tensor<double>>(Network(model).TakeOperations()).ToArray()[0];
        }

        Assert.InRange(Operations(1), 0, 0.9 * Operations(0));
    }

    [Fact]
    public void SpikingThreshold_QuietsTheNeurons()
    {
        double Operations(double threshold)
        {
            using var model = Create(("Seed", 3), ("SpikingThreshold", threshold));
            Network(model).SetTrainingMode(true);
            Network(model).Forward(Mixture(0));
            return Assert.IsType<Tensor<double>>(Network(model).TakeOperations()).ToArray()[0];
        }

        Assert.InRange(Operations(1), 0, 0.7 * Operations(0));
    }

    [Fact]
    public void Copies_GiveTheSameResult()
    {
        using var model = Create(("ShareGateWeights", false), ("Seed", 3));
        model.Train(Mixture(0), Mixture(1.3));   // moves the batch statistics too
        var expected = model.Predict(Mixture(0)).ToArray();
        using var copy = Assert.IsType<SpikingFullSubNet<double>>(model.DeepCopy());
        Assert.Equal(expected, copy.Predict(Mixture(0)).ToArray());
    }

    [Fact]
    public void AudioOptions_ChangeTheEnhancement()
    {
        double[] Enhanced(params (string Option, object Value)[] changes)
        {
            using var model = Create(changes.Append(("Seed", (object)5)).ToArray());
            var clean = model.Enhance(BandSplitRNNReference.Recording(405));
            Assert.Equal(new[] { 405 }, clean.Shape.ToArray());
            return clean.ToArray();
        }

        var expected = Enhanced();
        Assert.Equal(expected, Enhanced());
        Assert.NotEqual(expected, Enhanced(("HopLength", 8)));
        Assert.NotEqual(expected, Enhanced(("EnhancementStrength", 0.5)));
    }

    [Fact]
    public void StrengthAndNoiseProfile_ChangeTheResult()
    {
        using var model = Create();
        SpectrumEnhancerSizes.AssertStrengthAndProfile(model);
    }

    [Fact]
    public void ShortRecordings_KeepTheirLength()
    {
        using var model = Create();
        foreach (int samples in new[] { 1, 20, 33 })
        {
            var clean = model.Enhance(BandSplitRNNReference.Recording(samples));
            Assert.Equal(samples, clean.Length);
            Assert.All(clean.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        }
    }

    [Fact]
    public void BandsThatDoNotFit_AreRefused()
    {
        Assert.Throws<ArgumentException>(() => Create(("BandGroupSizes", new[] { 3, 4, 16 })));
        Assert.Throws<ArgumentException>(() => Create(("BandFilterFrames", new[] { 3, 2 })));
        Assert.Throws<ArgumentException>(() => Create(("NumNeighborFrequencies", 32)));
        Assert.Throws<ArgumentOutOfRangeException>(() => Create(("FullBandInputSize", 7)));
    }

    [Fact]
    public void SampleRate_SetsHowMuchAStreamRemembers()
    {
        double[] Second(int rate)
        {
            using var model = Create(("Seed", 5), ("SampleRate", rate));
            var recording = BandSplitRNNReference.Recording(2400).ToArray();
            Tensor<double> Part(int start) => new(recording.Skip(start).Take(1200).ToArray(), new[] { 1200 });
            model.ProcessChunk(Part(0));
            return model.ProcessChunk(Part(1200)).ToArray();
        }

        var (brief, whole) = (Second(40), Second(16000));
        Assert.Equal(1200, whole.Length);
        Assert.Equal(1200, brief.Length);
        Assert.NotEqual(whole, brief);
    }
}

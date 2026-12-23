using System;
using System.Linq;
using AiDotNet.Audio.Classification;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// The convolutional recurrent sound event detector (Cakir et al. 2017). The paper has no released code: the expected values come from its equations
/// written in PyTorch (float64) with two convolutional layers and every parameter set to a formula of its name.
/// </summary>
public class CRNNEventDetectorPaperTests
{
    internal static CRNNEventDetector<double> Create(params (string Option, object Value)[] changes) => new(
        new NeuralNetworkArchitecture<double>(inputFeatures: 20, outputSize: 2),
        BandSplitRNNReference.Changed(new CRNNEventDetectorOptions
        {
            NumMels = 20, CNNChannels = [3, 4], PoolSizes = [5, 4], RNNHiddenSize = 5, DropoutRate = 0, CustomLabels = ["Dog", "Siren"],
        }, changes));

    private static Tensor<double> Input(int frames = 6)
    {
        var x = new Tensor<double>(new[] { 2, frames, 20 });
        for (int b = 0; b < 2; b++)
            for (int i = 0; i < frames; i++)
                for (int j = 0; j < 20; j++) x[b, i, j] = Math.Sin((0.3 * i * (b + 1)) + (0.7 * j) + b) + (0.4 * Math.Cos((0.21 * i * j) + b));
        return x;
    }

    private static Tensor<double> Events()
    {
        var y = new Tensor<double>(new[] { 2, 6, 2 });
        for (int k = 0; k < y.Length; k++) y.SetFlat(k, ((k / 12) + (k / 2 % 6) + (k % 2)) % 3 == 0 ? 1 : 0);
        return y;
    }

    private static void SetWeights(CRNNEventDetector<double> model)
    {
        void Set(Tensor<double> target, string name, double offset = 0, bool transposed = false)
        {
            var values = BandSplitRNNReference.Weight(name, target.Length, false).Select(v => offset + (5 * v)).ToArray();
            int columns = target.Shape[0], rows = target.Length / columns;
            for (int k = 0; k < values.Length; k++) target.SetFlat(k, values[transposed ? (k % rows * columns) + (k / rows) : k]);
            AiDotNetEngine.Current.InvalidatePersistentTensor(target);
        }

        int block = 0;
        foreach (var layer in model.Layers)
        {
            switch (layer)
            {
                case ConvolutionalLayer<double> conv:
                    Set(conv.GetFilters(), $"conv{block}.weight");
                    Set(conv.GetBiases()!, $"conv{block}.bias");
                    break;
                case BatchNormalizationLayer<double> norm:
                    Set(norm.GetGamma(), $"norm{block}.gain", offset: 1);
                    Set(norm.GetBeta(), $"norm{block++}.shift");
                    break;
                case GRULayer<double> gru:
                    var names = new[] { "Wz", "Wr", "Wh", "Uz", "Ur", "Uh", "bz", "br", "bh" };
                    var weights = gru.GetTrainableParameters();
                    for (int k = 0; k < names.Length; k++) Set(weights[k], "gru." + names[k]);
                    break;
            }
        }

        var output = ((LayerBase<double>)model.Layers[^1]).GetTrainableParameters();
        Set(output[0], "out.weight", transposed: output[0].Shape[0] == 5);
        Set(output[1], "out.bias");
    }

    [Fact]
    public void LogitsLossAndGradients_MatchTheReference()
    {
        double[] expected =
        {
            0.9001264951014414, 0.032395835527810515, 1.1044502023579885, 0.1259994137796467, 1.0606294352229848, 0.26536020003362026, 1.1082569363095296, 0.31238408526099576,
            1.1274848889483613, 0.2624235159698603, 1.1760889731931679, 0.2097288825830438, 0.9263929773377126, -0.0673303756462442, 1.0760624825187781, -0.032176751941409565,
            1.048190318974966, 0.2900540086825601, 1.1085608015952828, 0.30261717435228697, 1.1826941550959198, 0.20621672359087292, 0.9489895067670958, 0.06619875966258482,
        };
        using var model = Create();
        model.Predict(Input());
        SetWeights(model);
        model.SetTrainingMode(true);
        using var tape = new GradientTape<double>();
        var logits = model.ForwardForTraining(Input());
        Assert.Equal(new[] { 2, 6, 2 }, logits.Shape.ToArray());
        for (int k = 0; k < expected.Length; k++) Assert.InRange(logits.ToArray()[k] - expected[k], -1e-10, 1e-10);
        var loss = new BinaryCrossEntropyWithLogitsLoss<double>().ComputeTapeLoss(logits, Events());
        Assert.InRange(loss[0] - 0.8770865521935578, -1e-10, 1e-10);
        var gru = model.Layers.OfType<GRULayer<double>>().Single().GetTrainableParameters();
        var filters = model.Layers.OfType<ConvolutionalLayer<double>>().Select(c => c.GetFilters()).ToArray();
        var sources = new[] { filters[0], filters[1], gru[5], gru[0] };
        double[] norms = { 0.07247473839378323, 0.06236125604069038, 0.01720869248032156, 0.06547072931207251 };
        var gradients = tape.ComputeGradients(loss, sources: sources);
        for (int i = 0; i < sources.Length; i++)
            Assert.InRange(Math.Sqrt(gradients[sources[i]].ToArray().Sum(g => g * g)) / norms[i], 1 - 1e-8, 1 + 1e-8);
    }

    [Fact]
    public void Defaults_AreThePublishedModel()
    {
        var o = new CRNNEventDetectorOptions();
        Assert.Equal(new[] { 256, 256, 256 }, o.CNNChannels);
        Assert.Equal(new[] { 5, 4, 2 }, o.PoolSizes);
        Assert.Equal((5, 256, 1, false), (o.CNNKernelSize, o.RNNHiddenSize, o.NumRNNLayers, o.Bidirectional));
        Assert.Equal((0.25, 0.5, 1e-3), (o.DropoutRate, o.Threshold, o.LearningRate));
        // Frames of 40 ms that overlap by half, 40 bands up to the Nyquist rate.
        Assert.Equal((44100, 1764, 882, 40, 0, 22050), (o.SampleRate, o.FftSize, o.HopLength, o.NumMels, o.FMin, o.FMax));
        // The paper counts 3.6 million for the synthetic set's 16 classes.
        using var model = new CRNNEventDetector<float>(new NeuralNetworkArchitecture<float>(inputFeatures: 40, outputSize: 16),
            new CRNNEventDetectorOptions { CustomLabels = Enumerable.Range(0, 16).Select(i => $"Event {i}").ToArray() });
        model.Predict(new Tensor<float>(new[] { 1, 4, 40 }));
        Assert.InRange(model.Layers.Sum(l => ((LayerBase<float>)l).GetTrainableParameters().Sum(p => (long)p.Length)), 3_550_000, 3_750_000);
        // A second of sound: 51 frames around its samples.
        Assert.Equal(16, model.GetEventProbabilities(new Tensor<float>(new[] { 44100 })).Shape[^1]);
    }

    [Fact]
    public void RecurrentDropout_KeepsItsChoiceAlongTheSequence()
    {
        using var model = Create(("DropoutRate", 0.5), ("Seed", 3));
        model.Predict(Input());
        // Everything before the last dropout is silent except for the output layer, which passes the first of the units on.
        var gru = model.Layers.OfType<GRULayer<double>>().Single().GetTrainableParameters();
        foreach (var weight in gru) weight.Fill(0);
        gru[8].Fill(1);
        gru[6].Fill(-50);
        var output = ((LayerBase<double>)model.Layers[^1]).GetTrainableParameters();
        output[0].Fill(1);
        output[1].Fill(0);
        model.SetTrainingMode(true);
        var values = Enumerable.Range(0, 8).Select(_ => model.ForwardForTraining(Input(12)).ToArray()).ToArray();
        // Every unit has the same constant output, so a mask that changed from frame to frame would show.
        foreach (var run in values)
            for (int b = 0; b < 2; b++)
                for (int t = 1; t < 12; t++) Assert.Equal(run[b * 24], run[(b * 24) + (2 * t)], 9);
        Assert.True(values.Select(v => Math.Round(v[0], 6)).Distinct().Count() > 1);
    }

    [Fact]
    public void Training_LearnsTheEvents()
    {
        using var model = Create(("Seed", 3), ("LearningRate", 1e-2));
        double Loss() => new BinaryCrossEntropyWithLogitsLoss<double>().ComputeTapeLoss(model.ForwardForTraining(Input()), Events())[0];
        double first = Loss();
        for (int i = 0; i < 150; i++) model.Train(Input(), Events());
        double last = Loss();
        Assert.True(last < 0.5 * first, $"{first} to {last}");
        using var copy = Assert.IsType<CRNNEventDetector<double>>(model.DeepCopy());
        Assert.Equal(model.Predict(Input()).ToArray(), copy.Predict(Input()).ToArray());
    }
}

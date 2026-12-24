using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.NeuralNetworks;

/// <summary>
/// <see cref="BidirectionalLayer{T}"/> around a GRU, an LSTM and a recurrent layer against torch's bidirectional networks with
/// the same weights: the output, and the loss and updated weights of a training step
/// (tools/reference-data/bidirectional_layer_reference.py). Each sample's result depends on that sample alone.
/// </summary>
public class BidirectionalLayerReferenceTests
{
    private const int Hidden = 3;
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(FixturePath())));

    private static string FixturePath()
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "bidirectional_layer_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        return Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), relative);
    }

    private static JToken Get(JToken parent, string name) => parent[name] ?? throw new InvalidDataException($"The fixture has no '{name}'.");

    private static double[] Values(JToken token) => token.Select(value => (double)value).ToArray();

    private static int[] Shape(JToken token) => token.Select(value => (int)value).ToArray();

    private static void Same(IReadOnlyList<double> expected, IReadOnlyList<double> actual, string what)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) < 1e-10, $"{what}[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
    }

    private static Tensor<double> Input(string name)
    {
        var data = Get(Fixture.Value, name);
        return new Tensor<double>(Values(Get(data, "input")), Shape(Get(data, "input_shape")));
    }

    // torch's weights in both directions, and zeros for the biases torch's cells do not have here.
    private static BidirectionalLayer<double> Layer(string name, bool merge)
    {
        LayerBase<double> inner = name switch
        {
            "gru_final" => new GRULayer<double>(Hidden),
            "gru" => new GRULayer<double>(Hidden, returnSequences: true),
            "lstm" => new LSTMLayer<double>(Hidden),
            _ => new RecurrentLayer<double>(Hidden),
        };
        var layer = new BidirectionalLayer<double>(inner, merge, (IActivationFunction<double>?)new IdentityActivation<double>());
        layer.SetTrainingMode(false);
        layer.Forward(Input(name));   // creates the weights
        var parameters = new Vector<double>((int)layer.ParameterCount);
        var weights = Get(Get(Fixture.Value, name), "weights").Select(Values).ToArray();
        for (int d = 0; d < 2; d++)
            for (int i = 0; i < weights[d].Length; i++) parameters[d * (parameters.Length / 2) + i] = weights[d][i];
        layer.SetParameters(parameters);
        layer.ResetState();
        return layer;
    }

    [Theory]
    [InlineData("gru_final", true)]
    [InlineData("gru_final", false)]
    [InlineData("gru", true)]
    [InlineData("gru", false)]
    [InlineData("lstm", true)]
    [InlineData("lstm", false)]
    [InlineData("rnn", true)]
    [InlineData("rnn", false)]
    public void OutputAndOneStep_MatchTorch(string name, bool merge)
    {
        var expected = Get(Get(Fixture.Value, name), merge ? "sum" : "stack");
        var layer = Layer(name, merge);
        var output = layer.Forward(Input(name));
        Assert.Equal(Shape(Get(expected, "shape")), output.Shape.ToArray());
        Same(Values(Get(expected, "output")), output.ToArray(), "output");

        layer = Layer(name, merge);
        layer.SetTrainingMode(true);
        var engine = AiDotNetEngine.Current;
        var target = new Tensor<double>(Values(Get(expected, "target")), Shape(Get(expected, "shape")));
        var weights = TapeTrainingStep<double>.CollectParameters(new ILayer<double>[] { layer }, structureVersion: -1);
        double rate = (double)Get(Fixture.Value, "learning_rate");
        using (var tape = new GradientTape<double>())
        {
            var difference = engine.TensorSubtract(layer.Forward(Input(name)), target);
            var loss = engine.TensorMultiplyScalar(engine.ReduceSum(engine.TensorMultiply(difference, difference),
                Enumerable.Range(0, difference.Rank).ToArray(), keepDims: false), 1.0 / difference.Length);
            Assert.Equal((double)Get(expected, "loss"), loss.ToArray()[0], 10);
            var gradients = tape.ComputeGradients(loss, weights.ToArray());
            foreach (var weight in weights)
                for (int i = 0; i < weight.Length; i++) weight[i] -= rate * gradients[weight][i];
        }

        var updated = Get(expected, "updated").Select(Values).ToArray();
        var trained = layer.GetParameters().ToArray();
        for (int d = 0; d < 2; d++)
            Same(updated[d], trained.Skip(d * (trained.Length / 2)).Take(updated[d].Length).ToArray(), d == 0 ? "forward weights" : "backward weights");
    }

    [Theory]
    [InlineData("gru_final", true)]
    [InlineData("gru_final", false)]
    [InlineData("gru", true)]
    [InlineData("gru", false)]
    [InlineData("lstm", true)]
    [InlineData("lstm", false)]
    [InlineData("rnn", true)]
    [InlineData("rnn", false)]
    public void ASample_IsReadAsWhenItIsAlone_AndMovesWithItsRow(string name, bool merge)
    {
        var engine = AiDotNetEngine.Current;
        var layer = Layer(name, merge);
        var input = Input(name);
        int batchAxis = name == "rnn" ? 1 : 0, outputAxis = batchAxis + (merge ? 0 : 1);

        Tensor<double> Read(Tensor<double> samples)
        {
            layer.ResetState();
            return layer.Forward(samples);
        }

        var all = Read(input);
        int batch = input.Shape[batchAxis];
        for (int b = 0; b < batch; b++)
        {
            var one = engine.TensorNarrow(input, batchAxis, b, 1).Contiguous();
            var expected = engine.TensorNarrow(all, outputAxis, b, 1).Contiguous().ToArray();
            Same(expected, Read(one).ToArray(), $"sample {b}");
            // The same sample without a batch axis.
            var single = engine.Reshape(one, new[] { input.Shape[1 - batchAxis], input.Shape[2] });
            Same(expected, Read(single).ToArray(), $"unbatched sample {b}");
        }

        var turned = Read(engine.TensorFlip(input, new[] { batchAxis }));
        Same(engine.TensorFlip(all, new[] { outputAxis }).ToArray(), turned.ToArray(), "samples in reverse order");
    }

    [Theory]
    [InlineData("gru_final")]
    [InlineData("gru")]
    [InlineData("lstm")]
    public void SeveralBatchAxes_AreReadAsOne(string name)
    {
        var engine = AiDotNetEngine.Current;
        var layer = Layer(name, merge: true);
        var input = Input(name);
        var expected = layer.Forward(input).ToArray();
        layer.ResetState();
        var shape = input.Shape.ToArray();
        Same(expected, layer.Forward(engine.Reshape(input, new[] { 1, shape[0], shape[1], shape[2] })).ToArray(), "output");
    }

    [Fact]
    public void AGruClassifier_PredictsEachRowOfABatchAsWhenItIsAlone()
    {
        const int batch = 4, steps = 5, features = 3;
        var random = new Random(11);
        var values = Enumerable.Range(0, batch * steps * features).Select(_ => random.NextDouble() * 2 - 1).ToArray();
        using var model = new GRUNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.TwoDimensional,
            NeuralNetworkTaskType.SequenceClassification, NetworkComplexity.Medium, inputHeight: steps, inputWidth: features, outputSize: 2));
        var all = model.Predict(new Tensor<double>(values, new[] { batch, steps, features })).ToArray();
        for (int b = 0; b < batch; b++)
        {
            var row = new Tensor<double>(values.Skip(b * steps * features).Take(steps * features).ToArray(), new[] { 1, steps, features });
            Same(all.Skip(b * 2).Take(2).ToArray(), model.Predict(row).ToArray(), $"row {b}");
        }
    }
}

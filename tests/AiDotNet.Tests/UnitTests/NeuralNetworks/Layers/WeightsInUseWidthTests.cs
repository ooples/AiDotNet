using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Exceptions;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers;

/// <summary>
/// An input of another width must not change weights that were trained, loaded or given. Dense layers cut or extended them
/// and answered: after one row with a feature too few, a trained network answered its correct rows differently.
/// </summary>
public class WeightsInUseWidthTests
{
    private const int Own = 4;

    [Theory]
    [InlineData("Dense", 3, false)]
    [InlineData("Dense", 5, false)]
    [InlineData("Dense", 3, true)]
    [InlineData("Dense", 5, true)]
    [InlineData("FeedForward", 3, false)]
    [InlineData("FeedForward", 5, false)]
    [InlineData("FeedForward", 3, true)]
    [InlineData("FeedForward", 5, true)]
    public void UsedLayer_RefusesAnotherWidth_AndKeepsItsWeights(string kind, int width, bool training)
    {
        var layer = Layer(kind);
        layer.SetTrainingMode(training);
        var expected = layer.Forward(Input(1, 2, Own)).ToArray();
        CheckRefuses(layer, width, expected);
    }

    [Theory]
    [InlineData("Dense")]
    [InlineData("FeedForward")]
    public void GivenOrCopiedWeights_AreInUseWithoutAnInput(string kind)
    {
        var layer = Layer(kind);
        layer.ResolveShapesOnly(new[] { 1, Own });
        layer.SetParameters(new Vector<double>(layer.GetParameters().ToArray().Select((_, i) => 0.01 * (i + 1)).ToArray()));
        var copy = Assert.IsAssignableFrom<LayerBase<double>>(layer.Clone());
        foreach (var given in new[] { layer, copy })
            foreach (int width in new[] { 3, 5 })
            {
                var weights = given.GetParameters().ToArray();
                Assert.Throws<TensorShapeMismatchException>(() => given.Forward(Input(1, 2, width)));
                Assert.Equal(weights, given.GetParameters().ToArray());
            }
    }

    /// <summary>Weights given to a layer are given to the layers inside it too.</summary>
    [Fact]
    public void GivenWeights_AreInUseInNestedLayers()
    {
        var layer = new TransformerEncoderLayer<double>(2, 8, 4);
        layer.ResolveShapesOnly(new[] { 1, 3, 4 });
        layer.SetParameters(layer.GetParameters());

        var nested = Nested(layer).Where(inner => inner.GetParameters().Length > 0).ToList();
        Assert.NotEmpty(nested);
        Assert.All(nested, inner => Assert.True(inner.WeightsInUse, inner.GetType().Name));

        static System.Collections.Generic.IEnumerable<LayerBase<double>> Nested(LayerBase<double> parent)
            => parent.GetSubLayers().OfType<LayerBase<double>>().SelectMany(inner => Nested(inner).Prepend(inner));
    }

    /// <summary>Counting or reading weights is not using them: the first input still decides the width.</summary>
    [Theory]
    [InlineData("Dense", 3)]
    [InlineData("Dense", 5)]
    [InlineData("FeedForward", 3)]
    [InlineData("FeedForward", 5)]
    public void UnusedLayer_SizesItselfOnItsFirstInput(string kind, int width)
    {
        var layer = Layer(kind);
        layer.ResolveShapesOnly(new[] { 1, Own });
        Assert.Equal((Own + 1) * 2, layer.GetParameters().Length);
        Assert.Equal(4, layer.Forward(Input(1, 2, width)).Length);
        Assert.Equal((width + 1) * 2, layer.GetParameters().Length);
    }

    [Theory]
    [InlineData(3)]
    [InlineData(5)]
    public void TrainedNetwork_KeepsWeightsAndAnswers(int width)
    {
        using var network = Trained();
        using var copy = (NeuralNetworkBase<double>)network.DeepCopy();
        using var loaded = Network();
        loaded.Deserialize(network.Serialize());
        loaded.SetTrainingMode(false);
        var row = Input(7, 1, Own);
        var expected = network.Predict(row).ToArray();
        foreach (var each in new[] { network, copy, loaded })
        {
            var weights = each.GetParameters().ToArray();
            Assert.Equal(expected, each.Predict(row).ToArray());
            Assert.Throws<TensorShapeMismatchException>(() => each.Predict(Input(8, 1, width)));
            Assert.Throws<TensorShapeMismatchException>(() => each.Predict(Input(8, width)));
            Assert.Throws<TensorShapeMismatchException>(() => each.Train(Input(8, 3, width), Input(9, 3, 1)));
            each.SetTrainingMode(false);
            Assert.Equal(weights, each.GetParameters().ToArray());
            Assert.Equal(expected, each.Predict(row).ToArray());
        }
    }

    /// <summary>A refused batch in the middle leaves the batches after it as they would have been without it.</summary>
    [Theory]
    [InlineData(3)]
    [InlineData(5)]
    public void AWrongBatchBetweenOthers_ChangesNothing(int width)
    {
        using var network = Trained();
        // Trained alike from the same seed; a copy would start its optimizer anew.
        using var other = Trained();
        Assert.Equal(other.GetParameters().ToArray(), network.GetParameters().ToArray());
        foreach (var (each, wrong) in new[] { (network, true), (other, false) })
        {
            for (int batch = 0; batch < 4; batch++)
            {
                each.Train(Input(20 + batch, 6, Own), Input(30 + batch, 6, 1));
                if (wrong && batch == 1)
                    Assert.Throws<TensorShapeMismatchException>(() => each.Train(Input(40, 6, width), Input(41, 6, 1)));
            }

            each.SetTrainingMode(false);
        }

        Assert.Equal(other.GetParameters().ToArray(), network.GetParameters().ToArray());
        Assert.Equal(other.Predict(Input(7, 5, Own)).ToArray(), network.Predict(Input(7, 5, Own)).ToArray());
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task BuiltModel_RefusesAnotherWidth_AndAnswersAsBefore(bool compiled)
    {
        var network = Network();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(Input(1, 16, Own), Input(2, 16, 1)))
            .ConfigureModel(network)
            .ConfigureJitCompilation(compiled ? JitCompilationConfig.Default : JitCompilationConfig.Disabled)
            .BuildAsync();
        var row = Input(7, 1, Own);
        var expected = result.Predict(row).ToArray();
        foreach (int width in new[] { 3, 5 })
        {
            Assert.Throws<TensorShapeMismatchException>(() => result.Predict(Input(8, 1, width)));
            Assert.Equal(expected, result.Predict(row).ToArray());
        }
    }

    [Theory]
    [InlineData(3)]
    [InlineData(5)]
    public void PretrainedBoltzmannMachine_RefusesAnotherWidth(int width)
    {
        using var machine = new DeepBoltzmannMachine<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: Own, outputSize: Own));
        // Its own reconstruction runs on weights outside the layers.
        var reconstruct = typeof(DeepBoltzmannMachine<double>).GetMethod("Reconstruct",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic) ?? throw new InvalidOperationException("Reconstruct is missing.");
        double[] Answer(Tensor<double> input) =>
            Assert.IsType<Tensor<double>>(reconstruct.Invoke(machine, new object[] { input })).ToArray();
        var expected = Answer(Input(7, 1, Own));
        var error = Assert.Throws<System.Reflection.TargetInvocationException>(() => Answer(Input(8, 1, width)));
        Assert.IsType<TensorShapeMismatchException>(error.InnerException);
        Assert.Equal(expected, Answer(Input(7, 1, Own)));
    }

    private static void CheckRefuses(LayerBase<double> layer, int width, double[] expected)
    {
        var weights = layer.GetParameters().ToArray();
        var error = Assert.Throws<TensorShapeMismatchException>(() => layer.Forward(Input(2, 2, width)));
        Assert.Contains($"[{Own}]", error.Message, StringComparison.Ordinal);
        Assert.Contains($"[{width}]", error.Message, StringComparison.Ordinal);
        Assert.Contains($"read {Own} input columns, but this input has {width}", error.Message, StringComparison.Ordinal);
        Assert.Equal(weights, layer.GetParameters().ToArray());
        Assert.Equal(expected, layer.Forward(Input(1, 2, Own)).ToArray());
    }

    private static LayerBase<double> Layer(string kind)
    {
        IActivationFunction<double> tanh = new TanhActivation<double>();
        return kind == "Dense" ? new DenseLayer<double>(2, tanh) : new FeedForwardLayer<double>(2, tanh);
    }

    private static NeuralNetwork<double> Network() => new(new NeuralNetworkArchitecture<double>(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: Own, outputSize: 1) { RandomSeed = 11 });

    private static NeuralNetwork<double> Trained()
    {
        var network = Network();
        for (int step = 0; step < 5; step++) network.Train(Input(step, 8, Own), Input(100 + step, 8, 1));
        network.SetTrainingMode(false);
        return network;
    }

    private static Tensor<double> Input(int seed, params int[] shape)
    {
        var random = new Random(seed);
        return new Tensor<double>(shape, new Vector<double>(
            Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => random.NextDouble()).ToArray()));
    }
}

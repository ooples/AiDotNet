using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.NeuralNetworks;

public class RadialBasisFunctionNetworkTests : NeuralNetworkModelTestBase<float>
{
    protected override int[] InputShape => [128];
    protected override int[] OutputShape => [1];

    protected override INeuralNetworkModel<float> CreateNetwork()
        => new RadialBasisFunctionNetwork<float>();

    [Theory]
    [InlineData(3, false)]
    [InlineData(8, true)]
    [InlineData(128, false)]
    public void LoadingTheModelPreservesFittedCentersAcrossPredictionAndATrainingForward(int dimensions, bool optIn)
    {
        RadialBasisFunctionNetwork<float> Create() => new(
            new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: dimensions, outputSize: 1),
            options: new RadialBasisFunctionNetworkOptions { UseTrainingExamplesAsCenters = optIn });
        using var source = Create();
        var input = new Tensor<float>(Enumerable.Range(1, dimensions).Select(i => 0.01f * i).ToArray(),
            new[] { 1, dimensions });
        source.Train(input, new Tensor<float>(new[] { 0.5f }, new[] { 1, 1 }));
        var fitted = Assert.Single(source.Layers.OfType<RBFLayer<float>>()).GetParameters().ToArray();
        using var saved = new System.IO.MemoryStream();
        source.SaveState(saved);
        saved.Position = 0;
        using var restored = Create();
        restored.LoadState(saved);
        var layer = Assert.Single(restored.Layers.OfType<RBFLayer<float>>());
        var other = new Tensor<float>(Enumerable.Range(1, dimensions).Select(i => -0.01f * i).ToArray(),
            new[] { 1, dimensions });
        Assert.Equal(source.Predict(other).GetFlat(0), restored.Predict(other).GetFlat(0), 5);
        Assert.Equal(fitted, layer.GetParameters().ToArray());
        restored.SetTrainingMode(true);
        layer.Forward(other);
        Assert.Equal(fitted, layer.GetParameters().ToArray());
    }

    [Fact]
    public void IndependentCentersRespondAtTheStandardizedInputScale()
    {
        const int dimensions = 128;
        using var network = new RadialBasisFunctionNetwork<float>(new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: dimensions, outputSize: 1)
            { RandomSeed = 1337 });
        var layer = Assert.Single(network.Layers.OfType<RBFLayer<float>>());
        var before = layer.GetParameters().ToArray();
        var input = new Tensor<float>(Enumerable.Range(0, dimensions).Select(i => i % 2 == 0 ? 1f : -1f).ToArray(),
            new[] { 1, dimensions });
        network.Predict(input);
        Assert.Equal(before, layer.GetParameters().ToArray());

        var responses = layer.Forward(input).ToArray();
        for (int center = 0; center < responses.Length; center++)
        {
            double squared = 0;
            for (int j = 0; j < dimensions; j++)
            {
                double delta = input.GetFlat(j) - before[center * dimensions + j];
                squared += delta * delta;
            }
            double expected = Math.Exp(-squared / (2 * dimensions));
            Assert.InRange(responses[center], 0.01f, 0.99f);
            Assert.InRange(Math.Abs(responses[center] - expected), 0, 1e-5);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void OnlyAnExplicitOptInTakesCentersFromTrainingRows(bool useTrainingExamples)
    {
        const int dimensions = 8;
        using var network = new RadialBasisFunctionNetwork<float>(
            new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: dimensions, outputSize: 1) { RandomSeed = 1337 },
            options: new RadialBasisFunctionNetworkOptions { UseTrainingExamplesAsCenters = useTrainingExamples });
        var layer = Assert.Single(network.Layers.OfType<RBFLayer<float>>());
        var before = layer.GetParameters().ToArray();
        var prediction = new Tensor<float>(Enumerable.Range(1, dimensions).Select(i => -0.1f * i).ToArray(),
            new[] { 1, dimensions });
        var training = new Tensor<float>(Enumerable.Range(1, dimensions).Select(i => 0.1f * i).ToArray(),
            new[] { 1, dimensions });
        network.Predict(prediction);
        Assert.Equal(before, layer.GetParameters().ToArray());
        network.Train(training, new Tensor<float>(new[] { 0.5f }, new[] { 1, 1 }));
        var after = layer.GetParameters().ToArray();
        Assert.Equal(useTrainingExamples, training.ToArray().SequenceEqual(after.Take(dimensions)));
        network.Predict(prediction);
        Assert.Equal(after, layer.GetParameters().ToArray());
    }
}

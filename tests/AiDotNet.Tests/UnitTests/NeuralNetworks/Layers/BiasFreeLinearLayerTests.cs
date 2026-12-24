using AiDotNet.NeuralNetworks.Layers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers;

public sealed class BiasFreeLinearLayerTests
{
    private sealed class RetryInitializer : AiDotNet.Initialization.IInitializationStrategy<double>
    {
        public bool IsLazy => false;
        public bool LoadFromExternal => false;
        public int Attempts { get; private set; }

        public void InitializeWeights(Tensor<double> weights, int inputSize, int outputSize)
        {
            if (++Attempts == 1)
            {
                weights[0, 0] = -1.0;
                throw new InvalidOperationException("Interrupted draw");
            }
            weights.AsWritableSpan().Fill(3.0);
        }

        public void InitializeBiases(Tensor<double> biases) => throw new InvalidOperationException("Layer has no bias.");
    }

    [Fact]
    public void DeferredWeights_RetryInitializationAfterAPartialDraw()
    {
        var initializer = new RetryInitializer();
        var layer = new BiasFreeLinearLayer<double>(2, 1, deferAllocation: true, initialization: initializer);
        Assert.Throws<InvalidOperationException>(() => { _ = layer.Weights; });
        Assert.False(layer.IsInitialized);

        Assert.Equal(new[] { 3.0, 3.0 }, layer.Weights.ToArray());
        Assert.True(layer.IsInitialized);
        Assert.Same(layer.Weights, Assert.Single(layer.GetTrainableParameters()));
        Assert.Equal(2, initializer.Attempts);
    }

    [Fact]
    public void Forward_RankOneInput_PreservesTheBatchOptionalShapeContract()
    {
        var layer = new BiasFreeLinearLayer<double>(inputSize: 2, outputSize: 1);
        layer.SetParameters(new Vector<double>([2.0, -3.0]));
        var input = new Tensor<double>([4.0, 5.0], [2]);

        Tensor<double> output = layer.Forward(input);

        Assert.Equal(new[] { 1 }, output.Shape.ToArray());
        Assert.Equal(-7.0, output[0], precision: 12);
    }

    [Fact]
    public void Forward_HigherRankInput_ProjectsTheLastAxisAndRestoresLeadingAxes()
    {
        var layer = new BiasFreeLinearLayer<double>(inputSize: 2, outputSize: 1);
        layer.SetParameters(new Vector<double>([2.0, -3.0]));
        var input = new Tensor<double>(
            [1.0, 2.0, 3.0, 4.0, -1.0, 2.0, 0.5, -0.5],
            [2, 2, 2]);

        Tensor<double> output = layer.Forward(input);

        Assert.Equal(new[] { 2, 2, 1 }, output.Shape.ToArray());
        Assert.Equal(new[] { -4.0, -6.0, -8.0, 2.5 }, output.ToArray());
    }
}

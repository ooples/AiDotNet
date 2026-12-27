using System.Linq;
using AiDotNet.LinearAlgebra;
using AiDotNet.UncertaintyQuantification.Layers;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.UncertaintyQuantification;

public class MCDropoutLayerTests
{
    [Fact(Timeout = 60000)]
    public async Task Constructor_WithValidDropoutRate_CreatesLayer()
    {
        // Arrange & Act
        var layer = new MCDropoutLayer<double>(0.5);

        // Assert
        Assert.NotNull(layer);
        Assert.True(layer.SupportsTraining);
    }

    [Fact(Timeout = 60000)]
    public async Task Constructor_WithInvalidDropoutRate_ThrowsException()
    {
        // Arrange, Act & Assert
        Assert.Throws<ArgumentException>(() => new MCDropoutLayer<double>(-0.1));
        Assert.Throws<ArgumentException>(() => new MCDropoutLayer<double>(1.0));
        Assert.Throws<ArgumentException>(() => new MCDropoutLayer<double>(1.5));
    }

    [Fact(Timeout = 60000)]
    public async Task Forward_InTrainingMode_AppliesDropout()
    {
        // Arrange
        var layer = new MCDropoutLayer<double>(0.5);
        layer.SetTrainingMode(true);
        var input = new Tensor<double>([10], new Vector<double>(Enumerable.Range(0, 10).Select(_ => 1.0)));

        // Act
        var output = layer.Forward(input);

        // Assert
        Assert.NotNull(output);
        Assert.Equal(input.Length, output.Length);

        // With dropout rate 0.5, we expect both zeros and non-zeros (rarely flaky due to randomness)
        const double epsilon = 1e-12;
        var attempts = 0;
        var hasZeros = false;
        var hasNonZeros = false;
        while (attempts++ < 5 && !(hasZeros && hasNonZeros))
        {
            output = layer.Forward(input);
            hasZeros = output.Any(v => Math.Abs(v) < epsilon);
            hasNonZeros = output.Any(v => Math.Abs(v) >= epsilon);
        }

        Assert.True(hasZeros && hasNonZeros, "Dropout should zero some activations while leaving others scaled.");
    }

    [Fact(Timeout = 60000)]
    public async Task Forward_InMonteCarloMode_AppliesDropout()
    {
        // Arrange
        var layer = new MCDropoutLayer<double>(0.5, mcMode: true);
        layer.SetTrainingMode(false); // Not in training mode
        var input = new Tensor<double>([10], new Vector<double>(Enumerable.Range(0, 10).Select(_ => 1.0)));

        // Act
        var output = layer.Forward(input);

        // Assert - dropout should still be applied due to MC mode
        Assert.NotNull(output);
        const double epsilon = 1e-12;
        bool hasModifiedValues = false;
        for (int i = 0; i < output.Length; i++)
        {
            if (Math.Abs(output[i] - input[i]) > epsilon)
            {
                hasModifiedValues = true;
                break;
            }
        }
        Assert.True(hasModifiedValues);
    }

    [Fact(Timeout = 60000)]
    public async Task Forward_InInferenceMode_WithoutMCMode_PassesThrough()
    {
        // Arrange
        var layer = new MCDropoutLayer<double>(0.5, mcMode: false);
        layer.SetTrainingMode(false);
        var input = new Tensor<double>([5], new Vector<double>(new double[] { 1, 2, 3, 4, 5 }));

        // Act
        var output = layer.Forward(input);

        // Assert - should pass through unchanged
        Assert.NotNull(output);
        for (int i = 0; i < input.Length; i++)
        {
            Assert.Equal(input[i], output[i]);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task GetParameters_ReturnsEmptyVector()
    {
        // Arrange
        var layer = new MCDropoutLayer<double>(0.3);

        // Act
        var parameters = layer.GetParameters();

        // Assert
        Assert.NotNull(parameters);
        Assert.Equal(0, parameters.Length);
    }

    [Fact(Timeout = 60000)]
    public async Task MonteCarloMode_CanBeToggledOnOff()
    {
        // Arrange
        var layer = new MCDropoutLayer<double>(0.5, mcMode: false);

        // Act & Assert
        Assert.False(layer.MonteCarloMode);

        layer.MonteCarloMode = true;
        Assert.True(layer.MonteCarloMode);

        layer.MonteCarloMode = false;
        Assert.False(layer.MonteCarloMode);
    }

    /// <summary>
    /// A Monte Carlo sample is one draw of the weights (Gal and Ghahramani 2016, eq. 8), the same for every row. With a
    /// mask per row an answer depended on the row's place in the batch.
    /// </summary>
    [Theory]
    [InlineData(new[] { 5, 64 })]
    [InlineData(new[] { 5, 3, 64 })]
    public void Forward_InMonteCarloMode_DropsTheSameUnitsInEveryRow(int[] shape)
    {
        var layer = new MCDropoutLayer<double>(0.5, mcMode: true, randomSeed: 7);
        layer.SetTrainingMode(false);
        var input = new Tensor<double>(shape);
        for (int i = 0; i < input.Length; i++) input[i] = 1.0;

        var first = layer.Forward(input);
        var second = layer.Forward(input);

        Assert.Equal(shape, first.Shape.ToArray());
        int width = input.Length / shape[0];
        for (int i = 0; i < input.Length; i++) Assert.Equal(first[i % width], first[i]);
        Assert.Contains(0.0, first.ToArray());
        Assert.Contains(2.0, first.ToArray());
        // The next sample draws other units.
        Assert.NotEqual(first.ToArray(), second.ToArray());
    }

    /// <summary>
    /// Inverted dropout must stay on the gradient tape: d(sum(out))/d(input) is the scaled keep mask
    /// (0 or 1/(1-p)). The old element loop built a fresh tensor, so the input got no gradient at all.
    /// </summary>
    [Fact(Timeout = 60000)]
    public async Task Forward_InMonteCarloMode_KeepsGradientTape()
    {
        await Task.Yield();
        var layer = new MCDropoutLayer<double>(0.5, mcMode: true, randomSeed: 7);
        layer.SetTrainingMode(false);
        var input = new Tensor<double>([16], new Vector<double>(Enumerable.Range(0, 16).Select(i => 1.0 + i)));
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;

        Tensor<double> output;
        System.Collections.Generic.Dictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>())
        {
            output = layer.Forward(input);
            var loss = engine.ReduceSum(output, new[] { 0 }, keepDims: false);
            grads = tape.ComputeGradients(loss, sources: new System.Collections.Generic.List<Tensor<double>> { input });
        }

        Assert.True(grads.TryGetValue(input, out var grad), "input received no gradient: dropout cut the tape");
        for (int i = 0; i < input.Length; i++)
        {
            double keep = output[i] == 0.0 ? 0.0 : 2.0;
            Assert.Equal(keep, grad[i], 12);
            Assert.Equal(keep * input[i], output[i], 12);
        }
    }
}

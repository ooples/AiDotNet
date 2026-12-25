using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers;

/// <summary>A spike is a comparison, which has no gradient; the layer has to supply a surrogate to be trainable.</summary>
public class SpikingLayerGradientTests
{
    // The layer also lists its two gradient buffers as trainable parameters, so its own list does not serve here.
    private static Tensor<double>[] Weights(SpikingLayer<double> layer)
        => new[] { "_weights", "_bias" }.Select(name => Assert.IsAssignableFrom<Tensor<double>>(
            typeof(SpikingLayer<double>).GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(layer))).ToArray();

    [Theory]
    [InlineData(SpikingNeuronType.LeakyIntegrateAndFire)]
    [InlineData(SpikingNeuronType.IntegrateAndFire)]
    [InlineData(SpikingNeuronType.Izhikevich)]
    [InlineData(SpikingNeuronType.AdaptiveExponential)]
    [InlineData(SpikingNeuronType.HodgkinHuxley)]
    public void Spikes_StayBinary_AndGiveEveryWeightAGradient(SpikingNeuronType type)
    {
        var layer = new SpikingLayer<double>(3, 2, type);
        var input = new Tensor<double>(new[] { 3 }, new Vector<double>(new[] { 0.5, -1.0, 2.0 }));
        layer.Forward(input);
        layer.ResetState();
        var trained = Weights(layer);

        using var tape = new GradientTape<double>();
        var spikes = layer.Forward(input);
        var gradients = tape.ComputeGradients(AiDotNetEngine.Current.ReduceSum(spikes, null), trained);

        Assert.All(spikes.ToArray(), value => Assert.True(value == 0.0 || value == 1.0, $"spike {value}"));
        Assert.All(trained, weight =>
        {
            Assert.True(gradients.TryGetValue(weight, out var gradient));
            Assert.All(gradient.ToArray(), value => Assert.True(value != 0.0 && !double.IsNaN(value) && !double.IsInfinity(value)));
        });
    }

    [Theory]
    [InlineData(5.0, 1.0)]
    [InlineData(0.25, 0.0)]
    public void IntegrateAndFire_GradientIsTheFastSigmoidOfThePotential(double bias, double spike)
    {
        var layer = new SpikingLayer<double>(1, 1, SpikingNeuronType.IntegrateAndFire);
        var trained = Weights(layer);
        trained[0][0, 0] = 0.0;
        trained[1][0] = bias;
        var input = new Tensor<double>(new[] { 1 }, new Vector<double>(new[] { 3.0 }));

        using var tape = new GradientTape<double>();
        var output = layer.Forward(input);
        var gradients = tape.ComputeGradients(AiDotNetEngine.Current.ReduceSum(output, null), trained);

        // The threshold is 0.5: d/du of u / (1 + |u|) at u = bias - 0.5, times the input for the weight.
        double expected = 1.0 / System.Math.Pow(1.0 + System.Math.Abs(bias - 0.5), 2);
        Assert.Equal(spike, output[0]);
        Assert.Equal(3.0 * expected, gradients[trained[0]].ToArray().Single(), 12);
        Assert.Equal(expected, gradients[trained[1]].ToArray().Single(), 12);
    }
}

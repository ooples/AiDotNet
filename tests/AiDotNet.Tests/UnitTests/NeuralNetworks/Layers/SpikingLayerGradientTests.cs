using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers;

/// <summary>A spike is a comparison, which has no gradient; the layer has to supply a surrogate to be trainable.</summary>
public class SpikingLayerGradientTests
{
    private static Tensor<double>[] Weights(SpikingLayer<double> layer) => layer.GetTrainableParameters().ToArray();

    private static Tensor<double> Input(double scale = 1.0)
        => new(new[] { 3 }, new Vector<double>(new[] { 0.5 * scale, -1.0 * scale, 2.0 * scale }));

    private static double[] State(LayerBase<double> layer)
        => layer.GetRegisteredBuffers().OrderBy(buffer => buffer.Name, System.StringComparer.Ordinal).SelectMany(buffer => buffer.Tensor.ToArray()).ToArray();

    // Large weights, so that the neurons fire and every state variable moves.
    private static SpikingLayer<double> Firing(SpikingNeuronType type)
    {
        var layer = new SpikingLayer<double>(3, 2, type);
        var weights = Weights(layer);
        for (int i = 0; i < weights[0].Length; i++) weights[0].SetFlat(i, 0.4 + 0.1 * i);
        return layer;
    }

    [Theory]
    [InlineData(SpikingNeuronType.LeakyIntegrateAndFire, 3)]
    [InlineData(SpikingNeuronType.IntegrateAndFire, 3)]
    [InlineData(SpikingNeuronType.Izhikevich, 4)]
    [InlineData(SpikingNeuronType.AdaptiveExponential, 4)]
    [InlineData(SpikingNeuronType.HodgkinHuxley, 6)]
    public void OnlyTheWeightsAndTheBiasAreTrained_AndTheRestIsState(SpikingNeuronType type, int stateTensors)
    {
        var layer = Firing(type);

        Assert.Equal(new[] { 6, 2 }, Weights(layer).Select(weight => weight.Length));
        var buffers = layer.GetRegisteredBuffers().Select(buffer => buffer.Tensor).ToArray();
        Assert.Equal(stateTensors, buffers.Length);
        Assert.All(buffers, buffer => Assert.Equal(2, buffer.Length));

        // A forward advances these tensors and does not replace them.
        var before = State(layer);
        layer.Forward(Input());
        Assert.NotEqual(before, State(layer));
        var after = layer.GetRegisteredBuffers().Select(buffer => buffer.Tensor).ToArray();
        for (int i = 0; i < buffers.Length; i++) Assert.Same(buffers[i], after[i]);

        layer.ResetState();
        Assert.Equal(before, State(layer));
    }

    [Theory]
    [InlineData(SpikingNeuronType.LeakyIntegrateAndFire)]
    [InlineData(SpikingNeuronType.IntegrateAndFire)]
    [InlineData(SpikingNeuronType.Izhikevich)]
    [InlineData(SpikingNeuronType.AdaptiveExponential)]
    [InlineData(SpikingNeuronType.HodgkinHuxley)]
    public void AForwardThatOnlyChecksAStep_LeavesTheStateAsItWas(SpikingNeuronType type)
    {
        var layer = Firing(type);
        layer.Forward(Input());
        var before = State(layer);

        double[] during = FusedTrainingSession<double>.WithoutAdvancingStepState(
            new ITrainableLayer<double>[] { layer }, Weights(layer), () =>
            {
                layer.Forward(Input(1.5));
                return State(layer);
            });

        Assert.NotEqual(before, during);
        Assert.Equal(before, State(layer));

        // A forward that is marked as no training step, such as the one that sizes lazy layers, does not write at all.
        using (CompiledStepRandom<double>.SuppressDraws()) layer.Forward(Input(1.5));
        Assert.Equal(before, State(layer));
    }

    [Theory]
    [InlineData(SpikingNeuronType.LeakyIntegrateAndFire)]
    [InlineData(SpikingNeuronType.IntegrateAndFire)]
    [InlineData(SpikingNeuronType.Izhikevich)]
    [InlineData(SpikingNeuronType.AdaptiveExponential)]
    [InlineData(SpikingNeuronType.HodgkinHuxley)]
    public void ACloneHasItsOwnStateAndNeuronType(SpikingNeuronType type)
    {
        var layer = Firing(type);
        layer.Forward(Input());
        var clone = Assert.IsType<SpikingLayer<double>>(layer.Clone());
        var before = State(clone);

        for (int step = 0; step < 3; step++) layer.Forward(Input());
        Assert.Equal(before, State(clone));

        for (int step = 0; step < 3; step++) clone.Forward(Input());
        Assert.Equal(State(layer), State(clone));
    }

    [Theory]
    [InlineData(SpikingNeuronType.LeakyIntegrateAndFire)]
    [InlineData(SpikingNeuronType.Izhikevich)]
    [InlineData(SpikingNeuronType.HodgkinHuxley)]
    public void ASavedNetwork_KeepsTheNeuronTypeAndTheState(SpikingNeuronType type)
    {
        var layer = Firing(type);
        var network = Network(layer, compile: false);
        layer.Forward(Input());

        var loaded = Network(Firing(type), compile: false);
        loaded.Deserialize(network.Serialize());
        var copy = loaded.Layers.OfType<SpikingLayer<double>>().Single();
        Assert.Equal(State(layer), State(copy));

        for (int step = 0; step < 3; step++)
        {
            layer.Forward(Input());
            copy.Forward(Input());
        }

        Assert.Equal(State(layer), State(copy));
    }

    /// <summary>A compiled step advances the state once per step, as the eager one does.</summary>
    [Theory]
    [InlineData(SpikingNeuronType.LeakyIntegrateAndFire)]
    [InlineData(SpikingNeuronType.IntegrateAndFire)]
    [InlineData(SpikingNeuronType.Izhikevich)]
    [InlineData(SpikingNeuronType.AdaptiveExponential)]
    [InlineData(SpikingNeuronType.HodgkinHuxley)]
    public void CompiledTraining_AdvancesTheStateAsEagerTrainingDoes(SpikingNeuronType type)
    {
        var options = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
        bool saved = options.EnableCompilation;
        try
        {
            options.EnableCompilation = true;
            var layers = new[] { Firing(type), Firing(type) };
            var networks = new[] { Network(layers[0], compile: false), Network(layers[1], compile: true) };
            networks[1].SetParameters(networks[0].GetParameters());
            for (int step = 0; step < 6; step++)
            {
                foreach (var network in networks)
                    network.Train(Row(0.5 + 0.2 * step, -1.0, 2.0), Row(0.3));

                Assert.Equal("compiled fused plan", networks[1].LastTrainingRoute);
                Assert.False(networks[1].FusedSession.LastStepRanOutsidePlan);
                var (eager, compiled) = (State(layers[0]), State(layers[1]));
                for (int i = 0; i < eager.Length; i++)
                    Assert.True(System.Math.Abs(eager[i] - compiled[i]) <= 1e-9 * System.Math.Max(1.0, System.Math.Abs(eager[i])),
                        $"step {step}, state {i}: eager {eager[i]:R}, compiled {compiled[i]:R}; route {networks[1].LastTrainingRoute}");
            }
        }
        finally { options.EnableCompilation = saved; }
    }

    private static Tensor<double> Row(params double[] values) => new(new[] { 1, values.Length }, new Vector<double>(values));

    private static FeedForwardNeuralNetwork<double> Network(SpikingLayer<double> layer, bool compile)
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 1,
            layers: new System.Collections.Generic.List<ILayer<double>>
            {
                layer,
                new DenseLayer<double>(1, activationFunction: new AiDotNet.ActivationFunctions.IdentityActivation<double>()),
            });
        return compile ? new FeedForwardNeuralNetwork<double>(architecture) : new EagerNetwork(architecture);
    }

    private sealed class EagerNetwork : FeedForwardNeuralNetwork<double>
    {
        public EagerNetwork(NeuralNetworkArchitecture<double> architecture) : base(architecture) { }

        protected override bool SupportsFusedCompiledTraining => false;
    }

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

#if NET5_0_OR_GREATER
    /// <summary>In half precision the potential of the adaptive exponential model overflows in its first step.</summary>
    [Theory]
    [InlineData(SpikingNeuronType.LeakyIntegrateAndFire)]
    [InlineData(SpikingNeuronType.IntegrateAndFire)]
    [InlineData(SpikingNeuronType.Izhikevich)]
    [InlineData(SpikingNeuronType.AdaptiveExponential)]
    [InlineData(SpikingNeuronType.HodgkinHuxley)]
    public void InHalfPrecision_SpikesStayBinaryAndGradientsFinite(SpikingNeuronType type)
    {
        var layer = new SpikingLayer<System.Half>(3, 2, type);
        var trained = layer.GetTrainableParameters().ToArray();
        for (int i = 0; i < trained[0].Length; i++) trained[0].SetFlat(i, (System.Half)(0.4 + 0.1 * i));
        var input = new Tensor<System.Half>(new[] { 3 },
            new Vector<System.Half>(new[] { (System.Half)0.5, (System.Half)(-1.0), (System.Half)2.0 }));

        for (int step = 0; step < 20; step++)
        {
            using var tape = new GradientTape<System.Half>();
            var spikes = layer.Forward(input);
            var gradients = tape.ComputeGradients(AiDotNetEngine.Current.ReduceSum(spikes, null), trained);

            Assert.All(spikes.ToArray(), value => Assert.True(value == (System.Half)0 || value == (System.Half)1, $"step {step}: spike {value}"));
            Assert.All(trained, weight => Assert.All(gradients[weight].ToArray(),
                value => Assert.True(System.Half.IsFinite(value), $"step {step}: gradient {value}")));
        }
    }
#endif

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

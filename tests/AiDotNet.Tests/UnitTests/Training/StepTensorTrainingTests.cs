using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LoRA.Adapters;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Training;

/// <summary>
/// A compiled training step uses the tensors, draws and gradient checks of its own step, not those it was traced with.
/// </summary>
public class StepTensorTrainingTests
{
    private static Tensor<T> Wave<T>(double phase, params int[] shape)
    {
        var tensor = new Tensor<T>(shape);
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        for (int i = 0; i < tensor.Length; i++) tensor[i] = ops.FromDouble(Math.Sin(phase + 0.7548776662466927 * i));
        return tensor;
    }

    private static Tensor<double> Ring(int nodes, int reach)
    {
        var links = new Tensor<double>(new[] { nodes, nodes });
        for (int i = 0; i < nodes; i++) links[i, (i + reach) % nodes] = links[(i + reach) % nodes, i] = 1.0;
        return links;
    }

    private static T Compiled<T>(bool enabled, Func<T> run)
    {
        var before = TensorCodecOptions.Current;
        TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = enabled });
        try
        {
            return run();
        }
        finally
        {
            TensorCodecOptions.SetCurrent(before);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task GraphNetwork_TrainsOnTheGraphOfEachStep()
    {
        await Task.Yield();
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputSize: 5, outputSize: 3);
        var start = new GraphSAGENetwork<double>(architecture).GetParameters();
        var graphs = new[] { Ring(6, 1), Ring(6, 2), Ring(6, 1), Ring(6, 3) };
        var contents = graphs.Select(g => g.ToArray()).ToArray();

        double[] Losses()
        {
            var network = new GraphSAGENetwork<double>(architecture);
            network.SetParameters(start);
            return graphs.Select((graph, step) =>
            {
                network.SetAdjacencyMatrix(graph);
                network.Train(Wave<double>(0.3 + step, 6, 5), Wave<double>(1.1 * step, 6, 3));
                return network.GetLastLoss();
            }).ToArray();
        }

        var expected = Compiled(false, Losses);
        var actual = Compiled(true, Losses);
        for (int step = 0; step < expected.Length; step++) Assert.Equal(expected[step], actual[step], 8);
        for (int g = 0; g < graphs.Length; g++) Assert.Equal(contents[g], graphs[g].ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task ReshapedInput_IsReadAgainOnEveryStep()
    {
        await Task.Yield();
        // The layer keeps the first features of wider rows by copying them on the host.
        List<double> Outputs()
        {
            var layer = new GRULayer<double>(4, returnSequences: false);
            var network = Network(5, layer, new DenseLayer<double>(1, (IActivationFunction<double>)new IdentityActivation<double>()));
            var losses = new List<double>();
            for (int step = 0; step < 3; step++)
            {
                network.Train(Wave<double>(0.4 + step, 2, 5), Wave<double>(0.9 * step, 2, 1));
                losses.Add(network.GetLastLoss());
            }
            return losses;
        }

        var expected = Compiled(false, Outputs);
        var actual = Compiled(true, Outputs);
        for (int step = 0; step < expected.Count; step++) Assert.Equal(expected[step], actual[step], 8);
    }

    [Fact(Timeout = 120000)]
    public async Task RandomSlopeAndRandomRank_AreDrawnOnEveryCompiledStep()
    {
        await Task.Yield();
        var x = Wave<double>(0.2, 4, 6);
        var y = Wave<double>(1.4, 4, 2);
        ILayer<double>[][] cases =
        {
            new ILayer<double>[]
            {
                new DenseLayer<double>(8, (IActivationFunction<double>)new RReLUActivation<double>()),
                new DenseLayer<double>(2, (IActivationFunction<double>)new IdentityActivation<double>()),
            },
            new ILayer<double>[]
            {
                new DyLoRAAdapter<double>(
                    new DenseLayer<double>(8, (IActivationFunction<double>)new IdentityActivation<double>()),
                    4, new[] { 1, 2, 3, 4 }, alpha: 8.0, freezeBaseLayer: false),
                new DenseLayer<double>(2, (IActivationFunction<double>)new IdentityActivation<double>()),
            },
        };
        foreach (var layers in cases)
        {
            var network = Network(6, layers);
            // The low-rank output factor starts at zero, so the rank matters only once it has been trained.
            for (int step = 0; step < 5; step++) network.Train(x, y);
            var weights = network.GetParameters();
            long before = CompiledTapeTrainingStep<double>.GetFusedStepCount();
            var losses = new HashSet<double>();
            for (int step = 0; step < 12; step++)
            {
                network.SetParameters(weights);
                network.Train(x, y);
                losses.Add(Math.Round(network.GetLastLoss(), 12));
            }
            Assert.True(CompiledTapeTrainingStep<double>.GetFusedStepCount() > before, "no compiled step ran");
            Assert.True(losses.Count > 1, "every compiled step used the same draw");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task NonFiniteGradients_AreReportedForACompiledStep_Double()
    {
        await Task.Yield();
        ReportsNonFiniteGradients<double>();
    }

    [Fact(Timeout = 120000)]
    public async Task NonFiniteGradients_AreReportedForACompiledStep_Float()
    {
        await Task.Yield();
        ReportsNonFiniteGradients<float>();
    }

    private static void ReportsNonFiniteGradients<T>()
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        var network = new FeedForwardNeuralNetwork<T>(new NeuralNetworkArchitecture<T>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 2));
        var x = Wave<T>(0.3, 3, 4);
        var y = Wave<T>(1.7, 3, 2);
        network.Train(x, y);
        network.Train(x, y);
        Assert.True(CompiledTapeTrainingStep<T>.GetFusedStepCount() > 0, "no compiled step ran");
        Assert.False(network.LastStepHadNonFiniteGradients);

        var weights = network.GetParameters().ToArray();
        var bad = Wave<T>(1.7, 3, 2);
        bad[1] = ops.FromDouble(double.NaN);
        network.Train(x, bad);
        Assert.True(network.LastStepHadNonFiniteGradients);
        Assert.Equal(weights, network.GetParameters().ToArray());

        network.Train(x, y);
        Assert.False(network.LastStepHadNonFiniteGradients);
    }

    [Fact(Timeout = 120000)]
    public async Task CompiledStep_ReportsTheGradientNormBeforeClipping()
    {
        await Task.Yield();
        var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 2));
        var x = Wave<double>(0.3, 3, 4);
        var y = Wave<double>(1.7, 3, 2);
        for (int i = 0; i < y.Length; i++) y[i] *= 1000.0; // far above any clip threshold
        network.Train(x, y);

        network.SetTrainingMode(true);
        double expected = Math.Sqrt(network.ComputeGradients(x, y).ToArray().Sum(g => g * g));
        long seen = 0;
        CompiledTapeTrainingStep<double>.TryReadPlanGradientNorm(network, ref seen, allowDeviceRead: true);
        network.Train(x, y);
        double? actual = CompiledTapeTrainingStep<double>.TryReadPlanGradientNorm(network, ref seen, allowDeviceRead: true);

        Assert.NotNull(actual);
        Assert.InRange(actual.GetValueOrDefault() / expected, 1.0 - 1e-6, 1.0 + 1e-6);
    }

    private static FeedForwardNeuralNetwork<double> Network(int inputs, params ILayer<double>[] layers)
        => new(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: inputs, outputSize: 1, layers: layers.ToList()) { RandomSeed = 7 });
}

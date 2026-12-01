using System;
using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// An accumulated step runs each micro-batch's forward and backward on a compiled plan when compilation is on, and
/// trains like the eager tape path within float tolerance.
/// </summary>
public class CompiledGradientAccumulationTests
{
    private readonly ITestOutputHelper _output;

    public CompiledGradientAccumulationTests(ITestOutputHelper output) => _output = output;

    private sealed class EagerNetwork<TNum> : FeedForwardNeuralNetwork<TNum>
    {
        public EagerNetwork(NeuralNetworkArchitecture<TNum> architecture, IGradientBasedOptimizer<TNum, Tensor<TNum>, Tensor<TNum>> optimizer)
            : base(architecture, optimizer: optimizer, lossFunction: new MeanSquaredErrorLoss<TNum>(), options: new FeedForwardNeuralNetworkOptions { Seed = 17 })
        {
        }

        protected override bool SupportsFusedCompiledTraining => false;
    }

    private static FeedForwardNeuralNetwork<TNum> Model<TNum>(bool compile)
    {
        var optimizer = new AdamOptimizer<TNum, Tensor<TNum>, Tensor<TNum>>(null, new AdamOptimizerOptions<TNum, Tensor<TNum>, Tensor<TNum>>
        {
            InitialLearningRate = 0.01,
            MaxIterations = 1000,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            Tolerance = 0.0,
            EnableGradientClipping = false,
            FitnessCalculator = new MeanSquaredErrorFitnessCalculator<TNum, Tensor<TNum>, Tensor<TNum>>(),
        });
        var layers = new List<ILayer<TNum>>
        {
            new InputLayer<TNum>(4),
            new DenseLayer<TNum>(8, activationFunction: new ReLUActivation<TNum>()),
            new DenseLayer<TNum>(1, activationFunction: new IdentityActivation<TNum>()),
        };
        var arch = new NeuralNetworkArchitecture<TNum>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: 4, outputSize: 1, layers: layers);
        return compile
            ? new FeedForwardNeuralNetwork<TNum>(arch, optimizer: optimizer, lossFunction: new MeanSquaredErrorLoss<TNum>(),
                options: new FeedForwardNeuralNetworkOptions { Seed = 17 })
            : new EagerNetwork<TNum>(arch, optimizer);
    }

    private static List<(Tensor<TNum> Input, Tensor<TNum> Target)> Group<TNum>(int step, int[] rows)
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<TNum>();
        var rng = new Random(1000 + step);
        var group = new List<(Tensor<TNum> Input, Tensor<TNum> Target)>();
        foreach (int r in rows)
        {
            var x = new Tensor<TNum>(new[] { r, 4 });
            var y = new Tensor<TNum>(new[] { r, 1 });
            for (int i = 0; i < r; i++)
            {
                double sum = 0;
                for (int j = 0; j < 4; j++)
                {
                    double v = rng.NextDouble() * 2 - 1;
                    x[i, j] = ops.FromDouble(v);
                    sum += (j + 1) * v;
                }
                y[i, 0] = ops.FromDouble(Math.Sin(sum));
            }
            group.Add((x, y));
        }
        return group;
    }

    private static (Vector<TNum> Weights, long Compiled, string? Route, string? Miss) Train<TNum>(bool compile, int[][] schedule)
    {
        // The eager arm opts out of compiled training on the model, not through the thread's TensorCodecOptions.
        var model = Model<TNum>(compile);
        for (int s = 0; s < schedule.Length; s++) model.TrainWithTapeAccumulated(Group<TNum>(s, schedule[s]));
        return (model.GetParameters(), model.CompiledAccumulationMicroBatches, model.LastTrainingRoute, model.LastCompiledAccumulationMiss);
    }

    private void AssertParity<TNum>(int[][] schedule, int expectedCompiledMicroBatches)
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<TNum>();
        var (eager, eagerCount, _, _) = Train<TNum>(compile: false, schedule);
        var (compiled, compiledCount, route, miss) = Train<TNum>(compile: true, schedule);
        double maxRel = 0;
        for (int i = 0; i < eager.Length; i++)
        {
            double a = ops.ToDouble(eager[i]), b = ops.ToDouble(compiled[i]);
            maxRel = Math.Max(maxRel, Math.Abs(a - b) / Math.Max(1e-3, Math.Abs(a)));
        }
        _output.WriteLine($"{typeof(TNum).Name}: route '{route}', miss '{miss}', compiled micro-batches {compiledCount}, max rel |d| {maxRel:E3}");
        Assert.Equal(0, eagerCount);
        Assert.Equal(expectedCompiledMicroBatches, compiledCount);
        Assert.Equal("compiled accumulation (per-micro-batch plan)", route);
        Assert.True(maxRel <= 1e-5, $"compiled accumulation drifts from eager: max rel |d| {maxRel:E3}");
    }

    [Fact]
    public void CompiledAccumulation_FourMicroBatches_MatchesEager_AndTheCounterFires()
        => AssertParity<float>(Repeat(new[] { 3, 3, 3, 3 }, 5), 20);

    [Fact]
    public void CompiledAccumulation_PartialLastMicroBatch_MatchesEager()
        => AssertParity<float>(Repeat(new[] { 3, 3, 3, 2 }, 5), 20);

    [Fact]
    public void CompiledAccumulation_MicroBatchCountChangesFromTwoToFour_MatchesEager()
        => AssertParity<float>(new[] { new[] { 3, 3 }, new[] { 3, 3 }, new[] { 3, 3, 3, 3 }, new[] { 3, 3, 3, 3 } }, 12);

    [Fact]
    public void CompiledAccumulation_Double_MatchesEager()
        => AssertParity<double>(Repeat(new[] { 3, 3, 3, 3 }, 3), 12);

    private static int[][] Repeat(int[] rows, int steps)
    {
        var s = new int[steps][];
        for (int i = 0; i < steps; i++) s[i] = rows;
        return s;
    }
}

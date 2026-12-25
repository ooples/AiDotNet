using System;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNetTests.IntegrationTests.NeuralNetworks;

/// <summary>
/// A training forward that reads one of the step's traced values on the host and builds a tensor from the numbers (here
/// the batch mean of a layer's output, as a per-batch normalization does) used to keep the first batch's number in the
/// compiled plan: every later step subtracted the first batch's mean. The compiled step now refuses such a trace (the
/// graph break <c>torch.compile</c> takes at <c>.item()</c>) and trains eagerly, with the reason recorded, so the loss
/// and the update of every batch are the uncompiled ones. A network without the read still trains compiled, and so
/// does one whose layer draws per-step noise through CompiledStepRandom (a VAE reparameterization).
/// </summary>
[Collection("FusedTrainingSerial")]
public class CompiledStepHostReadTests
{
    private const int Steps = 3;

    /// <summary>Subtracts the batch mean of its input, read on the host: a per-batch statistic built from numbers.</summary>
    private sealed class HostMeanCenteringLayer : ActivationLayer<double>
    {
        internal HostMeanCenteringLayer() : base((IActivationFunction<double>)new IdentityActivation<double>()) { }

        protected override Tensor<double> ForwardTraced(Tensor<double> input)
        {
            var x = base.ForwardTraced(input);
            double mean = x.ToArray().Average();
            return Engine.TensorAddScalar(x, -mean);
        }
    }

    private sealed class Network : FeedForwardNeuralNetwork<double>
    {
        internal Network(HostRead read) : base(
            new NeuralNetworkArchitecture<double>(inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Simple, inputSize: 6, outputSize: read == HostRead.Noise ? 4 : 2)
            {
                RandomSeed = 42
            },
            FixedSgd(), new MeanSquaredErrorLoss<double>())
        {
            // The input itself is an ordinary tensor while the plan is traced, not a traced value: its read is noted
            // because the trace hands the forward a traced copy of it.
            if (read == HostRead.Input) Layers.Insert(Layers.Count > 0 && Layers[0] is InputLayer<double> ? 1 : 0, new HostMeanCenteringLayer());
            if (read == HostRead.Intermediate) Layers.Add(new HostMeanCenteringLayer());
            // z = mean + exp(logVar / 2) * epsilon with a new epsilon every step, drawn from the layer's seeded stream.
            if (read == HostRead.Noise) Layers.Add(new RepParameterizationLayer<double> { RandomSeed = 7 });
        }
    }

    private static StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>> FixedSgd()
        => new(null, new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = 0.01,
            UseAdaptiveLearningRate = false,
            EnableGradientClipping = false,
        });

    // Batch k is the first batch scaled and shifted, so its mean differs from the first batch's.
    private static Tensor<double> Batch(int step, int width)
    {
        var values = new double[4 * width];
        for (int i = 0; i < values.Length; i++)
            values[i] = (Math.Sin(0.7 * i + 0.3) + 0.1 * i / values.Length) * (1 + 2 * step) + 5 * step;
        return new Tensor<double>(new[] { 4, width }, new Vector<double>(values));
    }

    public enum HostRead { None, Intermediate, Input, Noise }

    private sealed record Run(double[] Start, double[] Losses, double[][] Parameters, long FusedSteps, string Miss);

    private static Run Train(HostRead read, bool compile)
    {
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<double>.Invalidate();
            CompiledTapeTrainingStep<double>.ResetFusedStepCount();
            using var network = new Network(read);
            network.Predict(Batch(0, 6));
            var start = network.GetParameters().ToArray();
            var losses = new double[Steps];
            var parameters = new double[Steps][];
            for (int step = 0; step < Steps; step++)
            {
                network.Train(Batch(step, 6), Batch(step + 7, 2));
                losses[step] = network.GetLastLoss();
                parameters[step] = network.GetParameters().ToArray();
            }

            string miss = network.FusedSession.LastMissReason ?? network.LastFusedGateMissReason ?? "none recorded";
            return new Run(start, losses, parameters, CompiledTapeTrainingStep<double>.GetFusedStepCount(), miss);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    private static void RequireSameTraining(Run eager, Run compiled)
    {
        Assert.Equal(eager.Start, compiled.Start);
        for (int step = 0; step < Steps; step++)
        {
            double lossScale = Math.Max(1.0, Math.Abs(eager.Losses[step]));
            Assert.True(Math.Abs(compiled.Losses[step] - eager.Losses[step]) <= 1e-9 * lossScale,
                $"Step {step + 1}: compiled loss {compiled.Losses[step]:R}, uncompiled {eager.Losses[step]:R}. Miss: {compiled.Miss}");
            double[] from = step == 0 ? eager.Start : eager.Parameters[step - 1];
            double[] compiledFrom = step == 0 ? compiled.Start : compiled.Parameters[step - 1];
            double scale = 0, worst = 0;
            for (int i = 0; i < from.Length; i++)
            {
                double update = eager.Parameters[step][i] - from[i];
                scale = Math.Max(scale, Math.Abs(update));
                worst = Math.Max(worst, Math.Abs(compiled.Parameters[step][i] - compiledFrom[i] - update));
            }
            Assert.True(scale > 0, $"Step {step + 1} did not move the weights.");
            Assert.True(worst <= 1e-6 * scale,
                $"Step {step + 1}: the compiled update differs from the uncompiled one by {worst:G6} (largest update {scale:G6}).");
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(HostRead.Intermediate)]
    [InlineData(HostRead.Input)]
    public async System.Threading.Tasks.Task HostReadOfATracedValue_TrainsEachBatchOnItsOwnValue(HostRead read)
    {
        await System.Threading.Tasks.Task.Yield();
        var eager = Train(read, compile: false);
        var compiled = Train(read, compile: true);

        Assert.Equal(0, eager.FusedSteps);
        RequireSameTraining(eager, compiled);
        // The step did not switch itself off silently: the compiled path says why it trained eagerly.
        Assert.Equal(0, compiled.FusedSteps);
        Assert.Contains("on the host while the compiled plan was traced", compiled.Miss);
    }

    [Theory(Timeout = 120000)]
    [InlineData(HostRead.None)]
    [InlineData(HostRead.Noise)]
    public async System.Threading.Tasks.Task WithoutAHostRead_TheStepStaysCompiled(HostRead read)
    {
        await System.Threading.Tasks.Task.Yield();
        // Noise drawn through CompiledStepRandom is drawn again on every replay, from the same stream in the same
        // order as the uncompiled steps draw it, so the compiled run trains on the same samples.
        var eager = Train(read, compile: false);
        var compiled = Train(read, compile: true);

        RequireSameTraining(eager, compiled);
        Assert.True(compiled.FusedSteps == Steps, $"{compiled.FusedSteps} of {Steps} steps ran compiled; miss: {compiled.Miss}");
    }
}

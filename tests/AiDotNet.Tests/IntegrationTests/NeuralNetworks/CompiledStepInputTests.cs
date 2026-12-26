using System;
using System.Linq;
using System.Threading.Tasks;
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
/// A compiled step trains every batch on its own input and target, also when the forward or the loss reads them on the host.
/// The trace noted a host read of a computed value only, so a number taken from the batch itself stayed the first batch's.
/// </summary>
[Collection("FusedTrainingSerial")]
public class CompiledStepInputTests
{
    private const int Steps = 3;
    private const string Refused = "on the host while the compiled plan was traced";

    /// <summary>Subtracts the mean of the network's input, read on the host.</summary>
    private sealed class InputCenteringLayer : ActivationLayer<double>
    {
        internal InputCenteringLayer() : base((IActivationFunction<double>)new IdentityActivation<double>()) { }

        protected override Tensor<double> ForwardTraced(Tensor<double> input)
            => Engine.TensorAddScalar(input, -input.ToArray().Average());
    }

    /// <summary>A squared error weighted by the target's mean, read on the host although the loss does not say so.</summary>
    private sealed class TargetReadingLoss : MeanSquaredErrorLoss<double>
    {
        internal override bool ReadsTargetOnHost => false;

        public override Tensor<double> ComputeTapeLoss(Tensor<double> predicted, Tensor<double> target)
            => Engine.TensorMultiplyScalar(base.ComputeTapeLoss(predicted, target), 1 + Math.Abs(target.ToArray().Average()));
    }

    private sealed class Network : FeedForwardNeuralNetwork<double>
    {
        internal Network(LossFunctionBase<double> loss, bool readsInput, int outputs, NeuralNetworkTaskType task) : base(
            new NeuralNetworkArchitecture<double>(inputType: InputType.OneDimensional, taskType: task,
                complexity: NetworkComplexity.Simple, inputSize: 6, outputSize: outputs)
            {
                RandomSeed = 42
            },
            new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = 0.01,
                    UseAdaptiveLearningRate = false,
                    EnableGradientClipping = false,
                }), loss)
        {
            if (readsInput) Layers.Insert(0, new InputCenteringLayer());
        }
    }

    private sealed record Run(double[] Losses, double[] Weights, long FusedSteps, string Miss);

    // Each batch has another mean than the first.
    private static Tensor<double> Batch(int step, int width, int rows = 4)
        => new(Enumerable.Range(0, rows * width)
            .Select(i => (Math.Sin(0.7 * i + 0.3) + 0.1 * i / (rows * width)) * (1 + 0.3 * step) + 0.5 * step).ToArray(),
            new[] { rows, width });

    private static Tensor<double> Labels(int step, bool oneHot)
    {
        int[] ids = Enumerable.Range(0, 4).Select(row => (row * 2 + step) % 3).ToArray();
        return oneHot
            ? new Tensor<double>(ids.SelectMany(id => Enumerable.Range(0, 3).Select(c => c == id ? 1.0 : 0.0)).ToArray(), new[] { 4, 3 })
            : new Tensor<double>(ids.Select(id => (double)id).ToArray(), new[] { 4 });
    }

    private static TResult WithCompilation<TResult>(bool compile, Func<TResult> run)
    {
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<double>.Invalidate();
            CompiledTapeTrainingStep<double>.ResetFusedStepCount();
            return run();
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    private static Run Train(bool compile, Func<LossFunctionBase<double>> loss, bool readsInput, Func<int, Tensor<double>> target,
        int outputs = 2, NeuralNetworkTaskType task = NeuralNetworkTaskType.Regression)
        => WithCompilation(compile, () =>
        {
            using var network = new Network(loss(), readsInput, outputs, task);
            network.Predict(Batch(0, 6));
            var losses = new double[Steps];
            for (int step = 0; step < Steps; step++)
            {
                network.Train(Batch(step, 6), target(step));
                losses[step] = network.GetLastLoss();
            }

            return new Run(losses, network.GetParameters().ToArray(), CompiledTapeTrainingStep<double>.GetFusedStepCount(),
                network.LastFusedGateMissReason ?? network.FusedSession.LastMissReason ?? "none recorded");
        });

    private static void RequireSame(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 9);
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task AReadOfTheBatchItself_TrainsEachBatchOnItsOwnValue(bool input)
    {
        await Task.Yield();
        Run One(bool compile) => Train(compile, () => input ? new MeanSquaredErrorLoss<double>() : new TargetReadingLoss(), input,
            step => Batch(step + 7, 2));
        var eager = One(false);
        var compiled = One(true);

        RequireSame(eager.Losses, compiled.Losses);
        RequireSame(eager.Weights, compiled.Weights);
        Assert.Equal(0, compiled.FusedSteps);
        Assert.Contains(Refused, compiled.Miss);
    }

    /// <summary>A loss that only checks its labels, or finds their class axis, keeps the compiled step.</summary>
    [Theory(Timeout = 120000)]
    [InlineData("one-hot", true)]
    [InlineData("logits one-hot", true)]
    [InlineData("logits ids", false)]
    [InlineData("sparse ids", false)]
    [InlineData("margin", true)]
    public async Task ALabelCheck_KeepsTheCompiledStep(string name, bool oneHot)
    {
        await Task.Yield();
        LossFunctionBase<double> Loss() => name switch
        {
            "one-hot" => new CategoricalCrossEntropyLoss<double>(),
            "sparse ids" => new SparseCategoricalCrossEntropyLoss<double>(),
            "margin" => new MarginLoss<double>(),
            _ => new CrossEntropyWithLogitsLoss<double>(),
        };
        Run One(bool compile) => Train(compile, Loss, readsInput: false, step => Labels(step, oneHot), outputs: 3,
            NeuralNetworkTaskType.MultiClassClassification);
        var eager = One(false);
        var compiled = One(true);

        Assert.True(compiled.FusedSteps == Steps, $"{compiled.FusedSteps} of {Steps} steps ran compiled; miss: {compiled.Miss}");
        RequireSame(eager.Losses, compiled.Losses);
        RequireSame(eager.Weights, compiled.Weights);
    }

    [Fact(Timeout = 120000)]
    public async Task AnAccumulatedStep_RefusesAReadOfTheBatchToo()
    {
        await Task.Yield();
        double[] One(bool compile) => WithCompilation(compile, () =>
        {
            using var network = new Network(new MeanSquaredErrorLoss<double>(), readsInput: true, 2, NeuralNetworkTaskType.Regression);
            network.Predict(Batch(0, 6));
            for (int step = 0; step < Steps; step++)
                network.TrainWithTapeAccumulated(Enumerable.Range(0, 3).Select(k => (Batch(step + k, 6), Batch(step + k + 7, 2))).ToList());
            if (compile) Assert.Contains(Refused, network.LastCompiledAccumulationMiss);
            return network.GetParameters().ToArray();
        });

        RequireSame(One(false), One(true));
    }

    /// <summary>
    /// The plain step traced its plan on the caller's tensors, so a later call with new ones trained on the first batch again.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ThePlainStep_TrainsOnTheBatchOfEachCall(bool readsInput)
    {
        await Task.Yield();
        double[] One(bool compile) => WithCompilation(compile, () =>
        {
            using var network = new Network(new MeanSquaredErrorLoss<double>(), readsInput, 2, NeuralNetworkTaskType.Regression);
            network.Predict(Batch(0, 6));
            network.SetTrainingMode(true);
            var layers = network.Layers.OfType<ITrainableLayer<double>>().ToList();
            var loss = new MeanSquaredErrorLoss<double>();
            // A shorter batch in between, as at the end of an epoch.
            var losses = new[] { 4, 4, 3, 4 }.Select((rows, step) => CompiledTapeTrainingStep<double>.Step(
                layers, Batch(step, 6, rows), Batch(step + 7, 2, rows), 0.001,
                x => network.Layers.Aggregate(x, (value, layer) => layer.Forward(value)), loss.ComputeTapeLoss)).ToArray();
            return losses.Concat(network.GetParameters().ToArray()).ToArray();
        });

        RequireSame(One(false), One(true));
    }
}

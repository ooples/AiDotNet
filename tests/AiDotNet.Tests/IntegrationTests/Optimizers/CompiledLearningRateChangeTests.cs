using System;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Training;
using Xunit;

namespace AiDotNetTests.IntegrationTests.Optimizers;

/// <summary>
/// A learning rate that changes between two training steps must reach the compiled step, which goes on with its moments.
/// It used to be refused, and the next step threw "Fused compiled training has already run successfully, but the current
/// step cannot engage the fused path".
/// </summary>
// Toggles the process-wide TensorCodecOptions.EnableCompilation, like the compiled-inference tests.
[Collection("NonParallelIntegration")]
public sealed class CompiledLearningRateChangeTests
{
    private const int Steps = 8;
    private const double Rate = 1e-3;

    // Networks without dropout: compiled and eager training draw different masks, so their weights cannot be compared.
    private static NeuralNetworkBase<double> Network(string name) => name switch
    {
        "FeedForward" => new FeedForwardNeuralNetwork<double>(),
        "LSTM" => new LSTMNeuralNetwork<double>(),
        "Recurrent" => new RecurrentNeuralNetwork<double>(),
        "Convolutional" => new ConvolutionalNeuralNetwork<double>(),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, null),
    };

    private static GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> Optimizer(string name) => name switch
    {
        "Adam" => new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = Rate }),
        "AdamW" => new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = Rate }),
        // Biases decay differently from weights, so the plan holds two parameter groups.
        "AdamWInGroups" => new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = Rate, ExcludeBiasAndNormFromWeightDecay = true, WeightDecay = 0.01 }),
        "Momentum" => new MomentumOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new MomentumOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = Rate }),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, null),
    };

    [Theory]
    [InlineData("FeedForward", "Adam")]
    [InlineData("LSTM", "Adam")]
    [InlineData("Recurrent", "Adam")]
    [InlineData("Convolutional", "Adam")]
    [InlineData("FeedForward", "AdamW")]
    [InlineData("FeedForward", "AdamWInGroups")]
    [InlineData("FeedForward", "Momentum")]
    public void ChangedRate_ReachesTheCompiledStep(string network, string optimizer)
    {
        // Halved once in the middle of the run.
        Check(network, optimizer, step => step < Steps / 2 ? Rate : Rate / 2);
    }

    [Theory]
    [InlineData("FeedForward")]
    [InlineData("LSTM")]
    public void RateChangedBeforeEveryStep_ReachesTheCompiledStep(string network)
    {
        // A warmup from zero and a decay, as a trainer with its own schedule sets them.
        Check(network, "Adam", step => step < 3 ? Rate * step / 3 : Rate / (step - 1));
    }

    private static void Check(string network, string optimizer, Func<int, double> rate)
    {
        using var source = Network(network);
        var (input, target) = Data(network);
        source.Predict(input);
        var start = source.GetParameters();

        var (compiled, fusedSteps) = Train(network, optimizer, start, input, target, compile: true, rate);
        var (eager, eagerFusedSteps) = Train(network, optimizer, start, input, target, compile: false, rate);
        var (constant, _) = Train(network, optimizer, start, input, target, compile: false, _ => Rate);

        Assert.Equal(Steps, fusedSteps);
        Assert.Equal(0, eagerFusedSteps);
        double update = Distance(start, eager);
        Assert.True(Distance(constant, eager) > 0.01 * update, "The change has too little effect for this test to notice a missing one.");
        double gap = Distance(compiled, eager);
        Assert.True(gap <= 1e-6 * update, $"The compiled run ends {gap:E3} away from the eager one, whose whole update is {update:E3}.");
    }

    private static (Vector<double> Weights, long FusedSteps) Train(string name, string optimizerName, Vector<double> start,
        Tensor<double> input, Tensor<double> target, bool compile, Func<int, double> rate)
    {
        bool saved = TensorCodecOptions.Current.EnableCompilation;
        try
        {
            TensorCodecOptions.Current.EnableCompilation = compile;
            using var network = Network(name);
            network.Predict(input);
            network.UpdateParameters(start);
            var optimizer = Optimizer(optimizerName);
            network.SetBaseTrainOptimizer(optimizer);
            network.SetTrainingMode(true);
            CompiledTapeTrainingStep<double>.Invalidate();
            CompiledTapeTrainingStep<double>.ResetFusedStepCount();
            for (int step = 0; step < Steps; step++)
            {
                optimizer.SetScheduledLearningRate(rate(step));
                network.Train(input, target);
            }

            return (network.GetParameters(), CompiledTapeTrainingStep<double>.GetFusedStepCount());
        }
        finally
        {
            TensorCodecOptions.Current.EnableCompilation = saved;
            CompiledTapeTrainingStep<double>.Invalidate();
            CompiledTapeTrainingStep<double>.ResetFusedStepCount();
        }
    }

    private static (Tensor<double> Input, Tensor<double> Target) Data(string network)
    {
        var (inputShape, outputShape) = network switch
        {
            "Convolutional" => (new[] { 1, 28, 28 }, new[] { 10 }),
            "Recurrent" => (new[] { 4, 128 }, new[] { 1 }),
            _ => (new[] { 128 }, new[] { 1 }),
        };
        var input = new Tensor<double>(inputShape);
        var target = new Tensor<double>(outputShape);
        var values = input.AsWritableSpan();
        for (int i = 0; i < values.Length; i++) values[i] = ((i * 37) % 19 - 9) * 0.1;
        target.AsWritableSpan()[0] = 1.0;
        return (input, target);
    }

    private static double Distance(Vector<double> first, Vector<double> second)
    {
        Assert.Equal(first.Length, second.Length);
        double sum = 0;
        for (int i = 0; i < first.Length; i++) sum += (first[i] - second[i]) * (first[i] - second[i]);
        return Math.Sqrt(sum);
    }
}

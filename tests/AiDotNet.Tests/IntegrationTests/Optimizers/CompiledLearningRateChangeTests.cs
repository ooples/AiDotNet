using System;
using System.Linq;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.LearningRateSchedulers;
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
        "AdamWithCosine" => new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = Rate,
                LearningRateScheduler = new CosineAnnealingLRScheduler(Rate, 20),
                SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            }),
        "AdamWithCosinePerEpoch" => new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = Rate,
                LearningRateScheduler = new CosineAnnealingLRScheduler(Rate, 20),
                SchedulerStepMode = SchedulerStepMode.StepPerEpoch,
            }),
        "AdamWWithWarmup" or "AdamWWithWarmupInGroups" => new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = Rate,
                WeightDecay = 0.01,
                ExcludeBiasAndNormFromWeightDecay = name.EndsWith("InGroups", StringComparison.Ordinal),
                LearningRateScheduler = new LinearWarmupScheduler(Rate, warmupSteps: 3, totalSteps: 20),
                SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            }),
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

    [Theory]
    [InlineData("FeedForward", "AdamWithCosine")]
    [InlineData("LSTM", "AdamWithCosine")]
    [InlineData("FeedForward", "AdamWWithWarmup")]
    [InlineData("FeedForward", "AdamWWithWarmupInGroups")]
    [InlineData("FeedForward", "AdamWithCosinePerEpoch")]
    public void RateSetOverASchedule_ReachesTheCompiledStep(string network, string optimizer)
    {
        // The set rate holds for one step; the schedule's next step replaces it. The plan evaluates these schedules itself
        // (all but the last), so it never saw the change and no error said so.
        Check(network, optimizer, step => step == Steps / 2 ? Rate * 5 : null, unchanged: null);
    }

    [Fact]
    public void ChangedRate_ReachesTheDataParallelPlan()
    {
        // One rank: the update runs in the compiled plan as it does for several.
        long before = CompiledTapeTrainingStep<float>.DistributedCompiledUpdateDiagnostics.Steps;
        var start = StartOfDataParallelRun();
        var changed = TrainDataParallel(start, inPlan: true, step => step < 4 ? Rate : Rate / 2);
        Assert.True(CompiledTapeTrainingStep<float>.DistributedCompiledUpdateDiagnostics.Steps >= before + 8, "the update never ran in the plan");
        var reference = TrainDataParallel(start, inPlan: false, step => step < 4 ? Rate : Rate / 2);
        var constant = TrainDataParallel(start, inPlan: false, _ => Rate);

        double update = Distance(start, reference);
        Assert.True(Distance(constant, reference) > 0.01 * update, "The change has too little effect for this test to notice a missing one.");
        Assert.True(Distance(changed, reference) <= 1e-3 * update,
            $"The data-parallel plan ends {Distance(changed, reference):E3} away from the reference, whose whole update is {update:E3}.");
    }

    private static double[] StartOfDataParallelRun()
    {
        using var network = new FeedForwardNeuralNetwork<float>();
        network.Predict(new Tensor<float>(new[] { 128 }));
        return network.GetParameters().ToArray().Select(value => (double)value).ToArray();
    }

    private static double[] TrainDataParallel(double[] start, bool inPlan, Func<int, double> rate)
    {
        bool saved = TensorCodecOptions.Current.EnableCompilation;
        var backend = new InMemoryCommunicationBackend<float>(0, 1, "rate_change_" + Guid.NewGuid().ToString("N"));
        backend.Initialize();
        using var network = new FeedForwardNeuralNetwork<float>();
        try
        {
            TensorCodecOptions.Current.EnableCompilation = true;
            var (input64, target64) = Data("FeedForward");
            var input = new Tensor<float>(new[] { 128 }, new Vector<float>(input64.ToArray().Select(value => (float)value).ToArray()));
            var target = new Tensor<float>(new[] { 1 }, new Vector<float>(target64.ToArray().Select(value => (float)value).ToArray()));
            network.Predict(input);
            network.UpdateParameters(new Vector<float>(start.Select(value => (float)value).ToArray()));
            var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null,
                new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = Rate });
            network.SetBaseTrainOptimizer(optimizer);
            network.SetTrainingMode(true);
            CompiledTapeTrainingStep<float>.Invalidate(network);
            using var coordinator = new DistributedTapeCoordinator<float>(backend, DistributedStrategy.DDP) { CompiledOptimizerUpdate = inPlan };
            network.DistributedCoordinator = coordinator;
            for (int step = 0; step < 12; step++)
            {
                optimizer.SetScheduledLearningRate(rate(step));
                network.Train(input, target);
            }

            return network.GetParameters().ToArray().Select(value => (double)value).ToArray();
        }
        finally
        {
            network.DistributedCoordinator = null;
            CompiledTapeTrainingStep<float>.Invalidate(network);
            TensorCodecOptions.Current.EnableCompilation = saved;
            backend.Shutdown();
        }
    }

    private static void Check(string network, string optimizer, Func<int, double> rate) =>
        Check(network, optimizer, step => (double?)rate(step), Rate);

    /// <param name="network">The network to train.</param>
    /// <param name="optimizer">Its optimizer.</param>
    /// <param name="rate">The rate set before each step, or null to leave the schedule's.</param>
    /// <param name="unchanged">The rate of the run the change is measured against, or null for the schedule's.</param>
    private static void Check(string network, string optimizer, Func<int, double?> rate, double? unchanged)
    {
        using var source = Network(network);
        var (input, target) = Data(network);
        source.Predict(input);
        var start = source.GetParameters();

        var (compiled, fusedSteps) = Train(network, optimizer, start, input, target, compile: true, rate);
        var (eager, eagerFusedSteps) = Train(network, optimizer, start, input, target, compile: false, rate);
        var (constant, _) = Train(network, optimizer, start, input, target, compile: false, _ => unchanged);

        Assert.Equal(Steps, fusedSteps);
        Assert.Equal(0, eagerFusedSteps);
        double update = Distance(start, eager);
        Assert.True(Distance(constant, eager) > 0.01 * update, "The change has too little effect for this test to notice a missing one.");
        double gap = Distance(compiled, eager);
        Assert.True(gap <= 1e-6 * update, $"The compiled run ends {gap:E3} away from the eager one, whose whole update is {update:E3}.");
    }

    private static (Vector<double> Weights, long FusedSteps) Train(string name, string optimizerName, Vector<double> start,
        Tensor<double> input, Tensor<double> target, bool compile, Func<int, double?> rate)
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
                if (rate(step) is { } value) optimizer.SetScheduledLearningRate(value);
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

    private static double Distance(Vector<double> first, Vector<double> second) => Distance(first.ToArray(), second.ToArray());

    private static double Distance(double[] first, double[] second)
    {
        Assert.Equal(first.Length, second.Length);
        double sum = 0;
        for (int i = 0; i < first.Length; i++) sum += (first[i] - second[i]) * (first[i] - second[i]);
        return Math.Sqrt(sum);
    }
}

using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>A paper's per-step schedule spans the run, not its number of epochs.</summary>
public class PaperScheduleRunLengthTests
{
    private const double Rate = 0.01;

    [PaperOptimizer(OptimizerKind.AdamW, LearningRate = Rate, Epochs = 1, MinLearningRate = 0,
        Schedule = LearningRateSchedulerType.CosineAnnealing, Source = "Test recipe: one epoch with cosine decay.")]
    private sealed class OneEpochProbe() : NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 4, outputSize: 2,
        layers: new List<ILayer<double>>
        {
            new DenseLayer<double>(2, (IActivationFunction<double>)new IdentityActivation<double>()),
        }));

    private static GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> Build()
        => Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
            PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(new OneEpochProbe()));

    private static ILearningRateScheduler Scheduler(GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> optimizer)
    {
        var scheduler = optimizer.LearningRateScheduler;
        Assert.NotNull(scheduler);
        return scheduler;
    }

    private static double RateAfter(ILearningRateScheduler scheduler, int steps)
    {
        for (int i = 0; i < steps; i++) scheduler.Step();
        return scheduler.CurrentLearningRate;
    }

    [Fact]
    public void OneEpochIsNotOneStep()
        => Assert.True(RateAfter(Scheduler(Build()), 5) > 0.9 * Rate);

    [Fact]
    public void TheScheduleSpansTheRun()
    {
        var optimizer = Build();
        optimizer.FitPaperScheduleToRun(1000);
        var scheduler = Scheduler(optimizer);

        Assert.Equal(Rate / 2, RateAfter(scheduler, 500), 9);
        Assert.Equal(0.0, RateAfter(scheduler, 500), 9);
    }

    [Fact]
    public void AScheduleUnderWay_AndOneTheUserSet_AreKept()
    {
        var started = Build();
        var first = Scheduler(started);
        first.Step();
        started.FitPaperScheduleToRun(1000);
        Assert.Same(first, started.LearningRateScheduler);

        var configured = Build();
        var own = new ConstantLRScheduler(0.02);
        configured.SetLearningRateScheduler(own);
        configured.FitPaperScheduleToRun(1000);
        Assert.Same(own, configured.LearningRateScheduler);
    }
}

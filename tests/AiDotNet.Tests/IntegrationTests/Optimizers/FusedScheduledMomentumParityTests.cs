using System;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNetTests.IntegrationTests.Optimizers;

/// <summary>
/// SGD momentum with a learning-rate schedule on the fused compiled step, in both velocity forms: PyTorch's
/// (v = mu*v + g; p -= lr_t*v), the default, and the classic one that keeps the rate in the velocity
/// (v = mu*v + lr_t*g; p -= v). The compiled and the eager step run the same form and can hand the velocity to each other.
/// </summary>
[Collection("FusedTrainingSerial")]
public class FusedScheduledMomentumParityTests
{
    private const int Steps = 12;

    private static NeuralNetworkArchitecture<float> MakeArch() =>
        new(inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple, inputSize: 8, outputSize: 3);

    private static (Tensor<float> x, Tensor<float> y) MakeData()
    {
        var x = new Tensor<float>(new[] { 4, 8 });
        var y = new Tensor<float>(new[] { 4, 3 });
        for (int b = 0; b < 4; b++)
        {
            for (int f = 0; f < 8; f++) x[b, f] = (((b * 8 + f) % 7) - 3) * 0.1f;
            for (int o = 0; o < 3; o++) y[b, o] = (((b * 3 + o) % 5) - 2) * 0.2f;
        }
        return (x, y);
    }

    private static MomentumOptimizer<float, Tensor<float>, Tensor<float>> Momentum(
        ILearningRateScheduler? scheduler, bool velocityIncludesLearningRate = false) =>
        new(null, new MomentumOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.05,
            InitialMomentum = 0.9,
            UseAdaptiveLearningRate = false,
            UseAdaptiveMomentum = false,
            VelocityIncludesLearningRate = velocityIncludesLearningRate,
            LearningRateScheduler = scheduler,
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
        });

    private static (Vector<float> Parameters, long FusedSteps) Run(
        Func<MomentumOptimizer<float, Tensor<float>, Tensor<float>>> factory, Vector<float> init, bool compiled, int switchAt = -1)
    {
        var optimizer = factory();
        var model = new FeedForwardNeuralNetwork<float>(MakeArch(), optimizer, new MeanSquaredErrorLoss<float>());
        model.UpdateParameters(init);
        var (x, y) = MakeData();
        var options = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
        bool saved = options.EnableCompilation;
        try
        {
            options.EnableCompilation = compiled;
            CompiledTapeTrainingStep<float>.Invalidate();
            CompiledTapeTrainingStep<float>.ResetFusedStepCount();
            for (int s = 0; s < Steps; s++)
            {
                if (s == switchAt) options.EnableCompilation = !compiled;
                model.Train(x, y);
            }
            return (model.GetParameters(), CompiledTapeTrainingStep<float>.GetFusedStepCount());
        }
        finally
        {
            options.EnableCompilation = saved;
            CompiledTapeTrainingStep<float>.Invalidate();
            CompiledTapeTrainingStep<float>.ResetFusedStepCount();
        }
    }

    private static double MaxAbsDifference(Vector<float> a, Vector<float> b)
    {
        double max = 0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs((double)a[i] - b[i]));
        return max;
    }

    private static ILearningRateScheduler WarmupThenCosine() =>
        new WarmupStableDecayScheduler(0.05, 4, 4, 8, WarmupStableDecayScheduler.DecayShape.Cosine);

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async System.Threading.Tasks.Task ScheduledMomentum_TrainsFused_AndMatchesEager(bool velocityIncludesLearningRate)
    {
        await System.Threading.Tasks.Task.CompletedTask;
        // A rate that moves every step: warm up over 4 steps, then cosine decay over the next 8.
        Func<MomentumOptimizer<float, Tensor<float>, Tensor<float>>> scheduled =
            () => Momentum(WarmupThenCosine(), velocityIncludesLearningRate);
        Func<MomentumOptimizer<float, Tensor<float>, Tensor<float>>> constant = () => Momentum(null);
        var init = new FeedForwardNeuralNetwork<float>(MakeArch(), lossFunction: new MeanSquaredErrorLoss<float>()).GetParameters();

        var fused = Run(scheduled, init, compiled: true);
        var eager = Run(scheduled, init, compiled: false);
        // Control: the same momentum at a constant rate, where both forms agree; its drift is float round-off.
        double floor = MaxAbsDifference(Run(constant, init, compiled: true).Parameters, Run(constant, init, compiled: false).Parameters);

        Assert.Equal(Steps, fused.FusedSteps);
        Assert.True(MaxAbsDifference(eager.Parameters, init) > 1e-3, "training did not move the parameters.");
        double divergence = MaxAbsDifference(fused.Parameters, eager.Parameters);
        Assert.True(divergence <= 4 * Math.Max(floor, 1e-6),
            $"scheduled momentum: fused diverged from eager by {divergence:E3}; constant-rate momentum drifts {floor:E3}.");
        // The two forms are different trainings once the rate moves.
        double forms = MaxAbsDifference(eager.Parameters,
            Run(() => Momentum(WarmupThenCosine(), !velocityIncludesLearningRate), init, compiled: false).Parameters);
        Assert.True(forms > 1e-3, $"the two velocity forms differ by only {forms:E3} under a changing rate.");
    }

    /// <summary>
    /// Training that starts eagerly and moves to the compiled plan hands its velocity over. The eager velocity used to
    /// carry the learning rate and the plan's did not, so the handed-over momentum was too small by that factor.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async System.Threading.Tasks.Task EagerThenCompiled_KeepsTheMomentum(bool velocityIncludesLearningRate, bool scheduled)
    {
        await System.Threading.Tasks.Task.CompletedTask;
        Func<MomentumOptimizer<float, Tensor<float>, Tensor<float>>> factory =
            () => Momentum(scheduled ? WarmupThenCosine() : null, velocityIncludesLearningRate);
        var init = new FeedForwardNeuralNetwork<float>(MakeArch(), lossFunction: new MeanSquaredErrorLoss<float>()).GetParameters();

        var eager = Run(factory, init, compiled: false);
        var mixed = Run(factory, init, compiled: false, switchAt: 5);

        Assert.Equal(Steps - 5, mixed.FusedSteps);
        double divergence = MaxAbsDifference(mixed.Parameters, eager.Parameters);
        Assert.True(divergence <= 1e-5, $"switching to the compiled step moved the result by {divergence:E3}.");
    }

    /// <summary>
    /// A compiled run with a schedule saved by 0.236.1 kept the rate inside the plan's velocity. Restored into today's
    /// default it continues: the next step is the one the saved run would have taken, compiled or eager.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async System.Threading.Tasks.Task ScheduledPlanStateOfAnEarlierVersion_Continues(bool resumeCompiled)
    {
        await System.Threading.Tasks.Task.CompletedTask;
        var (x, y) = MakeData();
        var options = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
        bool saved = options.EnableCompilation;
        try
        {
            options.EnableCompilation = true;
            CompiledTapeTrainingStep<float>.Invalidate();
            var source = Momentum(WarmupThenCosine(), velocityIncludesLearningRate: true);
            var sourceModel = new FeedForwardNeuralNetwork<float>(MakeArch(), source, new MeanSquaredErrorLoss<float>());
            for (int s = 0; s < 6; s++) sourceModel.Train(x, y);
            var checkpointed = sourceModel.GetParameters();
            byte[] state = AiDotNet.Tests.UnitTests.Optimizers.MomentumVelocityFormTests.AsWrittenBy0236(source.Serialize());
            sourceModel.Train(x, y);
            var expected = sourceModel.GetParameters();

            CompiledTapeTrainingStep<float>.Invalidate();
            options.EnableCompilation = resumeCompiled;
            var restored = Momentum(WarmupThenCosine());
            var resumed = new FeedForwardNeuralNetwork<float>(MakeArch(), restored, new MeanSquaredErrorLoss<float>());
            resumed.UpdateParameters(checkpointed);
            restored.Deserialize(state);
            CompiledTapeTrainingStep<float>.ResetFusedStepCount();
            resumed.Train(x, y);

            Assert.Equal(resumeCompiled ? 1 : 0, CompiledTapeTrainingStep<float>.GetFusedStepCount());
            Assert.True(MaxAbsDifference(expected, checkpointed) > 1e-3, "the resumed step did not move the parameters.");
            double divergence = MaxAbsDifference(resumed.GetParameters(), expected);
            Assert.True(divergence <= 1e-6, $"the resumed step differs from the saved run's by {divergence:E3}.");
        }
        finally
        {
            options.EnableCompilation = saved;
            CompiledTapeTrainingStep<float>.Invalidate();
            CompiledTapeTrainingStep<float>.ResetFusedStepCount();
        }
    }
}

using AiDotNet.Enums;
using AiDotNet.Finance.Trading.Factors;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// A training forward that leaves the model in evaluation mode turns dropout and batch-norm training off for the rest of
/// training, silently. 19 finance models did that through their inference path; the training step now refuses it.
/// </summary>
public sealed class TrainingForwardModeGuardTests
{
    private static NeuralNetworkArchitecture<double> SmallRegression() => new(
        inputType: InputType.OneDimensional,
        taskType: NeuralNetworkTaskType.Regression,
        inputSize: 4,
        outputSize: 1);

    private static (Tensor<double> Input, Tensor<double> Target) Batch(int features)
    {
        var input = new Tensor<double>(new[] { 4, features });
        for (int i = 0; i < input.Length; i++) input[i] = (i % 7) * 0.1;
        var target = new Tensor<double>(new[] { 4, 1 });
        for (int i = 0; i < target.Length; i++) target[i] = i * 0.25;
        return (input, target);
    }

    /// <summary>Goes through an inference path that switches to evaluation mode and never switches back.</summary>
    private sealed class LeavesEvaluationMode : FeedForwardNeuralNetwork<double>
    {
        public LeavesEvaluationMode() : base(SmallRegression()) { }

        public override Tensor<double> ForwardForTraining(Tensor<double> input)
        {
            SetTrainingMode(false);
            return base.ForwardForTraining(input);
        }
    }

    /// <summary>Switches to evaluation mode for a moment and restores the training mode before returning.</summary>
    private sealed class RestoresTheMode : FeedForwardNeuralNetwork<double>
    {
        public RestoresTheMode() : base(SmallRegression()) { }

        public int TrainingForwards { get; private set; }

        public override Tensor<double> ForwardForTraining(Tensor<double> input)
        {
            SetTrainingMode(false);
            SetTrainingMode(true);
            TrainingForwards++;
            return base.ForwardForTraining(input);
        }
    }

    [Fact]
    public void Train_RefusesATrainingForwardThatLeavesEvaluationMode()
    {
        var model = new LeavesEvaluationMode();
        var (input, target) = Batch(4);

        var error = Assert.Throws<InvalidOperationException>(() => model.Train(input, target));

        Assert.Contains(nameof(LeavesEvaluationMode), error.Message);
        Assert.Contains("evaluation mode", error.Message);
    }

    [Fact]
    public void Train_AllowsATrainingForwardThatRestoresTheMode()
    {
        var model = new RestoresTheMode();
        var (input, target) = Batch(4);

        var before = model.GetParameters().ToArray();

        model.Train(input, target);

        Assert.True(model.TrainingForwards > 0, "The training step never ran the overridden forward.");
        Assert.NotEqual(before, model.GetParameters().ToArray());
    }

    /// <summary>Switches to evaluation mode and fails on its first training forward only.</summary>
    private sealed class FailsOnceInEvaluationMode : FeedForwardNeuralNetwork<double>
    {
        private int _calls;

        public FailsOnceInEvaluationMode() : base(SmallRegression()) { }

        public bool? ModeOfTheNextForward { get; private set; }

        public override Tensor<double> ForwardForTraining(Tensor<double> input)
        {
            if (_calls++ == 0)
            {
                SetTrainingMode(false);
                throw new InvalidOperationException("transient failure");
            }
            ModeOfTheNextForward ??= IsTrainingMode;
            return base.ForwardForTraining(input);
        }
    }

    [Fact]
    public void Train_AfterAForwardFailsInEvaluationMode_TheNextForwardRunsInTrainingMode()
    {
        // The fused step retries a failed step on the eager tape. Left in evaluation mode by the failed forward, the
        // retry would start out of training mode, pass the check and train with dropout off.
        var model = new FailsOnceInEvaluationMode();
        var (input, target) = Batch(4);

        try { model.Train(input, target); }
        catch (InvalidOperationException) { model.Train(input, target); }

        Assert.True(model.ModeOfTheNextForward, "The training forward after the failure ran in evaluation mode.");
    }

    /// <summary>Leaves evaluation mode on the eager tape step (no fused session).</summary>
    private sealed class EagerLeavesEvaluationMode : FeedForwardNeuralNetwork<double>
    {
        public EagerLeavesEvaluationMode() : base(SmallRegression()) { }

        protected override bool SupportsFusedCompiledTraining => false;

        public override Tensor<double> ForwardForTraining(Tensor<double> input)
        {
            SetTrainingMode(false);
            return base.ForwardForTraining(input);
        }
    }

    [Fact]
    public void Train_RefusedOnTheEagerStep_DoesNotLeaveTheStepTapeCurrent()
    {
        // The step tape stays the thread's current tape until disposed; a refusal thrown before its using declaration
        // left later work on this thread recording onto it.
        var model = new EagerLeavesEvaluationMode();
        var (input, target) = Batch(4);

        Assert.Throws<InvalidOperationException>(() => model.Train(input, target));

        Assert.Null(GradientTape<double>.Current);
    }

    /// <summary>Custom objectives that switch to evaluation mode, on the eager step (no fused session).</summary>
    private sealed class EagerObjectiveLeavesEvaluationMode : FeedForwardNeuralNetwork<double>
    {
        public EagerObjectiveLeavesEvaluationMode() : base(SmallRegression()) { }

        protected override bool SupportsFusedCompiledTraining => false;

        public double StepObjective(Tensor<double> x, Tensor<double> y) => TrainWithCustomObjective(x, y, (input, target) =>
        {
            var loss = new MeanSquaredErrorLoss<double>().ComputeTapeLoss(ForwardForTraining(input), target);
            SetTrainingMode(false);
            return loss;
        });

        public double StepLoss(Tensor<double> x, Tensor<double> y) => TrainWithCustomLoss(x, prediction =>
        {
            var loss = new MeanSquaredErrorLoss<double>().ComputeTapeLoss(prediction, y);
            SetTrainingMode(false);
            return loss;
        });
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EagerCustomStep_RefusesAnObjectiveThatLeavesEvaluationMode_BeforeUpdatingTheParameters(bool customLoss)
    {
        var model = new EagerObjectiveLeavesEvaluationMode();
        var (input, target) = Batch(4);
        model.Predict(input);
        model.SetTrainingMode(true);
        var before = model.GetParameters().ToArray();

        var error = Assert.Throws<InvalidOperationException>(() =>
            customLoss ? model.StepLoss(input, target) : model.StepObjective(input, target));

        Assert.Contains("evaluation mode", error.Message);
        Assert.True(model.IsTrainingMode, "The refused step left the model in evaluation mode.");
        Assert.Equal(before, model.GetParameters().ToArray());
    }

    private static AlphaFactorModel<double> SmallAlphaFactorModel() => new(
        new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 6,
            outputSize: 3),
        new AlphaFactorOptions<double> { NumFeatures = 6, NumAssets = 3, NumFactors = 2, HiddenDimension = 8 });

    [Fact]
    public void AlphaFactorModel_TrainingForward_StaysInTrainingMode()
    {
        var model = SmallAlphaFactorModel();
        model.SetTrainingMode(true);
        var (input, _) = Batch(6);

        model.ForwardForTraining(input);

        Assert.True(model.IsTrainingMode, "AlphaFactorModel's training forward switched to evaluation mode, which turns dropout off.");
    }

    [Fact]
    public void AlphaFactorModel_Predict_RunsInInferenceMode_AndRestoresTheMode()
    {
        var model = SmallAlphaFactorModel();
        var (input, _) = Batch(6);

        // Inference mode makes a prediction repeatable: dropout off, batch normalization on its running statistics.
        model.SetTrainingMode(true);
        var first = model.Predict(input);
        var second = model.Predict(input);

        Assert.True(model.IsTrainingMode, "Predict left the model in evaluation mode.");
        Assert.Equal(first.ToArray(), second.ToArray());
    }
}

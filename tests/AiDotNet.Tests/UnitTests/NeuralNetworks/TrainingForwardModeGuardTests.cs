using AiDotNet.Enums;
using AiDotNet.Finance.Trading.Factors;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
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

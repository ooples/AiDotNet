using System;
using System.Linq;
using AiDotNet.Data.Structures;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// Issue #3000: MetaDiff, MetaDDPM and LoRARecycle conditioned their generated weights on the support inputs only, so
/// relabeling the support set left the adapted model bit-identical; MetaLoRA and MetaLoRABank adaptation did not
/// move the predictions. Each check compares two identically seeded learners, so sampling noise cannot explain a
/// difference, and a same-label control must agree exactly.
/// </summary>
public class SupportLabelConditioningTests
{
    private static readonly double[,] SupportX = { { 3, .2, 0 }, { 2.8, -.1, .3 }, { .1, 3, .2 }, { -.2, 3.1, 0 }, { 0, .3, 2.9 }, { .2, 0, 3.2 } };
    private static readonly double[,] QueryX = { { 2.9, .1, .1 }, { .1, 2.7, -.1 }, { .2, .1, 3 }, { 3.1, .3, -.2 }, { -.1, 3.2, .2 }, { .1, -.2, 2.8 } };
    private static readonly double[] Labels = { 0, 0, 1, 1, 2, 2 };
    private static readonly double[] Relabeled = { 2, 2, 0, 0, 1, 1 };

    private static MetaLearningTask<double, Matrix<double>, Vector<double>> Task(double[] labels) => new()
    {
        SupportSetX = new Matrix<double>(SupportX),
        SupportSetY = new Vector<double>(labels),
        QuerySetX = new Matrix<double>(QueryX),
        QuerySetY = new Vector<double>(new double[] { 0, 1, 2, 0, 1, 2 }),
        NumWays = 3,
        NumShots = 2,
        NumQueryPerClass = 2,
        Name = "relabel"
    };

    private static double[] AdaptAndPredict(
        Func<IMetaLearner<double, Matrix<double>, Vector<double>>> create, double[] labels, bool metaTrainFirst)
    {
        var learner = create();
        if (metaTrainFirst)
            // Both labelings, so a bank-based learner holds distinct adapters to select between: a single adapter
            // gets weight 1 for every embedding and would make the comparison vacuous.
            learner.MetaTrain(new TaskBatch<double, Matrix<double>, Vector<double>>(
                new[] { Task(Labels), Task(Relabeled) }));
        return learner.Adapt(Task(labels)).Predict(new Matrix<double>(QueryX)).ToArray();
    }

    private static void AssertUsesSupportLabels(
        Func<IMetaLearner<double, Matrix<double>, Vector<double>>> create, bool metaTrainFirst)
    {
        var original = AdaptAndPredict(create, Labels, metaTrainFirst);
        var control = AdaptAndPredict(create, Labels, metaTrainFirst);
        var relabeled = AdaptAndPredict(create, Relabeled, metaTrainFirst);

        Assert.Equal(original, control);
        double change = original.Zip(relabeled, (a, b) => Math.Abs(a - b)).Max();
        Assert.True(change > 1e-6, $"relabeling the support set changed the predictions by only {change}");
    }

    [Fact]
    [Trait("category", "unit")]
    public void MetaDiff_adaptation_depends_on_support_labels() => AssertUsesSupportLabels(
        () => new MetaDiffAlgorithm<double, Matrix<double>, Vector<double>>(
            new MetaDiffOptions<double, Matrix<double>, Vector<double>>(new LinearVectorModel(3))
            {
                LossFunction = new MeanSquaredErrorLoss<double>(), Seed = 7, DiffusionSteps = 10, SamplingSteps = 5
            }),
        metaTrainFirst: false);

    [Fact]
    [Trait("category", "unit")]
    public void MetaDDPM_adaptation_depends_on_support_labels() => AssertUsesSupportLabels(
        () => new MetaDDPMAlgorithm<double, Matrix<double>, Vector<double>>(
            new MetaDDPMOptions<double, Matrix<double>, Vector<double>>(new LinearVectorModel(3))
            {
                LossFunction = new MeanSquaredErrorLoss<double>(), Seed = 7, NumTimesteps = 10, SamplingSteps = 5
            }),
        metaTrainFirst: false);

    [Fact]
    [Trait("category", "unit")]
    public void LoRARecycle_adaptation_from_a_filled_bank_depends_on_support_labels() => AssertUsesSupportLabels(
        () => new LoRARecycleAlgorithm<double, Matrix<double>, Vector<double>>(
            new LoRARecycleOptions<double, Matrix<double>, Vector<double>>(new LinearVectorModel(3))
            {
                LossFunction = new MeanSquaredErrorLoss<double>(), Seed = 7
            }),
        metaTrainFirst: true);

    private static void AssertAdaptationMovesPredictions(IMetaLearner<double, Matrix<double>, Vector<double>> learner)
    {
        var unadapted = learner.GetMetaModel().Predict(new Matrix<double>(QueryX)).ToArray();
        var adapted = learner.Adapt(Task(Labels)).Predict(new Matrix<double>(QueryX)).ToArray();
        double change = unadapted.Zip(adapted, (a, b) => Math.Abs(a - b)).Max();
        Assert.True(change > 1e-2, $"adaptation moved the predictions by only {change}");
    }

    [Fact]
    [Trait("category", "unit")]
    public void MetaLoRA_adaptation_changes_the_model() => AssertAdaptationMovesPredictions(
        new MetaLoRAAlgorithm<double, Matrix<double>, Vector<double>>(
            new MetaLoRAOptions<double, Matrix<double>, Vector<double>>(new LinearVectorModel(3))
            {
                LossFunction = new MeanSquaredErrorLoss<double>(), Seed = 7, InnerLearningRate = 0.05, AdaptationSteps = 5
            }));

    [Fact]
    [Trait("category", "unit")]
    public void MetaLoRABank_adaptation_changes_the_model() => AssertAdaptationMovesPredictions(
        new MetaLoRABankAlgorithm<double, Matrix<double>, Vector<double>>(
            new MetaLoRABankOptions<double, Matrix<double>, Vector<double>>(new LinearVectorModel(3))
            {
                LossFunction = new MeanSquaredErrorLoss<double>(), Seed = 7, InnerLearningRate = 0.05, AdaptationSteps = 5
            }));

    [Fact]
    [Trait("category", "unit")]
    public void MetaLoRABank_gate_learns_from_the_query_gradient()
    {
        var learner = new MetaLoRABankAlgorithm<double, Matrix<double>, Vector<double>>(
            new MetaLoRABankOptions<double, Matrix<double>, Vector<double>>(new LinearVectorModel(3))
            {
                LossFunction = new MeanSquaredErrorLoss<double>(), Seed = 7, InnerLearningRate = 0.05, AdaptationSteps = 2
            });
        var before = learner.GatingParameters.ToArray();
        learner.MetaTrain(new TaskBatch<double, Matrix<double>, Vector<double>>(new[] { Task(Labels) }));
        var after = learner.GatingParameters.ToArray();

        Assert.Equal(before.Length, after.Length);
        Assert.All(after, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.True(before.Zip(after, (a, b) => Math.Abs(a - b)).Max() > 0, "the gate was not updated");
    }
}

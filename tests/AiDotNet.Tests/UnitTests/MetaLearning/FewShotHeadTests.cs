using System;
using System.Linq;
using AiDotNet.Data.Structures;
using AiDotNet.Interfaces;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// Issue #2979: adapted few-shot models must apply the algorithm's head to the query embeddings, so the support
/// labels reach <c>Predict</c>. The episode is the issue's 3-way 2-shot episode with an identity embedding, so the
/// head is compared with its numpy closed form directly.
/// </summary>
public class FewShotHeadTests
{
    private static readonly double[,] SupportX = { { 3, .2, 0 }, { 2.8, -.1, .3 }, { .1, 3, .2 }, { -.2, 3.1, 0 }, { 0, .3, 2.9 }, { .2, 0, 3.2 } };
    private static readonly double[,] QueryX = { { 2.9, .1, .1 }, { .1, 2.7, -.1 }, { .2, .1, 3 }, { 3.1, .3, -.2 }, { -.1, 3.2, .2 }, { .1, -.2, 2.8 } };
    private static readonly double[] Labels = { 0, 0, 1, 1, 2, 2 };

    // Relabeling 0 -> 2, 1 -> 0, 2 -> 1.
    private static readonly int[] Relabel = { 2, 0, 1 };

    private static TensorEmbeddingModel Identity()
    {
        var model = new TensorEmbeddingModel(3, 3);
        // Weights row e holds the coefficients of embedding e; the 3 biases follow.
        model.SetParameters(new Vector<double>(new double[] { 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0 }));
        return model;
    }

    private static MetaLearningTask<double, Matrix<double>, Tensor<double>> Task(double[] labels) => new()
    {
        SupportSetX = new Matrix<double>(SupportX),
        SupportSetY = new Tensor<double>(new[] { labels.Length }, new Vector<double>(labels)),
        QuerySetX = new Matrix<double>(QueryX),
        QuerySetY = new Tensor<double>(new[] { 6 }, new Vector<double>(new double[] { 0, 1, 2, 0, 1, 2 }.Select(l => labels == Labels ? l : (double)Relabel[(int)l]).ToArray())),
        NumWays = 3,
        NumShots = 2,
        NumQueryPerClass = 2,
        Name = "issue-2979"
    };

    private static double[] Relabeled() => Labels.Select(l => (double)Relabel[(int)l]).ToArray();

    private static Tensor<double> Logits(IModel<Matrix<double>, Tensor<double>, ModelMetadata<double>> adapted)
    {
        var head = Assert.IsType<FewShotHeadModel<double, Matrix<double>, Tensor<double>>>(adapted);
        Assert.Equal(new[] { 0, 1, 2 }, head.ClassLabels);
        return head.Logits(new Matrix<double>(QueryX));
    }

    private static void AssertRow(double[] expected, Tensor<double> logits, int row, int precision)
    {
        for (int c = 0; c < expected.Length; c++)
            Assert.Equal(expected[c], logits[row, c], precision);
    }

    /// <summary>Relabeling the support set permutes the score columns: column Relabel[c] now holds class c's scores.</summary>
    private static void AssertRelabelPermutesColumns(IMetaLearner<double, Matrix<double>, Tensor<double>> learner)
    {
        var original = Logits(learner.Adapt(Task(Labels)));
        var relabeled = Logits(learner.Adapt(Task(Relabeled())));
        for (int q = 0; q < 6; q++)
            for (int c = 0; c < 3; c++)
                Assert.Equal(original[q, c], relabeled[q, Relabel[c]], 10);
    }

    [Fact]
    [Trait("category", "unit")]
    public void SimpleShot_scores_are_negative_squared_distances_to_L2N_centroids()
    {
        var learner = new SimpleShotAlgorithm<double, Matrix<double>, Tensor<double>>(
            new SimpleShotOptions<double, Matrix<double>, Tensor<double>>(Identity()) { NormalizationType = "L2", DistanceMetric = "euclidean" });

        // numpy: L2-normalize, class means, -||q - c||^2.
        AssertRow(new[] { -7.20807523e-04, -1.95660982, -1.86189531 }, Logits(learner.Adapt(Task(Labels))), 0, 6);
        AssertRelabelPermutesColumns(learner);
    }

    [Fact]
    [Trait("category", "unit")]
    public void R2D2_scores_are_the_ridge_regression_closed_form()
    {
        var learner = new R2D2Algorithm<double, Matrix<double>, Tensor<double>>(
            new R2D2Options<double, Matrix<double>, Tensor<double>>(Identity()) { Lambda = 1.0, LearnLambda = false });

        // numpy: W = S^T (S S^T + I)^-1 Y, scores Q W.
        AssertRow(new[] { 0.94007505, 0.01652468, -0.0126104 }, Logits(learner.Adapt(Task(Labels))), 0, 6);
        AssertRelabelPermutesColumns(learner);
    }

    [Fact]
    [Trait("category", "unit")]
    public void SimpleShot_meta_training_moves_the_embedding_through_the_head()
    {
        // The embedding differentiates the episode objective on a tape, so the loss falls because of the head's
        // gradient and not because of a fixed fake one.
        var learner = new SimpleShotAlgorithm<double, Matrix<double>, Tensor<double>>(
            new SimpleShotOptions<double, Matrix<double>, Tensor<double>>(new TensorEmbeddingModel(3, 3, tapeGradients: true)) { OuterLearningRate = 0.05 });
        double first = learner.MetaTrain(new TaskBatch<double, Matrix<double>, Tensor<double>>(new[] { Task(Labels) }));
        double later = first;
        for (int i = 0; i < 20; i++)
            later = learner.MetaTrain(new TaskBatch<double, Matrix<double>, Tensor<double>>(new[] { Task(Labels) }));
        Assert.False(double.IsNaN(later));
        Assert.True(later < first, $"query cross-entropy did not fall: {first} -> {later}");
    }

    [Fact]
    [Trait("category", "unit")]
    public void Tape_embedding_fixture_gradient_matches_finite_differences()
    {
        // The fixture's tape gradient of a squared-error loss against central differences of the same loss.
        var model = new TensorEmbeddingModel(3, 3, tapeGradients: true);
        var x = new Matrix<double>(SupportX);
        var target = new Tensor<double>(new[] { 6, 3 }, new Vector<double>(Enumerable.Range(0, 18).Select(i => Math.Sin(i)).ToArray()));
        var loss = new AiDotNet.LossFunctions.MeanSquaredErrorLoss<double>();
        var gradient = model.ComputeGradients(x, target, loss);
        var theta = model.GetParameters();
        double Loss(Vector<double> p)
        {
            model.SetParameters(p);
            return loss.CalculateLoss(model.Predict(x).ToVector(), target.ToVector());
        }

        for (int i = 0; i < theta.Length; i++)
        {
            var plus = theta.Clone();
            var minus = theta.Clone();
            plus[i] += 1e-6;
            minus[i] -= 1e-6;
            Assert.Equal((Loss(plus) - Loss(minus)) / 2e-6, gradient[i], 6);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Embedding_that_ignores_the_episode_objective_gets_the_objective_gradient()
    {
        // TensorEmbeddingModel without a tape returns 0.001 (i + 1) whatever loss it is handed, the way a network that
        // differentiates its own loss against the placeholder targets would. The learner must notice that the episode
        // objective never ran and estimate the objective's gradient instead of applying the network's.
        var model = new TensorEmbeddingModel(3, 3);
        var learner = new SimpleShotAlgorithm<double, Matrix<double>, Tensor<double>>(
            new SimpleShotOptions<double, Matrix<double>, Tensor<double>>(model) { OuterLearningRate = 0.05 });
        var before = learner.BaseModel.GetParameters();
        learner.MetaTrain(new TaskBatch<double, Matrix<double>, Tensor<double>>(new[] { Task(Labels) }));
        var after = learner.BaseModel.GetParameters();
        var ratios = Enumerable.Range(0, before.Length).Select(i => (before[i] - after[i]) / (0.001 * (i + 1))).ToArray();
        Assert.True(ratios.Max() - ratios.Min() > 1e-6,
            "The update is a multiple of the model's own (ignored-loss) gradient, so the objective was never differentiated.");
    }

    public static TheoryData<string> HeadAlgorithms() => new() { "MetaBaseline", "LaplacianShot", "TIM", "PTMAP", "FRN" };

    private static IMetaLearner<double, Matrix<double>, Tensor<double>> Create(string name) => name switch
    {
        "MetaBaseline" => new MetaBaselineAlgorithm<double, Matrix<double>, Tensor<double>>(new MetaBaselineOptions<double, Matrix<double>, Tensor<double>>(Identity())),
        "LaplacianShot" => new LaplacianShotAlgorithm<double, Matrix<double>, Tensor<double>>(new LaplacianShotOptions<double, Matrix<double>, Tensor<double>>(Identity())),
        "TIM" => new TIMAlgorithm<double, Matrix<double>, Tensor<double>>(new TIMOptions<double, Matrix<double>, Tensor<double>>(Identity())),
        "PTMAP" => new PTMAPAlgorithm<double, Matrix<double>, Tensor<double>>(new PTMAPOptions<double, Matrix<double>, Tensor<double>>(Identity())),
        "FRN" => new FRNAlgorithm<double, Matrix<double>, Tensor<double>>(new FRNOptions<double, Matrix<double>, Tensor<double>>(Identity())),
        _ => throw new ArgumentException(name)
    };

    [Theory]
    [Trait("category", "unit")]
    [MemberData(nameof(HeadAlgorithms))]
    public void Adapted_heads_follow_the_support_labels(string name)
    {
        var learner = Create(name);
        AssertRelabelPermutesColumns(learner);

        // Every query of this well-separated episode goes to its own class.
        var logits = Logits(learner.Adapt(Task(Labels)));
        var truth = new[] { 0, 1, 2, 0, 1, 2 };
        for (int q = 0; q < 6; q++)
        {
            int best = Enumerable.Range(0, 3).OrderByDescending(c => logits[q, c]).First();
            Assert.True(best == truth[q], $"{name}: query {q} scored as class {best}");
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Neural_process_predictions_follow_the_context_and_ignore_its_order()
    {
        var learner = new CNPAlgorithm<double, Matrix<double>, Tensor<double>>(
            new CNPOptions<double, Matrix<double>, Tensor<double>>(Identity()) { RepresentationDim = 8 });
        var targets = new double[] { 0.5, 0.7, -1.2, -1.0, 2.0, 2.3 };
        MetaLearningTask<double, Matrix<double>, Tensor<double>> Regression(double[,] x, double[] y) => new()
        {
            SupportSetX = new Matrix<double>(x),
            SupportSetY = new Tensor<double>(new[] { y.Length }, new Vector<double>(y)),
            QuerySetX = new Matrix<double>(QueryX),
            QuerySetY = new Tensor<double>(new[] { 6 }, new Vector<double>(new double[6])),
            Name = "cnp"
        };

        var task = Regression(SupportX, targets);
        for (int i = 0; i < 5; i++)
            learner.MetaTrain(new TaskBatch<double, Matrix<double>, Tensor<double>>(new[] { task }));

        var adapted = Assert.IsType<NeuralProcessModel<double, Matrix<double>, Tensor<double>>>(learner.Adapt(task));
        var (mean, std) = adapted.PredictDistribution(new Matrix<double>(QueryX));
        Assert.Equal(new[] { 6, 1 }, mean.Shape);
        Assert.All(std.ToArray(), s => Assert.True(s > 0.0999));

        // Negated context labels give a different prediction.
        var negated = Assert.IsType<NeuralProcessModel<double, Matrix<double>, Tensor<double>>>(
            learner.Adapt(Regression(SupportX, targets.Select(t => -t).ToArray())));
        Assert.True(mean.ToArray().Zip(negated.PredictDistribution(new Matrix<double>(QueryX)).Mean.ToArray(), (a, b) => Math.Abs(a - b)).Max() > 1e-6);

        // Reversing the context order changes nothing.
        int n = targets.Length;
        var reversedX = new double[n, 3];
        for (int r = 0; r < n; r++)
            for (int c = 0; c < 3; c++)
                reversedX[r, c] = SupportX[n - 1 - r, c];
        var reversed = Assert.IsType<NeuralProcessModel<double, Matrix<double>, Tensor<double>>>(
            learner.Adapt(Regression(reversedX, targets.Reverse().ToArray())));
        var reversedMean = reversed.PredictDistribution(new Matrix<double>(QueryX)).Mean.ToArray();
        var original = mean.ToArray();
        for (int q = 0; q < original.Length; q++)
            Assert.Equal(original[q], reversedMean[q], 10);
    }
}

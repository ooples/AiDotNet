using System;
using System.Linq;
using AiDotNet.Data.Structures;
using AiDotNet.Interfaces;
using AiDotNet.MetaLearning;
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

    private static TensorEmbeddingModel TapeIdentity()
    {
        var model = new TensorEmbeddingModel(3, 3, tapeGradients: true);
        model.SetParameters(new Vector<double>(new double[] { 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0 }));
        return model;
    }

    public static TheoryData<string> LearnedHeadAlgorithms() => new()
    {
        // FewTURE is not listed: its head weights each example's tokens by a softmax over that example's tokens, and
        // these vector embeddings are one token each, so the weight is identically 1 and its importance network gets
        // no gradient. FewTURE_importance_network_gets_no_gradient_from_single_token_examples pins that.
        "DKT", "HyperShot", "FEAT", "SetFeat", "VERSA", "DPGN", "ConstellationNet", "SNAIL", "CAML", "ContextMetaRL",
    };

    [Fact]
    [Trait("category", "unit")]
    public void FewTURE_importance_network_trains_on_multi_token_examples()
    {
        // Two tokens per example: the softmax over each example's tokens now depends on the importance scores, so
        // meta-training reaches the token-importance network as well as the embedding network.
        var model = new TensorEmbeddingModel(3, 6, tapeGradients: true, tokens: 2);
        var learner = new FewTUREAlgorithm<double, Matrix<double>, Tensor<double>>(
            new FewTUREOptions<double, Matrix<double>, Tensor<double>>(model) { OuterLearningRate = 0.05 });
        var batch = new TaskBatch<double, Matrix<double>, Tensor<double>>(new[] { Task(Labels) });
        learner.MetaTrain(batch);
        var learnerBefore = learner.GetParameters();
        var embeddingBefore = learner.BaseModel.GetParameters();
        Assert.True(learnerBefore.Length > embeddingBefore.Length, "FewTURE: the head is not part of the learner's parameters.");

        double loss = learner.MetaTrain(batch);
        Assert.False(double.IsNaN(loss) || double.IsInfinity(loss), $"FewTURE: loss {loss}");
        int learnerChanged = Changed(learnerBefore, learner.GetParameters());
        int embeddingChanged = Changed(embeddingBefore, learner.BaseModel.GetParameters());
        Assert.True(embeddingChanged > 0, "FewTURE: meta-training did not reach the embedding network.");
        Assert.True(learnerChanged > embeddingChanged, $"FewTURE: meta-training did not reach the head ({learnerChanged} vs {embeddingChanged}).");

        var prediction = learner.Adapt(Task(Labels)).Predict(new Matrix<double>(QueryX));
        Assert.All(prediction.ToVector().ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }

    [Fact]
    [Trait("category", "unit")]
    public void FewTURE_importance_network_gets_no_gradient_from_single_token_examples()
    {
        // softmax over a single token is 1 whatever the importance score, so meta-training moves the embedding
        // network and leaves the token-importance network where it was; the head is still saved with the learner.
        var learner = CreateLearned("FewTURE");
        var batch = new TaskBatch<double, Matrix<double>, Tensor<double>>(new[] { Task(Labels) });
        learner.MetaTrain(batch);
        var learnerBefore = learner.GetParameters();
        var embeddingBefore = learner.BaseModel.GetParameters();
        Assert.True(learnerBefore.Length > embeddingBefore.Length, "FewTURE: the head is not part of the learner's parameters.");

        double loss = learner.MetaTrain(batch);
        Assert.False(double.IsNaN(loss) || double.IsInfinity(loss), $"FewTURE: loss {loss}");
        int learnerChanged = Changed(learnerBefore, learner.GetParameters());
        int embeddingChanged = Changed(embeddingBefore, learner.BaseModel.GetParameters());
        Assert.True(embeddingChanged > 0, "FewTURE: meta-training did not reach the embedding network.");
        Assert.Equal(embeddingChanged, learnerChanged);
    }

    private static MetaLearnerBase<double, Matrix<double>, Tensor<double>> CreateLearned(string name)
    {
        var model = TapeIdentity();
        return name switch
        {
            "DKT" => new DKTAlgorithm<double, Matrix<double>, Tensor<double>>(new DKTOptions<double, Matrix<double>, Tensor<double>>(model) { OuterLearningRate = 0.05 }),
            "HyperShot" => new HyperShotAlgorithm<double, Matrix<double>, Tensor<double>>(new HyperShotOptions<double, Matrix<double>, Tensor<double>>(model) { OuterLearningRate = 0.05, HypernetHiddenDim = 8 }),
            "FEAT" => new FEATAlgorithm<double, Matrix<double>, Tensor<double>>(new FEATOptions<double, Matrix<double>, Tensor<double>>(model) { OuterLearningRate = 0.05, TransformerDim = 4 }),
            "SetFeat" => new SetFeatAlgorithm<double, Matrix<double>, Tensor<double>>(new SetFeatOptions<double, Matrix<double>, Tensor<double>>(model) { OuterLearningRate = 0.05, SetEncoderDim = 8 }),
            "VERSA" => new VERSAAlgorithm<double, Matrix<double>, Tensor<double>>(new VERSAOptions<double, Matrix<double>, Tensor<double>>(model) { OuterLearningRate = 0.05, AmortizationHiddenDim = 8 }),
            "DPGN" => new DPGNAlgorithm<double, Matrix<double>, Tensor<double>>(new DPGNOptions<double, Matrix<double>, Tensor<double>>(model) { OuterLearningRate = 0.05, NumPropagationLayers = 2, NodeFeatureDim = 8, EdgeFeatureDim = 4 }),
            "ConstellationNet" => new ConstellationNetAlgorithm<double, Matrix<double>, Tensor<double>>(new ConstellationNetOptions<double, Matrix<double>, Tensor<double>>(model) { OuterLearningRate = 0.05, NumParts = 2, PartFeatureDim = 4 }),
            "SNAIL" => new SNAILAlgorithm<double, Matrix<double>, Tensor<double>>(new SNAILOptions<double, Matrix<double>, Tensor<double>>(model) { OuterLearningRate = 0.05, AttentionKeyDim = 4, AttentionValueDim = 4, NumTCFilters = 4, MaxSequenceLength = 16 }),
            "CAML" => new CAMLAlgorithm<double, Matrix<double>, Tensor<double>>(new CAMLOptions<double, Matrix<double>, Tensor<double>>(model) { OuterLearningRate = 0.05, ContextDimension = 4 }),
            "ContextMetaRL" => new ContextMetaRLAlgorithm<double, Matrix<double>, Tensor<double>>(new ContextMetaRLOptions<double, Matrix<double>, Tensor<double>>(model) { OuterLearningRate = 0.05, ContextDim = 4 }),
            "FewTURE" => new FewTUREAlgorithm<double, Matrix<double>, Tensor<double>>(new FewTUREOptions<double, Matrix<double>, Tensor<double>>(model) { OuterLearningRate = 0.05 }),
            _ => throw new ArgumentException(name)
        };
    }

    private static int Changed(Vector<double> before, Vector<double> after)
        => Enumerable.Range(0, before.Length).Count(i => Math.Abs(before[i] - after[i]) > 1e-12);

    [Theory]
    [Trait("category", "unit")]
    [MemberData(nameof(LearnedHeadAlgorithms))]
    public void Learned_head_modules_are_trained_and_saved_with_the_learner(string name)
    {
        // The head's own parameters are part of the learner's parameter vector (so they are saved) and meta-training
        // moves them: the learner changes in more places than its embedding network does.
        var learner = CreateLearned(name);
        var batch = new TaskBatch<double, Matrix<double>, Tensor<double>>(new[] { Task(Labels) });
        learner.MetaTrain(batch);
        var learnerBefore = learner.GetParameters();
        var embeddingBefore = learner.BaseModel.GetParameters();
        Assert.True(learnerBefore.Length > embeddingBefore.Length, $"{name}: the head is not part of the learner's parameters.");

        double loss = learner.MetaTrain(batch);
        Assert.False(double.IsNaN(loss) || double.IsInfinity(loss), $"{name}: loss {loss}");
        int learnerChanged = Changed(learnerBefore, learner.GetParameters());
        int embeddingChanged = Changed(embeddingBefore, learner.BaseModel.GetParameters());
        Assert.True(learnerChanged > embeddingChanged, $"{name}: meta-training did not reach the head ({learnerChanged} vs {embeddingChanged}).");

        var prediction = learner.Adapt(Task(Labels)).Predict(new Matrix<double>(QueryX));
        Assert.All(prediction.ToVector().ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }

    public static TheoryData<string> EquivariantLearnedHeads() => new() { "DKT", "HyperShot", "FEAT", "SetFeat", "VERSA", "ConstellationNet" };

    [Theory]
    [Trait("category", "unit")]
    [MemberData(nameof(EquivariantLearnedHeads))]
    public void Trained_learned_heads_follow_the_support_labels(string name)
    {
        // These heads treat classes symmetrically, so relabelling the support set permutes the score columns.
        var learner = CreateLearned(name);
        learner.MetaTrain(new TaskBatch<double, Matrix<double>, Tensor<double>>(new[] { Task(Labels) }));
        AssertRelabelPermutesColumns(learner);
    }

    [Fact]
    [Trait("category", "unit")]
    public void SIB_restarts_keep_the_lowest_objective()
    {
        // Restart 0 starts at the centroids (one restart is plain soft k-means from the centroids), and the best of
        // several restarts is kept, so more restarts can only lower the soft k-means objective.
        var support = new FewShotSupport<double>(
            new Tensor<double>(new[] { 4, 2 }, new Vector<double>(new[] { 0.0, 0.0, 0.2, 0.1, 1.0, 0.0, 1.1, 0.2 })),
            new[] { 0, 0, 1, 1 });
        var query = new Tensor<double>(new[] { 4, 2 }, new Vector<double>(new[] { 0.5, 0.05, 0.55, 0.1, 3.0, 3.0, -2.0, -2.5 }));
        var single = SIBAlgorithm<double, Matrix<double>, Tensor<double>>.RefineWithRestarts(support, query, 1, 10, 1.0, 17);
        var several = SIBAlgorithm<double, Matrix<double>, Tensor<double>>.RefineWithRestarts(support, query, 8, 10, 1.0, 17);
        Assert.False(double.IsNaN(single.Objective));
        Assert.True(several.Objective <= single.Objective + 1e-12, $"{several.Objective} > {single.Objective}");

        var (centroidLogits, _) = FewShotHeads<double>.SoftKMeans(support, query, 10, 1.0);
        var expected = centroidLogits.ToVector().ToArray();
        var actual = single.Logits.ToVector().ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Sinkhorn_plan_is_stable_at_small_regularization_and_matches_torch()
    {
        // torch log-domain Sinkhorn, 200 rounds at epsilon 1e-3: exp(-c / epsilon) underflows to zero there, which
        // turned the plain-domain plan into 0/0.
        var cost = new Tensor<double>(new[] { 3, 2 }, new Vector<double>(new[] { 0.2, 1.5, 1.1, 0.3, 0.9, 0.8 }));
        var a = new Tensor<double>(new[] { 3, 1 }, new Vector<double>(new[] { 0.5, 0.3, 0.2 }));
        var b = new Tensor<double>(new[] { 2, 1 }, new Vector<double>(new[] { 0.6, 0.4 }));
        var plan = FewShotHeads<double>.TransportPlan(cost, a, b, 0.001, 200).ToVector().ToArray();
        double[] expected = { 0.59999999901616252, 0, 1.4550486913940038e-313, 0.24000000039354125, 9.8383801196324371e-10, 0.15999999960646474 };
        for (int i = 0; i < expected.Length; i++) Assert.True(Math.Abs(expected[i] - plan[i]) <= 1e-9, $"plan[{i}] = {plan[i]}");

        var smooth = FewShotHeads<double>.TransportPlan(cost, a, b, 0.1, 50).ToVector().ToArray();
        double[] smoothExpected = { 0.50000003366329671, 4.1803102039141391e-07, 0.00027183437258539416, 0.29972775971652765, 0.0997281319641177, 0.10027182225245197 };
        for (int i = 0; i < smoothExpected.Length; i++) Assert.Equal(smoothExpected[i], smooth[i], 12);
    }

    private static Tensor<double> Rows(int rows, int cols, params double[] values) => new(new[] { rows, cols }, new Vector<double>(values));

    [Fact]
    [Trait("category", "unit")]
    public void Squared_distance_keeps_the_nearest_prototype_under_a_large_shared_offset()
    {
        // |q|^2 + |p|^2 - 2 q.p on raw 1e8-scale rows cancels the 0.01 vs 0.81 difference it measures.
        var query = Rows(1, 2, 1e8 + 0.1, 1e8);
        var prototypes = Rows(2, 2, 1e8, 1e8, 1e8 + 1, 1e8);
        var scores = FewShotHeads<double>.NegativeSquaredDistance(query, prototypes);
        Assert.Equal(-0.01, scores[0, 0], 6);
        Assert.Equal(-0.81, scores[0, 1], 6);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Knn_affinity_breaks_ties_by_row_index_and_selects_k_neighbours()
    {
        // Row 0 is equally far from rows 1 and 2; with k = 1 it takes row 1. Rows 2 and 3 are each other's nearest.
        var mask = FewShotHeads<double>.KnnAffinity(Rows(4, 2, 0, 0, 1, 0, 0, 1, 0, 1.5), 1);
        Assert.Equal(1.0, mask[0, 1]);
        Assert.Equal(0.0, mask[0, 2]);
        Assert.Equal(1.0, mask[2, 3]);
        Assert.Equal(0.0, mask[0, 0]);
        Assert.Equal(4.0, mask.ToVector().ToArray().Sum());
    }

#if NET5_0_OR_GREATER
    [Fact]
    [Trait("category", "unit")]
    public void Knn_affinity_in_half_precision_is_not_all_to_all()
    {
        // A large sentinel distance overflowed Half to infinity, so every row looked equally near and the graph
        // became complete.
        var values = new[] { 0.0, 0.0, 0.1, 0.0, 5.0, 5.0, 5.1, 5.0, 9.0, 0.0 }.Select(v => (Half)v).ToArray();
        var mask = FewShotHeads<Half>.KnnAffinity(new Tensor<Half>(new[] { 5, 2 }, new Vector<Half>(values)), 1);
        double edges = mask.ToVector().ToArray().Sum(h => (double)h);
        Assert.True(edges <= 2 * 5, $"{edges} directed edges for k = 1 over 5 rows");
        Assert.Equal(1.0, (double)mask[0, 1]);
        Assert.Equal(0.0, (double)mask[0, 2]);
    }
#endif

    [Fact]
    [Trait("category", "unit")]
    public void Label_propagation_scores_unreached_queries_by_the_support_centroids()
    {
        var support = new FewShotSupport<double>(Rows(4, 2, 0, 0, 0.1, 0, 5, 0, 5.1, 0), new[] { 0, 0, 1, 1 });
        var query = Rows(2, 2, 100, 100, 100.1, 100);
        var scores = FewShotHeads<double>.LabelPropagation(support, query, 1, 0.5, 20).ToVector().ToArray();
        var centroid = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.Softmax(
            FewShotHeads<double>.NegativeSquaredDistance(query, support.Prototypes()), axis: 1).ToVector().ToArray();
        for (int i = 0; i < centroid.Length; i++) Assert.Equal(Math.Log(Math.Max(centroid[i], 1e-12)), scores[i], 10);
    }

    [Fact]
    [Trait("category", "unit")]
    public void PTMAP_keeps_a_single_query_posterior_and_the_feature_signs()
    {
        var support = new FewShotSupport<double>(Rows(4, 2, 1, 1, 0.9, 1.1, 1, -1, 1.1, -0.9), new[] { 0, 0, 1, 1 });
        var up = FewShotHeads<double>.PowerTransformMap(support, Rows(1, 2, 1, 1), 0.5, 10, 0.2, 5, 10).ToVector().ToArray();
        var down = FewShotHeads<double>.PowerTransformMap(support, Rows(1, 2, 1, -1), 0.5, 10, 0.2, 5, 10).ToVector().ToArray();

        // One query: its own posterior, not the uniform split a balanced assignment of one row forces.
        Assert.True(Math.Abs(Math.Exp(up[0]) - 0.5) > 0.1, $"p = {Math.Exp(up[0])}");
        // (1, 1) and (1, -1) differ only in a sign: the transform must keep them apart, so they go to opposite classes.
        Assert.True(up[0] > up[1] && down[1] > down[0], $"up {up[0]},{up[1]} down {down[0]},{down[1]}");
    }

    [Fact]
    [Trait("category", "unit")]
    public void FRN_reconstructs_each_spatial_descriptor_of_the_query()
    {
        // Two locations of two channels per example. Class 0's descriptors span the plane, class 1's only the (1, 1)
        // direction. The query's descriptors (1, 0) and (0, 1) are reconstructed exactly by class 0 only; pooled into one
        // location they would both be multiples of (1, 1) and the classes would tie.
        var embeddings = Rows(2, 4, 1, 0, 0, 1, 1, 1, 2, 2);
        int[] labels = { 0, 1 };
        var support = new FewShotSupport<double>(embeddings, labels, PrototypeEpisode<double>.Build(labels, Array.Empty<int>()), new[] { 2, 2 });
        Assert.Equal(2, support.LocationsPerExample);
        var scores = FewShotHeads<double>.ReconstructionDistance(support, Rows(1, 4, 1, 0, 0, 1), 0.01, 1.0);
        Assert.True(scores[0, 0] > scores[0, 1] + 0.4, $"class 0 {scores[0, 0]}, class 1 {scores[0, 1]}");
    }

    [Fact]
    [Trait("category", "unit")]
    public void SimpleShot_CL2N_mean_is_frozen_at_adaptation()
    {
        // CL2N centres on the support mean, fixed when the model adapts: a query's scores do not depend on which other
        // queries are predicted with it.
        var learner = new SimpleShotAlgorithm<double, Matrix<double>, Tensor<double>>(
            new SimpleShotOptions<double, Matrix<double>, Tensor<double>>(Identity()) { NormalizationType = "CL2N" });
        var head = Assert.IsType<FewShotHeadModel<double, Matrix<double>, Tensor<double>>>(learner.Adapt(Task(Labels)));
        var all = head.Logits(new Matrix<double>(QueryX));
        var alone = head.Logits(new Matrix<double>(new[,] { { QueryX[0, 0], QueryX[0, 1], QueryX[0, 2] } }));
        for (int c = 0; c < 3; c++) Assert.Equal(all[0, c], alone[0, c], 12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Head_training_rejects_labels_that_do_not_match_the_rows()
    {
        var learner = new SimpleShotAlgorithm<double, Matrix<double>, Tensor<double>>(
            new SimpleShotOptions<double, Matrix<double>, Tensor<double>>(TapeIdentity()));
        var task = Task(Labels);
        task.SupportSetY = new Tensor<double>(new[] { 5 }, new Vector<double>(new double[] { 0, 0, 1, 1, 2 }));
        Assert.Throws<ArgumentException>(() => learner.MetaTrain(new TaskBatch<double, Matrix<double>, Tensor<double>>(new[] { task })));
    }

    [Fact]
    [Trait("category", "unit")]
    public void Head_training_uses_the_configured_loss()
    {
        double Loss(AiDotNet.Interfaces.ILossFunction<double>? loss)
        {
            var learner = new SimpleShotAlgorithm<double, Matrix<double>, Tensor<double>>(
                new SimpleShotOptions<double, Matrix<double>, Tensor<double>>(TapeIdentity()) { LossFunction = loss });
            return learner.MetaTrain(new TaskBatch<double, Matrix<double>, Tensor<double>>(new[] { Task(Labels) }));
        }

        double crossEntropy = Loss(new AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<double>());
        double squared = Loss(new AiDotNet.LossFunctions.MeanSquaredErrorLoss<double>());
        Assert.True(Math.Abs(crossEntropy - squared) > 1e-9, $"the configured loss is ignored: {crossEntropy} vs {squared}");
    }

    [Fact]
    [Trait("category", "unit")]
    public void EPNet_accepts_one_hot_targets()
    {
        // One-hot rows describe the same episode as class indices, so meta-training gives the same loss.
        double Loss(Func<double[], Tensor<double>> encode)
        {
            var learner = new EPNetAlgorithm<double, Matrix<double>, Tensor<double>>(
                new EPNetOptions<double, Matrix<double>, Tensor<double>>(TapeIdentity()) { NumNeighbors = 2 });
            var task = Task(Labels);
            task.SupportSetY = encode(Labels);
            task.QuerySetY = encode(new double[] { 0, 1, 2, 0, 1, 2 });
            return learner.MetaTrain(new TaskBatch<double, Matrix<double>, Tensor<double>>(new[] { task }));
        }

        double indices = Loss(l => new Tensor<double>(new[] { l.Length }, new Vector<double>(l)));
        double oneHot = Loss(l => new Tensor<double>(new[] { l.Length, 3 },
            new Vector<double>(l.SelectMany(c => Enumerable.Range(0, 3).Select(k => k == (int)c ? 1.0 : 0.0)).ToArray())));
        Assert.Equal(indices, oneHot, 10);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Predicted_class_vectors_are_scored_row_by_row()
    {
        // A Vector output carries one predicted class per row; the loss is the fraction of rows predicted wrongly.
        var predicted = new Vector<double>(new double[] { 0, 1, 2, 2 });
        var expected = new Vector<double>(new double[] { 0, 1, 1, 2 });
        double loss = ClassifierOutputs<double>.ProbabilityLoss(new AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<double>(), predicted, expected);
        Assert.Equal(0.25, loss, 12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void OpenMAML_reports_no_modulation_it_does_not_apply()
    {
        var model = new LinearVectorModel(3);
        var adapted = new OpenMAMLModel<double, Matrix<double>, Vector<double>>(model, model.GetParameters(), null);
        Assert.Null(adapted.ParameterModulationFactors);
    }

    [Fact]
    [Trait("category", "unit")]
    public void BayProNet_predicts_with_the_posterior_and_not_its_mean()
    {
        // The adapted model averages the predictions of posterior draws theta = mu + sigma eps. The linear model is
        // linear in theta, so the average equals the prediction at mu + sigma mean(eps), replayed here from the seed.
        var model = new LinearVectorModel(3);
        var mean = new Vector<double>(new[] { 0.4, -0.2, 0.7, 0.1 });
        var logVariance = new Vector<double>(new[] { -1.0, -2.0, -0.5, -3.0 });
        var adapted = new PosteriorPredictiveModel<double, Matrix<double>, Vector<double>>(model, mean, logVariance, 4, 23, classifier: false);
        var x = new Matrix<double>(QueryX);

        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(23);
        var averaged = new double[4];
        for (int s = 0; s < 4; s++)
            for (int i = 0; i < 4; i++)
            {
                double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
                averaged[i] += Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2) / 4;
            }

        var expectedModel = new LinearVectorModel(3);
        expectedModel.SetParameters(new Vector<double>(Enumerable.Range(0, 4).Select(i => mean[i] + Math.Exp(0.5 * logVariance[i]) * averaged[i]).ToArray()));
        var expected = expectedModel.Predict(x).ToArray();
        var actual = adapted.Predict(x).ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 10);

        model.SetParameters(mean);
        var atMean = model.Predict(x).ToArray();
        Assert.True(expected.Zip(atMean, (a, b) => Math.Abs(a - b)).Max() > 1e-6, "the posterior spread did not reach the prediction");
    }

    [Fact]
    [Trait("category", "unit")]
    public void FewTURE_adapted_evaluation_reads_class_scores_and_class_ids()
    {
        // The adapted model returns [queries, classes] scores; evaluation takes the arg-max column's class id, so this
        // well-separated episode is classified perfectly and its cross-entropy is finite.
        var learner = new FewTUREAlgorithm<double, Matrix<double>, Tensor<double>>(
            new FewTUREOptions<double, Matrix<double>, Tensor<double>>(Identity()));
        var result = learner.AdaptAndEvaluate(Task(Labels));
        Assert.Equal(1.0, result.QueryAccuracy, 12);
        Assert.False(double.IsNaN(result.QueryLoss) || double.IsInfinity(result.QueryLoss));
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
        Assert.Equal(new[] { 6, 1 }, mean.Shape.ToArray());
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
            learner.Adapt(Regression(reversedX, Enumerable.Reverse(targets).ToArray())));
        var reversedMean = reversed.PredictDistribution(new Matrix<double>(QueryX)).Mean.ToArray();
        var original = mean.ToArray();
        for (int q = 0; q < original.Length; q++)
            Assert.Equal(original[q], reversedMean[q], 10);
    }
}

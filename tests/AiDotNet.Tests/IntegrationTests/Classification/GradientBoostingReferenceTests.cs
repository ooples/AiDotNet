using System;
using System.Linq;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Classification;

/// <summary>
/// Gradient tree boosting against its definition (Friedman 2001) and scikit-learn's defaults (#2758).
/// </summary>
/// <remarks>
/// The classifier used to boost only "largest label against the rest" and gave each tree two values in total, so with
/// three classes the middle ones were never predicted (Iris: 0.733 accuracy where scikit-learn reaches 1.0). The
/// regressor used single-tree defaults: depth 10 where boosting uses 3.
/// </remarks>
public class GradientBoostingReferenceTests
{
    [Fact]
    public void Classifier_with_default_options_learns_every_class_of_a_three_class_problem()
    {
        var (x, y) = Blobs(classes: 3, perClass: 60, seed: 42);
        var (xTest, yTest) = Blobs(classes: 3, perClass: 30, seed: 4242);
        var model = new GradientBoostingClassifier<double>();

        model.Train(x, y);
        var predicted = model.Predict(xTest);

        Assert.Equal(new[] { 0.0, 1.0, 2.0 }, predicted.ToArray().Distinct().OrderBy(v => v).ToArray());
        double accuracy = Enumerable.Range(0, yTest.Length).Count(i => predicted[i] == yTest[i]) / (double)yTest.Length;
        Assert.True(accuracy >= 0.95, $"Three separable classes scored {accuracy:P1} with default options.");
    }

    [Fact]
    public void Classifier_probabilities_cover_every_class_and_sum_to_one()
    {
        var (x, y) = Blobs(classes: 4, perClass: 40, seed: 7);
        var model = new GradientBoostingClassifier<double>(new GradientBoostingClassifierOptions<double> { NEstimators = 30 });

        model.Train(x, y);
        var probabilities = model.PredictProbabilities(x);

        Assert.Equal(4, probabilities.Columns);
        for (int i = 0; i < probabilities.Rows; i++)
        {
            double sum = 0.0;
            for (int c = 0; c < probabilities.Columns; c++) sum += probabilities[i, c];
            Assert.Equal(1.0, sum, 9);
        }

        // Each class is the most probable one for its own samples: no class column is left at zero.
        for (int c = 0; c < 4; c++)
        {
            int row = Enumerable.Range(0, y.Length).First(i => y[i] == c);
            Assert.True(probabilities[row, c] > 0.5, $"Class {c} has probability {probabilities[row, c]} on its own sample.");
        }
    }

    [Fact]
    public void Classifier_fits_one_tree_per_class_per_stage_for_more_than_two_classes_and_one_for_two()
    {
        var options = new GradientBoostingClassifierOptions<double> { NEstimators = 5, MaxDepth = 1 };
        var (x3, y3) = Blobs(classes: 3, perClass: 30, seed: 1);
        var (x2, y2) = Blobs(classes: 2, perClass: 30, seed: 1);
        var three = new GradientBoostingClassifier<double>(options);
        var two = new GradientBoostingClassifier<double>(options);

        three.Train(x3, y3);
        two.Train(x2, y2);

        // A depth-1 tree has 3 nodes: 5 stages x 3 classes x 3 nodes, against 5 stages x 1 tree x 3 nodes.
        Assert.Equal(5, three.NEstimators);
        Assert.Equal(45, three.NodeCount);
        Assert.Equal(30, three.LeafCount);
        Assert.Equal(5, two.NEstimators);
        Assert.Equal(15, two.NodeCount);
    }

    [Fact]
    public void Classifier_keeps_the_original_labels_when_they_are_not_zero_based()
    {
        var (x, y) = Blobs(classes: 3, perClass: 40, seed: 3);
        var labels = new Vector<double>(y.Length);
        for (int i = 0; i < y.Length; i++) labels[i] = 10.0 * (y[i] + 1.0);
        var model = new GradientBoostingClassifier<double>(new GradientBoostingClassifierOptions<double> { NEstimators = 20 });

        model.Train(x, labels);
        var predicted = model.Predict(x);

        Assert.Equal(new[] { 10.0, 20.0, 30.0 }, predicted.ToArray().Distinct().OrderBy(v => v).ToArray());
    }

    [Fact]
    public void Exponential_loss_trains_two_classes_and_refuses_more()
    {
        var options = new GradientBoostingClassifierOptions<double> { Loss = GradientBoostingLoss.Exponential, NEstimators = 30 };
        var (x2, y2) = Blobs(classes: 2, perClass: 50, seed: 5);
        var (x3, y3) = Blobs(classes: 3, perClass: 20, seed: 5);
        var model = new GradientBoostingClassifier<double>(options);

        model.Train(x2, y2);
        var predicted = model.Predict(x2);
        double accuracy = Enumerable.Range(0, y2.Length).Count(i => predicted[i] == y2[i]) / (double)y2.Length;

        Assert.True(accuracy >= 0.95, $"Exponential loss scored {accuracy:P1} on two separable classes.");
        Assert.Throws<InvalidOperationException>(() => new GradientBoostingClassifier<double>(options).Train(x3, y3));
    }

    [Fact]
    public void Subsampled_stages_still_learn_and_are_reproducible_for_a_seed()
    {
        var options = new GradientBoostingClassifierOptions<double> { Subsample = 0.5, NEstimators = 40, Seed = 11 };
        var (x, y) = Blobs(classes: 3, perClass: 50, seed: 9);
        var first = new GradientBoostingClassifier<double>(options);
        var second = new GradientBoostingClassifier<double>(options);

        first.Train(x, y);
        second.Train(x, y);

        var a = first.PredictProbabilities(x);
        var b = second.PredictProbabilities(x);
        for (int i = 0; i < a.Rows; i++)
        {
            for (int c = 0; c < a.Columns; c++) Assert.Equal(a[i, c], b[i, c]);
        }

        var predicted = first.Predict(x);
        double accuracy = Enumerable.Range(0, y.Length).Count(i => predicted[i] == y[i]) / (double)y.Length;
        Assert.True(accuracy >= 0.95, $"Stochastic boosting scored {accuracy:P1} on its training data.");
    }

    [Fact]
    public void Regression_options_default_to_scikit_learns_boosting_defaults()
    {
        var options = new GradientBoostingRegressionOptions();

        Assert.Equal(100, options.NumberOfTrees);
        Assert.Equal(0.1, options.LearningRate);
        Assert.Equal(3, options.MaxDepth);
        Assert.Equal(1.0, options.SubsampleRatio);
        Assert.Equal(2, options.MinSamplesSplit);
        Assert.Equal(1, options.MinSamplesLeaf);
    }

    [Fact]
    public void Classifier_options_default_to_scikit_learns_boosting_defaults()
    {
        var options = new GradientBoostingClassifierOptions<double>();

        Assert.Equal(100, options.NEstimators);
        Assert.Equal(0.1, options.LearningRate);
        Assert.Equal(3, options.MaxDepth);
        Assert.Equal(1.0, options.Subsample);
        Assert.Equal(2, options.MinSamplesSplit);
        Assert.Equal(1, options.MinSamplesLeaf);
    }

    /// <summary>
    /// A hundred depth-10 trees fit the training rows almost exactly; on noisy data the depth-3 default generalizes
    /// better, which is why it is the default (measured on scikit-learn's diabetes split: RMSE 53.0 against 61.5).
    /// </summary>
    [Fact]
    public void Regression_defaults_generalize_better_than_depth_ten_trees_on_noisy_data()
    {
        var (x, y) = NoisyRegression(samples: 300, seed: 21);
        var (xTest, yTest) = NoisyRegression(samples: 150, seed: 2121);
        var shallow = new GradientBoostingRegression<double>(new GradientBoostingRegressionOptions { Seed = 42 });
        var deep = new GradientBoostingRegression<double>(new GradientBoostingRegressionOptions { MaxDepth = 10, Seed = 42 });

        shallow.Train(x, y);
        deep.Train(x, y);

        double shallowRmse = Rmse(shallow.Predict(xTest), yTest);
        double deepRmse = Rmse(deep.Predict(xTest), yTest);
        Assert.True(shallowRmse < deepRmse, $"Depth 3 scored RMSE {shallowRmse}, depth 10 scored {deepRmse}.");
    }

    [Fact]
    public void Classifier_refuses_empty_training_data()
    {
        var model = new GradientBoostingClassifier<double>();

        Assert.Throws<ArgumentException>(() => model.Train(new Matrix<double>(0, 2), new Vector<double>(0)));
    }

    [Theory]
    [InlineData(SplitCriterion.VarianceReduction, false)]
    [InlineData(SplitCriterion.MeanSquaredError, false)]
    [InlineData(SplitCriterion.VarianceReduction, true)]
    public void Regression_tree_honours_min_impurity_decrease_on_every_training_path(SplitCriterion criterion, bool weighted)
    {
        var x = new Matrix<double>(4, 1);
        var y = new Vector<double>(new[] { 0.0, 0.0, 10.0, 10.0 });
        for (int i = 0; i < 4; i++) x[i, 0] = i;

        int Leaves(double minImpurityDecrease)
        {
            var tree = new DecisionTreeRegression<double>(new DecisionTreeOptions
            {
                MaxDepth = 3, MinSamplesSplit = 2, SplitCriterion = criterion, MinImpurityDecrease = minImpurityDecrease, Seed = 1,
            });
            if (weighted) tree.TrainWithWeights(x, y, new Vector<double>(new[] { 1.0, 1.0, 1.0, 1.0 }));
            else tree.Train(x, y);
            return tree.CountLeaves();
        }

        // The one useful split lowers the variance by 25. It is kept under a small threshold and refused under
        // one no split can meet.
        Assert.True(Leaves(0.0) >= 2);
        Assert.True(Leaves(1.0) >= 2);
        Assert.Equal(1, Leaves(1e9));
    }

    [Fact]
    public void Regression_tree_counts_missing_values_on_the_side_they_are_routed_to()
    {
        var x = new Matrix<double>(5, 1);
        x[0, 0] = double.NaN;
        for (int i = 1; i < 5; i++) x[i, 0] = i - 1;
        var y = new Vector<double>(new[] { 0.0, 0.0, 10.0, 10.0, 10.0 });
        var tree = new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 1, MinSamplesSplit = 2, MinSamplesLeaf = 2, Seed = 1 });

        tree.Train(x, y);

        // A missing value goes right. Counted on the left, it made the split at 1 look like two rows against
        // three when the rows actually sent left were one. Every leaf must hold at least MinSamplesLeaf rows:
        // each predicted value is shared by at least two training rows.
        var predictions = tree.Predict(x).ToArray();
        foreach (var group in predictions.GroupBy(value => value))
        {
            Assert.True(group.Count() >= 2, $"A leaf predicting {group.Key} holds {group.Count()} training row(s).");
        }
    }

    [Fact]
    public void Regression_tree_honours_min_samples_leaf()
    {
        var (x, y) = NoisyRegression(samples: 60, seed: 5);
        var unconstrained = new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 6, Seed = 1 });
        var constrained = new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 6, MinSamplesLeaf = 25, Seed = 1 });

        unconstrained.Train(x, y);
        constrained.Train(x, y);

        // 60 rows cannot be cut into more than two leaves of at least 25 rows each.
        Assert.True(constrained.CountLeaves() <= 2, $"MinSamplesLeaf = 25 on 60 rows left {constrained.CountLeaves()} leaves.");
        Assert.True(unconstrained.CountLeaves() > 2);
    }

    [Fact]
    public void Regression_tree_honours_min_impurity_decrease()
    {
        var (x, y) = NoisyRegression(samples: 80, seed: 6);
        var free = new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 6, Seed = 1 });
        var gated = new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 6, MinImpurityDecrease = 1e9, Seed = 1 });

        free.Train(x, y);
        gated.Train(x, y);

        Assert.Equal(1, gated.CountLeaves());
        Assert.True(free.CountLeaves() > 1);
    }

    // Well-separated clusters, one per class, centred 6 apart on the first feature with unit spread.
    private static (Matrix<double> X, Vector<double> Y) Blobs(int classes, int perClass, int seed)
    {
        var random = RandomHelper.CreateSeededRandom(seed);
        int n = classes * perClass;
        var x = new Matrix<double>(n, 3);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            int label = i % classes;
            x[i, 0] = 6.0 * label + (random.NextDouble() - 0.5) * 2.0;
            x[i, 1] = (label % 2 == 0 ? 3.0 : -3.0) + (random.NextDouble() - 0.5) * 2.0;
            x[i, 2] = random.NextDouble();
            y[i] = label;
        }

        return (x, y);
    }

    // A smooth signal on two of five features under noise as large as the signal's own spread.
    private static (Matrix<double> X, Vector<double> Y) NoisyRegression(int samples, int seed)
    {
        var random = RandomHelper.CreateSeededRandom(seed);
        var x = new Matrix<double>(samples, 5);
        var y = new Vector<double>(samples);
        for (int i = 0; i < samples; i++)
        {
            for (int j = 0; j < 5; j++) x[i, j] = random.NextDouble();
            double noise = 0.0;
            for (int k = 0; k < 12; k++) noise += random.NextDouble();
            y[i] = 4.0 * x[i, 0] + 3.0 * Math.Sin(6.0 * x[i, 1]) + 2.0 * (noise - 6.0);
        }

        return (x, y);
    }

    private static double Rmse(Vector<double> predicted, Vector<double> actual)
    {
        double sum = 0.0;
        for (int i = 0; i < actual.Length; i++) sum += (predicted[i] - actual[i]) * (predicted[i] - actual[i]);
        return Math.Sqrt(sum / actual.Length);
    }
}

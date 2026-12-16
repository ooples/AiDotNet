using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Classification.Neighbors;
using AiDotNet.Classification.SVM;
using AiDotNet.Classification.Trees;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Classification;

/// <summary>
/// The classical-ML predict and fit paths profiled in #2952: k-nearest neighbors without the
/// <c>[queries, train, features]</c> difference tensor, an SVM solver that caches kernel rows, a decision tree that
/// predicts through its flat form, and a forest that flattens each tree once. Each change must leave the answers
/// as they were; the cost checks count allocated bytes, which do not depend on how loaded the machine is.
/// </summary>
public class ClassicalPredictCostTests
{
    private static (Matrix<double> X, Vector<double> Y) Data(int n, int d, int seed)
    {
        var random = new Random(seed);
        var x = new Matrix<double>(n, d);
        var y = new Vector<double>(n);
        var w = Enumerable.Range(0, d).Select(_ => random.NextDouble() - 0.5).ToArray();
        for (int i = 0; i < n; i++)
        {
            double s = 0;
            for (int j = 0; j < d; j++)
            {
                x[i, j] = random.NextDouble() * 2 - 1;
                s += w[j] * x[i, j];
            }

            y[i] = s > 0 ? 1 : 0;
        }

        return (x, y);
    }

    /// <summary>The probabilities a k-nearest-neighbor vote gives, computed directly (no two distances tie here).</summary>
    private static double[,] ReferenceKnn(
        Matrix<double> train, Vector<double> labels, Matrix<double> queries, int k, Func<double[], double[], double> distance, bool weighted)
    {
        var result = new double[queries.Rows, 2];
        for (int q = 0; q < queries.Rows; q++)
        {
            var query = Enumerable.Range(0, queries.Columns).Select(j => queries[q, j]).ToArray();
            var nearest = Enumerable.Range(0, train.Rows)
                .Select(i => (Index: i, Distance: distance(query, Enumerable.Range(0, train.Columns).Select(j => train[i, j]).ToArray())))
                .OrderBy(p => p.Distance).Take(k).ToList();
            double total = 0;
            foreach (var (index, dist) in nearest)
            {
                double weight = weighted ? 1.0 / dist : 1.0;
                result[q, (int)labels[index]] += weight;
                total += weight;
            }

            result[q, 0] /= total;
            result[q, 1] /= total;
        }

        return result;
    }

    public static IEnumerable<object[]> Metrics()
    {
        yield return new object[] { DistanceMetric.Euclidean, 2.0, false };
        yield return new object[] { DistanceMetric.Euclidean, 2.0, true };
        yield return new object[] { DistanceMetric.Manhattan, 2.0, false };
        yield return new object[] { DistanceMetric.Chebyshev, 2.0, true };
        yield return new object[] { DistanceMetric.Minkowski, 3.0, false };
    }

    [Theory]
    [MemberData(nameof(Metrics))]
    public void Knn_probabilities_match_a_direct_vote(DistanceMetric metric, double p, bool weighted)
    {
        var (train, labels) = Data(300, 6, seed: 1);
        var (queries, _) = Data(40, 6, seed: 2);
        var model = new KNeighborsClassifier<double>(new KNeighborsOptions<double>
        {
            NNeighbors = 7, Metric = metric, P = p, Weights = weighted ? WeightingScheme.Distance : WeightingScheme.Uniform,
        });
        model.Train(train, labels);

        Func<double[], double[], double> distance = metric switch
        {
            DistanceMetric.Manhattan => (a, b) => a.Zip(b, (u, v) => Math.Abs(u - v)).Sum(),
            DistanceMetric.Chebyshev => (a, b) => a.Zip(b, (u, v) => Math.Abs(u - v)).Max(),
            DistanceMetric.Minkowski => (a, b) => Math.Pow(a.Zip(b, (u, v) => Math.Pow(Math.Abs(u - v), p)).Sum(), 1.0 / p),
            _ => (a, b) => Math.Sqrt(a.Zip(b, (u, v) => (u - v) * (u - v)).Sum()),
        };
        var expected = ReferenceKnn(train, labels, queries, 7, distance, weighted);
        var actual = model.PredictProbabilities(queries);

        for (int q = 0; q < queries.Rows; q++)
        {
            Assert.Equal(expected[q, 0], actual[q, 0], 10);
            Assert.Equal(expected[q, 1], actual[q, 1], 10);
        }
    }

    [Fact]
    public void Knn_ties_resolve_as_the_partial_selection_sort_did()
    {
        // Six training points at distance 1 from the query and k = 3: the partial selection sort takes index 0, then
        // the first remaining in its arrangement after each swap -- indices 0, 1, 2. Labels make the vote show it.
        var train = new Matrix<double>(6, 1);
        var labels = new Vector<double>(6);
        double[] positions = { 1, -1, 1, -1, 1, -1 };
        double[] classes = { 1, 1, 0, 0, 0, 0 };
        for (int i = 0; i < 6; i++)
        {
            train[i, 0] = positions[i];
            labels[i] = classes[i];
        }

        var model = new KNeighborsClassifier<double>(new KNeighborsOptions<double> { NNeighbors = 3 });
        model.Train(train, labels);

        var probabilities = model.PredictProbabilities(new Matrix<double>(1, 1));
        Assert.Equal(1.0 / 3.0, probabilities[0, 0], 12);
        Assert.Equal(2.0 / 3.0, probabilities[0, 1], 12);
    }

#if NET8_0_OR_GREATER
    [Fact]
    public void Knn_predict_does_not_allocate_a_queries_by_train_by_features_tensor()
    {
        // 200 queries against 4,000 training rows of 20 features: a [rows, train, features] difference tensor is
        // 128 MB of doubles before its temporaries; 0.235.0 allocated 9 MB here.
        var (train, labels) = Data(4000, 20, seed: 3);
        var (queries, _) = Data(200, 20, seed: 4);
        var model = new KNeighborsClassifier<double>(new KNeighborsOptions<double> { NNeighbors = 5 });
        model.Train(train, labels);
        model.Predict(queries); // JIT and statics

        long bytes = AllocatedBy(() => model.Predict(queries));

        Assert.True(bytes < 24L * 1024 * 1024, $"Predicting 200 rows allocated {bytes / 1048576.0:F1} MB.");
    }
#endif

    [Theory]
    [InlineData(KNNAlgorithm.KDTree, DistanceMetric.Euclidean)]
    [InlineData(KNNAlgorithm.BallTree, DistanceMetric.Euclidean)]
    [InlineData(KNNAlgorithm.KDTree, DistanceMetric.Manhattan)]
    [InlineData(KNNAlgorithm.BallTree, DistanceMetric.Chebyshev)]
    [InlineData(KNNAlgorithm.Auto, DistanceMetric.Minkowski)]
    public void Knn_tree_search_matches_brute_force_including_ties(KNNAlgorithm algorithm, DistanceMetric metric)
    {
        // Integer coordinates in a small range: many equal distances, so the tie order is exercised.
        var random = new Random(21);
        var train = new Matrix<double>(500, 3);
        var labels = new Vector<double>(500);
        for (int i = 0; i < 500; i++)
        {
            for (int j = 0; j < 3; j++) train[i, j] = random.Next(0, 5);
            labels[i] = random.Next(0, 3);
        }

        var queries = new Matrix<double>(60, 3);
        for (int i = 0; i < 60; i++)
            for (int j = 0; j < 3; j++) queries[i, j] = random.Next(0, 5) + (i % 3 == 0 ? 0.5 : 0.0);

        KNeighborsClassifier<double> Fit(KNNAlgorithm a, int leaf)
        {
            var model = new KNeighborsClassifier<double>(new KNeighborsOptions<double>
            {
                NNeighbors = 9, Metric = metric, P = 3.0, Algorithm = a, LeafSize = leaf, Weights = WeightingScheme.Distance,
            });
            model.Train(train, labels);
            return model;
        }

        var brute = Fit(KNNAlgorithm.BruteForce, 30).PredictProbabilities(queries);
        foreach (int leaf in new[] { 1, 7, 30 })
        {
            var tree = Fit(algorithm, leaf).PredictProbabilities(queries);
            for (int q = 0; q < queries.Rows; q++)
                for (int c = 0; c < brute.Columns; c++) Assert.Equal(brute[q, c], tree[q, c]);
        }
    }

    [Fact]
    public void Svm_shrinking_reaches_the_same_model()
    {
        // 1,200 rows: more steps than the 1,000 between shrinking passes, so the heuristic runs.
        var (x, y) = Data(1200, 5, seed: 23);
        var shrunk = new SupportVectorClassifier<double>(new SVMOptions<double> { Shrinking = true, Seed = 1 });
        var full = new SupportVectorClassifier<double>(new SVMOptions<double> { Shrinking = false, Seed = 1 });
        shrunk.Train(x, y);
        full.Train(x, y);

        // Both stop at the same KKT tolerance (1e-3): the decision values agree closely and the labels almost always.
        var a = shrunk.DecisionFunction(x);
        var b = full.DecisionFunction(x);
        for (int i = 0; i < x.Rows; i++)
            for (int c = 0; c < a.Columns; c++) Assert.True(Math.Abs(a[i, c] - b[i, c]) < 0.05, $"Row {i}: {a[i, c]} vs {b[i, c]}.");
        double agreement = shrunk.Predict(x).ToArray().Zip(full.Predict(x).ToArray(), (u, v) => u == v ? 1.0 : 0.0).Average();
        Assert.True(agreement >= 0.99, $"Shrinking changed {1 - agreement:P1} of the training labels.");
    }

    [Fact]
    public void Svm_solution_does_not_depend_on_the_kernel_cache_size()
    {
        // The cache only decides which kernel rows are recomputed; a 2-row cache and a cache that holds every row
        // must give the same multipliers bit for bit.
        var (x, y) = Data(250, 5, seed: 6);
        var full = new SupportVectorClassifier<double>(new SVMOptions<double> { CacheSize = 200.0, Seed = 1 });
        var tiny = new SupportVectorClassifier<double>(new SVMOptions<double> { CacheSize = 0.0, Seed = 1 });
        full.Train(x, y);
        tiny.Train(x, y);

        var fullDecision = full.DecisionFunction(x);
        var tinyDecision = tiny.DecisionFunction(x);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int c = 0; c < fullDecision.Columns; c++) Assert.Equal(fullDecision[i, c], tinyDecision[i, c]);
        }

        Assert.True(full.Predict(x).ToArray().Zip(y.ToArray(), (a, b) => a == b ? 1 : 0).Average() > 0.9);
    }

#if NET8_0_OR_GREATER
    [Fact]
    public void Svm_rbf_fit_does_not_allocate_per_kernel_evaluation()
    {
        // 600 rows: the solver reads ~1.5-2.4 * n^2 kernel values, and each evaluation used to allocate two vectors
        // (hundreds of MB here). Cached rows and an allocation-free RBF leave the solver's O(n) per-step arrays.
        var (x, y) = Data(600, 20, seed: 7);
        new SupportVectorClassifier<double>(new SVMOptions<double>()).Train(Data(40, 20, seed: 8).X, Data(40, 20, seed: 8).Y);

        long bytes = AllocatedBy(() => new SupportVectorClassifier<double>(new SVMOptions<double>()).Train(x, y));

        Assert.True(bytes < 160L * 1024 * 1024, $"An RBF fit on 600 rows allocated {bytes / 1048576.0:F1} MB.");
    }
#endif

    [Fact]
    public void Decision_tree_batch_predict_matches_row_by_row_predict()
    {
        var (x, y) = Data(2000, 8, seed: 9);
        var (queries, _) = Data(300, 8, seed: 10);
        var tree = new DecisionTreeClassifier<double>(new DecisionTreeClassifierOptions<double> { Seed = 0 });
        tree.Train(x, y);

        var batch = tree.PredictProbabilities(queries);
        for (int r = 0; r < queries.Rows; r++)
        {
            var one = new Matrix<double>(1, queries.Columns);
            for (int j = 0; j < queries.Columns; j++) one[0, j] = queries[r, j];
            var single = tree.PredictProbabilities(one);
            for (int c = 0; c < batch.Columns; c++) Assert.Equal(single[0, c], batch[r, c]);
        }

        // Grown to purity, the tree reproduces its training labels.
        var fitted = tree.Predict(x);
        for (int i = 0; i < x.Rows; i++) Assert.Equal(y[i], fitted[i]);
    }

    [Fact]
    public void Decision_tree_is_flattened_once_per_trained_root()
    {
        var (x, y) = Data(500, 4, seed: 11);
        var tree = new DecisionTreeClassifier<double>(new DecisionTreeClassifierOptions<double> { Seed = 0 });
        tree.Train(x, y);

        var first = tree.Flatten();
        Assert.NotNull(first);
        Assert.Same(first, tree.Flatten());

        // Retraining grows a new root, which is flattened again.
        tree.Train(x, y);
        Assert.NotSame(first, tree.Flatten());
    }

#if NET8_0_OR_GREATER
    [Fact]
    public void Forest_one_row_predict_cost_does_not_grow_with_the_training_set()
    {
        // Re-flattening every tree on every call made a one-row predict cost as much as the forest's node count
        // (0.7, 5 and 54 ms at 1k, 10k and 100k training rows). 0.235.0 cost the same at 250 and 2,000 rows.
        long Cost(int n)
        {
            var (x, y) = Data(n, 10, seed: 12);
            var forest = new RandomForestClassifier<double>(new RandomForestClassifierOptions<double> { NEstimators = 40, Seed = 0 });
            forest.Train(x, y);
            var one = new Matrix<double>(1, 10);
            for (int j = 0; j < 10; j++) one[0, j] = x[0, j];
            forest.Predict(one);
            forest.Predict(one);
            return AllocatedBy(() => forest.Predict(one));
        }

        long small = Cost(250);
        long large = Cost(8000);

        // Re-flattening 40 trees grown on 8,000 rows allocates well over a megabyte per call; the slack only absorbs
        // background allocations of the process.
        Assert.True(large < 2 * small + 256 * 1024,
            $"One-row predict allocated {small} bytes with 250 training rows and {large} with 8,000.");
    }

    /// <summary>
    /// Bytes allocated by every thread while <paramref name="action"/> runs: the neighbor search and the forest run
    /// on worker threads, whose allocations a per-thread counter would miss. Test collections do not run in parallel
    /// (xunit.runner.json), so the process-wide count is this action's.
    /// </summary>
    private static long AllocatedBy(Action action)
    {
        long before = GC.GetTotalAllocatedBytes(precise: true);
        action();
        return GC.GetTotalAllocatedBytes(precise: true) - before;
    }
#endif
}

using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TreeBoosting;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Issue #2970 bug 2, checked against the behaviour of InterpretML's EBM (shallow trees boosted per feature, pairwise
/// terms on one shared bin grid, seeded randomness, early stopping on a held-out share).
/// </summary>
public class ExplainableBoostingMachineRegressionFitTests
{
    private static double[] Predict(ExplainableBoostingMachineRegression<double> model, Matrix<double> x)
        => model.Predict(x).ToArray();

    [Theory]
    [InlineData(1.0)]
    [InlineData(double.NaN)]
    public void PlotReturnsTheSingleBinWhenThereAreNoEdges(double alternate)
    {
        var x = new Matrix<double>(new[,] { { alternate }, { 1.0 }, { alternate }, { 1.0 } });
        var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
        {
            Seed = 1, OuterBags = 1, ValidationFraction = 0, NumberOfOuterIterations = 2
        });
        model.Train(x, new Vector<double>(new[] { 0.0, 2.0, 0.0, 2.0 }));

        Assert.Equal(0, model.BinEdges[0].Length);
        var (centers, values) = model.GetShapeFunctionForPlot(0);
        Assert.Equal(new[] { 0.0 }, centers.ToArray());
        Assert.Equal(model.ShapeFunctions[0].ToArray(), values.ToArray());
    }

    // n rows of (sin(3 x0) + x1^2) + 0.5 N(0, 1), x uniform on [-1, 1]^2; the noise-free part has R^2 0.71 of the total.
    private static (Matrix<double> X, double[] Y) Smooth(ReferenceLcg rng, int n)
    {
        var x = new Matrix<double>(n, 2);
        var y = new double[n];
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = 2 * rng.Uniform() - 1;
            x[i, 1] = 2 * rng.Uniform() - 1;
            y[i] = Math.Sin(3 * x[i, 0]) + x[i, 1] * x[i, 1] + 0.5 * rng.Normal();
        }

        return (x, y);
    }

    /// <summary>
    /// Without a feature only the intercept is left: the mean of every target. It was the average of the bags' training
    /// means, because the correction over all rows went through the rows of the first feature.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void WithoutFeatures_PredictsTheMeanOfEveryTarget()
    {
        double[] y = Enumerable.Range(0, 20).Select(i => (double)(i * i)).ToArray();
        var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions { Seed = 1 });
        model.Train(new Matrix<double>(y.Length, 0), new Vector<double>(y));

        Assert.All(Predict(model, new Matrix<double>(3, 0)), value => Assert.Equal(y.Average(), value, 9));
    }

    /// <summary>
    /// (a) A pure interaction y = 10 (x0 - 1/2)(x1 - 1/2): the pair term was fitted on one cell layout (bins modulo the
    /// grid) and predicted from another (bins clamped), so adding it made the training fit worse (R^2 0.066 -> -0.003).
    /// With one shared map the pair term captures the interaction (R^2 0.93 in the reference port; 0.30 without it).
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void InteractionTerm_IsFittedAndPredictedOnTheSameCells()
    {
        var rng = new ReferenceLcg(4242);
        var x = new Matrix<double>(1000, 2);
        var y = new double[1000];
        for (int i = 0; i < 1000; i++)
        {
            x[i, 0] = rng.Uniform();
            x[i, 1] = rng.Uniform();
            y[i] = 10 * (x[i, 0] - 0.5) * (x[i, 1] - 0.5);
        }

        double Fit(bool interactions)
        {
            var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
            {
                NumberOfOuterIterations = 300,
                LearningRate = 0.1,
                SubsampleRatio = 1.0,
                DetectInteractions = interactions,
                ShapeSmoothing = 0.0,
                Seed = 1
            });
            model.Train(x, new Vector<double>(y));
            return ReferenceLcg.RSquared(y, Predict(model, x));
        }

        double withPairs = Fit(true);
        double mainsOnly = Fit(false);
        Assert.True(withPairs > 0.85, $"training R^2 with the interaction term is {withPairs:F4}");
        Assert.True(withPairs > mainsOnly + 0.4, $"R^2 {withPairs:F4} with the pair term vs {mainsOnly:F4} without it");
    }

    /// <summary>
    /// (b) Subsampling drew from a shared generator instead of the model's seeded one, so two models with the same Seed
    /// predicted differently (by up to 4.8 on diabetes).
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void SameSeed_GivesTheSameModel()
    {
        var (x, y) = Smooth(new ReferenceLcg(8080), 300);
        var options = new ExplainableBoostingMachineOptions { NumberOfOuterIterations = 200, Seed = 1 };
        var first = new ExplainableBoostingMachineRegression<double>(options);
        var second = new ExplainableBoostingMachineRegression<double>(options);
        first.Train(x, new Vector<double>(y));
        second.Train(x, new Vector<double>(y));

        Assert.Equal(Predict(first, x), Predict(second, x));
    }

    /// <summary>
    /// (c) EarlyStoppingRounds and ValidationFraction were never read: every outer iteration always ran.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void EarlyStoppingRounds_StopsOnTheHeldOutError()
    {
        var (x, y) = Smooth(new ReferenceLcg(8080), 300);

        int RoundsRun(int? earlyStoppingRounds)
        {
            var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
            {
                NumberOfOuterIterations = 3000,
                LearningRate = 0.1,
                DetectInteractions = false,
                EarlyStoppingRounds = earlyStoppingRounds,
                ValidationFraction = 0.15,
                Seed = 1
            });
            model.Train(x, new Vector<double>(y));
            return Convert.ToInt32(model.GetModelMetadata().AdditionalInfo["OuterIterationsRun"]);
        }

        Assert.Equal(3000, RoundsRun(null));
        Assert.True(RoundsRun(20) < 3000, "early stopping never triggered");
    }

    /// <summary>
    /// (d) Each round moved every bin by its own rows' mean residual: a tree with one leaf per bin, which memorizes the
    /// training rows (training R^2 0.95, held-out 0.27 in the reference port). Shallow trees of at most three leaves pool
    /// neighbouring bins (training 0.83, held-out 0.65, where the noise-free function scores 0.71).
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void ShallowTreeUpdates_DoNotMemorizeTheTrainingRows()
    {
        var (x, y) = Smooth(new ReferenceLcg(8080), 500);
        var trainX = x.GetSubMatrix(0, 0, 300, 2);
        var testX = x.GetSubMatrix(300, 0, 200, 2);
        var trainY = y.Take(300).ToArray();
        var testY = y.Skip(300).ToArray();

        var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
        {
            NumberOfOuterIterations = 2000,
            LearningRate = 0.01,
            SubsampleRatio = 0.5,
            DetectInteractions = false,
            ShapeSmoothing = 0.0,
            EarlyStoppingRounds = null,
            Seed = 1
        });
        model.Train(trainX, new Vector<double>(trainY));

        double train = ReferenceLcg.RSquared(trainY, Predict(model, trainX));
        double test = ReferenceLcg.RSquared(testY, Predict(model, testX));
        Assert.True(train < 0.9, $"training R^2 {train:F4}: the shape functions memorize the rows");
        Assert.True(test > 0.55, $"held-out R^2 {test:F4}");
    }

    /// <summary>
    /// The checkpoint early stopping returns is chosen on the held-out error, round 0 (the intercept alone) included.
    /// With learning rate 5 every step overshoots (a leaf's mean residual m becomes -4 m), so on a noise-free linear
    /// target each round raises the held-out error and the best checkpoint is round 0: a constant prediction. A trainer
    /// that only capped the rounds, or that started its best error at infinity, would return a fitted shape.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void EarlyStopping_ReturnsTheBestHeldOutCheckpoint_RoundZeroIncluded()
    {
        var rng = new ReferenceLcg(1313);
        var x = new Matrix<double>(400, 1);
        var y = new double[400];
        for (int i = 0; i < 400; i++)
        {
            x[i, 0] = rng.Uniform();
            y[i] = 10 * x[i, 0];
        }

        var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
        {
            NumberOfOuterIterations = 50,
            LearningRate = 5.0,
            SubsampleRatio = 1.0,
            DetectInteractions = false,
            ShapeSmoothing = 0.0,
            EarlyStoppingRounds = 5,
            ValidationFraction = 0.25,
            Seed = 1
        });
        model.Train(x, new Vector<double>(y));

        var predictions = Predict(model, x);
        Assert.Equal(predictions.Min(), predictions.Max(), 12);
        Assert.InRange(predictions[0], 3.0, 7.0);
    }

    /// <summary>
    /// The split search's rounding tolerance is relative, so a fit does not depend on the target's units: targets
    /// (-1, 1) * 1e-7 on one binary feature give predictions (-1, 1) * 1e-7 (the former absolute 1e-12 gain floor
    /// rejected the split and predicted zero for both rows).
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void TinyTargets_AreSplitLikeAnyOther()
    {
        var x = new Matrix<double>(new double[,] { { 0 }, { 1 } });
        var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
        {
            NumberOfOuterIterations = 1,
            LearningRate = 1.0,
            SubsampleRatio = 1.0,
            MinSamplesLeaf = 1,
            SmoothingRounds = 0,
            DetectInteractions = false,
            ShapeSmoothing = 0.0,
            EarlyStoppingRounds = null,
            Seed = 1
        });
        model.Train(x, new Vector<double>(new[] { -1e-7, 1e-7 }));

        var predictions = Predict(model, x);
        Assert.Equal(-1.0, predictions[0] / 1e-7, 9);
        Assert.Equal(1.0, predictions[1] / 1e-7, 9);
    }

    /// <summary>
    /// A round whose subsample holds fewer rows than MinSamplesLeaf leaves the shape unchanged: a single row must not
    /// move the whole feature (4 rows, SubsampleRatio 0.25, MinSamplesLeaf 2: every prediction stays the mean).
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void UndersizedSubsample_LeavesTheShapeUnchanged()
    {
        var x = new Matrix<double>(new double[,] { { 0 }, { 1 }, { 2 }, { 3 } });
        var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
        {
            NumberOfOuterIterations = 20,
            LearningRate = 0.5,
            SubsampleRatio = 0.25,
            MinSamplesLeaf = 2,
            DetectInteractions = false,
            ShapeSmoothing = 0.0,
            EarlyStoppingRounds = null,
            Seed = 1
        });
        model.Train(x, new Vector<double>(new double[] { -1, -1, 1, 1 }));

        foreach (double p in Predict(model, x)) Assert.Equal(0.0, p, 12);
    }

    /// <summary>
    /// The bag intercepts are averaged without first summing them: fourteen bags whose intercept is near the largest
    /// double sum to infinity, and every prediction became infinite.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void BagIntercepts_near_the_largest_double_average_to_a_finite_value()
    {
        var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
        {
            Seed = 1,
            OuterBags = 14,
            CyclicTraining = false,
            NumberOfOuterIterations = 5,
            DetectInteractions = false
        });
        model.Train(new Matrix<double>(new double[,] { { 0 } }), new Vector<double>(new[] { 1e308 }));

        double prediction = Predict(model, new Matrix<double>(new double[,] { { 0 } }))[0];
        Assert.False(double.IsInfinity(prediction) || double.IsNaN(prediction), $"prediction {prediction}");
        Assert.Equal(1.0, prediction / 1e308, 9);
    }

    /// <summary>
    /// With no validation split, random cuts, greedy rounds or row subsampling and a fixed feature order, every outer bag is the same fit, so the
    /// model fits it once: the predictions equal those of a single bag.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void Identical_outer_bags_give_the_single_bag_fit()
    {
        var (x, y) = Smooth(new ReferenceLcg(17), 200);
        ExplainableBoostingMachineRegression<double> Fit(int bags)
        {
            var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
            {
                Seed = 3,
                OuterBags = bags,
                EarlyStoppingRounds = null,
                CyclicTraining = true,
                SmoothingRounds = 0,
                InteractionSmoothingRounds = 0,
                GreedyRatio = 0,
                SubsampleRatio = 1.0,
                NumberOfOuterIterations = 50
            });
            model.Train(x, new Vector<double>(y));
            return model;
        }

        Assert.Equal(Predict(Fit(1), x), Predict(Fit(14), x));
    }

    /// <summary>
    /// The pairs are chosen as InterpretML 0.7.8's EBMModel.fit merges its bags' FAST rankings: per-bag ranks
    /// (strongest first) averaged over the bags, lowest mean rank kept. The expected values come from running that
    /// merge code (sort(reverse=True), the running-mean update, heapq.nsmallest on (mean rank, indices)) on these
    /// gains. Summing the gains instead would keep (0, 1), whose 100 in one bag outweighs two bags where it ranks last.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void Interaction_pairs_are_the_lowest_mean_rank_over_the_bags_as_in_interpret()
    {
        var candidates = new[] { (0, 1), (0, 2), (1, 2) };
        var gains = new[] { new[] { 100.0, 1, 2 }, new[] { 0.1, 0.3, 0.2 }, new[] { 0.1, 0.3, 0.2 } };

        Assert.Equal(new[] { (0, 2) },
            AdditiveModelFitter.PoolPairRanks(candidates, gains, 1).ToArray());
        Assert.Equal(new[] { (0, 2), (1, 2) },
            AdditiveModelFitter.PoolPairRanks(candidates, gains, 2).ToArray());
        // Equal strengths: Python's reverse tuple sort ranks the larger indices first.
        Assert.Equal(new[] { (1, 2), (0, 2) },
            AdditiveModelFitter.PoolPairRanks(candidates, new[] { new double[3] }, 2).ToArray());
    }

    /// <summary>
    /// MaxInteractionBins used to be the number of pairs (default 10) and is now the bins per feature in a pair. A model
    /// saved by an earlier version, whose payload starts with the tree depth, is refused, so its 10 is never read as bins.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void Model_saved_by_an_earlier_version_is_refused_and_changes_no_setting()
    {
        var options = new ExplainableBoostingMachineOptions();
        var model = new ExplainableBoostingMachineRegression<double>(options);
        byte[] old = new[] { 10, 2, 1, -1, 0, 10 }.SelectMany(BitConverter.GetBytes).ToArray();

        var error = Assert.Throws<System.IO.InvalidDataException>(() => model.Deserialize(old));

        Assert.Contains("saved by an earlier AiDotNet version", error.Message);
        Assert.Equal(64, options.MaxInteractionBins);
        Assert.Null(options.MaxInteractions);
        Assert.Equal(5.0, options.InteractionsPerFeature);
    }

    /// <summary>The number of pairs and the size of their grids are separate settings.</summary>
    [Fact]
    [Trait("category", "unit")]
    public void MaxInteractions_counts_pairs_and_MaxInteractionBins_sizes_their_grids()
    {
        var rng = new ReferenceLcg(7);
        var x = new Matrix<double>(120, 4);
        var y = new double[120];
        for (int i = 0; i < 120; i++)
        {
            for (int f = 0; f < 4; f++) x[i, f] = rng.Uniform();
            y[i] = x[i, 0] * x[i, 1] - x[i, 2] * x[i, 3];
        }

        ExplainableBoostingMachineRegression<double> Fit(int? pairs, double perFeature)
        {
            var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
            {
                Seed = 1, OuterBags = 1, NumberOfOuterIterations = 5, MaxInteractions = pairs,
                InteractionsPerFeature = perFeature, MaxInteractionBins = 7,
            });
            model.Train(x, new Vector<double>(y));
            return model;
        }

        Assert.Equal(2, Fit(2, 5).InteractionTerms.Count);
        Assert.Equal(3, Fit(null, 0.6).InteractionTerms.Count);
        Assert.Equal(6, Fit(null, 5).InteractionTerms.Count);
        Assert.Empty(Fit(0, 5).InteractionTerms);
        Assert.All(Fit(2, 5).InteractionTerms.Values, grid => Assert.Equal((7, 7), (grid.Rows, grid.Columns)));
    }
}

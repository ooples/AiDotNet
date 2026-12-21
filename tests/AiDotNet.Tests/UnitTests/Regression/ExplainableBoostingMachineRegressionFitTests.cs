using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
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
                RegularizationStrength = 0.0,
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
            RegularizationStrength = 0.0,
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
            RegularizationStrength = 0.0,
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
            MinSamplesPerBin = 1,
            DetectInteractions = false,
            RegularizationStrength = 0.0,
            EarlyStoppingRounds = null,
            Seed = 1
        });
        model.Train(x, new Vector<double>(new[] { -1e-7, 1e-7 }));

        var predictions = Predict(model, x);
        Assert.Equal(-1.0, predictions[0] / 1e-7, 9);
        Assert.Equal(1.0, predictions[1] / 1e-7, 9);
    }

    /// <summary>
    /// A round whose subsample holds fewer rows than MinSamplesPerBin leaves the shape unchanged: a single row must not
    /// move the whole feature (4 rows, SubsampleRatio 0.25, MinSamplesPerBin 2: every prediction stays the mean).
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
            MinSamplesPerBin = 2,
            DetectInteractions = false,
            RegularizationStrength = 0.0,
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
    /// With no validation split, a cyclic feature order and no row subsampling, every outer bag is the same fit, so the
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
                SubsampleRatio = 1.0,
                NumberOfOuterIterations = 50
            });
            model.Train(x, new Vector<double>(y));
            return model;
        }

        Assert.Equal(Predict(Fit(1), x), Predict(Fit(14), x));
    }
    /// <summary>
    /// A bag's held-out rows must not choose the pairs that bag then early-stops on. The pair ranking used to be summed
    /// over the bags, so other bags' training rows, which include this bag's held-out rows, picked one shared list.
    /// Here every target is zero except an x1-x2 interaction on bag 0's held-out rows: bag 0's own training rows carry
    /// no signal, so it must pick no pair, while bag 1, which trains on most of those rows, finds the pair.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void A_bags_held_out_rows_do_not_choose_its_interaction_pairs()
    {
        var rng = new ReferenceLcg(23);
        const int n = 200;
        var x = new Matrix<double>(n, 3);
        for (int i = 0; i < n; i++)
        {
            for (int f = 0; f < 3; f++) x[i, f] = 2 * rng.Uniform() - 1;
        }

        ExplainableBoostingMachineRegression<double> Fit(double[] y)
        {
            var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
            {
                Seed = 3,
                OuterBags = 2,
                EarlyStoppingRounds = 5,
                ValidationFraction = 0.3,
                CyclicTraining = true,
                SubsampleRatio = 1.0,
                DetectInteractions = true,
                MaxInteractionBins = 1,
                NumberOfOuterIterations = 20
            });
            model.Train(x, new Vector<double>(y));
            return model;
        }

        int[] heldOutByBag0 = Fit(new double[n]).BagValidationRowsForTesting()[0];
        Assert.NotEmpty(heldOutByBag0);
        var targets = new double[n];
        foreach (int row in heldOutByBag0) targets[row] = 4 * Math.Sign(x[row, 1]) * Math.Sign(x[row, 2]);

        var fitted = Fit(targets);
        Assert.Equal(heldOutByBag0, fitted.BagValidationRowsForTesting()[0]);
        Assert.Empty(fitted.BagInteractionPairsForTesting()[0]);
        Assert.Equal(new[] { (1, 2) }, fitted.BagInteractionPairsForTesting()[1]);
    }
}

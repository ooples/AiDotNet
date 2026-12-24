using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Batch normalization in the survival networks, and DeepHit's evaluation times. DeepHit's UseBatchNormalization and
/// EvaluationHorizons did nothing before, and DeepSurv scored a single row without its normalization.
/// </summary>
public class SurvivalBatchNormTests
{
    private const int Rows = 65, Features = 3;

    private static (Matrix<double> X, Vector<double> Times, Vector<double> Events) Data()
    {
        var random = new Random(4);
        var x = new Matrix<double>(Rows, Features);
        var times = new Vector<double>(Rows);
        var events = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            for (int j = 0; j < Features; j++) x[i, j] = (random.NextDouble() * 4) - 2;
            times[i] = 5 * Math.Exp(-0.8 * x[i, 0]) * (0.5 + random.NextDouble());
            events[i] = random.NextDouble() < 0.75 ? 1 : 0;
        }

        return (x, times, events);
    }

    // Batches of 16 leave one row over, which cannot be normalized on its own.
    private static DeepHit<double> DeepHit(bool normalize, double[]? horizons = null, int batchSize = 16) => new(new DeepHitOptions<double>
    {
        NumTimeBins = 8, HiddenLayerSize = 6, NumSharedLayers = 1, NumCauseLayers = 1, BatchSize = batchSize, Epochs = 15, Seed = 3,
        DropoutRate = 0, EarlyStoppingPatience = null, UseBatchNormalization = normalize, EvaluationHorizons = horizons,
    });

    private static Matrix<double> Row(Matrix<double> x, int row) => x.GetRows(new[] { row });

    [Fact(Timeout = 60000)]
    [Trait("category", "unit")]
    public async Task Gradients_MatchFiniteDifferences()
    {
        await Task.Yield();
        var random = new Random(1);
        const int n = 5, width = 3;
        double[] Draw(int count) => Enumerable.Range(0, count).Select(_ => (random.NextDouble() * 2) - 1).ToArray();
        double[] values = Draw(n * width), weights = Draw(n * width), gamma = Draw(width), beta = Draw(width);

        (Tensor<double> Output, Vector<double> Mean, Vector<double> Variance) Forward() => SurvivalNetworkOps.BatchNormalize(
            new Tensor<double>((double[])values.Clone(), new[] { n, width }), n, new Vector<double>((double[])gamma.Clone()),
            new Vector<double>((double[])beta.Clone()), new Vector<double>(width), new Vector<double>(width), training: true);
        double Loss() => Forward().Output.ToArray().Zip(weights, (a, b) => a * b).Sum();

        var (_, mean, variance) = Forward();
        var (gammaGradient, betaGradient, delta) = SurvivalNetworkOps.BatchNormBackward(
            new Tensor<double>((double[])values.Clone(), new[] { n, width }), n, new Tensor<double>(weights, new[] { n, width }),
            new Vector<double>((double[])gamma.Clone()), mean, variance);

        void Check(double[] parameters, double[] gradient)
        {
            for (int i = 0; i < parameters.Length; i++)
            {
                const double h = 1e-6;
                double at = parameters[i];
                parameters[i] = at + h;
                double up = Loss();
                parameters[i] = at - h;
                double down = Loss();
                parameters[i] = at;
                Assert.Equal((up - down) / (2 * h), gradient[i], 6);
            }
        }

        Check(values, delta.ToArray());
        Check(gamma, gammaGradient.ToArray());
        Check(beta, betaGradient.ToArray());
    }

    [Fact(Timeout = 60000)]
    [Trait("category", "unit")]
    public async Task DeepHit_NormalizesOnlyWhenAsked()
    {
        var (x, times, events) = Data();
        var with = DeepHit(normalize: true);
        var without = DeepHit(normalize: false);
        await with.TrainAsync(x, times, events);
        await without.TrainAsync(x, times, events);
        var a = with.PredictPMF(x).ToArray();
        var b = without.PredictPMF(x).ToArray();
        Assert.All(a, value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
        Assert.Contains(a.Zip(b, (p, q) => Math.Abs(p - q)), difference => difference > 1e-4);
        Assert.True(with.ComputeCIndex(x, times, events) > 0.6);
    }

    [Fact(Timeout = 60000)]
    [Trait("category", "unit")]
    public async Task ARow_GetsTheSamePredictionAloneAsAmongOthers()
    {
        var (x, times, events) = Data();
        var hit = DeepHit(normalize: true);
        await hit.TrainAsync(x, times, events);
        var surv = new DeepSurv<double>(new DeepSurvOptions<double> { HiddenLayerSize = 6, Epochs = 10, Seed = 3, UseBatchNormalization = true });
        await surv.TrainAsync(x, times, events);

        var mass = hit.PredictPMF(x);
        var risks = surv.PredictRiskScores(x);
        for (int row = 0; row < 5; row++)
        {
            var alone = hit.PredictPMF(Row(x, row)).ToArray();
            for (int i = 0; i < alone.Length; i++) Assert.Equal(mass.ToArray()[(row * alone.Length) + i], alone[i], 10);
            Assert.Equal(risks[row], surv.PredictRiskScores(Row(x, row))[0], 10);
        }
    }

    [Fact(Timeout = 60000)]
    [Trait("category", "unit")]
    public async Task Normalized_DeepHit_promotes_singleton_batches_and_refuses_a_single_training_row()
    {
        var (x, times, events) = Data();
        DeepHit<double> Model(int batch) => new(new DeepHitOptions<double>
        {
            NumSharedLayers = 1, NumCauseLayers = 1, HiddenLayerSize = 4, BatchSize = batch, Epochs = 2,
            Seed = 2, DropoutRate = 0, UseBatchNormalization = true,
        });
        var single = Model(1);
        var pair = Model(2);
        await single.TrainAsync(x, times, events);
        await pair.TrainAsync(x, times, events);
        Assert.Equal(pair.PredictPMF(x).ToArray(), single.PredictPMF(x).ToArray());
        await Assert.ThrowsAsync<InvalidOperationException>(() => Model(1).TrainAsync(Row(x, 0),
            new Vector<double>(new[] { 1.0 }), new Vector<double>(new[] { 1.0 })));
    }

    [Fact(Timeout = 60000)]
    [Trait("category", "unit")]
    public async Task Normalized_DeepHit_preserves_ranking_pairs_in_validation_with_a_batch_size_of_one()
    {
        var (x, times, events) = Data();
        using var model = new DeepHit<double>(new DeepHitOptions<double>
        {
            NumSharedLayers = 1, NumCauseLayers = 1, HiddenLayerSize = 4, NumTimeBins = 2, Epochs = 1,
            BatchSize = 1, UseBatchNormalization = true, RankingWeight = 2, ValidationFraction = 0.2,
            DropoutRate = 0, Seed = 2,
        });
        await model.TrainAsync(x, times, events);

        // Identical inputs give identical incidence at the first subject's event time. The one
        // comparable pair therefore contributes exp(0) * RankingWeight / 2² to their joint loss.
        var pair = new Matrix<double>(2, Features);
        var bins = new Tensor<double>(new[] { 0.0, 1.0 }, new[] { 2 });
        var causes = new Tensor<double>(new[] { 1.0, 1.0 }, new[] { 2 });
        double Score(params int[] rows) => model.HeldOutLoss(pair, rows, bins, causes);
        double likelihood = (Score(0) + Score(1)) / 2;
        Assert.Equal(likelihood + 0.5, Score(0, 1), 10);
    }

    [Fact(Timeout = 60000)]
    [Trait("category", "unit")]
    public async Task Restricted_mean_ends_at_the_largest_observation()
    {
        var (x, _, _) = Data();
        var times = new Vector<double>(Enumerable.Range(0, Rows).Select(i => i == 0 ? 1.0 : 10.0).ToArray());
        var censored = new Vector<double>(Rows);
        var model = new DeepHit<double>(new DeepHitOptions<double>
        {
            NumTimeBins = 2, HiddenLayerSize = 4, Epochs = 50, Seed = 2, LearningRate = 0.05,
            DropoutRate = 0, EarlyStoppingPatience = null,
        });
        await model.TrainAsync(x, times, censored);
        Assert.All(model.PredictExpectedTime(x).ToArray(), value => Assert.InRange(value, 1.0, 10.0));
    }

    [Theory(Timeout = 60000)]
    [InlineData(0.25)]
    [InlineData(0.75)]
    [Trait("category", "unit")]
    public async Task DeepSurv_RequiresARiskComparisonInBothPartitions(double validationFraction)
    {
        var model = new DeepSurv<double>(new DeepSurvOptions<double> { ValidationFraction = validationFraction, Epochs = 1 });
        var times = new Vector<double>(new double[] { 1, 2, 3, 4 });
        var events = new Vector<double>(new double[] { 1, 1, 1, 1 });
        await Assert.ThrowsAsync<InvalidOperationException>(() => model.TrainAsync(new Matrix<double>(4, 1), times, events));
    }

    [Theory(Timeout = 60000)]
    [InlineData(1)]
    [InlineData(16)]
    [Trait("category", "unit")]
    public async Task ASavedDeepHit_KeepsItsNormalization(int batchSize)
    {
        var (x, times, events) = Data();
        var model = DeepHit(normalize: true, batchSize: batchSize);
        await model.TrainAsync(x, times, events);
        double endpoint = times.ToArray().Max();
        Assert.All(model.PredictExpectedTime(x).ToArray(), value => Assert.InRange(value, 0.0, endpoint));
        var loaded = DeepHit(normalize: true);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(model.PredictPMF(x).ToArray(), loaded.PredictPMF(x).ToArray());
        Assert.Equal(model.PredictExpectedTime(x).ToArray(), loaded.PredictExpectedTime(x).ToArray());
        Assert.Equal(model.PredictPMF(x).ToArray(), ((DeepHit<double>)model.Clone()).PredictPMF(x).ToArray());
    }

    [Fact(Timeout = 60000)]
    [Trait("category", "unit")]
    public async Task EvaluationHorizons_AverageTheTimeDependentIndex()
    {
        var (x, times, events) = Data();
        double[] horizons = { 3.0, 6.0 };
        var model = DeepHit(normalize: false, horizons);
        await model.TrainAsync(x, times, events);

        double expected = 0;
        foreach (double horizon in horizons)
        {
            var survival = model.PredictSurvival(x, new Vector<double>(new[] { horizon }));
            int concordant = 0, pairs = 0;
            for (int i = 0; i < Rows; i++)
            {
                if (events[i] == 0 || times[i] > horizon) continue;
                for (int j = 0; j < Rows; j++)
                {
                    if (times[i] >= times[j] || survival[i, 0] == survival[j, 0]) continue;
                    pairs++;
                    if (survival[i, 0] < survival[j, 0]) concordant++;
                }
            }

            expected += (double)concordant / pairs / horizons.Length;
        }

        Assert.Equal(expected, model.ComputeCIndex(x, times, events), 12);
        var overall = DeepHit(normalize: false);
        await overall.TrainAsync(x, times, events);
        Assert.NotEqual(expected, overall.ComputeCIndex(x, times, events), 6);
    }
}

/// <summary>
/// The penalties, the held-out rows and the expected time of the survival networks.
/// </summary>
/// <remarks>
/// The reference values come from the same training written with torch 2.16 (losses from the papers, penalties written into
/// the loss, torch.optim.Adam), started from the same weights. They do not come from running the authors' programs.
/// </remarks>
public class SurvivalNetworkTrainingTests
{
    private const int Rows = 24;

    private static (Matrix<double> X, Vector<double> Times, Vector<double> Events, Vector<double> Causes) Data()
    {
        var x = new Matrix<double>(Rows, 2);
        var times = new Vector<double>(Rows);
        var events = new Vector<double>(Rows);
        var causes = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            x[i, 0] = Math.Sin(1.7 * i);
            x[i, 1] = Math.Cos(2.3 * i);
            times[i] = (5 * Math.Exp(-0.7 * x[i, 0])) + (0.31 * i);
            events[i] = i % 4 == 0 ? 0 : 1;
            causes[i] = i % 4 == 0 ? 0 : 1 + (i % 2);
        }

        return (x, times, events, causes);
    }

    private static DeepSurvOptions<double> Surv(double l1 = 0, double l2 = 0.001) => new()
    {
        NumHiddenLayers = 1, HiddenLayerSize = 4, Seed = 5, Epochs = 30, BatchSize = Rows, LearningRate = 0.02, DropoutRate = 0,
        UseBatchNormalization = false, EarlyStoppingPatience = null, L1Regularization = l1, L2Regularization = l2,
    };

    private static DeepHitOptions<double> Hit(double l2 = 0.001, double outputL1 = 0, double? outputL2 = null) => new()
    {
        NumSharedLayers = 1, NumCauseLayers = 1, HiddenLayerSize = 4, NumTimeBins = 4, NumRisks = 2, Seed = 5, Epochs = 30,
        BatchSize = Rows, LearningRate = 0.02, DropoutRate = 0, EarlyStoppingPatience = null, L2Regularization = l2,
        OutputL1Regularization = outputL1, OutputL2Regularization = outputL2,
    };

    private static async Task<double[]> Risks(DeepSurvOptions<double> options)
    {
        var (x, times, events, _) = Data();
        var model = new DeepSurv<double>(options);
        await model.TrainAsync(x, times, events);
        double[] risks = model.PredictRiskScores(x).ToArray();

        // The Cox loss doesn't depend on the output bias, whose gradient is only rounding: compare the differences to row 0.
        return risks.Skip(1).Select(risk => risk - risks[0]).ToArray();
    }

    private static async Task<double[]> Masses(DeepHitOptions<double> options)
    {
        var (x, times, _, causes) = Data();
        var model = new DeepHit<double>(options);
        await model.TrainAsync(x, times, causes);
        return model.PredictPMF(x).ToArray();
    }

    private static void AssertClose(double[] expected, double[] actual)
    {
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 9);
    }

    [Theory(Timeout = 60000)]
    [Trait("category", "unit")]
    [InlineData(0, 0.001, new[] { 0.963594323896, -0.188424838636, -0.832442319697, 0.644837227376 })]
    [InlineData(0.02, 0, new[] { 0.838733181542, -0.090475915942, -0.661312070365, 0.603268948766 })]
    [InlineData(0.02, 0.05, new[] { 0.799859614154, -0.034347001695, -0.571935201611, 0.606085311429 })]
    public async Task DeepSurv_PenaltiesMatchTorch(double l1, double l2, double[] expected)
        => AssertClose(expected, await Risks(Surv(l1, l2)));

    [Theory(Timeout = 60000)]
    [Trait("category", "unit")]
    [InlineData(0.001, 0, double.NaN, new[] { 0.002811923654, 0.011557557258, 0.044972165363, 0.318195542489, 0.041673038534, 0.309931160681, 0.161507140513, 0.053889966185 })]
    [InlineData(0.02, 0, 0, new[] { 0.008029524221, 0.019538884278, 0.055506522024, 0.25742228458, 0.062675271674, 0.270640636521, 0.205065429664, 0.056637904886 })]
    [InlineData(0.001, 0.01, 0.03, new[] { 0.008623361879, 0.045203221032, 0.080215592591, 0.25986292258, 0.060044807006, 0.258890984579, 0.176114015271, 0.053283045358 })]
    public async Task DeepHit_PenaltiesMatchTorch(double l2, double outputL1, double outputL2, double[] expected)
        => AssertClose(expected, await Masses(Hit(l2, outputL1, double.IsNaN(outputL2) ? null : outputL2)));

    [Fact(Timeout = 60000)]
    [Trait("category", "unit")]
    public async Task DeepHit_OutputL2IsL2WhenNotSet()
    {
        double[] unset = await Masses(Hit(0.02));
        Assert.Equal(unset, await Masses(Hit(0.02, 0, 0.02)));
        Assert.NotEqual(unset, await Masses(Hit(0.02, 0, 0.0)));
    }

    [Theory(Timeout = 60000)]
    [Trait("category", "unit")]
    [InlineData(-0.1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public async Task UnusablePenalties_AreRefused(double value)
    {
        await Task.Yield();
        void Refused(string setting, Action create) =>
            Assert.Contains(setting, Assert.Throws<ArgumentOutOfRangeException>(create).Message);
        Refused("L1Regularization", () => new DeepSurv<double>(new DeepSurvOptions<double> { L1Regularization = value }));
        Refused("L2Regularization", () => new DeepSurv<double>(new DeepSurvOptions<double> { L2Regularization = value }));
        Refused("L2Regularization", () => new DeepHit<double>(new DeepHitOptions<double> { L2Regularization = value }));
        Refused("OutputL1Regularization", () => new DeepHit<double>(new DeepHitOptions<double> { OutputL1Regularization = value }));
        Refused("OutputL2Regularization", () => new DeepHit<double>(new DeepHitOptions<double> { OutputL2Regularization = value }));
        Refused("ValidationFraction", () => new DeepSurv<double>(new DeepSurvOptions<double> { ValidationFraction = value }));
        Refused("ValidationFraction", () => new DeepHit<double>(new DeepHitOptions<double> { ValidationFraction = value }));
    }

    [Fact(Timeout = 60000)]
    [Trait("category", "unit")]
    public async Task HoldOut_KeepsTheShareOfEvents()
    {
        await Task.Yield();
        var events = new Vector<double>(Enumerable.Range(0, 100).Select(i => i < 30 ? 1.0 : 0.0).ToArray());
        var (training, heldOut) = SurvivalNetworkOps.HoldOut(events, 0.2, new Random(1));
        Assert.Equal(20, heldOut.Length);
        Assert.Equal(6, heldOut.Count(row => events[row] == 1));
        Assert.Equal(Enumerable.Range(0, 100), training.Concat(heldOut).OrderBy(row => row));
        Assert.Equal(heldOut, SurvivalNetworkOps.HoldOut(events, 0.2, new Random(1)).HeldOut);
        Assert.Empty(SurvivalNetworkOps.HoldOut(events, 0, new Random(1)).HeldOut);
        Assert.Throws<ArgumentException>(() => SurvivalNetworkOps.HoldOut(events, 0.01, new Random(1)));
        Assert.Throws<ArgumentException>(() => SurvivalNetworkOps.HoldOut(events, 0.99, new Random(1)));
    }

    [Fact(Timeout = 60000)]
    [Trait("category", "unit")]
    public async Task HeldOutRows_ChangeTheFitAndStayReproducible()
    {
        DeepSurvOptions<double> surv = Surv();
        surv.ValidationFraction = 0.25;
        DeepHitOptions<double> hit = Hit();
        hit.ValidationFraction = 0.25;
        double[] risks = await Risks(surv), masses = await Masses(hit);
        Assert.Equal(risks, await Risks(surv));
        Assert.Equal(masses, await Masses(hit));
        Assert.NotEqual(risks, await Risks(Surv()));
        Assert.NotEqual(masses, await Masses(Hit()));
    }

    [Fact(Timeout = 60000)]
    [Trait("category", "unit")]
    public async Task ExpectedTime_CountsThoseWithoutAnEvent()
    {
        // Group 1 nearly always has a late event; group 0 rarely has one, but then early. The time given an event would
        // call group 0 the one at risk.
        var random = new Random(7);
        const int rows = 200;
        var x = new Matrix<double>(rows, 1);
        var times = new Vector<double>(rows);
        var events = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = i % 2;
            events[i] = random.NextDouble() < (i % 2 == 1 ? 0.9 : 0.1) ? 1 : 0;
            times[i] = events[i] == 0 ? 10 : (5 * (i % 2)) + 0.1 + (4.8 * random.NextDouble());
        }

        var model = new DeepHit<double>(new DeepHitOptions<double> { NumTimeBins = 10, HiddenLayerSize = 8, Seed = 5 });
        await model.TrainAsync(x, times, events);
        double[] expected = model.PredictExpectedTime(x).ToArray();
        Assert.Equal(expected, model.Predict(x).ToArray());
        Assert.True(expected[0] > expected[1], $"without event {expected[0]}, with event {expected[1]}");
        Assert.InRange(expected[0], 9.0, 10.0);
        Assert.InRange(expected[1], 6.5, 9.0);
    }
}

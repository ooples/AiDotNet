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

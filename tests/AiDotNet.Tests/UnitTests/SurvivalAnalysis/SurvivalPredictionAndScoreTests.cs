using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.SurvivalAnalysis;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SurvivalAnalysis;

/// <summary>
/// What Predict returns.
/// </summary>
public class SurvivalPredictionAndScoreTests
{
    [Fact]
    public void NoEvents_StillChecksThePredictionLayout()
    {
        var model = new KaplanMeierEstimator<double>();
        var x = new Matrix<double>(3, 2);
        model.FitSurvival(x, new Vector<double>(new[] { 1.0, 2.0, 3.0 }), new Vector<int>(3));
        Assert.Throws<ArgumentNullException>(() => model.Predict(null!));
        Assert.Throws<ArgumentException>(() => model.Predict(new Matrix<double>(3, 99)));
        Assert.True(double.IsPositiveInfinity(model.Predict(x)[0]));
        Assert.True(double.IsPositiveInfinity(model.Predict(new Matrix<double>(3, 3))[0]));
    }

    [Theory]
    [InlineData("Cox")]
    [InlineData("Weibull")]
    [InlineData("LogNormal")]
    [InlineData("Forest")]
    [InlineData("KaplanMeier")]
    [InlineData("NelsonAalen")]
    public void PredictFollowsTheSetting_AndNeverTurnsTheScoreAround(string name)
    {
        var (x, weeks, events) = CensoredRossi<double>(0, 432);
        var byTime = Fit(name, new SurvivalModelOptions(), x, weeks, events);
        var byRisk = Fit(name, new SurvivalModelOptions { PredictionType = SurvivalPredictionType.Risk }, x, weeks, events);
        var byProbability = Fit(name, new SurvivalModelOptions
        {
            PredictionType = SurvivalPredictionType.SurvivalProbability,
            PredictionTime = 30.0
        }, x, weeks, events);

        double[] median = byTime.PredictMedianSurvivalTime(x).ToArray();
        double[] risk = byTime.PredictRisk(x).ToArray();
        double[] probability = byTime.PredictSurvivalProbability(x, new Vector<double>(new[] { 30.0 })).GetColumn(0).ToArray();
        Assert.Equal(median, byTime.Predict(x).ToArray());
        Assert.Equal(risk, byRisk.Predict(x).ToArray());
        Assert.Equal(probability, byProbability.Predict(x).ToArray());

        double index = byTime.CalculateConcordanceIndex(x, weeks, events);
        Assert.Equal(index, byRisk.CalculateConcordanceIndex(x, weeks, events));
        Assert.Equal(index, byProbability.CalculateConcordanceIndex(x, weeks, events));

        if (name is "KaplanMeier" or "NelsonAalen")
        {
            Assert.Equal(0.5, index);
            Assert.All(median, value => Assert.Equal(median[0], value));
            return;
        }

        // Training rows, so the score of a model with covariates is above chance if the direction is right.
        Assert.True(index > 0.55, $"{name}: concordance index {index}.");
        if (name == "Forest") return;

        // One curve is above the other everywhere in these models, so the order of all three is the same.
        for (int i = 1; i < x.Rows; i++)
        {
            if (Math.Abs(risk[i] - risk[0]) < 1e-9 * risk[0]) continue;
            bool riskier = risk[i] > risk[0];
            Assert.True(riskier ? median[i] <= median[0] : median[i] >= median[0], $"{name}: median of row {i}.");
            Assert.True(riskier ? probability[i] <= probability[0] : probability[i] >= probability[0], $"{name}: probability of row {i}.");
        }
    }

    [Fact]
    public void OldPredictionsOfCoxAndKaplanMeierAreASettingAway()
    {
        var (x, weeks, events) = CensoredRossi<double>(0, 432);
        var cox = Fit("Cox", new SurvivalModelOptions { PredictionType = SurvivalPredictionType.Risk }, x, weeks, events);
        Assert.Equal(cox.PredictHazardRatio(x).ToArray(), cox.Predict(x).ToArray());

        double[] eventTimes = Enumerable.Range(0, weeks.Length).Where(i => events[i] == 1).Select(i => weeks[i])
            .Distinct().OrderBy(t => t).ToArray();
        double middle = eventTimes[eventTimes.Length / 2];
        var kaplanMeier = Fit("KaplanMeier", new SurvivalModelOptions
        {
            PredictionType = SurvivalPredictionType.SurvivalProbability,
            PredictionTime = middle
        }, x, weeks, events);
        double expected = kaplanMeier.GetBaselineSurvival(new Vector<double>(new[] { middle }))[0];
        Assert.All(kaplanMeier.Predict(x).ToArray(), value => Assert.Equal(expected, value));
    }

    [Fact]
    public void PredictionSettingsThatContradictEachOther_AreRefused()
    {
        Assert.Throws<ArgumentException>(() =>
            new KaplanMeierEstimator<double>(new KaplanMeierEstimatorOptions { PredictionTime = 3.0 }));
        Assert.Throws<ArgumentException>(() => new KaplanMeierEstimator<double>(new KaplanMeierEstimatorOptions
        {
            PredictionType = SurvivalPredictionType.SurvivalProbability
        }));
        foreach (double time in new[] { 0.0, -1.0, double.NaN, double.PositiveInfinity })
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new KaplanMeierEstimator<double>(new KaplanMeierEstimatorOptions
            {
                PredictionType = SurvivalPredictionType.SurvivalProbability,
                PredictionTime = time
            }));
        }
    }

    [Fact]
    public void PredictionSettingsAreSavedWithTheModel()
    {
        var (x, weeks, events) = CensoredRossi<double>(0, 432);
        var model = Fit("Cox", new SurvivalModelOptions
        {
            PredictionType = SurvivalPredictionType.SurvivalProbability,
            PredictionTime = 30.0
        }, x, weeks, events);
        var loaded = new CoxProportionalHazards<double>();
        loaded.Deserialize(model.Serialize());

        Assert.Equal(model.Predict(x).ToArray(), loaded.Predict(x).ToArray());
        Assert.Equal(model.Predict(x).ToArray(), model.Clone().Predict(x).ToArray());
    }

    [Theory]
    [InlineData(24)]
    [InlineData(28)]
    [InlineData(100)]
    [InlineData(112)]
    public void MedianIsNotOneEventLate_WhenTheCurveReachesAHalfExactly(int subjects)
    {
        var times = new Vector<double>(Enumerable.Range(1, subjects).Select(i => (double)i).ToArray());
        var events = new Vector<int>(Enumerable.Repeat(1, subjects).ToArray());
        var model = new KaplanMeierEstimator<double>();
        model.FitSurvival(new Matrix<double>(subjects, 1), times, events);

        Assert.Equal(subjects / 2.0, model.PredictMedianSurvivalTime()[0]);
    }

    [Theory]
    [InlineData("Weibull")]
    [InlineData("LogNormal")]
    [InlineData("KaplanMeier")]
    [InlineData("Cox")]
    public void PredictForAShare_IsWhereTheCurveComesDownToIt(string name)
    {
        var (x, weeks, events) = CensoredRossi<double>(0, 432);
        var early = Fit(name, new SurvivalModelOptions { PredictionSurvivalShare = 0.9 }, x, weeks, events);
        var late = Fit(name, new SurvivalModelOptions { PredictionSurvivalShare = 0.8 }, x, weeks, events);
        double first = early.Predict(x)[1];
        Assert.True(first < late.Predict(x)[1]);

        // 90% are still without the event at that time; a curve with steps is at or below it, and above it just before.
        double at = early.PredictSurvivalProbability(x, new Vector<double>(new[] { first }))[1, 0];
        if (name is "Weibull" or "LogNormal") Assert.Equal(0.9, at, 9);
        else
        {
            Assert.True(at <= 0.9);
            Assert.True(early.PredictSurvivalProbability(x, new Vector<double>(new[] { first - 0.5 }))[1, 0] > 0.9);
        }

        Assert.Equal(early.PredictMedianSurvivalTime(x).ToArray(), late.PredictMedianSurvivalTime(x).ToArray());
    }

    [Fact]
    public void EmptyCurve_StillChecksBothInputLayouts()
    {
        var model = new CoxProportionalHazards<double>();
        model.FitSurvival(new Matrix<double>(3, 2), new Vector<double>(new double[] { 1, 2, 3 }), new Vector<int>(3));
        Assert.Throws<ArgumentNullException>(() => model.Predict(null!));
        Assert.Throws<ArgumentException>(() => model.Predict(new Matrix<double>(2, 99)));
        foreach (int columns in new[] { 2, 3 })
            Assert.All(model.Predict(new Matrix<double>(2, columns)).ToArray(), x => Assert.Equal(double.PositiveInfinity, x));
    }

    [Fact]
    public void SharesOnEitherSideOfAMedianStep_RemainDistinct()
    {
        var settings = new KaplanMeierEstimatorOptions();
        var model = new KaplanMeierEstimator<double>(settings);
        var x = new Matrix<double>(2, 1);
        model.FitSurvival(x, new Vector<double>(new double[] { 1, 2 }), new Vector<int>(new[] { 1, 1 }));
        Assert.Equal(1.0, model.Predict(x)[0]);
        settings.PredictionSurvivalShare = 0.4999999995;
        Assert.Equal(2.0, model.Predict(x)[0]);
        Assert.Equal(1.0, model.PredictMedianSurvivalTime(x)[0]);
    }

    [Fact]
    public void ScalarTimePredictions_DoNotAllocateTheWholeSurvivalGrid()
    {
        var (x, weeks, events) = CensoredRossi<double>(0, 432);
        foreach (var model in new SurvivalModelBase<double>[] { new CoxWithoutGrid(), new KaplanMeierWithoutGrid() })
        {
            model.FitSurvival(x, weeks, events);
            Assert.Equal(x.Rows, model.Predict(x).Length);
        }
    }

    private sealed class CoxWithoutGrid : CoxProportionalHazards<double>
    {
        public override Matrix<double> PredictSurvivalProbability(Matrix<double> x, Vector<double> times)
            => throw new InvalidOperationException("Scalar time lookup expanded the Cox survival grid.");
    }

    private sealed class KaplanMeierWithoutGrid : KaplanMeierEstimator<double>
    {
        public override Matrix<double> PredictSurvivalProbability(Matrix<double> x, Vector<double> times)
            => throw new InvalidOperationException("Scalar time lookup expanded the Kaplan-Meier survival grid.");
    }

    [Fact]
    public void WeibullTime_RemainsFiniteWhenTheSeparatePowerWouldOverflow()
    {
        const double share = 1e-20;
        var (x, weeks, events) = CensoredRossi<double>(0, 432);
        var model = new WeibullAFT<double>(new WeibullAFTOptions { PredictionSurvivalShare = share });
        model.FitSurvival(x, weeks, events);
        var parameters = model.GetParameters();
        parameters[0] = -100.0;
        parameters[1] = 200.0;
        model.SetParameters(parameters);
        var time = model.Predict(new Matrix<double>(1, x.Columns))[0];
        Assert.Equal(-100.0 + 200.0 * Math.Log(-Math.Log(share)), Math.Log(time), 9);
    }

    [Fact]
    public void ShareSettingsOutOfRange_AreRefused()
    {
        foreach (double share in new[] { 0.0, 1.0, -0.5, double.NaN })
        {
            Assert.Throws<ArgumentOutOfRangeException>(() =>
                new KaplanMeierEstimator<double>(new KaplanMeierEstimatorOptions { PredictionSurvivalShare = share }));
        }

        Assert.Throws<ArgumentException>(() => new KaplanMeierEstimator<double>(new KaplanMeierEstimatorOptions
        {
            PredictionType = SurvivalPredictionType.Risk,
            PredictionSurvivalShare = 0.9
        }));
    }

    private static (Matrix<T> X, Vector<T> Weeks, Vector<int> Events) CensoredRossi<T>(int start, int end)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var (all, weeks, arrests) = RossiRecidivismData.Load();
        var x = new Matrix<T>(end - start, all.Columns);
        var times = new Vector<T>(end - start);
        var events = new Vector<int>(end - start);
        for (int i = start; i < end; i++)
        {
            for (int j = 0; j < all.Columns; j++) x[i - start, j] = ops.FromDouble(all[i, j]);
            double limit = 10 + (i % 30);
            bool cut = i % 3 == 0 && weeks[i] > limit;
            times[i - start] = ops.FromDouble(cut ? limit : weeks[i]);
            events[i - start] = cut ? 0 : arrests[i];
        }

        return (x, times, events);
    }

    private static SurvivalModelBase<T> Fit<T>(
        string name, SurvivalModelOptions settings, Matrix<T> x, Vector<T> times, Vector<int> events)
    {
        SurvivalPredictionType type = settings.PredictionType;
        double? time = settings.PredictionTime;
        double share = settings.PredictionSurvivalShare;
        SurvivalModelBase<T> model = name switch
        {
            "Cox" => new CoxProportionalHazards<T>(new CoxProportionalHazardsOptions { PredictionType = type, PredictionTime = time, PredictionSurvivalShare = share }),
            "Weibull" => new WeibullAFT<T>(new WeibullAFTOptions { PredictionType = type, PredictionTime = time, PredictionSurvivalShare = share }),
            "LogNormal" => new LogNormalAFT<T>(new LogNormalAFTOptions { PredictionType = type, PredictionTime = time, PredictionSurvivalShare = share }),
            "Forest" => new RandomSurvivalForest<T>(new RandomSurvivalForestOptions
            {
                NumTrees = 20, Seed = 3, PredictionType = type, PredictionTime = time, PredictionSurvivalShare = share
            }),
            "KaplanMeier" => new KaplanMeierEstimator<T>(new KaplanMeierEstimatorOptions { PredictionType = type, PredictionTime = time, PredictionSurvivalShare = share }),
            "NelsonAalen" => new NelsonAalenEstimator<T>(new NelsonAalenEstimatorOptions { PredictionType = type, PredictionTime = time, PredictionSurvivalShare = share }),
            _ => throw new ArgumentOutOfRangeException(nameof(name))
        };
        model.FitSurvival(x, times, events);
        return model;
    }
}

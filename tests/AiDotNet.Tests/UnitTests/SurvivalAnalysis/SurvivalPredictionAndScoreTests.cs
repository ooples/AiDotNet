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
/// What Predict returns, and the integrated Brier score against scikit-survival 0.28.0.
/// </summary>
public class SurvivalPredictionAndScoreTests
{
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

    // scikit-survival 0.28.0, integrated_brier_score, with the curves of lifelines 0.30.3. Fitted on the first 300 rows and
    // scored on the other 132; every third row is censored early, so that events and censorings share times.
    [Theory]
    [InlineData("KaplanMeier", false, 0.11205076661599096)]
    [InlineData("KaplanMeier", true, 0.1202270964281467)]
    [InlineData("Cox", false, 0.11118897832989673)]
    [InlineData("Cox", true, 0.11884305428505143)]
    public void IntegratedBrierScore_MatchesScikitSurvival(string name, bool chosenTimes, double expected)
    {
        Assert.Equal(expected, Score<double>(name, chosenTimes), 6);
        Assert.Equal(expected, Score<float>(name, chosenTimes), 4);
    }

    [Fact]
    public void IntegratedBrierScore_IsTheSameAfterLoading_AndRefusesTimesOutOfRange()
    {
        var (x, weeks, events) = CensoredRossi<double>(0, 300);
        var (testX, testWeeks, testEvents) = CensoredRossi<double>(300, 432);
        var model = Fit("Cox", new SurvivalModelOptions(), x, weeks, events);
        var loaded = new CoxProportionalHazards<double>();
        loaded.Deserialize(model.Serialize());

        var chosen = new Vector<double>(new[] { 45.0, 10.0, 20.0, 30.0 });
        Assert.Equal(model.CalculateIntegratedBrierScore(testX, testWeeks, testEvents, chosen),
            loaded.CalculateIntegratedBrierScore(testX, testWeeks, testEvents, chosen));
        Assert.Equal(model.CalculateIntegratedBrierScore(testX, testWeeks, testEvents),
            loaded.CalculateIntegratedBrierScore(testX, testWeeks, testEvents));

        foreach (var times in new[] { new[] { 10.0 }, new[] { 10.0, 10.0 }, new[] { 0.5, 10.0 }, new[] { 10.0, 52.0 } })
        {
            Assert.Throws<ArgumentException>(
                () => model.CalculateIntegratedBrierScore(testX, testWeeks, testEvents, new Vector<double>(times)));
        }

        Assert.Throws<ArgumentException>(() => model.CalculateIntegratedBrierScore(testX, testWeeks, events));
    }

    private static double Score<T>(string name, bool chosenTimes)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var (x, weeks, events) = CensoredRossi<T>(0, 300);
        var (testX, testWeeks, testEvents) = CensoredRossi<T>(300, 432);
        var model = Fit(name, new SurvivalModelOptions(), x, weeks, events);
        var times = chosenTimes ? new Vector<T>(new[] { 10.0, 20.0, 30.0, 45.0 }.Select(ops.FromDouble).ToArray()) : null;
        return ops.ToDouble(model.CalculateIntegratedBrierScore(testX, testWeeks, testEvents, times));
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
        SurvivalModelBase<T> model = name switch
        {
            "Cox" => new CoxProportionalHazards<T>(new CoxProportionalHazardsOptions { PredictionType = type, PredictionTime = time }),
            "Weibull" => new WeibullAFT<T>(new WeibullAFTOptions { PredictionType = type, PredictionTime = time }),
            "LogNormal" => new LogNormalAFT<T>(new LogNormalAFTOptions { PredictionType = type, PredictionTime = time }),
            "Forest" => new RandomSurvivalForest<T>(new RandomSurvivalForestOptions
            {
                NumTrees = 20, Seed = 3, PredictionType = type, PredictionTime = time
            }),
            "KaplanMeier" => new KaplanMeierEstimator<T>(new KaplanMeierEstimatorOptions { PredictionType = type, PredictionTime = time }),
            "NelsonAalen" => new NelsonAalenEstimator<T>(new NelsonAalenEstimatorOptions { PredictionType = type, PredictionTime = time }),
            _ => throw new ArgumentOutOfRangeException(nameof(name))
        };
        model.FitSurvival(x, times, events);
        return model;
    }
}

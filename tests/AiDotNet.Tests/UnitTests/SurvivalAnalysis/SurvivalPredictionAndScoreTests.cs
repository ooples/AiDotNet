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
    // scored on the other 132; every third row is censored early, so that events and censorings share times. At week 30 the
    // curves are read as steps: predict_survival_function(times) of lifelines draws a line from week 28 to 31.
    [Theory]
    [InlineData("KaplanMeier", false, 0.11205076661599096)]
    [InlineData("KaplanMeier", true, 0.1202270964281467)]
    [InlineData("Cox", false, 0.11118897832989673)]
    [InlineData("Cox", true, 0.1188521206027009)]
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

    // scikit-survival 0.28.0, concordance_index_ipcw and the mean of cumulative_dynamic_auc, with the partial hazards of
    // lifelines 0.30.3 on the same rows.
    [Theory]
    [InlineData(null, 0.5633805296299544)]
    [InlineData(40.0, 0.5552352953264514)]
    [InlineData(30.0, 0.5599666034836533)]
    public void UnoConcordanceIndex_MatchesScikitSurvival(double? truncationTime, double expected)
    {
        var (x, weeks, events) = CensoredRossi<double>(0, 300);
        var (testX, testWeeks, testEvents) = CensoredRossi<double>(300, 432);
        var model = Fit("Cox", new SurvivalModelOptions(), x, weeks, events);

        Assert.Equal(expected, model.CalculateUnoConcordanceIndex(testX, testWeeks, testEvents, truncationTime), 8);
    }

    [Theory]
    [InlineData(new double[0], 0.5815860814598534)]
    [InlineData(new[] { 10.0, 20.0, 30.0, 45.0 }, 0.5816870498035339)]
    [InlineData(new[] { 30.0 }, 0.5732194266058928)]
    public void TimeDependentAuc_MatchesScikitSurvival(double[] chosen, double expected)
    {
        var (x, weeks, events) = CensoredRossi<double>(0, 300);
        var (testX, testWeeks, testEvents) = CensoredRossi<double>(300, 432);
        var model = Fit("Cox", new SurvivalModelOptions(), x, weeks, events);
        var times = chosen.Length == 0 ? null : new Vector<double>(chosen);

        Assert.Equal(expected, model.CalculateTimeDependentAUC(testX, testWeeks, testEvents, times), 8);
        if (times is null) return;

        // The setting does the same as the argument.
        var configured = new CoxProportionalHazards<double>(new CoxProportionalHazardsOptions { ScoringTimes = chosen });
        configured.FitSurvival(x, weeks, events);
        Assert.Equal(expected, configured.CalculateTimeDependentAUC(testX, testWeeks, testEvents), 8);
    }

    [Fact]
    public void UnoConcordanceIndex_CutsOffAtTheLastTrainingTime_AndRefusesALaterChoice()
    {
        var x = new Matrix<double>(6, 1);
        for (int i = 0; i < 6; i++) x[i, 0] = i % 3;
        var model = new CoxProportionalHazards<double>();
        model.FitSurvival(x, new Vector<double>(new[] { 1.0, 2, 3, 4, 5, 6 }), new Vector<int>(new[] { 1, 1, 0, 1, 0, 1 }));

        var times = new Vector<double>(new[] { 2.0, 1, 4, 9, 8, 7 });
        var events = new Vector<int>(new[] { 1, 1, 1, 0, 1, 1 });
        Assert.Equal(model.CalculateUnoConcordanceIndex(x, times, events, 6.0), model.CalculateUnoConcordanceIndex(x, times, events));
        Assert.Throws<ArgumentException>(() => model.CalculateUnoConcordanceIndex(x, times, events, 7.5));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.CalculateUnoConcordanceIndex(x, times, events, 0.0));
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
    public void ShareAndScoringSettingsOutOfRange_AreRefused()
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
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new KaplanMeierEstimator<double>(new KaplanMeierEstimatorOptions { ScoringTruncationTime = -1.0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new KaplanMeierEstimator<double>(new KaplanMeierEstimatorOptions { ScoringTimes = new[] { 1.0, double.NaN } }));
        Assert.Throws<ArgumentException>(() =>
            new KaplanMeierEstimator<double>(new KaplanMeierEstimatorOptions { ScoringTimes = Array.Empty<double>() }));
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

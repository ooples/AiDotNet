using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.SurvivalAnalysis;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SurvivalAnalysis;

/// <summary>
/// The scores on the Rossi recidivism data against numbers computed with scikit-survival 0.28.0, and the public methods
/// of the models. The data has events and censorings at the same times, and those numbers weight such events by 1/G(u).
/// </summary>
public class SurvivalScoreReferenceTests
{
    private const int TrainingRows = 300;

    private static readonly double[] ListA = { 10, 20, 30, 45 };

    private static readonly double[] ListB =
    {
        2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 24, 25, 26, 27, 28, 31, 32, 33, 37, 38, 40, 43,
        45, 46, 47, 48, 49, 50
    };

    private static readonly SurvivalModelOptions AtCensoring = new()
    {
        CensoringWeightTies = CensoringWeightTies.AtCensoring
    };

    private static (Matrix<T> X, Vector<T> Times, Vector<int> Events) Rows<T>(int from, int count)
    {
        var (covariates, weeks, arrests) = RossiRecidivismData.Load();
        var x = new Matrix<T>(count, covariates.Columns);
        var times = new Vector<T>(count);
        var events = new Vector<int>(count);
        for (int r = 0; r < count; r++)
        {
            int i = from + r;
            int limit = 10 + i % 30;
            bool cut = i % 3 == 0 && weeks[i] > limit;
            times[r] = (T)Convert.ChangeType(cut ? limit : weeks[i], typeof(T));
            events[r] = cut ? 0 : arrests[i];
            for (int j = 0; j < covariates.Columns; j++)
            {
                x[r, j] = (T)Convert.ChangeType(covariates[i, j], typeof(T));
            }
        }

        return (x, times, events);
    }

    private static (Matrix<T> X, Vector<T> Times, Vector<int> Events) Scored<T>() => Rows<T>(TrainingRows, 432 - TrainingRows);

    private static TModel Train<T, TModel>(TModel model) where TModel : SurvivalModelBase<T>
    {
        var (x, times, events) = Rows<T>(0, TrainingRows);
        model.FitSurvival(x, times, events);
        return model;
    }

    private static SurvivalScoring Scoring()
    {
        var (_, trainTimes, trainEvents) = Rows<double>(0, TrainingRows);
        var (_, times, events) = Scored<double>();
        return new SurvivalScoring(times.ToArray(), events.ToArray(),
            CensoringDistribution.Estimate(trainTimes.ToArray(), trainEvents.ToArray()), CensoringWeightTies.AtCensoring);
    }

    [Fact]
    public void CoxPredictions_MatchTheReferenceScores()
    {
        var (risk, survival) = RossiCoxPredictions.Load();
        var scoring = Scoring();

        double[] brier = scoring.BrierScores(survival, ListA);
        Assert.Equal(0.030166727888244513, brier[0], 12);
        Assert.Equal(0.0767747765620492, brier[1], 12);
        Assert.Equal(0.12114840363070552, brier[2], 12);
        Assert.Equal(0.2302517027531997, brier[3], 12);
        Assert.Equal(0.1188521206027009, scoring.IntegratedBrierScore(survival, ListA), 12);

        Assert.Equal(0.5633805296299544, scoring.ConcordanceIndex(risk, null), 12);
        Assert.Equal(0.5552352953264514, scoring.ConcordanceIndex(risk, 40), 12);
        Assert.Equal(0.5599666034836533, scoring.ConcordanceIndex(risk, 30), 12);

        Assert.Equal(0.5833333333333334, scoring.AreaUnderCurve(risk, 10), 12);
        Assert.Equal(0.5815986054043923, scoring.AreaUnderCurve(risk, 20), 12);
        Assert.Equal(0.5732194266058928, scoring.AreaUnderCurve(risk, 30), 12);
        Assert.Equal(0.5843130496318427, scoring.AreaUnderCurve(risk, 45), 12);
        Assert.Equal(0.5816870498035339, scoring.MeanAreaUnderCurve(risk, ListA), 12);
        Assert.Equal(0.5815860814598534, scoring.MeanAreaUnderCurve(risk, ListB), 12);
    }

    [Fact]
    public void KaplanMeierModel_MatchesTheReferenceScores()
    {
        var model = Train<double, KaplanMeierEstimator<double>>(new KaplanMeierEstimator<double>());
        var (x, times, events) = Scored<double>();
        double Score(params double[] at) => model.IntegratedBrierScore(x, times, events, new Vector<double>(at), AtCensoring);

        Assert.Equal(0.029414594456469448, Score(10), 12);
        Assert.Equal(0.08069436267381468, Score(20), 12);
        Assert.Equal(0.1234496287803702, Score(30), 12);
        Assert.Equal(0.22810818882800177, Score(45), 12);
        Assert.Equal(0.1202270964281467, Score(ListA), 12);
        Assert.Equal(0.11205076661599096, Score(ListB), 12);

        var configured = new SurvivalModelOptions(AtCensoring) { ScoringTimes = new double[] { 45, 10, 30, 20, 10 } };
        Assert.Equal(0.1202270964281467, model.IntegratedBrierScore(x, times, events, null, configured), 12);
    }

    [Fact]
    public void CoxModel_ScoresLikeTheReference()
    {
        var model = Train<double, CoxProportionalHazards<double>>(new CoxProportionalHazards<double>());
        var (x, times, events) = Scored<double>();

        Assert.Equal(0.5633805296299544, model.UnoConcordanceIndex(x, times, events, null, AtCensoring), 6);
        Assert.Equal(0.5816870498035339,
            model.TimeDependentAUC(x, times, events, new Vector<double>(ListA), AtCensoring), 6);
        Assert.Equal(0.1188521206027009,
            model.IntegratedBrierScore(x, times, events, new Vector<double>(ListA), AtCensoring), 4);

        var limited = new SurvivalModelOptions(AtCensoring) { ScoringTruncationTime = 40 };
        Assert.Equal(0.5552352953264514, model.UnoConcordanceIndex(x, times, events, null, limited), 6);
        Assert.Equal(0.5599666034836533, model.UnoConcordanceIndex(x, times, events, 30, limited), 6);
    }

    [Fact]
    public void PublicMethods_UseTheDefaultSettings()
    {
        var model = Train<double, CoxProportionalHazards<double>>(new CoxProportionalHazards<double>());
        var (x, times, events) = Scored<double>();
        var defaults = new SurvivalModelOptions();
        double[] eventTimes = times.ToArray().Where((t, i) => events[i] != 0 && t < 52).Distinct().ToArray();

        Assert.Equal(model.IntegratedBrierScore(x, times, events, new Vector<double>(eventTimes), defaults),
            model.CalculateIntegratedBrierScore(x, times, events), 14);
        Assert.Equal(model.TimeDependentAUC(x, times, events, new Vector<double>(eventTimes), defaults),
            model.CalculateTimeDependentAUC(x, times, events), 14);
        Assert.Equal(model.UnoConcordanceIndex(x, times, events, null, defaults),
            model.CalculateUnoConcordanceIndex(x, times, events), 14);
        Assert.NotEqual(model.UnoConcordanceIndex(x, times, events, null, AtCensoring),
            model.CalculateUnoConcordanceIndex(x, times, events));
    }

    [Fact]
    public void UnoIndex_WithoutCensoring_IsHarrellsIndex()
    {
        var (x, times, _) = Rows<double>(0, TrainingRows);
        var everyone = new Vector<int>(Enumerable.Repeat(1, TrainingRows).ToArray());
        var model = new CoxProportionalHazards<double>();
        model.FitSurvival(x, times, everyone);

        Assert.Equal(model.CalculateConcordanceIndex(x, times, everyone),
            model.CalculateUnoConcordanceIndex(x, times, everyone), 12);
    }

    [Fact]
    public void FloatModel_ScoresLikeTheDoubleModel()
    {
        var model = Train<float, KaplanMeierEstimator<float>>(new KaplanMeierEstimator<float>());
        var (x, times, events) = Scored<float>();

        Assert.Equal(0.1202270964281467, model.IntegratedBrierScore(
            x, times, events, new Vector<float>(new float[] { 10, 20, 30, 45 }), AtCensoring), 6);
        Assert.Equal(0.5f, model.CalculateUnoConcordanceIndex(x, times, events), 6);
        Assert.Equal(0.5f, model.CalculateTimeDependentAUC(x, times, events), 6);
    }

    [Fact]
    public void ClonedAndLoadedModels_KeepTheCensoringOfTheirTrainingData()
    {
        var model = Train<double, CoxProportionalHazards<double>>(new CoxProportionalHazards<double>());
        var (x, times, events) = Scored<double>();
        double expected = model.CalculateUnoConcordanceIndex(x, times, events);
        double brier = model.CalculateIntegratedBrierScore(x, times, events);

        var clone = Assert.IsType<CoxProportionalHazards<double>>(model.Clone());
        var loaded = new CoxProportionalHazards<double>();
        loaded.Deserialize(model.Serialize());

        foreach (var copy in new[] { clone, loaded })
        {
            Assert.Equal(expected, copy.CalculateUnoConcordanceIndex(x, times, events), 12);
            Assert.Equal(brier, copy.CalculateIntegratedBrierScore(x, times, events), 12);
        }
    }

    [Fact]
    public void WrongInput_IsRejected()
    {
        var (x, times, events) = Scored<double>();
        Assert.Throws<InvalidOperationException>(
            () => new CoxProportionalHazards<double>().CalculateUnoConcordanceIndex(x, times, events));

        var model = Train<double, CoxProportionalHazards<double>>(new CoxProportionalHazards<double>());
        Assert.Throws<ArgumentException>(
            () => model.CalculateUnoConcordanceIndex(x, new Vector<double>(3), events));
        Assert.Throws<ArgumentException>(
            () => model.CalculateIntegratedBrierScore(x, times, new Vector<int>(3)));
        Assert.Throws<ArgumentOutOfRangeException>(
            () => model.CalculateIntegratedBrierScore(x, times, events, new Vector<double>(new[] { 52.0 })));
        Assert.Throws<ArgumentOutOfRangeException>(
            () => model.CalculateTimeDependentAUC(x, times, events, new Vector<double>(new[] { 60.0 })));
        Assert.Throws<ArgumentException>(
            () => model.CalculateTimeDependentAUC(x, times, events, new Vector<double>(0)));
        Assert.Throws<ArgumentOutOfRangeException>(
            () => model.CalculateUnoConcordanceIndex(x, times, events, -1));
    }
}

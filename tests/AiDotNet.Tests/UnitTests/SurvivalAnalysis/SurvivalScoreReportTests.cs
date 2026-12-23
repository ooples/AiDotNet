using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Models;
using AiDotNet.Models.Results;
using AiDotNet.Statistics;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.SurvivalAnalysis;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SurvivalAnalysis;

/// <summary>
/// The builder, cross-validation and searches score survival models by survival scores. R² and squared error, which became
/// minus infinity and infinity when a median was never reached, do not apply to them.
/// </summary>
public class SurvivalScoreReportTests
{
    private static readonly MetricType[] SurvivalMetrics =
    {
        MetricType.ConcordanceIndex, MetricType.IntegratedBrierScore, MetricType.UnoConcordanceIndex, MetricType.TimeDependentAUC
    };

    private static (Matrix<double> X, Vector<double> Weeks, Vector<int> Events) Rossi()
    {
        var (x, weeks, arrests) = RossiRecidivismData.Load();
        double[] times = weeks.ToArray();
        int[] events = arrests.ToArray();

        // Some rows leave the study early, so that the censoring weights matter.
        for (int i = 0; i < times.Length; i += 3)
        {
            double limit = 10 + (i % 30);
            if (times[i] <= limit) continue;
            times[i] = limit;
            events[i] = 0;
        }

        return (x, new Vector<double>(times), new Vector<int>(events));
    }

    private static Matrix<double> WithEvents(Matrix<double> x, Vector<int> events)
    {
        var joined = new Matrix<double>(x.Rows, x.Columns + 1);
        for (int i = 0; i < x.Rows; i++)
        {
            joined[i, 0] = events[i];
            for (int j = 0; j < x.Columns; j++) joined[i, j + 1] = x[i, j];
        }

        return joined;
    }

    private static void AssertOrdinaryScoresDoNotApply(ErrorStats<double> errors, PredictionStats<double> predictions)
    {
        Assert.False(errors.IsApplicable);
        Assert.False(predictions.IsApplicable);
        Assert.True(double.IsNaN(errors.MSE));
        Assert.True(double.IsNaN(errors.RMSE));
        Assert.True(double.IsNaN(predictions.R2));
        Assert.True(double.IsNaN(predictions.PredictionInterval.Lower));
        Assert.False(errors.HasMetric(MetricType.MSE));
        Assert.False(predictions.HasMetric(MetricType.R2));
        Assert.Throws<ArgumentException>(() => errors.GetMetric(MetricType.MSE));
        Assert.Throws<ArgumentException>(() => predictions.GetMetric(MetricType.R2));
    }

    [Theory]
    [InlineData("Cox")]
    [InlineData("Forest")]
    public void TheBuilderReportsSurvivalScores(string name)
    {
        var (x, weeks, events) = Rossi();
        SurvivalModelBase<double> model = name == "Cox"
            ? new CoxProportionalHazards<double>()
            : new RandomSurvivalForest<double>(new() { NumTrees = 10, Seed = 1 });
        var training = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(model).Build(x, weeks, events).Evaluation.TrainingSet;

        AssertOrdinaryScoresDoNotApply(training.ErrorStats, training.PredictionStats);
        var scores = training.SurvivalStats;
        Assert.NotNull(scores);
        Assert.Equal(model.CalculateConcordanceIndex(x, weeks, events), Assert.IsType<double>(scores.ConcordanceIndex), 12);
        Assert.Equal(model.CalculateIntegratedBrierScore(x, weeks, events), Assert.IsType<double>(scores.IntegratedBrierScore), 12);
        Assert.Equal(model.CalculateUnoConcordanceIndex(x, weeks, events), Assert.IsType<double>(scores.UnoConcordanceIndex), 12);
        Assert.Equal(model.CalculateTimeDependentAUC(x, weeks, events), Assert.IsType<double>(scores.TimeDependentAUC), 12);
    }

    [Fact]
    public void HeldOutRowsAreScoredByTheirEventColumn()
    {
        var (x, weeks, events) = Rossi();
        var test = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new CoxProportionalHazards<double>()).Build(WithEvents(x, events), weeks).Evaluation.TestSet;

        AssertOrdinaryScoresDoNotApply(test.ErrorStats, test.PredictionStats);
        Assert.NotNull(test.SurvivalStats);
        Assert.InRange(Assert.IsType<double>(test.SurvivalStats.ConcordanceIndex), 0.0, 1.0);
        Assert.InRange(Assert.IsType<double>(test.SurvivalStats.IntegratedBrierScore), 0.0, 0.5);
    }

    [Fact]
    public void OtherModelsKeepTheirScores()
    {
        Assert.True(ErrorStats<double>.Empty().IsApplicable);
        Assert.True(PredictionStats<double>.Empty().IsApplicable);
        Assert.Null(new DataSetStats<double, Matrix<double>, Vector<double>>().SurvivalStats);
    }

    [Fact]
    public void RowsWithUnknownEventsHaveNoScore()
    {
        var (x, weeks, events) = Rossi();
        var model = new CoxProportionalHazards<double>();
        model.Train(WithEvents(x, events), weeks);
        var unknown = model.Score(x, weeks);
        Assert.Null(unknown.ConcordanceIndex);
        Assert.Contains("which of these rows had the event",
            Assert.Throws<InvalidOperationException>(() => unknown.Require(MetricType.ConcordanceIndex)).Message);
        Assert.Equal(model.CalculateConcordanceIndex(x, weeks, events), model.Score(WithEvents(x, events), weeks).ConcordanceIndex);
        Assert.Null(new CoxProportionalHazards<double>().Score(x, weeks).ConcordanceIndex);
    }

    private static DataSetStats<double, Matrix<double>, Vector<double>> CoxScores()
    {
        var (x, weeks, events) = Rossi();
        var model = new CoxProportionalHazards<double>();
        var joined = WithEvents(x, events);
        model.Train(joined, weeks);
        var scores = SurvivalStats.TryScore<double, Matrix<double>, Vector<double>>(model, joined, weeks, model.Predict(x));
        Assert.NotNull(scores);
        return scores;
    }

    [Fact]
    public void TheChosenCalculatorDecides_AndTheDefaultIsTheConcordanceIndex()
    {
        var scores = CoxScores();
        double index = scores.SurvivalStats?.ConcordanceIndex ?? double.NaN;
        FitnessCalculatorBase<double, Matrix<double>, Vector<double>>[] calculators =
        {
            new ConcordanceIndexFitnessCalculator<double, Matrix<double>, Vector<double>>(),
            new IntegratedBrierScoreFitnessCalculator<double, Matrix<double>, Vector<double>>(),
            new UnoConcordanceIndexFitnessCalculator<double, Matrix<double>, Vector<double>>(),
            new TimeDependentAUCFitnessCalculator<double, Matrix<double>, Vector<double>>(),
        };
        for (int i = 0; i < calculators.Length; i++)
        {
            Assert.Equal(scores.SurvivalStats?.Get(SurvivalMetrics[i]), calculators[i].CalculateFitnessScore(scores));
            Assert.Equal(SurvivalMetrics[i] != MetricType.IntegratedBrierScore, calculators[i].IsHigherScoreBetter);
            Assert.Throws<InvalidOperationException>(() =>
                calculators[i].CalculateFitnessScore(new DataSetStats<double, Matrix<double>, Vector<double>>()));
        }

        Assert.Equal(index, new AiDotNet.Models.Options.OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>()
            .FitnessCalculator.CalculateFitnessScore(scores));
        Assert.Equal(1 - index, new MeanSquaredErrorFitnessCalculator<double, Matrix<double>, Vector<double>> { IsDefault = true }
            .CalculateFitnessScore(scores), 12);
    }

    [Fact]
    public void AChosenCalculatorThatDoesNotApply_IsRefused()
    {
        var scores = CoxScores();
        foreach (var calculator in new FitnessCalculatorBase<double, Matrix<double>, Vector<double>>[]
        {
            new RSquaredFitnessCalculator<double, Matrix<double>, Vector<double>>(),
            new MeanSquaredErrorFitnessCalculator<double, Matrix<double>, Vector<double>>(),
        })
        {
            string message = Assert.Throws<InvalidOperationException>(() => calculator.CalculateFitnessScore(scores)).Message;
            Assert.Contains("ConcordanceIndexFitnessCalculator", message);
            Assert.Contains("IntegratedBrierScoreFitnessCalculator", message);
        }
    }

    [Fact]
    public void CrossValidationSummarizesTheScoresOfTheFolds()
    {
        var (_, weeks, _) = Rossi();
        var scores = CoxScores().SurvivalStats;
        var folds = new List<FoldResult<double, Matrix<double>, Vector<double>>>();
        for (int i = 0; i < 2; i++)
        {
            folds.Add(new FoldResult<double, Matrix<double>, Vector<double>>(
                i, weeks, weeks, weeks, weeks, model: new CoxProportionalHazards<double>()) { SurvivalStats = scores });
        }

        AssertOrdinaryScoresDoNotApply(folds[0].ValidationErrors, folds[0].ValidationPredictionStats);
        var result = new CrossValidationResult<double, Matrix<double>, Vector<double>>(folds, TimeSpan.Zero);
        Assert.NotNull(result.ConcordanceIndexStats);
        Assert.NotNull(result.IntegratedBrierScoreStats);
        Assert.NotNull(result.UnoConcordanceIndexStats);
        Assert.NotNull(result.TimeDependentAUCStats);
        Assert.Equal(scores?.ConcordanceIndex ?? double.NaN, result.ConcordanceIndexStats.Mean, 12);
        Assert.Equal(scores?.IntegratedBrierScore ?? double.NaN, result.GetMetricStats(MetricType.IntegratedBrierScore).Mean, 12);
        Assert.Throws<ArgumentException>(() => result.GetMetricStats(MetricType.R2));
        string report = result.GenerateReport();
        Assert.Contains("Concordance index", report);
        Assert.DoesNotContain("RMSE", report);
    }
}

using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.CrossValidators;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Serialization;
using AiDotNet.Statistics;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.SurvivalAnalysis;
using Newtonsoft.Json;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SurvivalAnalysis;

/// <summary>
/// The builder, cross-validation and searches score survival models by survival scores. R² and squared error, which became
/// minus infinity and infinity when a median was never reached, do not apply to them.
/// </summary>
public class SurvivalScoreReportTests
{
    [Fact]
    public void DeferredConcordance_RunsOnceAndRoundTripsAsAValue()
    {
        int calls = 0;
        var score = new SurvivalStats(() => { calls++; return 0.75; }, defer: true);
        Assert.Equal(0, calls);
        string json = Newtonsoft.Json.JsonConvert.SerializeObject(score);
        var restored = Newtonsoft.Json.JsonConvert.DeserializeObject<SurvivalStats>(json);
        Assert.NotNull(restored);
        Assert.Equal(0.75, restored.ConcordanceIndex);
        Assert.Equal(restored.ConcordanceIndex, score.ConcordanceIndex);
        Assert.Equal(1, calls);
    }

    [Fact]
    public void SuppliedEvents_BelongToOneTrainingCohortAndDoNotSurviveRefitting()
    {
        var model = new KaplanMeierEstimator<double>();
        var x = new Matrix<double>(new double[,] { { 1 }, { 2 }, { 3 } });
        var times = new Vector<double>(new[] { 1.0, 2.0, 3.0 });
        var events = new Vector<int>(new[] { 1, 1, 0 });
        model.SupplyEvents(events);
        model.Train(x, times);
        var stats = SurvivalStats.TryScore<double, Matrix<double>, Vector<double>>(model, x, times,
            new Vector<double>(new[] { 1.0, 2.0, 3.0 }), deferConcordance: true);
        Assert.NotNull(stats);
        Assert.Equal(2.0, stats.PredictedBasicStats.Mean);
        var other = new Matrix<double>(new double[,] { { 3 }, { 2 }, { 1 } });
        Assert.Null(model.Score(other, times).ConcordanceIndex);
        model.FitSurvival(x, times, new Vector<int>(3));
        Assert.Null(model.Score(x, times).ConcordanceIndex);
        Assert.Equal(0.5, stats.SurvivalStats?.ConcordanceIndex);
    }

    private static (Matrix<double> X, Vector<double> Weeks, Vector<int> Events) Rossi()
    {
        var (x, weeks, arrests) = RossiRecidivismData.Load();
        double[] times = weeks.ToArray();
        int[] events = arrests.ToArray();

        // Some rows leave the study early, so that the censoring matters.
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

    [Fact]
    public void SavedDatasetDiagnosticsRestoreTheScoreOrItsUnavailableReason()
    {
        var settings = new JsonSerializerSettings
        {
            ContractResolver = new AiModelResultContractResolver(),
            Converters = JsonConverterRegistry.GetAllConverters(),
            TypeNameHandling = TypeNameHandling.Auto,
            SerializationBinder = new SafeSerializationBinder()
        };
        var optimization = new OptimizationResult<double, Matrix<double>, Vector<double>>();
        optimization.TrainingResult.SurvivalStats = new SurvivalStats(() => 0.75);
        optimization.TestResult.SurvivalStats = new SurvivalStats("No comparable pairs.");

        SurvivalStats Restore(OptimizationResult<double, Matrix<double>, Vector<double>>.DatasetResult rows)
        {
            var json = JsonConvert.SerializeObject(rows, settings);
            var restored = JsonConvert.DeserializeObject<OptimizationResult<double, Matrix<double>, Vector<double>>.DatasetResult>(json, settings);
            Assert.NotNull(restored);
            return Assert.IsType<SurvivalStats>(restored.SurvivalStats);
        }

        Assert.Equal(0.75, Restore(optimization.TrainingResult).Require(MetricType.ConcordanceIndex));
        var unavailable = Restore(optimization.TestResult);
        Assert.Null(unavailable.ConcordanceIndex);
        Assert.Contains("No comparable pairs.", Assert.Throws<InvalidOperationException>(
            () => unavailable.Require(MetricType.ConcordanceIndex)).Message);

        var reduced = optimization.WithoutTrainingData(keepForecastFeatures: false, keepForecastTarget: false);
        Assert.Equal(0.75, Restore(reduced.TrainingResult).Require(MetricType.ConcordanceIndex));
        var reducedUnavailable = Restore(reduced.TestResult);
        Assert.Null(reducedUnavailable.ConcordanceIndex);
        Assert.Contains("No comparable pairs.", Assert.Throws<InvalidOperationException>(
            () => reducedUnavailable.Require(MetricType.ConcordanceIndex)).Message);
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
    public void SuppliedEvents_BelongOnlyToTheOriginalRowsAndFit()
    {
        var model = new KaplanMeierEstimator<double>();
        var rows = new Matrix<double>(new double[,] { { 1 }, { 3 }, { 2 } });
        var times = new Vector<double>(new double[] { 1, 2, 3 });
        var events = new Vector<int>(new[] { 1, 0, 0 });
        model.SupplyEvents(events);
        model.Train(rows, times);
        var fittedCurve = model.GetParameters().ToArray();
        var saved = model.Serialize();
        var original = new Matrix<double>(new double[,] { { 1 }, { 3 }, { 2 } });
        Assert.Equal(0.5, model.Score(original, times).ConcordanceIndex);
        rows[0, 0] = 9;
        events[0] = 0;
        Assert.Null(model.Score(rows, times).ConcordanceIndex);
        Assert.Equal(0.5, model.Score(original, times).ConcordanceIndex);

        model.FitSurvival(original, times, events);
        Assert.Null(model.Score(original, times).ConcordanceIndex);
        model.SupplyEvents(new Vector<int>(new[] { 1, 1, 1 }));
        model.Train(original, times);
        model.Deserialize(saved);
        Assert.Equal(fittedCurve, model.GetParameters().ToArray());
        Assert.Null(model.Score(original, times).ConcordanceIndex);
    }

    [Fact]
    public void DeferredScores_RunOnceAndPreserveTheCandidate()
    {
        int calls = 0;
        var lazy = new SurvivalStats(() => { calls++; return 0.75; }, defer: true);
        Assert.Equal(0, calls);
        Assert.Equal(0.75, lazy.ConcordanceIndex);
        Assert.Equal(0.25, lazy.Loss);
        Assert.Equal(1, calls);

        var (x, weeks, events) = Rossi();
        var joined = WithEvents(x, events);
        var model = new CoxProportionalHazards<double>();
        model.Train(joined, weeks);
        var expected = model.Score(joined, weeks).ConcordanceIndex;
        Assert.NotNull(expected);
        var scores = SurvivalStats.TryScore<double, Matrix<double>, Vector<double>>(
            model, joined, weeks, model.Predict(joined), deferConcordance: true);
        Assert.NotNull(scores?.SurvivalStats);
        for (int i = 0; i < weeks.Length; i++)
        {
            weeks[i] = 1.0;
            joined[i, 0] = 0.0;
        }
        model.Train(joined, weeks);
        Assert.Equal(expected, scores!.SurvivalStats!.ConcordanceIndex);
    }

    [Fact]
    public void SurvivalStats_DescribePredictedValuesWithoutReportingRegressionErrors()
    {
        var x = new Matrix<double>(3, 1);
        var times = new Vector<double>(new double[] { 2, 4, 6 });
        var model = new KaplanMeierEstimator<double>();
        model.FitSurvival(x, times, new Vector<int>(new[] { 1, 1, 1 }));
        var scores = SurvivalStats.TryScore<double, Matrix<double>, Vector<double>>(
            model, x, times, new Vector<double>(new double[] { 1, 2, 3 }));
        Assert.NotNull(scores);
        Assert.Equal(4.0, scores.ActualBasicStats.Mean);
        Assert.Equal(2.0, scores.PredictedBasicStats.Mean);
        AssertOrdinaryScoresDoNotApply(scores.ErrorStats, scores.PredictionStats);
    }

    [Fact]
    public void FoldConcordance_UsesTheSameTransformedCovariateAsPrediction()
    {
        var x = new Matrix<double>(12, 1);
        for (int i = 0; i < x.Rows; i++) x[i, 0] = i + 1;
        var times = new Vector<double>(Enumerable.Range(1, x.Rows).Select(i => (double)i).ToArray());
        var model = new DirectFoldCox();
        var optimizer = new AiDotNet.Optimizers.NormalOptimizer<double, Matrix<double>, Vector<double>>(model);
        var validator = new KFoldCrossValidator<double, Matrix<double>, Vector<double>>(new() { NumberOfFolds = 3 });
        var result = CrossValidatorBase<double, Matrix<double>, Vector<double>>.Validate(
            validator, model, x, times, optimizer,
            (rows, target) => new PreparedFold<double, Matrix<double>, Vector<double>>(
                rows.Multiply(-1.0), target, heldOut => heldOut.Multiply(-1.0)), null);
        Assert.Equal(3, result.FoldResults.Count);
        Assert.All(result.FoldResults, fold => Assert.Equal(1.0, fold.SurvivalStats?.ConcordanceIndex));
    }

    // Exercise only the outer folds. No inner optimizer split is needed to fit the Cox coefficients.
    private sealed class DirectFoldCox : CoxProportionalHazards<double>, AiDotNet.Interfaces.IDirectFitModel
    {
        public DirectFoldCox() : base(new() { EventColumn = null, L2Penalty = 0.1 }) { }

        public bool FitsInTrain => true;

        public override AiDotNet.Interfaces.IFullModel<double, Matrix<double>, Vector<double>> DeepCopy()
            => new DirectFoldCox();
    }

    [Fact]
    public void TheChosenCalculatorDecides_AndTheDefaultIsTheConcordanceIndex()
    {
        var scores = CoxScores();
        double index = scores.SurvivalStats?.ConcordanceIndex ?? double.NaN;
        var calculator = new ConcordanceIndexFitnessCalculator<double, Matrix<double>, Vector<double>>();
        Assert.Equal(index, calculator.CalculateFitnessScore(scores));
        Assert.True(calculator.IsHigherScoreBetter);
        Assert.Throws<InvalidOperationException>(() =>
            calculator.CalculateFitnessScore(new DataSetStats<double, Matrix<double>, Vector<double>>()));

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
        Assert.Equal(scores?.ConcordanceIndex ?? double.NaN, result.ConcordanceIndexStats.Mean, 12);
        Assert.Equal(scores?.ConcordanceIndex ?? double.NaN, result.GetMetricStats(MetricType.ConcordanceIndex).Mean, 12);
        Assert.Throws<ArgumentException>(() => result.GetMetricStats(MetricType.R2));
        string report = result.GenerateReport();
        Assert.Contains("Concordance index", report);
        Assert.DoesNotContain("RMSE", report);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EveryFoldIsScoredOnItsHeldOutRows_AndSavedResultsKeepTheScores(bool nested)
    {
        var (x, weeks, events) = Rossi();
        KFoldCrossValidator<double, Matrix<double>, Vector<double>> KFold(int folds) =>
            new(new CrossValidationOptions { NumberOfFolds = folds, ShuffleData = false });
        ICrossValidator<double, Matrix<double>, Vector<double>> validator = nested
            ? new NestedCrossValidator<double, Matrix<double>, Vector<double>>(KFold(3), KFold(2),
                inner => inner.FoldResults[0].Model ?? throw new InvalidOperationException("The fold reports no model."))
            : KFold(3);
        var built = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new CoxProportionalHazards<double>())
            .ConfigureCrossValidation(validator)
            .Build(WithEvents(x, events), weeks);
        double[] folds = Indexes(built);
        Assert.Equal(3, folds.Length);
        Assert.All(folds, index => Assert.InRange(index, 0.0, 1.0));

        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(built.Serialize());
        Assert.Equal(folds, Indexes(loaded));
        var before = built.Evaluation.TrainingSet;
        var after = loaded.Evaluation.TrainingSet;
        Assert.NotNull(before.SurvivalStats?.ConcordanceIndex);
        Assert.Equal(before.SurvivalStats.ConcordanceIndex, after.SurvivalStats?.ConcordanceIndex);
        AssertOrdinaryScoresDoNotApply(after.ErrorStats, after.PredictionStats);

        static double[] Indexes(AiModelResult<double, Matrix<double>, Vector<double>> result) =>
            (result.CrossValidationResult ?? throw new InvalidOperationException("No folds.")).FoldResults
                .Select(fold => fold.SurvivalStats?.ConcordanceIndex ?? double.NaN).ToArray();
    }

    [Fact]
    public void AMissingScoreKeepsItsReasonWhenSaved()
    {
        var loaded = JsonConvert.DeserializeObject<SurvivalStats>(JsonConvert.SerializeObject(new SurvivalStats("No events are known.")));
        Assert.NotNull(loaded);
        Assert.Null(loaded.ConcordanceIndex);
        Assert.Contains("No events are known.",
            Assert.Throws<InvalidOperationException>(() => loaded.Require(MetricType.ConcordanceIndex)).Message);
    }
}

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.AutoML;
using AiDotNet.CausalInference;
using AiDotNet.CrossValidators;
using AiDotNet.Enums;
using AiDotNet.Evaluation.Metrics.Regression;
using AiDotNet.ExperimentTracking;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Regression;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TrainingMonitoring;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.CausalInference;

/// <summary>
/// Covers <c>AiModelBuilder.Build(covariates, treatment, outcome)</c>, the three-argument overload that
/// keeps treatment assignment out of the covariate matrix.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="CausalModelBase{T}"/> reads column 0 of its design matrix as the treatment indicator,
/// which works but leaves callers assembling that matrix by hand and one mistake away from a covariate
/// being read as treatment. This overload hands the assignment to the model instead, the same way the
/// survival overload beside it hands over its censoring.
/// </para>
/// </remarks>
public class CausalBuildOverloadTests
{
    private const int Subjects = 6;

    private static Matrix<double> Covariates()
    {
        double[,] rows = { { 45, 1 }, { 52, 0 }, { 38, 1 }, { 61, 0 }, { 47, 1 }, { 55, 0 } };
        var m = new Matrix<double>(Subjects, 2);
        for (int i = 0; i < Subjects; i++)
        {
            m[i, 0] = rows[i, 0];
            m[i, 1] = rows[i, 1];
        }

        return m;
    }

    private static Vector<int> Treatment() => new(new[] { 0, 1, 0, 1, 0, 1 });

    private static Vector<double> Outcome() =>
        new(new double[] { 3.1, 7.2, 2.8, 8.0, 3.4, 7.6 });

    private static Vector<double> TreatmentAsDouble()
    {
        var treatment = Treatment();
        var asT = new Vector<double>(treatment.Length);
        for (int i = 0; i < treatment.Length; i++)
        {
            asT[i] = treatment[i];
        }

        return asT;
    }

    /// <summary>
    /// The overload's whole job: reach the same fit as the model's own three-argument entry point, while
    /// the caller passes three named arguments and never sees a design matrix.
    /// </summary>
    [Fact]
    public void ItFitsWhatTheExplicitThreeArgumentCallFits()
    {
        var covariates = Covariates();

        var viaBuilder = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new TLearner<double>())
            .Build(covariates, Treatment(), Outcome());

        var direct = new TLearner<double>();
        direct.Fit(covariates, TreatmentAsDouble(), Outcome());

        var a = viaBuilder.EstimateTreatmentEffect(covariates);
        var b = direct.EstimateTreatmentEffect(covariates);

        Assert.Equal(b.Length, a.Length);
        for (int i = 0; i < b.Length; i++)
        {
            Assert.Equal(b[i], a[i]);
        }
    }

    /// <summary>
    /// The reason the overload hands the assignment over rather than folding it into X: the effect
    /// estimators take the covariates and the treatment separately, so the covariate matrix has to stay
    /// the covariate matrix on the way out as well as in.
    /// </summary>
    [Fact]
    public void TheEffectEstimatorsTakeTheSameCovariatesTrainingDid()
    {
        var covariates = Covariates();

        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new TLearner<double>())
            .Build(covariates, Treatment(), Outcome());

        var effects = result.EstimateTreatmentEffect(covariates);

        Assert.Equal(covariates.Rows, effects.Length);
    }

    /// <summary>
    /// If the assignment were dropped on the way through, who was treated would stop mattering.
    /// </summary>
    [Fact]
    public void TreatmentAssignmentReachesTheModel()
    {
        var covariates = Covariates();
        var flipped = new Vector<int>(new[] { 1, 0, 1, 0, 1, 0 });

        var asGiven = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new TLearner<double>())
            .Build(covariates, Treatment(), Outcome());

        var reversed = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new TLearner<double>())
            .Build(covariates, flipped, Outcome());

        var a = asGiven.EstimateTreatmentEffect(covariates);
        var b = reversed.EstimateTreatmentEffect(covariates);

        bool differs = false;
        for (int i = 0; i < a.Length; i++)
        {
            if (a[i] != b[i])
            {
                differs = true;
                break;
            }
        }

        Assert.True(differs, "Reversing who was treated changed nothing, so the assignment is lost.");
    }

    [Fact]
    public void ANonCausalModel_IsRejectedBeforeTraining()
    {
        var ex = Assert.Throws<InvalidOperationException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new SimpleRegression<double>())
                .Build(Covariates(), Treatment(), Outcome()));

        Assert.Contains("causal models", ex.Message, StringComparison.Ordinal);
        Assert.Contains(nameof(SimpleRegression<double>), ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void NoModelConfigured_SaysWhatToConfigure()
    {
        var ex = Assert.Throws<InvalidOperationException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .Build(Covariates(), Treatment(), Outcome()));

        Assert.Contains("TLearner", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void MismatchedLengths_NameAllThreeCounts()
    {
        var shortTreatment = new Vector<int>(new[] { 0, 1 });

        var ex = Assert.Throws<ArgumentException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new TLearner<double>())
                .Build(Covariates(), shortTreatment, Outcome()));

        Assert.Contains("6 rows", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AnAssignmentThatIsNotZeroOrOne_IsRejected()
    {
        var bad = new Vector<int>(new[] { 0, 1, 3, 1, 0, 1 });

        var ex = Assert.Throws<ArgumentException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new TLearner<double>())
                .Build(Covariates(), bad, Outcome()));

        Assert.Contains("found 3 at index 2", ex.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// The survival overload takes the same three shapes in a different order. Which one a call reaches
    /// is decided by where the <c>Vector&lt;int&gt;</c> sits, so this pins that a causal-shaped call goes
    /// to the causal model and is not quietly read as survival data.
    /// </summary>
    [Fact]
    public void ACausalShapedCall_DoesNotReachTheSurvivalOverload()
    {
        var ex = Assert.Throws<InvalidOperationException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new global::AiDotNet.SurvivalAnalysis.KaplanMeierEstimator<double>())
                .Build(Covariates(), Treatment(), Outcome()));

        // Reached the causal overload, which rejected the survival model — rather than the survival
        // overload silently accepting a treatment vector as censoring.
        Assert.Contains("causal models", ex.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("SLearner")]
    [InlineData("TLearner")]
    [InlineData("XLearner")]
    [InlineData("DoublyRobustEstimator")]
    [InlineData("InverseProbabilityWeighting")]
    public void EveryCausalModel_BuildsThroughTheOverload(string model)
    {
        CausalModelBase<double> Build() => model switch
        {
            "SLearner" => new SLearner<double>(),
            "TLearner" => new TLearner<double>(),
            "XLearner" => new XLearner<double>(),
            "DoublyRobustEstimator" => new DoublyRobustEstimator<double>(randomSeed: 42),
            "InverseProbabilityWeighting" => new InverseProbabilityWeighting<double>(randomSeed: 42),
            _ => throw new ArgumentOutOfRangeException(nameof(model))
        };

        var covariates = Covariates();

        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(Build())
            .Build(covariates, Treatment(), Outcome());

        var direct = Build();
        direct.Fit(covariates, TreatmentAsDouble(), Outcome());

        var a = result.EstimateTreatmentEffect(covariates);
        var b = direct.EstimateTreatmentEffect(covariates);

        for (int i = 0; i < b.Length; i++)
        {
            Assert.Equal(b[i], a[i]);
        }
    }

    /// <summary>
    /// Every fold learns from its own rows' treatment. Without it, a model reads the first covariate as the treatment:
    /// silently when that covariate is 0 or 1, as here, and with an error otherwise.
    /// </summary>
    [Theory]
    [InlineData("TLearner", true)]
    [InlineData("TLearner", false)]
    [InlineData("DoublyRobustEstimator", true)]
    [InlineData("InverseProbabilityWeighting", true)]
    public void CrossValidation_TrainsEveryFoldWithItsOwnTreatment(string model, bool firstCovariateIsBinary)
    {
        CausalModelBase<double> Create() => model switch
        {
            "TLearner" => new TLearner<double>(),
            "DoublyRobustEstimator" => new DoublyRobustEstimator<double>(randomSeed: 42),
            _ => new InverseProbabilityWeighting<double>(randomSeed: 42)
        };

        const int rows = 60;
        var random = new Random(3);
        var covariates = new Matrix<double>(rows, 2);
        var treatment = new Vector<int>(rows);
        var outcome = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            covariates[i, 0] = firstCovariateIsBinary ? random.Next(2) : random.NextDouble() * 10;
            covariates[i, 1] = random.NextDouble();
            treatment[i] = random.Next(2);
            outcome[i] = covariates[i, 0] + 5 * treatment[i] + random.NextDouble();
        }

        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(Create())
            .ConfigureCrossValidation(new KFoldCrossValidator<double, Matrix<double>, Vector<double>>(
                new CrossValidationOptions { NumberOfFolds = 3 }))
            .Build(covariates, treatment, outcome);

        var folds = result.CrossValidationResult?.FoldResults;
        Assert.NotNull(folds);
        Assert.Equal(3, folds.Count);
        foreach (var fold in folds)
        {
            var own = fold.TrainingIndices;
            Assert.NotNull(own);
            var ownCovariates = new Matrix<double>(own.Length, 2);
            var ownTreatment = new Vector<double>(own.Length);
            var ownOutcome = new Vector<double>(own.Length);
            for (int i = 0; i < own.Length; i++)
            {
                ownCovariates[i, 0] = covariates[own[i], 0];
                ownCovariates[i, 1] = covariates[own[i], 1];
                ownTreatment[i] = treatment[own[i]];
                ownOutcome[i] = outcome[own[i]];
            }

            var direct = Create();
            direct.Fit(ownCovariates, ownTreatment, ownOutcome);
            Assert.Equal(direct.Predict(covariates).ToArray(), fold.Predict(covariates).ToArray());
        }
    }

    /// <summary>
    /// A causal model predicts effects, not outcomes, so an error against the outcomes means nothing: reading one says so
    /// instead of returning a number.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Scores_DoNotExistAndSayWhy(bool predictsTheChanceOfTreatment)
    {
        CausalModelBase<double> Create() => predictsTheChanceOfTreatment
            ? new InverseProbabilityWeighting<double>(randomSeed: 42)
            : new DoublyRobustEstimator<double>(randomSeed: 42);

        MissingScoreChecks.HasNoScores(
            Create, builder => builder.Build(LargerCovariates(), LargerTreatment(), LargerOutcome()),
            LargerCovariates(), LargerOutcome(), "EstimateATE");
    }

    [Fact]
    public void Scores_StillExistForARegression()
    {
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new MultipleRegression<double>())
            .ConfigureCrossValidation(new KFoldCrossValidator<double, Matrix<double>, Vector<double>>(
                new CrossValidationOptions { NumberOfFolds = 3 }))
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromMatrixVector(LargerCovariates(), LargerOutcome()))
            .BuildAsync().GetAwaiter().GetResult();

        Assert.Null(result.Evaluation.TestSet.NoScoreReason);
        Assert.True(result.Evaluation.TestSet.ErrorStats.RMSE > 0);
        var crossValidation = result.CrossValidationResult;
        Assert.NotNull(crossValidation);
        Assert.Null(crossValidation.NoScoreReason);
        Assert.True(crossValidation.RMSEStats.Mean > 0);

        var set = result.Evaluation.TestSet;
        var json = JObject.Parse(JsonConvert.SerializeObject(new DataSetStats<double, Matrix<double>, Vector<double>>
        {
            ErrorStats = set.ErrorStats
        }));
        Assert.Equal(set.ErrorStats.RMSE, json["ErrorStats"]?["RMSE"]?.Value<double>());
        Assert.Null(json["NoScoreReason"]);

        var loaded = new AiModelBuilder<double, Matrix<double>, Vector<double>>().DeserializeModel(result.Serialize());
        Assert.Equal(set.ErrorStats.RMSE, loaded.Evaluation.TestSet.ErrorStats.RMSE);
        Assert.Equal(set.PredictionStats.R2, loaded.Evaluation.TestSet.PredictionStats.R2);
        Assert.Equal(crossValidation.RMSEStats.Mean, loaded.CrossValidationResult?.RMSEStats.Mean);
    }

    [Theory]
    [InlineData(typeof(TLearner<double>))]
    [InlineData(typeof(CoxProportionalHazards<double>))]
    public void AutoML_RefusesAModelTypeWithoutScores(Type modelType)
    {
        var search = new RandomSearchAutoML<double, Matrix<double>, Vector<double>>();

        var error = Assert.Throws<NotSupportedException>(
            () => search.SetCandidateModels(new List<Type> { typeof(MultipleRegression<double>), modelType }));

        Assert.Contains(modelType.Name.Split('`')[0], error.Message, StringComparison.Ordinal);
        Assert.DoesNotContain("MultipleRegression", error.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// Every fold learns from its own rows' events. Without them, a model reads the first covariate as the event:
    /// silently when that covariate is 0 or 1, and with an error otherwise.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void CrossValidation_TrainsEverySurvivalFoldWithItsOwnEvents(bool firstCovariateIsBinary)
    {
        const int rows = 60;
        var random = new Random(5);
        var features = new Matrix<double>(rows, 2);
        var times = new Vector<double>(rows);
        var events = new Vector<int>(rows);
        for (int i = 0; i < rows; i++)
        {
            features[i, 0] = firstCovariateIsBinary ? random.Next(2) : random.NextDouble() * 10;
            features[i, 1] = random.NextDouble();
            times[i] = 1 + random.NextDouble() * 20;
            events[i] = random.Next(3) == 0 ? 0 : 1;
        }

        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new CoxProportionalHazards<double>())
            .ConfigureCrossValidation(new KFoldCrossValidator<double, Matrix<double>, Vector<double>>(
                new CrossValidationOptions { NumberOfFolds = 3 }))
            .Build(features, times, events);

        var folds = result.CrossValidationResult?.FoldResults;
        Assert.NotNull(folds);
        Assert.Equal(3, folds.Count);
        foreach (var fold in folds)
        {
            var own = fold.TrainingIndices;
            Assert.NotNull(own);
            var ownFeatures = new Matrix<double>(own.Length, 2);
            var ownTimes = new Vector<double>(own.Length);
            var ownEvents = new Vector<int>(own.Length);
            for (int i = 0; i < own.Length; i++)
            {
                ownFeatures[i, 0] = features[own[i], 0];
                ownFeatures[i, 1] = features[own[i], 1];
                ownTimes[i] = times[own[i]];
                ownEvents[i] = events[own[i]];
            }

            var direct = new CoxProportionalHazards<double>();
            direct.FitSurvival(ownFeatures, ownTimes, ownEvents);
            Assert.Equal(direct.Predict(features).ToArray(), fold.Predict(features).ToArray());
        }
    }

    /// <summary>
    /// A survival model predicts a risk or a median time, and a censored time is not when the event happened: reading an
    /// error against the times names the concordance index instead of returning a number.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void SurvivalScores_DoNotExistAndNameTheConcordanceIndex(bool predictsARisk)
    {
        const int rows = 60;
        var random = new Random(7);
        var features = new Matrix<double>(rows, 2);
        var times = new Vector<double>(rows);
        var events = new Vector<int>(rows);
        for (int i = 0; i < rows; i++)
        {
            features[i, 0] = random.NextDouble() * 10;
            features[i, 1] = random.NextDouble();
            times[i] = 1 + random.NextDouble() * 20;
            events[i] = random.Next(3) == 0 ? 0 : 1;
        }

        SurvivalModelBase<double> Create() => predictsARisk
            ? new CoxProportionalHazards<double>()
            : new WeibullAFT<double>();

        MissingScoreChecks.HasNoScores(
            Create, builder => builder.Build(features, times, events), features, times, "CalculateConcordanceIndex");
    }

    private const int LargerRows = 60;

    private static Matrix<double> LargerCovariates()
    {
        var random = new Random(11);
        var x = new Matrix<double>(LargerRows, 2);
        for (int i = 0; i < LargerRows; i++)
        {
            x[i, 0] = random.NextDouble() * 10;
            x[i, 1] = random.NextDouble();
        }

        return x;
    }

    private static Vector<int> LargerTreatment()
    {
        var random = new Random(12);
        return new Vector<int>(Enumerable.Range(0, LargerRows).Select(_ => random.Next(2)).ToArray());
    }

    private static Vector<double> LargerOutcome()
    {
        var random = new Random(13);
        var x = LargerCovariates();
        var treatment = LargerTreatment();
        return new Vector<double>(Enumerable.Range(0, LargerRows)
            .Select(i => x[i, 0] + 5 * treatment[i] + random.NextDouble()).ToArray());
    }
}

/// <summary>What must hold for every model whose predictions cannot be compared with its targets.</summary>
internal static class MissingScoreChecks
{
    /// <param name="create">Makes the untrained model.</param>
    /// <param name="build">Builds with the model's own three inputs.</param>
    /// <param name="advice">What the reason must name as the thing to use instead.</param>
    internal static void HasNoScores(
        Func<IFullModel<double, Matrix<double>, Vector<double>>> create,
        Func<IAiModelBuilder<double, Matrix<double>, Vector<double>>,
            AiModelResult<double, Matrix<double>, Vector<double>>> build,
        Matrix<double> x, Vector<double> y, string advice)
    {
        string folder = Path.Combine(Path.GetTempPath(), "aidotnet-no-scores-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            var tracker = new ExperimentTracker<double>(Path.Combine(folder, "runs"));
            var monitor = new TrainingMonitor<double>();
            var epochs = new List<TrainingProgress<double>>();
            var ends = new EndRecorder();
            var health = new HealthMonitorCallback<double>();
            var result = build(Builder(create())
                .ConfigureCrossValidation(new KFoldCrossValidator<double, Matrix<double>, Vector<double>>(
                    new CrossValidationOptions { NumberOfFolds = 3 }))
                .ConfigureRegressionMetric(new MAEMetric<double>())
                .ConfigureExperimentTracker(tracker)
                .ConfigureTrainingMonitor(monitor)
                .ConfigureTrainingCallback(health)
                .ConfigureTrainingCallback(ends)
                .ConfigureTrainingCallback(progress =>
                {
                    epochs.Add(progress);
                    return true;
                }));

            AssertNoScores(result, advice);

            // On rows given afterwards.
            var fresh = result.GetDataSetStats(x, y);
            AssertThrows(() => fresh.ErrorStats, advice);
            AssertThrows(() => fresh.PredictionStats, advice);
            Assert.Equal(x.Rows, fresh.Predicted.Length);

            // A configured metric is reported as missing.
            Assert.Contains(result.TrainingNotices, notice => notice.IndexOf(advice, StringComparison.Ordinal) >= 0);
            Assert.Empty(result.ConfiguredMetrics);

            // The logs hold the reason and no made-up numbers.
            var epoch = Assert.Single(epochs);
            foreach (var progress in new[] { epoch, Assert.Single(ends.Ends) })
            {
                Assert.DoesNotContain("loss", progress.Metrics.Keys);
                Assert.Contains(advice, progress.NoLossReason ?? string.Empty, StringComparison.Ordinal);

                // Never taken as the best loss, whichever one it is compared with.
                Assert.True(double.IsNaN(progress.Loss));
            }

            Assert.Null(health.AbortReason);
            var run = Assert.Single(tracker.ListExperiments().SelectMany(e => tracker.ListRuns(e.ExperimentId)));
            Assert.Empty(run.GetMetrics());
            Assert.Contains(advice, run.GetParameters()["no_score_reason"].ToString() ?? string.Empty, StringComparison.Ordinal);

            // As JSON, from memory and from both ways to save.
            var json = JObject.Parse(JsonConvert.SerializeObject(new DataSetStats<double, Matrix<double>, Vector<double>>
            {
                NoScoreReason = result.Evaluation.TrainingSet.NoScoreReason
            }));
            Assert.Contains(advice, json["NoScoreReason"]?.Value<string>() ?? string.Empty, StringComparison.Ordinal);

            AssertNoScores(Builder(create()).DeserializeModel(result.Serialize()), advice);
            string file = Path.Combine(folder, "result.aimodel");
            result.SaveModel(file);
            AssertNoScores(AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(file, _ => create()), advice);

            // A search would have to rank by the score.
            var space = new HyperparameterSearchSpace();
            space.AddContinuous("LearningRate", 0.001, 0.1);
            var refused = Assert.Throws<NotSupportedException>(() => build(Builder(create())
                .ConfigureHyperparameterOptimizer(
                    new RandomSearchOptimizer<double, Matrix<double>, Vector<double>>(maximize: false, seed: 1), space, 2)));
            Assert.Contains(advice, refused.Message, StringComparison.Ordinal);
            Assert.Contains(create().GetType().Name.Split('`')[0], refused.Message, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private sealed class EndRecorder : ITrainingCallback<double>
    {
        public List<TrainingProgress<double>> Ends { get; } = new();

        public void OnTrainBegin(TrainingProgress<double> progress)
        {
        }

        public bool OnEpochEnd(TrainingProgress<double> progress) => true;

        public void OnTrainEnd(TrainingProgress<double> progress) => Ends.Add(progress);
    }

    private static IAiModelBuilder<double, Matrix<double>, Vector<double>> Builder(
        IFullModel<double, Matrix<double>, Vector<double>> model)
        => new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureModel(model);

    private static void AssertNoScores(AiModelResult<double, Matrix<double>, Vector<double>> result, string advice)
    {
        foreach (var set in new[] { result.Evaluation.TrainingSet, result.Evaluation.ValidationSet, result.Evaluation.TestSet })
        {
            Assert.Contains(advice, set.NoScoreReason ?? string.Empty, StringComparison.Ordinal);
            AssertThrows(() => set.ErrorStats, advice);
            AssertThrows(() => set.PredictionStats, advice);
        }

        var crossValidation = result.CrossValidationResult;
        Assert.NotNull(crossValidation);
        Assert.Contains(advice, crossValidation.NoScoreReason ?? string.Empty, StringComparison.Ordinal);
        AssertThrows(() => crossValidation.R2Stats, advice);
        AssertThrows(() => crossValidation.RMSEStats, advice);
        AssertThrows(() => crossValidation.MAEStats, advice);
        AssertThrows(() => crossValidation.GetMetricStats(MetricType.RMSE), advice);
        Assert.Contains(advice, crossValidation.GenerateReport(), StringComparison.Ordinal);
        Assert.Equal(3, crossValidation.FoldResults.Count);
        foreach (var fold in crossValidation.FoldResults)
        {
            Assert.Contains(advice, fold.NoScoreReason ?? string.Empty, StringComparison.Ordinal);
            AssertThrows(() => fold.TrainingErrors, advice);
            AssertThrows(() => fold.ValidationErrors, advice);
            AssertThrows(() => fold.ValidationPredictionStats, advice);
        }
    }

    private static void AssertThrows(Func<object> read, string advice)
        => Assert.Contains(advice, Assert.Throws<InvalidOperationException>(() => { read(); }).Message, StringComparison.Ordinal);
}

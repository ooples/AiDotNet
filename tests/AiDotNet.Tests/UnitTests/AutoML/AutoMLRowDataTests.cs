using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.AutoML;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using RowData = AiDotNet.Models.Inputs.TrainingRowData<
    double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>;

namespace AiDotNet.Tests.UnitTests.AutoML;

/// <summary>
/// Sample weights and other row data in an AutoML search and in deep ensembles. Every third row of the data has a wrong
/// target and the weight zero, so a fit that loses the weights, or gives them to other rows, misses the line.
/// </summary>
public class AutoMLRowDataTests
{
    private const int Rows = 90;

    private static (Matrix<double> X, Vector<double> Y, Vector<double> Weights) Data()
    {
        var x = new Matrix<double>(Rows, 1);
        var y = new Vector<double>(Rows);
        var weights = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            bool wrong = i % 3 == 0;
            x[i, 0] = i / 10.0;
            y[i] = wrong ? 500.0 - (40.0 * i) : Line(x[i, 0]);
            weights[i] = wrong ? 0.0 : 1.0 + (i % 4);
        }

        return (x, y, weights);
    }

    private static double Line(double x) => (2.0 * x) + 1.0;

    private static AutoMLOptions<double, Matrix<double>, Vector<double>> Options(
        AutoMLSearchStrategy strategy, CrossValidationOptions? crossValidation, params Type[] candidates) => new()
        {
            SearchStrategy = strategy,
            SearchSpace = new AutoMLSearchSpace { CandidateModels = candidates.ToList() },
            OptimizationMetricOverride = MetricType.RMSE,
            Budget = new AutoMLBudgetOptions { TrialLimitOverride = 3, TimeLimitOverride = TimeSpan.FromMinutes(5) },
            Ensembling = new AutoMLEnsembleOptions { Enabled = false },
            CrossValidation = crossValidation,
        };

    private static void AssertOnTheLine(Matrix<double> x, Vector<double> predictions)
    {
        for (int i = 0; i < x.Rows; i++) Assert.Equal(Line(x[i, 0]), predictions[i], 6);
    }

    [Theory]
    [InlineData(AutoMLSearchStrategy.RandomSearch, false)]
    [InlineData(AutoMLSearchStrategy.RandomSearch, true)]
    [InlineData(AutoMLSearchStrategy.BayesianOptimization, false)]
    [InlineData(AutoMLSearchStrategy.Evolutionary, false)]
    [InlineData(AutoMLSearchStrategy.MultiFidelity, false)]
    [InlineData(AutoMLSearchStrategy.MultiFidelity, true)]
    public async Task Weights_ReachTheChosenModel_AndCandidatesWithoutThemAreSkipped(
        AutoMLSearchStrategy strategy, bool crossValidated)
    {
        var (x, y, weights) = Data();
        var folds = crossValidated ? new CrossValidationOptions { NumberOfFolds = 3 } : null;

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigurePreprocessing(new StandardScaler<double>())
            .ConfigureAutoML(Options(strategy, folds, typeof(MultipleRegression<>), typeof(KNearestNeighborsRegression<>)))
            .BuildAsync(x, y, new RowData { SampleWeights = weights });

        AssertOnTheLine(x, result.Predict(x));
        var trials = result.AutoMLSummary?.Trials ?? throw new InvalidOperationException("The summary is missing.");
        var skipped = Assert.Single(trials, trial => !trial.Success);
        Assert.Contains("KNearestNeighborsRegression does not support sample weights", skipped.ErrorMessage);
        Assert.Equal(3, trials.Count(trial => trial.Success));
    }

    /// <summary>The trials themselves are weighted, not only the final fit: the winner's score shows it.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Trials_TrainWithTheWeights_AndAGivenValidationSetScoresThem(bool scaled)
    {
        var (x, y, weights) = Data();
        var validationX = new Matrix<double>(4, 1);
        var validationY = new Vector<double>(4);
        for (int i = 0; i < 4; i++)
        {
            validationX[i, 0] = 20 + i;
            validationY[i] = Line(validationX[i, 0]) + 5.0;
        }

        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureAutoML(Options(AutoMLSearchStrategy.RandomSearch, null, typeof(MultipleRegression<>)));
        if (scaled) builder = builder.ConfigurePreprocessing(new StandardScaler<double>());
        var result = await builder.BuildAsync(x, y, new RowData
        {
            SampleWeights = weights,
            ValidationFeatures = validationX,
            ValidationLabels = validationY,
        });

        Assert.Equal(5.0, result.AutoMLSummary?.BestScore ?? 0, 6);
        AssertOnTheLine(x, result.Predict(x));
    }

    [Fact]
    public async Task AWinningEnsemble_TrainsItsMembersWithTheWeights()
    {
        var (x, y, weights) = Data();
        var options = Options(AutoMLSearchStrategy.RandomSearch, null, typeof(MultipleRegression<>), typeof(SimpleRegression<>));
        options.Ensembling = new AutoMLEnsembleOptions
        {
            Enabled = true,
            MaxModelCount = 2,
            FinalSelectionPolicy = AutoMLFinalModelSelectionPolicy.AlwaysUseEnsemble,
        };

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureAutoML(options)
            .BuildAsync(x, y, new RowData { SampleWeights = weights });

        Assert.True(result.AutoMLSummary?.UsedEnsemble);
        AssertOnTheLine(x, result.Predict(x));
    }

    [Fact]
    public async Task WhenNoCandidateCanUseTheData_TheSearchSaysWhy_AndKeepsItsCandidates()
    {
        var (x, y, weights) = Data();
        var search = new RandomSearchAutoML<double, Matrix<double>, Vector<double>>(new Random(1)) { TrialLimit = 2 };
        search.SetCandidateModels(new List<Type> { typeof(KNearestNeighborsRegression<>) });

        var error = await Assert.ThrowsAsync<NotSupportedException>(() => search.SearchWithRowDataAsync(
            x, y, x, y, new RowData { SampleWeights = weights }, TimeSpan.FromMinutes(5)));
        Assert.Contains("KNearestNeighborsRegression", error.Message);

        // The same search without weights still has its candidate.
        Assert.IsType<KNearestNeighborsRegression<double>>(
            await search.SearchAsync(x, y, x, y, TimeSpan.FromMinutes(5)));
    }

    [Fact]
    public async Task RowDataOfTheWrongLength_StopsTheSearch()
    {
        var (x, y, _) = Data();
        var search = new RandomSearchAutoML<double, Matrix<double>, Vector<double>>(new Random(1));

        await Assert.ThrowsAsync<ArgumentException>(() => search.SearchWithRowDataAsync(
            x, y, x, y, new RowData { SampleWeights = new Vector<double>(new[] { 1.0 }) }, TimeSpan.FromMinutes(5)));
    }

    [Fact]
    public async Task GroupKFold_UsesTheQueryGroups()
    {
        var (x, y, weights) = Data();
        int[] groups = Enumerable.Range(0, Rows).Select(i => i / 9).ToArray();
        var folds = new CrossValidationOptions { NumberOfFolds = 3, ValidationType = CrossValidationType.GroupKFold };

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureAutoML(Options(AutoMLSearchStrategy.RandomSearch, folds, typeof(MultipleRegression<>)))
            .BuildAsync(x, y, new RowData { SampleWeights = weights, QueryGroups = groups });

        Assert.All(result.AutoMLSummary?.Trials ?? new(), trial => Assert.True(trial.Success, trial.ErrorMessage));
        AssertOnTheLine(x, result.Predict(x));
    }

    /// <summary>Expected rows are those of GroupKFold(2) in scikit-learn 1.10.0.</summary>
    [Fact]
    public void GroupFolds_MatchScikitLearn_AndShuffledOnesKeepGroupsWhole()
    {
        int[] groups = { 0, 0, 1, 1, 1, 1, 2, 3, 3, 3 };
        int[] rows = Enumerable.Range(0, groups.Length).ToArray();
        var options = new CrossValidationOptions
        {
            NumberOfFolds = 2, ValidationType = CrossValidationType.GroupKFold, ShuffleData = false,
        };

        var folds = TrialFolds.Create(options, rows, false, new Random(1), _ => null, groups);
        Assert.Equal(new[] { new[] { 2, 3, 4, 5, 6 }, new[] { 0, 1, 7, 8, 9 } }, folds.Select(fold => fold.HeldOut));

        options.ShuffleData = true;
        folds = TrialFolds.Create(options, rows, false, new Random(1), _ => null, groups);
        Assert.Equal(rows, folds.SelectMany(fold => fold.HeldOut).OrderBy(row => row));
        Assert.All(folds, fold => Assert.Empty(
            fold.Training.Select(row => groups[row]).Intersect(fold.HeldOut.Select(row => groups[row]))));

        Assert.Throws<NotSupportedException>(() => TrialFolds.Check(
            new CrossValidationOptions { ValidationType = CrossValidationType.KFold }, false, MetricType.RMSE, grouped: true));
    }

    [Fact]
    public async Task DeepEnsembleMembers_TrainWithTheWeightsOfTheRowsTheyAreDealt()
    {
        var (x, y, weights) = Data();

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new MultipleRegression<double>())
            .ConfigureUncertaintyQuantification(new UncertaintyQuantificationOptions
            {
                Method = UncertaintyQuantificationMethod.DeepEnsemble,
                DeepEnsembleSize = 4,
                RandomSeed = 7,
            })
            .BuildAsync(x, y, new RowData { SampleWeights = weights });

        // The members see different rows of one exact line, so they agree unless one lost its weights.
        var predicted = result.PredictWithUncertainty(x);
        Assert.Equal(UncertaintyQuantificationMethod.DeepEnsemble, predicted.MethodUsed);
        AssertOnTheLine(x, predicted.Prediction);
        var variance = predicted.Variance ?? throw new InvalidOperationException("The variance is missing.");
        Assert.All(variance, value => Assert.InRange(value, 0.0, 1e-12));
    }
}

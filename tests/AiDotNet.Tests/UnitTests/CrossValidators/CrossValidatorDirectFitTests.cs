using System;
using System.Linq;
using AiDotNet.CrossValidators;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Helpers;
using Xunit;
using RowData = AiDotNet.Models.Inputs.TrainingRowData<
    double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>;

namespace AiDotNet.Tests.UnitTests.CrossValidators;

/// <summary>
/// Cross-validation of models that fit completely in Train: every fold is the model's own fit of all its training
/// rows, as in scikit-learn's cross_validate. The folds used to go through the optimizer, on five sixths of the rows.
/// </summary>
public class CrossValidatorDirectFitTests
{
    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        const int Rows = 12;
        var x = new Matrix<double>(Rows, 2);
        var y = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            x[i, 0] = i;
            x[i, 1] = i * i % 5;
            y[i] = 3.0 + 2.0 * x[i, 0] - x[i, 1] + (i % 3 - 1) * 0.5;
        }

        return (x, y);
    }

    private static KFoldCrossValidator<double, Matrix<double>, Vector<double>> ThreeFolds()
        => new(new CrossValidationOptions { NumberOfFolds = 3, ShuffleData = false });

    private static int[] RowsOf(AiDotNet.Models.Results.FoldResult<double, Matrix<double>, Vector<double>> fold)
        => fold.TrainingIndices ?? throw new InvalidOperationException("The fold has no training indices.");

    private static void AssertFoldsAreRidgeFits(
        ICrossValidator<double, Matrix<double>, Vector<double>> validator)
    {
        var (x, y) = Data();
        var model = new RidgeRegression<double>();
        var optimizer = new NormalOptimizer<double, Matrix<double>, Vector<double>>(model);

        var result = validator.Validate(model, x, y, optimizer);

        Assert.Equal(3, result.FoldResults.Count);
        foreach (var fold in result.FoldResults)
        {
            int[] rows = RowsOf(fold);
            var expected = new RidgeRegression<double>();
            expected.Train(
                AiDotNet.Data.BatchGather.Rows(x, rows), AiDotNet.Data.BatchGather.Elements(y, rows));

            var actual = Assert.IsType<RidgeRegression<double>>(fold.Model);
            Assert.Equal(expected.Intercept, actual.Intercept, 10);
            Assert.Equal(expected.Coefficients.Length, actual.Coefficients.Length);
            for (int j = 0; j < expected.Coefficients.Length; j++)
            {
                Assert.Equal(expected.Coefficients[j], actual.Coefficients[j], 10);
            }
        }
    }

    [Fact]
    public void EachFold_IsTheModelsOwnFitOfAllItsTrainingRows() => AssertFoldsAreRidgeFits(ThreeFolds());

    [Fact]
    public void EachNestedFold_IsTheModelsOwnFitOfAllItsTrainingRows()
        => AssertFoldsAreRidgeFits(new NestedCrossValidator<double, Matrix<double>, Vector<double>>(
            ThreeFolds(), ThreeFolds(),
            inner => inner.FoldResults[0].Model ?? throw new InvalidOperationException("The fold has no model.")));

    [Fact]
    public void AFeatureSearch_StillTrainsTheFolds()
    {
        var (x, y) = Data();
        var model = new RidgeRegression<double>();
        var optimizer = new NormalOptimizer<double, Matrix<double>, Vector<double>>(
            model, new GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                MinimumFeatures = 1, MaximumFeatures = 1, MaxIterations = 3,
            });

        // Sample weights only reach a model that trains itself, so refusing them shows which way the folds train.
        Assert.Throws<NotSupportedException>(() => ThreeFolds().Validate(
            model, x, y, optimizer, new RowData { SampleWeights = new Vector<double>(Enumerable.Repeat(1.0, 12).ToArray()) }));
        Assert.Equal(3, ThreeFolds().Validate(model, x, y, optimizer).FoldResults.Count);
    }

    [Fact]
    public void AnOptimizerThatAlreadyRan_WithoutAFeatureSearch_LeavesTheFoldsToTheModel()
    {
        // Optimize fills the unset feature bounds with the feature count.
        var optimizer = new NormalOptimizer<double, Matrix<double>, Vector<double>>(
            null, new GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                MinimumFeatures = 2, MaximumFeatures = 2,
            });
        Assert.False(optimizer.SearchesFeatures(2));
        Assert.True(optimizer.SearchesFeatures(3));
    }

    [Fact]
    public void SampleWeights_FollowTheirRowsIntoEachFold()
    {
        var (x, y) = Data();
        var weights = new Vector<double>(Enumerable.Range(1, 12).Select(i => (double)i).ToArray());
        var model = new WeightedMean();

        var result = ThreeFolds().Validate(
            model, x, y, new NormalOptimizer<double, Matrix<double>, Vector<double>>(model),
            new RowData { SampleWeights = weights });

        Assert.Equal(3, result.FoldResults.Count);
        foreach (var fold in result.FoldResults)
        {
            int[] rows = RowsOf(fold);
            double expected = rows.Sum(r => weights[r] * y[r]) / rows.Sum(r => weights[r]);
            Assert.Equal(expected, Assert.IsType<WeightedMean>(fold.Model).Intercept, 12);
        }
    }

    [Fact]
    public void SampleWeights_AreRejectedBeforeTraining_WhenTheyCannotBeUsed()
    {
        var (x, y) = Data();
        var model = new KNearestNeighborsRegression<double>();
        var optimizer = new NormalOptimizer<double, Matrix<double>, Vector<double>>(model);
        Assert.Throws<NotSupportedException>(() => ThreeFolds().Validate(
            model, x, y, optimizer, new RowData { SampleWeights = new Vector<double>(Enumerable.Repeat(1.0, 12).ToArray()) }));

        var weighted = new WeightedMean();
        Assert.Throws<ArgumentException>(() => ThreeFolds().Validate(
            weighted, x, y, new NormalOptimizer<double, Matrix<double>, Vector<double>>(weighted),
            new RowData { SampleWeights = new Vector<double>(new[] { 1.0, 2.0 }) }));

        // A setting the model does not know is named.
        var error = Assert.Throws<NotSupportedException>(() => ThreeFolds().Validate(
            weighted, x, y, new NormalOptimizer<double, Matrix<double>, Vector<double>>(weighted),
            new RowData { QueryGroups = new int[12] }));
        Assert.Contains("QueryGroups", error.Message);
    }

    [Fact]
    public void RowData_FollowsItsRows_AndGroupsStayWhole()
    {
        var (x, y) = Data();
        var data = new RowData
        {
            SampleWeights = y,
            InitialScores = x,
            QueryGroups = Enumerable.Range(0, 12).Select(i => i / 4).ToArray(),
            LabelLowerBounds = y,
            ValidationFeatures = x,
            ValidationLabels = y,
        };

        var selected = TrainingRows.Select(data, new[] { 7, 2 })
            ?? throw new InvalidOperationException("Row data was dropped.");

        Assert.Equal(new[] { y[7], y[2] }, selected.SampleWeights?.ToArray());
        Assert.Equal(new[] { y[7], y[2] }, selected.LabelLowerBounds?.ToArray());
        Assert.Equal(new[] { 1, 0 }, selected.QueryGroups);
        var scores = selected.InitialScores ?? throw new InvalidOperationException("The starting scores were dropped.");
        Assert.Equal(new[] { x[7, 0], x[7, 1], x[2, 0], x[2, 1] }, new[] { scores[0, 0], scores[0, 1], scores[1, 0], scores[1, 1] });
        Assert.Null(selected.LabelUpperBounds);
        Assert.Same(x, selected.ValidationFeatures);
        TrainingRows.RequireWholeGroups(data.QueryGroups, new[] { 0, 1, 2, 3 }, new[] { 4, 5 });
        Assert.Throws<ArgumentException>(
            () => TrainingRows.RequireWholeGroups(data.QueryGroups, new[] { 0, 1 }, new[] { 2, 4 }));
    }

    /// <summary>Predicts the weighted mean of the targets.</summary>
    private sealed class WeightedMean : RegressionBase<double>
    {
        public override bool SupportsSampleWeights => true;

        public override void Train(Matrix<double> x, Vector<double> y) => TrainWeighted(x, y, null);

        protected override void TrainWeighted(Matrix<double> x, Vector<double> y, Vector<double>? sampleWeights)
        {
            double total = 0.0;
            double sum = 0.0;
            for (int i = 0; i < y.Length; i++)
            {
                double weight = sampleWeights is null ? 1.0 : sampleWeights[i];
                total += weight;
                sum += weight * y[i];
            }

            Coefficients = new Vector<double>(x.Columns);
            Intercept = sum / total;
        }

        public override IFullModel<double, Matrix<double>, Vector<double>> DeepCopy()
            => new WeightedMean { Coefficients = Coefficients.Clone(), Intercept = Intercept };
    }
}

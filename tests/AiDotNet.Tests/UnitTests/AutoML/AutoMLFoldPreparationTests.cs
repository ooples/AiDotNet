using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.AutoML;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Preprocessing;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AutoML;

/// <summary>
/// A cross-validated AutoML trial fits the preprocessing on each fold's training rows. The folds used to be cut from rows
/// that were scaled with the statistics of all of them, and AutoMLOptions.CrossValidation was not used at all.
/// </summary>
public class AutoMLFoldPreparationTests
{
    private const int Rows = 80;
    private const int Folds = 4;

    /// <summary>
    /// Records which rows it is fitted on and which it transforms; the first column is the row number. The build copies
    /// it for every fold, so the record is shared.
    /// </summary>
    private sealed class RowRecorder : IDataTransformer<double, Matrix<double>, Matrix<double>>
    {
        public static List<(RowRecorder Fitted, int[] Rows)> Fits { get; } = new();

        public static List<(RowRecorder By, int[] Rows)> Transforms { get; } = new();

        public bool IsFitted { get; private set; }

        public int[]? ColumnIndices => null;

        public bool SupportsInverseTransform => false;

        public void Fit(Matrix<double> data)
        {
            lock (Fits) Fits.Add((this, RowsOf(data)));
            IsFitted = true;
        }

        public Matrix<double> Transform(Matrix<double> data)
        {
            lock (Fits) Transforms.Add((this, RowsOf(data)));
            return data;
        }

        public Matrix<double> FitTransform(Matrix<double> data)
        {
            Fit(data);
            return data;
        }

        public Matrix<double> InverseTransform(Matrix<double> data) => throw new NotSupportedException();

        public string[] GetFeatureNamesOut(string[]? inputFeatureNames = null) => inputFeatureNames ?? Array.Empty<string>();

        private static int[] RowsOf(Matrix<double> data) => data.GetColumn(0).Select(value => (int)value).ToArray();
    }

    /// <summary>Scales targets to about one and records how many it is fitted on.</summary>
    private sealed class TargetRecorder : IDataTransformer<double, Vector<double>, Vector<double>>
    {
        private double _scale = 1;

        public static List<int> Fits { get; } = new();

        public bool IsFitted { get; private set; }

        public int[]? ColumnIndices => null;

        public bool SupportsInverseTransform => true;

        public void Fit(Vector<double> data)
        {
            lock (Fits) Fits.Add(data.Length);
            _scale = data.Max(value => Math.Abs(value));
            IsFitted = true;
        }

        public Vector<double> Transform(Vector<double> data) => new(data.Select(value => value / _scale).ToArray());

        public Vector<double> FitTransform(Vector<double> data)
        {
            Fit(data);
            return Transform(data);
        }

        public Vector<double> InverseTransform(Vector<double> data) => new(data.Select(value => value * _scale).ToArray());

        public string[] GetFeatureNamesOut(string[]? inputFeatureNames = null) => inputFeatureNames ?? Array.Empty<string>();
    }

    private static (Matrix<double> X, Vector<double> Y) Data(double scale = 1)
    {
        var x = new Matrix<double>(Rows, 2);
        var y = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            (x[i, 0], x[i, 1]) = (i, Math.Sin(i));
            y[i] = scale * ((0.5 * i) + Math.Cos(3.0 * i));
        }

        return (x, y);
    }

    private static AutoMLOptions<double, Matrix<double>, Vector<double>> Search(CrossValidationOptions? crossValidation) => new()
    {
        SearchStrategy = AutoMLSearchStrategy.RandomSearch,
        SearchSpace = new AutoMLSearchSpace { CandidateModels = new() { typeof(MultipleRegression<>) } },
        OptimizationMetricOverride = MetricType.RMSE,
        Budget = new AutoMLBudgetOptions { TrialLimitOverride = 1, TimeLimitOverride = TimeSpan.FromMinutes(5) },
        Ensembling = new AutoMLEnsembleOptions { Enabled = false },
        CrossValidation = crossValidation,
    };

    [Theory]
    [InlineData(CrossValidationType.TimeSeries, null)]
    [InlineData(CrossValidationType.KFold, AutoMLTaskFamily.TimeSeriesForecasting)]
    public async Task TimeSeriesFolds_NeverTrainOnLaterRows(CrossValidationType type, AutoMLTaskFamily? task)
    {
        var (x, y) = Data();
        RowRecorder.Fits.Clear();
        RowRecorder.Transforms.Clear();
        var options = Search(new CrossValidationOptions { NumberOfFolds = Folds, ValidationType = type });
        options.TaskFamilyOverride = task;
        await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigurePreprocessing(new RowRecorder())
            .ConfigureAutoML(options)
            .BuildAsync(x, y);

        var training = RowRecorder.Fits[0].Rows;
        Assert.Equal(Enumerable.Range(0, training.Length), training);
        var folds = RowRecorder.Fits.Where(fit => fit.Rows.Length < training.Length).ToList();
        Assert.Equal(Folds, folds.Count);
        foreach (var fold in folds)
        {
            var heldOut = Assert.Single(RowRecorder.Transforms, transform => ReferenceEquals(transform.By, fold.Fitted)).Rows;
            Assert.Equal(Enumerable.Range(0, fold.Rows.Length), fold.Rows);
            Assert.Equal(Enumerable.Range(fold.Rows.Length, heldOut.Length), heldOut);
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Trials_TrainOnScaledTargets_AndScoreInOriginalUnits(bool crossValidated)
    {
        var (x, y) = Data(scale: 1000);
        TargetRecorder.Fits.Clear();
        var targets = new PreprocessingPipeline<double, Vector<double>, Vector<double>>();
        targets.Add(new TargetRecorder());
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureTargetScaling(targets)
            .ConfigureAutoML(Search(crossValidated ? new CrossValidationOptions { NumberOfFolds = Folds } : null))
            .BuildAsync(x, y);

        // Once for the search, once for each fold, and once for the final model.
        Assert.Equal(crossValidated ? 2 + Folds : 2, TargetRecorder.Fits.Count);
        int training = TargetRecorder.Fits[0];
        Assert.Equal(crossValidated ? Folds : 0, TargetRecorder.Fits.Count(rows => rows < training));

        // The noise has an amplitude of 1000. In scaled units no error comes near this.
        var summary = result.AutoMLSummary;
        Assert.NotNull(summary);
        Assert.InRange(summary?.BestScore ?? 0, 300, 3000);
    }

    [Theory]
    [InlineData(CrossValidationType.GroupKFold)]
    [InlineData(CrossValidationType.Nested)]
    public async Task ValidationTypesASearchCannotUse_StopTheBuild(CrossValidationType type)
    {
        var (x, y) = Data();
        var error = await Assert.ThrowsAsync<NotSupportedException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureAutoML(Search(new CrossValidationOptions { ValidationType = type }))
                .BuildAsync(x, y));
        Assert.Contains(type.ToString(), error.Message);
    }

    /// <summary>Expected rows are those of TimeSeriesSplit(3) and StratifiedKFold(2) in scikit-learn 1.10.0.</summary>
    [Fact]
    public void Folds_MatchScikitLearn()
    {
        var series = TrialFolds.Create(
            new CrossValidationOptions { NumberOfFolds = 3 }, Enumerable.Range(0, 11).ToArray(), timeSeries: true, new Random(1), _ => null);
        Assert.Equal(new[] { 5, 7, 9 }, series.Select(fold => fold.Training.Length));
        Assert.Equal(
            new[] { new[] { 5, 6 }, new[] { 7, 8 }, new[] { 9, 10 } }, series.Select(fold => fold.HeldOut));

        int[] labels = { 0, 1, 0, 1, 0, 1, 0, 1, 0, 0 };
        var stratified = TrialFolds.Create(
            new CrossValidationOptions { NumberOfFolds = 2, ValidationType = CrossValidationType.StratifiedKFold, ShuffleData = false },
            Enumerable.Range(0, 10).ToArray(), timeSeries: false, new Random(1), row => labels[row]);
        Assert.Equal(new[] { new[] { 0, 1, 2, 3, 4 }, new[] { 5, 6, 7, 8, 9 } }, stratified.Select(fold => fold.HeldOut));
    }

    [Fact]
    public void Folds_LeaveOneOutAndMonteCarlo()
    {
        int[] rows = Enumerable.Range(20, 11).ToArray();
        var each = TrialFolds.Create(
            new CrossValidationOptions { ValidationType = CrossValidationType.LeaveOneOut }, rows, false, new Random(1), _ => null);
        Assert.Equal(rows, each.Select(fold => Assert.Single(fold.HeldOut)));

        var random = TrialFolds.Create(
            new MonteCarloValidationOptions { NumberOfFolds = 2, ValidationSize = 0.25, ValidationType = CrossValidationType.MonteCarlo },
            rows, false, new Random(1), _ => null);
        Assert.Equal(2, random.Count);
        Assert.All(random, fold =>
        {
            Assert.Equal(3, fold.HeldOut.Length);
            Assert.Equal(rows, fold.Training.Concat(fold.HeldOut).OrderBy(row => row));
        });
    }

    [Theory]
    [InlineData(CrossValidationType.MonteCarlo, true, MetricType.RMSE)]
    [InlineData(CrossValidationType.LeaveOneOut, true, MetricType.RMSE)]
    [InlineData(CrossValidationType.LeaveOneOut, false, MetricType.R2)]
    public void Folds_RefuseWhatCannotBeScored(CrossValidationType type, bool timeSeries, MetricType metric)
        => Assert.Throws<NotSupportedException>(
            () => TrialFolds.Check(new CrossValidationOptions { ValidationType = type }, timeSeries, metric));

    [Theory]
    [InlineData(AutoMLSearchStrategy.RandomSearch)]
    [InlineData(AutoMLSearchStrategy.MultiFidelity)]
    public async Task CrossValidatedTrials_FitPreprocessingOnEachFold(AutoMLSearchStrategy strategy)
    {
        var (x, y) = Data();
        RowRecorder.Fits.Clear();
        RowRecorder.Transforms.Clear();
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigurePreprocessing(new RowRecorder())
            .ConfigureAutoML(new AutoMLOptions<double, Matrix<double>, Vector<double>>
            {
                SearchStrategy = strategy,
                SearchSpace = new AutoMLSearchSpace { CandidateModels = new() { typeof(MultipleRegression<>) } },
                Budget = new AutoMLBudgetOptions
                {
                    TrialLimitOverride = 3,
                    TimeLimitOverride = TimeSpan.FromMinutes(5),
                },
                Ensembling = new AutoMLEnsembleOptions { Enabled = false },
                CrossValidation = new CrossValidationOptions { NumberOfFolds = Folds },
            })
            .BuildAsync(x, y);

        Assert.NotNull(result);

        // The search's own split is fitted first. Every fit on fewer rows is a fold's.
        var training = RowRecorder.Fits[0].Rows;
        var folds = RowRecorder.Fits.Where(fit => fit.Rows.Length < training.Length).ToList();
        Assert.NotEmpty(folds);
        Assert.Equal(0, folds.Count % Folds);
        foreach (var fold in folds)
        {
            var heldOut = Assert.Single(RowRecorder.Transforms, transform => ReferenceEquals(transform.By, fold.Fitted)).Rows;
            Assert.NotEmpty(heldOut);
            Assert.Empty(heldOut.Intersect(fold.Rows));
            Assert.Empty(heldOut.Except(training));
            Assert.Empty(fold.Rows.Except(training));
        }

        // The held-out parts of a trial's folds are its rows, each once.
        for (int trial = 0; trial < folds.Count; trial += Folds)
        {
            var parts = folds.Skip(trial).Take(Folds).ToList();
            var heldOut = parts.SelectMany(fold => RowRecorder.Transforms
                .Single(transform => ReferenceEquals(transform.By, fold.Fitted)).Rows).OrderBy(row => row);
            Assert.Equal(parts.SelectMany(fold => fold.Rows).Distinct().OrderBy(row => row), heldOut);
        }

        if (strategy == AutoMLSearchStrategy.MultiFidelity)
        {
            // The early rungs use part of the rows.
            Assert.Contains(folds, fold => fold.Rows.Length < training.Length / 2);
        }
    }
}

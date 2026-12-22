using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.AutoML;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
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

    [Theory]
    [InlineData(AutoMLSearchStrategy.RandomSearch)]
    [InlineData(AutoMLSearchStrategy.MultiFidelity)]
    public async Task CrossValidatedTrials_FitPreprocessingOnEachFold(AutoMLSearchStrategy strategy)
    {
        var x = new Matrix<double>(Rows, 2);
        var y = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            (x[i, 0], x[i, 1]) = (i, Math.Sin(i));
            y[i] = (0.5 * i) + Math.Cos(3.0 * i);
        }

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

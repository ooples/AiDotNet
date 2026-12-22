using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.CrossValidators;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Transforms.Numeric;
using AiDotNet.Enums;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// Cross-validation, by the build and by a hyperparameter search, learns every configured transform from the training rows
/// of each fold. It used to train on rows without the configured preprocessing, and the search's folds were scaled with
/// the statistics of their own held-out rows.
/// </summary>
public class FoldPreparationTests
{
    private const int Rows = 40;

    /// <summary>Keeps what it was given and what it returned.</summary>
    private sealed class RecordingValidator : CrossValidatorBase<double, Matrix<double>, Vector<double>>
    {
        private readonly bool _usesTheBase;

        public RecordingValidator(bool usesTheBase = true) : base(new CrossValidationOptions()) => _usesTheBase = usesTheBase;

        public Matrix<double> X { get; private set; } = new(0, 0);

        public Vector<double> Y { get; private set; } = new(0);

        public List<FoldResult<double, Matrix<double>, Vector<double>>> Folds { get; } = new();

        public override CrossValidationResult<double, Matrix<double>, Vector<double>> Validate(
            IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> X, Vector<double> y,
            IOptimizer<double, Matrix<double>, Vector<double>> optimizer,
            TrainingRowData<double, Matrix<double>, Vector<double>>? rowData = null)
        {
            (this.X, Y) = (X, y);
            var folds = Enumerable.Range(0, 4).Select(fold => (
                Enumerable.Range(0, X.Rows).Where(row => row % 4 != fold).ToArray(),
                Enumerable.Range(0, X.Rows).Where(row => row % 4 == fold).ToArray())).ToList();
            var result = _usesTheBase
                ? PerformCrossValidation(model, X, y, folds, optimizer, rowData)
                : new CrossValidationResult<double, Matrix<double>, Vector<double>>(
                    new List<FoldResult<double, Matrix<double>, Vector<double>>>
                    {
                        new(0, y, y, y, y, model: model, trainingIndices: folds[0].Item1, validationIndices: folds[0].Item2),
                    },
                    TimeSpan.Zero);
            Folds.AddRange(result.FoldResults);
            return result;
        }
    }

    // Columns of very different size, so that the penalty depends on the scaling, and outliers, so that every selection of
    // rows has its own statistics.
    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var x = new Matrix<double>(Rows, 2);
        var y = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            x[i, 0] = Math.Sin(i) + (i % 7 == 0 ? i : 0);
            x[i, 1] = 1000.0 * Math.Cos(1.7 * i);
            y[i] = 50.0 + (3.0 * x[i, 0]) - (0.002 * x[i, 1]) + Math.Sin(5.0 * i);
        }

        return (x, y);
    }

    private static Matrix<double> Select(Matrix<double> x, int[] rows)
    {
        var selected = new Matrix<double>(rows.Length, x.Columns);
        for (int i = 0; i < rows.Length; i++)
        {
            for (int j = 0; j < x.Columns; j++) selected[i, j] = x[rows[i], j];
        }

        return selected;
    }

    private static Vector<double> Select(Vector<double> y, int[] rows) => new(rows.Select(row => y[row]).ToArray());

    /// <summary>
    /// Recomputes every fold by hand. Scaling the targets does not change a ridge regression with an intercept, so the
    /// predictions in original units are the same with and without it.
    /// </summary>
    private static void CheckFolds(RecordingValidator validator)
    {
        Assert.Equal(4, validator.Folds.Count);
        foreach (var fold in validator.Folds)
        {
            var training = fold.TrainingIndices ?? throw new InvalidOperationException("No training rows.");
            var heldOut = fold.ValidationIndices ?? throw new InvalidOperationException("No held-out rows.");
            var scaler = new StandardScaler<double>();
            var ridge = new RidgeRegression<double>();
            ridge.Train(scaler.FitTransform(Select(validator.X, training)), Select(validator.Y, training));
            var expected = ridge.Predict(scaler.Transform(Select(validator.X, heldOut)));

            for (int i = 0; i < heldOut.Length; i++)
            {
                Assert.Equal(validator.Y[heldOut[i]], fold.ActualValues[i], 10);
                Assert.Equal(expected[i], fold.PredictedValues[i], 8);
            }
        }
    }

    private static IAiModelBuilder<double, Matrix<double>, Vector<double>> Builder()
        => new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigurePreprocessing(new StandardScaler<double>());

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task TheBuild_FitsPreprocessingOnEachFold(bool scaleTargets)
    {
        var (x, y) = Data();
        var validator = new RecordingValidator();
        var builder = Builder().ConfigureCrossValidation(validator);
        if (scaleTargets) builder.ConfigureTargetScaling();

        var result = await builder.BuildAsync(x, y);

        Assert.Null(result.CrossValidationError);
        Assert.Equal(x.ToArray(), validator.X.ToArray());
        CheckFolds(validator);

        // Fitting the folds left the model's own scaler alone.
        var again = await Builder().BuildAsync(x, y);
        Assert.Equal(again.Predict(x).ToArray(), result.Predict(x).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task ASearch_FitsPreprocessingOnEachFold()
    {
        var (x, y) = Data();
        var validator = new RecordingValidator();
        var space = new HyperparameterSearchSpace();
        space.AddCategorical("Alpha", new object[] { new RidgeRegressionOptions<double>().Alpha });
        double scored = 0.0;
        int folds = 0;

        var result = await Builder().ConfigureTargetScaling()
            .ConfigureHyperparameterOptimizer(
                new GridSearchOptimizer<double, Matrix<double>, Vector<double>>(), space, 1,
                new HyperparameterSearchOptions<double, Matrix<double>, Vector<double>>
                {
                    CrossValidator = validator,
                    ScorerGreaterIsBetter = false,
                    Scorer = (actual, predicted) =>
                    {
                        var fold = validator.Folds[folds++];
                        Assert.Equal(fold.ActualValues.ToArray(), actual.ToArray());
                        Assert.Equal(fold.PredictedValues.ToArray(), predicted.ToArray());
                        scored += fold.PredictedValues[0];
                        return fold.PredictedValues[0];
                    },
                })
            .BuildAsync(x, y);

        CheckFolds(validator);
        Assert.Equal(4, folds);
        var search = result.HyperparameterOptimizationResult ?? throw new InvalidOperationException("No search result.");
        Assert.Equal(scored / 4.0, search.BestObjectiveValue, 10);
    }

    [Fact(Timeout = 120000)]
    public async Task NestedCrossValidation_FitsPreprocessingOnEachOuterFold()
    {
        var (x, y) = Data();
        var outer = new RecordingValidator();
        var nested = new NestedCrossValidator<double, Matrix<double>, Vector<double>>(
            outer, new RecordingValidator(), inner => inner.FoldResults[0].Model
                ?? throw new InvalidOperationException("No model."));

        var result = await Builder().ConfigureCrossValidation(nested).BuildAsync(x, y);

        Assert.Null(result.CrossValidationError);
        CheckFolds(outer);
        var folds = result.CrossValidationResult?.FoldResults ?? throw new InvalidOperationException("No folds.");
        for (int fold = 0; fold < 4; fold++)
        {
            // The chosen model has the only settings there are, retrained on the outer fold.
            var expected = outer.Folds[fold].PredictedValues;
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], folds[fold].PredictedValues[i], 8);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task AValidatorThatCannotFitPerFold_IsReported()
    {
        var (x, y) = Data();
        var ignoring = await Builder().ConfigureCrossValidation(new RecordingValidator(usesTheBase: false)).BuildAsync(x, y);
        Assert.IsType<NotSupportedException>(ignoring.CrossValidationError);
        Assert.Null(ignoring.CrossValidationResult);

        // Without anything to fit, it is used as it is.
        var plain = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigureCrossValidation(new RecordingValidator(usesTheBase: false)).BuildAsync(x, y);
        Assert.Null(plain.CrossValidationError);
        Assert.NotNull(plain.CrossValidationResult);
    }

    [Fact(Timeout = 120000)]
    public async Task ALoaderTransform_IsFittedOnEachFold()
    {
        var (matrix, vector) = Data();
        var x = new Tensor<double>(new[] { Rows, 2 });
        var y = new Tensor<double>(new[] { Rows, 1 });
        for (int i = 0; i < Rows; i++)
        {
            (x[i, 0], x[i, 1], y[i, 0]) = (matrix[i, 0], matrix[i, 1], vector[i]);
        }

        var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1,
            layers: new List<ILayer<double>>
            {
                new InputLayer<double>(2),
                new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
            }));
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(new TransformedDataLoader<double>(
                new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y), new StandardScaleTransform<double>()))
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                network, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 1, BatchSize = 8 }))
            .ConfigureCrossValidation(new KFoldCrossValidator<double, Tensor<double>, Tensor<double>>(
                new CrossValidationOptions { NumberOfFolds = 4 }))
            .BuildAsync();

        Assert.Null(result.CrossValidationError);
        var folds = result.CrossValidationResult?.FoldResults ?? throw new InvalidOperationException("No folds.");
        Assert.Equal(4, folds.Count);
        foreach (var fold in folds)
        {
            // The optimizer validates on the last sixth of a fold's training rows, so those are not fitted on either.
            var training = fold.TrainingIndices ?? throw new InvalidOperationException("No training rows.");
            var fitted = training.Take(training.Length - (training.Length / 6)).Select(row => matrix[row, 0]).ToList();
            double mean = fitted.Average();
            double deviation = Math.Sqrt(fitted.Average(value => (value - mean) * (value - mean)));
            var prepared = (fold.Preparation ?? throw new InvalidOperationException("Not prepared.")).Features(x);
            for (int row = 0; row < Rows; row++) Assert.Equal((matrix[row, 0] - mean) / deviation, prepared[row, 0], 8);
        }
    }
}

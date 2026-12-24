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
/// A hyperparameter search scores its trials on folds that learn every configured transform, that of the data loader
/// included, from their own training rows. The folds used to be scaled with the statistics of their held-out rows.
/// </summary>
public class SearchFoldPreparationTests
{
    private const int Rows = 40;

    /// <summary>Keeps what it was given and what it returned.</summary>
    private sealed class RecordingValidator : CrossValidatorBase<double, Matrix<double>, Vector<double>>
    {
        public RecordingValidator() : base(new CrossValidationOptions())
        {
        }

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
            var result = PerformCrossValidation(model, X, y, folds, optimizer, rowData);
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

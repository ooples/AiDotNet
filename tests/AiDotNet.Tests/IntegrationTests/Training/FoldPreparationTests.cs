using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Augmentation;
using AiDotNet.Augmentation.Tabular;
using AiDotNet.CrossValidators;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Transforms.Numeric;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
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
/// A build cross-validates with the configured preprocessing and target scaling, learned from each fold's own training
/// rows. It used to leave them out, so the scores were those of another setup than the one that was configured.
/// </summary>
public class FoldPreparationTests
{
    private const int Rows = 40;

    // Outliers give every selection of rows its own statistics.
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

    private static KFoldCrossValidator<double, Matrix<double>, Vector<double>> KFold(int folds)
        => new(new CrossValidationOptions { NumberOfFolds = folds, ShuffleData = false });

    private static IAiModelBuilder<double, Matrix<double>, Vector<double>> Builder()
        => new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigurePreprocessing(new StandardScaler<double>());

    /// <summary>
    /// Fits the scalers by hand on the rows each fold trains on, which are all but the last sixth that its optimizer
    /// validates on, and predicts the held-out rows with them.
    /// </summary>
    private static void CheckFolds(
        List<FoldResult<double, Matrix<double>, Vector<double>>> folds, Matrix<double> x, Vector<double> y, bool scaledTargets)
    {
        foreach (var fold in folds)
        {
            int[] training = fold.TrainingIndices ?? throw new InvalidOperationException("No training rows.");
            int[] heldOut = fold.ValidationIndices ?? throw new InvalidOperationException("No held-out rows.");
            var model = fold.Model ?? throw new InvalidOperationException("No model.");
            int[] fitted = training.Take(training.Length - (training.Length / 6)).ToArray();
            var scaler = new StandardScaler<double>();
            scaler.FitTransform(Select(x, fitted));
            double[] targets = Select(y, fitted).ToArray();
            double mean = scaledTargets ? targets.Average() : 0.0;
            double deviation = scaledTargets ? Math.Sqrt(targets.Average(value => (value - mean) * (value - mean))) : 1.0;

            var expected = model.Predict(scaler.Transform(Select(x, heldOut)));
            for (int i = 0; i < heldOut.Length; i++)
            {
                Assert.Equal(y[heldOut[i]], fold.ActualValues[i], 10);
                Assert.Equal((expected[i] * deviation) + mean, fold.PredictedValues[i], 8);
            }
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task TheBuild_PreparesEachFold(bool scaleTargets)
    {
        var (x, y) = Data();
        var builder = Builder().ConfigureCrossValidation(KFold(4));
        if (scaleTargets) builder.ConfigureTargetScaling();
        var result = await builder.BuildAsync(x, y);

        var folds = result.CrossValidationResult?.FoldResults
            ?? throw new InvalidOperationException("No folds.", result.CrossValidationError);
        Assert.Equal(4, folds.Count);
        CheckFolds(folds, x, y, scaleTargets);
    }

    [Fact(Timeout = 120000)]
    public async Task NestedCrossValidation_PreparesEachOuterFold()
    {
        var (x, y) = Data();
        var nested = new NestedCrossValidator<double, Matrix<double>, Vector<double>>(
            KFold(3), KFold(2),
            inner => inner.FoldResults[0].Model ?? throw new InvalidOperationException("No model."));
        var result = await Builder().ConfigureCrossValidation(nested).BuildAsync(x, y);

        var folds = result.CrossValidationResult?.FoldResults
            ?? throw new InvalidOperationException("No folds.", result.CrossValidationError);
        Assert.Equal(3, folds.Count);
        CheckFolds(folds, x, y, scaledTargets: false);
    }

    [Fact(Timeout = 120000)]
    public async Task Augmentation_IsReportedInsteadOfLeftOut()
    {
        var (x, y) = Data();
        var augmentation = new AugmentationConfig();
        augmentation.SetCustomAugmenter(new FeatureNoise<double>());
        var result = await Builder().ConfigureAugmentation(augmentation)
            .ConfigureCrossValidation(KFold(4)).BuildAsync(x, y);

        Assert.Null(result.CrossValidationResult);
        var refused = Assert.IsType<NotSupportedException>(result.CrossValidationError);
        Assert.Contains("ConfigureAugmentation", refused.Message);
    }

    [Fact(Timeout = 120000)]
    public async Task ALoaderTransform_IsReportedInsteadOfLeftOut()
    {
        var x = new Tensor<double>(new[] { Rows, 2 });
        var y = new Tensor<double>(new[] { Rows, 1 });
        var (matrix, vector) = Data();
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
                new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y), new StandardScaleTransform<double>(new[] { 1.0, 0.0 }, new[] { 2.0, 700.0 })))
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                network, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 1, BatchSize = 8 }))
            .ConfigureCrossValidation(new KFoldCrossValidator<double, Tensor<double>, Tensor<double>>(
                new CrossValidationOptions { NumberOfFolds = 4 }))
            .BuildAsync();

        Assert.Null(result.CrossValidationResult);
        var refused = Assert.IsType<NotSupportedException>(result.CrossValidationError);
        Assert.Contains("TransformedDataLoader", refused.Message);
    }

    private sealed class OwnValidator : ICrossValidator<double, Matrix<double>, Vector<double>>
    {
        public CrossValidationResult<double, Matrix<double>, Vector<double>> Validate(
            IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> X, Vector<double> y,
            IOptimizer<double, Matrix<double>, Vector<double>> optimizer)
            => KFold(2).Validate(model, X, y, optimizer);
    }

    [Fact(Timeout = 120000)]
    public async Task AValidatorThatCannotPrepareFolds_ReportsIt()
    {
        var (x, y) = Data();
        var refused = await Builder().ConfigureCrossValidation(new OwnValidator()).BuildAsync(x, y);
        Assert.Null(refused.CrossValidationResult);
        Assert.IsType<NotSupportedException>(refused.CrossValidationError);

        var plain = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigureCrossValidation(new OwnValidator()).BuildAsync(x, y);
        Assert.NotNull(plain.CrossValidationResult);
    }
}

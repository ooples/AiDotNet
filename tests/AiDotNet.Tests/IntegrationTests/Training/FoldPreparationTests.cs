using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.AnomalyDetection.Statistical;
using AiDotNet.Augmentation;
using AiDotNet.Augmentation.Tabular;
using AiDotNet.CrossValidators;
using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;
using AiDotNet.Preprocessing;
using AiDotNet.Preprocessing.DataPreparation;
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
    /// Fits the scalers by hand on the rows each fold trains on, which are all its training rows for a model that trains
    /// itself, and predicts the held-out rows with them.
    /// </summary>
    private static void CheckFolds(
        List<FoldResult<double, Matrix<double>, Vector<double>>> folds, Matrix<double> x, Vector<double> y, bool scaledTargets)
    {
        foreach (var fold in folds)
        {
            int[] training = fold.TrainingIndices ?? throw new InvalidOperationException("No training rows.");
            int[] heldOut = fold.ValidationIndices ?? throw new InvalidOperationException("No held-out rows.");
            var model = fold.Model ?? throw new InvalidOperationException("No model.");
            var scaler = new StandardScaler<double>();
            scaler.FitTransform(Select(x, training));
            double[] targets = Select(y, training).ToArray();
            double mean = scaledTargets ? targets.Average() : 0.0;
            double deviation = scaledTargets ? Math.Sqrt(targets.Average(value => (value - mean) * (value - mean))) : 1.0;

            var expected = model.Predict(scaler.Transform(Select(x, heldOut)));
            var predictions = fold.Predict(Select(x, heldOut));
            for (int i = 0; i < heldOut.Length; i++)
            {
                Assert.Equal(y[heldOut[i]], fold.ActualValues[i], 10);
                Assert.Equal((expected[i] * deviation) + mean, fold.PredictedValues[i], 8);
                Assert.Equal(fold.PredictedValues[i], predictions[i], 8);
            }
        }
    }

    [Fact]
    public void Fold_outlier_detection_refits_on_the_current_rows_and_preserves_the_original_detector()
    {
        var (x, y) = Data();
        using var original = new ZScoreDetector<double>(zThreshold: 2.25);
        original.Fit(x);
        var fullMeans = original.Means!.ToArray();
        var operation = new OutlierRemovalOperation<double>(original);
        int[] rows = Enumerable.Range(0, x.Rows / 2).ToArray();
        var fold = operation.CopyForFold();
        using var detector = Assert.IsType<ZScoreDetector<double>>(fold.Detector);
        Assert.NotSame(original, detector);
        Assert.Equal(original.ZThreshold, detector.ZThreshold);
        fold.FitResample(Select(x, rows), Select(y, rows));

        for (int column = 0; column < x.Columns; column++)
            Assert.Equal(rows.Average(row => x[row, column]), detector.Means![column], 8);
        Assert.Equal(fullMeans, original.Means!.ToArray());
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
            ?? throw new InvalidOperationException("No folds.");
        Assert.Equal(4, folds.Count);
        CheckFolds(folds, x, y, scaleTargets);
    }

    /// <summary>Such a pipeline cannot be saved, but the folds only need a copy in memory.</summary>
    [Fact(Timeout = 120000)]
    public async Task APreprocessingStepWithAFunction_IsPreparedPerFoldToo()
    {
        var (x, y) = Data();
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigurePreprocessing(pipeline => pipeline
                .Add(new AiDotNet.Preprocessing.FeatureGeneration.FunctionTransformer<double>(func: rows => rows))
                .Add(new StandardScaler<double>()))
            .ConfigureCrossValidation(KFold(4)).BuildAsync(x, y);

        var folds = result.CrossValidationResult?.FoldResults
            ?? throw new InvalidOperationException("No folds.");
        Assert.Equal(4, folds.Count);
        CheckFolds(folds, x, y, scaledTargets: false);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task NestedCrossValidation_PreparesEachOuterFold(bool scaleTargets)
    {
        var (x, y) = Data();
        var nested = new NestedCrossValidator<double, Matrix<double>, Vector<double>>(
            KFold(3), KFold(2),
            inner => inner.FoldResults[0].Model ?? throw new InvalidOperationException("No model."));
        var builder = Builder().ConfigureCrossValidation(nested);
        if (scaleTargets) builder.ConfigureTargetScaling();
        var result = await builder.BuildAsync(x, y);

        var folds = result.CrossValidationResult?.FoldResults
            ?? throw new InvalidOperationException("No folds.");
        Assert.Equal(3, folds.Count);
        CheckFolds(folds, x, y, scaleTargets);
    }

    [Fact]
    public void ExplicitValidationRows_UseTrainingTransformsWithoutChangingTheOriginalRows()
    {
        var (x, y) = Data();
        int[] training = { 0, 1, 2, 3 };
        var features = new StandardScaler<double>();
        var targets = new PreprocessingPipeline<double, Vector<double>, Vector<double>>()
            .Add(new TargetStandardScaler<double, Vector<double>>());
        var prepared = new PreparedFold<double, Matrix<double>, Vector<double>>(
            features.FitTransform(Select(x, training)), targets.FitTransform(Select(y, training)), features.Transform, targets);
        var rows = new TrainingRowData<double, Matrix<double>, Vector<double>>
        {
            ValidationFeatures = Select(x, new[] { 7 }),
            ValidationLabels = Select(y, new[] { 7 }),
            ValidationRowData = new() { SampleWeights = new Vector<double>(new[] { 0.5 }) },
        };
        var selected = CrossValidatorBase<double, Matrix<double>, Vector<double>>.SelectFoldRows(rows, training, prepared)
            ?? throw new InvalidOperationException("No validation rows.");
        Assert.Equal(features.Transform(Select(x, new[] { 7 }))[0, 0], selected.ValidationFeatures![0, 0], 10);
        Assert.Equal(targets.Transform(Select(y, new[] { 7 }))[0], selected.ValidationLabels![0], 10);
        Assert.Same(rows.ValidationRowData, selected.ValidationRowData);
        Assert.Equal(x[7, 0], rows.ValidationFeatures[0, 0]);
        Assert.Equal(y[7], rows.ValidationLabels[0]);
    }

    private sealed class CustomScaler : StandardScaler<double>
    {
        public CustomScaler() { }

        // Application transformers can be copied by configuration without supporting JSON persistence.
        [System.Runtime.Serialization.OnSerializing]
        private void OnSerializing(System.Runtime.Serialization.StreamingContext context)
            => throw new InvalidOperationException("This transformer does not support JSON persistence.");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CopyToFit_CopiesCustomTransformersInNestedPipelines(bool final)
    {
        var scaler = new CustomScaler();
        var nested = new PreprocessingPipeline<double, Matrix<double>, Matrix<double>>().Add(scaler);
        var pipeline = new PreprocessingPipeline<double, Matrix<double>, Matrix<double>>();
        if (final) pipeline.SetFinalTransformer(nested);
        else pipeline.Add(nested);

        var copy = pipeline.CopyToFit();
        copy.FitTransform(Data().X);
        Assert.True(copy.IsFitted);
        Assert.False(scaler.IsFitted);
        Assert.False(nested.IsFitted);
    }

    [Fact(Timeout = 120000)]
    public async Task AFoldThatTheOptimizerTrains_PreparesWithoutTheRowsItStopsOn()
    {
        var (x, y) = Data();
        var optimizer = new NormalOptimizer<double, Matrix<double>, Vector<double>>(
            null, new GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                MinimumFeatures = 1, MaximumFeatures = 1, MaxIterations = 3,
            });
        var result = await Builder().ConfigureOptimizer(optimizer).ConfigureCrossValidation(KFold(4)).BuildAsync(x, y);

        var folds = result.CrossValidationResult?.FoldResults
            ?? throw new InvalidOperationException("No folds.");
        Assert.Equal(4, folds.Count);
        foreach (var fold in folds)
        {
            int[] training = fold.TrainingIndices ?? throw new InvalidOperationException("No training rows.");
            int[] heldOut = fold.ValidationIndices ?? throw new InvalidOperationException("No held-out rows.");
            var scaler = new StandardScaler<double>();
            scaler.FitTransform(Select(x, training.Take(training.Length - (training.Length / 6)).ToArray()));
            var expected = scaler.Transform(Select(x, heldOut));
            var actual = fold.Preparation?.Features(Select(x, heldOut))
                ?? throw new InvalidOperationException("No preparation.");
            for (int i = 0; i < heldOut.Length; i++)
            {
                for (int j = 0; j < x.Columns; j++) Assert.Equal(expected[i, j], actual[i, j], 10);
            }
        }
    }

    [Fact]
    public void RowData_ReachesPreparedFolds()
    {
        var (x, y) = Data();
        var weights = new Vector<double>(Enumerable.Range(1, Rows).Select(i => (double)i).ToArray());
        var model = new RidgeRegression<double>();
        var result = CrossValidatorBase<double, Matrix<double>, Vector<double>>.Validate(
            KFold(4), model, x, y, new NormalOptimizer<double, Matrix<double>, Vector<double>>(model),
            (features, targets) =>
            {
                var scaler = new StandardScaler<double>();
                return new PreparedFold<double, Matrix<double>, Vector<double>>(
                    scaler.FitTransform(features), targets, scaler.Transform);
            },
            new TrainingRowData<double, Matrix<double>, Vector<double>> { SampleWeights = weights });

        Assert.Equal(4, result.FoldResults.Count);
        foreach (var fold in result.FoldResults)
        {
            int[] training = fold.TrainingIndices ?? throw new InvalidOperationException("No training rows.");
            int[] heldOut = fold.ValidationIndices ?? throw new InvalidOperationException("No held-out rows.");
            var scaler = new StandardScaler<double>();
            var weighted = new RidgeRegression<double>();
            weighted.Train(scaler.FitTransform(Select(x, training)), Select(y, training), Select(weights, training));
            var expected = weighted.Predict(scaler.Transform(Select(x, heldOut)));
            var unweighted = new RidgeRegression<double>();
            unweighted.Train(scaler.Transform(Select(x, training)), Select(y, training));
            Assert.NotEqual(unweighted.Intercept, weighted.Intercept, 6);
            for (int i = 0; i < heldOut.Length; i++) Assert.Equal(expected[i], fold.PredictedValues[i], 8);
        }
    }

    [Fact]
    public void RowData_IsRefused_WhenThePreparationChangesTheRows()
    {
        var (x, y) = Data();
        var model = new RidgeRegression<double>();
        Assert.Throws<ArgumentException>(() => CrossValidatorBase<double, Matrix<double>, Vector<double>>.Validate(
            KFold(4), model, x, y, new NormalOptimizer<double, Matrix<double>, Vector<double>>(model),
            (features, targets) =>
            {
                int[] kept = Enumerable.Range(0, targets.Length - 1).ToArray();
                return new PreparedFold<double, Matrix<double>, Vector<double>>(Select(features, kept), Select(targets, kept));
            },
            new TrainingRowData<double, Matrix<double>, Vector<double>>
            {
                SampleWeights = new Vector<double>(Enumerable.Repeat(1.0, Rows).ToArray()),
            }));
    }

    [Fact(Timeout = 120000)]
    public async Task Augmentation_ChangesTheTrainingRowsOfAFoldOnly()
    {
        var (x, y) = Data();
        var augmentation = new AugmentationConfig();
        augmentation.SetCustomAugmenter(new FeatureNoise<double>(noiseStdDev: 1.0, probability: 1.0));
        var augmented = await Builder().ConfigureAugmentation(augmentation).ConfigureCrossValidation(KFold(4)).BuildAsync(x, y);
        var plain = await Builder().ConfigureCrossValidation(KFold(4)).BuildAsync(x, y);

        var folds = augmented.CrossValidationResult?.FoldResults ?? throw new InvalidOperationException("No folds.");
        var plainFolds = plain.CrossValidationResult?.FoldResults ?? throw new InvalidOperationException("No folds.");
        Assert.Equal(4, folds.Count);
        CheckFolds(folds, x, y, scaledTargets: false);
        for (int fold = 0; fold < 4; fold++)
        {
            Assert.NotEqual(plainFolds[fold].PredictedValues.ToArray(), folds[fold].PredictedValues.ToArray());
        }
    }

    private sealed class OwnValidator : ICrossValidator<double, Matrix<double>, Vector<double>>
    {
        public CrossValidationResult<double, Matrix<double>, Vector<double>> Validate(
            IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> X, Vector<double> y,
            IOptimizer<double, Matrix<double>, Vector<double>> optimizer,
            TrainingRowData<double, Matrix<double>, Vector<double>>? rowData = null)
            => KFold(2).Validate(model, X, y, optimizer, rowData);
    }

    [Fact(Timeout = 120000)]
    public async Task AValidatorThatCannotPrepareFolds_StopsTheBuild()
    {
        var (x, y) = Data();
        var refused = await Assert.ThrowsAsync<InvalidOperationException>(
            () => Builder().ConfigureCrossValidation(new OwnValidator()).BuildAsync(x, y));
        Assert.IsType<NotSupportedException>(refused.InnerException);

        var plain = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigureCrossValidation(new OwnValidator()).BuildAsync(x, y);
        Assert.NotNull(plain.CrossValidationResult);
    }
}

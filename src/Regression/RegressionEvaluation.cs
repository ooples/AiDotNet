namespace AiDotNet.Regression;

/// <summary>
/// Builds the <see cref="ModelEvaluationData{T, TInput, TOutput}"/> that fitness calculators and fit detectors read,
/// from one set of predictions, for regressions that score a model on a single data set.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal static class RegressionEvaluation<T>
{
    /// <summary>
    /// Evaluation data for <paramref name="predictions"/> against <paramref name="targets"/> on
    /// <paramref name="inputs"/>, used as the training, validation and test set alike.
    /// </summary>
    public static ModelEvaluationData<T, Matrix<T>, Vector<T>> Evaluate(Vector<T> predictions, Matrix<T> inputs, Vector<T> targets)
    {
        var errorStats = new ErrorStats<T>(new ErrorStatsInputs<T>
        {
            Actual = targets,
            Predicted = predictions,
            FeatureCount = inputs.Columns,
            PredictionType = PredictionType.Regression
        });
        var actualBasicStats = new BasicStats<T>(new BasicStatsInputs<T> { Values = targets });
        var predictedBasicStats = new BasicStats<T>(new BasicStatsInputs<T> { Values = predictions });
        var predictionStats = new PredictionStats<T>(new PredictionStatsInputs<T>
        {
            Actual = targets,
            Predicted = predictions,
            NumberOfParameters = inputs.Columns,
            PredictionType = PredictionType.Regression
        });
        var dataSetStats = new DataSetStats<T, Matrix<T>, Vector<T>>
        {
            ErrorStats = errorStats,
            ActualBasicStats = actualBasicStats,
            PredictedBasicStats = predictedBasicStats,
            PredictionStats = predictionStats,
            Features = inputs,
            Actual = targets,
            Predicted = predictions,
            IsDataProvided = true
        };
        var modelStats = new ModelStats<T, Matrix<T>, Vector<T>>(new ModelStatsInputs<T, Matrix<T>, Vector<T>>
        {
            XMatrix = inputs,
            FeatureCount = inputs.Columns,
            Actual = targets,
            Predicted = predictions
        });

        return new ModelEvaluationData<T, Matrix<T>, Vector<T>>
        {
            TrainingSet = dataSetStats,
            ValidationSet = dataSetStats,
            TestSet = dataSetStats,
            ModelStats = modelStats
        };
    }
}

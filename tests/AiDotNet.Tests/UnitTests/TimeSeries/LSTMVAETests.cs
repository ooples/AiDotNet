using AiDotNet.TimeSeries.AnomalyDetection;
using Xunit;
using System.Threading.Tasks;
using System.Reflection;
using System.Collections.Generic;
using System.Linq;
using System.Threading;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Unit tests for LSTMVAE (LSTM Variational Autoencoder for Anomaly Detection).
/// </summary>
public class LSTMVAETests
{
    #region Constructor Tests

    [Fact(Timeout = 60000)]
    public async Task Constructor_WithDefaultOptions_CreatesValidModel()
    {
        var model = new LSTMVAE<double>();

        Assert.NotNull(model);
    }

    [Fact(Timeout = 60000)]
    public async Task Constructor_WithCustomOptions_CreatesValidModel()
    {
        var options = new LSTMVAEOptions<double>
        {
            WindowSize = 30,
            LatentDim = 16,
            HiddenSize = 32,
            LearningRate = 0.001,
            Epochs = 10,
            BatchSize = 16
        };

        var model = new LSTMVAE<double>(options);

        Assert.NotNull(model);
    }

    #endregion

    #region Training Tests

    [Fact(Timeout = 60000)]
    public async Task Train_WithValidData_CompletesWithoutError()
    {
        var options = new LSTMVAEOptions<double>
        {
            WindowSize = 8,
            LatentDim = 4,
            HiddenSize = 8,
            LearningRate = 0.001,
            Epochs = 2,
            BatchSize = 2
        };

        var model = new LSTMVAE<double>(options);
        var trainingData = GenerateSyntheticData(50, options.WindowSize);

        var exception = Record.Exception(() => model.Train(trainingData.inputs, trainingData.targets));

        Assert.Null(exception);
    }

    [Fact(Timeout = 60000)]
    public async Task Train_WithMinimalData_CompletesWithoutError()
    {
        var options = new LSTMVAEOptions<double>
        {
            WindowSize = 4,
            LatentDim = 2,
            HiddenSize = 4,
            LearningRate = 0.001,
            Epochs = 1,
            BatchSize = 1
        };

        var model = new LSTMVAE<double>(options);
        var trainingData = GenerateSyntheticData(20, options.WindowSize);

        var exception = Record.Exception(() => model.Train(trainingData.inputs, trainingData.targets));

        Assert.Null(exception);
    }

    [Fact(Timeout = 60000)]
    public async Task Train_WithExtremeEncoderLogVariance_KeepsParametersFinite()
    {
        await Task.Yield();
        var options = new LSTMVAEOptions<double>
        {
            WindowSize = 2,
            LatentDim = 1,
            HiddenSize = 2,
            LearningRate = 1e-6,
            KLWeight = 0.001,
            Epochs = 1,
            BatchSize = 1,
        };
        var model = new LSTMVAE<double>(options);

        // Put the encoder in the state that motivated the clamp: raw log-variance is far beyond
        // double's exp range. The forward already clamps this value; the regression is that the KL
        // gradient must use the same bounded variance instead of evaluating exp(1000).
        var encoderField = typeof(LSTMVAE<double>).GetField("_encoder", BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.NotNull(encoderField);
        object? encoderValue = encoderField.GetValue(model);
        Assert.NotNull(encoderValue);
        object encoder = encoderValue;
        FieldInfo? logVarBiasField = encoder.GetType().GetField("_logVarBias", BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.NotNull(logVarBiasField);
        var logVarBias = Assert.IsType<Tensor<double>>(logVarBiasField.GetValue(encoder));
        logVarBias[0] = 1000.0;

        string[] parameterFields = ["_inputWeights", "_hiddenWeights", "_bias", "_meanWeights", "_meanBias", "_logVarWeights", "_logVarBias"];
        var parametersBefore = new Dictionary<string, double[]>();
        foreach (string fieldName in parameterFields)
        {
            FieldInfo? parameterField = encoder.GetType().GetField(fieldName, BindingFlags.Instance | BindingFlags.NonPublic);
            Assert.NotNull(parameterField);
            var parameter = Assert.IsType<Tensor<double>>(parameterField.GetValue(encoder));
            parametersBefore[fieldName] = parameter.ToArray();
        }

        var inputs = new Matrix<double>(2, 2);
        inputs[0, 0] = 0.25;
        inputs[0, 1] = -0.5;
        inputs[1, 0] = -0.125;
        inputs[1, 1] = 0.75;
        model.Train(inputs, new Vector<double>(new[] { 0.0, 0.0 }));

        bool anyParameterMoved = false;
        foreach (string fieldName in parameterFields)
        {
            FieldInfo? parameterField = encoder.GetType().GetField(fieldName, BindingFlags.Instance | BindingFlags.NonPublic);
            Assert.NotNull(parameterField);
            var parameter = Assert.IsType<Tensor<double>>(parameterField.GetValue(encoder));
            for (int i = 0; i < parameter.Length; i++)
            {
                Assert.True(!double.IsNaN(parameter[i]) && !double.IsInfinity(parameter[i]),
                    $"Encoder parameter {fieldName}[{i}] became non-finite after the bounded-log-variance step: {parameter[i]}.");
                anyParameterMoved |= parameter[i] != parametersBefore[fieldName][i];
            }
        }

        Assert.True(anyParameterMoved,
            "The extreme-log-variance training step stayed finite but did not update any encoder parameter.");
    }

    [Fact(Timeout = 60000)]
    public async Task Train_OneStep_UpdatesEveryEncoderAndDecoderTensor()
    {
        await Task.Yield();
        // The ELBO's gradient must reach every tensor through both recurrences: the decoder LSTM and head through
        // the reconstruction, the encoder LSTM through z = mu + exp(logVar / 2) * eps, and both heads (the mean also
        // through the KL term). A tensor left untouched by one Adam step means a broken gradient path. (This replaces
        // the checks of the former hand-written backward, which the gradient tape now computes.)
        var model = new LSTMVAE<double>(new LSTMVAEOptions<double>
        {
            WindowSize = 3,
            LatentDim = 2,
            HiddenSize = 2,
            LearningRate = 1e-3,
            KLWeight = 0.5,
            Epochs = 1,
            BatchSize = 2,
        });
        var parts = new Dictionary<string, (object Owner, string[] Fields)>
        {
            ["encoder"] = (GetPrivate(model, "_encoder"), ["_inputWeights", "_hiddenWeights", "_bias", "_meanWeights", "_meanBias", "_logVarWeights", "_logVarBias"]),
            ["decoder"] = (GetPrivate(model, "_decoder"), ["_inputWeights", "_hiddenWeights", "_bias", "_outputWeights", "_outputBias"]),
        };
        var before = new Dictionary<string, double[]>();
        foreach (var part in parts)
            foreach (string field in part.Value.Fields)
                before[part.Key + field] = Assert.IsType<Tensor<double>>(GetPrivate(part.Value.Owner, field)).ToArray();

        var inputs = new Matrix<double>(new[,] { { 0.25, -0.5, 0.75 }, { -0.125, 0.75, 0.3 } });
        model.Train(inputs, new Vector<double>(new[] { 0.0, 0.0 }));

        foreach (var part in parts)
            foreach (string field in part.Value.Fields)
            {
                string name = part.Key;
                var after = Assert.IsType<Tensor<double>>(GetPrivate(part.Value.Owner, field)).ToArray();
                Assert.All(after, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
                Assert.True(!System.Linq.Enumerable.SequenceEqual(after, before[name + field]),
                    $"One training step left the {name} tensor {field} unchanged: no gradient reached it.");
            }
    }

    private static object GetPrivate(object owner, string name)
    {
        var field = owner.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.NotNull(field);
        var value = field.GetValue(owner);
        Assert.NotNull(value);
        return value;
    }
    #endregion

    #region Prediction Tests

    [Fact(Timeout = 60000)]
    public async Task PredictSingle_AfterTraining_ReturnsFiniteValue()
    {
        var options = new LSTMVAEOptions<double>
        {
            WindowSize = 8,
            LatentDim = 4,
            HiddenSize = 8,
            LearningRate = 0.001,
            Epochs = 2,
            BatchSize = 2
        };

        var model = new LSTMVAE<double>(options);
        var trainingData = GenerateSyntheticData(50, options.WindowSize);
        model.Train(trainingData.inputs, trainingData.targets);

        var input = new Vector<double>(options.WindowSize);
        for (int i = 0; i < options.WindowSize; i++)
        {
            input[i] = Math.Sin(2 * Math.PI * i / 10);
        }

        var prediction = model.PredictSingle(input);

        Assert.False(double.IsNaN(prediction), "Prediction is NaN");
        Assert.False(double.IsInfinity(prediction), "Prediction is Infinity");
    }

    [Fact(Timeout = 60000)]
    public async Task Predict_WithMatrix_ReturnsValidPredictions()
    {
        var options = new LSTMVAEOptions<double>
        {
            WindowSize = 8,
            LatentDim = 4,
            HiddenSize = 8,
            LearningRate = 0.001,
            Epochs = 2,
            BatchSize = 2
        };

        var model = new LSTMVAE<double>(options);
        var trainingData = GenerateSyntheticData(50, options.WindowSize);
        model.Train(trainingData.inputs, trainingData.targets);

        var inputMatrix = new Matrix<double>(1, options.WindowSize);
        for (int i = 0; i < options.WindowSize; i++)
        {
            inputMatrix[0, i] = i * 0.1;
        }

        var predictions = model.Predict(inputMatrix);

        Assert.NotNull(predictions);
        Assert.True(predictions.Length > 0);
    }

    #endregion

    #region Anomaly Detection Tests

    [Fact(Timeout = 60000)]
    public async Task DetectAnomalies_AfterTraining_ReturnsValidResults()
    {
        var options = new LSTMVAEOptions<double>
        {
            WindowSize = 8,
            LatentDim = 4,
            HiddenSize = 8,
            LearningRate = 0.001,
            Epochs = 2,
            BatchSize = 2
        };

        var model = new LSTMVAE<double>(options);
        var trainingData = GenerateSyntheticData(50, options.WindowSize);
        model.Train(trainingData.inputs, trainingData.targets);

        // Create test data matrix
        var testData = new Matrix<double>(5, options.WindowSize);
        for (int i = 0; i < 5; i++)
        {
            for (int j = 0; j < options.WindowSize; j++)
            {
                testData[i, j] = Math.Sin(2 * Math.PI * (i + j) / 10);
            }
        }

        var anomalies = model.DetectAnomalies(testData);

        Assert.NotNull(anomalies);
        Assert.Equal(testData.Rows, anomalies.Length);
    }

    [Fact(Timeout = 60000)]
    public async Task ComputeAnomalyScores_AfterTraining_ReturnsNonNegativeValues()
    {
        var options = new LSTMVAEOptions<double>
        {
            WindowSize = 8,
            LatentDim = 4,
            HiddenSize = 8,
            LearningRate = 0.001,
            Epochs = 2,
            BatchSize = 2
        };

        var model = new LSTMVAE<double>(options);
        var trainingData = GenerateSyntheticData(50, options.WindowSize);
        model.Train(trainingData.inputs, trainingData.targets);

        // Create test data matrix
        var testData = new Matrix<double>(5, options.WindowSize);
        for (int i = 0; i < 5; i++)
        {
            for (int j = 0; j < options.WindowSize; j++)
            {
                testData[i, j] = Math.Sin(2 * Math.PI * (i + j) / 10);
            }
        }

        var scores = model.ComputeAnomalyScores(testData);

        Assert.NotNull(scores);
        Assert.Equal(testData.Rows, scores.Length);

        // Reconstruction errors should be non-negative
        foreach (var score in scores)
        {
            Assert.True(score >= 0, "Anomaly score should be non-negative");
        }
    }

    #endregion

    #region Serialization Tests

    [Fact(Timeout = 60000)]
    public async Task Serialize_AndDeserialize_PreservesModel()
    {
        var options = new LSTMVAEOptions<double>
        {
            WindowSize = 8,
            LatentDim = 4,
            HiddenSize = 8,
            LearningRate = 0.001,
            Epochs = 2,
            BatchSize = 2
        };

        var model = new LSTMVAE<double>(options);
        var trainingData = GenerateSyntheticData(50, options.WindowSize);
        model.Train(trainingData.inputs, trainingData.targets);

        var serialized = model.Serialize();
        Assert.NotNull(serialized);
        Assert.NotEmpty(serialized);

        var deserializedModel = new LSTMVAE<double>(options);
        deserializedModel.Deserialize(serialized);

        var input = new Vector<double>(options.WindowSize);
        for (int i = 0; i < options.WindowSize; i++)
        {
            input[i] = i * 0.1;
        }

        var originalPrediction = model.PredictSingle(input);
        var deserializedPrediction = deserializedModel.PredictSingle(input);

        Assert.Equal(originalPrediction, deserializedPrediction, 6);
    }

    #endregion

    #region Float Type Tests

    [Fact(Timeout = 60000)]
    public async Task Constructor_WithFloatType_CreatesValidModel()
    {
        var options = new LSTMVAEOptions<float>
        {
            WindowSize = 8,
            LatentDim = 4,
            HiddenSize = 8,
            LearningRate = 0.001,
            Epochs = 2,
            BatchSize = 2
        };

        var model = new LSTMVAE<float>(options);

        Assert.NotNull(model);
    }

    #endregion

    #region Training Lifecycle Tests

    private static LSTMVAEOptions<double> SmallOptions(int epochs = 2) => new()
    {
        WindowSize = 3,
        LatentDim = 2,
        HiddenSize = 2,
        LearningRate = 1e-2,
        KLWeight = 0.5,
        Epochs = epochs,
        BatchSize = 3,
    };

    // Seven rows of two values: shorter than WindowSize 3, so every window is zero-padded, and three batches (3, 3, 1).
    private static Matrix<double> ShortRows() => new(new[,]
    {
        { 0.25, -0.5 }, { -0.125, 0.75 }, { 0.6, 0.1 }, { -0.9, 0.4 }, { 0.3, 0.3 }, { 1.1, -0.7 }, { -0.2, -0.6 },
    });

    private static double Threshold(LSTMVAE<double> model)
        => (double)model.GetModelMetadata().AdditionalInfo["ReconstructionThreshold"];

    // The threshold DetectAnomalies is meant to use: the 95th percentile of the training rows' own scores.
    private static double ExpectedThreshold(LSTMVAE<double> model, Matrix<double> rows)
    {
        var scores = model.ComputeAnomalyScores(rows).ToArray().OrderBy(s => s).ToArray();
        return scores[Math.Min((int)(0.95 * scores.Length), scores.Length - 1)];
    }

    [Fact(Timeout = 60000)]
    public async Task Train_PaddedWindowsOverSeveralBatches_CalibratesOnTheTrueWindows()
    {
        await Task.Yield();
        // The padded window tensor was built inside the training arena, which the first step's tape resets: later
        // batches and the threshold calibration could read recycled memory. Calibrated on the true windows, the
        // threshold is exactly the percentile of the rows' own scores under the final weights.
        var model = new LSTMVAE<double>(SmallOptions());
        var rows = ShortRows();
        model.Train(rows, new Vector<double>(rows.Rows));

        double threshold = Threshold(model);
        Assert.True(threshold > 0.0 && !double.IsInfinity(threshold));
        Assert.Equal(ExpectedThreshold(model, rows), threshold, 1e-12);
    }

    [Fact(Timeout = 60000)]
    public async Task Train_CallbackStop_StillCalibratesTheThreshold()
    {
        await Task.Yield();
        // A callback (or patience) stop is not a cancellation: the weights reached are kept and calibrated.
        var model = new LSTMVAE<double>(SmallOptions(epochs: 5));
        model.TrainingEpochCallback = _ => false;
        var rows = ShortRows();
        model.Train(rows, new Vector<double>(rows.Rows));

        Assert.Contains("callback", model.TrainingStopReason ?? string.Empty);
        Assert.Equal(ExpectedThreshold(model, rows), Threshold(model), 1e-12);
    }

    [Fact(Timeout = 60000)]
    public async Task Train_CancelledMidRun_RestoresThePreviousDetector()
    {
        await Task.Yield();
        // Cancelled during the run, the model must not keep partially updated weights next to a threshold that was
        // calibrated for other weights: it rolls back to the detector the run started from, weights and threshold.
        var model = new LSTMVAE<double>(SmallOptions());
        var rows = ShortRows();
        model.Train(rows, new Vector<double>(rows.Rows));
        var weightsBefore = model.GetParameters().ToArray();
        double thresholdBefore = Threshold(model);

        using var cts = new CancellationTokenSource();
        model.TrainingEpochCallback = _ =>
        {
            cts.Cancel();
            return true;
        };
        var shifted = new Matrix<double>(new[,] { { 2.0, -3.0 }, { 4.0, 1.0 }, { -2.5, 3.5 } });
        model.Train(shifted, new Vector<double>(shifted.Rows), cts.Token);

        Assert.Contains("cancellation", model.TrainingStopReason ?? string.Empty);
        Assert.Equal(weightsBefore, model.GetParameters().ToArray());
        Assert.Equal(thresholdBefore, Threshold(model));
    }

    [Fact(Timeout = 60000)]
    public async Task Train_MatrixWithNoColumns_IsRejected_OneColumnIsValid()
    {
        await Task.Yield();
        var model = new LSTMVAE<double>(SmallOptions(epochs: 1));
        // No observed value per window: the reconstruction mean would be over zero values.
        Assert.Throws<ArgumentException>(() => model.Train(new Matrix<double>(2, 0), new Vector<double>(2)));

        var oneColumn = new Matrix<double>(new[,] { { 0.4 }, { -0.3 }, { 0.8 } });
        model.Train(oneColumn, new Vector<double>(3));
        Assert.Equal(ExpectedThreshold(model, oneColumn), Threshold(model), 1e-12);
    }

    [Fact(Timeout = 60000)]
    public async Task Deserialize_TrainedCheckpointWithoutTheStateFormat_IsRefused()
    {
        await Task.Yield();
        // A checkpoint saved before the stacked-gate encoder: its encoder slots no longer match and would be skipped,
        // leaving freshly initialized gates in a model that reports itself trained.
        var model = new LSTMVAE<double>(SmallOptions(epochs: 1));
        var rows = ShortRows();
        model.Train(rows, new Vector<double>(rows.Rows));
        byte[] current = model.Serialize();
        Assert.Null(Record.Exception(() => new LSTMVAE<double>(SmallOptions(epochs: 1)).Deserialize(current)));

        byte[] legacy = NHiTSModelExactAnswerTests.WithoutStateFormat(
            current, LSTMVAE<double>.StateFormatMarker, LSTMVAE<double>.CurrentStateFormat);
        var ex = Assert.Throws<InvalidOperationException>(() => new LSTMVAE<double>(SmallOptions(epochs: 1)).Deserialize(legacy));
        var inner = Assert.IsType<System.IO.InvalidDataException>(ex.InnerException);
        Assert.Contains("Retrain", inner.Message);
    }

    #endregion

    #region Helper Methods

    private static (Matrix<double> inputs, Vector<double> targets) GenerateSyntheticData(int numSamples, int windowSize)
    {
        var inputs = new Matrix<double>(numSamples, windowSize);
        var targets = new Vector<double>(numSamples);

        for (int i = 0; i < numSamples; i++)
        {
            double baseValue = i * 0.1;
            for (int j = 0; j < windowSize; j++)
            {
                inputs[i, j] = Math.Sin(2 * Math.PI * (baseValue + j) / 10) + 0.1 * (j % 3);
            }
            // Target is the next value after the window
            targets[i] = Math.Sin(2 * Math.PI * (baseValue + windowSize) / 10) + 0.1 * (windowSize % 3);
        }

        return (inputs, targets);
    }

    #endregion
}

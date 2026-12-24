using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements an ARMA (AutoRegressive Moving Average) model for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double, decimal).</typeparam>
/// <remarks>
/// <para>
/// ARMA models combine two components to forecast time series data:
/// - AR (AutoRegressive): Uses the relationship between an observation and a number of lagged observations
/// - MA (Moving Average): Uses the relationship between an observation and residual errors from moving average model
/// </para>
/// 
/// <para>
/// For Beginners:
/// The ARMA model is a popular method for analyzing and forecasting time series data
/// (data collected over time, like daily temperatures, stock prices, or monthly sales).
/// 
/// Think of ARMA as combining two different approaches:
/// 1. AutoRegressive (AR): This component predicts future values based on past values.
///    For example, tomorrow's temperature might be related to today's temperature.
///    If it's hot today, it's likely to be hot tomorrow as well.
/// 
/// 2. Moving Average (MA): This component predicts future values based on past prediction errors.
///    For example, if we consistently underestimate temperature, the MA component
///    helps adjust our future predictions upward.
/// 
/// The model has two key parameters:
/// - p: The AR order - how many past values to consider
/// - q: The MA order - how many past prediction errors to consider
/// 
/// Unlike ARIMA, ARMA doesn't include the differencing (I) component, so it works
/// best with time series data that is already stationary (doesn't have strong trends).
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var inputMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create an ARMA(2,1) model combining AR and MA components
/// var options = new ARMAOptions&lt;double&gt; { AROrder = 2, MAOrder = 1 };
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ARMAModel&lt;double&gt;(options))
///     .Build(trainingMatrix, trainingLabels);
/// Vector&lt;double&gt; forecast = result.Predict(inputMatrix);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Time Series Analysis: Forecasting and Control", "https://doi.org/10.1002/9781118619193", Year = 1970, Authors = "George E. P. Box, Gwilym M. Jenkins")]
public partial class ARMAModel<T> : TimeSeriesModelBase<T>
{
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public ARMAModel()
        : this(new ARMAOptions<T>())
    {
    }

    /// <summary>
    /// Coefficients for the autoregressive (AR) component of the model.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// These coefficients determine how much each past value influences the prediction.
    /// For example, if the coefficient for yesterday's value is 0.7, it means yesterday's
    /// value has a strong influence on today's prediction.
    /// 
    /// These values are determined during training to best fit your historical data.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _arCoefficients;

    /// <summary>
    /// Coefficients for the moving average (MA) component of the model.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// These coefficients determine how much each past prediction error influences the prediction.
    /// They help the model learn from its mistakes. For example, if the model consistently
    /// underpredicts, these coefficients help correct that bias.
    /// 
    /// These values are determined during training to best fit your historical data.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _maCoefficients;

    /// <summary>
    /// The number of past observations to consider (the AR order).
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This determines how far back in time the model looks when considering past values.
    /// For example, an AR order of 3 means the model considers values from the past 3 time periods.
    /// 
    /// If you're working with daily data, AR order = 7 means the model will look at data from the past week.
    /// </remarks>
    private int _arOrder;

    /// <summary>
    /// The number of past prediction errors to consider (the MA order).
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This determines how far back in time the model looks when considering past prediction errors.
    /// For example, an MA order of 2 means the model considers prediction errors from the past 2 time periods.
    /// 
    /// Higher values can help the model adjust to systematic errors in prediction but may
    /// also lead to overfitting if set too high.
    /// </remarks>
    private int _maOrder;

    /// <summary>
    /// The maximum number of iterations for the training algorithm.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This sets a limit on how many attempts the model makes to improve its coefficients.
    /// 
    /// If the model hasn't converged (found a stable solution) after this many iterations,
    /// it will stop anyway. This prevents the training from running indefinitely.
    /// 
    /// Higher values give the model more chances to improve but increase training time.
    /// </remarks>
    private readonly int _maxIterations;

    /// <summary>
    /// The convergence threshold for training.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This determines how small the changes to the model coefficients need to be
    /// before training stops.
    /// 
    /// When adjustments to coefficients become smaller than this value, the model
    /// is considered "good enough" and training finishes.
    /// 
    /// Smaller values may lead to more precise models but require more training time.
    /// </remarks>
    private readonly double _tolerance;

    /// <summary>
    /// The time series values used during training. Stored for producing in-sample predictions.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trainedSeries;

    /// <summary>
    /// The residuals (prediction errors) from training. Stored for the MA component during prediction.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trainedResiduals;

    // Loaded from a file of 0.237.1 or earlier: predicts as that version did, until it is trained again.
    private bool _predictsAsSaved;

    /// <summary>
    /// Creates a new ARMA model with the specified options.
    /// </summary>
    /// <param name="options">Options for the ARMA model, including AR order, MA order, and training parameters.</param>
    /// <remarks>
    /// For Beginners:
    /// This constructor creates a new ARMA model. You need to provide options to customize the model:
    /// 
    /// - AROrder: How many past values to consider (like using yesterday and the day before to predict today)
    /// - MAOrder: How many past prediction errors to consider
    /// - MaxIterations: The maximum number of training attempts
    /// - Tolerance: How precise the model needs to be before training stops
    /// 
    /// Choosing good values for these options depends on your specific data and requirements.
    /// </remarks>
    public ARMAModel(ARMAOptions<T> options) : base(options)
    {
        _arOrder = options.AROrder;
        _maOrder = options.MAOrder;
        _maxIterations = options.MaxIterations;
        _tolerance = options.Tolerance;
        _arCoefficients = Vector<T>.Empty();
        _maCoefficients = Vector<T>.Empty();
        _trainedSeries = Vector<T>.Empty();
        _trainedResiduals = Vector<T>.Empty();
    }

    /// <summary>
    /// Makes predictions using the trained ARMA model.
    /// </summary>
    /// <param name="input">Input matrix for prediction (typically just time indices for future periods).</param>
    /// <returns>A vector of predicted values.</returns>
    /// <remarks>
    /// For Beginners:
    /// This method uses the trained ARMA model to forecast future values.
    /// 
    /// For each time point in the input, it calls the prediction helper method to generate
    /// a forecast based on:
    /// 1. The AR component (effect of past values)
    /// 2. The MA component (effect of past prediction errors)
    /// 
    /// The result is a vector of predicted values, one for each time point in the input.
    /// 
    /// Note: For pure time series forecasting, the input parameter might just indicate
    /// how many future periods to predict.
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (_trainedSeries.Length == 0)
        {
            throw new InvalidOperationException(
                "Model has not been trained. Call Train() before Predict().");
        }

        if (input is null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        if (_predictsAsSaved) return PredictAsSaved(input.Rows);

        // Each row asks about a time: its own time index when training was given one, otherwise its row number.
        // A time inside training gets the one-step prediction from the observations before it; a time past the
        // end gets the forecast that many steps ahead. Either is the fitted baseline at that time plus what the
        // ARMA recursion makes of the deviations from it.
        int[] positions = TimePositions(input);
        double[] values = ArimaEstimation.PredictAt(
            CurrentFit(), NoDifferencing, WithoutBaseline(ArimaEstimation.ToDoubles(_trainedSeries)), positions, exact: true);
        for (int i = 0; i < values.Length; i++) values[i] += DeterministicBaselineAt(positions[i]);
        return ArimaEstimation.ToVector<T>(values);
    }

    /// <summary>
    /// Evaluates the model's performance on test data.
    /// </summary>
    /// <param name="xTest">Feature matrix for testing.</param>
    /// <param name="yTest">Actual target values for testing.</param>
    /// <returns>A dictionary of evaluation metrics (MSE, RMSE, MAE, MAPE).</returns>
    /// <remarks>
    /// For Beginners:
    /// This method measures how well the model performs by comparing its predictions
    /// against actual values from a test dataset.
    /// 
    /// It calculates several common error metrics:
    /// - MSE (Mean Squared Error): Average of squared differences between predictions and actual values.
    ///   Lower is better, but squares the errors, so large errors have a bigger impact.
    /// 
    /// - RMSE (Root Mean Squared Error): Square root of MSE, which gives errors in the same units as the original data.
    ///   For example, if your data is in dollars, RMSE is also in dollars.
    /// 
    /// - MAE (Mean Absolute Error): Average of absolute differences between predictions and actual values.
    ///   Easier to interpret than MSE and treats all sizes of errors equally.
    /// 
    /// - MAPE (Mean Absolute Percentage Error): Average of percentage differences between predictions and actual values.
    ///   Useful for understanding the relative size of errors compared to the actual values.
    /// 
    /// Lower values for all these metrics indicate better performance.
    /// </remarks>
    public override Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        Vector<T> predictions = Predict(xTest);
        Dictionary<string, T> metrics = new()
        {
            ["MSE"] = StatisticsHelper<T>.CalculateMeanSquaredError(yTest, predictions),
            ["RMSE"] = StatisticsHelper<T>.CalculateRootMeanSquaredError(yTest, predictions),
            ["MAE"] = StatisticsHelper<T>.CalculateMeanAbsoluteError(yTest, predictions),
            ["MAPE"] = StatisticsHelper<T>.CalculateMeanAbsolutePercentageError(yTest, predictions)
        };

        return metrics;
    }

    /// <summary>
    /// Serializes the model's state to a binary stream.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <remarks>
    /// For Beginners:
    /// This protected method saves the model's internal state to a file or stream.
    /// 
    /// Serialization allows you to:
    /// 1. Save a trained model to disk
    /// 2. Load it later without having to retrain
    /// 3. Share the model with others
    /// 
    /// The method saves the essential components of the model:
    /// - The AR and MA orders (how many coefficients)
    /// - The AR coefficients (how past values affect predictions)
    /// - The MA coefficients (how past errors affect predictions)
    /// 
    /// This allows the model to be fully reconstructed later.
    /// </remarks>


    /// <summary>
    /// Deserializes the model's state from a binary stream.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <remarks>
    /// For Beginners:
    /// This protected method loads a previously saved model from a file or stream.
    /// 
    /// Deserialization allows you to:
    /// 1. Load a previously trained model
    /// 2. Use it immediately without retraining
    /// 3. Apply the exact same model to new data
    /// 
    /// The method loads:
    /// - The AR and MA orders (how many coefficients)
    /// - The AR coefficients (how past values affect predictions)
    /// - The MA coefficients (how past errors affect predictions)
    /// 
    /// After deserialization, the model is ready to make predictions as if it had just been trained.
    /// </remarks>


    /// <summary>
    /// Creates a new instance of the ARMA model with the same options.
    /// </summary>
    /// <returns>A new instance of the ARMA model.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new, uninitialized instance of the ARMA model with the same configuration options.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a fresh copy of the model with the same settings.
    /// 
    /// Think of this like creating a new blank notebook with the same paper quality, size, and number of pages
    /// as another notebook, but without copying any of the written content.
    /// 
    /// This is used internally by the framework to create new model instances when needed,
    /// such as when cloning a model or creating ensemble models.
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        return new ARMAModel<T>((ARMAOptions<T>)Options);
    }

    /// <summary>
    /// Gets metadata about the trained model, including its type, coefficients, and configuration.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method provides comprehensive information about the model, including its type, parameters, coefficients,
    /// and serialized state. This metadata can be used for model inspection, selection, or persistence.
    /// </para>
    /// <para><b>For Beginners:</b> This method returns a complete description of your trained model.
    /// 
    /// The metadata includes:
    /// - The type of model (ARMA in this case)
    /// - The trained coefficients that determine predictions
    /// - The configuration options you specified when creating the model
    /// - A serialized version of the entire model that can be saved
    /// 
    /// This is useful for:
    /// - Comparing different models to choose the best one
    /// - Documenting what model was used for a particular analysis
    /// - Saving model details for future reference
    /// 
    /// Think of it like creating a detailed ID card for your model that contains
    /// all the important information about how it works and was configured.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var armaOptions = (ARMAOptions<T>)Options;
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                // Include the actual model state variables
                { "ARCoefficients", _arCoefficients.Clone() },
                { "MACoefficients", _maCoefficients.Clone() },
            
                // Include model configuration as well
                { "AROrder", armaOptions.AROrder },
                { "MAOrder", armaOptions.MAOrder },
                { "MaxIterations", armaOptions.MaxIterations },
                { "Tolerance", armaOptions.Tolerance }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
        return metadata;
    }

    /// <summary>
    /// Predicts future values based on a history of time series data.
    /// </summary>
    /// <param name="history">The historical time series data.</param>
    /// <param name="horizon">The number of future periods to predict.</param>
    /// <returns>A vector of predicted values for future periods.</returns>
    /// <remarks>
    /// <para>
    /// This method generates forecasts for future time periods based on the trained model and historical data.
    /// It uses a rolling prediction approach where each prediction becomes part of the history for subsequent predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This method forecasts future values based on past data.
    /// 
    /// Given:
    /// - A series of past observations (the "history")
    /// - The number of future periods to predict (the "horizon")
    /// 
    /// This method:
    /// 1. Uses the model to predict the next value after the history
    /// 2. Adds that prediction to the extended history
    /// 3. Uses the extended history to predict the next value
    /// 4. Repeats until it has made predictions for the entire horizon
    /// 
    /// For example, if you have sales data for Jan-Jun and want to predict Jul-Sep (horizon=3),
    /// this method will predict Jul, then use Jan-Jul to predict Aug, then use Jan-Aug to predict Sep.
    /// 
    /// This approach is common in time series forecasting as it allows each prediction to build on previous predictions.
    /// </para>
    /// </remarks>
    public override Vector<T> Forecast(Vector<T> history, int horizon)
    {
        if (horizon <= 0)
        {
            throw new ArgumentException("Forecast horizon must be greater than zero.", nameof(horizon));
        }

        if (history is null)
        {
            throw new ArgumentNullException(nameof(history));
        }

        if (!IsTrained)
        {
            throw new InvalidOperationException("Model must be trained before making forecasts.");
        }

        // The history is taken to start where training started. Its deviations from the fitted baseline are
        // carried forward by the ARMA recursion, with the innovations the history itself implies (the stored
        // training innovations belong to the training series, and unknown future ones are zero), and the
        // baseline at each future time is added back. This used to run the recursion on the raw history without
        // removing the mean or adding it back, so every forecast decayed toward zero.
        double[] deviations = WithoutBaseline(ArimaEstimation.ToDoubles(history));
        double[] forecast = ArimaEstimation.ForecastSeries(CurrentFit(), NoDifferencing, deviations, ArimaEstimation.EnsureHorizon(horizon), exact: true);
        for (int h = 0; h < forecast.Length; h++) forecast[h] += DeterministicBaselineAt(history.Length + h);
        return ArimaEstimation.ToVector<T>(forecast);
    }

    /// <summary>
    /// Returns a string representation of the ARMA model.
    /// </summary>
    /// <returns>A string describing the model and its parameters.</returns>
    /// <remarks>
    /// <para>
    /// This method provides a human-readable description of the ARMA model, including its orders and coefficients.
    /// </para>
    /// <para><b>For Beginners:</b> This method gives you a text description of your model.
    /// 
    /// The returned string includes:
    /// - The type of model (ARMA)
    /// - The AR and MA orders (how many past values and errors the model uses)
    /// - The actual coefficient values (if the model has been trained)
    /// 
    /// This is useful for printing or logging model details, or for quickly seeing
    /// the structure of the model without examining all its properties individually.
    /// </para>
    /// </remarks>
    public override string ToString()
    {
        StringBuilder sb = new StringBuilder();
        sb.AppendLine($"ARMA({_arOrder},{_maOrder}) Model");

        if (_arCoefficients.Length > 0)
        {
            sb.AppendLine("AR Coefficients:");
            foreach (var line in TimeSeriesEngineOps<T>.FormatCoefficients(_arCoefficients.GetSubVector(0, _arOrder), "AR"))
            {
                sb.AppendLine(line);
            }
        }

        if (_maCoefficients.Length > 0)
        {
            sb.AppendLine("MA Coefficients:");
            foreach (var line in TimeSeriesEngineOps<T>.FormatCoefficients(_maCoefficients.GetSubVector(0, _maOrder), "MA"))
            {
                sb.AppendLine(line);
            }
        }

        return sb.ToString();
    }

    /// <summary>
    /// Implements the core training algorithm for the ARMA model.
    /// </summary>
    /// <param name="x">Feature matrix (typically just time indices for ARMA models).</param>
    /// <param name="y">Target vector (the time series values to be modeled).</param>
    /// <remarks>
    /// <para>
    /// This method contains the implementation details of the training process, handling coefficient
    /// initialization, gradient calculation, and parameter updates.
    /// </para>
    /// <para><b>For Beginners:</b> This is the engine room of the training process.
    /// 
    /// While the public Train method provides a high-level interface, this method does the actual work:
    /// 1. Initializes both AR and MA coefficients for the model
    /// 2. Calculates prediction errors with the current model
    /// 3. Determines how to adjust both sets of coefficients to improve predictions
    /// 4. Updates the coefficients accordingly
    /// 5. Repeats until the improvements become very small
    /// 
    /// Think of it as the detailed step-by-step recipe that the chef follows when you order a meal.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        int startIdx = Math.Max(_arOrder, _maOrder);
        if (y.Length <= startIdx)
        {
            throw new ArgumentException(
                $"Time series length ({y.Length}) must be greater than max(AROrder, MAOrder) = {startIdx}.",
                nameof(y));
        }

        _predictsAsSaved = false;

        // The training series is kept for in-sample predictions.
        _trainedSeries = y.Clone();

        // An ARMA model describes movement around a level. The level, and a trend and seasonal levels when the
        // data has them (TimeSeriesRegressionOptions.Trend), are fitted together with the autoregressive and
        // moving-average coefficients by exact maximum likelihood (statsmodels' ARIMA(order=(p, 0, q))): the
        // baseline is profiled out by generalised least squares inside the likelihood. The Hannan-Rissanen
        // regression this used before is only a first estimate (it is where the likelihood search starts); on
        // the Nile flow it forecast about 10% away from every standard estimator, and its moving-average
        // coefficient was not even invertible. When the likelihood cannot be evaluated (too few values), the
        // conditional fit it falls back to is refined with the configured MaxIterations and Tolerance, as ARMA's
        // conditional fit always was.
        var (deviations, ar, ma) = FitBaselineWithArmaErrors(
            ArimaEstimation.ToDoubles(y), _arOrder, _maOrder, null, _maxIterations, _tolerance, refineFallback: true, out _);
        _arCoefficients = ArimaEstimation.ToVector<T>(PadTo(ar, _arOrder));
        _maCoefficients = ArimaEstimation.ToVector<T>(PadTo(ma, _maOrder));
        _trainedResiduals = ArimaEstimation.ToVector<T>(ArimaEstimation.InnovationsOf(CurrentFit(), deviations));

        // Store learned coefficients as ModelParameters for GetParameters() / serialization
        ModelParameters = Vector<T>.Concatenate(_arCoefficients, _maCoefficients);
    }

    /// <inheritdoc/>
    private protected override void ClearStateBeforeRestore()
    {
        base.ClearStateBeforeRestore();
        _predictsAsSaved = false;
    }

    /// <inheritdoc/>
    private protected override void RestoreEarlierFile()
    {
        if (_maCoefficients.Length > 0)
        {
            throw new InvalidDataException(
                SavedByEarlierVersion + "left the moving-average terms out of its forecasts. " + TrainAgain);
        }

        if (_trainedSeries.Length == 0)
        {
            throw new InvalidDataException("it does not hold the training series. " + TrainAgain);
        }

        // That version fitted the autoregression around the plain mean of the series.
        SetConstantBaseline(NumOps.ToDouble(StatisticsHelper<T>.CalculateMean(_trainedSeries)));
        _predictsAsSaved = true;
    }

    // The predictions of 0.237.1 and earlier: row i is time i of the training series, whatever the input holds, and lags
    // before the first value count as the mean.
    private Vector<T> PredictAsSaved(int rows)
    {
        double[] ar = ArimaEstimation.ToDoubles(_arCoefficients);
        List<double> deviations = WithoutBaseline(ArimaEstimation.ToDoubles(_trainedSeries)).ToList();
        int trained = deviations.Count;
        var values = new double[rows];
        for (int t = 0; t < rows; t++)
        {
            double deviation = 0.0;
            for (int lag = 1; lag <= Math.Min(ar.Length, t); lag++) deviation += ar[lag - 1] * deviations[t - lag];
            if (t >= trained) deviations.Add(deviation);
            values[t] = deviation + DeterministicBaselineAt(t);
        }

        return ArimaEstimation.ToVector<T>(values);
    }

    // The differencing polynomial of a series that is not differenced.
    private static readonly double[] NoDifferencing = { 1.0 };

    // The fitted coefficients in the form the shared ARMA recursion takes them.
    private ArmaFit CurrentFit() => new ArmaFit
    {
        ArLags = Enumerable.Range(1, _arCoefficients.Length).ToArray(),
        Ar = ArimaEstimation.ToDoubles(_arCoefficients),
        MaLags = Enumerable.Range(1, _maCoefficients.Length).ToArray(),
        Ma = ArimaEstimation.ToDoubles(_maCoefficients),
    };

    // A fit that drops a lag it could not use returns fewer coefficients than the order; the rest are zero.
    private static double[] PadTo(double[] values, int length)
    {
        if (values.Length == length)
        {
            return values;
        }

        var padded = new double[length];
        Array.Copy(values, padded, Math.Min(values.Length, length));
        return padded;
    }

    // Predict(history, horizon) is Forecast(history, horizon): PredictSingle does not take a history (it takes one feature row),
    // so the generic recursion, which hands PredictSingle the history, is not this model's history prediction.
    private protected override bool LookbackPredictIsForecast => true;

    /// <summary>
    /// Predicts a single value based on a single input vector.
    /// </summary>
    /// <param name="input">One row of the feature matrix <c>Predict</c> takes, with as many values as the training feature matrix had columns (for a model trained on a time index, the one time to predict). It is not a history of values: use <c>Forecast(history, steps)</c> for the values after a history.</param>
    /// <returns>The predicted value for that time point.</returns>
    /// <remarks>
    /// <para>
    /// This method provides a convenient way to get a prediction for a single time point without
    /// having to create a matrix with a single row.
    /// </para>
    /// <para><b>For Beginners:</b> This is a shortcut for getting just one prediction.
    /// 
    /// Instead of providing a table of inputs for multiple time periods, you can provide
    /// just one set of inputs and get back a single prediction.
    /// 
    /// For ARMA models, the input typically represents a sequence of past values. This method
    /// looks at those past values and predicts what the next value will be, based on the
    /// patterns the model learned during training.
    /// 
    /// Under the hood, it:
    /// 1. Takes your single input vector
    /// 2. Creates a small table with just one row
    /// 3. Gets a prediction using the main prediction engine
    /// 4. Returns that single prediction to you
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        // Validate input
        // One row of the time index (or features) Predict takes. The former check, at least max(p, q) values, let a
        // history through, whose first value was then read as the time to predict.
        ValidateFeatureRow(input);

        // Create a matrix with a single row
        Matrix<T> singleRowMatrix = Matrix<T>.CreateFromVector(input);

        // Use the existing Predict method
        Vector<T> predictions = Predict(singleRowMatrix);

        // Return the single prediction
        return predictions[0];
    }
}

using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements an AR (AutoRegressive) model for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double, decimal).</typeparam>
/// <remarks>
/// <para>
/// The AR model is a time series forecasting method that uses the relationship between 
/// an observation and a number of lagged observations to predict future values.
/// </para>
/// 
/// <para>
/// For Beginners:
/// The AR (AutoRegressive) model is one of the simplest and most intuitive time series
/// forecasting methods. It's similar to how we naturally predict things in everyday life.
/// 
/// Think of it this way: If you want to guess tomorrow's temperature, you might look at today's
/// temperature. If it's hot today, it's likely to be hot tomorrow. That's essentially what an
/// AR model does - it uses past values to predict future values.
/// 
/// For example, if you want to predict today's stock price, an AR model might look at the 
/// prices from the last few days. If the stock has been trending upward, the model will likely
/// predict that it continues to rise.
/// 
/// The key parameter is the "AR order" (p), which determines how many past values to consider.
/// For example:
/// - AR(1): Only looks at the previous value (yesterday to predict today)
/// - AR(2): Looks at the previous two values (yesterday and the day before to predict today)
/// - AR(7): Looks at values from the past week to make predictions
/// 
/// Unlike more complex models like ARMA or ARIMA, the AR model only contains the autoregressive
/// component and doesn't account for moving average errors or trends that require differencing.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var inputMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create an AR(3) model for univariate time series forecasting
/// var options = new ARModelOptions&lt;double&gt; { AROrder = 3 };
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ARModel&lt;double&gt;(options))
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
public partial class ARModel<T> : TimeSeriesModelBase<T>
{
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public ARModel()
        : this(new ARModelOptions<T>())
    {
    }

    /// <summary>
    /// Coefficients for the autoregressive (AR) component of the model.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// These coefficients determine how much each past value influences the prediction.
    /// 
    /// For example, if you have an AR(2) model (looking at the past 2 values):
    /// - A coefficient of 0.7 for the first lag means yesterday's value has a strong influence
    /// - A coefficient of 0.2 for the second lag means the day before yesterday has a weaker influence
    /// 
    /// Larger coefficients mean stronger influence from that time period.
    /// These values are learned during training to best fit your historical data.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _arCoefficients;

    // Mean of the training series. The AR coefficients are fitted on the de-meaned series, so every
    // prediction is mean + Σ φ_i (y[t-i] - mean) (statsmodels AutoReg / ARIMA with trend 'c').
    // InputSized = true registers the fitted intercept for generated state persistence and cloning
    // without adding a slot to the flat AR coefficient parameter vector.
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private T _seriesMean;

    /// <summary>
    /// The time series values from training, used for in-sample predictions via Predict(Matrix).
    /// </summary>
    [Buffer]
    private Vector<T> _trainedSeries;

    // The deterministic baseline is _seriesMean + _trendSlope * t + _seasonalEffects[t mod period], with t counted
    // from the first training observation. With no trend and no seasonal pattern it is the series mean alone.
    private double _trendSlope;
    private double[] _seasonalEffects = Array.Empty<double>();

    // The time index the training rows were labelled with (the first column of X), so Predict can tell which
    // time a row asks for.
    private bool _timeIndexKnown;
    private double _timeIndexStart;
    private double _timeIndexStep;

    /// <summary>
    /// The number of past observations to consider (the AR order).
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This determines how far back in time the model looks when considering past values.
    /// 
    /// For example:
    /// - AR order = 1: Only considers yesterday's value to predict today
    /// - AR order = 7: Considers values from the past week to predict today
    /// 
    /// Choosing the right AR order is important:
    /// - Too small: The model might miss important patterns
    /// - Too large: The model might overfit or become unnecessarily complex
    /// 
    /// The appropriate order often depends on the natural cycle of your data
    /// (daily, weekly, monthly, etc.).
    /// </remarks>
    private int _arOrder;

    /// <summary>
    /// The step size for gradient descent during training.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// The learning rate controls how quickly the model updates its coefficients during training.
    /// 
    /// - A small learning rate means the model takes small, cautious steps, which may
    ///   take longer to train but is less likely to overshoot the optimal solution
    /// - A large learning rate means the model takes larger steps, which may train faster
    ///   but risks overshooting and not finding the best solution
    /// 
    /// Think of it like adjusting a shower's temperature: a small learning rate is like
    /// making tiny adjustments to get exactly the right temperature, while a large learning
    /// rate is like making big adjustments that might go from too cold to too hot.
    /// </remarks>
    private readonly double _learningRate;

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
    /// Creates a new AR model with the specified options.
    /// </summary>
    /// <param name="options">Options for the AR model, including AR order and training parameters.</param>
    /// <remarks>
    /// For Beginners:
    /// This constructor creates a new AR model. You need to provide options to customize the model:
    /// 
    /// - AROrder: How many past values to consider (like using yesterday and the day before to predict today)
    /// - LearningRate: How quickly the model adjusts during training
    /// - MaxIterations: The maximum number of training attempts
    /// - Tolerance: How precise the model needs to be before training stops
    /// 
    /// Choosing good values for these options depends on your specific data and requirements.
    /// </remarks>
    public ARModel(ARModelOptions<T> options) : base(options)
    {
        _arOrder = options.AROrder;
        _learningRate = options.LearningRate;
        _maxIterations = options.MaxIterations;
        _tolerance = options.Tolerance;
        _arCoefficients = Vector<T>.Empty();
        _trainedSeries = Vector<T>.Empty();
        _seriesMean = NumOps.Zero;
    }

    /// <summary>
    /// Calculates the residuals (prediction errors) for the current model.
    /// </summary>
    /// <param name="y">The time series values.</param>
    /// <returns>A vector of residuals.</returns>
    /// <remarks>
    /// For Beginners:
    /// This private method calculates how far off the model's predictions are from the actual values.
    /// These differences (called "residuals") are used for two purposes:
    /// 
    /// 1. To evaluate how well the current model is performing
    /// 2. To improve the model by adjusting its coefficients
    /// 
    /// For each time point, the residual is calculated as:
    ///    residual = actual value - predicted value
    /// 
    /// A positive residual means the model underpredicted (predicted too low).
    /// A negative residual means the model overpredicted (predicted too high).
    /// 
    /// Ideally, residuals should be small and should not follow any pattern.
    /// </remarks>
    private Vector<T> CalculateResiduals(Vector<T> y)
    {
        // residual[t] = y[t] - Σ φ_i y[t-i-1] for t >= p; the first p entries stay zero.
        int count = y.Length - _arOrder;
        if (count <= 0)
        {
            return new Vector<T>(y.Length);
        }

        var lags = TimeSeriesEngineOps<T>.LagMatrix(y, _arOrder, _arOrder, count);
        var fitted = Engine.MatrixVectorMultiply(lags, _arCoefficients);
        return Vector<T>.Concatenate(new Vector<T>(_arOrder), Engine.Subtract(y.GetSubVector(_arOrder, count), fitted));
    }

    /// <summary>
    /// Calculates the gradients for adjusting the AR coefficients.
    /// </summary>
    /// <param name="y">The time series values.</param>
    /// <param name="residuals">The current residuals (prediction errors).</param>
    /// <returns>Gradients for the AR coefficients.</returns>
    /// <remarks>
    /// For Beginners:
    /// This private method calculates how to adjust the model's coefficients to improve predictions.
    /// 
    /// The "gradient" is the direction and amount by which to change each coefficient to
    /// reduce prediction errors. Think of it like a compass that points in the direction
    /// that will improve the model the most.
    /// 
    /// For each coefficient:
    /// - A positive gradient means decreasing the coefficient will improve the model
    /// - A negative gradient means increasing the coefficient will improve the model
    /// - A gradient near zero means the coefficient is already close to optimal
    /// 
    /// The method returns a set of gradients for adjusting coefficients that determine 
    /// how past values affect predictions.
    /// </remarks>
    private Vector<T> CalculateGradients(Vector<T> y, Vector<T> residuals)
    {
        // gradAR = Σ_t residual[t] · [y[t-1], ..., y[t-p]] = Lagsᵀ · residuals[p..].
        int count = y.Length - _arOrder;
        if (count <= 0)
        {
            return new Vector<T>(_arOrder);
        }

        var lags = TimeSeriesEngineOps<T>.LagMatrix(y, _arOrder, _arOrder, count);
        return Engine.MatrixVectorMultiply(lags.Transpose(), residuals.GetSubVector(_arOrder, count));
    }

    /// <summary>
    /// Checks if the training process has converged (reached a stable solution).
    /// </summary>
    /// <param name="gradAR">Current AR gradients.</param>
    /// <param name="prevGradAR">Previous AR gradients.</param>
    /// <returns>True if the model has converged, false otherwise.</returns>
    /// <remarks>
    /// For Beginners:
    /// This private method determines when to stop training the model.
    /// 
    /// Training stops when the adjustments to the model become very small,
    /// indicating that further training would only make minimal improvements.
    /// 
    /// The method compares current gradients to previous gradients to see
    /// how much they've changed. When the change is smaller than the tolerance
    /// value, training is considered complete.
    /// 
    /// This is like adjusting a microscope's focus - eventually, further adjustments
    /// make such a small difference that it's not worth continuing.
    /// </remarks>
    private bool CheckConvergence(Vector<T> gradAR, Vector<T> prevGradAR)
    {
        var diffARVec = (Vector<T>)Engine.Subtract(gradAR, prevGradAR);
        T diffAR = diffARVec.Norm();
        return NumOps.LessThan(diffAR, NumOps.FromDouble(_tolerance));
    }

    /// <summary>
    /// Makes predictions using the trained AR model.
    /// </summary>
    /// <param name="input">Input matrix for prediction (typically just time indices for future periods).</param>
    /// <returns>A vector of predicted values.</returns>
    /// <remarks>
    /// For Beginners:
    /// This method uses the trained AR model to forecast future values.
    /// 
    /// For each time point in the input, it calls the prediction helper method to generate
    /// a forecast based on the AR component (effect of past values).
    /// 
    /// The result is a vector of predicted values, one for each time point in the input.
    /// 
    /// Note: For pure time series forecasting, the input parameter might just indicate
    /// how many future periods to predict, and the actual values used will be from the
    /// training data or previous predictions.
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

        var series = _trainedSeries;
        int n = series.Length;
        int[] positions = ArimaEstimation.ResolvePositions(
            ArimaEstimation.FirstColumn(input), input.Rows, _timeIndexKnown, _timeIndexStart, _timeIndexStep);

        // One forecast path covers every row past the end of training.
        int furthest = positions.Length == 0 ? -1 : positions.Max();
        T[]? forecast = furthest >= n ? Forecast(series, furthest - n + 1).ToArray() : null;

        var predictions = new List<T>(positions.Length);
        foreach (int position in positions)
        {
            // Inside training: the one-step prediction from the observations before that time, never the
            // observation itself. Past it: that many steps ahead.
            predictions.Add(position < n || forecast is null ? PredictAtIndex(series, position, 0) : forecast[position - n]);
        }

        return new Vector<T>(predictions);
    }

    /// <summary>
    /// Helper method that predicts a single value at a specific time point.
    /// </summary>
    /// <param name="y">Vector of time series values.</param>
    /// <param name="t">The time index to predict.</param>
    /// <returns>The predicted value.</returns>
    /// <remarks>
    /// For Beginners:
    /// This private method calculates a single prediction for a specific time point.
    /// 
    /// The prediction uses the AR component, which is the effect of past values.
    /// For example, if yesterday's temperature was high, today's might also be high.
    /// 
    /// The prediction is calculated as:
    /// prediction = (coefficient1 × value1) + (coefficient2 × value2) + ... + (coefficientp × valuep)
    /// 
    /// Where:
    /// - coefficientn is the importance of each past value
    /// - valuen is the actual value at that past time point
    /// 
    /// The method handles cases where we don't have enough history (e.g., at the beginning
    /// of the series) by only using the available information.
    /// </remarks>
    private T PredictAtIndex(Vector<T> y, int t, int timeOffset)
    {
        // VECTORIZED: Use dot product for AR prediction
        // ŷ[t] = μ(t) + Σ φ_i (y[t-i] - μ(t-i)): the coefficients were fitted on the series less its baseline
        int effectiveOrder = Math.Min(_arOrder, _arCoefficients.Length);
        int availableHistory = Math.Min(effectiveOrder, t);
        T baseline = BaselineAt(t + timeOffset);
        if (availableHistory == 0)
        {
            return baseline;
        }

        // Past deviations y[t-1] - μ, ..., y[t-availableHistory] - μ (most recent first)
        Vector<T> pastVector = TimeSeriesEngineOps<T>.Reverse(y.GetSubVector(t - availableHistory, availableHistory));
        Vector<T> pastDeviations = Engine.Subtract(pastVector, Engine.Fill(availableHistory, _seriesMean));
        if (HasTimeVaryingBaseline)
        {
            var offsets = new double[availableHistory];
            for (int i = 0; i < availableHistory; i++) offsets[i] = BaselineOffsetAt(t - 1 - i + timeOffset);
            pastDeviations = Engine.Subtract(pastDeviations, ArimaEstimation.ToVector<T>(offsets));
        }

        Vector<T> coeffSlice = availableHistory < _arCoefficients.Length
            ? _arCoefficients.Slice(0, availableHistory)
            : _arCoefficients;

        return NumOps.Add(baseline, Engine.DotProduct(coeffSlice, pastDeviations));
    }

    private bool HasTimeVaryingBaseline => _trendSlope != 0.0 || _seasonalEffects.Length > 0;

    // The part of the baseline that changes with time: trend plus seasonal effect at absolute time `time`.
    private double BaselineOffsetAt(int time)
    {
        double offset = _trendSlope * time;
        if (_seasonalEffects.Length > 0)
        {
            int phase = ((time % _seasonalEffects.Length) + _seasonalEffects.Length) % _seasonalEffects.Length;
            offset += _seasonalEffects[phase];
        }

        return offset;
    }

    private T BaselineAt(int time) =>
        HasTimeVaryingBaseline ? NumOps.Add(_seriesMean, NumOps.FromDouble(BaselineOffsetAt(time))) : _seriesMean;

    // A history as long as the training series (or longer) starts where training started. A shorter one is taken
    // to be the most recent observations, ending where training ended. Only a trend or a seasonal pattern makes
    // the difference matter.
    private int TimeOffsetOf(int historyLength) =>
        historyLength >= _trainedSeries.Length ? 0 : _trainedSeries.Length - historyLength;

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
        Dictionary<string, T> metrics = new Dictionary<string, T>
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
    /// - The AR order (how many coefficients)
    /// - The AR coefficients (how past values affect predictions)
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
    /// - The AR order (how many coefficients)
    /// - The AR coefficients (how past values affect predictions)
    /// 
    /// After deserialization, the model is ready to make predictions as if it had just been trained.
    /// </remarks>


    /// <summary>
    /// Creates a new instance of the AR model with the same options.
    /// </summary>
    /// <returns>A new instance of the AR model.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new, uninitialized instance of the AR model with the same configuration options.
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
        return new ARModel<T>((ARModelOptions<T>)Options);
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
    /// - The type of model (AR in this case)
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
        var arOptions = (ARModelOptions<T>)Options;
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                // Include the actual model state variables
                { "ARCoefficients", _arCoefficients },
            
                // Include model configuration as well
                { "AROrder", arOptions.AROrder },
                { "LearningRate", arOptions.LearningRate },
                { "MaxIterations", arOptions.MaxIterations },
                { "Tolerance", arOptions.Tolerance }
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

        if (_arCoefficients.Length == 0)
        {
            throw new InvalidOperationException("Model must be trained before making forecasts.");
        }

        // Create an extended history that will include predictions
        Vector<T> extendedHistory = new Vector<T>(history.Length + horizon);
        for (int i = 0; i < history.Length; i++)
        {
            extendedHistory[i] = history[i];
        }

        // Generate predictions one by one
        for (int t = history.Length; t < extendedHistory.Length; t++)
        {
            extendedHistory[t] = PredictAtIndex(extendedHistory, t, TimeOffsetOf(history.Length));
        }

        // Extract just the forecasted values
        Vector<T> forecast = new Vector<T>(horizon);
        for (int i = 0; i < horizon; i++)
        {
            forecast[i] = extendedHistory[history.Length + i];
        }

        return forecast;
    }

    /// <summary>
    /// Returns a string representation of the AR model.
    /// </summary>
    /// <returns>A string describing the model and its parameters.</returns>
    /// <remarks>
    /// <para>
    /// This method provides a human-readable description of the AR model, including its order and coefficients.
    /// </para>
    /// <para><b>For Beginners:</b> This method gives you a text description of your model.
    /// 
    /// The returned string includes:
    /// - The type of model (AR)
    /// - The AR order (how many past values the model uses)
    /// - The actual coefficient values (if the model has been trained)
    /// 
    /// This is useful for printing or logging model details, or for quickly seeing
    /// the structure of the model without examining all its properties individually.
    /// </para>
    /// </remarks>
    public override string ToString()
    {
        StringBuilder sb = new StringBuilder();
        sb.AppendLine($"AR({_arOrder}) Model");

        if (_arCoefficients.Length > 0)
        {
            sb.AppendLine("AR Coefficients:");
            foreach (var line in TimeSeriesEngineOps<T>.FormatCoefficients(_arCoefficients, "AR"))
            {
                sb.AppendLine(line);
            }
        }

        return sb.ToString();
    }

    /// <summary>
    /// Resets the model to its untrained state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method clears the trained coefficients, effectively resetting the model to its initial state.
    /// </para>
    /// <para><b>For Beginners:</b> This method erases all the learned patterns from your model.
    /// 
    /// After calling this method:
    /// - All coefficients are cleared
    /// - The model behaves as if it was never trained
    /// - You would need to train it again before making predictions
    /// 
    /// This is useful when you want to:
    /// - Experiment with different training data on the same model
    /// - Retrain a model from scratch with new parameters
    /// - Reset a model that might have been trained incorrectly
    /// 
    /// Think of it like erasing a whiteboard so you can start fresh with new calculations.
    /// </para>
    /// </remarks>
    public override void Reset()
    {
        _arCoefficients = Vector<T>.Empty();
        _trainedSeries = Vector<T>.Empty();
        _seriesMean = NumOps.Zero;
        _trendSlope = 0.0;
        _seasonalEffects = Array.Empty<double>();
        _timeIndexKnown = false;
        _timeIndexStart = 0.0;
        _timeIndexStep = 0.0;
    }

    /// <summary>
    /// Implements the core training algorithm for the AR model.
    /// </summary>
    /// <param name="x">Feature matrix (typically just time indices for AR models).</param>
    /// <param name="y">Target vector (the time series values to be modeled).</param>
    /// <remarks>
    /// <para>
    /// This method contains the implementation details of the training process, handling coefficient
    /// initialization, gradient calculation, and parameter updates.
    /// </para>
    /// <para><b>For Beginners:</b> This is the engine room of the training process.
    /// 
    /// While the public Train method provides a high-level interface, this method does the actual work:
    /// 1. Initializes the model coefficients for each past time period
    /// 2. Calculates prediction errors with the current model
    /// 3. Determines how to adjust coefficients to improve predictions
    /// 4. Updates the coefficients accordingly
    /// 5. Repeats until the improvements become very small
    /// 
    /// Think of it as the detailed step-by-step recipe that the chef follows when you order a meal.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        // Store defensive copy of training series for in-sample predictions via Predict(Matrix<T>)
        _trainedSeries = y.Clone();
        _timeIndexKnown = ArimaEstimation.TryLearnTimeIndex(ArimaEstimation.FirstColumn(x), out _timeIndexStart, out _timeIndexStep);

        // The baseline the lags are measured from: a level, optionally with a linear trend and a seasonal pattern.
        var arOptions = (ARModelOptions<T>)Options;
        double[] series = ArimaEstimation.ToDoubles(y);
        var baseline = ChooseBaseline(series, arOptions);
        _trendSlope = baseline.Slope;
        _seasonalEffects = baseline.Seasonal;

        Vector<T> centered;
        if (!baseline.HasLevel)
        {
            _seriesMean = NumOps.Zero;
            centered = y;
        }
        else if (!HasTimeVaryingBaseline)
        {
            // Industry-standard AR estimation via OLS (Yule-Walker / least squares).
            // Mean-center the data first since AR assumes zero-mean stationary data.
            _seriesMean = StatisticsHelper<T>.CalculateMean(y);
            centered = Engine.Subtract(y, Engine.Fill(y.Length, _seriesMean));
        }
        else
        {
            _seriesMean = NumOps.FromDouble(baseline.Level);
            var fitted = new double[series.Length];
            for (int t = 0; t < fitted.Length; t++) fitted[t] = baseline.Level + BaselineOffsetAt(t);
            centered = Engine.Subtract(y, ArimaEstimation.ToVector<T>(fitted));
        }

        _arCoefficients = TimeSeriesHelper<T>.EstimateARCoefficients(centered, _arOrder, MatrixDecompositionType.Qr);

        // Store learned coefficients as ModelParameters for GetParameters() / serialization
        ModelParameters = _arCoefficients.GetSubVector(0, _arOrder);
    }

    /// <summary>
    /// Chooses and fits the baseline. A configured trend is used as given; on Auto, and for the seasonal pattern,
    /// each candidate is fitted with its autoregression and the one with the lowest BIC is kept, so a trend or a
    /// seasonal level is added only when it explains more than it costs.
    /// </summary>
    private (bool HasLevel, double Level, double Slope, double[] Seasonal) ChooseBaseline(double[] series, ARModelOptions<T> options)
    {
        int n = series.Length;
        if (options.Trend == AutoRegressiveTrend.None)
        {
            return (false, 0.0, 0.0, Array.Empty<double>());
        }

        int period = options.SeasonalPeriod >= 2
            ? options.SeasonalPeriod
            : options.AutoDetectSeasonality ? ArimaEstimation.DetectSeasonalPeriod(series) : 0;

        // A seasonal level per phase needs at least two full cycles to be more than a copy of the data.
        bool seasonalPossible = period >= 2 && n >= 2 * period + _arOrder + 2;
        var trends = options.Trend switch
        {
            AutoRegressiveTrend.Constant => new[] { false },
            AutoRegressiveTrend.ConstantAndLinear => new[] { true },
            // A trend cannot be told from noise on a handful of points.
            _ => n >= 10 + _arOrder ? new[] { false, true } : new[] { false },
        };

        (bool HasLevel, double Level, double Slope, double[] Seasonal) best = (true, ArimaEstimation.Mean(series), 0.0, Array.Empty<double>());
        double bestScore = double.PositiveInfinity;
        foreach (bool seasonal in seasonalPossible ? new[] { false, true } : new[] { false })
        {
            foreach (bool trend in trends)
            {
                var candidate = FitBaseline(series, trend, seasonal ? period : 0);
                double score = BaselineBic(series, candidate.Level, candidate.Slope, candidate.Seasonal);
                if (score < bestScore)
                {
                    bestScore = score;
                    best = (true, candidate.Level, candidate.Slope, candidate.Seasonal);
                }
            }
        }

        return best;
    }

    // Least squares of the series on a constant, optionally time, optionally one dummy per phase after the first.
    private static (double Level, double Slope, double[] Seasonal) FitBaseline(double[] series, bool trend, int period)
    {
        int n = series.Length;
        if (!trend && period == 0)
        {
            return (ArimaEstimation.Mean(series), 0.0, Array.Empty<double>());
        }

        var columns = new List<double[]>();
        var ones = new double[n];
        for (int t = 0; t < n; t++) ones[t] = 1.0;
        columns.Add(ones);
        if (trend)
        {
            var time = new double[n];
            for (int t = 0; t < n; t++) time[t] = t;
            columns.Add(time);
        }

        for (int phase = 1; phase < period; phase++)
        {
            var dummy = new double[n];
            for (int t = phase; t < n; t += period) dummy[t] = 1.0;
            columns.Add(dummy);
        }

        double[] beta = ArimaEstimation.LeastSquares(columns.ToArray(), series);
        double slope = trend ? beta[1] : 0.0;
        var seasonal = new double[period];
        int firstDummy = trend ? 2 : 1;
        for (int phase = 1; phase < period; phase++) seasonal[phase] = beta[firstDummy + phase - 1];
        return (beta[0], slope, seasonal);
    }

    // BIC of the autoregression fitted on the series less this baseline, on the rows every candidate shares.
    private double BaselineBic(double[] series, double level, double slope, double[] seasonal)
    {
        int n = series.Length;
        var deviations = new double[n];
        for (int t = 0; t < n; t++)
        {
            deviations[t] = series[t] - level - slope * t - (seasonal.Length > 0 ? seasonal[t % seasonal.Length] : 0.0);
        }

        int rows = n - _arOrder;
        if (rows <= 0)
        {
            return double.PositiveInfinity;
        }

        var lags = Enumerable.Range(1, _arOrder).ToArray();
        var fit = ArimaEstimation.FitArma(deviations, lags, Array.Empty<int>(), constant: false);
        double sumSquares = 0.0;
        for (int t = _arOrder; t < n; t++) sumSquares += fit.Residuals[t] * fit.Residuals[t];

        int parameters = 1 + (slope != 0.0 ? 1 : 0) + Math.Max(0, seasonal.Length - 1) + _arOrder;
        // A perfect fit has no residual variance to compare; the floor leaves the choice to the parameter count.
        double variance = Math.Max(sumSquares / rows, 1e-300);
        return rows * Math.Log(variance) + parameters * Math.Log(rows);
    }

    /// <summary>
    /// Predicts a single value based on a single input vector.
    /// </summary>
    /// <param name="input">The input vector for a single time point.</param>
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
    /// For AR models, the input typically represents a sequence of past values. This method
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
        if (input == null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        if (input.Length < _arOrder)
        {
            throw new ArgumentException(
                $"Input vector must contain at least {_arOrder} elements for an AR({_arOrder}) model.",
                nameof(input));
        }

        // Interpret the input as the complete history up to the current time
        // and predict the next value using the vectorized helper
        return PredictAtIndex(input, input.Length, TimeOffsetOf(input.Length));
    }
}

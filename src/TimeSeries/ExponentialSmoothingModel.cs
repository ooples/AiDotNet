using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Represents a model that implements exponential smoothing for time series forecasting.
/// </summary>
/// <remarks>
/// <para>
/// Exponential smoothing is a time series forecasting method that assigns exponentially decreasing weights
/// to past observations, giving more importance to recent data while still considering older observations.
/// This model supports simple, double (with trend), and triple (with trend and seasonality) exponential smoothing.
/// </para>
/// <para><b>For Beginners:</b> Exponential smoothing helps predict future values based on past data.
/// 
/// Think of it like predicting tomorrow's weather:
/// - Recent weather (yesterday, today) is more important than weather from weeks ago
/// - You can identify trends (getting warmer over time)
/// - You can account for seasons (summer is usually warmer than winter)
/// 
/// For example, if you're forecasting daily sales:
/// - Simple smoothing: Uses a weighted average of past values, giving more weight to recent sales
/// - Double smoothing: Also captures if sales are trending up or down
/// - Triple smoothing: Adds seasonal patterns (e.g., higher sales on weekends)
/// 
/// Exponential smoothing is called "exponential" because the weight given to older data
/// decreases exponentially as the data gets older.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var inputMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create a Holt-Winters exponential smoothing model for seasonal data
/// var options = new ExponentialSmoothingOptions&lt;double&gt;
/// {
///     SeasonalPeriod = 12
/// };
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ExponentialSmoothingModel&lt;double&gt;(options))
///     .Build(trainingMatrix, trainingLabels);
/// Vector&lt;double&gt; forecast = result.Predict(inputMatrix);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Forecasting Methods and Applications", "https://doi.org/10.1002/9781118619193", Year = 1998, Authors = "Spyros Makridakis, Steven C. Wheelwright, Rob J. Hyndman")]
public partial class ExponentialSmoothingModel<T> : TimeSeriesModelBase<T>
{
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public ExponentialSmoothingModel()
        : this(new ExponentialSmoothingOptions<T>())
    {
    }

    /// <summary>
    /// The smoothing factor for the level component (alpha).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Alpha controls how much weight is given to recent observations versus historical level values.
    /// Values range from 0 to 1, where higher values give more weight to recent observations.
    /// </para>
    /// <para><b>For Beginners:</b> Think of alpha as a "sensitivity dial" for your forecast.
    /// 
    /// - A high alpha (close to 1) means the model responds quickly to changes in your data.
    ///   It's like saying "what happened yesterday matters a lot more than what happened last month."
    /// 
    /// - A low alpha (close to 0) makes the model more stable and less reactive to sudden changes.
    ///   It's like saying "let's look at the long-term average and not overreact to yesterday's data."
    /// 
    /// For example, if you're forecasting ice cream sales:
    /// - High alpha (0.9): If yesterday was unusually hot and sales spiked, your forecast will predict high sales today too
    /// - Low alpha (0.1): Even if yesterday was unusually hot, your forecast will only adjust slightly upward
    /// </para>
    /// </remarks>
    private T _alpha; // Smoothing factor for level

    /// <summary>
    /// The smoothing factor for the trend component (beta).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Beta controls how much weight is given to recent trend changes versus historical trend values.
    /// This is only used when trend analysis is enabled in the model options.
    /// Values range from 0 to 1, where higher values make the trend more responsive to recent changes.
    /// </para>
    /// <para><b>For Beginners:</b> Beta controls how quickly your model adapts to changing trends.
    /// 
    /// - A high beta (close to 1) means the model quickly adjusts its trend estimates when the data direction changes.
    ///   For example, if sales have been growing by 5 units per day but suddenly start growing by 10 units per day,
    ///   the model will quickly adjust to the new growth rate.
    /// 
    /// - A low beta (close to 0) means the model is slower to adjust its trend estimates.
    ///   It will hold onto the established trend and only gradually change if new data consistently shows a different trend.
    /// 
    /// Think of it like steering a ship:
    /// - High beta: Responsive steering that quickly changes direction
    /// - Low beta: Steady steering that maintains course with only gradual adjustments
    /// </para>
    /// </remarks>
    private T _beta;  // Smoothing factor for trend (if applicable)

    /// <summary>
    /// The smoothing factor for the seasonal component (gamma).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Gamma controls how much weight is given to recent seasonal observations versus historical seasonal patterns.
    /// This is only used when seasonal analysis is enabled in the model options.
    /// Values range from 0 to 1, where higher values make the seasonal pattern more responsive to recent observations.
    /// </para>
    /// <para><b>For Beginners:</b> Gamma determines how quickly your model updates its understanding of seasonal patterns.
    /// 
    /// - A high gamma (close to 1) means the model quickly adjusts its seasonal estimates based on recent observations.
    ///   If this December's holiday sales are much higher than previous Decembers, the model will quickly adapt.
    /// 
    /// - A low gamma (close to 0) means the model sticks more closely to established seasonal patterns.
    ///   It assumes that this December will be similar to previous Decembers, even if early sales figures suggest otherwise.
    /// 
    /// For example, in retail sales forecasting:
    /// - High gamma: "This holiday season seems different from past years, let's adjust our expectations"
    /// - Low gamma: "Holiday patterns are pretty consistent year to year, let's not overreact to early signals"
    /// </para>
    /// </remarks>
    private T _gamma; // Smoothing factor for seasonality (if applicable)

    /// <summary>
    /// The initial values for level, trend, and seasonal components.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This vector stores the starting values for the exponential smoothing algorithm:
    /// - Index 0: Initial level value
    /// - Index 1: Initial trend value (if trend is enabled)
    /// - Index 2 and above: Initial seasonal factors (if seasonality is enabled)
    /// 
    /// These values are estimated from the training data and provide the foundation for the forecasting process.
    /// </para>
    /// <para><b>For Beginners:</b> These are the starting points for your forecasting model.
    /// 
    /// Think of these as the "first day" values that the model needs to get started:
    /// 
    /// - Initial level: The baseline value of your time series (like average daily sales)
    /// - Initial trend: How much your values are typically increasing or decreasing per period
    /// - Initial seasonal factors: How each season typically differs from the average
    /// 
    /// For example, if forecasting monthly ice cream sales, your initial values might include:
    /// - A base level of 1000 sales per month
    /// - An upward trend of +50 sales per month
    /// - Seasonal factors showing summer months at 150% of average and winter months at 50% of average
    /// 
    /// The model uses these as starting points and then updates them as it processes more data.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _initialValues;

    /// <summary>
    /// The level value at the end of training, used as the starting point for forecasting.
    /// </summary>
    private T _trainedLevel;

    /// <summary>
    /// The trend value at the end of training, used as the starting point for forecasting.
    /// </summary>
    private T _trainedTrend;

    /// <summary>
    /// The seasonal factors at the end of training, used as the starting point for forecasting.
    /// </summary>
    private Vector<T> _trainedSeasonalFactors;
    [Buffer]
    private Vector<T> _fittedValues = Vector<T>.Empty();

    /// <summary>
    /// The number of observations seen during training, used to correctly align
    /// the seasonal index when forecasting.
    /// </summary>
    private int _trainingLength;

    // Whether the fitted seasonal effect is added to the level (true) or multiplies it (false).
    private bool _additiveSeasonal;

    /// <summary>
    /// Gets the typed options for this model, providing access to ExponentialSmoothing-specific settings.
    /// </summary>
    private ExponentialSmoothingOptions<T> EsOptions => (ExponentialSmoothingOptions<T>)Options;

    /// <summary>
    /// Initializes a new instance of the <see cref="ExponentialSmoothingModel{T}"/> class with the specified options.
    /// </summary>
    /// <param name="options">The configuration options for the exponential smoothing model.</param>
    /// <remarks>
    /// <para>
    /// This constructor initializes the exponential smoothing model with the provided configuration options.
    /// The options specify parameters such as smoothing factors, whether to include trend and seasonality
    /// components, and the seasonal period if applicable.
    /// </para>
    /// <para><b>For Beginners:</b> This sets up your forecasting model with your chosen settings.
    /// 
    /// When creating the model, you can specify:
    /// - Alpha: How much weight to give to recent data vs. older data (0-1)
    /// - Beta: How much to consider trends in your data (0-1)
    /// - Gamma: How much to consider seasonal patterns (0-1)
    /// - Whether to include trend analysis
    /// - Whether to include seasonal analysis
    /// 
    /// Higher values (closer to 1) make the model respond quickly to changes.
    /// Lower values (closer to 0) make the model more stable and less reactive to short-term fluctuations.
    /// </para>
    /// </remarks>
    public ExponentialSmoothingModel(ExponentialSmoothingOptions<T> options) : base(options)
    {
        _alpha = NumOps.FromDouble(options.InitialAlpha);
        _beta = options.UseTrend ? NumOps.FromDouble(options.InitialBeta) : NumOps.Zero;
        _gamma = options.UseSeasonal ? NumOps.FromDouble(options.InitialGamma) : NumOps.Zero;
        _initialValues = Vector<T>.Empty();
        _trainedLevel = NumOps.Zero;
        _trainedTrend = NumOps.Zero;
        _trainedSeasonalFactors = Vector<T>.Empty();
        _trainingLength = 0;
    }

    /// <summary>
    /// Generates predictions for the given input data.
    /// </summary>
    /// <param name="input">The input features matrix.</param>
    /// <returns>A vector containing the predicted values.</returns>
    /// <remarks>
    /// <para>
    /// This method generates forecasts for future time periods based on the trained model parameters.
    /// It applies the exponential smoothing algorithm using the optimized smoothing parameters (alpha, beta, gamma)
    /// and the initial values for level, trend, and seasonal components.
    /// </para>
    /// <para><b>For Beginners:</b> This makes predictions for future time periods.
    /// 
    /// After the model is trained:
    /// - It uses the best alpha, beta, and gamma values it found
    /// - It starts with the established level, trend, and seasonal patterns
    /// - It calculates predictions for each requested future time period
    /// - It updates its components after each prediction to stay accurate
    /// 
    /// This is like a weather forecast that uses current conditions and patterns
    /// to predict what will happen in the coming days.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        int rows = input.Rows;
        if (rows <= 0)
        {
            return new Vector<T>(Math.Max(rows, 0));
        }

        // Without a time index to go by, as many rows as the training series had are the training series itself.
        if (!HasTimeAxis && _fittedValues.Length > 0 && rows == _fittedValues.Length)
        {
            return new Vector<T>(_fittedValues);
        }

        // Each row asks about a time: its own time index when training was given one, otherwise the steps after
        // training in order. A time inside training gets the one-step prediction made for it during the fit; a
        // time past the end gets the forecast that many steps ahead of the trained state,
        // (level + h * trend) combined with the effect of the season the step falls in.
        // Without a time index the rows are the steps that follow training, in order.
        int[] ahead = HasTimeAxis ? StepsAhead(input) : Enumerable.Range(1, rows).ToArray();
        int furthest = 0;
        foreach (int h in ahead) furthest = Math.Max(furthest, h);
        double[] state = ArimaEstimation.ToDoubles(new Vector<T>(new[] { _trainedLevel, EsOptions.UseTrend ? _trainedTrend : NumOps.Zero }));
        double[] forecast = HoltWintersEstimation.Forecast(
            state[0], state[1], ArimaEstimation.ToDoubles(_trainedSeasonalFactors), _trainingLength, furthest, _additiveSeasonal);
        double[] fitted = ArimaEstimation.ToDoubles(_fittedValues);
        var values = new double[rows];
        for (int i = 0; i < rows; i++)
        {
            int position = _trainingLength - 1 + ahead[i];
            values[i] = ahead[i] >= 1 ? forecast[ahead[i] - 1]
                : position >= 0 && position < fitted.Length ? fitted[position]
                : double.NaN;
        }

        return ArimaEstimation.ToVector<T>(values);
    }

    /// <summary>
    /// Evaluates the model's performance on test data.
    /// </summary>
    /// <param name="xTest">The test input features matrix.</param>
    /// <param name="yTest">The test target values vector.</param>
    /// <returns>A dictionary containing various evaluation metrics.</returns>
    /// <remarks>
    /// <para>
    /// This method evaluates the model's performance on test data by generating predictions and
    /// calculating various error metrics. The returned metrics include Mean Squared Error (MSE),
    /// Root Mean Squared Error (RMSE), and Mean Absolute Percentage Error (MAPE).
    /// </para>
    /// <para><b>For Beginners:</b> This measures how accurate the model's predictions are.
    /// 
    /// The evaluation:
    /// - Makes predictions for data the model hasn't seen before
    /// - Compares these predictions to the actual values
    /// - Calculates different types of error measurements:
    ///   - MSE (Mean Squared Error): Average of squared differences
    ///   - RMSE (Root Mean Squared Error): Square root of MSE, in the same units as your data
    ///   - MAPE (Mean Absolute Percentage Error): Average percentage difference
    /// 
    /// Lower values indicate better performance. For example, a MAPE of 5% means
    /// predictions are off by 5% on average.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        Vector<T> predictions = Predict(xTest);
        Dictionary<string, T> metrics = new Dictionary<string, T>();

        // Calculate MSE
        T mse = StatisticsHelper<T>.CalculateMeanSquaredError(predictions, yTest);
        metrics["MSE"] = mse;

        // Calculate RMSE
        T rmse = NumOps.Sqrt(mse);
        metrics["RMSE"] = rmse;

        // Calculate MAPE
        T mape = StatisticsHelper<T>.CalculateMeanAbsolutePercentageError(predictions, yTest);
        metrics["MAPE"] = mape;

        return metrics;
    }

    /// <summary>
    /// Serializes the model's core parameters to a binary writer.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <remarks>
    /// <para>
    /// This method writes the model's essential parameters to a binary stream, allowing the model
    /// to be saved to a file or database. The serialized parameters include the smoothing factors
    /// (alpha, beta, gamma) and the initial values for level, trend, and seasonal components.
    /// </para>
    /// <para><b>For Beginners:</b> This saves the model so you can use it later.
    /// 
    /// The method:
    /// - Converts the model's parameters to a format that can be saved
    /// - Writes these values to a file or database
    /// - Includes all the information needed to recreate the model exactly
    /// 
    /// This is like saving a document so you can open it again later without
    /// having to start from scratch.
    /// </para>
    /// </remarks>
    private const byte SerializationVersion = 2;



    /// <summary>
    /// Deserializes the model's core parameters from a binary reader.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <remarks>
    /// <para>
    /// This method reads the model's essential parameters from a binary stream, allowing a previously
    /// saved model to be loaded from a file or database. The deserialized parameters include the smoothing
    /// factors (alpha, beta, gamma) and the initial values for level, trend, and seasonal components.
    /// </para>
    /// <para><b>For Beginners:</b> This loads a previously saved model.
    /// 
    /// The method:
    /// - Reads the saved model data from a file or database
    /// - Converts this data back into the model's parameters
    /// - Reconstructs the model exactly as it was when saved
    /// 
    /// This is like opening a document you previously saved, allowing you
    /// to continue using the model without having to train it again.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Resets the model to its initial state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method resets the exponential smoothing model to its initial state, clearing any learned
    /// parameters and returning to the initial smoothing factors provided in the options.
    /// </para>
    /// <para><b>For Beginners:</b> This resets the model to start fresh.
    /// 
    /// Resetting the model:
    /// - Clears any learning that has happened
    /// - Returns to the initial settings you provided
    /// - Allows you to train the model again from scratch
    /// 
    /// This is useful if you want to re-train the model with different data
    /// or if you want to compare different training approaches.
    /// </para>
    /// </remarks>
    public override void Reset()
    {
        base.Reset();
        _alpha = NumOps.Zero;
        _beta = NumOps.Zero;
        _gamma = NumOps.Zero;
        _initialValues = Vector<T>.Empty();
        _trainedLevel = NumOps.Zero;
        _trainedTrend = NumOps.Zero;
        _trainedSeasonalFactors = Vector<T>.Empty();
        _trainingLength = 0;
    }

    /// <summary>
    /// Creates a new instance of the exponential smoothing model with the same options.
    /// </summary>
    /// <returns>A new instance of the exponential smoothing model.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new instance of the exponential smoothing model with the same configuration
    /// options as the current instance. This is useful for creating copies or clones of the model.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new copy of the model with the same settings.
    ///
    /// Creating a new instance:
    /// - Makes a fresh copy of the model with the same configuration
    /// - The new copy hasn't been trained yet
    /// - You can train and use the copy independently from the original
    ///
    /// This is helpful when you want to experiment with different training data
    /// while preserving your original model.
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        return new ExponentialSmoothingModel<T>((ExponentialSmoothingOptions<T>)Options);
    }

    /// <summary>
    /// Returns metadata about the model, including its type, parameters, and configuration.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns detailed metadata about the exponential smoothing model, including its type,
    /// current parameters (alpha, beta, gamma, initial values), and configuration options. This metadata
    /// can be used for model selection, comparison, and documentation purposes.
    /// </para>
    /// <para><b>For Beginners:</b> This provides information about your model's settings and state.
    /// 
    /// The metadata includes:
    /// - The type of model (Exponential Smoothing)
    /// - Current smoothing parameters (alpha, beta, gamma)
    /// - Initial values for level, trend, and seasonal components
    /// - Configuration settings from when you created the model
    /// - A serialized version of the entire model
    /// 
    /// This information is useful for:
    /// - Keeping track of different models you've created
    /// - Comparing model configurations
    /// - Documenting which settings worked best
    /// - Sharing model information with others
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                // Include the actual model state variables
                { "Alpha", Convert.ToDouble(_alpha) },
                { "Beta", Convert.ToDouble(_beta) },
                { "Gamma", Convert.ToDouble(_gamma) },
                { "InitialValues", _initialValues },

                // Include model configuration as well
                { "InitialAlpha", EsOptions.InitialAlpha },
                { "InitialBeta", EsOptions.InitialBeta },
                { "InitialGamma", EsOptions.InitialGamma },
                { "UseTrend", EsOptions.UseTrend },
                { "UseSeasonal", EsOptions.UseSeasonal },
                { "SeasonalPeriod", EsOptions.SeasonalPeriod }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };

        return metadata;
    }

    /// <summary>
    /// Implements the core training logic for the exponential smoothing model.
    /// </summary>
    /// <param name="x">The input features matrix (typically time indicators or related variables).</param>
    /// <param name="y">The target values vector (the time series data to forecast).</param>
    /// <remarks>
    /// <para>
    /// This method contains the implementation details of the training process for the exponential
    /// smoothing model. It estimates the optimal smoothing parameters and initial values using the
    /// provided time series data.
    /// </para>
    /// <para><b>For Beginners:</b> This is the engine that powers the training process.
    /// 
    /// While the public Train method handles input validation and high-level logic,
    /// this method does the actual work of:
    /// - Finding the best alpha, beta, and gamma values through grid search
    /// - Calculating the initial level, trend, and seasonal components
    /// 
    /// It's like the detailed work that happens in a car engine when you press
    /// the accelerator pedal.
    /// </para>
    /// </remarks>
    // How many steps ahead the fitted error looks: the configured horizon, or one season for a seasonal model and
    // one step otherwise.
    private int FitHorizon()
    {
        if (EsOptions.FitHorizon is int configured)
        {
            if (configured < 1)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(ExponentialSmoothingOptions<T>.FitHorizon), configured, "The fit horizon must be at least 1.");
            }

            return configured;
        }

        return Math.Max(Options.SeasonalPeriod, 1);
    }

    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        // The smoothing factors and the starting level, trend and seasonal factors are chosen together to
        // minimise the squared forecast error over the series.
        double[] series = ArimaEstimation.ToDoubles(y);
        int period = Math.Max(Options.SeasonalPeriod, 0);
        HoltWintersEstimation.Fit FitWith(bool additive) => HoltWintersEstimation.Estimate(
            series, EsOptions.UseTrend, period,
            EsOptions.GridSearchStep, EsOptions.InitialAlpha, EsOptions.InitialBeta, EsOptions.InitialGamma,
            FitHorizon(), additive);

        // A multiplicative season is a share of the level, which has no meaning on a series that reaches zero.
        bool positive = series.Length > 0;
        foreach (double value in series) positive &= value > 0.0;
        HoltWintersEstimation.Fit fit;
        switch (period > 0 ? EsOptions.Seasonality : AiDotNet.Enums.SeasonalComponent.Multiplicative)
        {
            case AiDotNet.Enums.SeasonalComponent.Additive:
                fit = FitWith(true);
                break;
            case AiDotNet.Enums.SeasonalComponent.Multiplicative:
                if (period > 0 && !positive)
                {
                    throw new InvalidOperationException(
                        "A multiplicative seasonal effect needs a series that stays above zero; this one does not. " +
                        "Use SeasonalComponent.Additive or SeasonalComponent.Auto.");
                }

                fit = FitWith(false);
                break;
            default:
                fit = FitWith(true);
                if (positive)
                {
                    var multiplicative = FitWith(false);
                    if (multiplicative.Score < fit.Score) fit = multiplicative;
                }

                break;
        }

        _additiveSeasonal = fit.Additive;

        _alpha = NumOps.FromDouble(fit.Alpha);
        _beta = NumOps.FromDouble(fit.Beta);
        _gamma = NumOps.FromDouble(fit.Gamma);

        // [level, trend, seasonal factors...] before the first observation
        _initialValues = Vector<T>.Concatenate(
            ArimaEstimation.ToVector<T>(new[] { fit.InitialLevel, fit.InitialTrend }),
            ArimaEstimation.ToVector<T>(fit.InitialSeasonal));
        _trainedLevel = NumOps.FromDouble(fit.Level);
        _trainedTrend = NumOps.FromDouble(fit.Trend);
        _trainedSeasonalFactors = ArimaEstimation.ToVector<T>(fit.Seasonal);
        _fittedValues = ArimaEstimation.ToVector<T>(fit.Fitted);
        _trainingLength = y.Length;

        // Store learned parameters as ModelParameters for GetParameters() / serialization
        // Layout: [alpha, beta, gamma, level, trend, seasonal_0, seasonal_1, ...]
        ModelParameters = Vector<T>.Concatenate(
            new Vector<T>(new[] { _alpha, _beta, _gamma, _trainedLevel, _trainedTrend }),
            _trainedSeasonalFactors);
    }

    // Predict(history, horizon) is Forecast(history, horizon): PredictSingle does not take a history (it takes one feature row),
    // so the generic recursion, which hands PredictSingle the history, is not this model's history prediction.
    private protected override bool LookbackPredictIsForecast => true;

    /// <summary>
    /// Predicts a single value based on the input features vector.
    /// </summary>
    /// <param name="input">One row of the feature matrix <c>Predict</c> takes, with as many values as the training feature matrix had columns (for a model trained on a time index, the one time to predict). It is not a history of values: use <c>Forecast(history, steps)</c> for the values after a history.</param>
    /// <returns>The predicted value.</returns>
    /// <remarks>
    /// <para>
    /// This method generates a single forecast value based on the provided input features.
    /// It uses the trained model parameters (alpha, beta, gamma) and the established level,
    /// trend, and seasonal components to make the prediction.
    /// </para>
    /// <para><b>For Beginners:</b> This is a shortcut for getting just one prediction.
    /// 
    /// Instead of making multiple predictions at once, this method:
    /// - Takes a single set of input features
    /// - Uses the model's learned patterns
    /// - Returns a single predicted value
    /// 
    /// It's like asking for tomorrow's forecast specifically, rather than
    /// getting the forecast for the whole week ahead.
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        ValidateFeatureRow(input);
        // Create a single-row matrix from the input vector
        Matrix<T> singleRowMatrix = Matrix<T>.CreateFromVector(input);

        // Use the existing Predict method
        Vector<T> predictions = Predict(singleRowMatrix);

        // Return the first (and only) prediction
        if (predictions.Length > 0)
        {
            return predictions[0];
        }

        return NumOps.Zero;
    }

    /// <summary>
    /// Forecasts future values by first replaying smoothing updates over the provided
    /// history to align state, then projecting forward for the requested number of steps.
    /// </summary>
    /// <param name="history">The historical time series values to align state from.</param>
    /// <param name="steps">The number of future steps to forecast.</param>
    /// <returns>A vector of forecasted values.</returns>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("The model must be trained before forecasting.");
        }

        if (history == null)
        {
            throw new ArgumentNullException(nameof(history), "History cannot be null.");
        }

        if (steps <= 0)
        {
            throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));
        }

        // The fitted smoothing factors are kept; the level, trend and seasonal state are the ones this history
        // leaves, whether or not it is the series the model was fitted on. The forecast then extends that state:
        // the level moves by the trend each step. (Feeding each forecast back as if it had been observed, as this
        // did, lets the trend drift away from the fitted one.)
        // A history as long as the training series starts where training started, so it starts from the fitted
        // initial state (on the training series itself this is the trained state, and the forecast equals Predict
        // on the steps after training). Any other history has its starting level and trend estimated afresh.
        double[] factors = ArimaEstimation.ToDoubles(new Vector<T>(new[] { _alpha, _beta, _gamma }));
        double[] initial = ArimaEstimation.ToDoubles(_initialValues);
        double[] fittedSeasonal = initial.Length > 2 ? initial.Skip(2).ToArray() : Array.Empty<double>();
        var state = history.Length == _trainingLength && initial.Length >= 2
            ? HoltWintersEstimation.StateFrom(
                ArimaEstimation.ToDoubles(history), factors[0], factors[1], factors[2], EsOptions.UseTrend,
                initial[0], initial[1], fittedSeasonal, _additiveSeasonal)
            : HoltWintersEstimation.StateAfter(
                ArimaEstimation.ToDoubles(history), factors[0], factors[1], factors[2], EsOptions.UseTrend,
                Math.Max(Options.SeasonalPeriod, 0), fittedSeasonal, FitHorizon(), _additiveSeasonal);
        return ArimaEstimation.ToVector<T>(
            HoltWintersEstimation.Forecast(state.Level, state.Trend, state.Seasonal, history.Length, steps, _additiveSeasonal));
    }
}

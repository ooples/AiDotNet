using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements a Moving Average (MA) model for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double, decimal).</typeparam>
/// <remarks>
/// <para>
/// MA models predict future values based on past prediction errors (residuals). 
/// The model is defined as: Yt = μ + et + ?1et-1 + ?2et-2 + ... + ?qet-q
/// where Yt is the value at time t, μ is the mean, et is the error term at time t,
/// and ?i are the MA coefficients.
/// </para>
/// 
/// <para>
/// <b>For Beginners:</b>
/// A Moving Average (MA) model predicts future values based on past prediction errors.
/// 
/// Think of it like this: If you've been consistently underestimating or overestimating 
/// values in the past, the MA model learns from these mistakes and adjusts future predictions.
/// 
/// For example, if a weather forecast has been consistently underestimating temperatures 
/// by 2 degrees for several days, an MA model would learn this pattern and adjust its 
/// future predictions upward.
/// 
/// The key parameter of an MA model is 'q', which determines how many past prediction 
/// errors to consider. For instance, with q=3, the model looks at errors from the last 
/// three periods when making a new prediction.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var inputMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create an MA(2) model for forecasting based on past forecast errors
/// var options = new MAModelOptions&lt;double&gt; { MAOrder = 2 };
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new MAModel&lt;double&gt;(options))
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
public partial class MAModel<T> : TimeSeriesModelBase<T>
{
    /// <summary>
    /// Options specific to the MA model, including the order (q) parameter.
    /// </summary>
    private MAModelOptions<T> _maOptions;

    /// <summary>
    /// Coefficients for the moving average component of the model.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b>
    /// These coefficients determine how much each past prediction error influences the current prediction.
    /// For example, if the coefficient for yesterday's error is 0.7, it means yesterday's
    /// error strongly influences today's prediction adjustment.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _maCoefficients;

    /// <summary>
    /// The mean of the time series, used as a baseline for predictions.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b>
    /// This is the average value of your time series. In an MA model, predictions
    /// start with this average value and then get adjusted based on past errors.
    /// </remarks>
    private T _mean;

    /// <summary>
    /// The most recent errors (residuals) from the model's predictions.
    /// Used for generating future predictions.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b>
    /// These are the differences between the model's recent predictions and the actual values.
    /// The model uses these errors to adjust future predictions.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _recentErrors;

    /// <summary>
    /// The variance of the white noise process.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b>
    /// This represents how much random noise is in your data. A higher value indicates
    /// more randomness and less predictability in the time series.
    /// </remarks>
    private T _noiseVariance;

    /// <summary>
    /// The series the model was trained on, kept for in-sample predictions and forecasts from its end.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trainedSeries;

    /// <summary>
    /// Creates a new MA model with the specified options.
    /// </summary>
    /// <param name="options">Options for the MA model, including the order (q) parameter. If null, default options are used.</param>
    /// <remarks>
    /// <b>For Beginners:</b>
    /// This constructor creates a new MA model. You can customize the model by providing options:
    /// - q: How many past prediction errors to consider
    ///
    /// If you don't provide options, default values will be used, but it's usually best
    /// to choose values that make sense for your specific data.
    /// </remarks>
    public MAModel(MAModelOptions<T>? options = null) : base(options ??= new MAModelOptions<T>())
    {
        _maOptions = options;
        _mean = NumOps.Zero;
        _maCoefficients = new Vector<T>(_maOptions.MAOrder);
        _recentErrors = new Vector<T>(_maOptions.MAOrder);
        _noiseVariance = NumOps.One;
        _trainedSeries = Vector<T>.Empty();
        IsTrained = false;
    }

    /// <summary>
    /// Core implementation of the training logic for the MA model.
    /// </summary>
    /// <param name="x">Feature matrix (typically just time indices for MA models).</param>
    /// <param name="y">Target vector (the time series values to be modeled).</param>
    /// <remarks>
    /// <para>
    /// The level (and a trend or seasonal levels when <see cref="TimeSeriesRegressionOptions{T}.Trend"/> asks for
    /// them) and the moving-average coefficients are fitted together by exact Gaussian maximum likelihood, the
    /// estimator of statsmodels' <c>ARIMA(order=(0, 0, q), trend='c')</c>: the Kalman filter evaluates the exact
    /// likelihood from the stationary start, the level is profiled out by generalised least squares, and the
    /// coefficients are searched over the invertible region. This replaced a conditional likelihood on the series
    /// less its sample mean with every coefficient clamped to [-0.99, 0.99], whose forecasts matched no standard
    /// estimator.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// Training an MA model is complex because we can't directly observe the past errors. The method finds the
    /// level and coefficients under which the observed series is most likely.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        if (y == null || y.Length == 0)
        {
            throw new ArgumentException("Time series data cannot be null or empty", nameof(y));
        }

        int q = Math.Max(0, _maOptions.MAOrder);
        if (y.Length <= q)
        {
            throw new ArgumentException($"Time series length ({y.Length}) must be greater than the MA order ({q})", nameof(y));
        }

        _trainedSeries = y.Clone();
        var (deviations, _, ma) = FitBaselineWithArmaErrors(
            ArimaEstimation.ToDoubles(y), 0, q, null, _maOptions.MaxIterations, _maOptions.Tolerance,
            refineFallback: false, out double? likelihoodVariance);
        var theta = new double[q];
        Array.Copy(ma, theta, Math.Min(q, ma.Length));
        _maCoefficients = ArimaEstimation.ToVector<T>(theta);
        _mean = NumOps.FromDouble(DeterministicBaselineAt(0));

        double[] innovations = ArimaEstimation.InnovationsOf(CurrentFit(), deviations);
        // The variance of the estimator that fitted the model: the exact likelihood's concentrated σ² (innovations
        // scaled by their Kalman prediction variances, statsmodels' sigma2), or, when training fell back to the
        // conditional fit, the mean square of that fit's zero-started innovations.
        double variance;
        if (likelihoodVariance.HasValue)
        {
            variance = likelihoodVariance.Value;
        }
        else
        {
            double sum = 0.0;
            foreach (double e in innovations) sum += e * e;
            variance = innovations.Length > 0 ? sum / innovations.Length : 0.0;
        }

        _noiseVariance = NumOps.FromDouble(variance);
        var recent = new double[q];
        for (int i = 0; i < q && innovations.Length - q + i >= 0; i++) recent[i] = innovations[innovations.Length - q + i];
        _recentErrors = ArimaEstimation.ToVector<T>(recent);

        // Store learned coefficients as ModelParameters for GetParameters() / serialization
        ModelParameters = Vector<T>.Concatenate(new Vector<T>(new[] { _mean }), _maCoefficients);
        IsTrained = true;
    }

    /// <summary>
    /// A trained MA model forecasts from the end of the series it was trained on. A checkpoint written before that
    /// series was kept has none, so it is refused on load with a request to retrain (the base class reports it).
    /// </summary>
    private protected override string? MissingFittedState()
        => _trainedSeries.Length == 0 ? "the training series" : null;

    // The differencing polynomial of a series that is not differenced.
    private static readonly double[] NoDifferencing = { 1.0 };

    // The fitted coefficients in the form the shared ARMA recursion takes them.
    private ArmaFit CurrentFit()
    {
        int q = _maCoefficients.Length;
        var maLags = q == 0 ? Array.Empty<int>() : new int[q];
        for (int i = 0; i < q; i++) maLags[i] = i + 1;
        return new ArmaFit
        {
            ArLags = Array.Empty<int>(),
            Ar = Array.Empty<double>(),
            MaLags = maLags,
            Ma = ArimaEstimation.ToDoubles(_maCoefficients),
        };
    }

    /// <summary>
    /// Predicts the value one step past the end of the training series.
    /// </summary>
    /// <param name="input">Not used: an MA model's prediction depends only on the past errors of the series it was trained on, so this is the one-step forecast after the training series. Use <c>Forecast(history, steps)</c> to forecast after another history.</param>
    /// <returns>The one-step-ahead forecast.</returns>
    /// <remarks>
    /// <b>For Beginners:</b>
    /// In an MA model, predictions start with the mean of the series and then get adjusted based on recent
    /// prediction errors.
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        if (!IsTrained || _trainedSeries.Length == 0)
        {
            throw new InvalidOperationException("Model must be trained before making predictions.");
        }

        return Forecast(_trainedSeries, 1)[0];
    }

    /// <summary>
    /// Makes predictions using the trained MA model.
    /// </summary>
    /// <param name="input">One row per time to predict: its time index when training was given one, otherwise its row number.</param>
    /// <returns>A vector of predicted values.</returns>
    /// <remarks>
    /// A time inside the training series gets the one-step prediction from the observations before it; a time past
    /// the end gets the forecast that many steps ahead, which reaches the mean after q steps because future errors
    /// are zero.
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (!IsTrained || _trainedSeries.Length == 0)
        {
            throw new InvalidOperationException("Model must be trained before making predictions.");
        }

        if (input is null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        int[] positions = TimePositions(input);
        double[] values = ArimaEstimation.PredictAt(
            CurrentFit(), NoDifferencing, WithoutBaseline(ArimaEstimation.ToDoubles(_trainedSeries)), positions, exact: true);
        for (int i = 0; i < values.Length; i++) values[i] += DeterministicBaselineAt(positions[i]);
        return ArimaEstimation.ToVector<T>(values);
    }

    /// <summary>
    /// Forecasts <paramref name="steps"/> values past the end of <paramref name="history"/>, a series taken to start
    /// where the training series started: the exact forecast from the Kalman-filtered state of its deviations from
    /// the fitted level, plus the level.
    /// </summary>
    /// <remarks>
    /// With the default <see cref="AiDotNet.Enums.AutoRegressiveTrend.Constant"/> trend of
    /// <see cref="MAModelOptions{T}"/> the forecast reaches the fitted mean after q steps and stays there (issue
    /// #2840). A trend or seasonal baseline asked for explicitly is added at every future time, so the forecast then
    /// reverts to that baseline, not to a fixed mean.
    /// </remarks>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("The model must be trained before forecasting.");
        }

        if (history is null)
        {
            throw new ArgumentNullException(nameof(history));
        }

        if (steps <= 0)
        {
            throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));
        }

        double[] forecast = ArimaEstimation.ForecastSeries(
            CurrentFit(), NoDifferencing, WithoutBaseline(ArimaEstimation.ToDoubles(history)),
            ArimaEstimation.EnsureHorizon(steps), exact: true);
        for (int h = 0; h < forecast.Length; h++) forecast[h] += DeterministicBaselineAt(history.Length + h);
        return ArimaEstimation.ToVector<T>(forecast);
    }

    /// <summary>
    /// Evaluates the model's performance on test data.
    /// </summary>
    /// <param name="xTest">Feature matrix for testing.</param>
    /// <param name="yTest">Actual target values for testing.</param>
    /// <returns>A dictionary of evaluation metrics (MSE, RMSE, MAE, MAPE).</returns>
    /// <remarks>
    /// <b>For Beginners:</b>
    /// This method measures how well the model performs by comparing its predictions
    /// against actual values from a test dataset.
    /// 
    /// It calculates several common error metrics:
    /// - MSE (Mean Squared Error): The average of squared differences between predictions and actual values
    /// - RMSE (Root Mean Squared Error): The square root of MSE, which is in the same units as the original data
    /// - MAE (Mean Absolute Error): The average of absolute differences between predictions and actual values
    /// - MAPE (Mean Absolute Percentage Error): The average percentage difference between predictions and actual values
    /// 
    /// Lower values for all these metrics indicate better performance.
    /// </remarks>
    public override Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        // Check if model has been trained
        if (!IsTrained)
        {
            throw new InvalidOperationException("Model must be trained before evaluation.");
        }

        // Generate predictions for the test data
        Vector<T> predictions = Predict(xTest);

        // Calculate various error metrics
        Dictionary<string, T> metrics = new Dictionary<string, T>();

        // Mean Squared Error (MSE)
        T mse = StatisticsHelper<T>.CalculateMeanSquaredError(yTest, predictions);
        metrics["MSE"] = mse;

        // Root Mean Squared Error (RMSE)
        T rmse = NumOps.Sqrt(mse);
        metrics["RMSE"] = rmse;

        // Mean Absolute Error (MAE)
        T mae = StatisticsHelper<T>.CalculateMeanAbsoluteError(yTest, predictions);
        metrics["MAE"] = mae;

        // Mean Absolute Percentage Error (MAPE)
        T mape = StatisticsHelper<T>.CalculateMeanAbsolutePercentageError(yTest, predictions);
        metrics["MAPE"] = mape;

        return metrics;
    }

    /// <summary>
    /// Serializes the model's state to a binary stream.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <remarks>
    /// <b>For Beginners:</b>
    /// This private method saves the model's internal state to a file or stream.
    /// 
    /// Serialization allows you to:
    /// 1. Save a trained model to disk
    /// 2. Load it later without having to retrain
    /// 3. Share the model with others
    /// 
    /// The method saves all the essential parameters: the order (q) value,
    /// the mean of the series, the MA coefficients, and the recent errors.
    /// </remarks>


    /// <summary>
    /// Deserializes the model's state from a binary stream.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <remarks>
    /// <b>For Beginners:</b>
    /// This private method loads a previously saved model from a file or stream.
    /// 
    /// Deserialization allows you to:
    /// 1. Load a previously trained model
    /// 2. Use it immediately without retraining
    /// 3. Apply the exact same model to new data
    /// 
    /// The method loads all the parameters that were saved during serialization:
    /// the order (q) value, the mean of the series, the MA coefficients, and the recent errors.
    /// </remarks>


    /// <summary>
    /// Gets metadata about the model, including its type, parameters, and configuration.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <b>For Beginners:</b>
    /// This method provides a summary of your model's settings and what it has learned.
    /// 
    /// The metadata includes:
    /// - The type of model (MA)
    /// - The q parameter that defines the model structure
    /// - The MA coefficients that were learned during training
    /// - The mean value that serves as the baseline prediction
    /// 
    /// This information is useful for:
    /// - Documenting your model for future reference
    /// - Comparing different models to see which performs best
    /// - Understanding what patterns the model has identified in your data
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                // MA-specific parameters
                { "Q", _maOptions.MAOrder },
                { "IsTrained", IsTrained },
                
                // Model parameters
                { "MACoefficientsCount", _maCoefficients.Length },
                { "Mean", NumOps.ToDouble(_mean) },
                { "NoiseVariance", NumOps.ToDouble(_noiseVariance) },
                
                // Add specific coefficient values for inspection
                { "MACoefficients", ArimaEstimation.ToDoubles(_maCoefficients) }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };

        return metadata;
    }

    /// <summary>
    /// Creates a new instance of the MA model with the same options.
    /// </summary>
    /// <returns>A new instance of the MA model.</returns>
    /// <remarks>
    /// <b>For Beginners:</b>
    /// This method creates a fresh copy of the model with the same settings.
    /// 
    /// The new copy:
    /// - Has the same q parameter as the original model
    /// - Has the same configuration options
    /// - Is untrained (doesn't have coefficients yet)
    /// 
    /// This is useful when you want to:
    /// - Train multiple versions of the same model on different data
    /// - Create ensemble models that combine predictions from multiple similar models
    /// - Reset a model to start fresh while keeping the same structure
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        // Create a new instance with the same options
        return new MAModel<T>(TimeSeriesRegressionOptions<T>.CopyForModel(_maOptions));
    }
}

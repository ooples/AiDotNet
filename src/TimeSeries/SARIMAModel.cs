using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements a Seasonal Autoregressive Integrated Moving Average (SARIMA) model for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// The SARIMA model extends the ARIMA model by incorporating seasonal components, making it suitable for 
/// data with seasonal patterns. It combines autoregressive (AR), integrated (I), and moving average (MA) 
/// components for both seasonal and non-seasonal parts of the time series.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// SARIMA is used to predict future values in a time series (data collected over time) that has seasonal patterns.
/// Think of it like predicting ice cream sales throughout the year - there's a general trend (maybe increasing over years)
/// and a seasonal pattern (higher in summer, lower in winter). SARIMA can capture both these patterns.
/// 
/// The model has several parameters:
/// - p: How many previous values influence the current value
/// - d: How many times we need to subtract consecutive values to make the data stable
/// - q: How many previous prediction errors influence the current prediction
/// - P, D, Q: The same as above, but for seasonal patterns
/// - m: The length of the seasonal cycle (e.g., 12 for monthly data with yearly patterns)
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var inputMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create a SARIMA model for monthly data with yearly seasonality
/// var options = new SARIMAOptions&lt;double&gt;
/// {
///     LagOrder = 1, ///     SeasonalAROrder = 1, SeasonalDifferencingOrder = 1,
///     SeasonalPeriod = 12
/// };
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new SARIMAModel&lt;double&gt;(options))
///     .Build(trainingMatrix, trainingLabels);
/// Vector&lt;double&gt; forecast = result.Predict(inputMatrix);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Time Series Analysis: Forecasting and Control", "https://doi.org/10.1002/9781118619193", Year = 1970, Authors = "George E. P. Box, Gwilym M. Jenkins")]
public partial class SARIMAModel<T> : TimeSeriesModelBase<T>, IRegressionErrorModel
{
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public SARIMAModel()
        : this(new SARIMAOptions<T>())
    {
    }

    /// <summary>
    /// Stores the configuration options for the SARIMA model.
    /// </summary>
    private readonly SARIMAOptions<T> _sarimaOptions;

    /// <summary>
    /// Coefficients for the non-seasonal autoregressive (AR) component.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _arCoefficients;

    /// <summary>
    /// Coefficients for the non-seasonal moving average (MA) component.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _maCoefficients;

    /// <summary>
    /// Coefficients for the seasonal autoregressive (SAR) component.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _sarCoefficients;

    /// <summary>
    /// Coefficients for the seasonal moving average (SMA) component.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _smaCoefficients;

    /// <summary>
    /// The constant term in the SARIMA model.
    /// </summary>
    private T _constant;

    /// <summary>
    /// Order of the non-seasonal autoregressive component.
    /// </summary>
    private readonly int _p;

    /// <summary>
    /// Order of the non-seasonal moving average component.
    /// </summary>
    private readonly int _q;

    /// <summary>
    /// Order of the non-seasonal differencing.
    /// </summary>
    private readonly int _d;

    /// <summary>
    /// The seasonal period (e.g., 12 for monthly data with yearly seasonality).
    /// </summary>
    private readonly int _m;

    /// <summary>
    /// Order of the seasonal autoregressive component.
    /// </summary>
    private readonly int _P;

    /// <summary>
    /// Order of the seasonal moving average component.
    /// </summary>
    private readonly int _Q;

    /// <summary>
    /// Order of the seasonal differencing.
    /// </summary>
    private readonly int _D;

    /// <summary>Original training series for in-sample Predict(Matrix) with undifferencing.</summary>
    [Buffer]
    private Vector<T> _trainingSeries = Vector<T>.Empty();

    // What the fit settled on: the seasonal period (0 for none) and the differencing orders, taken from the options
    // or chosen from the data.
    private int _fitPeriod;
    private int _fitD;
    private int _fitSeasonalD;

    // The time index the training rows were labelled with (the first column of X).
    private bool _timeIndexKnown;
    private double _timeIndexStart;
    private double _timeIndexStep;

    // Whether the stored regular and seasonal coefficients belong to the multiplicative recursion (an exact
    // maximum-likelihood fit) or to the additive one the Hannan-Rissanen fallback estimated; CurrentFit composes them
    // the way they were fitted.
    private bool _multiplicativeRecursion = true;

    // The format of this model's saved state, written after the base payload (SerializeCore). Format 2: the
    // coefficients of an exact fit compose multiplicatively and _multiplicativeRecursion records how they were fitted.
    // Earlier payloads carry no marker.
    internal const int StateFormatMarker = 0x41524D46; // "ARMF"
    internal const int CurrentStateFormat = 2;

    private ArmaFit CurrentFit() => ArimaEstimation.Compose(
        ArimaEstimation.ToDoubles(_arCoefficients), ArimaEstimation.ToDoubles(_sarCoefficients),
        ArimaEstimation.ToDoubles(_maCoefficients), ArimaEstimation.ToDoubles(_smaCoefficients),
        NumOps.ToDouble(_constant), _fitPeriod, _multiplicativeRecursion);

    /// <summary>Writes the state-format marker after the base payload.</summary>
    protected override void SerializeCore(BinaryWriter writer)
    {
        writer.Write(StateFormatMarker);
        writer.Write(CurrentStateFormat);
    }

    /// <summary>
    /// Reads only the current state format. A payload from an earlier format composed the regular and seasonal
    /// coefficients additively; read now they would compose multiplicatively, a different equation, and forecast
    /// differently without any error, so it is refused and the model must be retrained and saved again.
    /// </summary>
    /// <exception cref="InvalidDataException">The payload is not in the current state format.</exception>
    protected override void DeserializeCore(BinaryReader reader)
    {
        int format = 0;
        if (reader.BaseStream.Length - reader.BaseStream.Position >= 2 * sizeof(int) && reader.ReadInt32() == StateFormatMarker)
        {
            format = reader.ReadInt32();
        }

        if (format != CurrentStateFormat)
        {
            throw new InvalidDataException(
                $"This {GetType().Name} was saved in state format {format}; only format {CurrentStateFormat} can be " +
                "loaded. Earlier formats composed the regular and seasonal coefficients differently, so the saved model " +
                "would forecast with a different equation than it was estimated under. Retrain the model and save it again.");
        }
    }

    /// <inheritdoc />
    double[] IRegressionErrorModel.EstimateRegression(double[][] columns, double[] y)
        => ArimaMaximumLikelihood.FitRegressionWithOrders(
            y, columns, _m, _sarimaOptions.AutoDetectSeasonality, _sarimaOptions.D, _sarimaOptions.SeasonalD,
            _p, _q, _P, _Q, fitIntercept: true, _sarimaOptions.MaxIterations, _sarimaOptions.Tolerance);

    private double[] DifferencingPolynomial() => ArimaEstimation.DifferencingPolynomial(_fitD, _fitSeasonalD, _fitPeriod);

    private Vector<T> Guarded(double[] values) =>
        values.Length == 0 ? Vector<T>.Empty() : GuardPredictions(Tensor<T>.FromVector(ArimaEstimation.ToVector<T>(values)));

    /// <summary>
    /// Initializes a new instance of the SARIMAModel class with the specified options.
    /// </summary>
    /// <param name="options">The configuration options for the SARIMA model.</param>
    public SARIMAModel(SARIMAOptions<T> options) : base(options)
    {
        _sarimaOptions = options;
        _constant = NumOps.Zero;
        _arCoefficients = Vector<T>.Empty();
        _maCoefficients = Vector<T>.Empty();
        _sarCoefficients = Vector<T>.Empty();
        _smaCoefficients = Vector<T>.Empty();
        _p = _sarimaOptions.P;
        _q = _sarimaOptions.Q;
        _d = _sarimaOptions.D;
        _m = _sarimaOptions.SeasonalPeriod;
        _P = _sarimaOptions.SeasonalP;
        _Q = _sarimaOptions.SeasonalQ;
        _D = _sarimaOptions.SeasonalD;

        // Until a fit settles them these are the configured orders, which is also what a checkpoint written before
        // the fitted orders were stored was trained with (differencing left alone meant none in that version).
        _fitPeriod = _m >= 2 ? _m : 0;
        _fitD = Math.Max(0, _d);
        _fitSeasonalD = _fitPeriod >= 2 ? Math.Max(0, _D) : 0;
    }

    /// <summary>
    /// Gets the non-seasonal autoregressive (AR) parameters of the model.
    /// </summary>
    /// <returns>A vector containing the AR parameters.</returns>
    /// <remarks>
    /// <para>
    /// AR parameters represent how much the current value depends on its previous values.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Autoregressive (AR) parameters tell us how much each previous value affects the current value.
    /// For example, if we're predicting today's temperature, these parameters tell us how much
    /// yesterday's temperature, the day before, etc. influence today's temperature.
    /// </para>
    /// </remarks>
    public Vector<T> GetARParameters()
    {
        // The fitted coefficients; zeros of the configured order before training.
        return _arCoefficients.Length > 0 ? _arCoefficients.Clone() : new Vector<T>(_p);
    }

    /// <summary>
    /// Gets the non-seasonal moving average (MA) parameters of the model.
    /// </summary>
    /// <returns>A vector containing the MA parameters.</returns>
    /// <remarks>
    /// <para>
    /// MA parameters represent how much the current value depends on previous prediction errors.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Moving Average (MA) parameters tell us how much each previous prediction error affects the current value.
    /// A prediction error is the difference between what we predicted and what actually happened.
    /// These parameters help the model learn from its mistakes.
    /// </para>
    /// </remarks>
    public Vector<T> GetMAParameters()
    {
        // The fitted coefficients; zeros of the configured order before training.
        return _maCoefficients.Length > 0 ? _maCoefficients.Clone() : new Vector<T>(_q);
    }

    /// <summary>
    /// Gets the seasonal autoregressive (SAR) parameters of the model.
    /// </summary>
    /// <returns>A vector containing the seasonal AR parameters.</returns>
    /// <remarks>
    /// <para>
    /// Seasonal AR parameters represent how much the current value depends on values from previous seasons.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Seasonal Autoregressive parameters are similar to regular AR parameters, but they look at values from
    /// previous seasons rather than just previous time points. For example, if we're predicting July's ice cream sales,
    /// these parameters tell us how much last July's sales influence this July's sales.
    /// </para>
    /// </remarks>
    public Vector<T> GetSeasonalARParameters()
    {
        // The fitted coefficients; zeros of the configured order before training.
        return _sarCoefficients.Length > 0 ? _sarCoefficients.Clone() : new Vector<T>(_P);
    }

    /// <summary>
    /// Gets the seasonal moving average (SMA) parameters of the model.
    /// </summary>
    /// <returns>A vector containing the seasonal MA parameters.</returns>
    /// <remarks>
    /// <para>
    /// Seasonal MA parameters represent how much the current value depends on prediction errors from previous seasons.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Seasonal Moving Average parameters are similar to regular MA parameters, but they look at prediction errors from
    /// previous seasons. They help the model learn from seasonal patterns in its past mistakes.
    /// </para>
    /// </remarks>
    public Vector<T> GetSeasonalMAParameters()
    {
        // The fitted coefficients; zeros of the configured order before training.
        return _smaCoefficients.Length > 0 ? _smaCoefficients.Clone() : new Vector<T>(_Q);
    }

    /// <summary>
    /// Gets the seasonal period used in the model.
    /// </summary>
    /// <returns>The seasonal period (e.g., 12 for monthly data with yearly seasonality).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// The seasonal period is the number of time points after which the pattern repeats.
    /// For example, for monthly data with yearly patterns, the seasonal period is 12.
    /// For weekly data with yearly patterns, it would be 52.
    /// </para>
    /// </remarks>
    public int GetSeasonalPeriod()
    {
        // The period the fit used (detected when none was configured); the configured one before training.
        return IsTrained ? _fitPeriod : _m;
    }


    /// <summary>
    /// Generates predictions using the trained SARIMA model.
    /// </summary>
    /// <param name="input">The input features matrix for which predictions are to be made.</param>
    /// <returns>A vector of predicted values.</returns>
    /// <remarks>
    /// <para>
    /// The prediction process combines:
    /// - Non-seasonal AR component
    /// - Seasonal AR component
    /// - Non-seasonal MA component
    /// - Seasonal MA component
    /// - The constant term
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method makes predictions for future values based on what the model has learned.
    /// It combines several components:
    /// - The effect of recent values (AR component)
    /// - The effect of values from the same season in previous years (seasonal AR)
    /// - The effect of recent prediction errors (MA component)
    /// - The effect of prediction errors from the same season in previous years (seasonal MA)
    /// - A baseline value (constant term)
    /// 
    /// The result is a forecast that accounts for both recent trends and seasonal patterns.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (!IsTrained || _trainingSeries.Length == 0)
            throw new InvalidOperationException("The model must be trained before making predictions.");

        if (input is null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        // Each row asks for a time: its time index when training was given one, otherwise its row number. A time
        // inside training gets the one-step prediction from the observations before it; a time past the end gets
        // the forecast that many steps ahead.
        int[] positions = ArimaEstimation.ResolvePositions(
            ArimaEstimation.FirstColumn(input), input.Rows, _timeIndexKnown, _timeIndexStart, _timeIndexStep, _trainingSeries.Length);
        return Guarded(ArimaEstimation.PredictAt(
            CurrentFit(), DifferencingPolynomial(), ArimaEstimation.ToDoubles(_trainingSeries), positions, exact: true));
    }

    /// <summary>
    /// Evaluates the performance of the trained model on test data.
    /// </summary>
    /// <param name="xTest">The input features matrix for testing.</param>
    /// <param name="yTest">The actual target values for testing.</param>
    /// <returns>A dictionary containing evaluation metrics (MSE, RMSE, MAE).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method tests how well our model performs by comparing its predictions to actual values.
    /// It calculates several error metrics:
    /// - MSE (Mean Squared Error): The average of the squared differences between predictions and actual values
    /// - RMSE (Root Mean Squared Error): The square root of MSE, which gives an error in the same units as the data
    /// - MAE (Mean Absolute Error): The average of the absolute differences between predictions and actual values
    /// 
    /// Lower values for these metrics indicate better model performance.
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

        // Calculate MAE
        T mae = StatisticsHelper<T>.CalculateMeanAbsoluteError(predictions, yTest);
        metrics["MAE"] = mae;

        return metrics;
    }

    /// <summary>
    /// Serializes the model's core parameters to a binary writer.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// Serialization is the process of converting the model's state into a format that can be saved to disk.
    /// This allows you to save a trained model and load it later without having to retrain it.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes the model's core parameters from a binary reader.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// Deserialization is the process of loading a previously saved model from disk.
    /// This method reads the model's parameters from a file and reconstructs the model
    /// exactly as it was when it was saved.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Core implementation of the training logic for the SARIMA model.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This is the core method that performs the actual training of the SARIMA model.
    /// It applies differencing to make the data stationary, then estimates all the components of the
    /// multiplicative model (AR, MA, seasonal AR, seasonal MA and the constant) jointly by exact maximum
    /// likelihood, the estimator statsmodels' SARIMAX uses by default.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        // Validate input data
        if (y == null || y.Length <= 0)
        {
            throw new ArgumentException("Target vector cannot be null or empty", nameof(y));
        }

        // Check if we have enough data for the seasonal component
        // The differencing orders are read here, with the rest of the training-time options, so a value assigned
        // after construction is the one used.
        int configuredD = _sarimaOptions.D;
        int configuredSeasonalD = _sarimaOptions.SeasonalD;
        long minRequiredLength = Math.Max(Math.Max(0L, configuredD) + (long)_m * Math.Max(0, configuredSeasonalD), _p + (long)_P * _m)
            + (long)_m * Math.Max(_P, _Q);
        if (y.Length < minRequiredLength)
        {
            throw new ArgumentException(
                $"Time series is too short (length: {y.Length}) for the specified model parameters. " +
                $"Minimum required length: {minRequiredLength}.", nameof(y));
        }

        // Store original training series for Predict(Matrix) with undifferencing
        _trainingSeries = y.Clone();
        _timeIndexKnown = ArimaEstimation.TryLearnTimeIndex(ArimaEstimation.FirstColumn(x), out _timeIndexStart, out _timeIndexStep);

        // Step 1: settle the seasonal period and the differencing, from the options or from the data
        double[] series = ArimaEstimation.ToDoubles(y);
        (_fitPeriod, _fitD, _fitSeasonalD) = ArimaEstimation.ResolveOrders(
            series, _m, _sarimaOptions.AutoDetectSeasonality,
            configuredD, configuredD < 0,
            configuredSeasonalD, configuredSeasonalD < 0);

        // Step 2: apply seasonal and non-seasonal differencing. A series shorter than the differencing reaches
        // back cannot be forecast from, so it is refused here rather than at the first prediction.
        int degree = DifferencingPolynomial().Length - 1;
        if (series.Length < degree)
        {
            throw new ArgumentException(
                $"Time series is too short (length: {series.Length}) for the model's differencing, which needs at least {degree} values.",
                nameof(y));
        }

        double[] differenced = ArimaEstimation.ApplyDifferencing(series, DifferencingPolynomial());

        // Step 3: fit the regular and seasonal coefficients jointly by exact maximum likelihood of the
        // multiplicative model φ(L) Φ(L^m) w = θ(L) Θ(L^m) e (the estimator statsmodels' SARIMAX uses by
        // default), starting from the Hannan-Rissanen regression. The constant is the mean of an undifferenced
        // series and the drift of a once-differenced one; past one difference it would be a quadratic trend,
        // which is not fitted.
        int p = Math.Max(0, _p);
        int q = Math.Max(0, _q);
        int seasonalP = _fitPeriod >= 2 ? Math.Max(0, _P) : 0;
        int seasonalQ = _fitPeriod >= 2 ? Math.Max(0, _Q) : 0;
        var (ar, seasonalAr, ma, seasonalMa, intercept, multiplicative, _) = ArimaMaximumLikelihood.FitSeasonal(
            differenced, p, q, seasonalP, seasonalQ, _fitPeriod,
            constant: _fitD + _fitSeasonalD <= 1,
            _sarimaOptions.MaxIterations,
            _sarimaOptions.Tolerance,
            TrainingCancellationToken);

        _arCoefficients = ArimaEstimation.ToVector<T>(ar);
        _sarCoefficients = ArimaEstimation.ToVector<T>(seasonalAr);
        _multiplicativeRecursion = multiplicative;
        _maCoefficients = ArimaEstimation.ToVector<T>(ma);
        _smaCoefficients = ArimaEstimation.ToVector<T>(seasonalMa);
        _constant = NumOps.FromDouble(intercept);

        // Store learned coefficients as ModelParameters for GetParameters() / serialization
        // [constant, AR..., MA..., SAR..., SMA...]
        ModelParameters = Vector<T>.Concatenate(
            new Vector<T>(new[] { _constant }), _arCoefficients, _maCoefficients, _sarCoefficients, _smaCoefficients);
    }

    // Predict(history, horizon) is Forecast(history, horizon): PredictSingle does not take a history (it takes lags newest first and recent errors),
    // so the generic recursion, which hands PredictSingle the history, is not this model's history prediction.
    private protected override bool LookbackPredictIsForecast => true;

    /// <summary>
    /// Predicts a single value based on the input vector.
    /// </summary>
    /// <param name="input">The recent values of the series, newest first (<c>input[k - 1]</c> is the value k steps back), at least max(p, P·m) of them, optionally followed by the most recent one-step errors, newest first (up to max(q, (Q - 1)·m + 1) of them; missing errors count as zero). It is not a history oldest first: use <c>Forecast(history, steps)</c> for the values after a history.</param>
    /// <returns>The predicted value.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method predicts a single future value based on historical data provided in the input.
    /// The input should contain the recent history needed to make a prediction.
    /// 
    /// For a SARIMA model, the input should include:
    /// - At least p values for the non-seasonal AR component
    /// - At least P*m values for the seasonal AR component
    /// - Recent errors for the MA components (though these are often set to zero if unknown)
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        if (input == null)
        {
            throw new ArgumentNullException(nameof(input), "Input vector cannot be null");
        }

        int minRequiredInputLength = Math.Max(_p, _P * _fitPeriod);
        if (input.Length < minRequiredInputLength)
        {
            throw new ArgumentException(
                $"Input vector is too short. Length: {input.Length}, required: {minRequiredInputLength}",
                nameof(input));
        }

        // Past the lags and the errors the MA terms read, a value has no place in the layout: a longer input is a
        // history of values (oldest first), which used to be read as lags newest first and recent errors.
        int maxErrors = Math.Max(_q, _fitPeriod > 0 && _Q > 0 ? (_Q - 1) * _fitPeriod + 1 : 0);
        int maxInputLength = minRequiredInputLength + maxErrors;
        if (input.Length > maxInputLength)
        {
            throw new ArgumentException(
                $"Input vector is too long. Length: {input.Length}, at most: {maxInputLength} ({minRequiredInputLength} recent " +
                $"values, newest first, then up to {maxErrors} recent errors). To forecast the values after a history, use Forecast(history, steps).",
                nameof(input));
        }

        T prediction = _constant;

        // Non-seasonal AR: φ_j · input[j]
        prediction = NumOps.Add(prediction,
            TimeSeriesEngineOps<T>.DotPrefix(_arCoefficients, input, Math.Min(_p, input.Length)));

        // Seasonal AR: Φ_j · input[(j + 1)·m - 1] while that lag is inside the input
        int seasonalCount = _fitPeriod > 0 ? Math.Min(_P, input.Length / _fitPeriod) : 0;
        if (seasonalCount > 0)
        {
            var seasonalLags = TimeSeriesEngineOps<T>.Gather(input, Enumerable.Range(0, seasonalCount).Select(j => (j + 1) * _fitPeriod - 1));
            prediction = NumOps.Add(prediction, Engine.DotProduct(_sarCoefficients.GetSubVector(0, seasonalCount), seasonalLags));
        }

        if (input.Length > minRequiredInputLength)
        {
            int errorStartIndex = minRequiredInputLength;
            int errorLength = input.Length - errorStartIndex;
            var errors = input.GetSubVector(errorStartIndex, errorLength);

            // Non-seasonal MA: θ_j · e[j]
            prediction = NumOps.Add(prediction,
                TimeSeriesEngineOps<T>.DotPrefix(_maCoefficients, errors, Math.Min(_q, errorLength)));

            // Seasonal MA: Θ_j · e[j·m] while j·m is inside the residuals
            int seasonalErrorCount = _fitPeriod > 0 ? Math.Min(_Q, (errorLength + _fitPeriod - 1) / _fitPeriod) : 0;
            if (seasonalErrorCount > 0)
            {
                var seasonalErrors = TimeSeriesEngineOps<T>.Gather(errors, Enumerable.Range(0, seasonalErrorCount).Select(j => j * _fitPeriod));
                prediction = NumOps.Add(prediction,
                    Engine.DotProduct(_smaCoefficients.GetSubVector(0, seasonalErrorCount), seasonalErrors));
            }
        }

        return prediction;
    }

    /// <summary>
    /// Forecasts future values using the trained SARIMA model, properly handling both
    /// regular and seasonal differencing.
    /// </summary>
    /// <param name="history">The historical time series values.</param>
    /// <param name="steps">The number of future steps to forecast.</param>
    /// <returns>A vector of forecasted values in the original (undifferenced) scale.</returns>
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

        // The lags and the differencing the fit used, so the requirement here is the one training applied.
        long minRequiredLength = Math.Max(_p, (long)_P * _fitPeriod) + _fitD + (long)_fitSeasonalD * _fitPeriod;
        if (history.Length < minRequiredLength)
        {
            throw new ArgumentException(
                $"History length ({history.Length}) is too short for the configured SARIMA parameters. " +
                $"Minimum required length: {minRequiredLength}.",
                nameof(history));
        }

        // Difference the history, run the fitted recursion forward from the innovations the history implies
        // (the moving-average terms carry them into the first steps), and integrate back.
        return Guarded(ArimaEstimation.ForecastSeries(
            CurrentFit(), DifferencingPolynomial(), ArimaEstimation.ToDoubles(history), steps, exact: true));
    }

    /// <summary>
    /// Gets metadata about the model, including its type, parameters, and configuration.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method provides information about the model's configuration and parameters.
    /// It's useful for:
    /// - Comparing different models
    /// - Documenting the model's specifications
    /// - Tracking which parameters worked best for different datasets
    /// - Saving model metadata along with predictions
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                // SARIMA parameters
                { "P", _p },
                { "D", IsTrained ? _fitD : _d },
                { "Q", _q },
                { "SeasonalP", _P },
                { "SeasonalD", IsTrained ? _fitSeasonalD : _D },
                { "SeasonalQ", _Q },
                { "SeasonalPeriod", IsTrained ? _fitPeriod : _m },
            
                // Model coefficients
                { "ARCoefficientsCount", _arCoefficients?.Length ?? 0 },
                { "MACoefficientsCount", _maCoefficients?.Length ?? 0 },
                { "SARCoefficientsCount", _sarCoefficients?.Length ?? 0 },
                { "SMACoefficientsCount", _smaCoefficients?.Length ?? 0 },
                { "Constant", Convert.ToDouble(_constant) },
            
                // Coefficient values if not too large
                { "ARCoefficients", _arCoefficients?.Select(c => Convert.ToDouble(c)).ToArray() ?? [] },
                { "MACoefficients", _maCoefficients?.Select(c => Convert.ToDouble(c)).ToArray() ?? [] },
                { "SARCoefficients", _sarCoefficients ?.Select(c => Convert.ToDouble(c)).ToArray() ??[] },
                { "SMACoefficients", _smaCoefficients ?.Select(c => Convert.ToDouble(c)).ToArray() ??[] },
            
                // Additional settings from options
                { "MaxIterations", _sarimaOptions.MaxIterations },
                { "Tolerance", _sarimaOptions.Tolerance }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };

        return metadata;
    }

    /// <summary>
    /// Creates a new instance of the SARIMA model with the same options.
    /// </summary>
    /// <returns>A new instance of the SARIMA model.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method creates a fresh copy of the model with the same settings but no trained coefficients.
    /// It's useful when you want to:
    /// - Train the same model structure on different data
    /// - Create multiple versions of the same model for ensemble methods
    /// - Start fresh with the same configuration after experimenting
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        // A copy of the options, which keeps "left to the model" settings left to the model.
        return new SARIMAModel<T>(new SARIMAOptions<T>(_sarimaOptions));
    }
}

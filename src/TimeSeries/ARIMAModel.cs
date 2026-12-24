using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements an ARIMA (AutoRegressive Integrated Moving Average) model for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double, decimal).</typeparam>
/// <remarks>
/// <para>
/// ARIMA models are widely used for time series forecasting. The model combines three components:
/// - AR (AutoRegressive): Uses the dependent relationship between an observation and a number of lagged observations
/// - I (Integrated): Uses differencing of observations to make the time series stationary
/// - MA (Moving Average): Uses the dependency between an observation and residual errors from a moving average model
/// </para>
/// 
/// <para><b>For Beginners:</b>
/// ARIMA is a popular technique for analyzing and forecasting time series data (data collected over time,
/// like stock prices, temperature readings, or monthly sales figures).</para>
/// <para>Think of ARIMA as combining three different approaches:</para>
/// <list type="number">
/// <item>AutoRegressive (AR): Looks at past values to predict future values. For example, today's
///    temperature might be related to yesterday's temperature.</item>
/// <item>Integrated (I): Transforms the data to make it easier to analyze by removing trends.
///    For example, instead of looking at temperatures directly, we might look at how they
///    change from day to day.</item>
/// <item>Moving Average (MA): Looks at past prediction errors to improve future predictions.
///    For example, if we consistently underestimate temperature, we can adjust for that.</item>
/// </list>
/// <para>The model has three key parameters (p, d, q):</para>
/// <list type="bullet">
/// <item>p: How many past values to look at (AR component)</item>
/// <item>d: How many times to difference the data (I component)</item>
/// <item>q: How many past prediction errors to consider (MA component)</item>
/// </list>
/// </remarks>
/// <example>
/// <code>
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0 }, { 2.0 }, { 3.0 }, { 4.0 } });
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 112, 118, 132, 129 });
///
/// // Create an ARIMA(1,1,1) model for non-stationary time series
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ARIMAModel&lt;double&gt;(new ARIMAOptions&lt;double&gt;()))
///     .Build(trainingMatrix, trainingLabels);
///
/// var inputMatrix = new Matrix&lt;double&gt;(new double[,] { { 5.0 }, { 6.0 } });
/// Vector&lt;double&gt; forecast = result.Predict(inputMatrix);
///
/// var timeSeries = new Vector&lt;double&gt;(new double[] { 112, 118, 132, 129 });
/// Vector&lt;double&gt; anomalyScores = result.ComputeAnomalyScores(timeSeries);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Time Series Analysis: Forecasting and Control", "https://doi.org/10.1002/9781118619193", Year = 1970, Authors = "George E. P. Box, Gwilym M. Jenkins")]
public partial class ARIMAModel<T> : TimeSeriesModelBase<T>, IRegressionErrorModel
{
    /// <summary>
    /// Options specific to the ARIMA model, including p, d, and q parameters.
    /// </summary>
    private ARIMAOptions<T> _arimaOptions;

    /// <summary>
    /// Coefficients for the autoregressive (AR) component of the model.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// These coefficients determine how much each past value influences the prediction.
    /// For example, if the coefficient for yesterday's value is 0.7, it means yesterday's
    /// value has a strong influence on today's prediction.</para>
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _arCoefficients;

    /// <summary>
    /// Coefficients for the moving average (MA) component of the model.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// These coefficients determine how much each past prediction error influences the prediction.
    /// They help the model learn from its mistakes. For example, if the model consistently
    /// underpredicts, these coefficients help correct that bias.</para>
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _maCoefficients;

    /// <summary>
    /// The constant term in the ARIMA equation.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This is like the "baseline" value in the prediction, before considering the effects
    /// of past values and errors. It's similar to the y-intercept in a linear equation.</para>
    /// </remarks>
    private T _constant;

    /// <summary>
    /// The anomaly detection threshold computed during training.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This value represents the cutoff for determining if a prediction error is large enough
    /// to be considered an anomaly. It's computed from the training data residuals.</para>
    /// </remarks>
    private T _anomalyThreshold;
    private bool _hasAnomalyThreshold;

    // Files written before the flag existed carry only the threshold, which was zero without a calibration.
    private bool HasAnomalyThreshold => _hasAnomalyThreshold || !NumOps.Equals(_anomalyThreshold, NumOps.Zero);

    /// <summary>
    /// The standard deviation of residuals computed during training.
    /// </summary>
    private T _residualStdDev;

    /// <summary>
    /// The mean of residuals computed during training.
    /// </summary>
    private T _residualMean;

    /// <summary>
    /// Stored original training series for in-sample prediction and Forecast initialization.
    /// </summary>
    [Buffer]
    private Vector<T> _trainingSeries = Vector<T>.Empty();

    // What the fit settled on: the seasonal period (0 for none) and the differencing orders, taken from the options
    // or chosen from the data.
    private int _fitPeriod;
    private int _fitD;
    private int _fitSeasonalD;

    // Coefficients on the seasonal lags (period, 2 x period, ...), fitted when the series has a seasonal period.
    private double[] _seasonalArCoefficients = Array.Empty<double>();
    private double[] _seasonalMaCoefficients = Array.Empty<double>();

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
        ArimaEstimation.ToDoubles(_arCoefficients), _seasonalArCoefficients,
        ArimaEstimation.ToDoubles(_maCoefficients), _seasonalMaCoefficients,
        NumOps.ToDouble(_constant), _fitPeriod, _multiplicativeRecursion);

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // A file saved before the flag existed must not inherit a previous fit's threshold.
        state.ResetWhenAbsent("ARIMAModel._hasAnomalyThreshold", () =>
        {
            _hasAnomalyThreshold = false;
            _anomalyThreshold = NumOps.Zero;
        });
    }

    /// <inheritdoc/>
    public override void Reset()
    {
        base.Reset();
        _hasAnomalyThreshold = false;
        _anomalyThreshold = _residualMean = _residualStdDev = NumOps.Zero;
    }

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
            y, columns, _arimaOptions.SeasonalPeriod, _arimaOptions.AutoDetectSeasonality, _arimaOptions.D, _arimaOptions.SeasonalD,
            _arimaOptions.P, _arimaOptions.Q, _arimaOptions.SeasonalP, _arimaOptions.SeasonalQ, _arimaOptions.FitIntercept,
            _arimaOptions.MaxIterations, _arimaOptions.Tolerance,
            levelOnly: _arimaOptions.Trend == AutoRegressiveTrend.Constant);

    private double[] DifferencingPolynomial() => ArimaEstimation.DifferencingPolynomial(_fitD, _fitSeasonalD, _fitPeriod);

    private Vector<T> Guarded(double[] values) =>
        values.Length == 0 ? Vector<T>.Empty() : GuardPredictions(Tensor<T>.FromVector(ArimaEstimation.ToVector<T>(values)));

    // The first index anomaly scoring covers: past the configured lag order, and past the points where the
    // differencing and the autoregressive lags do not yet have their history.
    private int FirstScorableIndex() =>
        Math.Max(_arimaOptions.LagOrder, ArimaEstimation.FirstModelledIndex(CurrentFit(), DifferencingPolynomial()));

    // The one-step prediction of every value of a series from the values before it.
    private Vector<T> OneStepPredictions(Vector<T> series) => ArimaEstimation.ToVector<T>(
        ArimaEstimation.FittedSeries(CurrentFit(), DifferencingPolynomial(), ArimaEstimation.ToDoubles(series)));

    /// <summary>
    /// Creates a new ARIMA model with the specified options.
    /// </summary>
    /// <param name="options">Options for the ARIMA model, including p, d, and q parameters. If null, default options are used.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This constructor creates a new ARIMA model. You can customize the model by providing options:</para>
    /// <list type="bullet">
    /// <item>p: How many past values to consider (AR order)</item>
    /// <item>d: How many times to difference the data to remove trends</item>
    /// <item>q: How many past prediction errors to consider (MA order)</item>
    /// </list>
    /// <para>If you don't provide options, default values will be used, but it's usually best
    /// to choose values that make sense for your specific data.</para>
    /// </remarks>
    public ARIMAModel(ARIMAOptions<T>? options = null) : base(options ??= new())
    {
        _arimaOptions = options;
        _constant = NumOps.Zero;
        _arCoefficients = Vector<T>.Empty();
        _maCoefficients = Vector<T>.Empty();
        _anomalyThreshold = NumOps.Zero;
        _residualStdDev = NumOps.Zero;
        _residualMean = NumOps.Zero;

        // Until a fit settles them these are the configured orders, which is also what a checkpoint written before
        // the fitted orders were stored was trained with: no seasonal terms, and D as configured (1 when it was
        // left at that version's default).
        _fitD = _arimaOptions.D >= 0 ? _arimaOptions.D : 1;
    }

    /// <summary>
    /// Makes predictions using the trained ARIMA model.
    /// </summary>
    /// <param name="input">Input matrix for prediction (typically just time indices for future periods).</param>
    /// <returns>A vector of predicted values.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This method uses the trained ARIMA model to forecast future values.</para>
    /// <para>The prediction process:</para>
    /// <list type="number">
    /// <item>Starts with the constant term as a base value</item>
    /// <item>Adds the effects of past observations (AR component)</item>
    /// <item>Adds the effects of past prediction errors (MA component)</item>
    /// <item>For each prediction, updates the history used for the next prediction</item>
    /// </list>
    /// <para>Note: For pure time series forecasting, the input parameter might just indicate
    /// how many future periods to predict.</para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (!IsTrained || _trainingSeries.Length == 0)
        {
            throw new InvalidOperationException("Model has not been trained. Call Train() before Predict().");
        }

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
    /// Evaluates the model's performance on test data.
    /// </summary>
    /// <param name="xTest">Feature matrix for testing.</param>
    /// <param name="yTest">Actual target values for testing.</param>
    /// <returns>A dictionary of evaluation metrics (MSE, RMSE, MAE).</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This method measures how well the model performs by comparing its predictions
    /// against actual values from a test dataset.</para>
    /// <para>It calculates several common error metrics:</para>
    /// <list type="bullet">
    /// <item>MSE (Mean Squared Error): The average of squared differences between predictions and actual values</item>
    /// <item>RMSE (Root Mean Squared Error): The square root of MSE, which is in the same units as the original data</item>
    /// <item>MAE (Mean Absolute Error): The average of absolute differences between predictions and actual values</item>
    /// </list>
    /// <para>Lower values for all these metrics indicate better performance.</para>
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
    /// Serializes the model's state to a binary stream.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This private method saves the model's internal state to a file or stream.</para>
    /// <para>Serialization allows you to:</para>
    /// <list type="number">
    /// <item>Save a trained model to disk</item>
    /// <item>Load it later without having to retrain</item>
    /// <item>Share the model with others</item>
    /// </list>
    /// <para>The method saves all the essential parameters: the p, d, q values,
    /// the constant term, and the AR and MA coefficients.</para>
    /// </remarks>


    /// <summary>
    /// Deserializes the model's state from a binary stream.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This private method loads a previously saved model from a file or stream.</para>
    /// <para>Deserialization allows you to:</para>
    /// <list type="number">
    /// <item>Load a previously trained model</item>
    /// <item>Use it immediately without retraining</item>
    /// <item>Apply the exact same model to new data</item>
    /// </list>
    /// <para>The method loads all the parameters that were saved during serialization:
    /// the p, d, q values, the constant term, and the AR and MA coefficients.</para>
    /// </remarks>


    /// <summary>
    /// Core implementation of the training logic for the ARIMA model.
    /// </summary>
    /// <param name="x">Feature matrix (typically just time indices for ARIMA models).</param>
    /// <param name="y">Target vector (the time series values to be modeled).</param>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This method contains the core implementation of the training process. It:</para>
    /// <list type="number">
    /// <item>Differences the data to remove trends (the "I" in ARIMA)</item>
    /// <item>Estimates the AR and MA coefficients (regular and seasonal, multiplied together) and the constant
    /// jointly by exact maximum likelihood, the estimator statsmodels' ARIMA uses by default</item>
    /// </list>
    /// <para>This implementation follows the same process as the public Train method but
    /// provides the actual mechanism that fits the model to your data.</para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        // Store original training series for Predict(Matrix) in-sample support
        _trainingSeries = y.Clone();
        _timeIndexKnown = ArimaEstimation.TryLearnTimeIndex(ArimaEstimation.FirstColumn(x), out _timeIndexStart, out _timeIndexStep);

        // Step 1: settle the seasonal period and the differencing, from the options or from the data
        double[] series = ArimaEstimation.ToDoubles(y);
        (_fitPeriod, _fitD, _fitSeasonalD) = ArimaEstimation.ResolveOrders(
            series, _arimaOptions.SeasonalPeriod, _arimaOptions.AutoDetectSeasonality,
            _arimaOptions.D, _arimaOptions.D < 0,
            _arimaOptions.SeasonalD, _arimaOptions.SeasonalD < 0);

        // Step 2: difference the series to make it stationary. A series shorter than the differencing reaches
        // back cannot be forecast from, so it is refused here rather than at the first prediction.
        int degree = DifferencingPolynomial().Length - 1;
        if (series.Length < degree)
        {
            throw new ArgumentException(
                $"Time series is too short (length: {series.Length}) for the model's differencing, which needs at least {degree} values.",
                nameof(y));
        }

        double[] differenced = ArimaEstimation.ApplyDifferencing(series, DifferencingPolynomial());

        // Step 3: fit every coefficient together by exact maximum likelihood (the estimator statsmodels' ARIMA and
        // SARIMAX use by default), starting from the Hannan-Rissanen regression. The regular and seasonal
        // polynomials multiply. The constant is the mean of an undifferenced series and the drift of a
        // once-differenced one; past one difference it would be a quadratic trend, which is not fitted.
        int p = Math.Max(0, _arimaOptions.P);
        int q = Math.Max(0, _arimaOptions.Q);
        int seasonalP = _fitPeriod >= 2 ? Math.Max(0, _arimaOptions.SeasonalP) : 0;
        int seasonalQ = _fitPeriod >= 2 ? Math.Max(0, _arimaOptions.SeasonalQ) : 0;
        var (ar, seasonalAr, ma, seasonalMa, intercept, multiplicative, fit) = ArimaMaximumLikelihood.FitSeasonal(
            differenced, p, q, seasonalP, seasonalQ, _fitPeriod,
            constant: _arimaOptions.FitIntercept && _fitD + _fitSeasonalD <= 1,
            _arimaOptions.MaxIterations,
            _arimaOptions.Tolerance,
            TrainingCancellationToken);

        _arCoefficients = ArimaEstimation.ToVector<T>(ar);
        _seasonalArCoefficients = seasonalAr;
        _multiplicativeRecursion = multiplicative;
        _maCoefficients = ArimaEstimation.ToVector<T>(ma);
        _seasonalMaCoefficients = seasonalMa;
        _constant = NumOps.FromDouble(intercept);

        // Step 4: If anomaly detection is enabled, compute threshold from the one-step innovations
        if (_arimaOptions.EnableAnomalyDetection)
        {
            int warmup = fit.ArLags.Length == 0 ? 0 : fit.ArLags.Max();
            ComputeAnomalyThreshold(ArimaEstimation.ToVector<T>(fit.Residuals.Skip(warmup).ToArray()));
            _hasAnomalyThreshold = true;
        }

        // Store learned coefficients as ModelParameters for GetParameters() / serialization
        // [constant, AR..., MA...]
        ModelParameters = Vector<T>.Concatenate(new Vector<T>(new[] { _constant }), _arCoefficients, _maCoefficients);
    }

    /// <summary>
    /// Computes the anomaly detection threshold from training residuals.
    /// </summary>
    /// <param name="residuals">The residuals from training.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This method calculates what counts as "normal" variation in your data by looking at how
    /// far off the model's predictions were during training. It then sets a threshold so that
    /// only unusually large errors get flagged as anomalies.</para>
    /// </remarks>
    private void ComputeAnomalyThreshold(Vector<T> residuals)
    {
        if (residuals.Length == 0)
        {
            _residualMean = NumOps.Zero;
            _residualStdDev = NumOps.One;
            _anomalyThreshold = NumOps.FromDouble(_arimaOptions.AnomalyThresholdSigma);
            return;
        }

        // Mean and standard deviation of the absolute residuals, summed in double
        (_residualMean, _residualStdDev) = AbsoluteResidualStatistics(residuals);

        // If std dev is zero (all residuals are the same), use a small default
        if (NumOps.Equals(_residualStdDev, NumOps.Zero))
        {
            _residualStdDev = NumOps.FromDouble(0.001);
        }

        // Threshold = mean + (sigma * stddev)
        _anomalyThreshold = NumOps.Add(
            _residualMean,
            NumOps.Multiply(NumOps.FromDouble(_arimaOptions.AnomalyThresholdSigma), _residualStdDev)
        );
    }

    // Predict(history, horizon) is Forecast(history, horizon): PredictSingle does not take a history (it takes lags newest first),
    // so the generic recursion, which hands PredictSingle the history, is not this model's history prediction.
    private protected override bool LookbackPredictIsForecast => true;

    /// <summary>
    /// Predicts a single value based on the input vector.
    /// </summary>
    /// <param name="input">The most recent values of the (differenced) series, newest first: <c>input[k - 1]</c> is the value k steps back. At most as many values as the largest autoregressive lag the fit uses (p + P·s with a seasonal part; none for a fit without autoregressive terms); lags past the end of a shorter input are left out, and the moving-average terms contribute nothing because no innovations are passed. It is not a history oldest first: use <c>Forecast(history, steps)</c> for the values after a history.</param>
    /// <returns>The predicted value.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This method generates a single prediction based on your input data.</para>
    /// <para>The prediction process:</para>
    /// <list type="number">
    /// <item>Starts with the constant term as the baseline value</item>
    /// <item>Adds the influence of past observations (AR component)</item>
    /// <item>(The MA component contributes nothing here: no past prediction errors are passed.)</item>
    /// </list>
    /// <para>This is useful when you need just one prediction rather than a whole series.
    /// For example, if you want to predict tomorrow's temperature specifically,
    /// rather than temperatures for the next week.</para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        // Start with the constant term as the baseline prediction
        T prediction = _constant;

        // Check if model has been trained
        if (!IsTrained)
        {
            throw new InvalidOperationException("Model must be trained before making predictions.");
        }

        // The input holds the most recent values of the (differenced) series, newest first: input[0] is one step
        // back, input[k - 1] is k steps back. No innovations are passed, so the moving-average terms contribute
        // nothing here.
        // The autoregressive part is the product φ(L) Φ(L^s): every lag of it the input reaches, the value k steps
        // back being input[k - 1].
        if (input is null) throw new ArgumentNullException(nameof(input));
        var fit = CurrentFit();
        // A longer input has no place in the lag layout: it is a history (oldest first), which used to be read as
        // lags newest first and gave a value on another scale (-116.5 for a series heading to 160). With no
        // autoregressive lag (a pure MA fit) only the empty vector fits the layout.
        int largestLag = fit.ArLags.Length == 0 ? 0 : fit.ArLags.Max();
        if (input.Length > largestLag)
        {
            throw new ArgumentException(
                $"Input length ({input.Length}) exceeds the largest autoregressive lag ({largestLag}): ARIMA PredictSingle takes " +
                "the most recent values of the (differenced) series, newest first. To forecast the values after a history, use Forecast(history, steps).",
                nameof(input));
        }

        int[] reached = Enumerable.Range(0, fit.ArLags.Length).Where(i => fit.ArLags[i] <= input.Length).ToArray();
        if (reached.Length > 0)
        {
            var lagged = TimeSeriesEngineOps<T>.Gather(input, reached.Select(i => fit.ArLags[i] - 1));
            var coefficients = ArimaEstimation.ToVector<T>(reached.Select(i => fit.Ar[i]).ToArray());
            prediction = NumOps.Add(prediction, Engine.DotProduct(coefficients, lagged));
        }

        return prediction;
    }

    /// <summary>
    /// Forecasts future values using the trained ARIMA model, properly handling differencing.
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
    /// <para><b>For Beginners:</b>
    /// This method provides a summary of your model's settings and what it has learned.</para>
    /// <para>The metadata includes:</para>
    /// <list type="bullet">
    /// <item>The type of model (ARIMA)</item>
    /// <item>The p, d, and q parameters that define the model structure</item>
    /// <item>The AR and MA coefficients that were learned during training</item>
    /// <item>The constant term that serves as the baseline prediction</item>
    /// </list>
    /// <para>This information is useful for:</para>
    /// <list type="bullet">
    /// <item>Documenting your model for future reference</item>
    /// <item>Comparing different models to see which performs best</item>
    /// <item>Understanding what patterns the model has identified in your data</item>
    /// </list>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                // ARIMA-specific parameters
                { "P", _arimaOptions.P },
                { "D", IsTrained ? _fitD : _arimaOptions.D },
                { "SeasonalD", _fitSeasonalD },
                { "SeasonalPeriod", _fitPeriod },
                { "Q", _arimaOptions.Q },
            
                // Model coefficients, as copies: a caller may write to what it is given, and that write must not
                // reach the coefficients the model forecasts with.
                { "ARCoefficientsCount", _arCoefficients.Length },
                { "ARCoefficients", _arCoefficients.Clone() },
                { "MACoefficients", _maCoefficients.Clone() },
                { "MACoefficientsCount", _maCoefficients.Length },
                { "Constant", Convert.ToDouble(_constant) },
            
                // Additional settings from options
                { "LagOrder", _arimaOptions.LagOrder }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };

        return metadata;
    }

    /// <summary>
    /// Creates a new instance of the ARIMA model with the same options.
    /// </summary>
    /// <returns>A new instance of the ARIMA model.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This method creates a fresh copy of the model with the same settings.</para>
    /// <para>The new copy:</para>
    /// <list type="bullet">
    /// <item>Has the same p, d, and q parameters as the original model</item>
    /// <item>Has the same configuration options</item>
    /// <item>Is untrained (doesn't have coefficients yet)</item>
    /// </list>
    /// <para>This is useful when you want to:</para>
    /// <list type="bullet">
    /// <item>Train multiple versions of the same model on different data</item>
    /// <item>Create ensemble models that combine predictions from multiple similar models</item>
    /// <item>Reset a model to start fresh while keeping the same structure</item>
    /// </list>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        // Create a new instance with the same options
        return new ARIMAModel<T>(TimeSeriesRegressionOptions<T>.CopyForModel(_arimaOptions));
    }

    /// <summary>
    /// Detects anomalies in a time series by comparing predictions to actual values.
    /// </summary>
    /// <param name="timeSeries">The time series data to analyze for anomalies.</param>
    /// <returns>A boolean array where true indicates an anomaly at that position.</returns>
    /// <remarks>
    /// <para>
    /// This method uses the ARIMA model to predict each point in the time series based on
    /// previous values, then flags points where the prediction error exceeds the anomaly threshold
    /// computed during training.
    /// </para>
    /// <para><b>For Beginners:</b> This method goes through your time series and identifies
    /// points that are "unusual" compared to what the model would expect. A point is considered
    /// an anomaly if the difference between the actual value and the predicted value is larger
    /// than the threshold learned during training.
    ///
    /// Example use case: If you have daily sales data, this method can identify days where
    /// sales were abnormally high or low compared to the typical pattern.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// Thrown when the model hasn't been trained yet or when anomaly detection wasn't enabled during training.
    /// </exception>
    public bool[] DetectAnomalies(Vector<T> timeSeries)
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("Model must be trained before detecting anomalies.");
        }

        if (!_arimaOptions.EnableAnomalyDetection || !HasAnomalyThreshold)
        {
            throw new InvalidOperationException("Anomaly detection was not enabled during training. " +
                "Set EnableAnomalyDetection = true in ARIMAOptions and retrain the model.");
        }

        var scores = ComputeAnomalyScores(timeSeries);
        return TimeSeriesEngineOps<T>.GreaterThan(scores, _anomalyThreshold);
    }

    /// <summary>
    /// Computes anomaly scores for each point in a time series.
    /// </summary>
    /// <param name="timeSeries">The time series data to analyze.</param>
    /// <returns>A vector of anomaly scores (absolute prediction errors) for each point.</returns>
    /// <remarks>
    /// <para>
    /// The anomaly score is the absolute difference between the actual value and the predicted value.
    /// Higher scores indicate more anomalous points. The first few points (up to the lag order)
    /// will have a score of zero since there isn't enough history to make predictions.
    /// </para>
    /// <para><b>For Beginners:</b> Instead of just saying "anomaly or not", this method tells you
    /// exactly how unusual each point is. A score of 0 means the value matches the prediction perfectly.
    /// Higher scores mean the value was more unexpected.
    ///
    /// You can use these scores to:
    /// - Rank anomalies by severity (higher score = more unusual)
    /// - Set your own custom threshold
    /// - Visualize the anomaly intensity over time
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">Thrown when the model hasn't been trained yet.</exception>
    public Vector<T> ComputeAnomalyScores(Vector<T> timeSeries)
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("Model must be trained before computing anomaly scores.");
        }

        int lagOrder = _arimaOptions.LagOrder;
        if (timeSeries.Length <= lagOrder)
        {
            throw new ArgumentException($"Time series must have more than {lagOrder} points (the lag order).");
        }

        // First lagOrder points can't have scores computed (not enough history); they stay zero.
        // For the rest, the input is the previous lagOrder values in reverse order (most recent first,
        // as expected by PredictSingle) and the score is |actual - prediction|.
        // Scoring starts where the model itself predicts; before that there is no model prediction to be wrong.
        int first = Math.Min(FirstScorableIndex(), timeSeries.Length);
        int count = timeSeries.Length - first;
        if (count == 0)
        {
            return new Vector<T>(timeSeries.Length);
        }

        var predictions = OneStepPredictions(timeSeries).GetSubVector(first, count);
        var scores = Engine.Abs(Engine.Subtract(timeSeries.GetSubVector(first, count), predictions));
        return Vector<T>.Concatenate(new Vector<T>(first), scores);
    }

    /// <summary>
    /// Detects anomalies and returns detailed information about each detected anomaly.
    /// </summary>
    /// <param name="timeSeries">The time series data to analyze.</param>
    /// <returns>A list of tuples containing (index, actual value, predicted value, score) for each anomaly.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method not only tells you which points are anomalies,
    /// but also provides additional context:
    /// - Index: The position of the anomaly in the time series
    /// - Actual: What the value actually was
    /// - Predicted: What the model expected the value to be
    /// - Score: How far off the prediction was
    ///
    /// This extra information helps you understand why each point was flagged as an anomaly.
    /// </para>
    /// </remarks>
    public List<(int Index, T Actual, T Predicted, T Score)> DetectAnomaliesDetailed(Vector<T> timeSeries)
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("Model must be trained before detecting anomalies.");
        }

        if (!_arimaOptions.EnableAnomalyDetection || !HasAnomalyThreshold)
        {
            throw new InvalidOperationException("Anomaly detection was not enabled during training.");
        }

        int first = FirstScorableIndex();
        int count = timeSeries.Length - first;
        if (count <= 0)
        {
            return new List<(int Index, T Actual, T Predicted, T Score)>();
        }

        // Scored from the first point the model itself predicts; indices stay those of the series passed in.
        var predictions = OneStepPredictions(timeSeries).GetSubVector(first, count);
        var actuals = timeSeries.GetSubVector(first, count);
        var scores = Engine.Abs(Engine.Subtract(actuals, predictions));
        var flagged = TimeSeriesEngineOps<T>.GreaterThan(scores, _anomalyThreshold);
        return TimeSeriesEngineOps<T>.SelectFlagged(actuals, predictions, scores, flagged, first);
    }

    /// <summary>
    /// Gets the current anomaly detection threshold.
    /// </summary>
    /// <returns>The anomaly threshold computed during training.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This tells you the current cutoff value used to decide
    /// whether a prediction error is large enough to be an anomaly. Values above this threshold
    /// are considered anomalies.
    /// </para>
    /// </remarks>
    public T GetAnomalyThreshold()
    {
        if (!_arimaOptions.EnableAnomalyDetection || !HasAnomalyThreshold)
        {
            throw new InvalidOperationException("Anomaly detection was not enabled during training.");
        }
        return _anomalyThreshold;
    }

    /// <summary>
    /// Sets a custom anomaly detection threshold.
    /// </summary>
    /// <param name="threshold">The new threshold value.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> If the automatic threshold is flagging too many or too few
    /// anomalies, you can set your own. A higher threshold means fewer anomalies will be detected
    /// (only more extreme values). A lower threshold means more anomalies will be detected.
    /// </para>
    /// </remarks>
    public void SetAnomalyThreshold(T threshold)
    {
        _anomalyThreshold = threshold;
        _hasAnomalyThreshold = true;
    }
}

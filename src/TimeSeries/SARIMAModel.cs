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
/// // 48 months of sales; the first column numbers the months
/// var months = new Matrix&lt;double&gt;(48, 1);
/// var sales = new Vector&lt;double&gt;(48);
/// for (int t = 0; t &lt; 48; t++)
/// {
///     months[t, 0] = t;
///     sales[t] = 100 + 2 * t + 15 * Math.Sin(2 * Math.PI * t / 12) + 3 * Math.Cos(t * t);
/// }
///
/// // (0,1,1)(0,1,1) with a yearly season: the "airline model"
/// var model = new SARIMAModel&lt;double&gt;(new SARIMAOptions&lt;double&gt;
/// {
///     P = 0, D = 1, Q = 1,
///     SeasonalP = 0, SeasonalD = 1, SeasonalQ = 1,
///     SeasonalPeriod = 12
/// });
/// model.Train(months, sales);
///
/// var next = new Matrix&lt;double&gt;(new double[,] { { 48 }, { 49 }, { 50 } });
/// var (forecast, lower, upper) = model.PredictWithIntervals(next, confidence: 0.95);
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

    private readonly SARIMAOptions<T> _sarimaOptions;

    /// <summary>The regular autoregressive coefficients, on lags 1, 2, ...</summary>
    [FittedParameter]
    private Vector<T> _arCoefficients = Vector<T>.Empty();

    /// <summary>The regular moving-average coefficients, on lags 1, 2, ...</summary>
    [FittedParameter]
    private Vector<T> _maCoefficients = Vector<T>.Empty();

    /// <summary>The seasonal autoregressive coefficients, on lags of one period, two periods, ...</summary>
    [FittedParameter]
    private Vector<T> _sarCoefficients = Vector<T>.Empty();

    /// <summary>The seasonal moving-average coefficients, on lags of one period, two periods, ...</summary>
    [FittedParameter]
    private Vector<T> _smaCoefficients = Vector<T>.Empty();

    /// <summary>The constant and the slope of the trend, where the model has them, then the regressors' coefficients.</summary>
    [FittedParameter]
    private Vector<T> _regressionCoefficients = Vector<T>.Empty();

    // The series and the regressors the model was fitted on. Forecasts continue the series, so they are saved with the
    // model, but they are not parameters of it.
    [FittedParameter(InputSized = true)]
    private Vector<T> _trainingSeries = Vector<T>.Empty();

    [FittedParameter(InputSized = true)]
    private Matrix<T> _trainingRegressors = new(0, 0);

    // The variance of the one-step prediction errors.
    private double _innovationVariance;

    // What the fit settled on: the seasonal period (0 for none), the differencing orders and the trend terms, taken from
    // the options or chosen from the data.
    private int _fitPeriod;
    private int _fitD;
    private int _fitSeasonalD;
    private bool _fitConstant;
    private bool _fitLinear;

    // The time index the training rows were labelled with (the first column of X).
    private bool _timeIndexKnown;
    private double _timeIndexStart;
    private double _timeIndexStep;

    // The fitted model run over its training series; rebuilt when a coefficient or the series changes.
    [Scratch]
    private SarimaxPredictor? _trained;

    // The format of this model's saved state, written after the base payload (SerializeCore). Format 3: the trend and the
    // regressors have coefficients of their own. Earlier payloads hold a recursion constant instead.
    internal const int StateFormatMarker = 0x41524D46; // "ARMF"
    internal const int CurrentStateFormat = 3;

    // A model loaded from format 2 and saved again. Versions that know only format 2 or 3 refuse it.
    internal const int SavedRecursionStateFormat = 4;

    // A model saved in state format 2 keeps the recursion it was fitted as: a constant for the differenced series, and
    // regular and seasonal coefficients that multiply (an exact fit) or add up (the fallback fit). It forecasts with that
    // recursion as before; a new fit replaces it. The field names are those of that format.
    private bool _savedRecursion;
    private bool _multiplicativeRecursion = true;
    private T _constant = MathHelper.GetNumericOperations<T>().Zero;

    private ArmaFit SavedRecursion() => ArimaEstimation.Compose(
        ArimaEstimation.ToDoubles(_arCoefficients), ArimaEstimation.ToDoubles(_sarCoefficients),
        ArimaEstimation.ToDoubles(_maCoefficients), ArimaEstimation.ToDoubles(_smaCoefficients),
        NumOps.ToDouble(_constant), _fitPeriod, _multiplicativeRecursion);

    private double[] SavedDifferencing() => ArimaEstimation.DifferencingPolynomial(_fitD, _fitSeasonalD, _fitPeriod);

    // Format 2 read a lag vector this way: max(p, P*s) recent values, newest first, then recent errors, with the regular
    // and seasonal terms added up.
    private T PredictSingleFromSavedRecursion(Vector<T> input)
    {
        int lags = Math.Max(_arCoefficients.Length, _sarCoefficients.Length * _fitPeriod);
        int errors = Math.Max(_maCoefficients.Length, _smaCoefficients.Length > 0 ? ((_smaCoefficients.Length - 1) * _fitPeriod) + 1 : 0);
        if (input.Length < lags || input.Length > lags + errors)
        {
            throw new ArgumentException(
                $"Input vector length is {input.Length}, but it must hold {lags} recent values, newest first, then up to {errors} " +
                "recent errors. To forecast the values after a history, use Forecast(history, steps).", nameof(input));
        }

        double prediction = NumOps.ToDouble(_constant);
        for (int j = 0; j < _arCoefficients.Length; j++) prediction += NumOps.ToDouble(_arCoefficients[j]) * NumOps.ToDouble(input[j]);
        for (int j = 0; j < _sarCoefficients.Length; j++)
            prediction += NumOps.ToDouble(_sarCoefficients[j]) * NumOps.ToDouble(input[((j + 1) * _fitPeriod) - 1]);
        for (int j = 0; j < _maCoefficients.Length && lags + j < input.Length; j++)
            prediction += NumOps.ToDouble(_maCoefficients[j]) * NumOps.ToDouble(input[lags + j]);
        for (int j = 0; j < _smaCoefficients.Length && lags + (j * _fitPeriod) < input.Length; j++)
            prediction += NumOps.ToDouble(_smaCoefficients[j]) * NumOps.ToDouble(input[lags + (j * _fitPeriod)]);
        return NumOps.FromDouble(prediction);
    }

    private double[] SavedRecursionAt(Matrix<T> input)
    {
        if (!IsTrained || _trainingSeries.Length == 0)
        {
            throw new InvalidOperationException("The model must be trained before it can predict. Call Train first.");
        }

        if (input is null) throw new ArgumentNullException(nameof(input));
        int[] positions = ArimaEstimation.ResolvePositions(
            ArimaEstimation.FirstColumn(input), input.Rows, _timeIndexKnown, _timeIndexStart, _timeIndexStep, _trainingSeries.Length);
        return ArimaEstimation.PredictAt(
            SavedRecursion(), SavedDifferencing(), ArimaEstimation.ToDoubles(_trainingSeries), positions, exact: true);
    }

    private SarimaxForm FittedForm() => new(
        _arCoefficients.Length, _fitD, _maCoefficients.Length, _sarCoefficients.Length, _fitSeasonalD, _smaCoefficients.Length, _fitPeriod);

    private SarimaxPredictor PredictorOver(double[] series, double[][] regressors) => new(
        FittedForm(), Settings(), ArimaEstimation.ToDoubles(_arCoefficients), ArimaEstimation.ToDoubles(_maCoefficients),
        ArimaEstimation.ToDoubles(_sarCoefficients), ArimaEstimation.ToDoubles(_smaCoefficients),
        ArimaEstimation.ToDoubles(_regressionCoefficients), _fitConstant, _fitLinear, _innovationVariance, series, regressors);

    private SarimaxPredictor Trained()
    {
        if (!IsTrained || _trainingSeries.Length == 0)
        {
            throw new InvalidOperationException("The model must be trained before it can predict. Call Train first.");
        }

        if (_savedRecursion)
        {
            throw new InvalidOperationException(
                "This model was saved by an earlier version, which kept no variance of the errors. It still predicts and forecasts, " +
                "but intervals and fit statistics need the model to be trained again.");
        }

        return _trained ??= PredictorOver(ArimaEstimation.ToDoubles(_trainingSeries), TrainingRegressors());
    }

    private double[][] TrainingRegressors()
        => Enumerable.Range(0, _trainingRegressors.Columns).Select(k => ArimaEstimation.ToDoubles(_trainingRegressors.GetColumn(k))).ToArray();

    // The recursion's constant for the differenced series: what the lags of a series at its mean leave over.
    private double RecursionConstant()
    {
        if (_savedRecursion) return NumOps.ToDouble(_constant);
        if (_regressionCoefficients.Length == 0 || !(_fitConstant || _fitLinear)) return 0.0;
        double first = NumOps.ToDouble(_regressionCoefficients[0]);
        // SARIMAX's trend is this constant already; a slope alone leaves none.
        return _fitConstant ? first : 0.0;
    }

    // Differencing gives up the first values: their level is unknown.
    internal override int StartUpRows => _fitD + (_fitSeasonalD * _fitPeriod);

    /// <inheritdoc/>
    protected override void OnParametersRestored()
    {
        base.OnParametersRestored();
        _trained = null;
    }

    /// <inheritdoc/>
    public override void Reset()
    {
        base.Reset();
        _arCoefficients = Vector<T>.Empty();
        _maCoefficients = Vector<T>.Empty();
        _sarCoefficients = Vector<T>.Empty();
        _smaCoefficients = Vector<T>.Empty();
        _regressionCoefficients = Vector<T>.Empty();
        _trainingSeries = Vector<T>.Empty();
        _trainingRegressors = new Matrix<T>(0, 0);
        _innovationVariance = 0.0;
        _savedRecursion = false;
        _trained = null;
    }

    private Vector<T> Guarded(double[] values)
    {
        if (values.Length == 0) return Vector<T>.Empty();
        if (Array.Exists(values, value => double.IsNaN(value) || double.IsInfinity(value)))
        {
            throw new InvalidOperationException("The model's coefficients give a prediction that is not a finite number.");
        }

        return GuardPredictions(Tensor<T>.FromVector(ArimaEstimation.ToVector<T>(values)));
    }

    private SarimaxSettings Settings() => new()
    {
        P = _sarimaOptions.P,
        D = _sarimaOptions.D,
        Q = _sarimaOptions.Q,
        SeasonalP = _sarimaOptions.SeasonalP,
        SeasonalD = _sarimaOptions.SeasonalD,
        SeasonalQ = _sarimaOptions.SeasonalQ,
        Period = _sarimaOptions.SeasonalPeriod,
        DetectPeriod = _sarimaOptions.AutoDetectSeasonality,
        Trend = _sarimaOptions.Trend,
        TrendInState = true,
        MaxIterations = _sarimaOptions.MaxIterations,
        Tolerance = _sarimaOptions.Tolerance,
    };

    /// <summary>Writes the state-format marker after the base payload.</summary>
    protected override void SerializeCore(BinaryWriter writer)
    {
        writer.Write(StateFormatMarker);
        writer.Write(_savedRecursion ? SavedRecursionStateFormat : CurrentStateFormat);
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

        _savedRecursion = format is 2 or SavedRecursionStateFormat;
        if (format != CurrentStateFormat && !_savedRecursion)
        {
            throw new InvalidDataException(
                $"This {GetType().Name} was saved in state format {format}; only formats 2 to {SavedRecursionStateFormat} can be " +
                "loaded. Earlier formats composed the regular and seasonal coefficients differently, so the saved model " +
                "would forecast with a different equation than it was estimated under. Retrain the model and save it again.");
        }

        if (_savedRecursion)
        {
            // Format 2 had neither; an earlier fit of this instance must not leave its own behind.
            _regressionCoefficients = Vector<T>.Empty();
            _trainingRegressors = new Matrix<T>(0, 0);
            _innovationVariance = 0.0;
            _fitConstant = _fitLinear = false;
        }

        _trained = null;
    }

    /// <inheritdoc/>
    double[] IRegressionErrorModel.EstimateRegression(double[][] columns, double[] y)
        => ArimaMaximumLikelihood.FitRegressionWithOrders(
            y, columns, _sarimaOptions.SeasonalPeriod, _sarimaOptions.AutoDetectSeasonality, _sarimaOptions.D, _sarimaOptions.SeasonalD,
            _sarimaOptions.P, _sarimaOptions.Q, _sarimaOptions.SeasonalP, _sarimaOptions.SeasonalQ,
            fitIntercept: _sarimaOptions.Trend is AutoRegressiveTrend.Constant or AutoRegressiveTrend.ConstantAndLinear,
            _sarimaOptions.MaxIterations, _sarimaOptions.Tolerance);

    /// <summary>
    /// Initializes a new instance of the <see cref="SARIMAModel{T}"/> class with the specified options.
    /// </summary>
    /// <param name="options">The orders and settings.</param>
    public SARIMAModel(SARIMAOptions<T> options) : base(options)
    {
        _sarimaOptions = options;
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
        return _arCoefficients.Length > 0 ? _arCoefficients.Clone() : new Vector<T>(_sarimaOptions.P);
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
        return _maCoefficients.Length > 0 ? _maCoefficients.Clone() : new Vector<T>(_sarimaOptions.Q);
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
        return _sarCoefficients.Length > 0 ? _sarCoefficients.Clone() : new Vector<T>(_sarimaOptions.SeasonalP);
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
        return _smaCoefficients.Length > 0 ? _smaCoefficients.Clone() : new Vector<T>(_sarimaOptions.SeasonalQ);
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
        return IsTrained ? _fitPeriod : _sarimaOptions.SeasonalPeriod;
    }


    /// <summary>
    /// Predicts the times the rows of the input ask for.
    /// </summary>
    /// <param name="input">
    /// One row per time. When the first training column numbered the observations, each row's first column is the time it
    /// asks about; otherwise as many rows as training had are the training times, and any other number of rows are the
    /// steps that follow. With <c>ExogenousCount</c> set, the columns after the first hold the regressors at that time.
    /// </param>
    /// <returns>A forecast for a time past training; for a time inside it, the prediction from the values before it.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Ask for the next months and you get forecasts. Ask for the months the model was trained
    /// on and you see how well it would have predicted each of them.</para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
        => Guarded(_savedRecursion ? SavedRecursionAt(input) : PredictionsFor(input).Mean);

    private (double[] Mean, double[] Variance) PredictionsFor(Matrix<T> input)
    {
        SarimaxPredictor trained = Trained();
        if (input is null) throw new ArgumentNullException(nameof(input));
        int[] positions = ArimaEstimation.ResolvePositions(
            ArimaEstimation.FirstColumn(input), input.Rows, _timeIndexKnown, _timeIndexStart, _timeIndexStep, _trainingSeries.Length);
        bool ahead = positions.Any(position => position >= _trainingSeries.Length);
        return trained.At(
            positions,
            ahead ? SarimaxPredictor.Exogenous(input, _trainingRegressors.Columns, nameof(input)) : TrainingRegressors());
    }

    /// <summary>
    /// Predicts the times the rows of the input ask for, with the range each value should fall in.
    /// </summary>
    /// <param name="input">One row per time, as for <see cref="Predict"/>.</param>
    /// <param name="confidence">The share of values the range should contain, between 0 and 1. Default is 0.95.</param>
    /// <returns>The predictions and the lower and upper end of each range.</returns>
    /// <remarks>
    /// <para>
    /// The ranges are statsmodels': normal, with the variance of the prediction error given the fitted coefficients.
    /// </para>
    /// <para><b>For Beginners:</b> A forecast is never exact. With 0.95, about 95 of 100 future values should fall inside
    /// the range, which widens the further ahead you look.</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The confidence is not between 0 and 1.</exception>
    public (Vector<T> Predictions, Vector<T> LowerBound, Vector<T> UpperBound) PredictWithIntervals(Matrix<T> input, double confidence = 0.95)
    {
        double z = NormalDistribution.TwoSidedQuantile(confidence);
        (double[] mean, double[] variance) = PredictionsFor(input);
        double[] half = Array.ConvertAll(variance, value => z * Math.Sqrt(value));
        return (
            Guarded(mean),
            Guarded(mean.Zip(half, (value, width) => value - width).ToArray()),
            Guarded(mean.Zip(half, (value, width) => value + width).ToArray()));
    }

    /// <summary>
    /// Reports how well the model fits its training series: the log-likelihood and the information criteria.
    /// </summary>
    /// <returns>The statistics, as statsmodels defines them.</returns>
    /// <remarks>
    /// <para>Compare them between models of the same series with the same differencing only: differencing changes what the
    /// likelihood is about.</para>
    /// </remarks>
    public TimeSeriesFitStatistics GetFitStatistics() => Trained().Statistics();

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
    /// Fits the model: settles the orders and the trend, then estimates every coefficient together by exact maximum
    /// likelihood, the estimator of statsmodels' ARIMA and SARIMAX.
    /// </summary>
    /// <param name="x">The time in the first column, then the regressors when <c>ExogenousCount</c> is set.</param>
    /// <param name="y">The series; NaN where a value is missing.</param>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        SarimaxPredictor.RefuseUnusedLagOrder(_sarimaOptions.LagOrder, _sarimaOptions.P);
        double[] series = ArimaEstimation.ToDoubles(y);
        double[][] regressors = SarimaxPredictor.Exogenous(x, _sarimaOptions.ExogenousCount, nameof(x));
        SarimaxPredictor.Result fit = SarimaxPredictor.Fit(Settings(), series, regressors, TrainingCancellationToken);

        _timeIndexKnown = ArimaEstimation.TryLearnTimeIndex(ArimaEstimation.FirstColumn(x), out _timeIndexStart, out _timeIndexStep);
        (_fitPeriod, _fitD, _fitSeasonalD) = (fit.Form.Period, fit.Form.D, fit.Form.SeasonalD);
        (_fitConstant, _fitLinear) = (fit.Constant, fit.Linear);
        _arCoefficients = ArimaEstimation.ToVector<T>(fit.Parameters.Ar);
        _maCoefficients = ArimaEstimation.ToVector<T>(fit.Parameters.Ma);
        _sarCoefficients = ArimaEstimation.ToVector<T>(fit.Parameters.SeasonalAr);
        _smaCoefficients = ArimaEstimation.ToVector<T>(fit.Parameters.SeasonalMa);
        _regressionCoefficients = ArimaEstimation.ToVector<T>(fit.Regression);
        _innovationVariance = fit.Parameters.Variance;
        _savedRecursion = false;
        _trainingSeries = y.Clone();
        _trainingRegressors = new Matrix<T>(y.Length, regressors.Length);
        for (int k = 0; k < regressors.Length; k++) _trainingRegressors.SetColumn(k, x.GetColumn(k + 1));
        _trained = null;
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

        if (!IsTrained)
        {
            throw new InvalidOperationException("The model must be trained before making predictions.");
        }

        if (_savedRecursion) return PredictSingleFromSavedRecursion(input);

        // The regular and seasonal polynomials multiply, so the lags reach to p + sP and the errors to q + sQ.
        if (_trainingRegressors.Columns > 0 || _fitLinear)
            throw new InvalidOperationException("A lag vector cannot supply the time or regressors required by this model. Call Predict instead.");
        SarimaxForm form = FittedForm();
        int lags = form.P + form.SeasonalP * form.Period;
        int errors = form.Q + form.SeasonalQ * form.Period;
        if (input.Length < lags)
        {
            throw new ArgumentException($"Input vector is too short. Length: {input.Length}, required: {lags}", nameof(input));
        }

        // Past the lags and the errors the MA terms read, a value has no place in the layout: a longer input is a
        // history of values (oldest first), which used to be read as lags newest first and recent errors.
        if (input.Length > lags + errors)
        {
            throw new ArgumentException(
                $"Input vector is too long. Length: {input.Length}, at most: {lags + errors} ({lags} recent " +
                $"values, newest first, then up to {errors} recent errors). To forecast the values after a history, use Forecast(history, steps).",
                nameof(input));
        }

        double[] arWeights = form.Product(ArimaEstimation.ToDoubles(_arCoefficients), ArimaEstimation.ToDoubles(_sarCoefficients), -1.0);
        double[] maWeights = form.Product(ArimaEstimation.ToDoubles(_maCoefficients), ArimaEstimation.ToDoubles(_smaCoefficients), 1.0);
        double[] weights = arWeights.Take(lags).Concat(maWeights.Take(input.Length - lags)).ToArray();
        T prediction = NumOps.FromDouble(RecursionConstant());
        if (weights.Length > 0)
        {
            prediction = NumOps.Add(prediction, Engine.DotProduct(ArimaEstimation.ToVector<T>(weights), input));
        }

        return prediction;
    }

    /// <summary>
    /// Forecasts the values that follow a history, with the fitted coefficients.
    /// </summary>
    /// <param name="history">
    /// The observed values, oldest first; NaN where one is missing. A fitted linear trend is continued as if the history
    /// began when the training series did.
    /// </param>
    /// <param name="steps">The number of values to forecast.</param>
    /// <returns>The forecasts, 1 to <paramref name="steps"/> steps after the history.</returns>
    /// <exception cref="InvalidOperationException">The model is not trained, or needs regressors, which a history does not carry.</exception>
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

        if (_trainingRegressors.Columns > 0)
        {
            throw new InvalidOperationException(
                "This model has regressors, and a forecast needs their future values: call Predict with the time and the regressors of each step.");
        }

        if (_savedRecursion)
        {
            long required = Math.Max(_arCoefficients.Length, (long)_sarCoefficients.Length * _fitPeriod) + _fitD + (long)_fitSeasonalD * _fitPeriod;
            if (history.Length < required)
            {
                throw new ArgumentException(
                    $"History length ({history.Length}) is too short for the fitted model, which needs {required} values.", nameof(history));
            }

            return Guarded(ArimaEstimation.ForecastSeries(
                SavedRecursion(), SavedDifferencing(), ArimaEstimation.ToDoubles(history), steps, exact: true));
        }

        SarimaxForm form = FittedForm();
        if (history.Length < form.Degree)
        {
            throw new ArgumentException(
                $"History length ({history.Length}) is too short for the fitted model, which reaches back {form.Degree} values.", nameof(history));
        }

        return Guarded(PredictorOver(ArimaEstimation.ToDoubles(history), Array.Empty<double[]>()).Forecast(Array.Empty<double[]>(), steps).Mean);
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
                { "P", _sarimaOptions.P },
                { "D", IsTrained ? _fitD : _sarimaOptions.D },
                { "Q", _sarimaOptions.Q },
                { "SeasonalP", _sarimaOptions.SeasonalP },
                { "SeasonalD", IsTrained ? _fitSeasonalD : _sarimaOptions.SeasonalD },
                { "SeasonalQ", _sarimaOptions.SeasonalQ },
                { "SeasonalPeriod", IsTrained ? _fitPeriod : _sarimaOptions.SeasonalPeriod },
            
                // Model coefficients
                { "ARCoefficientsCount", _arCoefficients?.Length ?? 0 },
                { "MACoefficientsCount", _maCoefficients?.Length ?? 0 },
                { "SARCoefficientsCount", _sarCoefficients?.Length ?? 0 },
                { "SMACoefficientsCount", _smaCoefficients?.Length ?? 0 },
                { "Constant", RecursionConstant() },
                { "RegressionCoefficients", _regressionCoefficients.Clone() },
                { "InnovationVariance", _innovationVariance },
            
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
        if (_savedRecursion) metadata.AdditionalInfo.Remove("InnovationVariance");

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

using AiDotNet.Tensors.Engines;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements a Dynamic Regression model with ARIMA errors for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double, decimal).</typeparam>
/// <remarks>
/// <para>
/// This model combines regression analysis with ARIMA (AutoRegressive Integrated Moving Average) error modeling.
/// The regression and the ARIMA model of its errors are estimated together by exact maximum likelihood, as statsmodels'
/// <c>ARIMA(y, exog)</c> and R's <c>Arima(y, xreg)</c> do. Every column of the input is a regressor.
/// </para>
/// 
/// <para>
/// For Beginners:
/// Dynamic Regression with ARIMA Errors is like having two powerful forecasting tools working together:
/// 
/// 1. Regression Component: This part captures how external factors (like temperature, price changes,
///    or marketing campaigns) affect what you're trying to predict. For example, if you're forecasting
///    ice cream sales, this component would measure how much each degree of temperature increases sales.
/// 
/// 2. ARIMA Error Component: After accounting for external factors, there are often still patterns
///    in the data that the regression alone can't explain. The ARIMA component captures these patterns
///    by looking at:
///    - Past values (AR - AutoRegressive)
///    - Trends removed through differencing (I - Integrated)
///    - Past prediction errors (MA - Moving Average)
/// 
/// When combined, these components create a powerful forecasting model that can:
/// - Account for the impact of known external factors
/// - Capture complex temporal patterns in the data
/// - Handle both stationary and non-stationary time series
/// - Provide more accurate forecasts than either approach alone
/// 
/// This model is particularly useful when you have both:
/// - External variables that influence your target variable
/// - Temporal patterns that persist in the data after accounting for these external influences
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create a dynamic regression with ARIMA errors for exogenous-variable forecasting
/// var options = new DynamicRegressionWithARIMAErrorsOptions&lt;double&gt;();
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new DynamicRegressionWithARIMAErrors&lt;double&gt;(options))
///     .Build(trainingMatrix, trainingLabels);
/// // future values of the exogenous drivers, one row per period ahead
/// var futureExogenous = new Matrix&lt;double&gt;(new double[,] { { 9.0, 10.0 }, { 11.0, 12.0 } });
/// Vector&lt;double&gt; forecast = result.Predict(futureExogenous);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.Regression)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Forecasting: Principles and Practice", "https://otexts.com/fpp3/", Year = 2021, Authors = "Rob J. Hyndman, George Athanasopoulos")]
public partial class DynamicRegressionWithARIMAErrors<T> : TimeSeriesModelBase<T>, IExogenousForecastModel<T>
{
    // The most iterations and the tolerance of the likelihood searches: ARIMA's defaults.
    private const int SearchIterations = 1000;
    private const double SearchTolerance = 1e-8;

    // The format of this model's saved state, written after the base payload (SerializeCore). Earlier payloads carry no
    // marker and do not hold the training regressors.
    private const int StateFormatMarker = 0x46445244; // "DRDF"
    private const int CurrentStateFormat = 2;

    private readonly DynamicRegressionWithARIMAErrorsOptions<T> _arimaOptions;

    // The mean of the series that the regressors do not explain; zero when the series is differenced.
    [FittedParameter]
    private T _intercept;

    [FittedParameter]
    private Vector<T> _regressionCoefficients = Vector<T>.Empty();

    [FittedParameter]
    private Vector<T> _arCoefficients = Vector<T>.Empty();

    [FittedParameter]
    private Vector<T> _maCoefficients = Vector<T>.Empty();

    [FittedParameter(InputSized = true)]
    private Vector<T> _trainingSeries = Vector<T>.Empty();

    [FittedParameter(InputSized = true)]
    private Matrix<T> _trainingRegressors = new(0, 0);

    private double _innovationVariance;

    // The order the fit used: later changes of the options do not reach a fitted model.
    private int _fittedDifferenceOrder;

    // How many observations the error model needed, when there were too few and only the regression was fitted; otherwise 0.
    private int _rowsNeeded;

    // Whether the state above belongs to one completed fit.
    private bool _forecastReady;

    // The fitted model run over its training series; rebuilt when a coefficient or the series changes.
    [Scratch]
    private SarimaxPredictor? _trained;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public DynamicRegressionWithARIMAErrors()
        : this(new DynamicRegressionWithARIMAErrorsOptions<T>())
    {
    }

    /// <summary>
    /// Creates a dynamic regression with the given orders and penalty.
    /// </summary>
    /// <param name="options">The orders of the error model and the penalty on the regression coefficients.</param>
    public DynamicRegressionWithARIMAErrors(DynamicRegressionWithARIMAErrorsOptions<T> options) : base(options)
    {
        _arimaOptions = options;
        _intercept = NumOps.Zero;
    }

    /// <summary>
    /// Forecasts the periods right after the training data from their regressors.
    /// </summary>
    /// <param name="futureExogenous">One row per period, the first one the period after the last training observation.</param>
    /// <returns>One forecast per row.</returns>
    /// <remarks>
    /// <para>
    /// Every row is a period after training, also when its values are those of a training row. <see cref="Predict(Matrix{T})"/>
    /// recognises the training rows instead.
    /// </para>
    /// <para><b>For Beginners:</b> This answers "what comes next?" given the future values of your external factors. It applies
    /// the learned regression to them and adds what the model expects of the remaining error, which fades out further from the
    /// data.</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The number of columns is not the one of training, or a value is missing.</exception>
    public Vector<T> ForecastWithExogenous(Matrix<T> futureExogenous)
    {
        SarimaxPredictor trained = Trained();
        double[][] regressors = Columns(futureExogenous, _trainingRegressors.Columns, nameof(futureExogenous));
        return Guarded(trained.Forecast(regressors, futureExogenous.Rows).Mean);
    }

    /// <summary>
    /// Predicts the training periods, or the periods that follow them.
    /// </summary>
    /// <param name="xNew">The regressors, one row per period.</param>
    /// <returns>One prediction per row.</returns>
    /// <remarks>
    /// <para>
    /// When the input starts with all the training rows, those rows get the prediction the fitted model makes of each period
    /// from the periods before it, and any further rows are the periods after training. Every other input is taken as the
    /// periods right after training, as in <see cref="ForecastWithExogenous"/>.
    /// </para>
    /// <para><b>For Beginners:</b> Pass the training inputs to see how well the model would have predicted each period, or new
    /// inputs to get forecasts.</para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> xNew)
    {
        SarimaxPredictor trained = Trained();
        double[][] regressors = Columns(xNew, _trainingRegressors.Columns, nameof(xNew));
        int n = _trainingSeries.Length;
        double[][] training = TrainingRegressors();
        bool fromTheStart = xNew.Rows >= n && (training.Length > 0 || xNew.Rows == n)
            && training.Zip(regressors, (known, given) => known.SequenceEqual(given.Take(n))).All(same => same);
        if (!fromTheStart) return Guarded(trained.Forecast(regressors, xNew.Rows).Mean);

        int steps = xNew.Rows - n;
        double[][] later = Array.ConvertAll(regressors, column => column.Skip(n).ToArray());
        return Guarded(trained.Fitted.Concat(trained.Forecast(later, steps).Mean).ToArray());
    }

    /// <summary>
    /// Forecasts the periods that follow another history of the same process.
    /// </summary>
    /// <param name="history">The values of the series, the latest one last.</param>
    /// <param name="historyExogenous">The regressors of the history, one row per value.</param>
    /// <param name="futureExogenous">The regressors of the periods to forecast, one row per period.</param>
    /// <returns>One forecast per row of <paramref name="futureExogenous"/>.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this when new data arrived after training: the model keeps what it learned and continues
    /// from the history you give it.</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The sizes do not match, or the history is too short to be differenced.</exception>
    public Vector<T> Forecast(Vector<T> history, Matrix<T> historyExogenous, Matrix<T> futureExogenous)
    {
        if (history is null) throw new ArgumentNullException(nameof(history));
        EnsureForecastReady();
        int columns = _trainingRegressors.Columns;
        double[][] known = Columns(historyExogenous, columns, nameof(historyExogenous));
        double[][] future = Columns(futureExogenous, columns, nameof(futureExogenous));
        if (historyExogenous.Rows != history.Length)
        {
            throw new ArgumentException(
                $"The history has {history.Length} values and its regressors {historyExogenous.Rows} rows.", nameof(historyExogenous));
        }

        if (history.Length <= _fittedDifferenceOrder)
        {
            throw new ArgumentException(
                $"A history of {history.Length} values cannot be differenced {_fittedDifferenceOrder} times.", nameof(history));
        }

        return Guarded(PredictorOver(ArimaEstimation.ToDoubles(history), known).Forecast(future, futureExogenous.Rows).Mean);
    }

    /// <summary>
    /// Not supported: a forecast of this model needs the future regressors.
    /// </summary>
    /// <param name="history">The values of the series.</param>
    /// <param name="steps">The number of steps.</param>
    /// <returns>Nothing; it always throws.</returns>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override Vector<T> Forecast(Vector<T> history, int steps)
        => throw new NotSupportedException(
            "A dynamic regression needs the regressors of the periods it forecasts. Use Forecast(history, historyExogenous, " +
            "futureExogenous), or ForecastWithExogenous to continue the training series.");

    /// <summary>
    /// Forecasts the period right after the training data.
    /// </summary>
    /// <param name="input">The regressors of that period.</param>
    /// <returns>The forecast, the expected error of the regression included.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> It is <see cref="ForecastWithExogenous"/> for a single period.</para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var row = new Matrix<T>(1, input.Length);
        row.SetRow(0, input);
        return ForecastWithExogenous(row)[0];
    }

    /// <inheritdoc/>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        int p = _arimaOptions.AROrder, d = _arimaOptions.DifferenceOrder, q = _arimaOptions.MAOrder;
        if (p < 0 || d < 0 || q < 0)
        {
            throw new ArgumentException($"AROrder is {p}, DifferenceOrder {d} and MAOrder {q}; each must be 0 or more.");
        }

        if (x.Rows != y.Length)
        {
            throw new ArgumentException($"The regressors have {x.Rows} rows for {y.Length} observations.", nameof(x));
        }

        if (y.Length <= d)
        {
            throw new ArgumentException($"{y.Length} observations are too few to be differenced {d} times.", nameof(y));
        }

        // A fit that throws from here on leaves no forecastable state behind.
        _forecastReady = false;
        double[] series = ArimaEstimation.ToDoubles(y);
        int infinite = Array.FindIndex(series, double.IsInfinity);
        if (infinite >= 0)
        {
            throw new ArgumentException($"The value at index {infinite} is infinite. Use NaN for a missing value.", nameof(y));
        }

        DynamicRegressionEstimation.Fit fit = DynamicRegressionEstimation.Estimate(
            series, Columns(x, x.Columns, nameof(x)), p, d, q, Penalty(), SearchIterations, SearchTolerance, TrainingCancellationToken);
        _rowsNeeded = fit.ErrorsLeftOut ? fit.RowsNeeded : 0;
        _intercept = NumOps.FromDouble(fit.Mean);
        _regressionCoefficients = ArimaEstimation.ToVector<T>(fit.Slopes);
        _arCoefficients = ArimaEstimation.ToVector<T>(fit.Ar);
        _maCoefficients = ArimaEstimation.ToVector<T>(fit.Ma);
        _innovationVariance = fit.Variance;
        _fittedDifferenceOrder = d;
        _trainingSeries = y.Clone();
        _trainingRegressors = x.Clone();
        _trained = null;
        _forecastReady = true;
        if (TrainingNotice is { } notice) System.Diagnostics.Trace.TraceWarning($"[AiDotNet] Warning: {notice}");
    }

    // Differencing gives up the first values: their level is unknown.
    internal override int StartUpRows => _fittedDifferenceOrder;

    internal override string? TrainingNotice => _rowsNeeded == 0
        ? null
        : $"The dynamic regression fitted only its regression, not the ARIMA model of the errors: that needs {_rowsNeeded} " +
          $"observations, and there were {_trainingSeries.ToArray().Count(value => !double.IsNaN(NumOps.ToDouble(value)))}. " +
          "Train on more observations, or lower AROrder, MAOrder or DifferenceOrder.";

    // The strength of the penalty on the regression coefficients and the share of it on their absolute values, or null
    // without one. The library's regularizers ignore the Type of their options, so their class decides here too.
    private (double Strength, double Ratio)? Penalty()
    {
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = _arimaOptions.Regularization;
        if (regularization is null) return null;
        AiDotNet.Models.RegularizationOptions penalty = regularization.GetOptions();
        RegularizationType type = regularization switch
        {
            NoRegularization<T, Matrix<T>, Vector<T>> => RegularizationType.None,
            L1Regularization<T, Matrix<T>, Vector<T>> => RegularizationType.L1,
            L2Regularization<T, Matrix<T>, Vector<T>> => RegularizationType.L2,
            ElasticNetRegularization<T, Matrix<T>, Vector<T>> => RegularizationType.ElasticNet,
            _ => penalty.Type,
        };
        if (penalty.Strength == 0.0 || regularization is NoRegularization<T, Matrix<T>, Vector<T>>) return null;
        if (!(penalty.Strength > 0.0) || double.IsInfinity(penalty.Strength))
        {
            throw new ArgumentException($"The strength of the regularization is {penalty.Strength}; it must be 0 or more.");
        }

        switch (type)
        {
            case RegularizationType.L1: return (penalty.Strength, 1.0);
            case RegularizationType.L2: return (penalty.Strength, 0.0);
            case RegularizationType.ElasticNet when penalty.L1Ratio >= 0.0 && penalty.L1Ratio <= 1.0:
                return (penalty.Strength, penalty.L1Ratio);
            case RegularizationType.ElasticNet:
                throw new ArgumentException($"The L1Ratio of the regularization is {penalty.L1Ratio}; it must be between 0 and 1.");
            default:
                throw new ArgumentException(
                    $"{regularization.GetType().Name} has a strength but its options give the type {type}. This model applies L1, L2 " +
                    "and ElasticNet penalties; set one of them as the Type.");
        }
    }

    private static double[][] Columns(Matrix<T> input, int count, string name)
    {
        if (input is null) throw new ArgumentNullException(name);
        if (input.Columns != count)
        {
            throw new ArgumentException($"The regressors have {input.Columns} columns; the model was fitted on {count}.", name);
        }

        var columns = new double[count][];
        for (int k = 0; k < count; k++)
        {
            columns[k] = ArimaEstimation.ToDoubles(input.GetColumn(k));
            int row = Array.FindIndex(columns[k], value => double.IsNaN(value) || double.IsInfinity(value));
            if (row >= 0)
            {
                throw new ArgumentException($"The regressor in column {k} is missing or infinite in row {row}. Regressors need every value.", name);
            }
        }

        return columns;
    }

    private void EnsureForecastReady()
    {
        if (!_forecastReady)
        {
            throw new InvalidOperationException(
                "The model has no completed fit to forecast from. Train it (a fit that failed or was cancelled does not count).");
        }
    }

    private SarimaxPredictor Trained()
    {
        EnsureForecastReady();
        return _trained ??= PredictorOver(ArimaEstimation.ToDoubles(_trainingSeries), TrainingRegressors());
    }

    private double[][] TrainingRegressors()
        => Enumerable.Range(0, _trainingRegressors.Columns).Select(k => ArimaEstimation.ToDoubles(_trainingRegressors.GetColumn(k))).ToArray();

    private SarimaxPredictor PredictorOver(double[] series, double[][] regressors)
    {
        bool mean = _fittedDifferenceOrder == 0;
        double[] slopes = ArimaEstimation.ToDoubles(_regressionCoefficients);
        return new SarimaxPredictor(
            new SarimaxForm(_arCoefficients.Length, _fittedDifferenceOrder, _maCoefficients.Length, 0, 0, 0, 0),
            new SarimaxSettings { TrendInState = false },
            ArimaEstimation.ToDoubles(_arCoefficients), ArimaEstimation.ToDoubles(_maCoefficients),
            Array.Empty<double>(), Array.Empty<double>(),
            mean ? new[] { NumOps.ToDouble(_intercept) }.Concat(slopes).ToArray() : slopes,
            constant: mean, linear: false, _innovationVariance, series, regressors);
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
        _intercept = NumOps.Zero;
        _regressionCoefficients = Vector<T>.Empty();
        _arCoefficients = Vector<T>.Empty();
        _maCoefficients = Vector<T>.Empty();
        _trainingSeries = Vector<T>.Empty();
        _trainingRegressors = new Matrix<T>(0, 0);
        _innovationVariance = 0.0;
        _fittedDifferenceOrder = 0;
        _rowsNeeded = 0;
        _forecastReady = false;
        _trained = null;
    }

    /// <inheritdoc/>
    protected override void SerializeCore(BinaryWriter writer)
    {
        writer.Write(StateFormatMarker);
        writer.Write(CurrentStateFormat);
    }

    /// <inheritdoc/>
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
                $"This {GetType().Name} was saved in state format {format}; only format {CurrentStateFormat} can be loaded. Earlier " +
                "versions did not save the training regressors, which a prediction needs. Train the model and save it again.");
        }
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        Vector<T> predictions = Predict(xTest);
        return new Dictionary<string, T>
        {
            ["MSE"] = StatisticsHelper<T>.CalculateMeanSquaredError(yTest, predictions),
            ["RMSE"] = StatisticsHelper<T>.CalculateRootMeanSquaredError(yTest, predictions),
            ["MAE"] = StatisticsHelper<T>.CalculateMeanAbsoluteError(yTest, predictions),
            ["MAPE"] = StatisticsHelper<T>.CalculateMeanAbsolutePercentageError(yTest, predictions)
        };
    }

    /// <inheritdoc/>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
        => new DynamicRegressionWithARIMAErrors<T>(_arimaOptions);

    /// <inheritdoc/>
    /// <remarks>
    /// <para>The entry <c>ErrorModelFitted</c> is false when the series was too short for the ARIMA part and only the regression
    /// was fitted; <c>Notice</c> then says how many observations it needs.</para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                // Copies: a caller's write must not reach the coefficients the model forecasts with.
                { "RegressionCoefficients", _regressionCoefficients.Clone() },
                { "ARCoefficients", _arCoefficients.Clone() },
                { "MACoefficients", _maCoefficients.Clone() },
                { "Intercept", NumOps.ToDouble(_intercept) },
                { "InnovationVariance", _innovationVariance },
                { "ErrorModelFitted", _forecastReady && _rowsNeeded == 0 },
                { "AROrder", _arimaOptions.AROrder },
                { "MAOrder", _arimaOptions.MAOrder },
                { "DifferenceOrder", _arimaOptions.DifferenceOrder },
                { "Regularization", _arimaOptions.Regularization?.GetType().Name ?? "None" }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
        if (TrainingNotice is { } notice) metadata.AdditionalInfo["Notice"] = notice;
        return metadata;
    }
}

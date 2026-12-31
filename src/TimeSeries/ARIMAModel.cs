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
///     .ConfigureModel(new ARIMAModel&lt;double&gt;(new ARIMAOptions&lt;double&gt; { P = 1, D = 1, Q = 1 }))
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
    private ARIMAOptions<T> _arimaOptions;

    /// <summary>One-step prediction errors above this are anomalies.</summary>
    private T _anomalyThreshold;
    private bool _hasAnomalyThreshold;

    // Files written before the flag existed carry only the threshold, which was zero without a calibration.
    private bool HasAnomalyThreshold => _hasAnomalyThreshold || !NumOps.Equals(_anomalyThreshold, NumOps.Zero);

    /// <summary>The standard deviation of the absolute one-step prediction errors of the training series.</summary>
    private T _residualStdDev;

    /// <summary>The mean of the absolute one-step prediction errors of the training series.</summary>
    private T _residualMean;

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
    private double[] _seasonalArCoefficients = Array.Empty<double>();
    private double[] _seasonalMaCoefficients = Array.Empty<double>();

    private ArmaFit SavedRecursion() => ArimaEstimation.Compose(
        ArimaEstimation.ToDoubles(_arCoefficients), _seasonalArCoefficients,
        ArimaEstimation.ToDoubles(_maCoefficients), _seasonalMaCoefficients,
        NumOps.ToDouble(_constant), _fitPeriod, _multiplicativeRecursion);

    private double[] SavedDifferencing() => ArimaEstimation.DifferencingPolynomial(_fitD, _fitSeasonalD, _fitPeriod);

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
    {
        int cols = _trainingRegressors.Columns;
        if (cols == 0) return Array.Empty<double[]>();
        int rows = _trainingRegressors.Rows;
        var result = new double[cols][];
        if (_trainingRegressors is Matrix<double> dReg)
        {
            var data = dReg.AsSpan();
            for (int k = 0; k < cols; k++)
            {
                var col = new double[rows];
                for (int r = 0; r < rows; r++) col[r] = data[r * cols + k];
                result[k] = col;
            }
            return result;
        }
        if (_trainingRegressors is Matrix<float> fReg)
        {
            var data = fReg.AsSpan();
            for (int k = 0; k < cols; k++)
            {
                var col = new double[rows];
                for (int r = 0; r < rows; r++) col[r] = data[r * cols + k];
                result[k] = col;
            }
            return result;
        }
        for (int k = 0; k < cols; k++) result[k] = ArimaEstimation.ToDoubles(_trainingRegressors.GetColumn(k));
        return result;
    }

    // The recursion's constant for the differenced series: what the lags of a series at its mean leave over.
    private double RecursionConstant()
    {
        if (_savedRecursion) return NumOps.ToDouble(_constant);
        if (_regressionCoefficients.Length == 0 || !(_fitConstant || _fitLinear)) return 0.0;
        double first = NumOps.ToDouble(_regressionCoefficients[0]);
        // A seasonal difference spans a full period of the linear trend.
        if (_fitLinear && _fitSeasonalD == 1) first *= _fitPeriod;
        return first * (1.0 - FittedForm().Product(
            ArimaEstimation.ToDoubles(_arCoefficients), ArimaEstimation.ToDoubles(_sarCoefficients), -1.0).Sum());
    }

    // The weight of every lag of a saved recursion, lag 1 first.
    private double[] SavedLagWeights()
    {
        ArmaFit fit = SavedRecursion();
        var weights = new double[fit.ArLags.Length == 0 ? 0 : fit.ArLags.Max()];
        for (int i = 0; i < fit.ArLags.Length; i++) weights[fit.ArLags[i] - 1] += fit.Ar[i];
        return weights;
    }

    // Nothing but a constant: the prediction is the same at every time, whatever came before.
    internal bool IsConstant =>
        _arCoefficients.Length + _maCoefficients.Length + _sarCoefficients.Length + _smaCoefficients.Length == 0
        && !_savedRecursion && _fitD == 0 && _fitSeasonalD == 0 && !_fitLinear && _trainingRegressors.Columns == 0;

    // Moves a fitted constant to the value a model around this one estimates for it (GARCH's mean).
    internal void MoveConstant(double shift)
    {
        _regressionCoefficients = new Vector<T>(new[] { NumOps.FromDouble(NumOps.ToDouble(_regressionCoefficients[0]) + shift) });
        // The errors were measured around their own average.
        _innovationVariance += shift * shift;
        _trained = null;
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
        P = _arimaOptions.P,
        D = _arimaOptions.D,
        Q = _arimaOptions.Q,
        SeasonalP = _arimaOptions.SeasonalP,
        SeasonalD = _arimaOptions.SeasonalD,
        SeasonalQ = _arimaOptions.SeasonalQ,
        Period = _arimaOptions.SeasonalPeriod,
        DetectPeriod = _arimaOptions.AutoDetectSeasonality,
        Trend = _arimaOptions.Trend,
        TrendInState = false,
        MaxIterations = _arimaOptions.MaxIterations,
        Tolerance = _arimaOptions.Tolerance,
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
            y, columns, _arimaOptions.SeasonalPeriod, _arimaOptions.AutoDetectSeasonality, _arimaOptions.D, _arimaOptions.SeasonalD,
            _arimaOptions.P, _arimaOptions.Q, _arimaOptions.SeasonalP, _arimaOptions.SeasonalQ,
            fitIntercept: _arimaOptions.Trend != AutoRegressiveTrend.None, _arimaOptions.MaxIterations, _arimaOptions.Tolerance,
            levelOnly: _arimaOptions.Trend != AutoRegressiveTrend.ConstantAndLinear);

    // The first index anomaly scoring covers: past the configured lag order, and past the points where the
    // differencing and the autoregressive lags do not yet have their history.
    private int FirstScorableIndex()
    {
        if (_savedRecursion)
        {
            return Math.Max(_arimaOptions.LagOrder, ArimaEstimation.FirstModelledIndex(SavedRecursion(), SavedDifferencing()));
        }

        SarimaxForm form = FittedForm();
        return Math.Max(_arimaOptions.LagOrder, form.Degree + form.P + form.SeasonalP * form.Period);
    }

    // The one-step prediction of every value of a series from the values before it. A model with regressors knows only
    // those of its training series.
    private Vector<T> OneStepPredictions(Vector<T> series)
    {
        if (_savedRecursion)
        {
            return ArimaEstimation.ToVector<T>(ArimaEstimation.FittedSeries(
                SavedRecursion(), SavedDifferencing(), ArimaEstimation.ToDoubles(series)));
        }

        double[][] regressors = TrainingRegressors();
        if (regressors.Length > 0 && series.Length != _trainingSeries.Length)
        {
            throw new InvalidOperationException(
                "This model has regressors, so it can score only the series it was trained on, whose regressors it holds.");
        }

        return ArimaEstimation.ToVector<T>(PredictorOver(ArimaEstimation.ToDoubles(series), regressors).Fitted);
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="ARIMAModel{T}"/> class.
    /// </summary>
    /// <param name="options">The orders and settings; without them the model is statsmodels' default, the mean of the series.</param>
    public ARIMAModel(ARIMAOptions<T>? options = null) : base(options ??= new())
    {
        _arimaOptions = options;
        _anomalyThreshold = NumOps.Zero;
        _residualStdDev = NumOps.Zero;
        _residualMean = NumOps.Zero;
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
        int trainLen = _trainingSeries.Length;
        bool ahead = false;
        for (int i = 0; i < positions.Length; i++)
        {
            if (positions[i] >= trainLen) { ahead = true; break; }
        }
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
        int len = mean.Length;
        var lower = new double[len];
        var upper = new double[len];
        for (int i = 0; i < len; i++)
        {
            double width = z * Math.Sqrt(variance[i]);
            lower[i] = mean[i] - width;
            upper[i] = mean[i] + width;
        }
        return (Guarded(mean), Guarded(lower), Guarded(upper));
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
    /// Fits the model: settles the orders and the trend, then estimates every coefficient together by exact maximum
    /// likelihood, the estimator of statsmodels' ARIMA and SARIMAX.
    /// </summary>
    /// <param name="x">The time in the first column, then the regressors when <c>ExogenousCount</c> is set.</param>
    /// <param name="y">The series; NaN where a value is missing.</param>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        SarimaxPredictor.RefuseUnusedLagOrder(_arimaOptions.LagOrder, _arimaOptions.P);

        double[] series = ArimaEstimation.ToDoubles(y);
        double[][] regressors = SarimaxPredictor.Exogenous(x, _arimaOptions.ExogenousCount, nameof(x));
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

        if (_arimaOptions.EnableAnomalyDetection)
        {
            // The threshold comes from the one-step errors, once the model has its history; a missing value has none.
            double[] fitted = PredictorOver(series, regressors).Fitted;
            int first = fit.Form.Degree + fit.Form.P + fit.Form.SeasonalP * fit.Form.Period;
            var residualsList = new List<double>(Math.Max(0, series.Length - first));
            for (int t = first; t < series.Length; t++)
            {
                if (!double.IsNaN(series[t])) residualsList.Add(series[t] - fitted[t]);
            }
            ComputeAnomalyThreshold(ArimaEstimation.ToVector<T>(residualsList.ToArray()));

            // A perfect fit leaves only rounding errors, and one rounding error above the others is not an anomaly.
            double precision = typeof(T) == typeof(Half) ? 9.8e-4 : typeof(T) == typeof(float) ? 1.2e-7 : 2.3e-16;
            double maxAbs = 0.0;
            for (int t = 0; t < series.Length; t++)
            {
                if (!double.IsNaN(series[t]))
                {
                    double a = Math.Abs(series[t]);
                    if (a > maxAbs) maxAbs = a;
                }
            }
            double rounding = 16.0 * precision * maxAbs;
            if (NumOps.ToDouble(_anomalyThreshold) < rounding) _anomalyThreshold = NumOps.FromDouble(rounding);
            _hasAnomalyThreshold = true;
        }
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
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (!IsTrained)
        {
            throw new InvalidOperationException("Model must be trained before making predictions.");
        }

        if (_trainingRegressors.Columns > 0)
            throw new InvalidOperationException("Use Predict with the time and regressors for each prediction.");

        // The input holds the most recent values of the (differenced) series, newest first: input[0] is one step
        // back, input[k - 1] is k steps back. No innovations are passed, so the moving-average terms contribute
        // nothing here.
        // The autoregressive part is the product φ(L) Φ(L^s): every lag of it the input reaches, the value k steps
        // back being input[k - 1].
        double[] weights = _savedRecursion
            ? SavedLagWeights()
            : FittedForm().Product(ArimaEstimation.ToDoubles(_arCoefficients), ArimaEstimation.ToDoubles(_sarCoefficients), -1.0);
        int largestLag = 0;
        for (int i = weights.Length - 1; i >= 0; i--)
        {
            if (weights[i] != 0.0) { largestLag = i + 1; break; }
        }
        // A longer input has no place in the lag layout: it is a history (oldest first), which used to be read as
        // lags newest first and gave a value on another scale (-116.5 for a series heading to 160). With no
        // autoregressive lag (a pure MA fit) only the empty vector fits the layout.
        if (input.Length > largestLag)
        {
            throw new ArgumentException(
                $"Input length ({input.Length}) exceeds the largest autoregressive lag ({largestLag}): ARIMA PredictSingle takes " +
                "the most recent values of the (differenced) series, newest first. To forecast the values after a history, use Forecast(history, steps).",
                nameof(input));
        }

        if (_fitLinear && _fitD == 0 && _fitSeasonalD == 0)
            throw new InvalidOperationException("A linear trend needs a time index. Use Predict with the time of each prediction.");

        int limit = Math.Min(input.Length, largestLag);
        if (input is Vector<double> dIn)
        {
            var inSpan = dIn.AsSpan();
            double pred = RecursionConstant();
            for (int i = 0; i < limit; i++)
            {
                double w = weights[i];
                if (w != 0.0) pred += w * inSpan[i];
            }
            return NumOps.FromDouble(pred);
        }
        if (input is Vector<float> fIn)
        {
            var inSpan = fIn.AsSpan();
            double pred = RecursionConstant();
            for (int i = 0; i < limit; i++)
            {
                double w = weights[i];
                if (w != 0.0) pred += w * inSpan[i];
            }
            return NumOps.FromDouble(pred);
        }

        double[] inputDoubles = ArimaEstimation.ToDoubles(input);
        double genericPred = RecursionConstant();
        for (int i = 0; i < limit; i++)
        {
            double w = weights[i];
            if (w != 0.0) genericPred += w * inputDoubles[i];
        }

        return NumOps.FromDouble(genericPred);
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
                { "SeasonalARCoefficients", _savedRecursion ? ArimaEstimation.ToVector<T>(_seasonalArCoefficients) : _sarCoefficients.Clone() },
                { "SeasonalMACoefficients", _savedRecursion ? ArimaEstimation.ToVector<T>(_seasonalMaCoefficients) : _smaCoefficients.Clone() },
                { "Constant", RecursionConstant() },
                { "RegressionCoefficients", _regressionCoefficients.Clone() },
                { "InnovationVariance", _innovationVariance },
            
                // Additional settings from options
                { "LagOrder", _arimaOptions.LagOrder }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
        if (_savedRecursion) metadata.AdditionalInfo.Remove("InnovationVariance");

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
    /// will have a score of zero since there isn't enough history to make predictions. A missing value (NaN) has the
    /// score NaN and is never an anomaly.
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

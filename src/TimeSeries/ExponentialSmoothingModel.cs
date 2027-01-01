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
/// This model supports simple, double (with trend), and triple (with trend and seasonality) exponential smoothing, with
/// additive or multiplicative trend and season, an optional damped trend and an optional Box-Cox transform.
/// </para>
/// <para>
/// The recursion, the squared-error objective, the range of the smoothing factors and the defaults are those of
/// statsmodels' <c>ExponentialSmoothing</c> (<c>initialization_method="estimated"</c>).
/// </para>
/// <para>
/// A saved model contains the series it was trained on, because its forecasts continue that series.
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
/// // 48 months of sales; the first column numbers the months
/// var months = new Matrix&lt;double&gt;(48, 1);
/// var sales = new Vector&lt;double&gt;(48);
/// for (int t = 0; t &lt; 48; t++)
/// {
///     months[t, 0] = t;
///     sales[t] = 100 + 2 * t + 15 * Math.Sin(2 * Math.PI * t / 12);
/// }
///
/// var model = new ExponentialSmoothingModel&lt;double&gt;(new ExponentialSmoothingOptions&lt;double&gt;
/// {
///     TrendComponent = TrendComponent.Additive,
///     Seasonality = SeasonalComponent.Additive,
///     SeasonalPeriod = 12
/// });
/// model.Train(months, sales);
///
/// var next = new Matrix&lt;double&gt;(new double[,] { { 48 }, { 49 }, { 50 } });
/// var (forecast, lower, upper) = model.PredictWithIntervals(next, confidence: 0.95);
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
    /// Initializes a new instance with default settings: simple exponential smoothing.
    /// </summary>
    public ExponentialSmoothingModel()
        : this(new ExponentialSmoothingOptions<T>())
    {
    }

    /// <summary>The smoothing factor of the level: the weight of the newest observation, between 0 and 1.</summary>
    [FittedParameter]
    private T _alpha;

    /// <summary>The smoothing factor of the trend, between 0 and the level's; 0 without a trend.</summary>
    [FittedParameter]
    private T _beta;

    /// <summary>The smoothing factor of the season, between 0 and 1 minus the level's; 0 without a season.</summary>
    [FittedParameter]
    private T _gamma;

    /// <summary>The damping of the trend; 1 when it is not damped.</summary>
    [FittedParameter]
    private T _phi;

    /// <summary>The state before the first observation: the level, the trend, then one factor per seasonal position.</summary>
    [FittedParameter]
    private Vector<T> _initialValues;

    /// <summary>
    /// The series the model was fitted on. The forecasts start from the state the smoothing factors leave it in, which is
    /// recomputed from these, so a changed factor changes the forecasts consistently.
    /// </summary>
    [FittedParameter(InputSized = true)]
    private Vector<T> _trainingSeries = Vector<T>.Empty();

    // Whether the fitted seasonal effect is added to the level (true) or multiplies it (false).
    private bool _additiveSeasonal;

    // The Box-Cox exponent of the fit; used only with UseBoxCox.
    private double _boxCoxLambda = 1.0;

    // What a file of an earlier version holds instead of the training series: the state after it, the one-step
    // predictions inside it and its length. Such a model keeps forecasting from these; a new fit replaces them.
    private T _trainedLevel;
    private T _trainedTrend;
    private Vector<T> _trainedSeasonalFactors = Vector<T>.Empty();
    private Vector<T> _fittedValues = Vector<T>.Empty();
    private int _trainingLength;

    private bool HoldsStateOnly => _trainingSeries.Length == 0 && _trainingLength > 0;

    private int TrainedLength => HoldsStateOnly ? _trainingLength : _trainingSeries.Length;

    private ExponentialSmoothingOptions<T> EsOptions => (ExponentialSmoothingOptions<T>)Options;

    /// <summary>
    /// Initializes a new instance of the <see cref="ExponentialSmoothingModel{T}"/> class with the specified options.
    /// </summary>
    /// <param name="options">The configuration options for the exponential smoothing model.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> The options choose whether the model has a trend and a season and how they combine with
    /// the level. How strongly recent values count is learned from your data when the model is trained.</para>
    /// </remarks>
    public ExponentialSmoothingModel(ExponentialSmoothingOptions<T> options) : base(options)
    {
        _alpha = NumOps.FromDouble(options.InitialAlpha);
        _beta = options.TrendComponent != TrendComponent.None ? NumOps.FromDouble(options.InitialBeta) : NumOps.Zero;
        _gamma = options.Seasonality is not null ? NumOps.FromDouble(options.InitialGamma) : NumOps.Zero;
        _phi = NumOps.One;
        _initialValues = Vector<T>.Empty();
        _trainedLevel = NumOps.Zero;
        _trainedTrend = NumOps.Zero;
    }

    private HoltWintersForm OptionsForm(bool additiveSeason) => new(
        EsOptions.TrendComponent, EsOptions.DampedTrend, EsOptions.Seasonality is null ? 0 : EsOptions.SeasonalPeriod, additiveSeason);

    // The form that was fitted. An earlier version named its settings differently, so its files are read by their state.
    private HoltWintersForm FittedForm()
    {
        if (!HoldsStateOnly) return OptionsForm(_additiveSeasonal);
        bool hasTrend = !NumOps.Equals(_beta, NumOps.Zero) || !NumOps.Equals(_trainedTrend, NumOps.Zero)
            || (_initialValues.Length > 1 && !NumOps.Equals(_initialValues[1], NumOps.Zero));
        return new HoltWintersForm(
            hasTrend ? TrendComponent.Additive : TrendComponent.None, damped: false, _initialValues.Length - 2, _additiveSeasonal);
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // Files of an earlier version name their trend and season settings differently and do not have this entry.
        state.DeclareLayoutVersion("ExponentialSmoothingModel.Settings", 1, saved =>
        {
            if (saved == 0) TakeSettingsFromSavedState();
        });
    }

    // What an earlier version was fitted with, so that training it further keeps its trend and its season.
    private void TakeSettingsFromSavedState()
    {
        if (!IsTrained || !HoldsStateOnly || _initialValues.Length < 2) return;
        HoltWintersForm form = FittedForm();
        EsOptions.TrendComponent = form.HasTrend ? TrendComponent.Additive : TrendComponent.None;
        EsOptions.DampedTrend = EsOptions.UseBoxCox = false;
        EsOptions.SeasonalPeriod = form.Period;
        EsOptions.Seasonality = form.Period < 2 ? null : EsOptions.Seasonality ?? SeasonalComponent.Auto;
    }

    private bool UsesBoxCox => EsOptions.UseBoxCox && !HoldsStateOnly;

    /// <inheritdoc/>
    /// <exception cref="ArgumentException">
    /// The series has a missing or infinite value, or the chosen components do not suit it: a multiplicative trend or
    /// season and the Box-Cox transform need values above zero, and a season needs a period.
    /// </exception>
    protected override void ValidateTrainingInputs(Matrix<T> x, Vector<T> y)
    {
        base.ValidateTrainingInputs(x, y);
        if (EsOptions.Seasonality is not null && EsOptions.SeasonalPeriod < 2)
        {
            throw new ArgumentException(
                $"Seasonality is set but SeasonalPeriod is {EsOptions.SeasonalPeriod}. Set SeasonalPeriod to the number of steps in one season, at least 2.");
        }

        // statsmodels' seasonal_periods is likewise read only with seasonal set; here it is refused rather than dropped.
        if (EsOptions.Seasonality is null && EsOptions.SeasonalPeriod >= 2)
        {
            throw new ArgumentException(
                $"SeasonalPeriod is {EsOptions.SeasonalPeriod} but Seasonality is not set, so the model would have no season. " +
                "Set Seasonality to Additive, Multiplicative or Auto, or leave SeasonalPeriod at 0 for a model without a season.");
        }

        if (EsOptions.DampedTrend && EsOptions.TrendComponent == TrendComponent.None)
        {
            throw new ArgumentException("DampedTrend needs a trend: set TrendComponent to Additive or Multiplicative.");
        }

        double[] series = ArimaEstimation.ToDoubles(y);
        EnsureFinite(series, nameof(y));
        if (EsOptions.TrendComponent == TrendComponent.Multiplicative) EnsurePositive(series, "A multiplicative trend", nameof(y));
        if (EsOptions.Seasonality == SeasonalComponent.Multiplicative) EnsurePositive(series, "A multiplicative season", nameof(y));
        if (EsOptions.UseBoxCox) EnsurePositive(series, "The Box-Cox transform", nameof(y));
    }

    private static void EnsureFinite(double[] series, string name)
    {
        int index = Array.FindIndex(series, value => double.IsNaN(value) || double.IsInfinity(value));
        if (index >= 0)
        {
            throw new ArgumentException(
                $"The value at index {index} is missing or infinite. Exponential smoothing needs every value of the series: " +
                "fill the gap first (for example by interpolation), or use an ARIMA or Prophet model, which accept missing values.",
                name);
        }
    }

    private static void EnsurePositive(double[] series, string what, string name)
    {
        int index = Array.FindIndex(series, value => !(value > 0.0));
        if (index >= 0)
        {
            throw new ArgumentException($"{what} needs a series that stays above zero; the value at index {index} is {series[index]}.", name);
        }
    }

    /// <inheritdoc/>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        double[] series = ArimaEstimation.ToDoubles(y);
        if (EsOptions.UseBoxCox)
        {
            _boxCoxLambda = EsOptions.BoxCoxLambda ?? BoxCoxTransform.EstimateLambda(series);
            series = BoxCoxTransform.Forward(series, _boxCoxLambda);
        }

        // The smoothing factors and the starting level, trend and seasonal factors are chosen together to
        // minimise the squared forecast error over the series.
        HoltWintersEstimation.Fit FitWith(bool additive) => HoltWintersEstimation.Estimate(
            series, OptionsForm(additive), EsOptions.GridSearchStep, EsOptions.InitialAlpha, EsOptions.InitialBeta,
            EsOptions.InitialGamma, EsOptions.FitHorizon);

        HoltWintersEstimation.Fit fit = FitWith(EsOptions.Seasonality != SeasonalComponent.Multiplicative);
        if (EsOptions.Seasonality == SeasonalComponent.Auto && Array.TrueForAll(series, value => value > 0.0))
        {
            HoltWintersEstimation.Fit multiplicative = FitWith(false);
            if (multiplicative.Score < fit.Score) fit = multiplicative;
        }

        _additiveSeasonal = fit.Form.AdditiveSeason;
        _alpha = NumOps.FromDouble(fit.Start.Alpha);
        _beta = NumOps.FromDouble(fit.Start.Beta);
        _gamma = NumOps.FromDouble(fit.Start.Gamma);
        _phi = NumOps.FromDouble(fit.Start.Phi);
        var initArr = new double[2 + fit.Start.Seasonal.Length];
        initArr[0] = fit.Start.Level;
        initArr[1] = fit.Start.Trend;
        Array.Copy(fit.Start.Seasonal, 0, initArr, 2, fit.Start.Seasonal.Length);
        _initialValues = ArimaEstimation.ToVector<T>(initArr);
        _trainingSeries = y.Clone();
        ForgetSavedState();
    }

    private void ForgetSavedState()
    {
        _trainedLevel = _trainedTrend = NumOps.Zero;
        _trainedSeasonalFactors = _fittedValues = Vector<T>.Empty();
        _trainingLength = 0;
    }

    // The smoothing factors and the state before training, as the forecasts read them.
    private HoltWintersPoint Start()
    {
        double[] initial = ArimaEstimation.ToDoubles(_initialValues);
        var seasonal = initial.Length > 2 ? new double[initial.Length - 2] : Array.Empty<double>();
        if (seasonal.Length > 0) Array.Copy(initial, 2, seasonal, 0, seasonal.Length);
        return new HoltWintersPoint
        {
            Alpha = NumOps.ToDouble(_alpha),
            Beta = NumOps.ToDouble(_beta),
            Gamma = NumOps.ToDouble(_gamma),
            Phi = HoldsStateOnly ? 1.0 : NumOps.ToDouble(_phi),
            Level = initial[0],
            Trend = initial[1],
            Seasonal = seasonal,
        };
    }

    // The walk of the fitted model over its training series, on the scale it was fitted on.
    private HoltWintersEstimation.Fit Trained()
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("The model must be trained before making predictions.");
        }

        if (_trainingSeries.Length == 0 || _initialValues.Length < 2)
        {
            throw new InvalidOperationException(
                "This model was saved by an earlier version, whose files do not carry the training series that intervals and " +
                "fit statistics need. It still forecasts; train the model again for the rest.");
        }

        return HoltWintersEstimation.StateFrom(Transformed(ArimaEstimation.ToDoubles(_trainingSeries)), FittedForm(), Start());
    }

    // The fit as a file of an earlier version holds it, without the errors.
    private HoltWintersEstimation.Fit SavedFit()
    {
        HoltWintersPoint start = Start();
        return new HoltWintersEstimation.Fit
        {
            Form = FittedForm(),
            Start = start,
            End = new HoltWintersPoint
            {
                Alpha = start.Alpha, Beta = start.Beta, Gamma = start.Gamma, Phi = start.Phi,
                Level = NumOps.ToDouble(_trainedLevel),
                Trend = NumOps.ToDouble(_trainedTrend),
                Seasonal = ArimaEstimation.ToDoubles(_trainedSeasonalFactors),
            },
            Fitted = ArimaEstimation.ToDoubles(_fittedValues),
        };
    }

    private double[] Transformed(double[] values) => UsesBoxCox ? BoxCoxTransform.Forward(values, _boxCoxLambda) : values;

    private Vector<T> Restored(double[] values)
        => ArimaEstimation.ToVector<T>(UsesBoxCox ? BoxCoxTransform.Inverse(values, _boxCoxLambda) : values);

    // How many steps after training each row asks about; 0 and below are times inside training. Without a time index
    // to go by, as many rows as the training series had are the training series itself, and any other number of rows
    // are the steps that follow it.
    private int[] StepsAfterTraining(Matrix<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int trained = TrainedLength;
        if (HasTimeAxis) return StepsAhead(input);
        int rows = input.Rows;
        int first = rows == trained ? 1 - trained : 1;
        var steps = new int[rows];
        for (int i = 0; i < rows; i++) steps[i] = first + i;
        return steps;
    }

    // For each asked step, the value of `ahead` that many steps after training, or of `inside` at that time in it.
    private static double[] Pick(int[] steps, double[] ahead, double[] inside)
    {
        var result = new double[steps.Length];
        int lastInside = inside.Length - 1;
        for (int i = 0; i < steps.Length; i++)
        {
            int step = steps[i];
            result[i] = step >= 1 ? ahead[step - 1] : inside[lastInside + step];
        }
        return result;
    }

    private static int MaxStep(int[] steps)
    {
        int max = steps[0];
        for (int i = 1; i < steps.Length; i++)
        {
            if (steps[i] > max) max = steps[i];
        }
        return max;
    }

    /// <summary>
    /// Forecasts the times the rows of the input ask for.
    /// </summary>
    /// <param name="input">
    /// One row per time. When the first training column numbered the observations, each row's first column is the time it
    /// asks about; otherwise the rows are the steps that follow the training series, in order.
    /// </param>
    /// <returns>One value per row: a forecast, or for a time inside training the one-step prediction made for it.</returns>
    public override Vector<T> Predict(Matrix<T> input)
    {
        HoltWintersEstimation.Fit fit = IsTrained && HoldsStateOnly && _initialValues.Length >= 2 ? SavedFit() : Trained();
        int[] steps = StepsAfterTraining(input);
        if (steps.Length == 0) return Vector<T>.Empty();
        double[] forecast = HoltWintersEstimation.Forecast(
            fit.Form, fit.End, TrainedLength, ArimaEstimation.EnsureHorizon(MaxStep(steps)));
        return Restored(Pick(steps, forecast, fit.Fitted));
    }

    /// <summary>
    /// Forecasts the times the rows of the input ask for, with the range each value should fall in.
    /// </summary>
    /// <param name="input">One row per time, as for <see cref="Predict"/>.</param>
    /// <param name="confidence">The share of future values the range should contain, between 0 and 1. Default is 0.95.</param>
    /// <returns>The forecasts and the lower and upper end of each range.</returns>
    /// <remarks>
    /// <para>
    /// The errors are taken as normal with the variance of the training errors. Without a multiplicative component the
    /// variance of an error h steps ahead has a closed form (Hyndman et al. 2008, table 6.1), the one statsmodels'
    /// <c>ETSModel</c> uses. With a multiplicative component the range comes from 5000 simulated futures, repeatable
    /// through the Seed option. For a multiplicative trend, shocks are redrawn until both level and growth are positive.
    /// </para>
    /// <para><b>For Beginners:</b> A forecast is never exact. The range says how far off it may be: with 0.95, about 95 of
    /// 100 future values should fall inside. It widens the further ahead you look.</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The confidence is not between 0 and 1.</exception>
    public (Vector<T> Predictions, Vector<T> LowerBound, Vector<T> UpperBound) PredictWithIntervals(Matrix<T> input, double confidence = 0.95)
    {
        double z = NormalDistribution.TwoSidedQuantile(confidence);
        HoltWintersEstimation.Fit fit = Trained();
        int[] steps = StepsAfterTraining(input);
        if (steps.Length == 0) return (Vector<T>.Empty(), Vector<T>.Empty(), Vector<T>.Empty());

        int observed = _trainingSeries.Length;
        int horizon = ArimaEstimation.EnsureHorizon(MaxStep(steps));
        double sigma = Math.Sqrt(fit.SumOfSquares / observed);
        double[] forecast = HoltWintersEstimation.Forecast(fit.Form, fit.End, observed, horizon);
        double[] below, above;
        if (fit.Form.IsLinear)
        {
            double[] relVar = HoltWintersEstimation.RelativeForecastVariance(fit.Form, fit.End, horizon);
            below = new double[horizon];
            above = new double[horizon];
            double zSigma = z * sigma;
            for (int i = 0; i < horizon; i++)
            {
                double width = zSigma * Math.Sqrt(relVar[i]);
                below[i] = forecast[i] - width;
                above[i] = forecast[i] + width;
            }
        }
        else
        {
            (below, above) = HoltWintersEstimation.SimulateIntervals(
                fit.Form, fit.End, observed, horizon, sigma, confidence, SeedOr(0));
        }

        int count = steps.Length;
        int lastInside = fit.Fitted.Length - 1;
        double zSigmaIn = z * sigma;
        var predArr = new double[count];
        var lowerArr = new double[count];
        var upperArr = new double[count];
        for (int i = 0; i < count; i++)
        {
            int step = steps[i];
            if (step >= 1)
            {
                predArr[i] = forecast[step - 1];
                lowerArr[i] = below[step - 1];
                upperArr[i] = above[step - 1];
            }
            else
            {
                double fittedVal = fit.Fitted[lastInside + step];
                predArr[i] = fittedVal;
                lowerArr[i] = fittedVal - zSigmaIn;
                upperArr[i] = fittedVal + zSigmaIn;
            }
        }

        return (Restored(predArr), Restored(lowerArr), Restored(upperArr));
    }

    /// <summary>
    /// Reports how well the model fits its training series: the log-likelihood and the information criteria.
    /// </summary>
    /// <returns>The statistics of the fit.</returns>
    /// <remarks>
    /// <para>
    /// The criteria are statsmodels' for the same model: n log(SSE / n) plus the penalty, which leaves out the constant
    /// n (log 2π + 1) that <see cref="TimeSeriesFitStatistics.LogLikelihood"/> includes. The errors are those on the
    /// original scale of the series. Compare them between smoothing models only.
    /// </para>
    /// </remarks>
    public TimeSeriesFitStatistics GetFitStatistics()
    {
        HoltWintersEstimation.Fit fit = Trained();
        double sumOfSquares = fit.SumOfSquares;
        if (EsOptions.UseBoxCox)
        {
            double[] fitted = BoxCoxTransform.Inverse(fit.Fitted, _boxCoxLambda);
            double[] orig = ArimaEstimation.ToDoubles(_trainingSeries);
            double sse = 0.0;
            int len = Math.Min(orig.Length, fitted.Length);
            for (int i = 0; i < len; i++)
            {
                double d = orig[i] - fitted[i];
                sse += d * d;
            }
            sumOfSquares = sse;
        }

        // The smoothing factors and the starting state: a pair for the level, a pair for the trend, one per season, damping.
        int n = _trainingSeries.Length;
        int k = 2 + (fit.Form.HasTrend ? 2 : 0) + fit.Form.Period + (fit.Form.DampedTrend ? 1 : 0);
        double deviance = n * Math.Log(sumOfSquares / n);
        double aic = deviance + 2.0 * k;
        double left = n - k - 3.0;
        return new TimeSeriesFitStatistics(
            logLikelihood: -0.5 * (deviance + n * (Math.Log(2.0 * Math.PI) + 1.0)),
            aic: aic,
            aicc: left > 0.0 ? aic + 2.0 * (k + 2.0) * (k + 3.0) / left : double.PositiveInfinity,
            bic: deviance + k * Math.Log(n),
            hqic: double.NaN);
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        Vector<T> predictions = Predict(xTest);
        T mse = StatisticsHelper<T>.CalculateMeanSquaredError(predictions, yTest);
        return new Dictionary<string, T>
        {
            ["MSE"] = mse,
            ["RMSE"] = NumOps.Sqrt(mse),
            ["MAPE"] = StatisticsHelper<T>.CalculateMeanAbsolutePercentageError(predictions, yTest),
        };
    }

    /// <inheritdoc/>
    public override void Reset()
    {
        base.Reset();
        _alpha = NumOps.Zero;
        _beta = NumOps.Zero;
        _gamma = NumOps.Zero;
        _phi = NumOps.One;
        _initialValues = Vector<T>.Empty();
        _trainingSeries = Vector<T>.Empty();
        _boxCoxLambda = 1.0;
        ForgetSavedState();
    }

    /// <inheritdoc/>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
        => new ExponentialSmoothingModel<T>((ExponentialSmoothingOptions<T>)Options);

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        HoltWintersForm form = FittedForm();
        var info = new Dictionary<string, object>
        {
            { "Alpha", NumOps.ToDouble(_alpha) },
            { "Beta", NumOps.ToDouble(_beta) },
            { "Gamma", NumOps.ToDouble(_gamma) },
            { "Phi", NumOps.ToDouble(_phi) },
            { "InitialValues", _initialValues.Clone() },
            { "TrendComponent", (!form.HasTrend ? TrendComponent.None : form.MultiplicativeTrend ? TrendComponent.Multiplicative : TrendComponent.Additive).ToString() },
            { "DampedTrend", HoldsStateOnly ? false : EsOptions.DampedTrend },
            { "Seasonality", form.Period == 0 ? "None" : _additiveSeasonal ? "Additive" : "Multiplicative" },
            { "SeasonalPeriod", form.Period },
        };
        if (IsTrained && _trainingSeries.Length > 0)
        {
            TimeSeriesFitStatistics statistics = GetFitStatistics();
            info["LogLikelihood"] = statistics.LogLikelihood;
            info["AIC"] = statistics.Aic;
            info["AICc"] = statistics.Aicc;
            info["BIC"] = statistics.Bic;
        }

        return new ModelMetadata<T> { AdditionalInfo = info, ModelDataProvider = () => SerializeForMetadata() };
    }

    // Predict(history, horizon) is Forecast(history, horizon): PredictSingle does not take a history (it takes one feature row),
    // so the generic recursion, which hands PredictSingle the history, is not this model's history prediction.
    private protected override bool LookbackPredictIsForecast => true;

    /// <summary>
    /// Predicts one value: the row is read as a single-row input to <see cref="Predict"/>.
    /// </summary>
    /// <param name="input">One feature row; its first value is the time when training had a time index.</param>
    /// <returns>The predicted value.</returns>
    public override T PredictSingle(Vector<T> input)
    {
        ValidateFeatureRow(input);
        return Predict(Matrix<T>.CreateFromVector(input))[0];
    }

    /// <summary>
    /// Forecasts the values that follow a history, with the fitted smoothing factors.
    /// </summary>
    /// <param name="history">
    /// The observed values, oldest first. A history that begins with the training series continues from the fitted starting
    /// state; for any other, the starting level and trend are estimated on it and the fitted seasonal factors are kept.
    /// </param>
    /// <param name="steps">The number of values to forecast.</param>
    /// <returns>The forecasts, 1 to <paramref name="steps"/> steps after the history.</returns>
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

        double[] values = ArimaEstimation.ToDoubles(history);
        EnsureFinite(values, nameof(history));
        HoltWintersForm form = FittedForm();
        if (form.MultiplicativeTrend) EnsurePositive(values, "A multiplicative trend", nameof(history));
        // An earlier version forecast from any history.
        if (form.Period > 0 && !_additiveSeasonal && !HoldsStateOnly) EnsurePositive(values, "A multiplicative season", nameof(history));
        if (UsesBoxCox) EnsurePositive(values, "The Box-Cox transform", nameof(history));
        double[] transformed = Transformed(values);
        // An earlier version took a history as long as the training series to start where that did.
        bool continues;
        if (HoldsStateOnly)
        {
            continues = values.Length == _trainingLength && _initialValues.Length >= 2;
        }
        else if (_trainingSeries.Length > 0 && values.Length >= _trainingSeries.Length)
        {
            continues = true;
            if (_trainingSeries is Vector<double> dTrain)
            {
                var trainSpan = dTrain.AsSpan();
                for (int i = 0; i < trainSpan.Length; i++)
                {
                    if (values[i] != trainSpan[i]) { continues = false; break; }
                }
            }
            else if (_trainingSeries is Vector<float> fTrain)
            {
                var trainSpan = fTrain.AsSpan();
                for (int i = 0; i < trainSpan.Length; i++)
                {
                    if (values[i] != trainSpan[i]) { continues = false; break; }
                }
            }
            else
            {
                double[] trainArr = ArimaEstimation.ToDoubles(_trainingSeries);
                for (int i = 0; i < trainArr.Length; i++)
                {
                    if (values[i] != trainArr[i]) { continues = false; break; }
                }
            }
        }
        else
        {
            continues = false;
        }
        HoltWintersEstimation.Fit fit = continues
            ? HoltWintersEstimation.StateFrom(transformed, form, Start())
            : HoltWintersEstimation.StateAfter(transformed, form, Start(), EsOptions.FitHorizon);
        return Restored(HoltWintersEstimation.Forecast(form, fit.End, values.Length, steps));
    }
}

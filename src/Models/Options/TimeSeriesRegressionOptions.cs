namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for time series regression models, which analyze data collected over time
/// to identify patterns and make predictions.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// Time series regression extends traditional regression analysis to account for the temporal nature of data,
/// where observations are collected sequentially over time. These models can capture trends, seasonal patterns,
/// and the effects of past values on current and future values.
/// </para>
/// <para><b>For Beginners:</b> Time series regression helps you analyze and predict data that changes over time,
/// like stock prices, weather patterns, or monthly sales figures. Unlike regular regression that just looks for
/// relationships between variables, time series regression also considers when things happened. It can detect
/// patterns like "sales always increase in December" or "temperature today is related to temperature yesterday."
/// This class lets you configure how the model analyzes these time-based patterns.</para>
/// </remarks>
public class TimeSeriesRegressionOptions<T> : RegressionOptions<T>
{
    // Preserve derived settings and inherited training options. Models copy mutable collections separately.
    internal static TOptions CopyForModel<TOptions>(TOptions options) where TOptions : TimeSeriesRegressionOptions<T>
        => (TOptions)options.MemberwiseClone();

    /// <summary>
    /// Gets or sets the number of input features (variables) observed at each time step.
    /// </summary>
    /// <value>The feature count, defaulting to 1 — a univariate series.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is how many things you measure at each point in time. Tracking
    /// only a stock's closing price is one feature, so the default of 1 describes a single series
    /// over time. Tracking price, volume and volatility together is three, and the model then
    /// learns from all of them at once.
    /// </para>
    /// <para>
    /// Declared here rather than on each model because all twelve forecasting models that take it
    /// — Hippo, MOIRAI, Mamba, Mamba2, RWKVForecaster, S4, TimeGPT, TimeGrad, TimeLLM, TimeMachine,
    /// Timer and UniTS — derive from this class, all default it to 1, and all called it by this
    /// name while it was a constructor parameter (issue #2090).
    /// </para>
    /// <para>
    /// This class is deliberately NOT re-parented onto
    /// <see cref="ModelHyperparameterOptions"/> to gain the property: that base derives from
    /// <see cref="NeuralNetworkOptions"/>, and <see cref="RegressionOptions{T}"/> also serves the
    /// classical, non-neural regression models, which should not acquire neural-network
    /// configuration as a side effect.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1, Source = "Box, Jenkins & Reinsel (2015), Time Series Analysis, Ch. 1: univariate series (1 feature) default")]
    public int NumFeatures { get; set; } = 1;

    /// <summary>
    /// Gets or sets the lag order, which determines how many previous time steps are used as predictors.
    /// </summary>
    /// <value>The lag order, defaulting to 1.</value>
    /// <remarks>
    /// <para>
    /// The lag order specifies how many previous observations are included as explanatory variables in the model.
    /// For example, a lag order of 2 means that values from both t-1 and t-2 time steps are used to predict the value at time t.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how far back in time the model looks when making predictions.
    /// With the default value of 1, the model considers only the previous time period (like yesterday's value when
    /// predicting today's). If you set it to 3, the model would look at the three previous time periods
    /// (like the last three days' values). Higher values help capture longer-term patterns but require more data
    /// and can make the model more complex.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1, Source = "Box, Jenkins & Reinsel (2015), Time Series Analysis, Ch. 3: AR(1) first-order lag default")]
    [AiDotNet.Attributes.OptionBehaviourExempt("RWKVForecaster is a neural RWKV-7 sequence forecaster trained by gradient steps; it reads the whole ContextLength window, not a fixed set of lagged regressors.", ModelType = typeof(AiDotNet.Finance.Forecasting.StateSpace.RWKVForecaster<>))]
    public int LagOrder { get; set; } = 1;

    /// <summary>
    /// Gets or sets whether to include a trend component in the model.
    /// </summary>
    /// <value>True to include a trend component, defaulting to true.</value>
    /// <remarks>
    /// <para>
    /// When enabled, the model will include a linear trend term to capture consistent upward or downward movement in the data.
    /// This helps the model account for long-term directional changes that aren't explained by other variables.
    /// </para>
    /// <para><b>For Beginners:</b> This determines whether the model should look for overall upward or downward
    /// movement in your data over time. With the default value of true, the model will try to identify if your data
    /// is generally increasing or decreasing (like a growing customer base or declining costs). If your data doesn't
    /// have a clear direction over time, you might set this to false to simplify the model.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(true, Source = "Hyndman & Athanasopoulos (2021), Forecasting: Principles and Practice, Ch. 7: linear trend included by default")]
    [AiDotNet.Attributes.OptionBehaviourExempt("RWKVForecaster is a neural RWKV-7 sequence forecaster trained by gradient steps; it has no explicit trend term (RevIN normalizes each window's level and scale).", ModelType = typeof(AiDotNet.Finance.Forecasting.StateSpace.RWKVForecaster<>))]
    public bool IncludeTrend { get; set; } = true;

    /// <summary>
    /// Gets or sets the deterministic part a stationary model fits around: none, a constant level, a level with a linear
    /// trend, or (the default) whichever of the last two the data supports.
    /// </summary>
    /// <value>The trend, defaulting to <see cref="AiDotNet.Enums.AutoRegressiveTrend.Auto"/>.</value>
    /// <remarks>
    /// <para>Read by the models that describe a series as movement around a level: autoregressive, moving-average,
    /// volatility and state-space models. Models with their own trend component do not use it.</para>
    /// <para><b>For Beginners:</b> If your series keeps rising or falling, the model needs a trend to follow it;
    /// otherwise its forecasts fall back toward the average of the past. Leave this on Auto and the model adds a
    /// trend only when the data clearly has one.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(AiDotNet.Enums.AutoRegressiveTrend.Auto, Source = "Hyndman & Khandakar (2008), JSS 27(3): automatic drift/constant trend selection")]
    [AiDotNet.Attributes.OptionBehaviourExempt("The finance forecasters are neural networks trained by gradient steps on normalized windows; they fit no deterministic level or trend term for this option to select. It is read by the classical models built on TimeSeriesModelBase.", ModelType = typeof(AiDotNet.Finance.Base.ForecastingModelBase<>))]
    public AiDotNet.Enums.AutoRegressiveTrend Trend { get; set; } = AiDotNet.Enums.AutoRegressiveTrend.Auto;

    /// <summary>
    /// Gets or sets what a forecasting network learns of a series: its values, or their distance from the last value it reads.
    /// </summary>
    /// <value>
    /// The target. When it is not set, a series model made from a network uses the target set on the network's own options;
    /// without one it is <see cref="AiDotNet.Enums.ForecastTarget.Value"/>.
    /// </value>
    /// <exception cref="ArgumentOutOfRangeException">The value is no <see cref="AiDotNet.Enums.ForecastTarget"/>.</exception>
    /// <remarks>
    /// <para>It applies to a forecasting network used as a series model (<c>AsTimeSeriesModel</c>). Every other time series
    /// model learns the values, and refuses to train with another target. Data given to a network as tensors is
    /// used as it is.</para>
    /// <para><b>For Beginners:</b> If your series climbs above everything it reached in training, try
    /// <see cref="AiDotNet.Enums.ForecastTarget.ChangeFromLastValue"/>.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Read only by a forecasting network used as a series model, whose own tests cover it; every other time series model refuses to train with a target other than Value, and a network trained on tensors gets targets the caller prepared.")]
    [AiDotNet.Attributes.PaperDefault(AiDotNet.Enums.ForecastTarget.Value, Source = "Hyndman & Athanasopoulos (2021), Forecasting: Principles and Practice, Ch. 1: direct level-value forecasting default")]
    public AiDotNet.Enums.ForecastTarget Target
    {
        get => ConfiguredTarget ?? AiDotNet.Enums.ForecastTarget.Value;
        set => ConfiguredTarget = value is AiDotNet.Enums.ForecastTarget.Value or AiDotNet.Enums.ForecastTarget.ChangeFromLastValue
            ? value
            : throw new ArgumentOutOfRangeException(nameof(Target), value, "Unknown forecast target.");
    }

    /// <summary>Gets or sets the target that was set, or null when it was left to the default.</summary>
    /// <value>The value given to <see cref="Target"/>, or null.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A network's own options can state a target too. With null here that one is used; a target
    /// set here wins, also when it is <see cref="AiDotNet.Enums.ForecastTarget.Value"/>.</para>
    /// </remarks>
    internal AiDotNet.Enums.ForecastTarget? ConfiguredTarget { get; set; }

    /// <summary>
    /// Gets or sets the seasonal period of the time series data.
    /// </summary>
    /// <value>The seasonal period, defaulting to 0 (no seasonality).</value>
    /// <remarks>
    /// <para>
    /// The seasonal period represents how many time steps make up one complete cycle of seasonal pattern.
    /// For example, 12 for monthly data with yearly seasonality, 7 for daily data with weekly seasonality.
    /// A value of 0 indicates that no seasonal component should be included in the model.
    /// </para>
    /// <para><b>For Beginners:</b> This tells the model if your data has regular patterns that repeat at fixed intervals.
    /// The default value of 0 means "don't look for seasonal patterns." If you're analyzing monthly data and expect
    /// yearly patterns (like retail sales peaking every December), you would set this to 12. For daily data with
    /// weekly patterns, you'd use 7. For quarterly data with yearly patterns, you'd use 4. This helps the model
    /// recognize and predict these recurring cycles.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0, Source = "Hyndman & Athanasopoulos (2021), Forecasting: Principles and Practice, Ch. 2: non-seasonal series (period 0) default")]
    [AiDotNet.Attributes.OptionBehaviourExempt("RWKVForecaster is a neural RWKV-7 sequence forecaster trained by gradient steps; it has no explicit seasonal term.", ModelType = typeof(AiDotNet.Finance.Forecasting.StateSpace.RWKVForecaster<>))]
    public int SeasonalPeriod { get; set; } = 0; // 0 means no seasonality

    /// <summary>
    /// Gets or sets whether to apply autocorrelation correction to the model.
    /// </summary>
    /// <value>True to apply autocorrelation correction, defaulting to true.</value>
    /// <remarks>
    /// <para>
    /// Autocorrelation occurs when error terms in a time series are correlated across observations, violating
    /// standard regression assumptions. When this option is enabled, the model applies methods to correct for
    /// this correlation, improving the accuracy of coefficient estimates and predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This determines whether the model should adjust for the fact that errors in
    /// time series data tend to be related to each other. With the default value of true, the model will make
    /// these adjustments, which usually improves accuracy. For example, if the model consistently underestimates
    /// values for several days in a row, this correction helps it recognize and fix that pattern. You should
    /// generally leave this enabled unless you have a specific reason to disable it.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(true, Source = "Cochrane & Orcutt (1949), JASA 44(245): serial autocorrelation correction enabled by default")]
    [AiDotNet.Attributes.OptionBehaviourExempt("RWKVForecaster is a neural RWKV-7 sequence forecaster trained by gradient steps; residual autocorrelation correction belongs to the regression forecasters.", ModelType = typeof(AiDotNet.Finance.Forecasting.StateSpace.RWKVForecaster<>))]
    public bool AutocorrelationCorrection { get; set; } = true;

    /// <summary>
    /// Gets or sets the specific type of time series model to use.
    /// </summary>
    /// <value>The time series model type, defaulting to ARIMA.</value>
    /// <remarks>
    /// <para>
    /// Different time series model types have different capabilities and are suited to different types of data.
    /// ARIMA (AutoRegressive Integrated Moving Average) is a flexible and widely-used approach that can handle
    /// many common time series patterns.
    /// </para>
    /// <para><b>For Beginners:</b> This selects which specific algorithm the model uses to analyze your time series data.
    /// The default is ARIMA, which is a popular and versatile method that works well for many types of time data.
    /// Other options might include methods like exponential smoothing (good for data with clear trends and seasonality)
    /// or VAR (Vector AutoRegression, good for analyzing relationships between multiple time series).
    /// Unless you're familiar with the different methods, starting with ARIMA is usually a good choice.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(TimeSeriesModelType.ARIMA, Source = "Box, Jenkins & Reinsel (2015), Time Series Analysis: ARIMA baseline model family")]
    [AiDotNet.Attributes.OptionBehaviourExempt("The finance forecasters are neural networks trained by gradient steps; the classical regression ModelType selector does not apply. It is read by classical models built on TimeSeriesModelBase.", ModelType = typeof(AiDotNet.Finance.Base.ForecastingModelBase<>))]
    public TimeSeriesModelType ModelType { get; set; } = TimeSeriesModelType.ARIMA;

    /// <summary>
    /// Gets or sets the loss function used for gradient computation and model training.
    /// </summary>
    /// <value>The loss function, defaulting to null (which will use MeanSquaredErrorLoss).</value>
    /// <remarks>
    /// <para>
    /// The loss function determines how the model measures prediction errors during training.
    /// Different loss functions are appropriate for different types of problems and data characteristics.
    /// If null, the model will use Mean Squared Error (MSE) as the default loss function.
    /// </para>
    /// <para><b>For Beginners:</b> This determines how the model measures its mistakes during training.
    /// The default (null) uses Mean Squared Error, which works well for most time series forecasting tasks.
    /// You can provide a custom loss function if you have specific requirements, such as:
    /// - MeanAbsoluteErrorLoss for robustness to outliers
    /// - HuberLoss for a balance between MSE and MAE
    /// - Custom loss functions for domain-specific error metrics
    /// </para>
    /// </remarks>
    public ILossFunction<T>? LossFunction { get; set; } = null;

    /// <summary>
    /// Gets or sets the maximum absolute value allowed for predictions.
    /// </summary>
    /// <value>
    /// A positive value to clamp predictions, or <c>null</c> (default) to auto-scale
    /// based on training data range (1000x the maximum observed absolute value).
    /// </value>
    /// <remarks>
    /// <para>
    /// This guards against numerical overflow in recursive/autoregressive forecasting loops
    /// where unstable coefficients can cause predictions to diverge exponentially.
    /// </para>
    /// <para>
    /// Priority chain:
    /// <list type="number">
    /// <item>User-specified value (this property) — for domain-specific bounds</item>
    /// <item>Auto-scaled from training data (1000x max |y|) — adapts to dataset scale</item>
    /// <item>Fallback to 1e15 — when no training data is available</item>
    /// </list>
    /// </para>
    /// <para><b>For Beginners:</b> Leave this as null (the default) and the model will
    /// automatically determine a reasonable limit based on your training data. Only set
    /// this if you know your predictions should stay within specific bounds (e.g., set to
    /// 100 for percentage data that should never exceed 100).</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("RWKVForecaster is a neural RWKV-7 sequence forecaster trained by gradient steps; its forecasts are denormalized by RevIN and not clamped.", ModelType = typeof(AiDotNet.Finance.Forecasting.StateSpace.RWKVForecaster<>))]
    public double? MaxPredictionAbsValue { get; set; } = null;

    /// <summary>
    /// Gets or sets the maximum wall-clock training time in seconds.
    /// </summary>
    /// <value>Maximum training time in seconds, defaulting to 0 (no limit).</value>
    /// <remarks>
    /// <para>
    /// When set to a positive value, this provides a safety net to prevent runaway training.
    /// If training exceeds this time, a <see cref="OperationCanceledException"/> is thrown.
    /// This composes with any <see cref="CancellationToken"/> passed by the caller — whichever fires first wins.
    /// </para>
    /// <para><b>For Beginners:</b> This is an optional safety limit on how long training can take.
    /// The default is 0, meaning no time limit. Set to a positive value (e.g., 300 for 5 minutes)
    /// if you want to prevent training from running indefinitely. This is useful for large datasets
    /// or complex models where training might hang.</para>
    /// </remarks>
    private int _maxTrainingTimeSeconds;

    /// <summary>Wall-clock training budget in seconds.</summary>
    [AiDotNet.Attributes.PaperDefault(0, Source = "Library runtime budget default: 0 = unbounded wall-clock training time")]
    [AiDotNet.Attributes.OptionBehaviourExempt("RWKVForecaster is a neural RWKV-7 sequence forecaster trained by gradient steps; each Train call is one optimizer step, so the regression fitting time limit does not apply.", ModelType = typeof(AiDotNet.Finance.Forecasting.StateSpace.RWKVForecaster<>))]
    public int MaxTrainingTimeSeconds
    {
        get => _maxTrainingTimeSeconds;
        set => _maxTrainingTimeSeconds = value < 0
            ? throw new ArgumentOutOfRangeException(nameof(MaxTrainingTimeSeconds),
                value, "MaxTrainingTimeSeconds cannot be negative. Use 0 for no limit.")
            : value;
    }

    /// <summary>
    /// Gets or sets whether training stops once the monitored loss stops improving.
    /// </summary>
    /// <value><c>true</c> to enable early stopping; defaults to <c>false</c>.</value>
    /// <remarks>
    /// <para>
    /// When enabled, a model's <c>Epochs</c> setting becomes an upper bound rather than an exact
    /// iteration count: training ends as soon as the epoch loss fails to improve by at least
    /// <see cref="EarlyStoppingMinDelta"/> for <see cref="EarlyStoppingPatience"/> consecutive
    /// epochs. Pairs with the best-epoch-weights checkpointing the deep models already perform, so
    /// stopping returns the best parameters seen rather than the last ones.
    /// </para>
    /// <para>
    /// Defaults to <c>false</c> so existing configurations keep their exact-iteration-count
    /// contract.
    /// </para>
    /// <para>
    /// <b>Scope:</b> a forecasting network used as a series model (<c>AsTimeSeriesModel</c>) watches its
    /// loss on the latest part of the series, which it does not learn from, and then trains from
    /// scratch on all of it for the best number of epochs. Every other model monitors the
    /// <i>training</i> loss it reports, so it detects a plateau, not overfitting (training loss keeps
    /// falling while the loss on unseen data rises).
    /// </para>
    /// <para><b>For Beginners:</b> Early stopping ends training when the model stops getting
    /// better, instead of always running a fixed number of passes, which saves time and avoids
    /// wasted work.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(false, Source = "Prechelt (1998), Early Stopping - But When?: fixed-epoch schedule unless early stopping is explicitly enabled")]
    [AiDotNet.Attributes.OptionBehaviourExempt("RWKVForecaster is a neural RWKV-7 sequence forecaster trained by gradient steps; each Train call is one optimizer step, so the regression fitting loop's early stopping does not apply.", ModelType = typeof(AiDotNet.Finance.Forecasting.StateSpace.RWKVForecaster<>))]
    public bool UseEarlyStopping { get; set; } = false;

    /// <summary>
    /// Gets or sets how many consecutive non-improving epochs to tolerate before stopping.
    /// </summary>
    /// <value>The patience in epochs, defaulting to 10. Must be positive.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Training loss wobbles from epoch to epoch, so stopping at the
    /// very first bad epoch would quit too soon. Patience is how many bad epochs in a row to sit
    /// through before giving up.</para>
    /// </remarks>
    private int _earlyStoppingPatience = 10;

    /// <summary>Number of epochs without improvement after which training stops early.</summary>
    [AiDotNet.Attributes.PaperDefault(10, Source = "Prechelt (1998), Early Stopping - But When?: 10-epoch patience window")]
    [AiDotNet.Attributes.OptionBehaviourExempt("RWKVForecaster is a neural RWKV-7 sequence forecaster trained by gradient steps; each Train call is one optimizer step, so the regression fitting loop's early stopping does not apply.", ModelType = typeof(AiDotNet.Finance.Forecasting.StateSpace.RWKVForecaster<>))]
    public int EarlyStoppingPatience
    {
        get => _earlyStoppingPatience;
        set => _earlyStoppingPatience = value <= 0
            ? throw new ArgumentOutOfRangeException(nameof(EarlyStoppingPatience),
                value, "EarlyStoppingPatience must be positive.")
            : value;
    }

    /// <summary>
    /// Gets or sets the smallest loss decrease that counts as an improvement.
    /// </summary>
    /// <value>The minimum delta, defaulting to 1e-4. Must not be negative.</value>
    /// <remarks>
    /// <para>
    /// Guards against a loss that keeps creeping down by negligible amounts registering as real
    /// progress and so never triggering the patience counter.
    /// </para>
    /// <para><b>For Beginners:</b> Training loss almost always drops by a tiny amount every epoch,
    /// even when the model has effectively stopped learning. This is the smallest drop that still
    /// counts as "getting better" — anything smaller is treated as no improvement, so training can
    /// actually stop. Bigger values stop sooner; smaller values keep training longer.</para>
    /// </remarks>
    private double _earlyStoppingMinDelta = 1e-4;

    /// <summary>Smallest improvement in validation loss that counts as progress for early stopping.</summary>
    [AiDotNet.Attributes.PaperDefault(1e-4, Source = "Prechelt (1998), Early Stopping - But When?: 1e-4 minimum improvement threshold")]
    [AiDotNet.Attributes.OptionBehaviourExempt("RWKVForecaster is a neural RWKV-7 sequence forecaster trained by gradient steps; each Train call is one optimizer step, so the regression fitting loop's early stopping does not apply.", ModelType = typeof(AiDotNet.Finance.Forecasting.StateSpace.RWKVForecaster<>))]
    public double EarlyStoppingMinDelta
    {
        get => _earlyStoppingMinDelta;
        set => _earlyStoppingMinDelta = value < 0 || double.IsNaN(value)
            ? throw new ArgumentOutOfRangeException(nameof(EarlyStoppingMinDelta),
                value, "EarlyStoppingMinDelta cannot be negative or NaN.")
            : value;
    }

    /// <summary>
    /// Gets or sets how quantile forecasts past the model's trained horizon are sampled
    /// when a neural forecaster is used through <c>AsTimeSeriesModel()</c>.
    /// </summary>
    /// <value>The forecast sampling settings, or <c>null</c> to use default sampling.</value>
    public ForecastSamplingOptions? ForecastSampling { get; set; }

    /// <summary>
    /// Gets or sets an optional time-series decomposition method used for post-build decomposition analysis
    /// surfaced on <c>AiModelResult.TimeSeriesDecomposition</c>.
    /// </summary>
    /// <value>The decomposition method, or <c>null</c> to omit decomposition analysis.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Supply a decomposition method to report the series trend,
    /// seasonal pattern, and remaining variation after the build.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Post-build decomposition diagnostic audit; does not alter model training or Predict outputs. Covered by TimeSeriesDecompositionTests.")]
    public AiDotNet.Interfaces.ITimeSeriesDecomposition<T>? TimeSeriesDecomposition { get; set; }

    /// <summary>
    /// Gets or sets an optional extra financial metric appended to the default post-build financial
    /// evaluation set surfaced on <c>AiModelResult.FinancialEvaluation</c>.
    /// </summary>
    /// <value>An additional financial metric, or <c>null</c> to keep only the default metrics.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Supply a metric to add a financial performance measure to the
    /// model's automatic financial evaluation. This does not replace the default metrics.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Adds an extra post-build financial evaluation metric to AiModelResult.FinancialEvaluation; does not alter model training or Predict outputs. Covered by FinancialAutoEvaluationBuildTests.")]
    public AiDotNet.Finance.Evaluation.IFinancialMetric<T>? FinancialMetric { get; set; }

    /// <summary>Initializes a new instance with default settings.</summary>
    public TimeSeriesRegressionOptions() { }

    /// <summary>
    /// Creates a deep copy of an existing <see cref="TimeSeriesRegressionOptions{T}"/>, including the
    /// early-stopping settings that a shallow clone would otherwise reset to their defaults.
    /// </summary>
    /// <param name="other">The options instance to copy.</param>
    /// <exception cref="System.ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public TimeSeriesRegressionOptions(TimeSeriesRegressionOptions<T> other)
    {
        if (other is null) { throw new System.ArgumentNullException(nameof(other)); }

        // Inherited settings (RegressionOptions<T> / ModelOptions have no copy constructor).
        MaxTrainingTimeSeconds = other.MaxTrainingTimeSeconds;
        DecompositionMethod = other.DecompositionMethod;
        UseIntercept = other.UseIntercept;
        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;

        // Time-series settings.
        NumFeatures = other.NumFeatures;
        LagOrder = other.LagOrder;
        IncludeTrend = other.IncludeTrend;
        Trend = other.Trend;
        ConfiguredTarget = other.ConfiguredTarget;
        SeasonalPeriod = other.SeasonalPeriod;
        AutocorrelationCorrection = other.AutocorrelationCorrection;
        ModelType = other.ModelType;
        LossFunction = other.LossFunction;
        MaxPredictionAbsValue = other.MaxPredictionAbsValue;
        TimeSeriesDecomposition = other.TimeSeriesDecomposition;
        FinancialMetric = other.FinancialMetric;

        // Early-stopping settings (the fields this copy constructor exists to preserve).
        UseEarlyStopping = other.UseEarlyStopping;
        EarlyStoppingPatience = other.EarlyStoppingPatience;
        EarlyStoppingMinDelta = other.EarlyStoppingMinDelta;
        ForecastSampling = other.ForecastSampling is not null
            ? new ForecastSamplingOptions(other.ForecastSampling)
            : null;
    }
}

using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Exponential Smoothing, a time series forecasting method that gives
/// exponentially decreasing weights to older observations.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// Exponential smoothing is a popular forecasting method for time series data that works by applying
/// weighted averages where the weights decrease exponentially as observations get older. This means
/// recent observations have more influence on forecasts than older observations.
/// </para>
/// <para><b>For Beginners:</b> Exponential smoothing is like a weighted average that gives more importance
/// to recent data points and less importance to older ones. Imagine predicting tomorrow's temperature:
/// you might care more about today's temperature than what happened two weeks ago. This method works
/// similarly, gradually "forgetting" older data while focusing on newer trends. It's particularly good
/// for data that changes over time and where recent observations are more relevant for prediction.
/// This class lets you configure how quickly the model "forgets" old data and how it handles trends
/// and seasonal patterns.</para>
/// </remarks>
public class ExponentialSmoothingOptions<T> : TimeSeriesRegressionOptions<T>, AiDotNet.Models.ISavedOptionsUpgrade
{
    /// <summary>
    /// A file that does not name <see cref="TrendComponent"/> is of an earlier version, whose unset <see cref="FitHorizon"/>
    /// meant one season. It keeps that. Its season was one only with a period, and a trend was on by default; a fitted
    /// model then takes both from its fit.
    /// </summary>
    void AiDotNet.Models.ISavedOptionsUpgrade.UpgradeSaved(ICollection<string> savedNames)
    {
        if (savedNames is null) throw new ArgumentNullException(nameof(savedNames));
        if (savedNames.Contains(nameof(TrendComponent))) return;
        if (FitHorizon < 1) FitHorizon = Math.Max(SeasonalPeriod, 1);
        if (SeasonalPeriod < 2) Seasonality = null;
        TrendComponent = AiDotNet.Enums.TrendComponent.Additive;
        DampedTrend = UseBoxCox = false;
        BoxCoxLambda = null;
    }

    /// <summary>
    /// Gets or sets the initial smoothing factor (alpha) that controls the weight given to recent observations.
    /// </summary>
    /// <value>The initial alpha value, defaulting to 0.3.</value>
    /// <remarks>
    /// <para>
    /// Alpha is the primary smoothing parameter that determines how quickly the influence of older observations
    /// decreases. Values range from 0 to 1, with higher values giving more weight to recent observations
    /// and less weight to older ones.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how quickly the model "forgets" older data points.
    /// With the default value of 0.3, the model gives moderate importance to recent observations while
    /// still considering older data. A higher value (closer to 1) would make the model focus almost
    /// entirely on the most recent data points, making it react quickly to changes but potentially
    /// overreacting to random fluctuations. A lower value (closer to 0) would make the model consider
    /// a longer history, resulting in smoother forecasts that might be slower to detect new trends.
    /// Think of it as adjusting how "short-term focused" your predictions should be.</para>
    /// </remarks>
    public double InitialAlpha { get; set; } = 0.3;

    /// <summary>
    /// Gets or sets the initial trend smoothing factor (beta) that controls the weight given to the trend component.
    /// </summary>
    /// <value>The initial beta value, defaulting to 0.1.</value>
    /// <remarks>
    /// <para>
    /// Beta is the trend smoothing parameter that determines how the model responds to changes in the trend
    /// of the time series. Values range from 0 to 1, with higher values making the trend component more
    /// responsive to recent changes in the trend.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how quickly the model adapts to changes in the direction
    /// of your data. With the default value of 0.1, the model gradually adjusts its understanding of trends.
    /// For example, if your sales data has been increasing by 5% each month but suddenly starts increasing
    /// by 10% each month, a higher beta value would make the model recognize and adapt to this change in
    /// trend more quickly. Lower values create more stable trend estimates that don't change dramatically
    /// with short-term fluctuations. This is only used when <see cref="TrendComponent"/> is set.</para>
    /// </remarks>
    public double InitialBeta { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets the initial seasonal smoothing factor (gamma) that controls the weight given to the seasonal component.
    /// </summary>
    /// <value>The initial gamma value, defaulting to 0.1.</value>
    /// <remarks>
    /// <para>
    /// Gamma is the seasonal smoothing parameter that determines how the model responds to changes in the
    /// seasonal pattern of the time series. Values range from 0 to 1, with higher values making the seasonal
    /// component more responsive to recent changes in the seasonal pattern.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how quickly the model adapts to changes in seasonal patterns
    /// in your data. With the default value of 0.1, the model gradually updates its understanding of seasonal
    /// effects. For example, if your retail business always had a December sales spike of 50% but this year
    /// it's 70%, a higher gamma value would make the model adjust its seasonal expectations more quickly.
    /// Lower values create more stable seasonal estimates that don't change dramatically with one unusual
    /// season. This is only used when <see cref="Seasonality"/> is set.</para>
    /// </remarks>
    public double InitialGamma { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets whether the model has a trend, and how the trend combines with the level.
    /// </summary>
    /// <value>
    /// <see cref="AiDotNet.Enums.TrendComponent.None"/> by default, as statsmodels' <c>ExponentialSmoothing(trend=None)</c>.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Without a trend the forecast is flat. An additive trend rises or falls by a fixed
    /// amount each step (Holt's method); a multiplicative one grows by a fixed percentage and needs a series that stays
    /// above zero.</para>
    /// </remarks>
    [PaperDefault(AiDotNet.Enums.TrendComponent.None, Source = "statsmodels 0.15.0, holtwinters.ExponentialSmoothing: trend=None")]
    public AiDotNet.Enums.TrendComponent TrendComponent { get; set; } = AiDotNet.Enums.TrendComponent.None;

    /// <summary>
    /// Gets or sets whether the trend fades out as the forecast looks further ahead.
    /// </summary>
    /// <value>False by default, as statsmodels' <c>damped_trend</c>.</value>
    /// <remarks>
    /// <para>The damping factor is estimated with the smoothing factors, between 0.8 and 0.995. Needs a trend.</para>
    /// <para><b>For Beginners:</b> Growth rarely continues for ever. A damped trend flattens out over time, which often
    /// makes long forecasts more accurate.</para>
    /// </remarks>
    [PaperDefault(false, Source = "statsmodels 0.15.0, holtwinters.ExponentialSmoothing: damped_trend=False")]
    public bool DampedTrend { get; set; } = false;

    /// <summary>
    /// Gets or sets the step size for grid search when optimizing smoothing parameters.
    /// </summary>
    /// <value>The grid search step size, defaulting to 0.1.</value>
    /// <remarks>
    /// <para>
    /// When the model is being trained, it can search for optimal values of alpha, beta, and gamma by
    /// testing different combinations. This parameter controls how finely the search grid is divided,
    /// with smaller values providing more precise but more computationally expensive optimization.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how thoroughly the model searches for the best smoothing
    /// parameters. With the default value of 0.1, the model will try values like 0.1, 0.2, 0.3, etc.
    /// A smaller value like 0.01 would make it try more values (0.01, 0.02, 0.03, etc.), potentially
    /// finding better parameters but taking longer to train. Think of it as the precision of the model's
    /// search for optimal settings - smaller steps mean a more detailed search but require more
    /// computation time.</para>
    /// </remarks>
    public double GridSearchStep { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets how many steps ahead the forecast error that the fit minimises looks.
    /// </summary>
    /// <value>The number of steps, at least 1. Default is 1, the criterion statsmodels minimises.</value>
    /// <remarks>
    /// <para>
    /// The smoothing factors and the starting state are chosen to minimise the squared error of the forecasts 1
    /// to this many steps ahead, made from every point of the training series.
    /// </para>
    /// <para>
    /// A seasonal model has two very different ways to predict the next observation well: a smooth level with a
    /// seasonal shape, or a level that jumps to each new observation. One step ahead they fit almost equally;
    /// the second can forecast a season ahead far worse. Setting this to one season tells them apart.
    /// </para>
    /// <para><b>For Beginners:</b> This decides what "a good fit" means while the model learns: 1 tunes it to predict the
    /// very next value, 12 (for monthly data) to predict the whole next year.</para>
    /// <para><b>Reference:</b> Hyndman, Koehler, Ord and Snyder, "Forecasting with Exponential Smoothing"
    /// (2008), section 5.2 (the average mean squared error criterion).</para>
    /// </remarks>
    [PaperDefault(1, Source = "statsmodels 0.15.0, holtwinters.ExponentialSmoothing: fit() minimises the one-step squared error")]
    public int FitHorizon { get; set; } = 1;

    /// <summary>
    /// Gets or sets whether the model has a season of <see cref="TimeSeriesRegressionOptions{T}.SeasonalPeriod"/> steps, and
    /// how it combines with the level.
    /// </summary>
    /// <value>
    /// Null by default: no season, as statsmodels' <c>seasonal=None</c>.
    /// <see cref="AiDotNet.Enums.SeasonalComponent.Auto"/> fits both forms where the series stays above zero and keeps the
    /// one with the smaller forecast error.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Set this, and the seasonal period, when your data has a pattern that repeats: 12 for
    /// monthly data with a yearly pattern, 7 for daily data with a weekly one. A seasonal swing of a fixed size is
    /// additive; one that grows with the series is multiplicative.</para>
    /// </remarks>
    public AiDotNet.Enums.SeasonalComponent? Seasonality { get; set; }

    /// <summary>
    /// Gets or sets whether the series is Box-Cox transformed before the fit and the forecasts transformed back.
    /// </summary>
    /// <value>False by default, as statsmodels' <c>use_boxcox</c>. Needs a series that stays above zero.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When the ups and downs of a series grow with its size, this evens them out first, which
    /// makes the series easier to model.</para>
    /// </remarks>
    [PaperDefault(false, Source = "statsmodels 0.15.0, holtwinters.ExponentialSmoothing: use_boxcox=False")]
    public bool UseBoxCox { get; set; } = false;

    /// <summary>
    /// Gets or sets the Box-Cox exponent used when <see cref="UseBoxCox"/> is set.
    /// </summary>
    /// <value>
    /// Null by default: the exponent is estimated by maximum likelihood, as <c>scipy.stats.boxcox</c> does for statsmodels.
    /// 0 is the logarithm and 1 leaves the shape of the series unchanged.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Leave this unset to let the model learn a power from your training data.
    /// Set it to zero to use logarithms, or supply the same power for every series you want to compare.</para>
    /// </remarks>
    public double? BoxCoxLambda { get; set; }
}

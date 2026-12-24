using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for <see cref="AiDotNet.TimeSeries.ProphetModel{T, TInput, TOutput}"/>. The defaults are those of
/// prophet 1.6.0.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The input type of the model.</typeparam>
/// <typeparam name="TOutput">The output type of the model.</typeparam>
/// <remarks>
/// <para>
/// Prophet describes a series as a trend plus repeating patterns plus the effects of holidays and other known influences. The
/// first input column holds the time in days, the next ones the <see cref="Regressors"/>, and columns after those can hold a
/// capacity, a floor or the condition of a seasonality.
/// </para>
/// <para><b>For Beginners:</b> Prophet suits daily or weekly business data with a few seasons of history. Start with the
/// defaults and dates converted by <c>DateTime.ToOADate()</c>; add holidays and regressors for what the plain forecast
/// misses.</para>
/// <para>Reference: Taylor and Letham (2018), Forecasting at Scale, The American Statistician, 72(1), 37–45.</para>
/// </remarks>
public class ProphetOptions<T, TInput, TOutput> : TimeSeriesRegressionOptions<T>
{
    /// <summary>Initializes a new instance with prophet's defaults.</summary>
    public ProphetOptions()
    {
    }

    /// <summary>Initializes a new instance as an independent copy of <paramref name="other"/>.</summary>
    public ProphetOptions(ProphetOptions<T, TInput, TOutput> other)
        : base(other)
    {
        NumFeatures = other.NumFeatures;
        Growth = other.Growth;
        Capacity = other.Capacity;
        CapacityColumn = other.CapacityColumn;
        Floor = other.Floor;
        FloorColumn = other.FloorColumn;
        Scaling = other.Scaling;
        ChangepointCount = other.ChangepointCount;
        ChangepointRange = other.ChangepointRange;
        ChangePointPriorScale = other.ChangePointPriorScale;
        YearlySeasonality = other.YearlySeasonality;
        WeeklySeasonality = other.WeeklySeasonality;
        DailySeasonality = other.DailySeasonality;
        YearlyFourierOrder = other.YearlyFourierOrder;
        WeeklyFourierOrder = other.WeeklyFourierOrder;
        DailyFourierOrder = other.DailyFourierOrder;
        SeasonalityMode = other.SeasonalityMode;
        SeasonalityPriorScale = other.SeasonalityPriorScale;
        CountryHolidays = other.CountryHolidays;
        HolidayPriorScale = other.HolidayPriorScale;
        HolidaysMode = other.HolidaysMode;
        McmcSamples = other.McmcSamples;
        PredictionIntervalWidth = other.PredictionIntervalWidth;
        UncertaintySamples = other.UncertaintySamples;
        IncludeCurveUncertainty = other.IncludeCurveUncertainty;
        MatchProphetPredictions = other.MatchProphetPredictions;
        EnableAnomalyDetection = other.EnableAnomalyDetection;
        AnomalyThresholdSigma = other.AnomalyThresholdSigma;
        Changepoints = new List<T>(other.Changepoints);
        Seasonalities = other.Seasonalities.ConvertAll(item => new ProphetSeasonality
        {
            Name = item.Name,
            Period = item.Period,
            FourierOrder = item.FourierOrder,
            PriorScale = item.PriorScale,
            Mode = item.Mode,
            ConditionColumn = item.ConditionColumn,
        });
        Holidays = other.Holidays.ConvertAll(item => new ProphetHoliday
        {
            Name = item.Name,
            Date = item.Date,
            LowerWindow = item.LowerWindow,
            UpperWindow = item.UpperWindow,
            PriorScale = item.PriorScale,
        });
        Regressors = other.Regressors.ConvertAll(item => new ProphetRegressor
        {
            PriorScale = item.PriorScale,
            Standardize = item.Standardize,
            Mode = item.Mode,
        });
    }

    /// <summary>
    /// Gets or sets how the trend grows. Default is a line whose slope may change.
    /// </summary>
    /// <value>Linear growth by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Choose <see cref="ProphetGrowth.Logistic"/> for a series that levels off at a known limit, and set the
    /// limit with <see cref="Capacity"/>. Choose <see cref="ProphetGrowth.Flat"/> for one without a trend.</para>
    /// </remarks>
    [PaperDefault(ProphetGrowth.Linear, Source = "prophet 1.6.0, Prophet(): growth='linear'")]
    public ProphetGrowth Growth { get; set; } = ProphetGrowth.Linear;

    /// <summary>
    /// Gets or sets the level a logistic trend cannot pass, in the units of the series.
    /// </summary>
    /// <value>A fixed upper limit, or null.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The size of the market, for example. Logistic growth needs this or
    /// <see cref="CapacityColumn"/>.</para>
    /// <para><b>For Beginners:</b> Set a column instead if the limit varies over time.</para>
    /// </remarks>
    public double? Capacity { get; set; }

    /// <summary>
    /// Gets or sets the input column (counted from 0) with the capacity of every row, for a limit that changes over time.
    /// </summary>
    /// <value>A zero-based column index, or null.</value>
    /// <remarks><para><b>For Beginners:</b> Use this to supply a different market size for each date.</para></remarks>
    public int? CapacityColumn { get; set; }

    /// <summary>
    /// Gets or sets the level a logistic trend cannot fall below. Default is 0.
    /// </summary>
    /// <value>The lower limit, zero by default.</value>
    /// <remarks><para><b>For Beginners:</b> Set this to the smallest level the trend can reach.</para></remarks>
    public double Floor { get; set; } = 0.0;

    /// <summary>
    /// Gets or sets the input column (counted from 0) with the floor of every row.
    /// </summary>
    /// <value>A zero-based column index, or null.</value>
    /// <remarks><para><b>For Beginners:</b> Choose a column when the lower limit changes over time.</para></remarks>
    public int? FloorColumn { get; set; }

    /// <summary>
    /// Gets or sets how the series is scaled before the fit, which is what the prior scales are measured against.
    /// </summary>
    /// <value>The scaling method, AbsMax by default.</value>
    /// <remarks><para><b>For Beginners:</b> Scaling puts large and small series on a comparable scale during fitting.</para></remarks>
    [PaperDefault(ProphetScaling.AbsMax, Source = "prophet 1.6.0, Prophet(): scaling='absmax'")]
    public ProphetScaling Scaling { get; set; } = ProphetScaling.AbsMax;

    /// <summary>
    /// Gets or sets the times at which the trend may change, in the units of the time column. Empty places
    /// <see cref="ChangepointCount"/> of them evenly over the data.
    /// </summary>
    /// <value>An empty list for automatic selection, or specific times.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Set it when you know when things changed, such as the day of a product launch. For dates
    /// use <c>DateTime.ToOADate()</c>.</para>
    /// </remarks>
    public List<T> Changepoints { get; set; } = new List<T>();

    /// <summary>
    /// Gets or sets the number of places where the trend may change. Default is 25; the fit leaves most of them unused.
    /// </summary>
    /// <value>The maximum number of candidate points, 25 by default.</value>
    /// <remarks>
    /// <para>Not used when <see cref="Changepoints"/> is set. A short series gets fewer.</para>
    /// <para><b>For Beginners:</b> More candidates allow more places for the trend to change.</para>
    /// </remarks>
    [PaperDefault(25, Source = "prophet 1.6.0, Prophet(): n_changepoints=25")]
    public int ChangepointCount { get; set; } = 25;

    /// <summary>
    /// Gets or sets the first part of the data in which the trend may change, as a share. Default is 0.8.
    /// </summary>
    /// <value>The fraction of history searched for changes, defaulting to 0.8.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The last part is left out because a change seen in a few values only is often noise.</para>
    /// </remarks>
    [PaperDefault(0.8, Source = "prophet 1.6.0, Prophet(): changepoint_range=0.8")]
    public double ChangepointRange { get; set; } = 0.8;

    /// <summary>
    /// Gets or sets how readily the trend changes. Default is 0.05.
    /// </summary>
    /// <value>A positive scale, 0.05 by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Raise it (0.5) when the trend lags behind real turns; lower it (0.005) when it follows noise.</para>
    /// </remarks>
    [PaperDefault(0.05, Source = "prophet 1.6.0, Prophet(): changepoint_prior_scale=0.05")]
    public double ChangePointPriorScale { get; set; } = 0.05;

    /// <summary>
    /// Gets or sets whether there is a yearly pattern. <c>null</c>, the default, adds one when the data covers two years.
    /// </summary>
    /// <value>True to enable, false to disable, or null for automatic selection.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The seasonalities count days, so the time column has to be in days.</para>
    /// </remarks>
    public bool? YearlySeasonality { get; set; }

    /// <summary>
    /// Gets or sets whether there is a weekly pattern. <c>null</c>, the default, adds one when the data covers two weeks and
    /// its rows are less than a week apart.
    /// </summary>
    /// <value>True to enable, false to disable, or null for automatic selection.</value>
    /// <remarks><para><b>For Beginners:</b> Weekly patterns can capture differences between weekdays and weekends.</para></remarks>
    public bool? WeeklySeasonality { get; set; }

    /// <summary>
    /// Gets or sets whether there is a daily pattern. <c>null</c>, the default, adds one when the data covers two days and
    /// its rows are less than a day apart.
    /// </summary>
    /// <value>True to enable, false to disable, or null for automatic selection.</value>
    /// <remarks><para><b>For Beginners:</b> Use this with several measurements per day to learn hourly patterns.</para></remarks>
    public bool? DailySeasonality { get; set; }

    /// <summary>
    /// Gets or sets the number of sine and cosine pairs of the yearly pattern.
    /// </summary>
    /// <value>A positive order, or null for automatic selection.</value>
    /// <remarks>
    /// <para>The automatic order starts at 10 and decreases for sparse observations (6 for monthly data).
    /// An explicit order is always used as supplied.</para>
    /// <para><b>For Beginners:</b> Each extra pair can describe a finer change within the year.</para>
    /// </remarks>
    [PaperDefault(10, Source = "prophet 1.6.0, Prophet(): yearly_seasonality='auto' has 10 terms")]
    public int? YearlyFourierOrder { get; set; }

    /// <summary>
    /// Gets or sets the number of sine and cosine pairs of the weekly pattern. Default is 3.
    /// </summary>
    /// <value>A positive order, 3 by default.</value>
    /// <remarks><para><b>For Beginners:</b> Increase it to capture sharper changes during a week.</para></remarks>
    [PaperDefault(3, Source = "prophet 1.6.0, Prophet(): weekly_seasonality='auto' has 3 terms")]
    public int WeeklyFourierOrder { get; set; } = 3;

    /// <summary>
    /// Gets or sets the number of sine and cosine pairs of the daily pattern. Default is 4.
    /// </summary>
    /// <value>A positive order, 4 by default.</value>
    /// <remarks><para><b>For Beginners:</b> Increase it for a more detailed pattern within the day.</para></remarks>
    [PaperDefault(4, Source = "prophet 1.6.0, Prophet(): daily_seasonality='auto' has 4 terms")]
    public int DailyFourierOrder { get; set; } = 4;

    /// <summary>
    /// Gets or sets how the seasonalities combine with the trend, and the regressors that set no mode of their own.
    /// </summary>
    /// <value>Additive by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When the swings grow with the level, as air traffic does, choose
    /// <see cref="ProphetComponentMode.Multiplicative"/>.</para>
    /// </remarks>
    [PaperDefault(ProphetComponentMode.Additive, Source = "prophet 1.6.0, Prophet(): seasonality_mode='additive'")]
    public ProphetComponentMode SeasonalityMode { get; set; } = ProphetComponentMode.Additive;

    /// <summary>
    /// Gets or sets how large the seasonal patterns may become. Default is 10; a small value such as 0.1 flattens them.
    /// </summary>
    /// <value>A positive scale, 10 by default.</value>
    /// <remarks><para><b>For Beginners:</b> Smaller values shrink repeating effects toward zero.</para></remarks>
    [PaperDefault(10.0, Source = "prophet 1.6.0, Prophet(): seasonality_prior_scale=10.0")]
    public double SeasonalityPriorScale { get; set; } = 10.0;

    /// <summary>
    /// Gets or sets further patterns, each with its own period and settings.
    /// </summary>
    /// <value>An initially empty list of repeating patterns.</value>
    /// <remarks><para><b>For Beginners:</b> Add a cycle here for events such as a fortnightly payday.</para></remarks>
    public List<ProphetSeasonality> Seasonalities { get; set; } = new List<ProphetSeasonality>();

    /// <summary>
    /// Gets or sets the holidays and events with an effect of their own, past and future.
    /// </summary>
    /// <value>An initially empty list of holiday events.</value>
    /// <remarks>
    /// <para>The time column then holds days as <c>DateTime.ToOADate()</c> counts them.</para>
    /// <para><b>For Beginners:</b> Add dates that tend to change the series, such as store closures.</para>
    /// </remarks>
    public List<ProphetHoliday> Holidays { get; set; } = new List<ProphetHoliday>();

    /// <summary>
    /// Gets or sets the country whose national holidays are added, by its two- or three-letter code, such as "US".
    /// </summary>
    /// <value>A country code, or null to skip national holidays.</value>
    /// <remarks>
    /// <para>The days are those of the Python package <c>holidays</c>, for 1970 to 2050; other times are refused. A holiday the
    /// training data does not contain has no effect. Regional holidays are not included.</para>
    /// <para><b>For Beginners:</b> Choose the country whose holidays affect your observations.</para>
    /// </remarks>
    public string? CountryHolidays { get; set; }

    /// <summary>
    /// Gets or sets how large the effects of holidays and regressors may become. Default is 10.
    /// </summary>
    /// <value>A positive scale, 10 by default.</value>
    /// <remarks><para><b>For Beginners:</b> Lower it when a holiday has little effect on the forecast.</para></remarks>
    [PaperDefault(10.0, Source = "prophet 1.6.0, Prophet(): holidays_prior_scale=10.0")]
    public double HolidayPriorScale { get; set; } = 10.0;

    /// <summary>
    /// Gets or sets how holidays combine with the trend; <c>null</c>, the default, takes <see cref="SeasonalityMode"/>.
    /// </summary>
    /// <value>An explicit mode, or null to inherit the seasonality mode.</value>
    /// <remarks><para><b>For Beginners:</b> Use additive mode for a holiday that changes sales by a fixed amount.</para></remarks>
    public ProphetComponentMode? HolidaysMode { get; set; }

    /// <summary>
    /// Gets or sets the extra inputs: one entry for column 1, one for column 2 and so on.
    /// </summary>
    /// <value>An initially empty list of extra predictors.</value>
    /// <remarks>
    /// <para>A column that no setting mentions is ignored.</para>
    /// <para><b>For Beginners:</b> For a price in column 1 add <c>new ProphetRegressor()</c>. A forecast then needs the future
    /// prices too.</para>
    /// </remarks>
    public List<ProphetRegressor> Regressors { get; set; } = new List<ProphetRegressor>();

    /// <summary>
    /// Gets or sets the number of steps of each of the four sampling chains, half of them a warm-up. 0, the default, finds the
    /// most likely coefficients only.
    /// </summary>
    /// <value>Zero for optimization, or at least two samples.</value>
    /// <remarks>
    /// <para>With samples, predictions are averages over the draws and the intervals include the uncertainty of the seasonal
    /// patterns. The inherited <c>Seed</c> chooses the random numbers; the same seed gives the same model.</para>
    /// <para><b>For Beginners:</b> 300 is a common choice. It takes longer and changes the forecast little; use it when the
    /// intervals matter.</para>
    /// </remarks>
    [PaperDefault(0, Source = "prophet 1.6.0, Prophet(): mcmc_samples=0")]
    public int McmcSamples { get; set; } = 0;

    /// <summary>
    /// Gets or sets the share of values the prediction interval should contain. Default is 0.8.
    /// </summary>
    /// <value>The target coverage fraction, 0.8 by default.</value>
    /// <remarks><para><b>For Beginners:</b> A higher value gives a wider range of likely outcomes.</para></remarks>
    [PaperDefault(0.8, Source = "prophet 1.6.0, Prophet(): interval_width=0.8")]
    public double PredictionIntervalWidth { get; set; } = 0.8;

    /// <summary>
    /// Gets or sets the number of simulations behind a prediction interval. Default is 1000.
    /// </summary>
    /// <value>The number of simulations, 1000 by default.</value>
    /// <remarks>
    /// <para>More make the ends of the interval steadier. With 0 the model has no intervals.</para>
    /// <para><b>For Beginners:</b> More runs make interval estimates steadier and take more time.</para>
    /// </remarks>
    [PaperDefault(1000, Source = "prophet 1.6.0, Prophet(): uncertainty_samples=1000")]
    public int UncertaintySamples { get; set; } = 1000;

    /// <summary>
    /// Gets or sets whether prediction intervals include how uncertain the fitted curve itself is. Null, the default, includes
    /// it unless <see cref="MatchProphetPredictions"/> is set; true together with that setting is refused.
    /// </summary>
    /// <value>True to include, false to exclude, or null for the model default.</value>
    /// <remarks>
    /// <para>prophet leaves this uncertainty out unless it samples, so its intervals hold fewer values than they promise: about
    /// 75% instead of 80% in our simulations of weekly data, against 79 to 81% with it. It is taken from the curvature of the
    /// density at its maximum and learned in training, so a change applies from the next one. With <see cref="McmcSamples"/> the
    /// draws carry it already and this setting does nothing.</para>
    /// <para>Intervals stay too narrow either way when the trend keeps changing strongly: with a rate that moved at every step,
    /// an 80% interval held 39% of the values.</para>
    /// <para><b>For Beginners:</b> The model does not know the pattern exactly, it estimates it from your data. With this on, the
    /// range of a forecast accounts for that.</para>
    /// </remarks>
    public bool? IncludeCurveUncertainty { get; set; }

    /// <summary>
    /// Gets or sets whether predictions and intervals repeat what prophet 1.6.0 does where it departs from its own model.
    /// Default is false.
    /// </summary>
    /// <value>False by default.</value>
    /// <remarks>
    /// <para>There are two such places. prophet's <c>predict</c> multiplies the floor by the multiplicative effects, which its
    /// fit does not; and its default intervals let the trend change only at the dates you ask for, taken as evenly spaced,
    /// which goes wrong for a few dates far apart.</para>
    /// <para><b>For Beginners:</b> Turn this on only to compare the results with prophet's.</para>
    /// </remarks>
    public bool MatchProphetPredictions { get; set; } = false;

    /// <summary>
    /// Gets or sets whether training also learns how large an ordinary error is, for <c>DetectAnomalies</c>.
    /// </summary>
    /// <value>False by default.</value>
    /// <remarks><para><b>For Beginners:</b> Enable this to flag observations far from their predictions.</para></remarks>
    public bool EnableAnomalyDetection { get; set; } = false;

    /// <summary>
    /// Gets or sets how many standard deviations above the mean absolute error an error counts as an anomaly. Default is 3.
    /// </summary>
    /// <value>A threshold in standard deviations, 3 by default.</value>
    /// <remarks><para><b>For Beginners:</b> Raise this to flag fewer unusual observations.</para></remarks>
    public double AnomalyThresholdSigma { get; set; } = 3.0;
}

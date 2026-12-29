using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Seasonal-Trend-Loess (STL) decomposition, a versatile method
/// for decomposing time series into seasonal, trend, and residual components.
/// </summary>
/// <typeparam name="T">The data type used in matrix operations for the decomposition.</typeparam>
/// <remarks>
/// <para>
/// STL (Seasonal-Trend decomposition using Loess) is a robust method for decomposing time series data into 
/// three components: seasonal, trend, and remainder (residual). It uses iterative Loess smoothing (locally 
/// estimated scatterplot smoothing) to extract these components, making it flexible for handling a wide 
/// variety of seasonal patterns and trends. The algorithm is particularly valuable for time series with 
/// complex seasonality, non-linear trends, or outliers. This class provides extensive configuration options 
/// for controlling the STL decomposition process, including parameters for the seasonal and trend components, 
/// robustness iterations, window sizes, and additional adjustments for calendar effects. These options allow 
/// fine-tuning of the decomposition to match the specific characteristics of the time series being analyzed.
/// </para>
/// <para><b>For Beginners:</b> STL decomposition helps break down your time series into meaningful components.
/// 
/// When analyzing time series data:
/// - It's often useful to separate different patterns in the data
/// - STL decomposition splits your data into three parts:
///   1. Seasonal component: Repeating patterns (daily, weekly, monthly, etc.)
///   2. Trend component: Long-term direction (increasing, decreasing, etc.)
///   3. Residual component: What remains after removing season and trend
/// 
/// This separation helps you:
/// - Understand the underlying patterns in your data
/// - Identify anomalies that don't fit the patterns
/// - Make better forecasts by modeling each component separately
/// - Remove seasonality to focus on the trend
/// 
/// STL uses a technique called LOESS (locally estimated scatterplot smoothing) to
/// extract these components in a flexible way that works for many different types of data.
/// 
/// This class lets you configure exactly how the decomposition works to best match your data.
/// </para>
/// </remarks>
[AiDotNet.Attributes.PaperDefault(nameof(SeasonalPeriod), 12, Source = "Cleveland et al. (1990), STL: monthly seasonal cycle (period 12) default")]
public class STLDecompositionOptions<T> : TimeSeriesRegressionOptions<T>
{
    /// <summary>Initializes a new instance with the STLDecomposition defaults.</summary>
    public STLDecompositionOptions()
    {
        // Monthly seasonality.
        SeasonalPeriod = 12;
    }

    /// <summary>Initializes a new instance as a copy of <paramref name="other"/>, with every setting copied.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public STLDecompositionOptions(STLDecompositionOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        SeasonalDegree = other.SeasonalDegree;
        TrendDegree = other.TrendDegree;
        SeasonalJump = other.SeasonalJump;
        TrendJump = other.TrendJump;
        InnerLoopPasses = other.InnerLoopPasses;
        RobustIterations = other.RobustIterations;
        RobustWeightThreshold = other.RobustWeightThreshold;
        LowPassDegree = other.LowPassDegree;
        LowPassJump = other.LowPassJump;
        SeasonalLoessWindow = other.SeasonalLoessWindow;
        LowPassFilterWindowSize = other.LowPassFilterWindowSize;
        TrendLoessWindow = other.TrendLoessWindow;
        AlgorithmType = other.AlgorithmType;
        Dates = (DateTime[])other.Dates.Clone();
        StartDate = other.StartDate;
        Interval = other.Interval;
        AdjustForDayOfWeek = other.AdjustForDayOfWeek;
        AdjustForMonthOfYear = other.AdjustForMonthOfYear;
        AdjustForHolidays = other.AdjustForHolidays;
        DayOfWeekFactors = other.DayOfWeekFactors?.Clone();
        MonthOfYearFactors = other.MonthOfYearFactors?.Clone();
        Holidays = new Dictionary<DateTime, T>(other.Holidays);
        OutlierDetectionMethod = other.OutlierDetectionMethod;
        ZScoreThreshold = other.ZScoreThreshold;
        IQRMultiplier = other.IQRMultiplier;
    }


    /// <summary>
    /// Gets or sets the degree of the polynomial used in the seasonal LOESS smoothing.
    /// </summary>
    /// <value>An integer value of 0 or 1, defaulting to 1.</value>
    /// <remarks>
    /// <para>
    /// This property specifies the degree of the polynomial used in the LOESS smoothing for the seasonal component. 
    /// A value of 0 uses a constant (flat) local approximation, while a value of 1 (the default) uses a linear 
    /// local approximation. The linear approximation generally provides a better fit to the data, capturing local 
    /// trends within the seasonal component, but may be more sensitive to noise. The constant approximation is 
    /// more robust to noise but may not capture subtle changes in the seasonal pattern. The choice between these 
    /// options depends on the characteristics of the seasonal pattern and the presence of noise in the data.
    /// </para>
    /// <para><b>For Beginners:</b> This setting controls how flexible the seasonal component can be.
    /// 
    /// When extracting the seasonal component:
    /// - The algorithm fits small local models to segments of data
    /// - This setting determines whether those local models are flat or sloped
    /// 
    /// The default value of 1 means:
    /// - Local linear models are used (can have a slope)
    /// - This allows the seasonal pattern to change more flexibly
    /// 
    /// Your options are:
    /// - 0: Constant/flat local models (more stable, less flexible)
    /// - 1: Linear local models (more flexible, can capture changing patterns)
    /// 
    /// When to adjust this value:
    /// - Set to 0 if your data is noisy and you want a more stable seasonal component
    /// - Keep at 1 (default) if you want to capture subtle changes in the seasonal pattern
    /// 
    /// For example, in retail sales data where seasonal patterns might gradually change
    /// over time, a value of 1 would better capture this evolution.
    /// </para>
    /// </remarks>
    [PaperDefault(1, Source = "statsmodels 0.15.0, tsa.seasonal.STL: seasonal_deg=1")]
    public int SeasonalDegree { get; set; } = 1;

    /// <summary>
    /// Gets or sets the degree of the polynomial used in the trend LOESS smoothing.
    /// </summary>
    /// <value>An integer value of 0 or 1, defaulting to 1.</value>
    /// <remarks>
    /// <para>
    /// This property specifies the degree of the polynomial used in the LOESS smoothing for the trend component. 
    /// A value of 0 uses a constant (flat) local approximation, while a value of 1 (the default) uses a linear 
    /// local approximation. The linear approximation generally provides a better fit to the data, capturing 
    /// changes in the direction of the trend, but may be more sensitive to noise. The constant approximation is 
    /// more robust to noise but may not capture changes in the trend direction as effectively. The choice between 
    /// these options depends on the characteristics of the trend and the presence of noise in the data.
    /// </para>
    /// <para><b>For Beginners:</b> This setting controls how flexible the trend component can be.
    /// 
    /// When extracting the trend component:
    /// - The algorithm fits small local models to segments of data
    /// - This setting determines whether those local models are flat or sloped
    /// 
    /// The default value of 1 means:
    /// - Local linear models are used (can have a slope)
    /// - This allows the trend to change direction more flexibly
    /// 
    /// Your options are:
    /// - 0: Constant/flat local models (more stable, less flexible)
    /// - 1: Linear local models (more flexible, can capture changing directions)
    /// 
    /// When to adjust this value:
    /// - Set to 0 if your data is noisy and you want a more stable trend
    /// - Keep at 1 (default) if you want to capture changes in trend direction
    /// 
    /// For example, in economic data where trends might change direction during recessions
    /// and recoveries, a value of 1 would better capture these turning points.
    /// </para>
    /// </remarks>
    [PaperDefault(1, Source = "statsmodels 0.15.0, tsa.seasonal.STL: trend_deg=1")]
    public int TrendDegree { get; set; } = 1;

    /// <summary>
    /// Gets or sets the step size for the seasonal LOESS smoothing.
    /// </summary>
    /// <value>A positive integer, defaulting to 1.</value>
    /// <remarks>
    /// <para>
    /// This property specifies the step size or "jump" used in the LOESS smoothing for the seasonal component. 
    /// It determines how many points to skip when computing the local regressions. A value of 1 (the default) 
    /// means that every point is used, providing the most detailed smoothing. A value greater than 1 means that 
    /// only every n-th point is used, which can significantly reduce computation time for large datasets at the 
    /// cost of some precision. For example, a value of 2 would use every other point, and a value of 3 would use 
    /// every third point. The appropriate value depends on the size of the dataset and the required precision of 
    /// the decomposition.
    /// </para>
    /// <para><b>For Beginners:</b> This setting controls how many data points are used when smoothing the seasonal component.
    /// 
    /// During seasonal smoothing:
    /// - The algorithm computes local models at various points
    /// - This setting determines whether it uses every point or skips some
    /// 
    /// The default value of 1 means:
    /// - The algorithm computes a local model at every data point
    /// - This provides the most detailed seasonal component
    /// 
    /// Higher values like 2 or 3 mean:
    /// - The algorithm skips points (every 2nd or 3rd point)
    /// - This makes computation faster but less precise
    /// 
    /// When to adjust this value:
    /// - Increase it (to 2 or higher) for very large datasets to speed up computation
    /// - Keep at 1 (default) for most applications where precision is important
    /// 
    /// For example, with a 10-year daily dataset (3,650 points), setting this to 2 or 3
    /// might significantly speed up computation with minimal loss in quality.
    /// </para>
    /// </remarks>
    [PaperDefault(1, Source = "statsmodels 0.15.0, tsa.seasonal.STL: seasonal_jump=1")]
    public int SeasonalJump { get; set; } = 1;

    /// <summary>
    /// Gets or sets the step size for the trend LOESS smoothing.
    /// </summary>
    /// <value>A positive integer, defaulting to 1.</value>
    /// <remarks>
    /// <para>
    /// This property specifies the step size or "jump" used in the LOESS smoothing for the trend component. 
    /// It determines how many points to skip when computing the local regressions. A value of 1 (the default) 
    /// means that every point is used, providing the most detailed smoothing. A value greater than 1 means that 
    /// only every n-th point is used, which can significantly reduce computation time for large datasets at the 
    /// cost of some precision. For example, a value of 2 would use every other point, and a value of 3 would use 
    /// every third point. The appropriate value depends on the size of the dataset and the required precision of 
    /// the decomposition.
    /// </para>
    /// <para><b>For Beginners:</b> This setting controls how many data points are used when smoothing the trend component.
    /// 
    /// During trend smoothing:
    /// - The algorithm computes local models at various points
    /// - This setting determines whether it uses every point or skips some
    /// 
    /// The default value of 1 means:
    /// - The algorithm computes a local model at every data point
    /// - This provides the most detailed trend component
    /// 
    /// Higher values like 2 or 3 mean:
    /// - The algorithm skips points (every 2nd or 3rd point)
    /// - This makes computation faster but less precise
    /// 
    /// When to adjust this value:
    /// - Increase it (to 2 or higher) for very large datasets to speed up computation
    /// - Keep at 1 (default) for most applications where precision is important
    /// 
    /// For example, with a 10-year daily dataset (3,650 points), setting this to 2 or 3
    /// might significantly speed up computation with minimal loss in quality.
    /// </para>
    /// </remarks>
    [PaperDefault(1, Source = "statsmodels 0.15.0, tsa.seasonal.STL: trend_jump=1")]
    public int TrendJump { get; set; } = 1;

    /// <summary>
    /// Gets or sets how often the seasonal and trend components are refined in turn before the residuals are looked at.
    /// </summary>
    /// <value>The number of passes. The default, null, is statsmodels' choice: 2 for the Robust algorithm and 5 for the Standard one.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> More passes settle the split between season and trend further, at the cost of time.
    /// The default is enough for nearly every series.</para>
    /// </remarks>
    public int? InnerLoopPasses { get; set; }

    /// <summary>
    /// Gets or sets how many robust passes are made after the first one.
    /// </summary>
    /// <value>The number of passes. The default, null, is statsmodels' choice: 15 for the Robust algorithm and none for the Standard one.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each pass gives points with large residuals less weight in the next one, so that a
    /// few odd values do not bend the trend or the season.</para>
    /// </remarks>
    public int? RobustIterations { get; set; }

    /// <summary>
    /// Gets or sets the smallest robustness weight that still counts; a point with a lower one gets the weight zero.
    /// </summary>
    /// <value>A weight between 0 and 1. The default, 0, keeps every weight, as statsmodels does.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A point that is far off gets a small weight in a robust pass. Raise this to leave such
    /// points out altogether.</para>
    /// </remarks>
    public double RobustWeightThreshold { get; set; }

    /// <summary>
    /// Gets or sets how many seasons the smoothing of the seasonal component spans.
    /// </summary>
    /// <value>The number of seasons, 7 by default as in statsmodels. An even number is raised by one, and the smallest is 3.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The values of one phase, such as all the Januaries, are smoothed over this many years. A
    /// small window lets the seasonal pattern change quickly; a large one keeps it nearly fixed.</para>
    /// </remarks>
    [PaperDefault(7, Source = "statsmodels 0.15.0, tsa.seasonal.STL: seasonal=7")]
    public int SeasonalLoessWindow { get; set; } = 7;

    /// <summary>
    /// Gets or sets the window of the low-pass filter that keeps the trend out of the seasonal component.
    /// </summary>
    /// <value>The number of points. The default, null, is statsmodels' choice: the smallest odd number above the seasonal period.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The default is right for nearly every series.</para>
    /// </remarks>
    public int? LowPassFilterWindowSize { get; set; }

    /// <summary>
    /// Gets or sets how many points the smoothing of the trend spans.
    /// </summary>
    /// <value>The number of points. The default, null, is statsmodels' choice: about 1.5 seasonal periods, a little more for a small seasonal window.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A larger window gives a smoother trend; a smaller one follows the data more closely.</para>
    /// </remarks>
    public int? TrendLoessWindow { get; set; }

    /// <summary>
    /// Gets or sets the degree of the local fits in the low-pass filter: 0 for a constant, 1 for a line.
    /// </summary>
    /// <value>0 or 1, 1 by default as in statsmodels.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The low-pass filter keeps the trend out of the seasonal component. The default is right for
    /// nearly every series.</para>
    /// </remarks>
    [PaperDefault(1, Source = "statsmodels 0.15.0, tsa.seasonal.STL: low_pass_deg=1")]
    public int LowPassDegree { get; set; } = 1;

    /// <summary>
    /// Gets or sets the step size of the low-pass filter's smoothing.
    /// </summary>
    /// <value>A positive integer, 1 by default as in statsmodels.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With 5, only every fifth point is smoothed and the points between are interpolated. Raise the
    /// three jumps to about a tenth of their windows to decompose long series much faster.</para>
    /// </remarks>
    [PaperDefault(1, Source = "statsmodels 0.15.0, tsa.seasonal.STL: low_pass_jump=1")]
    public int LowPassJump { get; set; } = 1;

    /// <summary>
    /// Gets or sets whether the fit is robust against outliers.
    /// </summary>
    /// <value>Standard by default, as in statsmodels (robust=False).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Choose Robust when the series has a few odd values that must not bend the trend or the season.
    /// It takes longer. To make either choice faster on long series, raise the jumps.</para>
    /// </remarks>
    public STLAlgorithmType AlgorithmType { get; set; } = STLAlgorithmType.Standard;

    /// <summary>
    /// Gets or sets the date of each observation, in increasing order, for the calendar adjustments.
    /// </summary>
    /// <value>The dates; empty by default. Dates after the last observation are used for the forecasts.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Only the calendar adjustments read this. When it holds just the dates of the
    /// observations, the forecasts carry on in the same rhythm: evenly spaced, monthly, or working days. For any other rhythm
    /// add the future dates too. Use <see cref="StartDate"/> instead for evenly spaced data.</para>
    /// </remarks>
    public DateTime[] Dates { get; set; } = Array.Empty<DateTime>();

    /// <summary>
    /// Gets or sets the date of the first observation, for the calendar adjustments when <see cref="Dates"/> is empty.
    /// </summary>
    /// <value>The date, or null (the default).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Together with <see cref="Interval"/> this gives every observation its date.</para>
    /// </remarks>
    public DateTime? StartDate { get; set; }

    /// <summary>
    /// Gets or sets the time between two observations, for the calendar adjustments.
    /// </summary>
    /// <value>The interval. The default, null, is one day after <see cref="StartDate"/>, or the rhythm of <see cref="Dates"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use <see cref="Dates"/> for monthly data: months differ in length.</para>
    /// </remarks>
    public TimeSpan? Interval { get; set; }

    /// <summary>
    /// Gets or sets whether the series is divided by a factor for its day of the week before it is decomposed.
    /// </summary>
    /// <value>False by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> If Saturdays sell 30% more, their values are divided by 1.3 before the split into trend and
    /// season, and forecasts for Saturdays are multiplied by 1.3. The components then describe the adjusted series. Needs
    /// <see cref="Dates"/> or <see cref="StartDate"/>.</para>
    /// </remarks>
    public bool AdjustForDayOfWeek { get; set; }

    /// <summary>
    /// Gets or sets whether the series is divided by a factor for its month before it is decomposed.
    /// </summary>
    /// <value>False by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The same as <see cref="AdjustForDayOfWeek"/>, for months: useful for daily data with a weekly
    /// seasonal period.</para>
    /// </remarks>
    public bool AdjustForMonthOfYear { get; set; }

    /// <summary>
    /// Gets or sets whether the values on the dates in <see cref="Holidays"/> are divided by their factors before the series is decomposed.
    /// </summary>
    /// <value>False by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A shop that sells double on a holiday has the factor 2 for that date. Add future holidays
    /// too, and their forecasts are multiplied by the factor.</para>
    /// </remarks>
    public bool AdjustForHolidays { get; set; }

    /// <summary>
    /// Gets or sets the factors for the days of the week, from Sunday to Saturday.
    /// </summary>
    /// <value>Seven positive numbers. The default, null, estimates them from the series, which must be positive.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> 1.2 means 20% more than usual, 1 changes nothing. The factors in use are listed in the model's
    /// metadata.</para>
    /// </remarks>
    public Vector<T>? DayOfWeekFactors { get; set; }

    /// <summary>
    /// Gets or sets the factors for the months, from January to December.
    /// </summary>
    /// <value>Twelve positive numbers. The default, null, estimates them from the series, which must be positive.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> 1.2 means 20% more than usual, 1 changes nothing. The factors in use are listed in the model's
    /// metadata.</para>
    /// </remarks>
    public Vector<T>? MonthOfYearFactors { get; set; }

    /// <summary>
    /// Gets or sets the dictionary of holiday dates and their effects.
    /// </summary>
    /// <value>A dictionary mapping DateTime values to their effects, defaulting to an empty dictionary.</value>
    /// <remarks>
    /// <para>
    /// This property specifies the holidays or special events and their effects on the time series when AdjustForHolidays 
    /// is set to true. The dictionary keys are the dates of the holidays, and the values represent the multiplicative or 
    /// additive effect of each holiday on the time series values. If not explicitly set, these effects might be estimated 
    /// from the data when AdjustForHolidays is true, though this would typically require the algorithm to know which 
    /// dates are holidays. The default is an empty dictionary, indicating that no pre-specified holidays are provided. 
    /// This property is particularly useful for accounting for the effects of irregular events that don't follow a 
    /// regular calendar pattern, such as Easter, Thanksgiving, or other moving holidays.
    /// </para>
    /// <para><b>For Beginners:</b> This setting allows you to specify how holidays and special events affect your data.
    /// 
    /// The holidays dictionary:
    /// - Maps specific dates to their effects on your data
    /// - Allows you to account for irregular events like holidays
    /// - Can handle both fixed holidays (like Christmas) and moving holidays (like Easter)
    /// 
    /// The default empty dictionary means:
    /// - No pre-specified holiday effects are provided
    /// - If AdjustForHolidays is true, the algorithm will need to identify holidays
    /// 
    /// When to set this value:
    /// - When you have prior knowledge about holiday effects
    /// - When you want to specify these effects manually
    /// - Must be used with AdjustForHolidays set to true
    /// 
    /// For example, you might create entries for:
    /// - Christmas (December 25): 2.0 (double the normal value)
    /// - Black Friday (day after Thanksgiving): 3.0 (triple the normal value)
    /// - July 4th: 0.5 (half the normal value)
    /// 
    /// This is particularly useful for retail, travel, or other data heavily influenced by holidays.
    /// </para>
    /// </remarks>
    public Dictionary<DateTime, T> Holidays { get; set; } = new Dictionary<DateTime, T>();

    /// <summary>
    /// Gets or sets how outliers are found and left out of the decomposition.
    /// </summary>
    /// <value>The method. The default, null, keeps every value, as statsmodels does.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The series is first decomposed robustly. Values whose residual there is far from the others are
    /// replaced by the trend and season at that time, and the result is decomposed again. The outliers then show in the residuals.</para>
    /// </remarks>
    public OutlierDetectionMethod? OutlierDetectionMethod { get; set; }

    /// <summary>
    /// Gets or sets how many standard deviations a residual may lie from the mean residual before the value is an outlier.
    /// </summary>
    /// <value>A positive number, 3 by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Lower it to find more outliers. The ZScore and Combined methods use it.</para>
    /// </remarks>
    public double ZScoreThreshold { get; set; } = 3.0;

    /// <summary>
    /// Gets or sets how many interquartile ranges a residual may lie outside the quartiles before the value is an outlier.
    /// </summary>
    /// <value>A positive number, 1.5 by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Lower it to find more outliers. The IQR and Combined methods use it.</para>
    /// </remarks>
    public double IQRMultiplier { get; set; } = 1.5;
}

using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings for <see cref="AiDotNet.DecompositionMethods.TimeSeriesDecomposition.X11Decomposition{T}"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Usually only <see cref="SeasonalPeriod"/> needs a value: 12 for monthly data, 4 for quarterly
/// data.</para>
/// </remarks>
public class X11DecompositionOptions<T> : ModelOptions
{
    /// <summary>Initializes the settings with the defaults of X-13ARIMA-SEATS, for monthly data.</summary>
    public X11DecompositionOptions()
    {
    }

    /// <summary>Initializes the settings as a copy of <paramref name="other"/>.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public X11DecompositionOptions(X11DecompositionOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        SeasonalPeriod = other.SeasonalPeriod;
        FirstSeason = other.FirstSeason;
        AlgorithmType = other.AlgorithmType;
        TrendWindow = other.TrendWindow;
        SeasonalFilter = other.SeasonalFilter;
        LowerSigma = other.LowerSigma;
        UpperSigma = other.UpperSigma;
        CarryOverTrendEndRatio = other.CarryOverTrendEndRatio;
        LogAdditiveBiasCorrection = other.LogAdditiveBiasCorrection;
    }

    /// <summary>
    /// Gets or sets how many observations make up one seasonal cycle.
    /// </summary>
    /// <value>At least 2; 12 by default, for monthly data. The series must cover at least three cycles.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> 12 for monthly data, 4 for quarterly data, 7 for daily data with a weekly pattern.</para>
    /// </remarks>
    [PaperDefault(12, Source = "X-13ARIMA-SEATS 1.1 build 62, series: period=12")]
    public int SeasonalPeriod { get; set; } = 12;

    /// <summary>
    /// Gets or sets the place of the first observation in its seasonal cycle.
    /// </summary>
    /// <value>From 1 to <see cref="SeasonalPeriod"/>; 1 by default, which means that the series starts in the first season of its
    /// year. 3 is a monthly series that starts in March.</value>
    /// <remarks>
    /// <para>It matters only for extreme values: their limits are computed from whole calendar years, so the results change a little
    /// when the years are counted from another month. X-13ARIMA-SEATS takes it from the start date of the series.</para>
    /// <para><b>For Beginners:</b> Set it when your monthly data doesn't start in January, or your quarterly data not in the first
    /// quarter, and you want the same numbers as the program.</para>
    /// </remarks>
    public int FirstSeason { get; set; } = 1;

    /// <summary>
    /// Gets or sets how the components make up the series.
    /// </summary>
    /// <value>MultiplicativeAdjustment by default, which needs positive values.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Keep the default when the seasonal swings grow with the series. Choose AdditiveAdjustment when
    /// they don't, or when values are 0 or negative.</para>
    /// </remarks>
    [PaperDefault(X11AlgorithmType.MultiplicativeAdjustment, Source = "X-13ARIMA-SEATS 1.1 build 62, x11: mode=mult")]
    public X11AlgorithmType AlgorithmType { get; set; } = X11AlgorithmType.MultiplicativeAdjustment;

    /// <summary>
    /// Gets or sets the length of the trend filter.
    /// </summary>
    /// <value>An odd number from 3 to 101. The default, null, chooses 9, 13 or 23 for monthly data and 5 or 7 for quarterly data,
    /// from how noisy the series is.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A larger number gives a smoother trend that shows turning points less sharply.</para>
    /// </remarks>
    public int? TrendWindow { get; set; }

    /// <summary>
    /// Gets or sets the filter that smooths the season from year to year.
    /// </summary>
    /// <value>Auto by default. Any other filter is used in every pass.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Choose a longer filter, such as S3x9, when the seasonal pattern hardly changes over the
    /// years.</para>
    /// </remarks>
    public X11SeasonalFilter SeasonalFilter { get; set; } = X11SeasonalFilter.Auto;

    /// <summary>
    /// Gets or sets from which distance on a value of the irregular component counts less.
    /// </summary>
    /// <value>In standard deviations; 1.5 by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Values closer than this are normal noise. Raise it when too many values are treated as
    /// unusual.</para>
    /// </remarks>
    [PaperDefault(1.5, Source = "X-13ARIMA-SEATS 1.1 build 62, x11: sigmalim=(1.5 2.5)")]
    public double LowerSigma { get; set; } = 1.5;

    /// <summary>
    /// Gets or sets from which distance on a value of the irregular component doesn't count at all.
    /// </summary>
    /// <value>In standard deviations, more than <see cref="LowerSigma"/>; 2.5 by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A strike or a storm makes one month unusual. Such a value doesn't change the seasonal pattern or
    /// the trend. It stays visible in the irregular component.</para>
    /// </remarks>
    [PaperDefault(2.5, Source = "X-13ARIMA-SEATS 1.1 build 62, x11: sigmalim=(1.5 2.5)")]
    public double UpperSigma { get; set; } = 2.5;

    /// <summary>
    /// Gets or sets whether a 13-term trend filter uses the end weights of the trend filter chosen before it.
    /// </summary>
    /// <value>True by default, as X-13ARIMA-SEATS does. False uses the weights its manual gives for 13 terms.</value>
    /// <remarks>
    /// <para>The three passes can choose trend filters of different lengths. When a 13-term filter follows one of 9 or 23 terms, the
    /// program keeps the noise ratio of that filter for the first and last 6 trend values. It has no effect with a fixed
    /// <see cref="TrendWindow"/>, or with 6 or fewer observations in a cycle.</para>
    /// <para><b>For Beginners:</b> Keep the default to get the same numbers as the program. It changes at most the first and last
    /// six months of the trend, and slightly the results computed from them.</para>
    /// </remarks>
    public bool CarryOverTrendEndRatio { get; set; } = true;

    /// <summary>
    /// Gets or sets whether the trend of a log-additive adjustment is corrected for the averages of logarithms.
    /// </summary>
    /// <value>True by default, as X-13ARIMA-SEATS does. Only LogAdditiveAdjustment uses it.</value>
    /// <remarks>
    /// <para>An average of logarithms gives a trend that lies a little too low. The program multiplies the trend by a factor
    /// computed from the irregular component and from the smoothed seasonal factors. That factor still moves with the season: for
    /// the monthly airline passengers of 1949 to 1960 it goes from 0.95 to 1.07, so the corrected trend has a yearly pattern.
    /// False leaves the trend as it is. The seasonal component and the seasonally adjusted series are the same either way.</para>
    /// <para><b>For Beginners:</b> Keep the default to get the same numbers as the program. Choose false for a smooth
    /// trend.</para>
    /// </remarks>
    public bool LogAdditiveBiasCorrection { get; set; } = true;

    /// <summary>Checks the settings.</summary>
    /// <exception cref="ArgumentException">A setting is out of range.</exception>
    public virtual void Validate()
    {
        if (SeasonalPeriod < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(SeasonalPeriod), SeasonalPeriod, "A seasonal cycle needs at least 2 observations.");
        }

        if (FirstSeason < 1 || FirstSeason > SeasonalPeriod)
        {
            throw new ArgumentOutOfRangeException(nameof(FirstSeason), FirstSeason, "The place of the first observation must be between 1 and SeasonalPeriod.");
        }

        if (AlgorithmType is < X11AlgorithmType.AdditiveAdjustment or > X11AlgorithmType.Auto)
        {
            throw new ArgumentOutOfRangeException(nameof(AlgorithmType), AlgorithmType, "This is not an X-11 algorithm.");
        }

        if (SeasonalFilter is < X11SeasonalFilter.Auto or > X11SeasonalFilter.Stable)
        {
            throw new ArgumentOutOfRangeException(nameof(SeasonalFilter), SeasonalFilter, "This is not a seasonal filter.");
        }

        if (TrendWindow is { } window && (window < 3 || window > 101 || window % 2 == 0))
        {
            throw new ArgumentOutOfRangeException(nameof(TrendWindow), window, "The length of the trend filter must be an odd number from 3 to 101.");
        }

        if (!(LowerSigma > 0.0))
        {
            throw new ArgumentOutOfRangeException(nameof(LowerSigma), LowerSigma, "The lower limit must be positive.");
        }

        if (!(UpperSigma > LowerSigma) || double.IsInfinity(UpperSigma))
        {
            throw new ArgumentOutOfRangeException(nameof(UpperSigma), UpperSigma, "The upper limit must be a number above the lower limit.");
        }
    }
}

using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings for <see cref="AiDotNet.DecompositionMethods.TimeSeriesDecomposition.MultiplicativeDecomposition{T}"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Usually only <see cref="SeasonalPeriod"/> needs a value: how many observations make up one
/// cycle, such as 12 for monthly data with a yearly pattern or 7 for daily data with a weekly one.</para>
/// </remarks>
public class MultiplicativeDecompositionOptions<T> : ModelOptions
{
    /// <summary>Initializes the settings with statsmodels' defaults, for monthly data.</summary>
    public MultiplicativeDecompositionOptions()
    {
    }

    /// <summary>Initializes the settings as a copy of <paramref name="other"/>.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public MultiplicativeDecompositionOptions(MultiplicativeDecompositionOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        SeasonalPeriod = other.SeasonalPeriod;
        Algorithm = other.Algorithm;
        Filter = other.Filter?.Clone();
        TwoSided = other.TwoSided;
        ExtrapolateTrend = other.ExtrapolateTrend;
    }

    /// <summary>
    /// Gets or sets how many observations make up one seasonal cycle.
    /// </summary>
    /// <value>At least 2; 12 by default, for monthly data. The series must cover at least two cycles.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> 12 for monthly data, 4 for quarterly data, 7 for daily data with a weekly pattern.</para>
    /// </remarks>
    public int SeasonalPeriod { get; set; } = 12;

    /// <summary>
    /// Gets or sets how the components are computed.
    /// </summary>
    /// <value>MovingAverage by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> MovingAverage is the classical method. LogTransformedSTL follows a seasonal pattern that changes over the years.
    /// MultiplicativeExponentialSmoothing uses only earlier observations and gives the recent ones more weight.</para>
    /// </remarks>
    public MultiplicativeAlgorithmType Algorithm { get; set; } = MultiplicativeAlgorithmType.MovingAverage;

    /// <summary>
    /// Gets or sets the weights of the moving average that gives the trend.
    /// </summary>
    /// <value>The weights, the newest observation first. The default, null, averages one full seasonal period.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The default removes the seasonal pattern from the trend exactly. Other weights should add up
    /// to 1. Only the MovingAverage algorithm uses them.</para>
    /// <para>The trend and seasonal factors are divisors. A filter that produces a zero, negative or
    /// infinite trend, or prevents normalization of the seasonal factors, raises an <see cref="ArgumentException"/>.</para>
    /// </remarks>
    public Vector<T>? Filter { get; set; }

    /// <summary>
    /// Gets or sets whether the moving average looks at observations on both sides.
    /// </summary>
    /// <value>True by default. False uses only the current and earlier observations.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Choose false when a value must not depend on what came later, for example to test a forecast.
    /// The trend then lags behind the series. Only the MovingAverage algorithm uses it.</para>
    /// </remarks>
    [PaperDefault(true, Source = "statsmodels 0.15.0, tsa.seasonal.seasonal_decompose: two_sided=True")]
    public bool TwoSided { get; set; } = true;

    /// <summary>
    /// Gets or sets how the ends of the trend are filled, where the moving average reaches past the series.
    /// </summary>
    /// <value>0, the default, leaves the trend and the residual at the ends NaN (not a number). A positive number k continues
    /// the trend along a straight line fitted to the k + 1 nearest trend values.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With monthly data the first and last six months have no trend, because the average needs half
    /// a year on both sides. Set this to the seasonal period minus 1 to get values there. Only the MovingAverage algorithm uses
    /// it; the others have values everywhere.</para>
    /// <para>In a steeply falling or rising series the straight line can reach zero or below. This raises an
    /// <see cref="ArgumentException"/> that names the position, while statsmodels returns seasonal factors computed from the
    /// negative trend.</para>
    /// </remarks>
    [PaperDefault(0, Source = "statsmodels 0.15.0, tsa.seasonal.seasonal_decompose: extrapolate_trend=0")]
    public int ExtrapolateTrend { get; set; }

    /// <summary>Checks the settings.</summary>
    /// <exception cref="ArgumentException">A setting is out of range, or has no effect with the chosen algorithm.</exception>
    public virtual void Validate()
    {
        if (SeasonalPeriod < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(SeasonalPeriod), SeasonalPeriod, "A seasonal cycle needs at least 2 observations.");
        }

        if (ExtrapolateTrend < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(ExtrapolateTrend), ExtrapolateTrend, "The number of trend values must not be negative.");
        }

        if (Filter is { Length: 0 })
        {
            throw new ArgumentException("The filter has no weights. Use null for the average over one seasonal period.", nameof(Filter));
        }

        if (Algorithm != MultiplicativeAlgorithmType.MovingAverage && (Filter is not null || !TwoSided || ExtrapolateTrend != 0))
        {
            throw new ArgumentException($"Filter, TwoSided and ExtrapolateTrend only apply to the MovingAverage algorithm, not to {Algorithm}.");
        }
    }
}

using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings for <see cref="AiDotNet.DecompositionMethods.TimeSeriesDecomposition.SEATSDecomposition{T}"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The defaults suit monthly data. For sales and most economic data set <see cref="Transformation"/> to
/// Log. For other periods set <see cref="SarimaOptions"/>.</para>
/// </remarks>
public class SEATSDecompositionOptions<T> : ModelOptions
{
    /// <summary>Initializes the settings with their defaults, for monthly data.</summary>
    public SEATSDecompositionOptions()
    {
    }

    /// <summary>Initializes the settings as a copy of <paramref name="other"/>.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public SEATSDecompositionOptions(SEATSDecompositionOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        SarimaOptions = other.SarimaOptions is null ? null : new SARIMAOptions<T>(other.SarimaOptions);
        Transformation = other.Transformation;
        ForecastHorizon = other.ForecastHorizon;
        RootLimit = other.RootLimit;
        SeasonalFrequencyTolerance = other.SeasonalFrequencyTolerance;
    }

    /// <summary>
    /// Gets or sets the ARIMA model of the series.
    /// </summary>
    /// <value>The default, null, is the airline model (0,1,1)(0,1,1) with 12 observations in a year. For another period set the
    /// options with that <see cref="TimeSeriesRegressionOptions{T}.SeasonalPeriod"/>; a period below 2 is a series without a
    /// season.</value>
    /// <remarks>
    /// <para>The orders, the seasonal period, <c>MaxIterations</c> and <c>Tolerance</c> are used. The model is fitted without a
    /// constant and needs at least one difference. Not every model can be split into components; see the class.</para>
    /// <para><b>For Beginners:</b> The airline model fits many monthly and quarterly series. For quarterly data use
    /// P = 0, D = 1, Q = 1, SeasonalP = 0, SeasonalD = 1, SeasonalQ = 1 and SeasonalPeriod = 4.</para>
    /// </remarks>
    public SARIMAOptions<T>? SarimaOptions { get; set; }

    /// <summary>
    /// Gets or sets whether the components are computed from the logarithms of the series.
    /// </summary>
    /// <value>None by default, as in X-13ARIMA-SEATS.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With Log the season is a percentage of the level, which is right for most sales and economic
    /// data.</para>
    /// </remarks>
    [PaperDefault(SEATSTransformation.None, Source = "X-13ARIMA-SEATS 1.1 build 62, transform: function=none")]
    public SEATSTransformation Transformation { get; set; } = SEATSTransformation.None;

    /// <summary>
    /// Gets or sets how many future values of each component are computed.
    /// </summary>
    /// <value>0 by default. Read them with
    /// <see cref="AiDotNet.DecompositionMethods.TimeSeriesDecomposition.SEATSDecomposition{T}.GetForecast"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> 12 gives the trend and the season of the next year for monthly data.</para>
    /// </remarks>
    public int ForecastHorizon { get; set; }

    /// <summary>
    /// Gets or sets how large an autoregressive root must be to belong to the trend or the season.
    /// </summary>
    /// <value>Above 0 and at most 1; 0.5 by default. Smaller roots make a transitory component.</value>
    /// <remarks>
    /// <para>This is <c>rmod</c> of X-13ARIMA-SEATS. Its manual gives 0.80 as the default, but build 62 of version 1.1 behaves as
    /// with 0.5: with an autoregressive coefficient of 0.6 it returns no transitory component, and its trend is the one that
    /// includes this root.</para>
    /// <para><b>For Beginners:</b> A root of 0.9 means that a push fades slowly, by a tenth each month, which looks like a trend.
    /// One of 0.3 is gone after a few months. It matters only for models with autoregressive terms.</para>
    /// </remarks>
    [PaperDefault(0.5, Source = "X-13ARIMA-SEATS 1.1 build 62, seats: behaviour without rmod")]
    public double RootLimit { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets how far the frequency of an autoregressive root may lie from a seasonal one to belong to the season.
    /// </summary>
    /// <value>In degrees, from 0 to 180; 2 by default. One year of monthly data is a frequency of 30 degrees.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> An estimated yearly wave rarely has exactly 12 months. This allows for it.</para>
    /// </remarks>
    [PaperDefault(2.0, Source = "X-13ARIMA-SEATS 1.1 build 62, seats: epsphi=2")]
    public double SeasonalFrequencyTolerance { get; set; } = 2.0;

    /// <summary>Checks the settings.</summary>
    /// <exception cref="ArgumentException">A setting is out of range.</exception>
    public virtual void Validate()
    {
        if (Transformation is < SEATSTransformation.None or > SEATSTransformation.Auto)
        {
            throw new ArgumentOutOfRangeException(nameof(Transformation), Transformation, "This is not a transformation.");
        }

        if (ForecastHorizon < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(ForecastHorizon), ForecastHorizon, "The number of future values must not be negative.");
        }

        if (!(RootLimit > 0.0 && RootLimit <= 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(RootLimit), RootLimit, "The limit must be above 0 and at most 1.");
        }

        if (!(SeasonalFrequencyTolerance >= 0.0 && SeasonalFrequencyTolerance <= 180.0))
        {
            throw new ArgumentOutOfRangeException(nameof(SeasonalFrequencyTolerance), SeasonalFrequencyTolerance, "The tolerance must be from 0 to 180 degrees.");
        }

        if (SarimaOptions is { } model && (model.P < 0 || model.Q < 0 || model.SeasonalP < 0 || model.SeasonalQ < 0 || model.SeasonalPeriod < 0
            || model.MaxIterations < 1 || !(model.Tolerance >= 0.0)))
        {
            throw new ArgumentException("The ARIMA model needs orders and a period of at least 0, at least one iteration and a tolerance of at least 0.", nameof(SarimaOptions));
        }
    }
}

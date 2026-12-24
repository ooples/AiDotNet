using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings for <see cref="AiDotNet.DecompositionMethods.TimeSeriesDecomposition.SSADecomposition{T}"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The defaults work for a first look: the method finds the patterns and sorts them into trend,
/// seasonal and the rest by itself. To decide yourself, look at the singular values and set <see cref="TrendComponents"/> and
/// <see cref="SeasonalComponents"/>.</para>
/// <para>Reference: N. Golyandina, V. Nekrutkin and A. Zhigljavsky (2001), "Analysis of Time Series Structure: SSA and Related
/// Techniques", Chapman and Hall/CRC.</para>
/// <para><b>Key architecture details and typical model sizes:</b> there are no trained weights. The series is cut into
/// overlapping windows of <see cref="WindowSize"/> observations, and the singular value decomposition of the matrix of all
/// windows gives the components. A window of L observations has at most L of them.</para>
/// <para>Where the defaults come from: all of them are this library's choice, not values from the book. Half the length is the
/// longest window that is useful, 50 components bound the work for long series, and Basic is the variant without assumptions
/// about the series.</para>
/// </remarks>
public class SSADecompositionOptions<T> : ModelOptions
{
    /// <summary>Initializes the settings with their defaults.</summary>
    public SSADecompositionOptions()
    {
    }

    /// <summary>Initializes the settings as a copy of <paramref name="other"/>.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public SSADecompositionOptions(SSADecompositionOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        WindowSize = other.WindowSize;
        NumberOfComponents = other.NumberOfComponents;
        Algorithm = other.Algorithm;
        TrendComponents = (int[]?)other.TrendComponents?.Clone();
        SeasonalComponents = (int[]?)other.SeasonalComponents?.Clone();
    }

    /// <summary>
    /// Gets or sets how many successive observations the method looks at together.
    /// </summary>
    /// <value>Between 2 and the length of the series less 1. The default, null, is half the length.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A pattern that repeats less often than once per window cannot be told from the trend. For
    /// seasonal data choose a multiple of the season, for example 24 or 36 for monthly data.</para>
    /// </remarks>
    public int? WindowSize { get; set; }

    /// <summary>
    /// Gets or sets how many components, the strongest first, are kept apart.
    /// </summary>
    /// <value>The default, null, keeps 50, or all of them when there are fewer. What the others hold goes into the residual.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A straight line needs two components and a seasonal wave needs two for each frequency in it,
    /// so most series need fewer than 20.</para>
    /// </remarks>
    public int? NumberOfComponents { get; set; }

    /// <summary>
    /// Gets or sets the variant of the method.
    /// </summary>
    /// <value>Basic by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Basic suits most series. Toeplitz is for a series without a trend, whose behaviour does not
    /// change over time. Sequential removes the trend first and looks for the season in what is left, which helps when the
    /// trend is complicated.</para>
    /// </remarks>
    public SSAAlgorithmType Algorithm { get; set; } = SSAAlgorithmType.Basic;

    /// <summary>
    /// Gets or sets which components make up the trend.
    /// </summary>
    /// <value>Their indexes, 0 for the strongest. The default, null, takes the components that vary more slowly than once per
    /// window and stand out from noise. An empty array gives a trend of zeros.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Look at <c>Reconstruct(0)</c>, <c>Reconstruct(1)</c> and so on, and list the ones that move
    /// slowly.</para>
    /// </remarks>
    public int[]? TrendComponents { get; set; }

    /// <summary>
    /// Gets or sets which components make up the seasonal part.
    /// </summary>
    /// <value>Their indexes, 0 for the strongest. The default, null, takes every other component that stands out from noise. An
    /// empty array gives a seasonal part of zeros.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A seasonal wave comes as two components of nearly the same strength; list both. With the
    /// Sequential algorithm these are the components of the series without its trend.</para>
    /// </remarks>
    public int[]? SeasonalComponents { get; set; }

    /// <summary>Checks the settings that do not depend on the series.</summary>
    /// <exception cref="ArgumentException">A setting is out of range, or the two lists contradict each other.</exception>
    public virtual void Validate()
    {
        if (!Enum.IsDefined(typeof(SSAAlgorithmType), Algorithm))
            throw new ArgumentOutOfRangeException(nameof(Algorithm), Algorithm, "Unknown SSA algorithm.");

        if (WindowSize < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(WindowSize), WindowSize, "The window needs at least 2 observations.");
        }

        if (NumberOfComponents < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(NumberOfComponents), NumberOfComponents, "At least 1 component is needed.");
        }

        foreach (int[]? list in new[] { TrendComponents, SeasonalComponents })
        {
            if (list is not null && (list.Any(index => index < 0) || list.Distinct().Count() != list.Length))
            {
                throw new ArgumentException("TrendComponents and SeasonalComponents must not hold a negative index, or an index twice.");
            }
        }

        // In the sequential variant the two lists number the components of different series.
        if (Algorithm != SSAAlgorithmType.Sequential && TrendComponents is not null && SeasonalComponents is not null
            && TrendComponents.Intersect(SeasonalComponents).Any())
        {
            throw new ArgumentException("A component cannot belong to both the trend and the seasonal part.");
        }
    }
}

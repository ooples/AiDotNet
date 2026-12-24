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
/// <para><b>Reference.</b> Golyandina, Nekrutkin and Zhigljavsky (2001),
/// <a href="https://doi.org/10.1201/9781420035841">Analysis of Time Series Structure</a>,
/// describe the embedding, decomposition, grouping and diagonal averaging steps of basic SSA.</para>
/// <para><b>Architecture and size.</b> For N observations and a window of length L, the trajectory matrix
/// contains L × K values with K = N − L + 1. Basic SSA decomposes this matrix into at most min(L, K)
/// components. Toeplitz SSA uses an L × L lag matrix and has L components. Sequential SSA repeats the
/// analysis on the detrended series. Each retained component stores a length-L pattern and a length-K
/// course. A smaller window reduces matrix storage when starting at half the series length. Keeping
/// fewer components reduces the stored factors after decomposition.</para>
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
    /// <value>From 2 to N − 1. With the default of null, AiDotNet uses half the series length rounded down,
    /// with a minimum of 2, to balance the dimensions of the trajectory matrix.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A pattern that repeats less often than once per window cannot be told from the trend. For
    /// seasonal data choose a multiple of the season, for example 24 or 36 for monthly data.</para>
    /// </remarks>
    public int? WindowSize { get; set; }

    /// <summary>
    /// Gets or sets how many components, the strongest first, are kept apart.
    /// </summary>
    /// <value>The default of null keeps up to 50 components. This implementation cap bounds the number of
    /// stored factors. The remaining components contribute to the residual.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A straight line needs two components and a seasonal wave needs two for each frequency in it,
    /// so most series need fewer than 20.</para>
    /// </remarks>
    public int? NumberOfComponents { get; set; }

    /// <summary>
    /// Gets or sets the variant of the method.
    /// </summary>
    /// <value>The default is Basic, the standard SSA method in the reference.</value>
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
    /// <para>Automatic trend selection is an AiDotNet heuristic for series without an explicit grouping.</para>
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
    /// <para>AiDotNet uses this default grouping to leave weak components in the residual.</para>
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

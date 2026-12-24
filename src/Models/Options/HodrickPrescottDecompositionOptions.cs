namespace AiDotNet.Models.Options;

/// <summary>
/// Settings for <see cref="AiDotNet.DecompositionMethods.TimeSeriesDecomposition.HodrickPrescottDecomposition{T}"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The one number that matters is <see cref="Lambda"/>. It depends on how often the series is
/// observed.</para>
/// </remarks>
public class HodrickPrescottDecompositionOptions<T> : ModelOptions
{
    /// <summary>Initializes the settings with their defaults.</summary>
    public HodrickPrescottDecompositionOptions()
    {
    }

    /// <summary>Initializes the settings as a copy of <paramref name="other"/>.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public HodrickPrescottDecompositionOptions(HodrickPrescottDecompositionOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        Lambda = other.Lambda;
        Algorithm = other.Algorithm;
    }

    /// <summary>
    /// Gets or sets how much a change of the trend's slope costs.
    /// </summary>
    /// <value>A positive number; 1600 by default, the usual value for quarterly data. Ravn and Uhlig (2002) recommend 6.25 for
    /// annual and 129600 for monthly data.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A larger value gives a smoother trend, up to a straight line. A smaller value lets the trend
    /// follow the series more closely.</para>
    /// </remarks>
    public double Lambda { get; set; } = 1600.0;

    /// <summary>
    /// Gets or sets which observations the trend at a point in time uses.
    /// </summary>
    /// <value>TwoSided by default: all of them.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Choose OneSided when the result goes into a forecast, so that it can't see the future.</para>
    /// </remarks>
    public HodrickPrescottAlgorithmType Algorithm { get; set; } = HodrickPrescottAlgorithmType.TwoSided;

    /// <summary>Checks the settings.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
    public virtual void Validate()
    {
        if (!(Lambda > 0.0) || double.IsInfinity(Lambda))
        {
            throw new ArgumentOutOfRangeException(nameof(Lambda), Lambda, "Lambda must be a positive number.");
        }

        if (Algorithm is not (HodrickPrescottAlgorithmType.TwoSided or HodrickPrescottAlgorithmType.OneSided))
        {
            throw new ArgumentOutOfRangeException(nameof(Algorithm), Algorithm, "Unknown algorithm.");
        }
    }
}

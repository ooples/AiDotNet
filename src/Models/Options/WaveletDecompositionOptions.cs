using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings for <see cref="AiDotNet.DecompositionMethods.TimeSeriesDecomposition.WaveletDecomposition{T}"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Each level looks at the series with half the sharpness of the one before. More levels give a
/// smoother trend.</para>
/// <para><b>Reference.</b> Mallat (1989) describes the
/// <a href="https://www.di.ens.fr/~mallat/papiers/MallatTheory89.pdf">multiresolution filter bank</a>.
/// The configuration defaults below are AiDotNet choices.</para>
/// <para><b>Architecture and size.</b> Each level filters the approximation into a smoother approximation
/// and a detail band. For an input of N values and F filter taps, DWT stores floor((N + F − 1) / 2)
/// values in each band at the first level and repeats on the shorter approximation. SWT and MODWT retain
/// the full length at every level. With J levels they store N × (J + 1) coefficients across the details
/// and final approximation. Longer filters require more operations per coefficient.</para>
/// </remarks>
public class WaveletDecompositionOptions<T> : ModelOptions
{
    /// <summary>Initializes the settings with their defaults.</summary>
    public WaveletDecompositionOptions()
    {
    }

    /// <summary>Initializes the settings as a copy of <paramref name="other"/>.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public WaveletDecompositionOptions(WaveletDecompositionOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        Wavelet = other.Wavelet;
        Levels = other.Levels;
        Algorithm = other.Algorithm;
        MinimumDecompositionLength = other.MinimumDecompositionLength;
    }

    /// <summary>
    /// Gets or sets the wavelet.
    /// </summary>
    /// <value>The default of null selects Haar for its short two-tap filters. Choose an invertible discrete wavelet such as Haar,
    /// Daubechies, Symlet, Coiflet, Fejer-Korovkin or biorthogonal ones.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Haar finds jumps. A Daubechies wavelet of order 8 gives a smoother trend.</para>
    /// </remarks>
    public IWaveletFunction<T>? Wavelet { get; set; }

    /// <summary>
    /// Gets or sets how many levels are split off.
    /// </summary>
    /// <value>At least 1. The default of 3 separates three scales of detail while keeping the number of bands small.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The trend then follows what lasts longer than about 2 to the power of this number
    /// observations: 8 for three levels.</para>
    /// </remarks>
    public int Levels { get; set; } = 3;

    /// <summary>
    /// Gets or sets the kind of transform.
    /// </summary>
    /// <value>DWT by default to keep the coefficient arrays compact through downsampling.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> DWT stores as few numbers as possible, but its parts change when the series is shifted by one
    /// observation. MODWT does not have that problem and suits most analyses of a time series.</para>
    /// </remarks>
    public WaveletAlgorithmType Algorithm { get; set; } = WaveletAlgorithmType.DWT;

    /// <summary>
    /// Gets or sets the length of the approximation at which the DWT stops, even if more levels are asked for.
    /// </summary>
    /// <value>At least 1. The default of 2 stops further splitting once at most a pair of values remains.
    /// The other transforms do not shorten the approximation and ignore this setting.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each level of the DWT halves the approximation. This keeps a short series from being halved
    /// until almost nothing is left.</para>
    /// </remarks>
    public int MinimumDecompositionLength { get; set; } = 2;

    /// <summary>Checks the settings that do not depend on the series.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
    public virtual void Validate()
    {
        if (!Enum.IsDefined(typeof(WaveletAlgorithmType), Algorithm))
            throw new ArgumentOutOfRangeException(nameof(Algorithm), Algorithm, "Unknown Wavelet algorithm.");

        if (Levels < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(Levels), Levels, "At least 1 level is needed.");
        }

        if (MinimumDecompositionLength < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(MinimumDecompositionLength), MinimumDecompositionLength, "The length must be positive.");
        }
    }
}

using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings for <see cref="AiDotNet.DecompositionMethods.TimeSeriesDecomposition.WaveletDecomposition{T}"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Each level looks at the series with half the sharpness of the one before. More levels give a
/// smoother trend.</para>
/// <para>Reference: S. G. Mallat (1989), "A theory for multiresolution signal decomposition: the wavelet representation", IEEE
/// Transactions on Pattern Analysis and Machine Intelligence 11(7), 674-693.</para>
/// <para><b>Key architecture details and typical model sizes:</b> there are no trained weights. Each level splits the
/// approximation into a smoother one and the details between the two, so <see cref="Levels"/> levels give that many details and
/// one approximation. Between 3 and 6 levels suit some hundred observations.</para>
/// <para>Where the defaults come from: all of them are this library's choice, not values from the paper. Haar is the shortest
/// wavelet and keeps jumps sharp, three levels suit short series, and a shortest approximation of 2 values stops the halving
/// before nothing is left.</para>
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
    /// <value>The default, null, is the Haar wavelet. It must be a discrete wavelet that can be inverted, such as Haar,
    /// Daubechies, Symlet, Coiflet, Fejer-Korovkin or biorthogonal ones.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Haar finds jumps. A Daubechies wavelet of order 8 gives a smoother trend.</para>
    /// </remarks>
    public IWaveletFunction<T>? Wavelet { get; set; }

    /// <summary>
    /// Gets or sets how many levels are split off.
    /// </summary>
    /// <value>At least 1; 3 by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The trend then follows what lasts longer than about 2 to the power of this number
    /// observations: 8 for three levels.</para>
    /// </remarks>
    public int Levels { get; set; } = 3;

    /// <summary>
    /// Gets or sets the kind of transform.
    /// </summary>
    /// <value>DWT by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> DWT stores as few numbers as possible, but its parts change when the series is shifted by one
    /// observation. MODWT does not have that problem and suits most analyses of a time series.</para>
    /// </remarks>
    public WaveletAlgorithmType Algorithm { get; set; } = WaveletAlgorithmType.DWT;

    /// <summary>
    /// Gets or sets the length of the approximation at which the DWT stops, even if more levels are asked for.
    /// </summary>
    /// <value>At least 1; 2 by default. The other transforms do not shorten the approximation and do not use it.</value>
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

namespace AiDotNet.Enums.AlgorithmTypes;

/// <summary>
/// The variants of singular spectrum analysis (SSA).
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> SSA cuts a series into overlapping windows, finds the patterns that explain the windows best, and
/// turns each pattern back into a series. The variants differ in how they find the patterns.</para>
/// </remarks>
public enum SSAAlgorithmType
{
    /// <summary>
    /// The singular value decomposition of the matrix of all windows.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The standard method. It works with and without a trend.</para>
    /// </remarks>
    Basic,

    /// <summary>
    /// Two analyses in a row: the first gives the trend, the second finds the season in the series without that trend.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use it when the trend is complicated and mixes with the season. The window size is the one for
    /// the trend, so choose a short one, such as one season; the second analysis uses half the length of the series.</para>
    /// </remarks>
    Sequential,

    /// <summary>
    /// The eigenvectors of the Toeplitz matrix of autocovariances, after Vautard and Ghil (1989).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> For a series that wanders around a fixed level, this finds waves more reliably in noise. Do not
    /// use it for a series with a trend; the results differ from those of Basic.</para>
    /// </remarks>
    Toeplitz
}

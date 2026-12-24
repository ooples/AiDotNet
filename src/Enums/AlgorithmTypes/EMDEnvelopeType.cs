namespace AiDotNet.Enums.AlgorithmTypes;

/// <summary>
/// The kinds of curve that empirical mode decomposition draws through the maxima and the minima.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> The two curves enclose the series. Their mean is taken away in each round.</para>
/// </remarks>
public enum EMDEnvelopeType
{
    /// <summary>A cubic spline without a condition at the ends (not-a-knot), as in the original method.</summary>
    /// <remarks><para><b>For Beginners:</b> The usual choice; very smooth, but it can swing past the points.</para></remarks>
    Cubic,

    /// <summary>The curve of Akima (1970).</summary>
    /// <remarks><para><b>For Beginners:</b> Smooth, and a single outlier only disturbs its neighbourhood.</para></remarks>
    Akima,

    /// <summary>The curve of Fritsch and Butland (1984), which never swings past the points.</summary>
    /// <remarks><para><b>For Beginners:</b> Choose it when the series has jumps.</para></remarks>
    Pchip,

    /// <summary>A cubic curve whose slopes come from the neighbouring points only.</summary>
    /// <remarks><para><b>For Beginners:</b> Between Cubic and Pchip in smoothness.</para></remarks>
    CubicHermite,

    /// <summary>Straight lines.</summary>
    /// <remarks><para><b>For Beginners:</b> The simplest and fastest; the result has corners.</para></remarks>
    Linear,

    /// <summary>A quadratic spline.</summary>
    /// <remarks><para><b>For Beginners:</b> Smooth, but it swings more than the others.</para></remarks>
    Quadratic
}

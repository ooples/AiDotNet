namespace AiDotNet.Enums;

/// <summary>How the width of the Gaussian kernel in an independence test follows from the data.</summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The width says which samples count as close to each other. All three rules adapt it to the
/// spread of the data; the default is the one that kernel independence tests usually have.
/// </para>
/// </remarks>
public enum KernelWidthRule
{
    /// <summary>The median distance between the first 100 samples (the default).</summary>
    MedianDistance = 0,

    /// <summary>Scott's rule: 1.059 times the spread times n^(-1/5).</summary>
    Scott = 1,

    /// <summary>Silverman's rule: 0.9 times the spread times n^(-1/5).</summary>
    Silverman = 2
}

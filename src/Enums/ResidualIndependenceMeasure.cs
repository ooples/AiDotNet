namespace AiDotNet.Enums;

/// <summary>How a causal discovery method decides whether what a model leaves unexplained is independent of its inputs.</summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> When a cause is modelled correctly, the leftover of the effect has nothing to do with the cause.
/// These are two ways to check that. Keep the default unless you compare with results made with the other one.
/// </para>
/// </remarks>
public enum ResidualIndependenceMeasure
{
    /// <summary>The Hilbert-Schmidt independence test, which gives a p-value (the default).</summary>
    Hsic = 0,

    /// <summary>
    /// The largest correlation between smooth functions of the two (Bach and Jordan 2002), compared with a fixed limit.
    /// </summary>
    FCorrelation = 1
}

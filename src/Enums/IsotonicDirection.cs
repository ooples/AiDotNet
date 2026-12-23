namespace AiDotNet.Enums;

/// <summary>
/// Which way the fitted line of an isotonic regression may go.
/// </summary>
public enum IsotonicDirection
{
    /// <summary>The fitted values never go down as the input grows.</summary>
    Increasing,

    /// <summary>The fitted values never go up as the input grows.</summary>
    Decreasing,

    /// <summary>
    /// The training data decides: increasing when the rank (Spearman) correlation of input and target is not negative,
    /// decreasing otherwise. This is scikit-learn's <c>increasing="auto"</c>.
    /// </summary>
    Auto,
}

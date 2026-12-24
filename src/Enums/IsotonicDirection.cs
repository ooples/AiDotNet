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
    /// For one feature, the line increases when the Spearman rank correlation of the positive-weight rows is
    /// nonnegative and decreases otherwise. For several features the fitted projection already points toward higher
    /// targets, so the line increases along that projection.
    /// </summary>
    Auto,
}

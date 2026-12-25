namespace AiDotNet.Enums;

/// <summary>
/// What an isotonic regression predicts for an input below the smallest or above the largest training input.
/// </summary>
public enum IsotonicOutOfRange
{
    /// <summary>The fitted value of the nearest training input.</summary>
    Clip,

    /// <summary>Not a number, which is scikit-learn's default. The numeric type must be able to hold it.</summary>
    NaN,

    /// <summary>The prediction fails with an <see cref="System.ArgumentOutOfRangeException"/>.</summary>
    Throw,
}

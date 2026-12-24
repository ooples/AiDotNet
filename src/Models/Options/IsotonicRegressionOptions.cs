using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for isotonic regression, which fits a line that only goes one way.
/// </summary>
/// <remarks>
/// <para>Reference: Barlow and Brunk (1972), The Isotonic Regression Problem and Its Dual.
/// The fitted line stores at most one corner per distinct training input. Multiple features also
/// require one projection coefficient per feature and an intercept.</para>
/// <para><b>For Beginners:</b> Isotonic regression follows your data as closely as it can under one rule: the line may
/// never turn around. These settings say which way it may go, which values it may not pass, and what to answer for
/// inputs outside the range it was trained on.</para>
/// </remarks>
public class IsotonicRegressionOptions : ModelOptions
{
    /// <summary>Creates an increasing, unbounded fit with clipped extrapolation.</summary>
    public IsotonicRegressionOptions() { }

    /// <summary>Copies the settings for an independent fit.</summary>
    /// <param name="other">The settings to copy.</param>
    public IsotonicRegressionOptions(IsotonicRegressionOptions other) : base(other)
    {
        Direction = other.Direction;
        LowerBound = other.LowerBound;
        UpperBound = other.UpperBound;
        OutOfRange = other.OutOfRange;
    }

    /// <summary>
    /// Gets or sets which way the fitted line may go.
    /// </summary>
    /// <value>The direction, defaulting to <see cref="IsotonicDirection.Increasing"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use Decreasing for things like demand against price, and Auto to let the data decide.
    /// With more than one feature the inputs are first combined into the one that rises with the target, so only
    /// Increasing and Auto make sense there.</para>
    /// </remarks>
    [PaperDefault(IsotonicDirection.Increasing, Source = "Barlow and Brunk 1972: the fitted function is isotonic, that is order-preserving")]
    public IsotonicDirection Direction { get; set; } = IsotonicDirection.Increasing;

    /// <summary>
    /// Gets or sets the lowest value the model may predict, or null for no limit.
    /// </summary>
    /// <value>Defaults to null because Barlow and Brunk impose no lower bound.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When you fit probabilities, set this to 0 and <see cref="UpperBound"/> to 1.</para>
    /// </remarks>
    public double? LowerBound { get; set; }

    /// <summary>
    /// Gets or sets the highest value the model may predict, or null for no limit.
    /// </summary>
    /// <value>Defaults to null because Barlow and Brunk impose no upper bound.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> See <see cref="LowerBound"/>.</para>
    /// </remarks>
    public double? UpperBound { get; set; }

    /// <summary>
    /// Gets or sets what the model predicts for inputs outside the range of the training inputs.
    /// </summary>
    /// <value>The behaviour, defaulting to <see cref="IsotonicOutOfRange.Clip"/>.</value>
    /// <remarks>
    /// <para>
    /// This default differs from scikit-learn's, which is <see cref="IsotonicOutOfRange.NaN"/>
    /// (<c>out_of_bounds="nan"</c>). Clip gives a usable number for every input.
    /// </para>
    /// <para><b>For Beginners:</b> If you trained on ages 20 to 60 and ask about 70, Clip answers with the value for 60,
    /// NaN says "unknown", and Throw stops with an error.</para>
    /// </remarks>
    public IsotonicOutOfRange OutOfRange { get; set; } = IsotonicOutOfRange.Clip;
}

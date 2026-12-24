using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// A repeating pattern added to a Prophet model, with settings of its own.
/// </summary>
/// <remarks>
/// <para>
/// The pattern is a sum of <see cref="FourierOrder"/> sine and cosine pairs. A seasonality named "yearly", "weekly" or
/// "daily" takes the place of the automatic one of that name.
/// </para>
/// <para><b>For Beginners:</b> Use it for a cycle Prophet does not know by itself. For a monthly rhythm in daily data:
/// <c>new ProphetSeasonality { Name = "monthly", Period = 30.5, FourierOrder = 5 }</c>.</para>
/// </remarks>
public class ProphetSeasonality
{
    /// <summary>Gets or sets the name, unique among the seasonalities of the model.</summary>
    public string Name { get; set; } = "";

    /// <summary>Gets or sets the length of one cycle, in days.</summary>
    public double Period { get; set; }

    /// <summary>Gets or sets the number of sine and cosine pairs: more follow sharper patterns, and noise more easily.</summary>
    public int FourierOrder { get; set; }

    /// <summary>Gets or sets how large the pattern may become; <c>null</c> takes the model's <c>SeasonalityPriorScale</c>.</summary>
    public double? PriorScale { get; set; }

    /// <summary>Gets or sets how the pattern combines with the trend; <c>null</c> takes the model's <c>SeasonalityMode</c>.</summary>
    public ProphetComponentMode? Mode { get; set; }

    /// <summary>
    /// Gets or sets the input column (counted from 0) that is 1 on the rows the pattern applies to and 0 on the others;
    /// <c>null</c> applies it always.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> A shop may have a different week in summer than in winter. Give the model two weekly
    /// seasonalities, one with a "summer" column and one with a "winter" column.</para>
    /// </remarks>
    public int? ConditionColumn { get; set; }
}

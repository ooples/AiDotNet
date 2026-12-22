using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// The settings of one extra input column of a Prophet model.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> A regressor is something you know about every day, past and future, that moves the series:
/// a price, a promotion, the forecast temperature. The default settings suit most columns.</para>
/// </remarks>
public class ProphetRegressor
{
    /// <summary>Gets or sets how large the effect may become; <c>null</c> takes the model's <c>HolidayPriorScale</c>, as prophet does.</summary>
    public double? PriorScale { get; set; }

    /// <summary>
    /// Gets or sets whether the column is brought to mean 0 and standard deviation 1 first; <c>null</c> does so unless it
    /// holds only zeros and ones. A constant column is left as it is.
    /// </summary>
    public bool? Standardize { get; set; }

    /// <summary>Gets or sets how the effect combines with the trend; <c>null</c> takes the model's <c>SeasonalityMode</c>.</summary>
    public ProphetComponentMode? Mode { get; set; }
}

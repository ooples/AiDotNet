namespace AiDotNet.Enums;

/// <summary>
/// How a seasonal effect combines with the level of a series.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> A seasonal pattern can be a fixed amount ("December sells 200 more than average")
/// or a share of the level ("December sells 20% more than average"). The first is additive, the second
/// multiplicative. A multiplicative pattern grows as the series grows and needs a series that stays above zero.</para>
/// </remarks>
public enum SeasonalComponent
{
    /// <summary>Fit both forms where the data allows and keep the one that forecasts the series better.</summary>
    Auto,

    /// <summary>The seasonal effect is added to the level.</summary>
    Additive,

    /// <summary>The seasonal effect multiplies the level. Needs a series that stays above zero.</summary>
    Multiplicative,
}

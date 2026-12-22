namespace AiDotNet.Enums;

/// <summary>
/// What a sampled forecast assumes beyond the outermost quantile level a model was trained on.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> A model trained on the 10%, 50% and 90% levels says nothing about the rarest 10% on either
/// side. To draw possible futures, something has to be assumed there, and this is that assumption.</para>
/// </remarks>
public enum ForecastTailKind
{
    /// <summary>Continues the outermost levels as a normal distribution. Exact when the forecast is normal.</summary>
    Normal = 0,

    /// <summary>Continues them as Student's t: large surprises are more likely than under a normal distribution.</summary>
    StudentT = 1,

    /// <summary>
    /// Continues them as a generalized Pareto distribution, the standard model for values beyond a high threshold.
    /// </summary>
    GeneralizedPareto = 2,

    /// <summary>Never goes past the outermost level.</summary>
    Flat = 3,

    /// <summary>Throws when a drawn value would fall beyond the outermost level.</summary>
    Error = 4,

    /// <summary>
    /// The tail set on <see cref="AiDotNet.Models.Options.ForecastTailOptions.CustomTail"/>.
    /// </summary>
    Custom = 5,
}

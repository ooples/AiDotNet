using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Models.Options;

/// <summary>
/// One tail of a sampled forecast: what lies beyond the outermost quantile level the model was trained on.
/// </summary>
public class ForecastTailOptions
{
    /// <summary>Creates a normal tail.</summary>
    public ForecastTailOptions()
    {
    }

    /// <summary>Copies another tail.</summary>
    /// <param name="other">The tail to copy.</param>
    public ForecastTailOptions(ForecastTailOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        Kind = other.Kind;
        DegreesOfFreedom = other.DegreesOfFreedom;
        Shape = other.Shape;
        CustomTail = other.CustomTail;
        SavedCustomTail = other.SavedCustomTail;
    }

    /// <summary>Gets or sets the kind of tail. Defaults to <see cref="ForecastTailKind.Normal"/>.</summary>
    public ForecastTailKind Kind { get; set; } = ForecastTailKind.Normal;

    /// <summary>
    /// Gets or sets the degrees of freedom of a <see cref="ForecastTailKind.StudentT"/> tail, or null (the default) to
    /// estimate them from the model's quantiles at each step, which takes at least five levels.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Smaller numbers make extreme values more likely. From about 30 up it is nearly a normal
    /// distribution.</para>
    /// </remarks>
    public double? DegreesOfFreedom { get; set; }

    /// <summary>
    /// Gets or sets the shape of a <see cref="ForecastTailKind.GeneralizedPareto"/> tail, or null (the default) to
    /// estimate it from the model's quantiles at each step, which takes at least three levels on that side of the median.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Above 0 the tail is heavier than a normal one, 0 is an exponential tail, and below 0
    /// there is a largest possible value.</para>
    /// </remarks>
    public double? Shape { get; set; }

    /// <summary>
    /// Gets or sets the tail to use when <see cref="Kind"/> is <see cref="ForecastTailKind.Custom"/>.
    /// </summary>
    /// <remarks>A saved model stores only its class name, so set it again after loading.</remarks>
    public IForecastTail? CustomTail { get; set; }

    /// <summary>The class name of the custom tail a loaded model was saved with, else null.</summary>
    internal string? SavedCustomTail { get; set; }

    /// <summary>Checks the settings.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A number is out of range.</exception>
    /// <exception cref="InvalidOperationException">A setting belongs to another kind of tail.</exception>
    public void Validate()
    {
        if (Kind is < ForecastTailKind.Normal or > ForecastTailKind.Custom)
            throw new ArgumentOutOfRangeException(nameof(Kind), Kind, "Unknown kind of tail.");
        if (DegreesOfFreedom is double degrees)
        {
            if (Kind != ForecastTailKind.StudentT)
                throw new InvalidOperationException($"{nameof(DegreesOfFreedom)} applies to a StudentT tail, but Kind is {Kind}.");
            if (!(degrees > 0) || double.IsInfinity(degrees))
                throw new ArgumentOutOfRangeException(nameof(DegreesOfFreedom), degrees, "The degrees of freedom must be positive.");
        }

        if (CustomTail is not null && Kind != ForecastTailKind.Custom)
            throw new InvalidOperationException($"{nameof(CustomTail)} applies to a Custom tail, but Kind is {Kind}.");
        if (CustomTail is null && Kind == ForecastTailKind.Custom)
            throw new InvalidOperationException(SavedCustomTail is null
                ? $"Set {nameof(CustomTail)}, or choose another Kind."
                : $"This model was saved with the custom tail {SavedCustomTail}. Set {nameof(CustomTail)} to an instance, " +
                  "or choose another Kind.");

        if (Shape is double shape)
        {
            if (Kind != ForecastTailKind.GeneralizedPareto)
                throw new InvalidOperationException($"{nameof(Shape)} applies to a GeneralizedPareto tail, but Kind is {Kind}.");
            if (double.IsNaN(shape) || double.IsInfinity(shape))
                throw new ArgumentOutOfRangeException(nameof(Shape), shape, "The shape must be finite.");
        }
    }
}

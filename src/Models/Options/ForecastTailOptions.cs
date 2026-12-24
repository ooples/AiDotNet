using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Models.Options;

/// <summary>
/// One tail of a sampled forecast: what lies beyond the outermost quantile level the model was trained on.
/// </summary>
/// <remarks>
/// <para>
/// Every tail starts at that level's own value, so only what lies beyond it is chosen here. The default is this library's
/// own: a normal tail needs nothing but the model's quantiles.
/// </para>
/// <para><b>For Beginners:</b> A model that knows its 10% to 90% values says nothing about the rarest 10% on either side. A
/// tail is the assumption that fills this in. Choose a heavier one when extreme values matter and do happen.</para>
/// <para><b>Reference:</b> The generalized Pareto tail for values beyond a high threshold: Pickands, "Statistical Inference
/// Using Extreme Order Statistics", The Annals of Statistics, 1975, https://doi.org/10.1214/aos/1176343003.</para>
/// </remarks>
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

    /// <summary>Gets or sets the kind of tail.</summary>
    /// <value><see cref="ForecastTailKind.Normal"/> by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Normal makes extreme values very rare. StudentT and GeneralizedPareto can make them more
    /// likely, and Custom uses a tail you wrote yourself.</para>
    /// </remarks>
    public ForecastTailKind Kind { get; set; } = ForecastTailKind.Normal;

    /// <summary>
    /// Gets or sets the degrees of freedom of a <see cref="ForecastTailKind.StudentT"/> tail, or null (the default) to
    /// estimate them from the model's quantiles at each step, which takes at least five levels.
    /// </summary>
    /// <value>Null by default: estimated.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Smaller numbers make extreme values more likely. From about 30 up it is nearly a normal
    /// distribution.</para>
    /// </remarks>
    public double? DegreesOfFreedom { get; set; }

    /// <summary>
    /// Gets or sets the shape of a <see cref="ForecastTailKind.GeneralizedPareto"/> tail, or null (the default) to
    /// estimate it from the model's quantiles at each step, which takes at least three levels on that side of the median.
    /// </summary>
    /// <value>Null by default: estimated.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Above 0 the tail is heavier than a normal one, 0 is an exponential tail, and below 0
    /// there is a largest possible value.</para>
    /// </remarks>
    public double? Shape { get; set; }

    /// <summary>
    /// Gets or sets the tail to use when <see cref="Kind"/> is <see cref="ForecastTailKind.Custom"/>.
    /// </summary>
    /// <value>Null by default; required for a custom tail and refused for any other kind.</value>
    /// <remarks>
    /// A saved model stores only its class name, so set it again after loading. Until then a forecast that needs it is an
    /// error that names the class.
    /// <para><b>For Beginners:</b> Write a class that implements <see cref="IForecastTail"/> and put an instance here, with
    /// <see cref="Kind"/> set to Custom.</para>
    /// </remarks>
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

using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Models.Options;

/// <summary>
/// Controls values beyond one end of a model's trained quantile range.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> If a model supplies the 10th and 90th percentiles, it leaves the lowest and
/// highest ten percent unspecified. Set <see cref="ForecastSamplingOptions.LowerTail"/> and
/// <see cref="ForecastSamplingOptions.UpperTail"/> independently to describe those two regions.</para>
/// <para><b>Reference.</b> Pickands (1975),
/// <a href="https://www.jstor.org/stable/2958083">Statistical Inference Using Extreme Order Statistics</a>,
/// describes modeling extremes with a generalized Pareto distribution. AiDotNet defaults to a normal
/// tail because it can continue the two outer levels without estimating a shape parameter.</para>
/// </remarks>
public class ForecastTailOptions : ModelOptions
{
    /// <summary>Creates a normal tail.</summary>
    public ForecastTailOptions()
    {
    }

    /// <summary>Copies another tail.</summary>
    /// <param name="other">The tail to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public ForecastTailOptions(ForecastTailOptions other)
        : base(other)
    {
        Kind = other.Kind;
        DegreesOfFreedom = other.DegreesOfFreedom;
        Shape = other.Shape;
        CustomTail = other.CustomTail;
        SavedCustomTail = other.SavedCustomTail;
    }

    /// <summary>Gets or sets how to continue the forecast beyond the outermost trained level.</summary>
    /// <value>The default is <see cref="ForecastTailKind.Normal"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Choose Normal, StudentT or GeneralizedPareto to extrapolate.
    /// Flat repeats the boundary value, Error rejects an outside draw, and Custom calls your
    /// <see cref="CustomTail"/> implementation.</para>
    /// </remarks>
    public ForecastTailKind Kind { get; set; } = ForecastTailKind.Normal;

    /// <summary>
    /// Gets or sets the degrees of freedom of a <see cref="ForecastTailKind.StudentT"/> tail, or null (the default) to
    /// estimate them from the model's quantiles at each step, which takes at least five levels.
    /// </summary>
    /// <value>A finite positive value for StudentT, or null by default. Leave null for all other tails.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Smaller numbers make extreme values more likely. From about 30 up it is nearly a normal
    /// distribution.</para>
    /// </remarks>
    public double? DegreesOfFreedom { get; set; }

    /// <summary>
    /// Gets or sets the shape of a <see cref="ForecastTailKind.GeneralizedPareto"/> tail, or null (the default) to
    /// estimate it from the model's quantiles at each step, which takes at least three levels on that side of the median.
    /// </summary>
    /// <value>A finite value for GeneralizedPareto, or null by default. Leave null for all other tails.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Above 0 the tail is heavier than a normal one, 0 is an exponential tail, and below 0
    /// there is a largest possible value.</para>
    /// </remarks>
    public double? Shape { get; set; }

    /// <summary>
    /// Gets or sets the tail to use when <see cref="Kind"/> is <see cref="ForecastTailKind.Custom"/>.
    /// </summary>
    /// <value>Null by default. Supply an instance only when selecting Custom.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A saved model records only the custom tail's class name. After loading,
    /// attach an instance again or choose another <see cref="Kind"/> before sampling.</para>
    /// </remarks>
    public IForecastTail? CustomTail { get; set; }

    /// <summary>Gets or sets the class name recorded for a custom tail.</summary>
    /// <value>Null by default, or the saved class name after loading.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This name helps identify which custom tail to supply again.
    /// The loader never constructs an instance from the saved name.</para>
    /// </remarks>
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

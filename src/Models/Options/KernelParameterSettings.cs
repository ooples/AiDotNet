using AiDotNet.Distributions;

namespace AiDotNet.Models.Options;

/// <summary>
/// How training treats one parameter of a kernel, for example its length scale.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A Gaussian process normally finds the settings of its kernel by itself. Use this class when you know better:
/// keep a value that you are sure of, such as a period of exactly 24 hours, or give the smallest and the largest value that make
/// sense for your data.
/// </para>
/// </remarks>
public class KernelParameterSettings
{
    /// <summary>
    /// Gets or sets whether the parameter keeps its value.
    /// </summary>
    /// <value>True keeps it, false learns it. Null, the default, leaves it to the kernel: length scales and periods are learned, and
    /// the factor inside a Matern, rational quadratic, ARD or cosine kernel is kept.</value>
    public bool? Fixed { get; set; }

    /// <summary>
    /// Gets or sets the smallest value that training may choose.
    /// </summary>
    /// <value>Above 0. Null, the default, is the kernel's own bound, usually 1e-5.</value>
    public double? LowerBound { get; set; }

    /// <summary>
    /// Gets or sets the largest value that training may choose.
    /// </summary>
    /// <value>Above <see cref="LowerBound"/>. Null, the default, is the kernel's own bound, usually 1e5.</value>
    public double? UpperBound { get; set; }

    /// <summary>
    /// Gets or sets what is known about the parameter before training.
    /// </summary>
    /// <value>A distribution of the value itself, not of its logarithm. Null, the default, is none.</value>
    /// <remarks>
    /// <para>
    /// Training then looks for the parameters that are most probable given the data and the priors: it adds the logarithm of the
    /// density to the log marginal likelihood, as GPyTorch does.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> With few rows the data alone often can't tell a sensible length scale from an absurd one. A prior says
    /// which values you expect; the more data there is, the less it matters. For example <c>new GammaDistribution&lt;double&gt;(3, 6)</c>
    /// expects about 0.5.
    /// </para>
    /// </remarks>
    public IParametricDistribution<double>? Prior { get; set; }

    internal KernelParameterSettings Copy()
        => new() { Fixed = Fixed, LowerBound = LowerBound, UpperBound = UpperBound, Prior = Prior?.Clone() };

    /// <summary>Checks what can be checked without the kernel.</summary>
    internal void Validate(string parameter)
    {
        CheckBound(parameter, "lower", LowerBound);
        CheckBound(parameter, "upper", UpperBound);
        if (LowerBound >= UpperBound)
            throw new ArgumentException($"The kernel parameter {parameter} has the lower bound {LowerBound}, which isn't below its upper bound {UpperBound}.");
        if (Fixed == true && (LowerBound is not null || UpperBound is not null))
            throw new ArgumentException($"The kernel parameter {parameter} is fixed, so it can't have bounds. Remove them, or set Fixed to false.");
        if (Fixed == true && Prior is not null)
            throw new ArgumentException($"The kernel parameter {parameter} is fixed, so its prior would have no effect. Remove it, or set Fixed to false.");
    }

    private static void CheckBound(string parameter, string which, double? bound)
    {
        if (bound is { } value && (!(value > 0.0) || double.IsInfinity(value)))
            throw new ArgumentException($"The {which} bound of the kernel parameter {parameter} is {value}, but it must be a finite number above 0.");
    }
}

using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// The settings of <see cref="AiDotNet.SurvivalAnalysis.WeibullAFT{T}"/>, the Weibull accelerated failure time model.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The defaults suit most data. The fit reports an error if the data give no usable result.
/// </para>
/// <para>The model fits a log-time intercept, one coefficient per feature and a common scale. Its Weibull shape is the reciprocal of that scale.</para>
/// <para><b>Reference:</b> Klein and Moeschberger (2003), <see href="https://doi.org/10.1007/b97377">Survival Analysis: Techniques for Censored and Truncated Data</see>.</para>
/// <para>The numerical defaults preserve the
/// <see href="https://github.com/ooples/AiDotNet/blob/b86bb26aeef85cbf4ef7cb5db5642a2bb17a821c/src/SurvivalAnalysis/WeibullAFT.cs">original AiDotNet constructor settings</see>.</para>
/// </remarks>
[NoPaperDefaults(
    "The 100-step limit and 1e-6 stopping tolerance come from the AiDotNet WeibullAFT constructor at b86bb26. They are solver settings with no verified attribution to Klein and Moeschberger (2003).")]
public class WeibullAFTOptions : SurvivalModelOptions
{
    /// <summary>Creates the default settings.</summary>
    public WeibullAFTOptions()
    {
    }

    /// <summary>Creates a copy of other settings.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public WeibullAFTOptions(WeibullAFTOptions other)
        : base(other)
    {
        MaxIterations = other.MaxIterations;
        Tolerance = other.Tolerance;
    }

    /// <summary>
    /// Gets or sets the most Newton steps the fit may take.
    /// </summary>
    /// <value>AiDotNet allows 100 iterations by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each step updates the fit. Increase the limit if the solver needs more steps to converge.</para>
    /// </remarks>
    public int MaxIterations { get; set; } = 100;

    /// <summary>
    /// Gets or sets the size of a step below which the fit has converged.
    /// </summary>
    /// <value>AiDotNet uses 1e-6 by default.</value>
    /// <remarks>
    /// Measured in units of each coefficient's curvature, so it doesn't depend on the units of the features. 0 runs until no
    /// step improves the fit any more.
    /// <para><b>For Beginners:</b> A smaller threshold asks the solver to keep refining the estimate as long as steps improve the fit.</para>
    /// </remarks>
    public double Tolerance { get; set; } = 1e-6;

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();

        if (MaxIterations < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(MaxIterations), MaxIterations, "MaxIterations must be at least 1.");
        }

        if (double.IsNaN(Tolerance) || double.IsInfinity(Tolerance) || Tolerance < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(Tolerance), Tolerance, "Tolerance must be 0 or a positive number.");
        }
    }
}

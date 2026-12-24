using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// The settings of <see cref="AiDotNet.SurvivalAnalysis.LogNormalAFT{T}"/>, the log-normal accelerated failure time model.
/// </summary>
/// <remarks>
/// <para><b>Reference:</b> Klein and Moeschberger (2003), <see href="https://doi.org/10.1007/b97377">Survival
/// Analysis: Techniques for Censored and Truncated Data</see>.</para>
/// <para>The model fits log survival time with normal errors. With p features it estimates p coefficients,
/// one intercept and one scale parameter. The Newton settings retain the AiDotNet defaults in
/// <see href="https://github.com/ooples/AiDotNet/blob/f471433315fcab9586f586408af3c3b7c56fde15/src/SurvivalAnalysis/LogNormalAFT.cs">the earlier LogNormalAFT constructor</see>.
/// The book's full text was unavailable, so its numerical settings remain unverified.</para>
/// <para>
/// <b>For Beginners:</b> The defaults suit most data; the fit reports an error if the data give no usable result.
/// </para>
/// </remarks>
[NoPaperDefaults(
    "Klein and Moeschberger 2003: the full text was not accessible, so it was not checked whether the book states an iteration count or a tolerance.")]
public class LogNormalAFTOptions : SurvivalModelOptions
{
    /// <summary>Creates the default settings.</summary>
    public LogNormalAFTOptions()
    {
    }

    /// <summary>Creates a copy of other settings.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public LogNormalAFTOptions(LogNormalAFTOptions other)
        : base(other)
    {
        MaxIterations = other.MaxIterations;
        Tolerance = other.Tolerance;
    }

    /// <summary>
    /// Gets or sets the most Newton steps the fit may take.
    /// </summary>
    /// <value>The AiDotNet default is 100 Newton steps.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Raise this limit if the fit stops while the coefficients are still changing.</para>
    /// </remarks>
    public int MaxIterations { get; set; } = 100;

    /// <summary>
    /// Gets or sets the size of a step below which the fit has converged.
    /// </summary>
    /// <value>The AiDotNet default is 1e-6.</value>
    /// <remarks>
    /// Measured in units of each coefficient's curvature, so it doesn't depend on the units of the features. 0 runs until no
    /// step improves the fit any more.
    /// <para><b>For Beginners:</b> A smaller tolerance asks for finer adjustments and can require more steps.</para>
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

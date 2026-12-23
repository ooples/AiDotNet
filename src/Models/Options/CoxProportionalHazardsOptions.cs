using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// The settings of <see cref="AiDotNet.SurvivalAnalysis.CoxProportionalHazards{T}"/>, the Cox model.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The defaults suit most data. Raise <see cref="L2Penalty"/> if there are many features and few events.
/// </para>
/// </remarks>
[NoPaperDefaults(
    "Cox 1972, full text searched, Sec. 5 and 6 read. Estimates come from 'iterative use of (14) and (16) in the usual way', without an iteration count or tolerance; no penalty appears; for ties Sec. 6 names no method that Ties offers.")]
public class CoxProportionalHazardsOptions : SurvivalModelOptions
{
    /// <summary>Creates the default settings.</summary>
    public CoxProportionalHazardsOptions()
    {
    }

    /// <summary>Creates a copy of other settings.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public CoxProportionalHazardsOptions(CoxProportionalHazardsOptions other)
        : base(other)
    {
        MaxIterations = other.MaxIterations;
        Tolerance = other.Tolerance;
        L1Penalty = other.L1Penalty;
        L2Penalty = other.L2Penalty;
        Ties = other.Ties;
    }

    /// <summary>
    /// Gets or sets the most Newton steps the fit may take.
    /// </summary>
    /// <value>100 by default. A fit usually converges in about ten.</value>
    public int MaxIterations { get; set; } = 100;

    /// <summary>
    /// Gets or sets the size of a step below which the fit has converged.
    /// </summary>
    /// <value>1e-6 by default.</value>
    /// <remarks>
    /// Measured in units of each coefficient's curvature, so it doesn't depend on the units of the features. 0 runs until no
    /// step improves the fit any more.
    /// </remarks>
    public double Tolerance { get; set; } = 1e-6;

    /// <summary>
    /// Gets or sets how strongly coefficients are pulled to exactly 0.
    /// </summary>
    /// <value>0 by default: no penalty.</value>
    /// <remarks>
    /// <para>
    /// The fit maximizes the partial log-likelihood minus <c>L1Penalty</c> times the sum of the absolute coefficients. With
    /// <see cref="L2Penalty"/> as well, this is the elastic net.
    /// </para>
    /// <para>
    /// The penalty acts on the coefficients as they are, so a feature in small units, whose coefficient is large, is held back
    /// more. Bring the features to the same scale first. lifelines and
    /// scikit-survival divide the likelihood by the number of rows, so their penalties have another size.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> A coefficient of exactly 0 means that the model ignores the feature. Raise this to keep only the
    /// features that matter most.
    /// </para>
    /// </remarks>
    public double L1Penalty { get; set; }

    /// <summary>
    /// Gets or sets how strongly large coefficients are held back.
    /// </summary>
    /// <value>0 by default: no penalty.</value>
    /// <remarks>
    /// The fit maximizes the partial log-likelihood minus <c>L2Penalty / 2</c> times the sum of the squared coefficients.
    /// </remarks>
    public double L2Penalty { get; set; }

    /// <summary>
    /// Gets or sets how events recorded at the same time enter the partial likelihood.
    /// </summary>
    /// <value><see cref="CoxTieMethod.Efron"/> by default, as in R <c>survival::coxph</c> and lifelines <c>CoxPHFitter</c>.</value>
    /// <remarks>
    /// <see cref="CoxTieMethod.Breslow"/> matches the default of statsmodels <c>PHReg</c>. The baseline hazard is Breslow's
    /// estimator either way, as in lifelines.
    /// </remarks>
    public CoxTieMethod Ties { get; set; } = CoxTieMethod.Efron;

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

        RequirePenalty(L1Penalty, nameof(L1Penalty));
        if (double.IsNaN(L2Penalty) || double.IsInfinity(L2Penalty) || L2Penalty < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(L2Penalty), L2Penalty, "L2Penalty must be 0 or a positive number.");
        }

        if (!Enum.IsDefined(typeof(CoxTieMethod), Ties))
        {
            throw new ArgumentOutOfRangeException(nameof(Ties), Ties, "Unknown tie method.");
        }
    }
}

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
/// <para>The fit stores one log hazard coefficient per feature and a baseline hazard step at each distinct event time.</para>
/// <para><b>Reference:</b> Cox (1972), <see href="https://doi.org/10.1111/j.2517-6161.1972.tb00899.x">Regression Models and Life-Tables</see>.</para>
/// <para>The numerical defaults preserve the
/// <see href="https://github.com/ooples/AiDotNet/blob/b86bb26aeef85cbf4ef7cb5db5642a2bb17a821c/src/SurvivalAnalysis/CoxProportionalHazards.cs">original AiDotNet constructor settings</see>.</para>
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
        L2Penalty = other.L2Penalty;
        Ties = other.Ties;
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

    /// <summary>
    /// Gets or sets how strongly large coefficients are held back.
    /// </summary>
    /// <value>AiDotNet uses 0 by default, which applies no penalty.</value>
    /// <remarks>
    /// The fit maximizes the partial log-likelihood minus <c>L2Penalty / 2</c> times the sum of the squared coefficients.
    /// <para><b>For Beginners:</b> A larger penalty shrinks the effects of individual features, which can stabilize a fit with few events.</para>
    /// </remarks>
    public double L2Penalty { get; set; }

    /// <summary>
    /// Gets or sets how events recorded at the same time enter the partial likelihood.
    /// </summary>
    /// <value><see cref="CoxTieMethod.Efron"/> by default, as in R <c>survival::coxph</c> and lifelines <c>CoxPHFitter</c>.</value>
    /// <remarks>
    /// <see cref="CoxTieMethod.Breslow"/> matches the default of statsmodels <c>PHReg</c>. The baseline hazard is Breslow's
    /// estimator either way, as in lifelines.
    /// <para><b>For Beginners:</b> Choose the method your analysis uses to handle several events observed at the same time.</para>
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

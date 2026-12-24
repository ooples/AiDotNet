using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.LinkFunctions;

/// <summary>
/// Probit link function: g(μ) = Φ⁻¹(μ), where Φ is the standard normal CDF.
/// </summary>
/// <remarks>
/// <para>
/// The probit link maps probabilities to z-scores from the standard normal distribution.
/// It's an alternative to logit for binary classification.
/// </para>
/// <para>
/// <b>For Beginners:</b> Probit is similar to logit but uses the normal distribution
/// instead of the logistic distribution. Key differences:
///
/// - Probit: Based on normal distribution (bell curve tails)
/// - Logit: Based on logistic distribution (slightly heavier tails)
///
/// In practice, results are usually very similar. Probit is sometimes preferred when:
/// - The underlying process is modeled as a latent normal variable
/// - You want consistency with other normal-distribution-based methods
///
/// Interpretation: The coefficient represents the change in z-score for
/// a one-unit change in the predictor.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class ProbitLink<T> : ILinkFunction<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <inheritdoc/>
    public string Name => "Probit";

    /// <inheritdoc/>
    public bool IsCanonical => false;

    /// <inheritdoc/>
    public T Link(T mu)
    {
        double m = NumOps.ToDouble(mu);
        m = Math.Max(1e-10, Math.Min(1 - 1e-10, m));
        return NumOps.FromDouble(StatisticalSpecialFunctions.InverseNormal(m));
    }

    /// <inheritdoc/>
    public T InverseLink(T eta)
    {
        double e = NumOps.ToDouble(eta);
        return NumOps.FromDouble(StatisticalSpecialFunctions.NormalCdf(e));
    }

    /// <inheritdoc/>
    public T LinkDerivative(T mu)
    {
        double m = NumOps.ToDouble(mu);
        m = Math.Max(1e-10, Math.Min(1 - 1e-10, m));
        double phi = StatisticalSpecialFunctions.InverseNormal(m);
        double pdf = NormalPDF(phi);
        return NumOps.FromDouble(1 / (pdf + 1e-10));
    }

    /// <inheritdoc/>
    public T InverseLinkDerivative(T eta)
    {
        double e = NumOps.ToDouble(eta);
        return NumOps.FromDouble(NormalPDF(e));
    }

    /// <inheritdoc/>
    public T Variance(T mu)
    {
        double m = NumOps.ToDouble(mu);
        m = Math.Max(1e-10, Math.Min(1 - 1e-10, m));
        return NumOps.FromDouble(m * (1 - m));
    }

    /// <summary>
    /// Standard normal PDF.
    /// </summary>
    private static double NormalPDF(double x)
    {
        return Math.Exp(-x * x / 2) / Math.Sqrt(2 * Math.PI);
    }
}

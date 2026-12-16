
using AiDotNet.Attributes;
using AiDotNet.Enums;
namespace AiDotNet.FederatedLearning.Privacy.Accounting;

/// <summary>
/// A simple RĂ©nyi Differential Privacy (RDP) accountant for repeated Gaussian mechanisms.
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> RDP accounting often gives tighter (less pessimistic) privacy reporting
/// than basic composition. This implementation uses a conservative Gaussian-mechanism RDP bound
/// and converts it back to an (epsilon, delta) style report.
/// </remarks>
[ComponentType(ComponentType.FederatedAggregator)]
[PipelineStage(PipelineStage.Training)]
public sealed class RdpPrivacyAccountant : PrivacyAccountantBase
{
    private readonly List<double> _orders;
    private readonly double[] _rdpTotals;
    private double _deltaTotal;

    public RdpPrivacyAccountant(double clipNorm = 1.0, IEnumerable<double>? orders = null)
    {
        if (clipNorm <= 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(clipNorm), "Clip norm must be positive.");
        }

        // The clip norm is the Gaussian mechanism's L2 sensitivity. It cancels out of the RDP increment
        // (sigma is proportional to it), so only its validation is kept.
        _orders = orders?.ToList() ?? new List<double> { 2, 3, 4, 5, 8, 16, 32, 64, 128 };
        if (_orders.Count == 0 || _orders.Any(a => a <= 1.0))
        {
            throw new ArgumentException("RDP orders must be > 1 and non-empty.", nameof(orders));
        }

        _rdpTotals = new double[_orders.Count];
        _deltaTotal = 0.0;
    }

    /// <inheritdoc />
    public override void AddRound(double epsilon, double delta, double samplingRate)
    {
        if (epsilon <= 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(epsilon), "Epsilon must be positive.");
        }

        if (delta <= 0.0 || delta >= 1.0)
        {
            throw new ArgumentOutOfRangeException(nameof(delta), "Delta must be in (0, 1).");
        }

        if (samplingRate <= 0.0 || samplingRate > 1.0)
        {
            throw new ArgumentOutOfRangeException(nameof(samplingRate), "Sampling rate must be in (0, 1].");
        }

        // Convert per-round (epsilon, delta) for a Gaussian mechanism with L2 sensitivity = clipNorm
        // into an equivalent noise sigma, then apply a conservative (non-subsampled) RDP bound:
        // RDP(α) = α Δ² / (2σ²) with Δ = sensitivity (Mironov 2017, Prop. 7). Since σ is proportional to Δ,
        // this equals α ε² / (4 ln(1.25/δ)) and does not depend on the clip norm.
        //
        // Note: This ignores privacy amplification by subsampling; using samplingRate only for validation
        // keeps the report conservative.
        // Computed directly in the clip-independent form so large clip norms cannot overflow Δ² and σ².
        double perUnitAlpha = epsilon * epsilon / (4.0 * Math.Log(1.25 / delta));
        for (int i = 0; i < _orders.Count; i++)
        {
            _rdpTotals[i] += _orders[i] * perUnitAlpha;
        }

        _deltaTotal += delta;
    }

    /// <inheritdoc />
    public override double GetTotalEpsilonConsumed()
    {
        // Default to a conservative report at delta_total if no explicit delta requested.
        var delta = Math.Min(Math.Max(_deltaTotal, 1e-12), 0.999999999999);
        return GetEpsilonAtDelta(delta);
    }

    /// <inheritdoc />
    public override double GetTotalDeltaConsumed() => _deltaTotal;

    /// <inheritdoc />
    public override double GetEpsilonAtDelta(double targetDelta)
    {
        if (targetDelta <= 0.0 || targetDelta >= 1.0)
        {
            throw new ArgumentOutOfRangeException(nameof(targetDelta), "Target delta must be in (0, 1).");
        }

        // Convert RDP to (ε, δ): ε = min_α (RDP(α) + log(1/δ)/(α-1)).
        double best = double.PositiveInfinity;
        double logTerm = Math.Log(1.0 / targetDelta);
        for (int i = 0; i < _orders.Count; i++)
        {
            double alpha = _orders[i];
            double eps = _rdpTotals[i] + logTerm / (alpha - 1.0);
            if (eps < best)
            {
                best = eps;
            }
        }

        return double.IsPositiveInfinity(best) ? 0.0 : best;
    }

    /// <inheritdoc />
    public override string GetAccountantName() => "RDP";
}


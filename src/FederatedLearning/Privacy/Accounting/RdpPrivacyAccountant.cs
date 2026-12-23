
using AiDotNet.Attributes;
using AiDotNet.Enums;
namespace AiDotNet.FederatedLearning.Privacy.Accounting;

/// <summary>
/// Rényi differential privacy (RDP) accountant for repeated Gaussian mechanisms (Mironov 2017).
/// </summary>
/// <remarks>
/// <para>
/// Each round is one Gaussian mechanism calibrated to (epsilon, delta) by the analytic Gaussian mechanism (Balle and
/// Wang 2018), as <see cref="GaussianDifferentialPrivacyVector{T}"/> does. A round of any other mechanism must not be
/// recorded here. The total is converted to epsilon with Canonne, Kamath and Steinke 2020, Proposition 12.
/// </para>
/// <para>
/// The sampling rate is checked but not used: taking part in only some rounds could justify a smaller epsilon, and the
/// reported one is the larger.
/// </para>
/// <para>
/// <b>For Beginners:</b> Every noisy release costs some privacy. This class adds up the cost of many Gaussian-noise rounds
/// and usually reports a much smaller total than adding the epsilons.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FederatedAggregator)]
[PipelineStage(PipelineStage.Training)]
public sealed class RdpPrivacyAccountant : PrivacyAccountantBase
{
    private readonly List<double> _orders;
    private readonly double[] _rdpTotals;
    private double _deltaTotal;
    private int _rounds;

    public RdpPrivacyAccountant(double clipNorm = 1.0, IEnumerable<double>? orders = null)
    {
        if (!DifferentialPrivacyMath.IsPositiveFinite(clipNorm))
        {
            throw new ArgumentOutOfRangeException(nameof(clipNorm), "Clip norm must be positive.");
        }

        // The clip norm is the Gaussian mechanism's L2 sensitivity. It cancels out of the RDP increment
        // (sigma is proportional to it), so only its validation is kept.
        _orders = orders?.ToList() ?? DifferentialPrivacyMath.DefaultRdpOrders.ToList();
        if (_orders.Count == 0 || _orders.Any(a => !(a > 1.0) || double.IsInfinity(a)))
        {
            throw new ArgumentException("RDP orders must be finite, greater than 1 and non-empty.", nameof(orders));
        }

        _rdpTotals = new double[_orders.Count];
        _deltaTotal = 0.0;
    }

    /// <inheritdoc />
    public override void AddRound(double epsilon, double delta, double samplingRate)
    {
        DifferentialPrivacyMath.ValidateEpsilon(epsilon, nameof(epsilon));
        DifferentialPrivacyMath.ValidateDelta(delta, nameof(delta));

        if (!(samplingRate > 0.0 && samplingRate <= 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(samplingRate), "Sampling rate must be in (0, 1].");
        }

        AddRdp(_rdpTotals, GaussianRdpPerOrder(epsilon, delta), 1);
        _deltaTotal += delta;
        _rounds++;
    }

    /// <summary>
    /// The RDP of one round divided by its order: 1 / (2 z^2) for noise z times the sensitivity (Mironov 2017, Proposition 7).
    /// </summary>
    private static double GaussianRdpPerOrder(double epsilon, double delta)
    {
        double noiseMultiplier = DifferentialPrivacyMath.GaussianNoiseMultiplier(epsilon, delta);
        return 1.0 / (2.0 * noiseMultiplier * noiseMultiplier);
    }

    private void AddRdp(double[] totals, double perOrder, int rounds)
    {
        for (int i = 0; i < totals.Length; i++)
        {
            totals[i] += rounds * perOrder * _orders[i];
        }
    }

    /// <summary>
    /// Records one mechanism with pure <paramref name="epsilon"/>-differential privacy, such as Laplace noise. Its RDP of
    /// order a is at most min(epsilon, a epsilon^2 / 2) (Bun and Steinke 2016, Proposition 3.3).
    /// </summary>
    internal void AddPureRound(double epsilon)
    {
        DifferentialPrivacyMath.ValidateEpsilon(epsilon, nameof(epsilon));
        AddPureRdp(_rdpTotals, epsilon);
        _rounds++;
    }

    private void AddPureRdp(double[] totals, double epsilon)
    {
        for (int i = 0; i < totals.Length; i++)
        {
            totals[i] += Math.Min(epsilon, _orders[i] * epsilon * epsilon / 2.0);
        }
    }

    /// <summary>The epsilon at <paramref name="targetDelta"/> after one more pure mechanism, without recording it.</summary>
    internal double EpsilonAfterPure(double epsilon, double targetDelta)
    {
        var totals = (double[])_rdpTotals.Clone();
        AddPureRdp(totals, epsilon);
        return DifferentialPrivacyMath.EpsilonFromRdp(_orders, totals, targetDelta);
    }

    /// <summary>
    /// Records one Gaussian mechanism whose noise is <paramref name="noiseMultiplier"/> times its L2 sensitivity.
    /// </summary>
    internal void AddGaussian(double noiseMultiplier)
    {
        AddRdp(_rdpTotals, 1.0 / (2.0 * noiseMultiplier * noiseMultiplier), 1);
        _rounds++;
    }

    /// <summary>
    /// The epsilon at <paramref name="targetDelta"/> after <paramref name="events"/> more rounds, without recording them.
    /// </summary>
    internal double EpsilonAfter(int events, double epsilon, double delta, double targetDelta)
    {
        if (events == 0) return GetEpsilonAtDelta(targetDelta);

        var totals = (double[])_rdpTotals.Clone();
        AddRdp(totals, GaussianRdpPerOrder(epsilon, delta), events);
        return DifferentialPrivacyMath.EpsilonFromRdp(_orders, totals, targetDelta);
    }

    /// <inheritdoc />
    /// <remarks>
    /// This is the epsilon at <see cref="GetTotalDeltaConsumed"/>. Once the rounds' deltas add up to 1 or more no finite
    /// epsilon describes them, and the result is infinite; use <see cref="GetEpsilonAtDelta"/> with your own delta.
    /// </remarks>
    public override double GetTotalEpsilonConsumed()
    {
        if (_rounds == 0) return 0.0;
        return _deltaTotal > 0.0 && _deltaTotal < 1.0 ? GetEpsilonAtDelta(_deltaTotal) : double.PositiveInfinity;
    }

    /// <inheritdoc />
    public override double GetTotalDeltaConsumed() => _deltaTotal;

    /// <inheritdoc />
    public override double GetEpsilonAtDelta(double targetDelta)
    {
        DifferentialPrivacyMath.ValidateDelta(targetDelta, nameof(targetDelta));
        return _rounds == 0 ? 0.0 : DifferentialPrivacyMath.EpsilonFromRdp(_orders, _rdpTotals, targetDelta);
    }

    /// <inheritdoc />
    public override string GetAccountantName() => "RDP";
}


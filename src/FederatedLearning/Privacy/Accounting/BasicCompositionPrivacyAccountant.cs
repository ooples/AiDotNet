
using AiDotNet.Attributes;
using AiDotNet.Enums;
namespace AiDotNet.FederatedLearning.Privacy.Accounting;

/// <summary>
/// Privacy accountant using basic (naive) composition.
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> Basic composition simply adds up privacy spend across rounds:
/// - epsilon_total = sum(epsilon_round)
/// - delta_total = sum(delta_round)
/// This is simple but can be pessimistic compared to tighter accountants.
/// </remarks>
[ComponentType(ComponentType.FederatedAggregator)]
[PipelineStage(PipelineStage.Training)]
public sealed class BasicCompositionPrivacyAccountant : PrivacyAccountantBase
{
    private double _epsilonTotal;
    private double _deltaTotal;

    /// <inheritdoc />
    public override void AddRound(double epsilon, double delta, double samplingRate)
    {
        DifferentialPrivacyMath.ValidateEpsilon(epsilon, nameof(epsilon));
        DifferentialPrivacyMath.ValidateDelta(delta, nameof(delta));

        if (!(samplingRate > 0.0 && samplingRate <= 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(samplingRate), "Sampling rate must be in (0, 1].");
        }

        _epsilonTotal += epsilon;
        _deltaTotal += delta;
    }

    /// <inheritdoc />
    public override double GetTotalEpsilonConsumed() => _epsilonTotal;

    /// <inheritdoc />
    public override double GetTotalDeltaConsumed() => _deltaTotal;

    /// <inheritdoc />
    /// <remarks>Basic composition proves its epsilon only together with the delta already spent, so a smaller
    /// <paramref name="targetDelta"/> throws.</remarks>
    /// <exception cref="InvalidOperationException">More delta than <paramref name="targetDelta"/> has been spent.</exception>
    public override double GetEpsilonAtDelta(double targetDelta)
    {
        DifferentialPrivacyMath.ValidateDelta(targetDelta, nameof(targetDelta));
        if (targetDelta < _deltaTotal * (1.0 - 1e-12))
        {
            throw new InvalidOperationException(
                $"Basic composition has spent delta {_deltaTotal:R}, so it proves no epsilon at delta {targetDelta:R}. " +
                "Ask for at least the spent delta, or use the RDP accountant.");
        }

        return _epsilonTotal;
    }

    /// <summary>The total epsilon after <paramref name="events"/> more rounds, without recording them.</summary>
    internal double EpsilonAfter(int events, double epsilon) => _epsilonTotal + events * epsilon;

    /// <inheritdoc />
    public override string GetAccountantName() => "Basic";
}


namespace AiDotNet.Models.Options;

/// <summary>
/// Settings shared by the risk models that predict a value at risk with a network for tables.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> <see cref="RiskModelOptions{T}.ConfidenceLevel"/> is the share of cases whose loss should stay below
/// the prediction: 0.95 means that about 5 of 100 losses are larger. <see cref="RiskModelOptions{T}.TimeHorizon"/> says over
/// how many periods the losses you train with were measured.
/// </para>
/// </remarks>
public abstract class QuantileRiskOptions<T> : RiskModelOptions<T>
{
    /// <summary>Initializes the settings with their defaults.</summary>
    protected QuantileRiskOptions()
    {
        MaxGradNorm = 0.0;
    }

    /// <summary>Copies every setting of another instance.</summary>
    /// <param name="other">The settings to copy.</param>
    protected QuantileRiskOptions(QuantileRiskOptions<T> other) : base(other)
    {
    }

    /// <summary>The settings of the network.</summary>
    private protected abstract TabularNetworkOptions? NetworkSettings { get; }

    /// <summary>Checks these settings and those of the network.</summary>
    /// <exception cref="ArgumentException">A setting is out of its range, or two settings don't fit together.</exception>
    public void Validate()
    {
        Require(NumFeatures, nameof(NumFeatures));
        Require(TimeHorizon, nameof(TimeHorizon));
        if (!(ConfidenceLevel > 0 && ConfidenceLevel < 1))
            throw new ArgumentException($"ConfidenceLevel is {ConfidenceLevel}, but it must be between 0 and 1.");
        RequireNonNegative(MaxGradNorm, nameof(MaxGradNorm));
        if (LossFunction is not null)
            throw new ArgumentException("LossFunction must be null: only the quantile loss of ConfidenceLevel predicts a value at risk.");
        if (NetworkSettings is not { } network) throw new ArgumentException("Network is null.");
        network.Validate(NumFeatures);
    }
}

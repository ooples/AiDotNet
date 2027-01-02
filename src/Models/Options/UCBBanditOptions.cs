using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.Validation;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the UCB bandit agent.
/// </summary>
/// <typeparam name="T">Numeric type.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Controls number of arms and exploration strength in UCB.</para>
/// </remarks>
public class UCBBanditOptions<T> : ReinforcementLearningOptions<T>
{
    /// <summary>Creates options with the default values.</summary>
    public UCBBanditOptions()
    {
    }

    /// <summary>Creates a copy of another options instance.</summary>
    /// <param name="other">The options to copy.</param>
    public UCBBanditOptions(UCBBanditOptions<T> other)
    {
        Guard.NotNull(other);

        NumArms = other.NumArms;
        ExplorationParameter = other.ExplorationParameter;

        // Copy base class properties
        LearningRate = other.LearningRate;
        DiscountFactor = other.DiscountFactor;
        LossFunction = other.LossFunction;
        BatchSize = other.BatchSize;
        ReplayBufferSize = other.ReplayBufferSize;
        TargetUpdateFrequency = other.TargetUpdateFrequency;
        UsePrioritizedReplay = other.UsePrioritizedReplay;
        EpsilonStart = other.EpsilonStart;
        EpsilonEnd = other.EpsilonEnd;
        EpsilonDecay = other.EpsilonDecay;
        WarmupSteps = other.WarmupSteps;
        MaxGradientNorm = other.MaxGradientNorm;
        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
    }

    /// <summary>Number of bandit arms.</summary>
    /// <value>Default: 10.</value>
    public int NumArms { get; init; } = 10;

    /// <summary>Exploration coefficient (UCB c parameter).</summary>
    /// <value>Default: 2.0.</value>
    public double ExplorationParameter { get; init; } = 2.0;
}

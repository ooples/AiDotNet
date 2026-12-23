namespace AiDotNet.Models.Options;

/// <summary>Options of <c>PolicyIterationAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class PolicyIterationOptions<T> : EpsilonGreedyTabularOptions<T>
{
    /// <summary>
    /// The largest number of evaluation sweeps before the policy is improved. Default 1000. A low number, such as 10, gives
    /// modified policy iteration (Puterman &amp; Shin 1978), which reaches the same policy with less work per improvement.
    /// </summary>
    public int MaxEvaluationIterations { get; init; } = 1000;

    /// <summary>The largest number of policy improvements each time the agent plans. Default 1000.</summary>
    public int MaxPolicyImprovements { get; init; } = 1000;

    /// <summary>The values count as settled when none changes by this much in a sweep. Default 1e-6.</summary>
    public double Theta { get; init; } = 1e-6;
}

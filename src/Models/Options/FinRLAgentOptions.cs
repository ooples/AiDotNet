namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the FinRL unified trading agent.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> FinRL is a unified framework that can switch between
/// multiple RL algorithms (DQN, PPO, A2C, SAC). These options extend the base
/// trading agent options with algorithm selection and unified configuration.
/// </para>
/// </remarks>
public class FinRLAgentOptions<T> : TradingAgentOptions<T>
{
    /// <summary>Creates options with the default values.</summary>
    [System.Diagnostics.CodeAnalysis.SetsRequiredMembers]
    public FinRLAgentOptions() { }

    /// <summary>Creates a copy of another options instance.</summary>
    /// <param name="other">The options to copy.</param>
    [System.Diagnostics.CodeAnalysis.SetsRequiredMembers]
    public FinRLAgentOptions(FinRLAgentOptions<T> other) : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        // FinRL adds no options of its own: the algorithm is chosen by the FinRLAgent constructor. The former
        // AutoSelectAlgorithm and UseEnsemble flags were never read by any code path and were removed (#3004).
    }
}

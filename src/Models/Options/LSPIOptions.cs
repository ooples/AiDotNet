namespace AiDotNet.Models.Options;

/// <summary>Options of <c>LSPIAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class LSPIOptions<T> : EpsilonGreedyLinearOptions<T>
{
    /// <summary>The ridge term lambda added to the diagonal of the system, zero or more. Default 0.01.</summary>
    public double RegularizationParam { get; init; } = 0.01;

    /// <summary>The largest number of policy iterations each time the agent trains. Default 20.</summary>
    public int MaxIterations { get; init; } = 20;

    /// <summary>The policy counts as settled when the weights change by less than this (their norm). Default 0.01.</summary>
    /// <remarks>LSPI may also go back and forth between policies; <see cref="MaxIterations"/> then ends the search.</remarks>
    public double ConvergenceThreshold { get; init; } = 0.01;

    /// <summary>The number of steps that are kept, the newest ones, or null to keep all. Default null.</summary>
    public int? MaxSamples { get; init; }
}

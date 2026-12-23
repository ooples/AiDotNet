namespace AiDotNet.Models.Options;

/// <summary>Options of <c>ValueIterationAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class ValueIterationOptions<T> : EpsilonGreedyTabularOptions<T>
{
    /// <summary>The largest number of sweeps over the states each time the agent plans. Default 1000.</summary>
    public int MaxIterations { get; init; } = 1000;

    /// <summary>The values count as settled when none changes by this much in a sweep. Default 1e-6.</summary>
    public double Theta { get; init; } = 1e-6;
}

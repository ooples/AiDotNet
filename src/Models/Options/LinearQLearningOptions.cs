namespace AiDotNet.Models.Options;

/// <summary>Options of <c>LinearQLearningAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class LinearQLearningOptions<T> : EpsilonGreedyLinearOptions<T>
{
    /// <summary>The step size alpha, above 0 and at most 1. Default 0.01.</summary>
    public double LearningRate { get; init; } = 0.01;
}

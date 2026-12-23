namespace AiDotNet.Models.Options;

/// <summary>Options of <c>PrioritizedSweepingAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class PrioritizedSweepingOptions<T> : TabularControlOptions<T>
{
    /// <summary>The number of updates from the learned model after every real step. Default 50.</summary>
    public int PlanningSteps { get; init; } = 50;

    /// <summary>A state-action pair is queued for an update when its value would change by more than this. Default 0.01.</summary>
    public double PriorityThreshold { get; init; } = 0.01;
}

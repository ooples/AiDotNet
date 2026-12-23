namespace AiDotNet.Models.Options;

/// <summary>Options of <c>DynaQAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class DynaQOptions<T> : TabularControlOptions<T>
{
    /// <summary>The number of updates from the learned model after every real step. Default 50.</summary>
    public int PlanningSteps { get; init; } = 50;
}

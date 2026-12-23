namespace AiDotNet.Models.Options;

/// <summary>Options of <c>DynaQPlusAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class DynaQPlusOptions<T> : TabularControlOptions<T>
{
    /// <summary>The number of updates from the learned model after every real step. Default 50.</summary>
    public int PlanningSteps { get; init; } = 50;

    /// <summary>
    /// The size kappa of the bonus kappa * sqrt(steps since the action was last tried) in planning. Default 0.001.
    /// </summary>
    public double Kappa { get; init; } = 0.001;

    /// <summary>
    /// Whether planning also considers actions that were never tried in a state, as leading back to it with reward 0.
    /// Default true, as in Sutton &amp; Barto (2018), Section 8.3.
    /// </summary>
    public bool PlanUntriedActions { get; init; } = true;
}

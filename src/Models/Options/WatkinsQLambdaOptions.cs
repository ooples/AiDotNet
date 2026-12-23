namespace AiDotNet.Models.Options;

/// <summary>Options of <c>WatkinsQLambdaAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class WatkinsQLambdaOptions<T> : TabularControlOptions<T>
{
    /// <summary>
    /// The trace decay lambda, from 0 (only the last step learns from an error) to 1 (all steps before it do, faded by the
    /// discount factor only). Default 0.9.
    /// </summary>
    public double Lambda { get; init; } = 0.9;

    /// <summary>How a trace grows when its state-action pair is visited again. Default: accumulating.</summary>
    public EligibilityTraceType TraceType { get; init; } = EligibilityTraceType.Accumulating;

    /// <summary>
    /// Whether the traces are cleared when an exploratory action is taken. Default true, as in Watkins (1989). False gives
    /// naive Q(lambda) (Sutton &amp; Barto 1998, Section 7.6), which passes errors back further but also credits earlier
    /// steps with what exploratory actions led to.
    /// </summary>
    public bool CutTracesOnExploration { get; init; } = true;
}

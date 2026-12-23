using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>
/// Base of the tabular agents that pass each error back to the state-action pairs visited before it, by a trace that
/// fades by gamma times lambda per step.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract partial class EligibilityTraceAgentBase<T> : QTableAgentBase<T>
{
    // A trace this small no longer changes a double-precision value.
    private const double Faded = 1e-18;

    private readonly double _decay;
    private readonly int _traceType;
    private List<int> _tracedRows = new();

    private protected EligibilityTraceAgentBase(TabularControlOptions<T> options, double lambda, EligibilityTraceType traces)
        : base(options, Exploration(options), options.LearningRate, extrasPerAction: 1)
    {
        _decay = Gamma * Fraction(lambda, "Lambda");
        _traceType = (int)traces;
    }

    /// <summary>Marks a visit, then passes the error to every traced pair and fades the traces.</summary>
    private protected void BackUp(int row, int action, double error)
    {
        var visited = Table.Extras(row);
        if (IndexOfNonZero(visited) < 0) _tracedRows.Add(row);
        visited[action] = (EligibilityTraceType)_traceType switch
        {
            EligibilityTraceType.Replacing => 1.0,
            EligibilityTraceType.Dutch => (1.0 - StepSize) * visited[action] + 1.0,
            _ => visited[action] + 1.0,
        };

        int kept = 0;
        for (int i = 0; i < _tracedRows.Count; i++)
        {
            int traced = _tracedRows[i];
            var traces = Table.Extras(traced);
            Table.AddScaled(traced, traces, StepSize * error);
            for (int a = 0; a < traces.Length; a++)
            {
                double faded = _decay * traces[a];
                traces[a] = faded < Faded ? 0.0 : faded;
            }

            if (IndexOfNonZero(traces) >= 0) _tracedRows[kept++] = traced;
        }

        _tracedRows.RemoveRange(kept, _tracedRows.Count - kept);
        RecordUpdate(error);
    }

    private static int IndexOfNonZero(ReadOnlySpan<double> values)
    {
        for (int i = 0; i < values.Length; i++)
            if (values[i] != 0.0) return i;
        return -1;
    }

    /// <summary>Forgets which pairs came before.</summary>
    private protected void ClearTraces()
    {
        foreach (int row in _tracedRows) Table.Extras(row).Clear();
        _tracedRows.Clear();
    }
}

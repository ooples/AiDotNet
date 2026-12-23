using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>
/// Base of the tabular agents that learn a model of the environment and update their values from it between real steps.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// The model keeps the last outcome of every state-action pair, as in Sutton &amp; Barto (2018), Sections 8.2 to 8.4. That
/// is exact for an environment in which the same action in the same state always has the same outcome. For a random
/// environment, <see cref="DynamicProgramming.ValueIterationAgent{T}"/> learns the probabilities.
/// </remarks>
public abstract partial class PlanningAgentBase<T> : QTableAgentBase<T>
{
    /// <summary>The columns per action: where it led (row, or -1), its reward, and 1 once it has been tried.</summary>
    private protected const int ModelColumns = 3;

    private List<int> _seen = new(); // the states in which an action has been tried

    private protected PlanningAgentBase(TabularControlOptions<T> options, int planningSteps, int extrasPerAction = 0)
        : base(options, Exploration(options), options.LearningRate, extrasPerAction: ModelColumns + extrasPerAction)
        => PlanningSteps = planningSteps >= 0
            ? planningSteps
            : throw new ArgumentOutOfRangeException(nameof(planningSteps), planningSteps, "PlanningSteps cannot be negative.");

    /// <summary>The number of updates from the model per real step.</summary>
    private protected int PlanningSteps { get; }

    /// <summary>One of the columns kept per action, for all actions of a row.</summary>
    private protected Span<double> Column(int row, int column) => Table.Extras(row).Slice(column * Actions, Actions);

    /// <summary>Whether the action has been tried in the state.</summary>
    private protected bool IsTried(int row, int action) => Column(row, 2)[action] > 0.0;

    /// <summary>The row the model says an action leads to, or -1 for the end of the episode.</summary>
    private protected int Successor(int row, int action) => (int)Column(row, 0)[action];

    /// <summary>Stores what an action led to.</summary>
    private protected void SetOutcome(int row, int action, double reward, int nextRow)
    {
        if (TriedCount(row) == 0) _seen.Add(row);
        Column(row, 0)[action] = nextRow;
        Column(row, 1)[action] = reward;
        Column(row, 2)[action] = 1.0;
    }

    private int TriedCount(int row)
    {
        int count = 0;
        foreach (double tried in Column(row, 2))
            if (tried > 0.0) count++;
        return count;
    }

    /// <summary>A random state in which an action has been tried.</summary>
    private protected int RandomSeenRow() => _seen[Random.Next(_seen.Count)];

    /// <summary>A random action among those tried in a state.</summary>
    private protected int RandomTriedAction(int row)
    {
        int skip = Random.Next(TriedCount(row)), action = 0;
        while (!IsTried(row, action) || skip-- > 0) action++;
        return action;
    }

    /// <summary>The value the model gives an action that has been tried.</summary>
    private protected double ModelValue(int row, int action)
        => Column(row, 1)[action] + Gamma * MaxValue(Successor(row, action));
}

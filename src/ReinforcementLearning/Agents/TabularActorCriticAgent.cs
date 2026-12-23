using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.AdvancedRL;

/// <summary>
/// Tabular Actor-Critic agent combining policy and value learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Actor-Critic has two components working together:
/// the Actor (decides which action to take) and the Critic (evaluates how good the action was).
/// The Critic provides feedback to help the Actor improve, like a coach watching a player.
/// This tabular version stores both policy preferences and value estimates in tables.
/// It combines the benefits of policy-based methods (can learn stochastic policies) with
/// value-based methods (lower variance updates).</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a tabular Actor-Critic agent with separate policy and value tables
/// var options = new TabularActorCriticOptions&lt;double&gt; { StateSize = 4, ActionSize = 2, ActorLearningRate = 0.01 };
/// var agent = new TabularActorCriticAgent&lt;double&gt;(options);
///
/// // Select an action using the softmax actor policy
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Reinforcement Learning: An Introduction",
    "https://incompleteideas.net/book/the-book-2nd.html",
    Year = 2018,
    Authors = "Sutton, R. S. & Barto, A. G.")]
public partial class TabularActorCriticAgent<T> : TabularAgentBase<T>
{
    private readonly double _actorStep, _criticStep;
    private readonly bool _discountsActor;
    private double _actorWeight = 1.0; // gamma^t, at step t of the episode

    /// <summary>Creates an agent with default options.</summary>
    public TabularActorCriticAgent() : this(new TabularActorCriticOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public TabularActorCriticAgent(TabularActorCriticOptions<T> options)
        : base(options, values: (options ?? throw new ArgumentNullException(nameof(options))).ActionSize + 1, extras: 0)
    {
        _actorStep = Rate(options.ActorLearningRate, nameof(options.ActorLearningRate));
        _criticStep = Rate(options.CriticLearningRate, nameof(options.CriticLearningRate));
        _discountsActor = options.DiscountActorUpdates;
        LearningRate = NumOps.FromDouble(_actorStep);
    }

    // A row holds the preference of every action, then the value of the state.
    private double[] Probabilities(int row)
    {
        var result = new double[Actions];
        if (row < 0) return result.Select(_ => 1.0 / result.Length).ToArray();
        var preferences = Table.Values(row).Slice(0, Actions);
        double highest = preferences[0], sum = 0.0;
        foreach (double preference in preferences) highest = Math.Max(highest, preference);
        for (int a = 0; a < result.Length; a++) sum += result[a] = Math.Exp(preferences[a] - highest);
        for (int a = 0; a < result.Length; a++) result[a] /= sum;
        return result;
    }

    private double StateValue(int row) => row < 0 ? 0.0 : Table.Values(row)[Actions];

    /// <summary>The learned preference of an action.</summary>
    internal double Preference(Vector<T> state, int action) => Table.Find(state) is >= 0 and int row ? Table.Values(row)[action] : 0.0;

    /// <summary>The learned value of a state.</summary>
    internal double StateValue(Vector<T> state) => StateValue(Table.Find(state));

    private protected override int ChooseAction(Vector<T> state, bool training)
    {
        var probabilities = Probabilities(Table.Find(state));
        return training
            ? RLTensorOps.SampleFromCdf(new Vector<double>(probabilities), Random.NextDouble(), Actions - 1)
            : Best(probabilities, training: false);
    }

    // One-step actor-critic with a softmax policy (Sutton & Barto 2018, Section 13.5): the gradient of ln pi(a|s) with
    // respect to the preference of b is 1{a = b} - pi(b|s).
    private protected override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        int row = Table.GetOrAdd(state), next = terminated ? -1 : Table.GetOrAdd(nextState);
        double value = StateValue(row), error = reward + Gamma * StateValue(next) - value;
        var gradient = Probabilities(row);
        for (int b = 0; b < gradient.Length; b++) gradient[b] = (b == action ? 1.0 : 0.0) - gradient[b];

        Table.Store(row, Actions, value + _criticStep * error);
        Table.AddScaled(row, gradient, _actorStep * _actorWeight * error);
        RecordUpdate(error);
        if (terminated || truncated) _actorWeight = 1.0;
        else if (_discountsActor) _actorWeight *= Gamma;
    }

    /// <inheritdoc/>
    public override void ResetEpisode()
    {
        base.ResetEpisode();
        _actorWeight = 1.0;
    }
}

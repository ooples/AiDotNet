using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.DynamicProgramming;

/// <summary>
/// Policy Iteration agent for reinforcement learning using dynamic programming.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Policy Iteration alternates between policy evaluation and policy improvement
/// until convergence to the optimal policy.</para>
/// <para><b>For Beginners:</b> Policy Iteration works in two repeating steps:
/// 1) Evaluate: calculate how good the current strategy is for every state
/// 2) Improve: update the strategy to be greedy with respect to the evaluation
/// These steps repeat until the strategy stops changing (convergence). It requires a
/// model of the environment (transition probabilities and rewards), which the agent learns from the
/// steps that are stored, and works best for small environments like grid worlds or simple games.
/// A low limit on the evaluation sweeps gives modified policy iteration (Puterman &amp; Shin 1978).</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Policy Iteration agent for environments with known dynamics
/// var options = new PolicyIterationOptions&lt;double&gt; { StateSize = 4, ActionSize = 2 };
/// var agent = new PolicyIterationAgent&lt;double&gt;(options);
///
/// // Select an action using the current policy
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Reinforcement Learning: An Introduction",
    "https://incompleteideas.net/book/the-book-2nd.html",
    Year = 2018,
    Authors = "Sutton, R. S. & Barto, A. G.")]
public partial class PolicyIterationAgent<T> : DynamicProgrammingAgentBase<T>
{
    // A new action must be better by more than rounding, or equal actions would take turns forever.
    private const double Tolerance = 1e-12;

    private readonly int _maxSweeps, _maxImprovements;

    /// <summary>Creates an agent with default options.</summary>
    public PolicyIterationAgent() : this(new PolicyIterationOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public PolicyIterationAgent(PolicyIterationOptions<T> options)
        : base(options, (options ?? throw new ArgumentNullException(nameof(options))).Theta)
    {
        _maxSweeps = Positive(options.MaxEvaluationIterations, nameof(options.MaxEvaluationIterations));
        _maxImprovements = Positive(options.MaxPolicyImprovements, nameof(options.MaxPolicyImprovements));
    }

    // The policy's action in a state, or -1 where nothing has been tried. The table keeps it with one added, so that a new
    // row says -1.
    private int PolicyOf(int row) => (int)Table.Extras(row)[0] - 1;

    private protected override int ChooseAction(Vector<T> state, bool training)
    {
        int row = Table.Find(state), action = row < 0 ? -1 : PolicyOf(row);
        if (action < 0 && row >= 0) action = BestTried(row, training).Action;
        return action >= 0 ? action : training ? Random.Next(Actions) : 0;
    }

    // Sutton & Barto (2018), Section 4.3. With a low sweep limit this is modified policy iteration (Puterman & Shin 1978).
    // A policy that no longer changes only ends the search once its values have settled: before that, better values could
    // still change it.
    private protected override bool Solve()
    {
        Improve();
        for (int round = 0; round < _maxImprovements; round++)
        {
            double change = double.PositiveInfinity;
            for (int sweep = 0; sweep < _maxSweeps && !(change < Theta); sweep++)
                change = Sweep(
                    row => PolicyOf(row) is >= 0 and int action ? ModelValue(row, action) : null, record: round == 0 && sweep == 0);
            if (!Improve() && change < Theta) return true;
        }

        return false;
    }

    /// <summary>Makes the policy greedy for the values. Returns whether it changed.</summary>
    private bool Improve()
    {
        bool changed = false;
        for (int row = 0; row < Table.Count; row++)
        {
            var (best, value) = BestTried(row);
            int current = PolicyOf(row);
            if (best < 0 || best == current) continue;
            if (current >= 0 && ModelValue(row, current) is double present
                && value <= present + Tolerance * Math.Max(1.0, Math.Abs(present))) continue;
            Table.Extras(row)[0] = best + 1;
            changed = true;
        }

        return changed;
    }

    /// <inheritdoc/>
    protected override void OnParametersRestored()
    {
        base.OnParametersRestored();
        if (!RestoringSavedState) Improve(); // new values: the policy follows them
    }
}

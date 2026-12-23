using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.MonteCarlo;

/// <summary>
/// Off-Policy Monte Carlo Control agent with weighted importance sampling.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Off-Policy MC uses importance sampling to learn an optimal policy (target)
/// while following a different exploratory policy (behavior).</para>
/// <para><b>For Beginners:</b> Off-policy MC learns the best strategy by watching someone
/// else play (the behavior policy), then correcting for the difference using importance
/// sampling weights. This is like learning optimal chess strategy by studying games played
/// by beginners, adjusting for their suboptimal moves. The advantage is you can reuse old
/// data collected under any policy, but importance sampling can introduce high variance.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create an off-policy Monte Carlo agent with importance sampling
/// var options = new OffPolicyMonteCarloOptions&lt;double&gt; { StateSize = 4, ActionSize = 2 };
/// var agent = new OffPolicyMonteCarloAgent&lt;double&gt;(options);
///
/// // Select an action using the behavior policy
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
public partial class OffPolicyMonteCarloAgent<T> : MonteCarloAgentBase<T>
{
    private List<double> _behaviour = new(); // the probability with which each action of the episode was chosen

    /// <summary>Creates an agent with default options.</summary>
    public OffPolicyMonteCarloAgent() : this(new OffPolicyMonteCarloOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public OffPolicyMonteCarloAgent(OffPolicyMonteCarloOptions<T> options)
        : base(options, (Rate((options ?? throw new ArgumentNullException(nameof(options))).BehaviorEpsilon, "BehaviorEpsilon"),
            options.BehaviorEpsilon, 1.0), options.TruncatedEpisodes)
    {
    }

    /// <inheritdoc/>
    internal override bool NeedsItsOwnExploration => true;

    // The policy that is learned is the greedy one.
    private protected override double ValueAfterCut(int row) => MaxValue(row);

    // Nothing is learned during an episode, so the values are still those the action was chosen by.
    private protected override void OnStep(int row, int action)
    {
        var values = Table.Values(row);
        double best = MaxValue(row), epsilon = Epsilon;
        int ties = 0;
        foreach (double value in values)
            if (value == best) ties++;
        _behaviour.Add(epsilon / Actions + (values[action] == best ? (1.0 - epsilon) / ties : 0.0));
    }

    // Off-policy control with weighted importance sampling (Sutton & Barto 2018, Section 5.7).
    private protected override void LearnEpisode(List<int> rows, List<int> actions, List<double> rewards, double valueAfter)
    {
        double value = valueAfter, weight = 1.0;
        for (int t = rows.Count - 1; t >= 0; t--)
        {
            value = rewards[t] + Gamma * value;
            double total = Table.Extras(rows[t])[actions[t]] += weight;
            MoveTowards(rows[t], actions[t], value, weight / total);
            if (Best(Table.Values(rows[t]), training: false) != actions[t]) return;
            weight /= _behaviour[t];
        }
    }

    private protected override void Clear()
    {
        base.Clear();
        _behaviour.Clear();
    }
}

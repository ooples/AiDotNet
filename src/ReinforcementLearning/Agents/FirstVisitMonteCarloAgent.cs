using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.MonteCarlo;

/// <summary>
/// First-Visit Monte Carlo agent for episodic tasks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// First-Visit MC estimates value functions by averaging returns following
/// the first visit to each state in an episode.
/// </para>
/// <para><b>For Beginners:</b>
/// Monte Carlo methods learn from complete episodes. They wait until the
/// episode ends, then update Q-values based on the actual returns received.
///
/// Unlike TD methods (Q-Learning, SARSA), MC methods:
/// - **Wait for episode completion**: No bootstrapping
/// - **Use actual returns**: Not estimates
/// - **Model-free**: Don't need environment dynamics
/// - **First-visit**: Only count first occurrence of state-action
///
/// Perfect for: Episodic tasks (games with clear endings)
/// Not good for: Continuing tasks (no episode end)
///
/// Famous for: Foundation of RL, unbiased estimates
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a First-Visit Monte Carlo agent for episodic tasks
/// var options = new MonteCarloOptions&lt;double&gt; { StateSize = 4, ActionSize = 2 };
/// var agent = new FirstVisitMonteCarloAgent&lt;double&gt;(options);
///
/// // Select an action using epsilon-greedy over learned Q-values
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
public partial class FirstVisitMonteCarloAgent<T> : MonteCarloAgentBase<T>
{
    /// <summary>Creates an agent with default options.</summary>
    public FirstVisitMonteCarloAgent() : this(new MonteCarloOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public FirstVisitMonteCarloAgent(MonteCarloOptions<T> options)
        : base(options, Exploration(options), options.TruncatedEpisodes)
    {
    }

    // Epsilon-soft on-policy control (Sutton & Barto 2018, Section 5.4), averaging the return after the first visit of a pair.
    private protected override void LearnEpisode(List<int> rows, List<int> actions, List<double> rewards, double valueAfter)
        => AverageReturns(rows, actions, rewards, valueAfter, firstVisitOnly: true);
}

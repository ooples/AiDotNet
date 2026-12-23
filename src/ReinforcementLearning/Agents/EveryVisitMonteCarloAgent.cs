using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.MonteCarlo;

/// <summary>
/// Every-Visit Monte Carlo agent that updates all visits to states in an episode.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Every-Visit Monte Carlo learns by playing complete episodes
/// (from start to finish) and then averaging the total reward received. Unlike First-Visit MC
/// which only counts the first time a state is seen, this counts every visit. Think of it
/// like a student who reviews every practice problem, not just the first attempt. This gives
/// more data points per episode but with potentially correlated samples. Good for episodic
/// tasks like board games where you learn from complete games.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create an Every-Visit Monte Carlo agent for episodic tasks
/// var options = new MonteCarloOptions&lt;double&gt; { StateSize = 4, ActionSize = 2 };
/// var agent = new EveryVisitMonteCarloAgent&lt;double&gt;(options);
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
public partial class EveryVisitMonteCarloAgent<T> : MonteCarloAgentBase<T>
{
    /// <summary>Creates an agent with default options.</summary>
    public EveryVisitMonteCarloAgent() : this(new MonteCarloOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public EveryVisitMonteCarloAgent(MonteCarloOptions<T> options)
        : base(options, Exploration(options), options.TruncatedEpisodes)
    {
    }

    // Epsilon-soft on-policy control (Sutton & Barto 2018, Section 5.4), averaging the return after every visit of a pair.
    private protected override void LearnEpisode(List<int> rows, List<int> actions, List<double> rewards, double valueAfter)
        => AverageReturns(rows, actions, rewards, valueAfter, firstVisitOnly: false);
}

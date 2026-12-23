using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.MonteCarlo;

/// <summary>
/// Monte Carlo Exploring Starts agent for reinforcement learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Monte Carlo ES ensures exploration by starting each episode from a randomly
/// chosen state-action pair, then following the greedy policy thereafter.</para>
/// <para><b>For Beginners:</b> the first action of every episode is random, and after that the agent picks the best
/// action it knows. The state an episode starts in is up to the environment. Every state-action pair is only tried again
/// and again if the environment can start in every state; with a fixed starting state, prefer
/// <see cref="FirstVisitMonteCarloAgent{T}"/>.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Monte Carlo Exploring Starts agent
/// var options = new MonteCarloExploringStartsOptions&lt;double&gt; { StateSize = 4, ActionSize = 2 };
/// var agent = new MonteCarloExploringStartsAgent&lt;double&gt;(options);
///
/// // Select an action (random on first step, greedy thereafter)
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
public partial class MonteCarloExploringStartsAgent<T> : MonteCarloAgentBase<T>
{
    /// <summary>Creates an agent with default options.</summary>
    public MonteCarloExploringStartsAgent() : this(new MonteCarloExploringStartsOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public MonteCarloExploringStartsAgent(MonteCarloExploringStartsOptions<T> options)
        : base(options, epsilon: null, (options ?? throw new ArgumentNullException(nameof(options))).TruncatedEpisodes)
    {
    }

    /// <inheritdoc/>
    internal override bool NeedsItsOwnExploration => true;

    private protected override double ValueAfterCut(int row) => MaxValue(row);

    // The first action of an episode is random, the others are greedy (Sutton & Barto 2018, Section 5.3).
    private protected override int ChooseAction(Vector<T> state, bool training)
        => training && EpisodeLength == 0 ? Random.Next(Actions) : base.ChooseAction(state, training);

    private protected override void LearnEpisode(List<int> rows, List<int> actions, List<double> rewards, double valueAfter)
        => AverageReturns(rows, actions, rewards, valueAfter, firstVisitOnly: true);
}

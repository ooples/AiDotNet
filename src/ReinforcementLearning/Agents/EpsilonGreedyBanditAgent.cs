using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.Bandits;

/// <summary>
/// Epsilon-Greedy Multi-Armed Bandit agent.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The epsilon-greedy bandit is the simplest exploration strategy.
/// Imagine choosing between multiple slot machines (arms) at a casino. Most of the time
/// (1-epsilon), you pick the machine that has paid the best so far (exploit). But sometimes
/// (epsilon%), you pick a random machine to discover if there is something better (explore).
/// Common starting epsilon is 0.1 (10% exploration). Used in A/B testing and ad selection.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create an epsilon-greedy bandit agent for multi-armed bandit problems
/// var options = new EpsilonGreedyBanditOptions&lt;double&gt; { NumArms = 10, Epsilon = 0.1 };
/// var agent = new EpsilonGreedyBanditAgent&lt;double&gt;(options);
///
/// // Select an arm to pull
/// var state = new Vector&lt;double&gt;(new double[] { 1.0 });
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
public partial class EpsilonGreedyBanditAgent<T> : SampleAverageBanditAgentBase<T>
{
    /// <summary>Creates an agent with default options.</summary>
    public EpsilonGreedyBanditAgent() : this(new EpsilonGreedyBanditOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public EpsilonGreedyBanditAgent(EpsilonGreedyBanditOptions<T> options)
        : base(options, (options ?? throw new ArgumentNullException(nameof(options))).Epsilon)
    {
    }
}

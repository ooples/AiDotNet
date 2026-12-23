using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.Bandits;

/// <summary>
/// Upper Confidence Bound (UCB) Multi-Armed Bandit agent.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> UCB balances exploration and exploitation mathematically.
/// For each action, it calculates an optimistic estimate: average reward + confidence bonus.
/// The confidence bonus is larger for actions tried fewer times, ensuring under-explored
/// actions get a fair chance. Think of it as "optimism in the face of uncertainty" - if you
/// are not sure about an action, assume it could be great until proven otherwise. No epsilon
/// parameter needed; exploration happens automatically.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a UCB bandit agent for optimistic exploration
/// var options = new UCBBanditOptions&lt;double&gt; { NumArms = 10, ExplorationParameter = 2.0 };
/// var agent = new UCBBanditAgent&lt;double&gt;(options);
///
/// // Select an arm using upper confidence bound
/// var state = new Vector&lt;double&gt;(new double[] { 1.0 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Finite-time Analysis of the Multiarmed Bandit Problem",
    "https://doi.org/10.1023/A:1013689704352",
    Year = 2002,
    Authors = "Auer, P., Cesa-Bianchi, N., & Fischer, P.")]
public partial class UCBBanditAgent<T> : SampleAverageBanditAgentBase<T>
{
    private readonly double _exploration;

    /// <summary>Creates an agent with default options.</summary>
    public UCBBanditAgent() : this(new UCBBanditOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public UCBBanditAgent(UCBBanditOptions<T> options) : base(options)
        => _exploration = options.ExplorationParameter >= 0.0
            ? options.ExplorationParameter
            : throw new ArgumentOutOfRangeException(nameof(options), options.ExplorationParameter, "ExplorationParameter cannot be negative.");

    // An arm never pulled comes first; then the highest mean + c sqrt(ln t / pulls), where t counts the pull to be made
    // (Sutton & Barto 2018, eq. 2.10).
    private protected override int ChooseAction(Vector<T> state, bool training)
    {
        if (!training) return base.ChooseAction(state, training);
        double time = 1.0;
        foreach (double pulls in Pulls) time += pulls;
        var bounds = Means.ToArray();
        for (int arm = 0; arm < bounds.Length; arm++)
            bounds[arm] = Pulls[arm] == 0.0 ? double.PositiveInfinity : bounds[arm] + _exploration * Math.Sqrt(Math.Log(time) / Pulls[arm]);
        return Best(bounds, training);
    }
}

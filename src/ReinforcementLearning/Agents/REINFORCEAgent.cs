using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Training;

namespace AiDotNet.ReinforcementLearning.Agents.REINFORCE;

/// <summary>
/// REINFORCE (Williams, 1992): after every episode, each action taken becomes more or less likely in proportion to the
/// discounted reward that followed it.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> The agent plays a whole game, looks at how much reward came after each move, and repeats
/// the moves that were followed by a lot of it.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <example>
/// <code>
/// var agent = new REINFORCEAgent&lt;double&gt;(new REINFORCEOptions&lt;double&gt; { StateSize = 4, ActionSize = 2 });
/// Vector&lt;double&gt; action = agent.SelectAction(state);
/// agent.StoreExperience(state, action, reward, nextState, done);
/// agent.Train(); // learns once the episode has ended
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning",
    "https://link.springer.com/article/10.1007/BF00992696",
    Year = 1992,
    Authors = "Williams, R. J.")]
public partial class REINFORCEAgent<T> : OnPolicyAgentBase<T>
{
    private readonly REINFORCEOptions<T> _options;

    /// <summary>Initializes an agent for four state values and two actions.</summary>
    public REINFORCEAgent() : this(new REINFORCEOptions<T>())
    {
    }

    /// <summary>Initializes an agent.</summary>
    /// <param name="options">The network sizes and training settings.</param>
    public REINFORCEAgent(REINFORCEOptions<T> options)
        : base(options, hasValueNetwork: options is { UseBaseline: true })
    {
        _options = options;
    }

    /// <inheritdoc/>
    internal override LearningSchedule Learning => new(LearningUnit.Episode, _options.StepsPerUpdate);

    /// <summary>The training loop ends with an episode, so whatever is left consists of whole episodes.</summary>
    internal override T LearnFromRemaining() => CollectedSteps == 0 ? NumOps.Zero : LearnFromCollected();

    /// <summary>PyTorch's default, which its REINFORCE example uses.</summary>
    private protected override double AdamEpsilon => 1e-8;

    /// <summary>
    /// The objective is the mean over all steps. Steps per episode times that is the sum over the steps of an episode,
    /// averaged over the episodes. The factor travels with the data because it can change while the batch keeps its size.
    /// </summary>
    private protected override Vector<T> WeightAdvantages(Vector<T> advantages, PolicyRollout<T> rollout)
        => _options.SumOverSteps
            ? Engine.Multiply(advantages, NumOps.FromDouble((double)rollout.Count / rollout.Episodes))
            : advantages;
}

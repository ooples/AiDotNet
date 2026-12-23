using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.NStepQLearning;

/// <summary>
/// N-step Q-Learning agent using multi-step off-policy returns.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> N-step Q-Learning extends regular Q-Learning by looking ahead
/// n steps before bootstrapping. Regular Q-Learning updates based on the very next reward,
/// while n-step looks at n future rewards. This propagates information faster (like seeing
/// further down a road before deciding which way to turn). The trade-off: higher n means
/// faster learning but more variance. Common values are n=3 to n=10.</para>
/// <para>
/// The target is r1 + gamma r2 + ... + gamma^n max Q(s_n, .), as in Mnih et al. (2016), Section 4. The rewards come from
/// the exploring policy and are not corrected for that, so with n above 1 the values are those of a policy between the
/// exploring and the greedy one.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an n-step Q-Learning agent for faster reward propagation
/// var options = new NStepQLearningOptions&lt;double&gt; { NSteps = 5, StateSize = 4, ActionSize = 2 };
/// var agent = new NStepQLearningAgent&lt;double&gt;(options);
///
/// // Select an action using epsilon-greedy over Q-values
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Asynchronous Methods for Deep Reinforcement Learning",
    "https://arxiv.org/abs/1602.01783",
    Year = 2016,
    Authors = "Mnih, V., Badia, A. P., Mirza, M., Graves, A., Lillicrap, T., Harley, T., Silver, D., & Kavukcuoglu, K.")]
public partial class NStepQLearningAgent<T> : NStepAgentBase<T>
{
    /// <summary>Creates an agent with default options.</summary>
    public NStepQLearningAgent() : this(new NStepQLearningOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public NStepQLearningAgent(NStepQLearningOptions<T> options)
        : base(options, (options ?? throw new ArgumentNullException(nameof(options))).NSteps)
    {
    }

    private protected override bool UsesActionTaken => false;
}

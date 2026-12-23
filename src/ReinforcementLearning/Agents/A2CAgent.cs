using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.A2C;

/// <summary>
/// Advantage actor-critic, the synchronous form of A3C (Mnih et al., 2016): every few steps the policy moves towards the
/// actions that did better than the value network expected.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> One network acts, the other judges. When an action turns out better than the judge
/// expected, the acting network becomes more likely to choose it again.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <example>
/// <code>
/// var agent = new A2CAgent&lt;double&gt;(new A2COptions&lt;double&gt; { StateSize = 4, ActionSize = 2 });
/// Vector&lt;double&gt; action = agent.SelectAction(state);
/// agent.StoreExperience(state, action, reward, nextState, done);
/// agent.Train();
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Asynchronous Methods for Deep Reinforcement Learning",
    "https://arxiv.org/abs/1602.01783",
    Year = 2016,
    Authors = "Mnih, V., Badia, A. P., Mirza, M., Graves, A., Lillicrap, T., Harley, T., Silver, D., & Kavukcuoglu, K.")]
public partial class A2CAgent<T> : OnPolicyAgentBase<T>
{
    private readonly A2COptions<T> _options;

    /// <summary>Initializes an agent for four state values and two actions.</summary>
    public A2CAgent() : this(new A2COptions<T>())
    {
    }

    /// <summary>Initializes an agent.</summary>
    /// <param name="options">The network sizes and training settings.</param>
    public A2CAgent(A2COptions<T> options) : base(options)
    {
        _options = options;
    }

    private protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateOptimizer(
        double learningRate, ILearningRateScheduler? schedule)
        => RmsProp(learningRate, schedule);
}

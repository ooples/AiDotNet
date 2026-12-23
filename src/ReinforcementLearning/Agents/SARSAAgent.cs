using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.SARSA;

/// <summary>
/// SARSA (State-Action-Reward-State-Action) agent using tabular methods.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// SARSA is an on-policy TD control algorithm that learns Q-values based on
/// the action actually taken by the current policy, not the optimal action.
/// </para>
/// <para><b>For Beginners:</b>
/// SARSA is like Q-Learning's more cautious cousin. While Q-Learning learns
/// the optimal policy assuming perfect future actions, SARSA learns based on
/// what you actually do (including exploratory mistakes).
///
/// Key differences from Q-Learning:
/// - **On-Policy**: Learns from actions it actually takes
/// - **More Conservative**: Safer in risky environments (cliff walking)
/// - **Exploration Aware**: Updates reflect exploration strategy
/// - **Convergence**: Converges to optimal policy only if exploration decreases
///
/// Update rule: Q(s,a) ← Q(s,a) + α[r + γQ(s',a') - Q(s,a)]
/// (Uses actual next action a', not max)
///
/// The update waits until a' has been taken, which is when the next step is stored. If the episode is cut off before
/// that, the value the epsilon-greedy policy expects in s' takes its place.
///
/// Perfect for: Environments where safety matters, risky state transitions
/// Famous for: Rummery &amp; Niranjan 1994, on-policy TD control
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an on-policy SARSA agent for safe exploration
/// var options = new SARSAOptions&lt;double&gt; { LearningRate = 0.1, StateSize = 4, ActionSize = 2 };
/// var agent = new SARSAAgent&lt;double&gt;(options);
///
/// // Select an action for the current state
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("On-line Q-learning Using Connectionist Systems",
    "https://citeseerx.ist.psu.edu/doc/10.1.1.17.2539",
    Year = 1994,
    Authors = "Rummery, G. A. & Niranjan, M.")]
public partial class SARSAAgent<T> : NStepAgentBase<T>
{
    /// <summary>Creates an agent with default options.</summary>
    public SARSAAgent() : this(new SARSAOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public SARSAAgent(SARSAOptions<T> options) : base(options, steps: 1)
    {
    }

    // Q(s, a) += alpha (r + gamma Q(s', a') - Q(s, a)) (Sutton & Barto 2018, Section 6.4).
    private protected override bool UsesActionTaken => true;
}

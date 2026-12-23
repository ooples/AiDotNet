using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.ExpectedSARSA;

/// <summary>
/// Expected SARSA agent using tabular methods.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Expected SARSA is a TD control algorithm that uses the expected value under
/// the current policy instead of sampling the next action.
/// </para>
/// <para><b>For Beginners:</b>
/// Expected SARSA is like SARSA but instead of using the actual next action,
/// it uses the average Q-value weighted by the probability of taking each action.
/// This reduces variance compared to SARSA.
///
/// Update: Q(s,a) ← Q(s,a) + α[r + γ Σ π(a'|s')Q(s',a') - Q(s,a)]
///
/// Benefits over SARSA:
/// - **Lower Variance**: Averages over actions instead of sampling
/// - **Off-Policy Learning**: Can learn optimal policy while exploring
/// - **Better Performance**: Often converges faster than SARSA
///
/// Famous for: Van Seijen et al. 2009, bridging SARSA and Q-Learning
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an Expected SARSA agent that averages over next actions
/// var options = new ExpectedSARSAOptions&lt;double&gt; { LearningRate = 0.1, StateSize = 4, ActionSize = 2 };
/// var agent = new ExpectedSARSAAgent&lt;double&gt;(options);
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
[ResearchPaper("A Theoretical and Empirical Analysis of Expected Sarsa",
    "https://doi.org/10.1109/ADPRL.2009.4927542",
    Year = 2009,
    Authors = "van Seijen, H., van Hasselt, H., Whiteson, S., & Wiering, M.")]
public partial class ExpectedSARSAAgent<T> : QTableAgentBase<T>
{
    /// <summary>Creates an agent with default options.</summary>
    public ExpectedSARSAAgent() : this(new ExpectedSARSAOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public ExpectedSARSAAgent(ExpectedSARSAOptions<T> options) : base(options, Exploration(options), options.LearningRate)
    {
    }

    // Q(s, a) += alpha (r + gamma sum_b pi(b|s') Q(s', b) - Q(s, a)) (van Seijen et al. 2009, Algorithm 1).
    private protected override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        int row = Table.GetOrAdd(state);
        MoveTowards(row, action, reward + Gamma * ExpectedValue(NextRow(nextState, terminated)));
    }
}

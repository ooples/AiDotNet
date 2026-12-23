using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.NStepSARSA;

/// <summary>
/// N-step SARSA agent using multi-step bootstrapping.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// N-step SARSA uses n-step returns that look ahead multiple steps before bootstrapping.
/// This provides a middle ground between TD (1-step) and Monte Carlo (full episode).
/// </para>
/// <para><b>For Beginners:</b>
/// Instead of updating based on just the next reward (1-step SARSA), n-step methods
/// look ahead n steps to get better return estimates before bootstrapping.
///
/// Update: G_t = r_t+1 + γr_t+2 + ... + γ^(n-1)r_t+n + γ^n Q(s_t+n, a_t+n)
///
/// Benefits:
/// - **Better credit assignment**: Propagates rewards faster than 1-step
/// - **Lower variance**: Than full Monte Carlo
/// - **Flexible**: Choose n to balance bias and variance
///
/// Common values: n=3 to n=10
/// Famous for: Sutton &amp; Barto's RL textbook, Chapter 7
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an n-step SARSA agent that looks 5 steps ahead
/// var options = new NStepSARSAOptions&lt;double&gt; { NSteps = 5, StateSize = 4, ActionSize = 2 };
/// var agent = new NStepSARSAAgent&lt;double&gt;(options);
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
[ResearchPaper("Reinforcement Learning: An Introduction",
    "https://incompleteideas.net/book/the-book-2nd.html",
    Year = 2018,
    Authors = "Sutton, R. S. & Barto, A. G.")]
public partial class NStepSARSAAgent<T> : NStepAgentBase<T>
{
    /// <summary>Creates an agent with default options.</summary>
    public NStepSARSAAgent() : this(new NStepSARSAOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public NStepSARSAAgent(NStepSARSAOptions<T> options)
        : base(options, (options ?? throw new ArgumentNullException(nameof(options))).NSteps)
    {
    }

    // The value after n steps is that of the action taken there (Sutton & Barto 2018, Section 7.2).
    private protected override bool UsesActionTaken => true;
}

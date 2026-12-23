using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.DynamicProgramming;

/// <summary>
/// Value Iteration agent for reinforcement learning using dynamic programming.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Value Iteration combines policy evaluation and improvement in a single update step,
/// converging to the optimal value function.</para>
/// <para><b>For Beginners:</b> Value Iteration repeatedly updates state values using the
/// Bellman optimality equation until they converge. Unlike Policy Iteration which does
/// full evaluation then improvement, Value Iteration does both in a single sweep - making
/// it simpler but potentially slower per iteration. Think of it like iteratively improving
/// a GPS estimate: each pass gets closer to the true shortest path. The model of the environment
/// is learned from the steps that are stored.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Value Iteration agent for dynamic programming
/// var options = new ValueIterationOptions&lt;double&gt; { StateSize = 4, ActionSize = 2 };
/// var agent = new ValueIterationAgent&lt;double&gt;(options);
///
/// // Select an action using the converged value function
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
public partial class ValueIterationAgent<T> : DynamicProgrammingAgentBase<T>
{
    private readonly int _maxIterations;

    /// <summary>Creates an agent with default options.</summary>
    public ValueIterationAgent() : this(new ValueIterationOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public ValueIterationAgent(ValueIterationOptions<T> options)
        : base(options, (options ?? throw new ArgumentNullException(nameof(options))).Theta)
        => _maxIterations = Positive(options.MaxIterations, nameof(options.MaxIterations));

    private protected override int ChooseAction(Vector<T> state, bool training)
    {
        int row = Table.Find(state), best = row < 0 ? -1 : BestTried(row, training).Action;
        return best >= 0 ? best : training ? Random.Next(Actions) : 0;
    }

    // V(s) = max_a (mean reward + gamma mean V(s')), until no value changes by theta (Sutton & Barto 2018, Section 4.4).
    private protected override bool Solve()
    {
        for (int sweep = 0; sweep < _maxIterations; sweep++)
        {
            double change = Sweep(row => BestTried(row) is { Action: >= 0 } best ? best.Value : null, record: sweep == 0);
            if (change < Theta) return true;
        }

        return false;
    }
}

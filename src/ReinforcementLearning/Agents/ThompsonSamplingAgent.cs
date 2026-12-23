using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;

namespace AiDotNet.ReinforcementLearning.Agents.Bandits;

/// <summary>
/// Thompson Sampling (Bayesian) Multi-Armed Bandit agent.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Thompson Sampling uses probability to decide which action to try.
/// For each arm/action, it maintains a belief distribution (typically Beta distribution) about
/// how good that action is. To choose an action, it draws a random sample from each distribution
/// and picks the arm with the highest sample. Actions the agent is uncertain about naturally get
/// explored more. This Bayesian approach often outperforms epsilon-greedy and UCB in practice
/// and is widely used in A/B testing and recommendation systems.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Thompson Sampling agent for Bayesian bandit problems
/// var options = new ThompsonSamplingOptions&lt;double&gt; { NumArms = 10 };
/// var agent = new ThompsonSamplingAgent&lt;double&gt;(options);
///
/// // Select an arm by sampling from posterior Beta distributions
/// var state = new Vector&lt;double&gt;(new double[] { 1.0 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("On the Likelihood that One Unknown Probability Exceeds Another in View of the Evidence of Two Samples",
    "https://doi.org/10.2307/2332286",
    Year = 1933,
    Authors = "Thompson, W. R.")]
public partial class ThompsonSamplingAgent<T> : BanditAgentBase<T>
{
    private readonly double _lowest, _range;

    // Per arm, alpha and beta of the Beta distribution of its success probability.
    private double[] _counts;

    /// <summary>Creates an agent with default options.</summary>
    public ThompsonSamplingAgent() : this(new ThompsonSamplingOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public ThompsonSamplingAgent(ThompsonSamplingOptions<T> options) : base(options)
    {
        if (!(options.MaxReward > options.MinReward))
            throw new ArgumentException("MaxReward must be above MinReward.", nameof(options));
        if (!(options.PriorSuccesses > 0.0) || !(options.PriorFailures > 0.0))
            throw new ArgumentException("PriorSuccesses and PriorFailures must be positive.", nameof(options));
        (_lowest, _range) = (options.MinReward, options.MaxReward - options.MinReward);
        _counts = Rounded(Enumerable.Range(0, 2 * Actions).Select(i => i % 2 == 0 ? options.PriorSuccesses : options.PriorFailures).ToArray());
    }

    /// <inheritdoc/>
    protected override void RegisterComponents()
        => RegisterParameterComponent("ThompsonSamplingAgent.counts", new VectorFieldParameterSource<T>(() => ToVector(_counts), SetCounts));

    private void SetCounts(Vector<T> values)
    {
        var counts = new double[_counts.Length];
        StateTable<T>.CopyToDouble(values, counts);
        if (counts.Any(count => !(count > 0.0)))
            throw new ArgumentException("The success and failure counts of a Beta distribution must be positive.", nameof(values));
        _counts = counts;
    }

    // Training draws every arm's success probability from its distribution and takes the highest (Thompson 1933); a
    // prediction takes the highest mean.
    private protected override int ChooseAction(Vector<T> state, bool training)
    {
        var values = new double[Actions];
        for (int arm = 0; arm < values.Length; arm++)
        {
            double successes = _counts[2 * arm], failures = _counts[2 * arm + 1];
            if (training)
            {
                successes = Random.NextGamma(successes);
                failures = Random.NextGamma(failures);
            }

            values[arm] = successes / (successes + failures);
        }

        return Best(values, training);
    }

    // A reward between the two ends is a success with the probability it stands for (Agrawal & Goyal 2012, Algorithm 2).
    private protected override void Learn(int arm, double reward)
    {
        double share = (reward - _lowest) / _range;
        if (!(share >= 0.0 && share <= 1.0))
            throw new ArgumentOutOfRangeException(
                nameof(reward), reward, $"The reward must lie between MinReward ({_lowest}) and MaxReward ({_lowest + _range}).");
        double mean = _counts[2 * arm] / (_counts[2 * arm] + _counts[2 * arm + 1]);
        bool success = share >= 1.0 || (share > 0.0 && Random.NextDouble() < share);
        _counts[2 * arm + (success ? 0 : 1)]++;
        RecordUpdate(share - mean);
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        var successes = _counts.Where((_, i) => i % 2 == 0).ToArray();
        var failures = _counts.Where((_, i) => i % 2 == 1).ToArray();
        RLTensorOps.AddIndexedMetrics(metrics, Actions,
            ("mean_arm_", ToVector(successes.Zip(failures, (s, f) => s / (s + f)).ToArray())),
            ("successes_arm_", ToVector(successes)), ("failures_arm_", ToVector(failures)));
        return metrics;
    }
}

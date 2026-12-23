using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;

namespace AiDotNet.ReinforcementLearning.Agents.Bandits;

/// <summary>
/// Gradient Bandit agent using softmax action preferences.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Instead of estimating how good each action is (like epsilon-greedy),
/// the gradient bandit learns preferences for each action using gradient ascent. Actions with
/// higher preferences are selected more often via softmax probabilities. When an action does
/// better than average, its preference increases; when worse, it decreases. This approach
/// naturally handles the exploration-exploitation trade-off through the softmax distribution
/// without needing an explicit epsilon parameter.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a gradient bandit agent using softmax action selection
/// var options = new GradientBanditOptions&lt;double&gt; { NumArms = 10};
/// var agent = new GradientBanditAgent&lt;double&gt;(options);
///
/// // Select an arm based on learned preferences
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
public partial class GradientBanditAgent<T> : BanditAgentBase<T>
{
    private readonly double _step;
    private readonly bool _usesBaseline;
    private double[] _preferences;
    private double _meanReward;
    private int _pulls;

    /// <summary>Creates an agent with default options.</summary>
    public GradientBanditAgent() : this(new GradientBanditOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public GradientBanditAgent(GradientBanditOptions<T> options) : base(options)
    {
        _step = options.Alpha > 0.0 ? options.Alpha : throw new ArgumentOutOfRangeException(nameof(options), options.Alpha, "Alpha must be positive.");
        _usesBaseline = options.UseBaseline;
        _preferences = new double[Actions];
    }

    /// <inheritdoc/>
    protected override void RegisterComponents()
        => RegisterParameterComponent("GradientBanditAgent.preferences", new VectorFieldParameterSource<T>(
            () => ToVector(_preferences), values => StateTable<T>.CopyToDouble(values, _preferences)));

    private double[] Probabilities()
        => RLTensorOps.StableSoftmax(new Vector<double>(_preferences)).ToArray();

    private protected override int ChooseAction(Vector<T> state, bool training) => training
        ? RLTensorOps.SampleFromCdf(new Vector<double>(Probabilities()), Random.NextDouble(), Actions - 1)
        : Best(_preferences, training: false);

    // H(b) += alpha (R - mean) (1{b = arm} - pi(b)) (Sutton & Barto 2018, eq. 2.12). The mean is that of the rewards before
    // this one; the first reward is its own baseline.
    private protected override void Learn(int arm, double reward)
    {
        double baseline = !_usesBaseline ? 0.0 : _pulls == 0 ? reward : _meanReward;
        var probabilities = Probabilities();
        for (int b = 0; b < probabilities.Length; b++)
            _preferences[b] += _step * (reward - baseline) * ((b == arm ? 1.0 : 0.0) - probabilities[b]);
        _preferences = Rounded(_preferences);
        _pulls++;
        _meanReward += (reward - _meanReward) / _pulls;
        RecordUpdate(reward - baseline);
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        RLTensorOps.AddIndexedMetrics(
            metrics, Actions, ("preference_arm_", ToVector(_preferences)), ("probability_arm_", ToVector(Probabilities())));
        metrics["average_reward"] = NumOps.FromDouble(_meanReward);
        return metrics;
    }
}

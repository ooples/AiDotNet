using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using Newtonsoft.Json;
using AiDotNet.Validation;

using AiDotNet.ReinforcementLearning.Parameters;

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
public partial class ThompsonSamplingAgent<T> : ReinforcementLearningAgentBase<T>
{

    /// <inheritdoc />
    /// <remarks>The Beta posterior per arm, as the interleaved (success, failure) pairs the hand-written surface emitted. Interleaved rather than concatenated is load-bearing: it is this agent's serialization order.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new InterleavedCountParameterSource<T>(_successCounts, _failureCounts, _options.NumArms));
    }
    private ThompsonSamplingOptions<T> _options;

    private Random _random;
    private Vector<int> _successCounts;
    private Vector<int> _failureCounts;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public ThompsonSamplingAgent()
        : this(new ThompsonSamplingOptions<T>())
    {
    }

    public ThompsonSamplingAgent(ThompsonSamplingOptions<T> options) : base(options)
    {
        Guard.NotNull(options);
        _options = options;
        Options = _options;
        _random = Random;
        // Beta(1, 1) prior: one pseudo-success and one pseudo-failure per arm.
        _successCounts = Vector<int>.CreateDefault(_options.NumArms, 1);
        _failureCounts = Vector<int>.CreateDefault(_options.NumArms, 1);
    }

    /// <inheritdoc />
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        int selectedArm = 0;
        ReadOnlySpan<int> successSpan = _successCounts.AsSpan();
        ReadOnlySpan<int> failureSpan = _failureCounts.AsSpan();

        if (!training)
        {
            // Evaluation: exploit the arm with the highest POSTERIOR MEAN
            // (successes / (successes + failures)). This is the deterministic greedy
            // action a trained Thompson sampler commits to — making Predict
            // reproducible and clone-stable. Posterior SAMPLING below is the
            // exploration mechanism, used only while training.
            double bestMean = double.NegativeInfinity;
            for (int a = 0; a < _options.NumArms; a++)
            {
                int successes = successSpan[a];
                double mean = (double)successes / (successes + failureSpan[a]);
                if (mean > bestMean)
                {
                    bestMean = mean;
                    selectedArm = a;
                }
            }
        }
        else
        {
            // Sample from Beta(successes, failures) for each arm and pick the largest draw.
            double maxSample = double.NegativeInfinity;
            for (int a = 0; a < _options.NumArms; a++)
            {
                double sample = SampleBeta(successSpan[a], failureSpan[a]);
                if (sample > maxSample)
                {
                    maxSample = sample;
                    selectedArm = a;
                }
            }
        }

        var result = new Vector<T>(_options.NumArms);
        result[selectedArm] = NumOps.One;
        return result;
    }

    /// <inheritdoc />
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        int armIndex = ArgMax(action);
        double rewardValue = NumOps.ToDouble(reward);

        // Update Beta distribution parameters
        if (rewardValue > 0.5)  // Treat as success
        {
            _successCounts[armIndex]++;
        }
        else  // Treat as failure
        {
            _failureCounts[armIndex]++;
        }
    }

    private double SampleBeta(int alpha, int beta)
    {
        // Simplified Beta sampling using Gamma distribution ratio
        double x = SampleGamma(alpha);
        double y = SampleGamma(beta);
        return x / (x + y);
    }

    private double SampleGamma(int shape)
    {
        // Simplified Gamma sampling for integer shape parameter
        double sum = 0.0;
        for (int i = 0; i < shape; i++)
        {
            // Ensure NextDouble() never returns exactly 0 to avoid -infinity in log
            double u = _random.NextDouble();
            while (u == 0.0)
            {
                u = _random.NextDouble();
            }
            sum += -Math.Log(u);
        }
        return sum;
    }

    /// <inheritdoc />
    public override T Train() => NumOps.Zero;

    private int ArgMax(Vector<T> values)
    {
        return RLTensorOps.ArgMax(values);
    }

    /// <inheritdoc />
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = new Dictionary<string, T>();
        var engine = AiDotNetEngine.Current;
        var successes = RLTensorOps.CountsAs<T>(_successCounts);
        var failures = RLTensorOps.CountsAs<T>(_failureCounts);
        // Posterior mean successes / (successes + failures) per arm, formed from the integer counts (their sum
        // overflows Half past 65504).
        var means = new Vector<T>(0);
        if (_options.NumArms > 0)
        {
            var successCounts = _successCounts.AsTensor().Cast<double>().ToVector();
            var failureCounts = _failureCounts.AsTensor().Cast<double>().ToVector();
            means = engine.Divide(successCounts, engine.Add(successCounts, failureCounts)).AsTensor().Cast<T>().ToVector();
        }
        RLTensorOps.AddIndexedMetrics(metrics, _options.NumArms,
            ("mean_arm_", means), ("successes_arm_", successes), ("failures_arm_", failures));
        return metrics;
    }

    /// <inheritdoc />
    public override void ResetEpisode()
    {
        _successCounts.Fill(1);
        _failureCounts.Fill(1);
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Vector<T> input) => SelectAction(input, false);
    public Task<Vector<T>> PredictAsync(Vector<T> input) => Task.FromResult(Predict(input));
    public Task TrainAsync() { Train(); return Task.CompletedTask; }
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new ModelMetadata<T> { FeatureCount = this.FeatureCount, Complexity = ParameterCount };
    /// <inheritdoc />
    public override int FeatureCount => 1;
    /// <inheritdoc />
    public override void SaveModel(string filepath) { var data = Serialize(); System.IO.File.WriteAllBytes(filepath, data); }
    /// <inheritdoc />
    public override void LoadModel(string filepath) { var data = System.IO.File.ReadAllBytes(filepath); Deserialize(data); }
}

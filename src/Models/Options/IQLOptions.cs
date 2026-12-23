using AiDotNet.Attributes;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Implicit Q-Learning (IQL) agent.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// IQL is an offline RL algorithm that avoids explicit policy constraints or
/// conservative regularization. Instead, it uses expectile regression to extract
/// a policy from the value function.
/// </para>
/// <para><b>For Beginners:</b>
/// IQL is designed for offline learning (learning from fixed datasets).
/// Unlike CQL which adds penalties, IQL uses a clever trick called "expectile regression"
/// to avoid overestimation.
///
/// Key innovation:
/// - **Expectile Regression**: Focus on upper quantiles of value distribution
/// - **Implicit Policy Extraction**: No explicit max over actions
/// - **Simpler than CQL**: Fewer hyperparameters to tune
///
/// Think of it like learning the "typical good outcome" rather than the "best possible outcome"
/// which helps avoid being too optimistic about unseen situations.
///
/// Advantages: Simpler, more stable than CQL in many cases
/// </para>
/// </remarks>
[PaperDefault(nameof(PolicyLearningRate), 0.0003, Source = "Kostrikov et al. 2022, experimental details appendix")]
[PaperDefault(nameof(QLearningRate), 0.0003, Source = "Kostrikov et al. 2022, experimental details appendix")]
[PaperDefault(nameof(ValueLearningRate), 0.0003, Source = "Kostrikov et al. 2022, experimental details appendix")]
[PaperDefault(nameof(Expectile), 0.7, Source = "Kostrikov et al. 2022, experimental details appendix")]
[PaperDefault(nameof(Temperature), 3.0, Source = "Kostrikov et al. 2022, experimental details appendix")]
[PaperDefault(nameof(BatchSize), 256, Source = "Kostrikov et al. 2022, experimental details appendix")]
[PaperDefault(nameof(TargetUpdateTau), 0.005, Source = "Kostrikov et al. 2022, experimental details appendix")]
public class IQLOptions<T> : OffPolicyAgentOptions<T>
{
    /// <summary>Initializes the options with the paper's values.</summary>
    public IQLOptions()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        PolicyLearningRate = numOps.FromDouble(0.0003);
        QLearningRate = numOps.FromDouble(0.0003);
        ValueLearningRate = numOps.FromDouble(0.0003);
        TargetUpdateTau = numOps.FromDouble(0.005);
        Temperature = numOps.FromDouble(3.0);
        BatchSize = 256;
        WarmupSteps = 0;
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    public IQLOptions(IQLOptions<T> other) : base(other)
    {
        PolicyLearningRate = other.PolicyLearningRate;
        QLearningRate = other.QLearningRate;
        ValueLearningRate = other.ValueLearningRate;
        Expectile = other.Expectile;
        Temperature = other.Temperature;
        MaxAdvantageWeight = other.MaxAdvantageWeight;
        PolicyDecaySteps = other.PolicyDecaySteps;
        QLossFunction = other.QLossFunction;
        PolicyHiddenLayers = new List<int>(other.PolicyHiddenLayers);
        QHiddenLayers = new List<int>(other.QHiddenLayers);
        ValueHiddenLayers = new List<int>(other.ValueHiddenLayers);
    }

    /// <summary>The learning rate of the policy.</summary>
    public T PolicyLearningRate { get; set; }

    /// <summary>The learning rate of both critics.</summary>
    public T QLearningRate { get; set; }

    /// <summary>The learning rate of the state-value network.</summary>
    public T ValueLearningRate { get; set; }

    /// <summary>The expectile the value network estimates, between 0 and 1. Higher values come closer to the best action in the data.</summary>
    public double Expectile { get; set; } = 0.7;

    /// <summary>The inverse temperature: the policy loss weighs an action by exp(Temperature * advantage).</summary>
    public T Temperature { get; set; }

    /// <summary>The largest weight an action can get in the policy loss.</summary>
    public double MaxAdvantageWeight { get; set; } = 100.0;

    /// <summary>The updates over which the policy's learning rate falls to zero along a cosine; 0 keeps it constant.</summary>
    public int PolicyDecaySteps { get; set; } = 1_000_000;

    /// <summary>The loss between a critic's value and its target.</summary>
    public ILossFunction<T> QLossFunction { get; set; } = new MeanSquaredErrorLoss<T>();

    /// <summary>The widths of the policy's ReLU hidden layers.</summary>
    public List<int> PolicyHiddenLayers { get; set; } = new List<int> { 256, 256 };

    /// <summary>The widths of each critic's ReLU hidden layers.</summary>
    public List<int> QHiddenLayers { get; set; } = new List<int> { 256, 256 };

    /// <summary>The widths of the value network's ReLU hidden layers.</summary>
    public List<int> ValueHiddenLayers { get; set; } = new List<int> { 256, 256 };
}

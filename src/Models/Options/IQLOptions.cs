using AiDotNet.Attributes;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>Configures Implicit Q-Learning (IQL) on a fixed dataset.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The value network gives more weight to good actions in the dataset. The policy then
/// learns to repeat actions that performed better than the estimated value of their state.</para>
/// <para><b>Architecture:</b> The policy, state-value network and each of the two critics use two 256-unit hidden
/// layers by default.</para>
/// <para><b>Reference:</b> Kostrikov et al. (2022), Offline Reinforcement Learning with Implicit Q-Learning,
/// experimental details appendix.</para>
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
    /// <value>Defaults to 0.0003.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the starting step size for learning which actions to imitate. The optional
    /// cosine schedule reduces it over time.</para>
    /// </remarks>
    public T PolicyLearningRate { get; set; }

    /// <summary>The learning rate of both critics.</summary>
    /// <value>Defaults to 0.0003.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Both critics use this step size to correct their predictions for recorded state and
    /// action pairs.</para>
    /// </remarks>
    public T QLearningRate { get; set; }

    /// <summary>The learning rate of the state-value network.</summary>
    /// <value>Defaults to 0.0003.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This controls how quickly the baseline return for each state adjusts to new
    /// estimates from the critics.</para>
    /// </remarks>
    public T ValueLearningRate { get; set; }

    /// <summary>The expectile the value network estimates, between 0 and 1. Higher values come closer to the best action in the data.</summary>
    /// <value>Defaults to 0.7.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> At 0.5 the value estimate targets the mean. A larger value gives more weight to
    /// actions whose values exceed the current estimate.</para>
    /// </remarks>
    public double Expectile { get; set; } = 0.7;

    /// <summary>The inverse temperature: the policy loss weighs an action by exp(Temperature * advantage).</summary>
    /// <value>Defaults to 3.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A larger multiplier makes the policy imitate high-advantage actions more strongly.
    /// An action has positive advantage when it beats the state baseline.</para>
    /// </remarks>
    public T Temperature { get; set; }

    /// <summary>The largest weight an action can get in the policy loss.</summary>
    /// <value>Defaults to 100.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This caps the influence of any one high-advantage example on the policy
    /// update.</para>
    /// </remarks>
    public double MaxAdvantageWeight { get; set; } = 100.0;

    /// <summary>The updates over which the policy's learning rate falls to zero along a cosine; 0 keeps it constant.</summary>
    /// <value>Defaults to 1,000,000 updates.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The policy takes progressively smaller steps over this many updates. Set this to
    /// zero to keep its learning rate constant.</para>
    /// </remarks>
    public int PolicyDecaySteps { get; set; } = 1_000_000;

    /// <summary>The loss between a critic's value and its target.</summary>
    /// <value>Defaults to mean squared error.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The critics compare predicted returns with targets built from observed rewards and
    /// estimated next-state values.</para>
    /// </remarks>
    public ILossFunction<T> QLossFunction { get; set; } = new MeanSquaredErrorLoss<T>();

    /// <summary>The widths of the policy's ReLU hidden layers.</summary>
    /// <value>Defaults to <c>[256, 256]</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each entry sets the width of one hidden layer that maps observations to the actions
    /// learned from the dataset.</para>
    /// </remarks>
    public List<int> PolicyHiddenLayers { get; set; } = new List<int> { 256, 256 };

    /// <summary>The widths of each critic's ReLU hidden layers.</summary>
    /// <value>Defaults to <c>[256, 256]</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each critic uses these layers to estimate the return for a recorded state and
    /// action pair.</para>
    /// </remarks>
    public List<int> QHiddenLayers { get; set; } = new List<int> { 256, 256 };

    /// <summary>The widths of the value network's ReLU hidden layers.</summary>
    /// <value>Defaults to <c>[256, 256]</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> These layers estimate the baseline return using the observation alone, so the
    /// policy can compare actions with that baseline.</para>
    /// </remarks>
    public List<int> ValueHiddenLayers { get; set; } = new List<int> { 256, 256 };
}

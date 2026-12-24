using AiDotNet.ActivationFunctions;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>
/// The options every agent shares that learns from the actions of its current policy: the two networks, how much is
/// collected before an update, and how advantages and losses are computed.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract class OnPolicyAgentOptions<T> : ModelOptions
{
    /// <summary>Initializes the options with a discount factor of 0.99 and full returns.</summary>
    protected OnPolicyAgentOptions()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        PolicyLearningRate = numOps.FromDouble(0.0003);
        DiscountFactor = numOps.FromDouble(0.99);
        GaeLambda = numOps.One;
        EntropyCoefficient = numOps.Zero;
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    protected OnPolicyAgentOptions(OnPolicyAgentOptions<T> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        Seed = other.Seed;
        StateSize = other.StateSize;
        ActionSize = other.ActionSize;
        IsContinuous = other.IsContinuous;
        StateDependentStandardDeviation = other.StateDependentStandardDeviation;
        PolicyLearningRate = other.PolicyLearningRate;
        ValueLearningRate = other.ValueLearningRate;
        LearningRateDecaySteps = other.LearningRateDecaySteps;
        OptimizerFactory = other.OptimizerFactory;
        DiscountFactor = other.DiscountFactor;
        GaeLambda = other.GaeLambda;
        NormalizeAdvantages = other.NormalizeAdvantages;
        EntropyCoefficient = other.EntropyCoefficient;
        ValueLossCoefficient = other.ValueLossCoefficient;
        ValueLossFunction = other.ValueLossFunction;
        MaxGradNorm = other.MaxGradNorm;
        StepsPerUpdate = other.StepsPerUpdate;
        PolicyHiddenLayers = new List<int>(other.PolicyHiddenLayers);
        ValueHiddenLayers = new List<int>(other.ValueHiddenLayers);
        HiddenActivation = other.HiddenActivation;
        OrthogonalInitialization = other.OrthogonalInitialization;
    }

    /// <summary>The number of values in an observation.</summary>
    public int StateSize { get; set; } = 4;

    /// <summary>The number of discrete actions, or the number of values in a continuous action.</summary>
    public int ActionSize { get; set; } = 2;

    /// <summary>Whether actions are vectors of real numbers, drawn from a Gaussian, instead of one choice out of several.</summary>
    public bool IsContinuous { get; set; }

    /// <summary>
    /// With continuous actions: whether the policy network also outputs the log standard deviation for every state. By
    /// default it is one learned value per action dimension, as in Schulman et al. (2015, 2017).
    /// </summary>
    public bool StateDependentStandardDeviation { get; set; }

    /// <summary>The learning rate of the policy, and of the value network unless <see cref="ValueLearningRate"/> is set.</summary>
    public T PolicyLearningRate { get; set; }

    /// <summary>
    /// A learning rate for the value network alone. Null, the default, trains both networks in one step on the sum of
    /// their losses, with one bound on their common gradient norm. When set, each network has its own optimizer, step
    /// and gradient bound, and <see cref="ValueLossCoefficient"/> still scales the value loss.
    /// </summary>
    public double? ValueLearningRate { get; set; }

    /// <summary>The number of optimizer steps in which the learning rates fall linearly to 0; 0 keeps them constant.</summary>
    public int LearningRateDecaySteps { get; set; }

    /// <summary>
    /// Creates the optimizer to train with, instead of the agent's own; it is called once per optimizer and must return a
    /// new one every time. The learning rates, <see cref="LearningRateDecaySteps"/> and <see cref="MaxGradNorm"/> then
    /// come from that optimizer's own settings.
    /// </summary>
    public Func<IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>>? OptimizerFactory { get; set; }

    /// <summary>The discount factor gamma: how much a reward one step later counts.</summary>
    public T DiscountFactor { get; set; }

    /// <summary>
    /// The lambda of generalized advantage estimation (Schulman et al., 2016): 1 compares the full discounted return with
    /// the state's value, 0 looks one step ahead.
    /// </summary>
    public T GaeLambda { get; set; }

    /// <summary>Whether the advantages of every batch are scaled to mean 0 and standard deviation 1.</summary>
    public bool NormalizeAdvantages { get; set; }

    /// <summary>The weight of the entropy bonus, which keeps the policy from settling on one action too early.</summary>
    public T EntropyCoefficient { get; set; }

    /// <summary>The weight of the value loss beside the policy loss.</summary>
    public double ValueLossCoefficient { get; set; } = 0.5;

    /// <summary>The loss between predicted values and returns.</summary>
    public ILossFunction<T> ValueLossFunction { get; set; } = new MeanSquaredErrorLoss<T>();

    /// <summary>The largest gradient norm of a step; larger gradients are scaled down. 0 turns this off.</summary>
    public double MaxGradNorm { get; set; } = 0.5;

    /// <summary>
    /// The number of environment steps collected for each update. REINFORCE learns from whole episodes only: it updates
    /// at the end of the episode in which this number is reached, so its default of 1 gives one update per episode. Episodes
    /// that are left over when training ends make one last, smaller update. The other agents need a full rollout and keep
    /// the steps of an unfinished one for the next training.
    /// </summary>
    public int StepsPerUpdate { get; set; } = 5;

    /// <summary>The widths of the policy network's hidden layers.</summary>
    public List<int> PolicyHiddenLayers { get; set; } = new List<int> { 64, 64 };

    /// <summary>The widths of the value network's hidden layers.</summary>
    public List<int> ValueHiddenLayers { get; set; } = new List<int> { 64, 64 };

    /// <summary>The activation of the hidden layers.</summary>
    public IActivationFunction<T> HiddenActivation { get; set; } = new TanhActivation<T>();

    /// <summary>
    /// Whether weights start orthogonal, with a gain of sqrt(2) in the hidden layers, 0.01 in the policy's output and 1 in
    /// the value output, and biases at 0 (as in OpenAI Baselines and Stable-Baselines3). Off uses PyTorch's defaults.
    /// </summary>
    public bool OrthogonalInitialization { get; set; } = true;
}

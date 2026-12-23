using AiDotNet.Attributes;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>
/// The settings of a <see cref="AiDotNet.ReinforcementLearning.Agents.MADDPG.MADDPGAgent{T}"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The defaults are those of Lowe et al. (2017) and, where the paper is silent, of the authors' code.
/// </para>
/// <para>
/// <b>For Beginners:</b> Several agents learn in one world. Set how many there are and how many values each one observes
/// and controls; the other values are the paper's.
/// </para>
/// </remarks>
[PaperDefault(nameof(ActorLearningRate), 0.01, Source = "Lowe et al. 2017, Appendix: Adam with a learning rate of 0.01")]
[PaperDefault(nameof(CriticLearningRate), 0.01, Source = "Lowe et al. 2017, Appendix: Adam with a learning rate of 0.01")]
[PaperDefault(nameof(TargetUpdateTau), 0.01, Source = "Lowe et al. 2017, Appendix")]
[PaperDefault(nameof(DiscountFactor), 0.95, Source = "Lowe et al. 2017, Appendix")]
[PaperDefault(nameof(ReplayBufferSize), 1000000, Source = "Lowe et al. 2017, Appendix")]
[PaperDefault(nameof(TrainFrequency), 100, Source = "Lowe et al. 2017, Appendix: an update after every 100 samples")]
[PaperDefault(nameof(BatchSize), 1024, Source = "Lowe et al. 2017, Appendix")]
[PaperDefault(nameof(WarmupSteps), 25600, Source = "authors' code, github.com/openai/maddpg: batch size times the episode length of 25")]
[PaperDefault(nameof(MaxGradientNorm), 0.5, Source = "authors' code, github.com/openai/maddpg: grad_norm_clipping")]
[PaperDefault(nameof(PolicyRegularization), 0.001, Source = "authors' code, github.com/openai/maddpg: p_reg * 1e-3")]
public class MADDPGOptions<T> : OffPolicyAgentOptions<T>
{
    /// <summary>Initializes a new instance with the paper's settings.</summary>
    public MADDPGOptions()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        ActorLearningRate = numOps.FromDouble(0.01);
        CriticLearningRate = numOps.FromDouble(0.01);
        TargetUpdateTau = numOps.FromDouble(0.01);
        DiscountFactor = numOps.FromDouble(0.95);
        BatchSize = 1024;
        WarmupSteps = 25_600;
        TrainFrequency = 100;
    }

    /// <summary>Initializes a new instance as a copy of <paramref name="other"/>.</summary>
    /// <param name="other">The settings to copy.</param>
    public MADDPGOptions(MADDPGOptions<T> other) : base(other)
    {
        NumAgents = other.NumAgents;
        DiscreteActions = other.DiscreteActions;
        GumbelTemperature = other.GumbelTemperature;
        ActorLearningRate = other.ActorLearningRate;
        CriticLearningRate = other.CriticLearningRate;
        CriticLossFunction = other.CriticLossFunction;
        ExplorationNoise = other.ExplorationNoise;
        MaxGradientNorm = other.MaxGradientNorm;
        PolicyRegularization = other.PolicyRegularization;
        ActorHiddenLayers = new List<int>(other.ActorHiddenLayers);
        CriticHiddenLayers = new List<int>(other.CriticHiddenLayers);
        OptimizerFactory = other.OptimizerFactory;
    }

    /// <summary>Gets or sets how many agents learn together.</summary>
    /// <value>Default: 2. <c>StateSize</c> and <c>ActionSize</c> count the values of one of them.</value>
    public int NumAgents { get; set; } = 2;

    /// <summary>Gets or sets whether every agent picks one of <c>ActionSize</c> actions.</summary>
    /// <value>
    /// Default: <c>false</c>, <c>ActionSize</c> continuous values between -1 and 1. With <c>true</c> the policies draw their
    /// actions with the Gumbel-softmax estimator, as the paper's do where agents choose a word or a direction.
    /// </value>
    public bool DiscreteActions { get; set; }

    /// <summary>Gets or sets how soft the draws of discrete actions are.</summary>
    /// <value>Default: 1, as in the authors' code. Values near 0 give almost pure choices and steeper gradients.</value>
    public double GumbelTemperature { get; set; } = 1.0;

    /// <summary>Gets or sets the step size of every policy.</summary>
    /// <value>Default: 0.01.</value>
    public T ActorLearningRate { get; set; }

    /// <summary>Gets or sets the step size of every critic.</summary>
    /// <value>Default: 0.01.</value>
    public T CriticLearningRate { get; set; }

    /// <summary>Gets or sets how a critic's errors are measured.</summary>
    /// <value>Default: the mean squared error.</value>
    public ILossFunction<T> CriticLossFunction { get; set; } = new MeanSquaredErrorLoss<T>();

    /// <summary>Gets or sets the standard deviation of the noise added to continuous actions while training.</summary>
    /// <value>Default: 0.1. The paper adds a random process without giving its size.</value>
    public double ExplorationNoise { get; set; } = 0.1;

    /// <summary>Gets or sets the largest gradient norm of each weight tensor by itself.</summary>
    /// <value>Default: 0.5. 0 means no limit, which also lets the update run compiled.</value>
    public double MaxGradientNorm { get; set; } = 0.5;

    /// <summary>Gets or sets the weight of the mean squared policy output in the policy's loss.</summary>
    /// <value>Default: 0.001. It keeps the outputs small enough for tanh and softmax to still pass a gradient.</value>
    public double PolicyRegularization { get; set; } = 0.001;

    /// <summary>Gets or sets the widths of the hidden layers of every policy.</summary>
    /// <value>Default: 64, 64.</value>
    public List<int> ActorHiddenLayers { get; set; } = new List<int> { 64, 64 };

    /// <summary>Gets or sets the widths of the hidden layers of every critic.</summary>
    /// <value>Default: 64, 64.</value>
    public List<int> CriticHiddenLayers { get; set; } = new List<int> { 64, 64 };

    /// <summary>Gets or sets what creates the optimizer of each network.</summary>
    /// <value>
    /// Default: <c>null</c>, Adam with <see cref="ActorLearningRate"/> or <see cref="CriticLearningRate"/>. It is called once
    /// per network and must return a new optimizer every time, because an optimizer counts the steps of its own network.
    /// </value>
    public Func<IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>>? OptimizerFactory { get; set; }
}

using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for QMIX agents (Rashid et al. 2018).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The defaults are the paper's (§5 and Appendix C): a shared GRU agent network of 64 units, a mixing network of 32
/// units whose weights single-layer hypernetworks generate, RMSprop at 5e-4, batches of 32 episodes from a buffer of
/// the 5000 most recent, the target networks updated every 200 episodes, ε annealed linearly from 1 to 0.05 over
/// 50000 steps, γ = 0.99, and the summed squared TD error of eq. 6 against the target network's max. Where the paper is
/// silent, pymarl (the authors' code) fills in: RMSprop's α = 0.99 and ε = 1e-5 and the gradient norm clipped at 10.
/// pymarl's own configuration differs in three places, each an option: <see cref="HypernetLayers"/> = 2,
/// <see cref="DoubleQ"/> and <see cref="MeanLoss"/>.
/// </para>
/// <para><b>For Beginners:</b>
/// QMIX learns a team of agents that each choose their own action from what they see, while training them together:
/// a mixing network turns the agents' values into one team value that can only rise when any agent's value rises, so
/// each agent picking its own best action also picks the team's best joint action.
/// </para>
/// </remarks>
[PaperDefault(nameof(LearningRate), 5e-4, Source = "Rashid et al. 2018, Appendix C: RMSprop with learning rate 5e-4")]
[PaperDefault(nameof(DiscountFactor), 0.99, Source = "Rashid et al. 2018, Appendix C")]
[PaperDefault(nameof(BatchSize), 32, Source = "Rashid et al. 2018, Appendix C: 32 episodes")]
[PaperDefault(nameof(ReplayBufferSize), 5000, Source = "Rashid et al. 2018, Appendix C: the most recent 5000 episodes")]
[PaperDefault(nameof(TargetUpdateFrequency), 200, Source = "Rashid et al. 2018, Appendix C: every 200 episodes")]
[PaperDefault(nameof(EpsilonStart), 1.0, Source = "Rashid et al. 2018, Appendix C")]
[PaperDefault(nameof(EpsilonEnd), 0.05, Source = "Rashid et al. 2018, Appendix C")]
[PaperDefault(nameof(EpsilonAnnealSteps), 50000, Source = "Rashid et al. 2018, Appendix C")]
[PaperDefault(nameof(RnnHiddenDim), 64, Source = "Rashid et al. 2018, Appendix C")]
[PaperDefault(nameof(MixingEmbedDim), 32, Source = "Rashid et al. 2018, Appendix C")]
[PaperDefault(nameof(RmsPropAlpha), 0.99, Source = "authors' code, github.com/oxwhirl/pymarl: optim_alpha")]
[PaperDefault(nameof(RmsPropEpsilon), 1e-5, Source = "authors' code, github.com/oxwhirl/pymarl: optim_eps")]
[PaperDefault(nameof(MaxGradientNorm), 10.0, Source = "authors' code, github.com/oxwhirl/pymarl: grad_norm_clip")]
public class QMIXOptions<T> : ModelOptions
{
    private int? _globalStateSize;

    /// <summary>Creates the options with the paper's defaults.</summary>
    public QMIXOptions()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        LearningRate = numOps.FromDouble(5e-4);
        DiscountFactor = numOps.FromDouble(0.99);
    }

    /// <summary>Creates a copy of <paramref name="other"/>.</summary>
    /// <param name="other">The options to copy.</param>
    public QMIXOptions(QMIXOptions<T> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        Seed = other.Seed;
        NumAgents = other.NumAgents;
        StateSize = other.StateSize;
        ActionSize = other.ActionSize;
        _globalStateSize = other._globalStateSize;
        LearningRate = other.LearningRate;
        DiscountFactor = other.DiscountFactor;
        BatchSize = other.BatchSize;
        ReplayBufferSize = other.ReplayBufferSize;
        TargetUpdateFrequency = other.TargetUpdateFrequency;
        EpsilonStart = other.EpsilonStart;
        EpsilonEnd = other.EpsilonEnd;
        EpsilonAnnealSteps = other.EpsilonAnnealSteps;
        MaxGradientNorm = other.MaxGradientNorm;
        RnnHiddenDim = other.RnnHiddenDim;
        MixingEmbedDim = other.MixingEmbedDim;
        HypernetLayers = other.HypernetLayers;
        HypernetEmbed = other.HypernetEmbed;
        IncludeLastAction = other.IncludeLastAction;
        IncludeAgentId = other.IncludeAgentId;
        DoubleQ = other.DoubleQ;
        MeanLoss = other.MeanLoss;
        RmsPropAlpha = other.RmsPropAlpha;
        RmsPropEpsilon = other.RmsPropEpsilon;
        Optimizer = other.Optimizer;
        OptimizerFactory = other.OptimizerFactory;
    }

    /// <summary>The number of agents (2).</summary>
    public int NumAgents { get; init; } = 2;

    /// <summary>The size of each agent's own observation (4).</summary>
    public int StateSize { get; init; } = 4;

    /// <summary>The number of discrete actions each agent chooses from (2).</summary>
    public int ActionSize { get; init; } = 2;

    /// <summary>
    /// The size of the global state the mixing network's hypernetworks read. Unless it is set, the state is all agents'
    /// observations one after another, <c>NumAgents * StateSize</c> values.
    /// </summary>
    public int GlobalStateSize { get => _globalStateSize ?? NumAgents * StateSize; init => _globalStateSize = value; }

    /// <summary>The step size (5e-4).</summary>
    public T LearningRate { get; init; }

    /// <summary>How much a reward one step later counts (0.99).</summary>
    public T DiscountFactor { get; init; }

    /// <summary>The episodes in one update (32).</summary>
    public int BatchSize { get; set; } = 32;

    /// <summary>The episodes the replay buffer holds (5000).</summary>
    public int ReplayBufferSize { get; init; } = 5000;

    /// <summary>The episodes between two updates of the target networks (200).</summary>
    public int TargetUpdateFrequency { get; init; } = 200;

    /// <summary>The probability of a random action at the start (1).</summary>
    public double EpsilonStart { get; init; } = 1.0;

    /// <summary>The probability of a random action after <see cref="EpsilonAnnealSteps"/> steps (0.05).</summary>
    public double EpsilonEnd { get; init; } = 0.05;

    /// <summary>The largest norm of both networks' gradient together (10); 0 means no limit.</summary>
    public double MaxGradientNorm { get; init; } = 10.0;

    /// <summary>The GRU's width in the agent network (the paper and pymarl: 64).</summary>
    public int RnnHiddenDim { get; init; } = 64;

    /// <summary>The mixing network's hidden width (the paper and pymarl: 32).</summary>
    public int MixingEmbedDim { get; init; } = 32;

    /// <summary>
    /// The layers in each weight hypernetwork: 1 in the paper (a linear layer), 2 in pymarl's qmix.yaml (a ReLU layer of
    /// <see cref="HypernetEmbed"/> units, then the linear one).
    /// </summary>
    public int HypernetLayers { get; init; } = 1;

    /// <summary>The hidden width of two-layer hypernetworks (pymarl: 64). Read only when <see cref="HypernetLayers"/> is 2.</summary>
    public int HypernetEmbed { get; init; } = 64;

    /// <summary>Whether each agent's input includes its previous action, one-hot (the paper and pymarl: yes).</summary>
    public bool IncludeLastAction { get; init; } = true;

    /// <summary>Whether each agent's input includes its id, one-hot, so the shared network can tell agents apart (yes).</summary>
    public bool IncludeAgentId { get; init; } = true;

    /// <summary>
    /// Double Q-learning targets: the target networks evaluate the live agent network's greedy action rather than their
    /// own max. Off in the paper (eq. 6); on in pymarl's qmix.yaml.
    /// </summary>
    public bool DoubleQ { get; init; }

    /// <summary>
    /// Averages the squared TD error over the batch's filled steps rather than summing it (the paper's eq. 6 sums;
    /// pymarl averages).
    /// </summary>
    public bool MeanLoss { get; init; }

    /// <summary>The environment steps over which ε anneals linearly from <c>EpsilonStart</c> to <c>EpsilonEnd</c> (50000).</summary>
    public int EpsilonAnnealSteps { get; init; } = 50000;

    /// <summary>RMSprop's smoothing constant α (pymarl: 0.99).</summary>
    public double RmsPropAlpha { get; init; } = 0.99;

    /// <summary>RMSprop's ε (pymarl: 1e-5).</summary>
    public double RmsPropEpsilon { get; init; } = 1e-5;

    /// <summary>
    /// Replaces the paper's RMSprop. It steps the agent and mixing networks' parameters together, from the gradient
    /// already clipped to <c>MaxGradientNorm</c>.
    /// </summary>
    public IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? Optimizer { get; init; }

    /// <summary>
    /// Creates the optimizer for the joint agent-and-mixer update. Each agent invokes this once
    /// on its first update. An explicitly supplied optimizer takes precedence.
    /// </summary>
    public Func<IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>>? OptimizerFactory { get; init; }
}

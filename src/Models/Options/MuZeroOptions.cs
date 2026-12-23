using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for MuZero agents (Schrittwieser et al., 2020).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The defaults are the paper's Atari settings. The paper's networks read images and have 16 residual blocks; the ones
/// here are perceptrons over a vector, whose sizes the paper does not give.
/// </para>
/// <para><b>For Beginners:</b> MuZero learns a small model of the game: what a situation is worth, which moves look good
/// and what each move leads to. Before every move it plays out many short futures inside that model and picks the move
/// it looked at most. These options set the size of the model, how long it thinks (<see cref="NumSimulations"/>) and how
/// it learns.
/// </para>
/// </remarks>
[PaperDefault(nameof(BatchSize), 1024, Source = "Schrittwieser et al. 2020, Appendix G")]
[PaperDefault(nameof(ReplayBufferSize), 1000000, Source = "Schrittwieser et al. 2020, authors' pseudocode: window_size")]
[PaperDefault(nameof(DiscountFactor), 0.997, Source = "Schrittwieser et al. 2020, Appendix G")]
[PaperDefault(nameof(PriorityAlpha), 1.0, Source = "Schrittwieser et al. 2020, Appendix G")]
[PaperDefault(nameof(PriorityBeta), 1.0, Source = "Schrittwieser et al. 2020, Appendix G")]
public class MuZeroOptions<T> : OffPolicyAgentOptions<T>
{
    /// <summary>Initializes the options with the paper's Atari values.</summary>
    public MuZeroOptions()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        DiscountFactor = numOps.FromDouble(0.997);
        LearningRate = numOps.FromDouble(0.05);
        BatchSize = 1024;
        ReplayBufferSize = 1_000_000;
        UsePrioritizedReplay = true;
        PriorityAlpha = 1.0;
        PriorityBeta = 1.0;
        PriorityBetaFinal = 1.0;
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    public MuZeroOptions(MuZeroOptions<T> other) : base(other)
    {
        LearningRate = other.LearningRate;
        LearningRateDecay = other.LearningRateDecay;
        LearningRateDecaySteps = other.LearningRateDecaySteps;
        Momentum = other.Momentum;
        WeightDecay = other.WeightDecay;
        ValueLossWeight = other.ValueLossWeight;
        LatentStateSize = other.LatentStateSize;
        RepresentationLayers = new List<int>(other.RepresentationLayers);
        DynamicsLayers = new List<int>(other.DynamicsLayers);
        PredictionLayers = new List<int>(other.PredictionLayers);
        SupportSize = other.SupportSize;
        NumSimulations = other.NumSimulations;
        PUCTConstant = other.PUCTConstant;
        PUCTBase = other.PUCTBase;
        RootDirichletAlpha = other.RootDirichletAlpha;
        RootExplorationFraction = other.RootExplorationFraction;
        VisitTemperature = other.VisitTemperature;
        VisitTemperatureDecay = other.VisitTemperatureDecay;
        VisitTemperatureDecaySteps = new List<int>(other.VisitTemperatureDecaySteps);
        UnrollSteps = other.UnrollSteps;
        TDSteps = other.TDSteps;
        OptimizerFactory = other.OptimizerFactory;
    }

    /// <summary>The learning rate at the start.</summary>
    [PaperDefault(0.05, Source = "Schrittwieser et al. 2020, Appendix G")]
    public T LearningRate { get; set; }

    /// <summary>
    /// What the learning rate is multiplied by over <see cref="LearningRateDecaySteps"/> updates, a little at every update;
    /// 1 keeps it constant.
    /// </summary>
    [PaperDefault(0.1, Source = "Schrittwieser et al. 2020, Appendix G")]
    public double LearningRateDecay { get; set; } = 0.1;

    /// <summary>The number of updates over which the learning rate falls by <see cref="LearningRateDecay"/>.</summary>
    [PaperDefault(350000, Source = "Schrittwieser et al. 2020, Appendix G")]
    public int LearningRateDecaySteps { get; set; } = 350_000;

    /// <summary>The momentum of stochastic gradient descent.</summary>
    [PaperDefault(0.9, Source = "Schrittwieser et al. 2020, Appendix G")]
    public double Momentum { get; set; } = 0.9;

    /// <summary>The L2 penalty c of the loss: c / 2 times every squared weight, so c times the weight in the gradient.</summary>
    [PaperDefault(1e-4, Source = "Schrittwieser et al. 2020, Appendix G")]
    public double WeightDecay { get; set; } = 1e-4;

    /// <summary>What the value loss counts for beside the policy and reward losses. The paper uses 0.25 for Reanalyze.</summary>
    [PaperDefault(1.0, Source = "Schrittwieser et al. 2020, Equation 1")]
    public double ValueLossWeight { get; set; } = 1.0;

    /// <summary>The number of values in the model's own state.</summary>
    public int LatentStateSize { get; set; } = 256;

    /// <summary>The widths of the hidden layers of the representation function (observation to model state).</summary>
    public List<int> RepresentationLayers { get; set; } = new List<int> { 256, 256 };

    /// <summary>The widths of the hidden layers of the dynamics function (model state and action to the next, with its reward).</summary>
    public List<int> DynamicsLayers { get; set; } = new List<int> { 256, 256 };

    /// <summary>The widths of the hidden layers of the prediction function (model state to policy and value).</summary>
    public List<int> PredictionLayers { get; set; } = new List<int> { 256, 256 };

    /// <summary>
    /// The largest scaled value and reward S: both are predicted as probabilities of the whole numbers from -S to S, after
    /// the scaling h(x) = sign(x) (sqrt(|x| + 1) - 1) + 0.001 x. 0 predicts plain numbers and trains them with a squared
    /// error, as the paper does for board games.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> 300 covers returns up to about 60,000. With small rewards, 10 (returns up to about 119) is
    /// enough and trains faster.
    /// </para>
    /// </remarks>
    [PaperDefault(300, Source = "Schrittwieser et al. 2020, Appendix F: a support of 601 from -300 to 300")]
    public int SupportSize { get; set; } = 300;

    /// <summary>The number of simulations of the search before every action.</summary>
    [PaperDefault(50, Source = "Schrittwieser et al. 2020, Appendix D")]
    public int NumSimulations { get; set; } = 50;

    /// <summary>The constant c1 of the search's pUCT rule: how much the policy counts beside the values found.</summary>
    [PaperDefault(1.25, Source = "Schrittwieser et al. 2020, Appendix B")]
    public double PUCTConstant { get; set; } = 1.25;

    /// <summary>The constant c2 of the search's pUCT rule: the number of visits at which the policy starts to count more.</summary>
    [PaperDefault(19652.0, Source = "Schrittwieser et al. 2020, Appendix B")]
    public double PUCTBase { get; set; } = 19652.0;

    /// <summary>The concentration of the Dirichlet noise mixed into the root's policy while training.</summary>
    [PaperDefault(0.25, Source = "Schrittwieser et al. 2020, authors' pseudocode for Atari: dirichlet_alpha")]
    public double RootDirichletAlpha { get; set; } = 0.25;

    /// <summary>The share of that noise in the root's policy.</summary>
    [PaperDefault(0.25, Source = "Schrittwieser et al. 2020, authors' pseudocode: root_exploration_fraction")]
    public double RootExplorationFraction { get; set; } = 0.25;

    /// <summary>
    /// The temperature t at the start of training: an action is drawn with probability proportional to its visits to the
    /// power 1 / t. 0 takes the most visited action.
    /// </summary>
    [PaperDefault(1.0, Source = "Schrittwieser et al. 2020, Appendix D")]
    public double VisitTemperature { get; set; } = 1.0;

    /// <summary>What the temperature is multiplied by at each of <see cref="VisitTemperatureDecaySteps"/>.</summary>
    [PaperDefault(0.5, Source = "Schrittwieser et al. 2020, Appendix D: 1, then 0.5, then 0.25")]
    public double VisitTemperatureDecay { get; set; } = 0.5;

    /// <summary>The numbers of updates after which the temperature falls; none keeps it constant.</summary>
    [PaperDefault(new[] { 500000, 750000 }, Source = "Schrittwieser et al. 2020, Appendix D")]
    public List<int> VisitTemperatureDecaySteps { get; set; } = new List<int> { 500_000, 750_000 };

    /// <summary>The number of steps K the model is unrolled in training.</summary>
    [PaperDefault(5, Source = "Schrittwieser et al. 2020, Appendix G")]
    public int UnrollSteps { get; set; } = 5;

    /// <summary>The number of rewards n in a value target before the search's value of the state n steps on.</summary>
    [PaperDefault(10, Source = "Schrittwieser et al. 2020, Appendix G")]
    public int TDSteps { get; set; } = 10;

    /// <summary>
    /// Makes the optimizer that trains the three functions together; null uses stochastic gradient descent with
    /// <see cref="LearningRate"/>, <see cref="Momentum"/> and <see cref="WeightDecay"/>. It must return a new optimizer on
    /// every call.
    /// </summary>
    public Func<IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>>? OptimizerFactory { get; set; }
}

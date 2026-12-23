using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Dreamer agents (Hafner et al. 2020, "Dream to Control: Learning Behaviors by
/// Latent Imagination", ICLR 2020).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Dreamer learns a recurrent state-space model (RSSM) of the environment from sequences of experience and
/// then learns an actor and a value model purely from trajectories imagined inside that model. The model
/// state is the pair of a deterministic recurrent state h_t and a stochastic Gaussian state z_t; the
/// representation model q(z_t | h_t, o_t) infers z_t from the observation, the transition model
/// p(z_t | h_t) predicts it without the observation, and the observation, reward and discount models read
/// the combined state (paper Section 4, Equations 9-10; Appendix A). The paper writes the representation model
/// as p and the transition model as q; these docs use the RSSM's posterior (q) and prior (p) names instead.
/// </para>
/// <para><b>For Beginners:</b>
/// Dreamer learns a "mental model" of how the environment works, then uses that
/// model to imagine future scenarios and learn from them - like practising a game in your head.
///
/// Key components:
/// - **World Model (RSSM)**: Learns environment dynamics in a compact latent space
/// - **Representation Model**: Combines the memory with the current observation
/// - **Transition Model**: Predicts the next latent state without seeing the observation
/// - **Reward / Discount Models**: Predict rewards and whether the episode continues
/// - **Actor and Value Models**: Learn the policy from imagined trajectories
///
/// Advantages: very sample efficient, because most learning happens in imagination.
/// </para>
/// </remarks>
[PaperDefault(nameof(BatchSize), 50, Source = "Hafner et al. 2020, Appendix A: batches of 50 sequences")]
[PaperDefault(nameof(WarmupSteps), 2500, Source = "Hafner et al. 2020, Appendix A: 5 seed episodes of 1000 environment steps with an action repeat of 2")]
[PaperDefault(nameof(TrainFrequency), 500, Source = "Hafner et al. 2020, Appendix A: one training phase per episode of 1000 environment steps with an action repeat of 2")]
[PaperDefault(nameof(GradientSteps), 100, Source = "Hafner et al. 2020, Appendix A: C = 100")]
[PaperDefault(nameof(DiscountFactor), 0.99, Source = "Hafner et al. 2020, Appendix A")]
public class DreamerOptions<T> : OffPolicyAgentOptions<T>
{
    /// <summary>Creates the settings of the paper's DeepMind Control Suite experiments.</summary>
    /// <remarks>
    /// The agent acts at random for the first <c>WarmupSteps</c> = 2500 steps, then makes <c>GradientSteps</c> = 100 updates after
    /// every <c>TrainFrequency</c> = 500 steps. Those are the paper's 5 seed episodes and one training phase for each episode, with
    /// episodes of 500 actions.
    /// </remarks>
    public DreamerOptions()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        LearningRate = numOps.FromDouble(6e-4);
        ActorLearningRate = numOps.FromDouble(8e-5);
        ValueLearningRate = numOps.FromDouble(8e-5);
        DiscountFactor = numOps.FromDouble(0.99);
        BatchSize = 50;
        ActionSize = 1;
        WarmupSteps = 2500;
        RandomWarmupActions = true;
        TrainFrequency = 500;
        GradientSteps = 100;
    }

    /// <summary>Copies <paramref name="other"/>.</summary>
    /// <param name="other">The options to copy.</param>
    public DreamerOptions(DreamerOptions<T> other) : base(other)
    {
        LearningRate = other.LearningRate;
        ActorLearningRate = other.ActorLearningRate;
        ValueLearningRate = other.ValueLearningRate;
        DeterministicSize = other.DeterministicSize;
        StochasticSize = other.StochasticSize;
        HiddenSize = other.HiddenSize;
        BatchLength = other.BatchLength;
        ImaginationHorizon = other.ImaginationHorizon;
        Lambda = other.Lambda;
        KLScale = other.KLScale;
        FreeNats = other.FreeNats;
        RewardScale = other.RewardScale;
        ContinueScale = other.ContinueScale;
        ExplorationNoise = other.ExplorationNoise;
        MaxGradientNorm = other.MaxGradientNorm;
        OptimizerFactory = other.OptimizerFactory;
    }

    /// <summary>The Adam step size of every part of the world model (6e-4).</summary>
    [PaperDefault(6e-4, Source = "Hafner et al. 2020, Appendix A")]
    public T LearningRate { get; set; }

    /// <summary>
    /// The action model's Adam step size (8e-5).
    /// </summary>
    [PaperDefault(8e-5, Source = "Hafner et al. 2020, Appendix A")]
    public T ActorLearningRate { get; set; }

    /// <summary>
    /// The value model's Adam step size (8e-5).
    /// </summary>
    [PaperDefault(8e-5, Source = "Hafner et al. 2020, Appendix A")]
    public T ValueLearningRate { get; set; }

    /// <summary>
    /// The width of the recurrent state h_t and of the RSSM's own layers (200).
    /// </summary>
    [PaperDefault(200, Source = "Hafner et al. 2020, Appendix A, and the authors' code")]
    public int DeterministicSize { get; set; } = 200;

    /// <summary>
    /// The number of Gaussian values in the stochastic state z_t (30).
    /// </summary>
    [PaperDefault(30, Source = "Hafner et al. 2020, Appendix A, and the authors' code")]
    public int StochasticSize { get; set; } = 30;

    /// <summary>
    /// The width of the dense layers in the encoder and in the observation, reward, discount, action and value models: 300 in the
    /// paper, 400 in the authors' code.
    /// </summary>
    [PaperDefault(300, Source = "Hafner et al. 2020, Appendix A")]
    public int HiddenSize { get; set; } = 300;

    /// <summary>
    /// The transitions in each sequence (50). While no stored episode is that long, sequences are as long as the longest one.
    /// </summary>
    [PaperDefault(50, Source = "Hafner et al. 2020, Appendix A")]
    public int BatchLength { get; set; } = 50;

    /// <summary>
    /// H, the imagined steps from every start (15).
    /// </summary>
    [PaperDefault(15, Source = "Hafner et al. 2020, Appendix A")]
    public int ImaginationHorizon { get; set; } = 15;

    /// <summary>
    /// The lambda of Equation 6: 0 uses one-step value estimates, 1 the whole imagined horizon (0.95).
    /// </summary>
    [PaperDefault(0.95, Source = "Hafner et al. 2020, Appendix A")]
    public double Lambda { get; set; } = 0.95;

    /// <summary>
    /// The weight of the KL divergence between posterior and prior (1).
    /// </summary>
    [PaperDefault(1.0, Source = "Hafner et al. 2020, Equation 10")]
    public double KLScale { get; set; } = 1.0;

    /// <summary>
    /// The KL divergence below which it is not trained, in nats (3).
    /// </summary>
    [PaperDefault(3.0, Source = "Hafner et al. 2020, Appendix A")]
    public double FreeNats { get; set; } = 3.0;

    /// <summary>
    /// The weight of the reward model's loss (1).
    /// </summary>
    [PaperDefault(1.0, Source = "Hafner et al. 2020, Equation 10")]
    public double RewardScale { get; set; } = 1.0;

    /// <summary>
    /// The weight of the discount model's loss (10, the authors' <c>pcont_scale</c>). The model learns where episodes really end;
    /// an episode that a time limit cut does not count. 0 leaves it out, as the authors do for the DeepMind Control Suite, whose
    /// tasks never end early.
    /// </summary>
    [PaperDefault(10.0, Source = "authors' code, github.com/danijar/dreamer: pcont_scale")]
    public double ContinueScale { get; set; } = 10.0;

    /// <summary>
    /// The standard deviation of the Gaussian noise added to actions while training (0.3).
    /// </summary>
    [PaperDefault(0.3, Source = "Hafner et al. 2020, Appendix A")]
    public double ExplorationNoise { get; set; } = 0.3;

    /// <summary>
    /// The largest gradient norm of the world model, the action model and the value model, each as one group (100); 0 means no
    /// limit.
    /// </summary>
    [PaperDefault(100.0, Source = "Hafner et al. 2020, Appendix A")]
    public double MaxGradientNorm { get; set; } = 100.0;

    /// <summary>
    /// Makes one optimizer for each of the agent's networks; null means Adam at the rates above. The gradients it gets are already
    /// limited to <see cref="MaxGradientNorm"/>.
    /// </summary>
    public Func<IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>>? OptimizerFactory { get; set; }
}

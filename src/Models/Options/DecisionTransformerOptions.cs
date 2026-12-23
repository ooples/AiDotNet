using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Decision Transformer agents.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Decision Transformer treats RL as sequence modeling, using transformer architecture
/// to model trajectories conditioned on desired returns.
/// </para>
/// <para><b>For Beginners:</b>
/// Decision Transformer is a radically different approach to RL. Instead of learning
/// "what action is best", it learns "what action was taken when the outcome was X".
/// Then at test time, you tell it "I want outcome X" and it generates actions.
///
/// Key innovation:
/// - **Sequence Modeling**: Uses transformers (like GPT) instead of RL algorithms
/// - **Return Conditioning**: Specify desired return, get action sequence
/// - **Offline-Friendly**: Works excellently with fixed datasets
/// - **No Value Functions**: No Q-networks or critics needed
///
/// Think of it like: "Show me examples of successful chess games, and I'll learn
/// to play moves that lead to success."
///
/// Famous for: Berkeley/Meta research showing transformers can replace RL algorithms
/// </para>
/// </remarks>
[PaperDefault(nameof(LearningRate), 1e-4, Source = "Chen et al. 2021, Table 9")]
[PaperDefault(nameof(EmbeddingDim), 128, Source = "Chen et al. 2021, Table 9")]
[PaperDefault(nameof(NumLayers), 3, Source = "Chen et al. 2021, Table 9")]
[PaperDefault(nameof(NumHeads), 1, Source = "Chen et al. 2021, Table 9")]
[PaperDefault(nameof(ContextLength), 20, Source = "Chen et al. 2021, Table 9: 20 for HalfCheetah, Hopper and Walker")]
[PaperDefault(nameof(DropoutRate), 0.1, Source = "Chen et al. 2021, Table 9")]
[PaperDefault(nameof(BatchSize), 64, Source = "Chen et al. 2021, Table 9")]
[PaperDefault(nameof(WeightDecay), 1e-4, Source = "Chen et al. 2021, Table 9")]
[PaperDefault(nameof(MaxGradientNorm), 0.25, Source = "Chen et al. 2021, Table 9: grad norm clip")]
[PaperDefault(nameof(WarmupSteps), 100000, Source = "Chen et al. 2021, Table 9: linear warmup for the first 10^5 training steps")]
[PaperDefault(nameof(MaxEpisodeLength), 1000, Source = "authors' code, github.com/kzl/decision-transformer: max_ep_len")]
public class DecisionTransformerOptions<T> : ModelOptions
{
    /// <summary>Creates the settings of the paper's Gym experiments (appendix A, Table 9).</summary>
    public DecisionTransformerOptions()
    {
        LearningRate = MathHelper.GetNumericOperations<T>().FromDouble(1e-4);
    }

    /// <summary>Copies <paramref name="other"/>.</summary>
    /// <param name="other">The options to copy.</param>
    public DecisionTransformerOptions(DecisionTransformerOptions<T> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        Seed = other.Seed;
        StateSize = other.StateSize;
        ActionSize = other.ActionSize;
        IsContinuous = other.IsContinuous;
        EmbeddingDim = other.EmbeddingDim;
        NumLayers = other.NumLayers;
        NumHeads = other.NumHeads;
        ContextLength = other.ContextLength;
        DropoutRate = other.DropoutRate;
        MaxEpisodeLength = other.MaxEpisodeLength;
        ReturnScale = other.ReturnScale;
        TargetReturn = other.TargetReturn;
        NormalizeStates = other.NormalizeStates;
        BatchSize = other.BatchSize;
        WeightDecay = other.WeightDecay;
        MaxGradientNorm = other.MaxGradientNorm;
        WarmupSteps = other.WarmupSteps;
        BufferSize = other.BufferSize;
        SaveReplayBuffer = other.SaveReplayBuffer;
        LearningRate = other.LearningRate;
        Optimizer = other.Optimizer;
        OptimizerFactory = other.OptimizerFactory;
    }

    /// <summary>The step size AdamW reaches after the warmup (1e-4).</summary>
    public T LearningRate { get; init; }

    /// <summary>
    /// Number of features in one observation.
    /// </summary>
    public int StateSize { get; init; } = 16;

    /// <summary>
    /// Number of discrete actions, or the length of a continuous action.
    /// </summary>
    public int ActionSize { get; init; } = 4;

    /// <summary>
    /// Whether actions are continuous (tanh outputs and mean squared error, the Gym model) or discrete (logits over one-hot
    /// actions and cross-entropy, as in the Atari experiments). Default: true.
    /// </summary>
    public bool IsContinuous { get; init; } = true;

    /// <summary>
    /// Width of every token (128).
    /// </summary>
    public int EmbeddingDim { get; init; } = 128;

    /// <summary>
    /// Number of transformer blocks (3).
    /// </summary>
    public int NumLayers { get; init; } = 3;

    /// <summary>
    /// Number of attention heads (1).
    /// </summary>
    public int NumHeads { get; init; } = 1;

    /// <summary>
    /// K, the timesteps the model reads: three tokens each (20).
    /// </summary>
    public int ContextLength { get; init; } = 20;

    /// <summary>
    /// Dropout during training, on the tokens, the attention and both residual paths (0.1).
    /// </summary>
    public double DropoutRate { get; init; } = 0.1;

    /// <summary>
    /// Size of the learned timestep embedding; later timesteps use its last entry (1000, the length of a Gym episode).
    /// </summary>
    public int MaxEpisodeLength { get; init; } = 1000;

    /// <summary>
    /// What returns-to-go are divided by before they are embedded (1). It depends on the size of the rewards: the authors' code
    /// uses 1000 for HalfCheetah, Hopper and Walker, and 10 for Reacher.
    /// </summary>
    public double ReturnScale { get; init; } = 1.0;

    /// <summary>
    /// The return asked for at the start of an episode; null asks for the best return an episode of the data has reached.
    /// </summary>
    public double? TargetReturn { get; init; }

    /// <summary>
    /// Whether states are standardized with the stored data's mean and standard deviation, as in the authors' code (yes).
    /// </summary>
    public bool NormalizeStates { get; init; } = true;

    /// <summary>
    /// Sequences in one update (64).
    /// </summary>
    public int BatchSize { get; set; } = 64;

    /// <summary>
    /// Decoupled weight decay (1e-4).
    /// </summary>
    public double WeightDecay { get; init; } = 1e-4;

    /// <summary>
    /// The largest norm of all gradients together (0.25); 0 means no limit.
    /// </summary>
    public double MaxGradientNorm { get; init; } = 0.25;

    /// <summary>
    /// Updates over which the learning rate rises linearly to <see cref="LearningRate"/>; 0 starts with the full rate. The
    /// paper warms up over the first 10^5 updates, the default of the authors' code is 10^4.
    /// </summary>
    public int WarmupSteps { get; set; } = 100_000;

    /// <summary>
    /// Transitions kept; the oldest episodes are dropped first (1000000).
    /// </summary>
    public int BufferSize { get; init; } = 1_000_000;

    /// <summary>
    /// Whether saving or cloning the agent includes its episodes, so that training continues exactly where it stopped. Turn it
    /// off for a smaller file when the agent will only be used, not trained further.
    /// </summary>
    public bool SaveReplayBuffer { get; init; } = true;

    /// <summary>
    /// The optimizer that updates the transformer; null means AdamW as in the paper. It brings its own learning rate, schedule,
    /// weight decay and gradient limit.
    /// </summary>
    public IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? Optimizer { get; init; }

    /// <summary>
    /// Makes the optimizer when <see cref="Optimizer"/> is null: called once for each agent, so agents built from the same
    /// options do not share one.
    /// </summary>
    public Func<IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>>? OptimizerFactory { get; init; }
}

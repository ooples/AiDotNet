using AiDotNet.Helpers;
using System.Buffers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Attention;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Implements a multi-head attention layer for neural networks, a key component in transformer architectures.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Multi-head attention is like having multiple "experts" look at the same information
/// from different perspectives. Each "head" focuses on different parts of the input, allowing the model
/// to capture various relationships in the data simultaneously. This is similar to how you might ask
/// several friends for advice on a decision - each person might notice different important factors.
/// </para>
/// <para>
/// <b>Thread Safety:</b> This layer is not thread-safe. Each layer instance maintains internal state
/// during forward and backward passes. If you need concurrent execution, use separate layer instances
/// per thread or synchronize access to shared instances.
/// </para>
/// </remarks>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.AttentionComputation)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, Cost = ComputeCost.High, TestInputShape = "1, 4, 64", TestConstructorArgs = "4, 16")]
// Roles from this layer's own arithmetic, not from convention: ForwardInternal states "Last two
// dimensions are [sequence, embedding_dim]; all preceding dimensions are treated as batch dimensions",
// and OnFirstForward guards rank>=2 while checking input.Shape[^1] == headCount * headDimension.
//
// SHAPE-PRESERVING, and the file says so in two places. OnFirstForward builds declaredOutput as all
// LayerShape.Dynamic with only the trailing entry pinned to _embeddingDimension - and since the guard
// immediately above it already rejects any input whose last axis differs from _embeddingDimension, that
// pin is the input's own width restated. The reshape at the end of ForwardInternal confirms it directly:
// outputShape copies _originalQueryShape for every leading axis, then sets [^2] = seqLengthQ and
// [^1] = embeddingDimension. Input shape in, same shape out. So every relation below is Same -
// deliberately NOT Fixed(_embeddingDimension), which would read as a claim the layer resizes the feature
// axis when it only validates it.
//
// The sequence axis is emphatically NOT this layer's to fix - the comment at OnFirstForward records a
// real defect where adopting a guessed seq=1 made the layer report [1, 128] and then produce [4, 128].
//
// BatchOptional covers rank 2 as [Time, Features] - the unbatched form ForwardInternal handles
// explicitly ("2D [seq, dim] -> batch=1, seq, dim") - and rank 3 as [Batch, Time, Features], the rank
// this layer is tested at. Rank 1 is deliberately NOT declared even though ForwardInternal reshapes it
// to [1, dim]: OnFirstForward throws for rank<2, so the resolve path never reaches that branch.
// Ranks above 3 run too (leading axes are flattened into batch and restored), but each extra leading
// axis would need a distinct role to be named by a relation, and there is no second batch-like role.
//
// Multi-input (query/key/value ports) is safe to contract against ONE input here because the output
// tracks the QUERY alone: ForwardTracedPorts requires "query" and defaults K and V to it, and the final
// reshape reads _originalQueryShape and seqLengthQ. A cross-attention K/V of a different length does not
// move the output.
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Input,
    Note = "Trailing axis is the embedding width and must equal headCount * headDimension.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class MultiHeadAttentionLayer<T> : LayerBase<T>, IAuxiliaryLossLayer<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Written by hand even though every relation is <c>Same</c>, because the generator derives its arms
    /// from the DECLARED axis count and would therefore answer only for rank 3 - leaving the rank-2
    /// <c>[Time, Features]</c> form that <c>BatchOptional</c> accepts, and that <c>ForwardInternal</c>
    /// handles explicitly ("2D [seq, dim] -&gt; batch=1, seq, dim"), silently unresolvable. A contract
    /// that declines on a form its own layout advertises is the failure mode these declarations exist to
    /// remove.
    /// </para>
    /// <para>
    /// Both arms are pure passthrough. Neither axis is this layer's to change: the sequence length comes
    /// from the QUERY and is copied into the output reshape as <c>seqLengthQ</c>, and the embedding width
    /// is validated against <c>_embeddingDimension</c> on the way in rather than chosen on the way out.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        OutputAxisContract Pass(TensorAxis a) => new(a, AxisRelation.Same(a));

        return inputRank switch
        {
            // Unbatched [Time, Features] - the rank-2 reading of the BatchOptional layout above.
            2 => new[] { Pass(TensorAxis.Time), Pass(TensorAxis.Features) },
            3 => new[] { Pass(TensorAxis.Batch), Pass(TensorAxis.Time), Pass(TensorAxis.Features) },
            // Rank 1 is rejected by OnFirstForward; ranks above 3 run but have no second batch-like role
            // to name their extra leading axes with, so they decline honestly.
            _ => null,
        };
    }

    /// <summary>
    /// Gets or sets whether auxiliary loss (attention regularization) should be used during training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Attention regularization includes entropy regularization per head and head diversity penalties.
    /// This prevents attention collapse and encourages heads to learn different patterns.
    /// </para>
    /// <para><b>For Beginners:</b> This helps ensure attention heads learn diverse patterns.
    ///
    /// Multi-head attention works best when each head specializes in different aspects:
    /// - Without regularization: Heads might learn redundant patterns
    /// - With regularization: Each head focuses on unique relationships
    ///
    /// Two types of regularization:
    /// 1. Entropy: Prevents attention from being too sharp (focused on one position)
    /// 2. Diversity: Prevents heads from being too similar to each other
    ///
    /// This helps the model:
    /// - Learn more robust representations
    /// - Utilize all attention heads effectively
    /// - Improve generalization to new data
    /// </para>
    /// </remarks>
    public bool UseAuxiliaryLoss { get; set; } = false;

    /// <summary>
    /// Gets or sets the weight for the attention entropy auxiliary loss.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This weight controls how much attention entropy regularization contributes to the total loss.
    /// Typical values range from 0.001 to 0.01.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how much we encourage diverse attention patterns.
    ///
    /// Common values:
    /// - 0.005 (default): Balanced entropy regularization
    /// - 0.001-0.003: Light regularization
    /// - 0.008-0.01: Strong regularization
    ///
    /// Higher values encourage more distributed attention.
    /// </para>
    /// </remarks>
    public T AuxiliaryLossWeight { get; set; }

    /// <summary>
    /// Gets or sets the weight for head diversity penalty.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This encourages different heads to learn different patterns.
    ///
    /// Common values:
    /// - 0.01 (default): Moderate diversity encouragement
    /// - 0.005-0.008: Light diversity
    /// - 0.015-0.02: Strong diversity
    /// </para>
    /// </remarks>
    public T HeadDiversityWeight { get; set; }

    private T _lastEntropyLoss;
    private T _lastDiversityLoss;
    [Scratch]
    private List<Tensor<T>>? _lastHeadOutputs = null;

    // Positional encoding support
    private RotaryPositionalEncodingLayer<T>? _ropeLayer;
    private ALiBiPositionalBiasLayer<T>? _alibiLayer;

    // RoPE / ALiBi hyper-parameters captured at ConfigurePositionalEncoding time so a
    // deserialized layer (which rebuilds via the (headCount, headDimension) ctor and then
    // re-applies ConfigurePositionalEncoding) can restore the SAME rotation frequencies —
    // otherwise a cloned/loaded model with non-default theta or max length would compute a
    // different attention output than the original. Defaults mirror ConfigurePositionalEncoding.
    private double _ropeTheta = 10000.0;
    private int _positionalMaxSequenceLength = 2048;

    /// <summary>
    /// Gets or sets whether causal masking is applied during attention computation.
    /// When true, positions can only attend to earlier positions (autoregressive behavior).
    /// When false, attention is bidirectional (encoder-style).
    /// </summary>
    public bool UseCausalMask { get; set; }

    /// <summary>
    /// An additive logit mask the owning model sets for the duration of one forward: <c>[seqQ, seqKv]</c>
    /// (shared by every batch item) or <c>[batch, seqQ, seqKv]</c>, 0 where a query may attend to a key and
    /// <c>-inf</c> where it may not. Shared by every head, added to <c>QK^T / sqrt(d)</c> before the softmax
    /// (the <c>attn_mask</c> of PyTorch's <c>scaled_dot_product_attention</c>). GraphCodeBERT's graph-guided
    /// attention is the user. Null, the default, masks nothing. Transient: never serialized.
    /// </summary>
    internal Tensor<T>? AdditiveAttentionMask { get; set; }

    /// <summary>
    /// Gets the positional encoding type used by this attention layer.
    /// </summary>
    public PositionalEncodingType PositionalEncoding { get; private set; } = PositionalEncodingType.None;

    /// <summary>Per-head embedding dimension (headCount × headDimension = embeddingDimension).</summary>
    public int HeadDimension => _headDimension;

    /// <summary>The per-head width of the query, key and value projections: <see cref="HeadDimension"/>, or fewer once
    /// structured pruning has narrowed the attention width (read from the projections, so a restored or cloned layer
    /// follows its saved tensors).</summary>
    private int InnerHeadDimension
        => _queryWeights.Rank == 2 && _queryWeights.Shape[1] > 0 && _headCount > 0 ? _queryWeights.Shape[1] / _headCount : _headDimension;

    /// <summary>RoPE base frequency (theta) last passed to <see cref="ConfigurePositionalEncoding"/>.</summary>
    public double RopeTheta => _ropeTheta;

    /// <summary>Maximum sequence length last passed to <see cref="ConfigurePositionalEncoding"/>.</summary>
    public int PositionalMaxSequenceLength => _positionalMaxSequenceLength;

    /// <summary>
    /// Gets the RoPE theta parameter if RoPE is configured, or the default 10000.0.
    /// </summary>
    public double RoPETheta => _ropeLayer?.Theta ?? 10000.0;

    /// <summary>
    /// Optional hook that rewrites the projected queries, keys and values before they are split into
    /// heads. Null by default, in which case the forward pass is unchanged.
    /// </summary>
    /// <remarks>
    /// Set by techniques that steer a FROZEN attention block by editing Q/K/V rather than its output
    /// — UniVST's query blending and key/value AdaIN, for instance. Not part of the layer's
    /// parameters or serialized state: it is a caller-owned strategy, so cloning or reloading a layer
    /// does not carry it along.
    /// </remarks>
    public IQkvTransform<T>? QkvTransform { get; set; }

    /// <summary>
    /// The per-series scale tau of de-stationary attention, <c>[batch]</c> (Liu et al. 2022, eq. 6), or null.
    /// </summary>
    /// <remarks>
    /// With <see cref="DeStationaryTau"/> and <see cref="DeStationaryDelta"/> the logits become
    /// <c>(tau * Q K^T + 1 Delta^T) / sqrt(d_k)</c>: tau restores the scale the series had before normalization and
    /// Delta its per-key offset, which a normalized input has lost. The owning model sets both for one forward and
    /// clears them after it; they are not parameters of this layer. The scores are then materialized (the fused
    /// kernels take neither factor), and the tape carries the gradient into whatever produced them.
    /// </remarks>
    internal Tensor<T>? DeStationaryTau { get; set; }

    /// <summary>
    /// The per-series, per-key offset Delta of de-stationary attention, <c>[batch, keys]</c>, or null. See
    /// <see cref="DeStationaryTau"/>.
    /// </summary>
    internal Tensor<T>? DeStationaryDelta { get; set; }

    /// <summary>
    /// A bias added to the scaled logits, <c>[batch, heads, queries, keys]</c>, or null: <c>Q K^T / sqrt(d_k) + B</c>.
    /// </summary>
    /// <remarks>
    /// For a model that conditions attention on pairwise evidence of its own, such as the signature-augmented bias of
    /// the Signature-Informed Transformer (Hwang and Zohren 2025). Like <see cref="DeStationaryTau"/>, the owning
    /// model sets it for one forward and clears it after; the tape carries the gradient into whatever produced it.
    /// </remarks>
    internal Tensor<T>? AdditiveLogitBias { get; set; }

    // Cached projected Q, K, V for backward pass (4D: [batch, heads, seq, head_dim])
    [Scratch]
    private Tensor<T>? _lastProjectedQueries = null;
    [Scratch]
    private Tensor<T>? _lastProjectedKeys = null;
    [Scratch]
    private Tensor<T>? _lastProjectedValues = null;

    /// <summary>
    /// Tensor of weights for transforming input into query representations.
    /// Shape: [embeddingDimension, embeddingDimension]
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights, Shape = "_embeddingDimension, *(_embeddingDimension)")]
    private Tensor<T> _queryWeights;

    /// <summary>
    /// Tensor of weights for transforming input into key representations.
    /// Shape: [embeddingDimension, embeddingDimension]
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights, Shape = "_embeddingDimension, *(_embeddingDimension)")]
    private Tensor<T> _keyWeights;

    /// <summary>
    /// Tensor of weights for transforming input into value representations.
    /// Shape: [embeddingDimension, embeddingDimension]
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights, Shape = "_embeddingDimension, *(_embeddingDimension)")]
    private Tensor<T> _valueWeights;

    /// <summary>
    /// Tensor of weights for the final output projection.
    /// Shape: [embeddingDimension, embeddingDimension]
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights, Shape = "*(_embeddingDimension), _embeddingDimension")]
    private Tensor<T> _outputWeights;

    /// <summary>
    /// Tensor of biases added to the final output.
    /// Shape: [embeddingDimension]
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Biases, Shape = "_embeddingDimension")]
    private Tensor<T> _outputBias;

    /// <summary>
    /// The query projection's bias, or null when the projection has none (the default). Whisper's attention has one
    /// on the query and value projections and none on the key (Radford et al. 2022).
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Biases, Shape = "*(_embeddingDimension)", Condition = nameof(_useQueryBias))]
    private Tensor<T>? _queryBias;

    /// <summary>The value projection's bias, or null when the projection has none (the default).</summary>
    [TrainableParameter(Role = PersistentTensorRole.Biases, Shape = "*(_embeddingDimension)", Condition = nameof(_useValueBias))]
    private Tensor<T>? _valueBias;

    private bool _useQueryBias;
    private bool _useValueBias;

    /// <summary>
    /// True once <see cref="EnsureInitialized"/> has allocated and populated the
    /// weight/bias tensors. Needed for the lazy-initialization path introduced to
    /// keep DiT-scale transformer stacks from eagerly allocating ~1 GB of Q/K/V/O
    /// projection tensors at construction time.
    /// </summary>
    private bool _isInitialized = true;

    /// <summary>
    /// Cached embedding dimension so <see cref="EnsureInitialized"/> knows what shape to
    /// allocate for the weight tensors when taking the lazy path. InputShape[1] carries
    /// the same value but reading the field is clearer and avoids array indexing in a
    /// hot path.
    /// </summary>
    private readonly int _embeddingDimension;

    /// <summary>
    /// Cached input from the forward pass for use in the backward pass.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastInput;

    [Scratch]
    private Tensor<T>? _lastQueryInput;
    [Scratch]
    private Tensor<T>? _lastKeyInput;
    [Scratch]
    private Tensor<T>? _lastValueInput;

    /// <summary>
    /// Cached output from the forward pass for use in the backward pass.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastOutput;

    /// <summary>
    /// Cached pre-activation output (before activation function) for computing
    /// activation derivative correctly. GELU and other activations need the
    /// pre-activation input to compute derivatives, not the post-activation output.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastPreActivationOutput;

    /// <summary>
    /// Cached attention context (pre-projection input) for computing output weights gradient.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastAttentionContext;

    /// <summary>
    /// Cached attention scores from the forward pass for use in the backward pass.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastAttentionScores;

    /// <summary>
    /// Tensor storing gradients for query weights calculated during backward pass.
    /// Shape: [embeddingDimension, embeddingDimension]
    /// </summary>
    [Scratch]
    private Tensor<T>? _queryWeightsGradient;

    /// <summary>
    /// Tensor storing gradients for key weights calculated during backward pass.
    /// Shape: [embeddingDimension, embeddingDimension]
    /// </summary>
    [Scratch]
    private Tensor<T>? _keyWeightsGradient;

    /// <summary>
    /// Tensor storing gradients for value weights calculated during backward pass.
    /// Shape: [embeddingDimension, embeddingDimension]
    /// </summary>
    [Scratch]
    private Tensor<T>? _valueWeightsGradient;

    /// <summary>
    /// Tensor storing gradients for output weights calculated during backward pass.
    /// Shape: [embeddingDimension, embeddingDimension]
    /// </summary>
    [Scratch]
    private Tensor<T>? _outputWeightsGradient;

    /// <summary>
    /// Tensor storing gradients for output bias calculated during backward pass.
    /// Shape: [embeddingDimension]
    /// </summary>
    [Scratch]
    private Tensor<T>? _outputBiasGradient;

    /// <summary>
    /// The number of attention heads in this layer.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Think of this as the number of "experts" or different perspectives
    /// that will analyze the same input data.
    /// </remarks>
    private readonly int _headCount;

    /// <summary>
    /// The size of each attention head.
    /// </summary>
    private readonly int _headDimension;

    /// <summary>
    /// Number of adjacent projected frames combined into one attention position.
    /// A value of one preserves ordinary multi-head attention.
    /// </summary>
    private int _attentionGroupSize = 1;

    /// <summary>
    /// Configures projected-frame grouping for EfficientConformer attention.
    /// </summary>
    /// <param name="groupSize">Number of adjacent frames per attention position.</param>
    /// <returns>This layer.</returns>
    /// <summary>
    /// Gives the query and/or value projections a bias, as Whisper's attention has (the key projection never does:
    /// a bias on the keys adds the same score to every key of a query and cancels in the softmax).
    /// </summary>
    /// <param name="query">Whether the query projection has a bias.</param>
    /// <param name="value">Whether the value projection has a bias.</param>
    /// <returns>This layer.</returns>
    /// <exception cref="InvalidOperationException">The weights are already allocated.</exception>
    public MultiHeadAttentionLayer<T> ConfigureProjectionBiases(bool query, bool value)
    {
        if (_isInitialized)
            throw new InvalidOperationException(
                "Projection biases must be configured before the attention's weights are allocated (its first forward).");

        _useQueryBias = query;
        _useValueBias = value;
        return this;
    }

    /// <summary>Whether the query or value projection has a bias; see <see cref="ConfigureProjectionBiases"/>.</summary>
    public bool HasProjectionBiases => _useQueryBias || _useValueBias;

    public MultiHeadAttentionLayer<T> ConfigureAttentionGrouping(int groupSize)
    {
        if (groupSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(groupSize), "Attention group size must be positive.");

        _attentionGroupSize = groupSize;
        return this;
    }

    /// <summary>
    /// Probability with which each post-softmax attention weight is zeroed during training (0 = disabled).
    /// </summary>
    private double _attentionDropoutRate;

    /// <summary>
    /// Inverted-dropout sublayer applied to the attention probabilities; null when the rate is zero.
    /// </summary>
    private DropoutLayer<T>? _attentionDropout;

    /// <summary>
    /// Gets the dropout probability applied to the attention weights (the softmax output) during training.
    /// </summary>
    /// <value>A value in [0, 1); 0 means no attention dropout.</value>
    /// <remarks>
    /// <para>
    /// This is the "attention dropout" of the reference transformer implementations (GPT-2's
    /// <c>attn_pdrop</c>, PyTorch's <c>nn.MultiheadAttention(dropout=...)</c>): after
    /// <c>softmax(QK^T / sqrt(d))</c> each weight is zeroed with this probability and the survivors are scaled by
    /// <c>1 / (1 - p)</c>, before the weights multiply V. It is distinct from the residual dropout a transformer
    /// block applies to the attention layer's OUTPUT.
    /// </para>
    /// <para><b>For Beginners:</b> Each token decides how much to "look at" every other token. Attention dropout
    /// randomly hides some of those looks while training, so the model cannot rely on any single connection.
    /// When the model is used for predictions (inference), nothing is hidden.</para>
    /// </remarks>
    public double AttentionDropoutRate => _attentionDropoutRate;

    /// <summary>
    /// Configures dropout on the attention probabilities (the softmax output), active in training mode only.
    /// </summary>
    /// <param name="dropoutRate">Drop probability in [0, 1). 0 disables attention dropout.</param>
    /// <returns>This layer.</returns>
    /// <remarks>
    /// In training mode with a positive rate the layer computes attention explicitly as
    /// <c>Dropout(softmax(QK^T / sqrt(d) + bias)) V</c> with tape-recorded engine ops, so gradients flow through the
    /// same mask the forward used. In inference mode the dropout is the identity and the usual fused kernels run,
    /// so predictions are identical to a layer configured with rate 0.
    /// </remarks>
    public MultiHeadAttentionLayer<T> ConfigureAttentionDropout(double dropoutRate)
    {
        if (double.IsNaN(dropoutRate) || dropoutRate < 0.0 || dropoutRate >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(dropoutRate),
                $"Attention dropout rate must be in [0, 1), got {dropoutRate}.");

        if (_attentionDropout is not null)
        {
            UnregisterSubLayer(_attentionDropout);
            _attentionDropout = null;
        }

        _attentionDropoutRate = dropoutRate;
        if (dropoutRate > 0.0)
        {
            var dropout = new DropoutLayer<T>(dropoutRate);
            dropout.SetTrainingMode(IsTrainingMode);
            if (RandomSeed is int seed)
                dropout.RandomSeed = DeriveAttentionDropoutSeed(seed);
            _attentionDropout = dropout;
            RegisterSubLayer(dropout);
        }

        return this;
    }

    /// <inheritdoc />
    /// <remarks>
    /// The attention-dropout sublayer draws a fresh mask every training forward, so a seeded attention layer
    /// hands it a seed derived from its own; that keeps two identically seeded models bit-identical in training.
    /// </remarks>
    protected override void OnRandomSeedAssigned()
    {
        base.OnRandomSeedAssigned();
        if (_attentionDropout is not null && RandomSeed is int seed)
            _attentionDropout.RandomSeed = DeriveAttentionDropoutSeed(seed);
    }

    private static int DeriveAttentionDropoutSeed(int seed) => unchecked(seed * 31 + 0x5DEECE6);

    /// <summary>
    /// The computation engine (CPU or GPU) for vectorized operations.
    /// </summary>

    /// <summary>
    /// Indicates whether this layer supports training.
    /// </summary>
    public override bool SupportsTraining => true;

    /// <summary>
    /// Gets the number of attention heads in this layer.
    /// </summary>
    public int HeadCount => _headCount;

    /// <summary>
    /// Gets the query projection weights tensor for JIT compilation.
    /// Forces lazy weight allocation if the layer hasn't seen its first
    /// forward yet — callers (e.g. <c>QuantizedAttentionLayer</c>) need
    /// materialized [E, E] tensors, not the [0, 0] lazy placeholders.
    /// </summary>
    public Tensor<T> GetQueryWeights()
    {
        EnsureWeightsAllocated();
        return _queryWeights;
    }

    /// <summary>
    /// Gets the key projection weights tensor for JIT compilation.
    /// </summary>
    public Tensor<T> GetKeyWeights()
    {
        EnsureWeightsAllocated();
        return _keyWeights;
    }

    /// <summary>
    /// Gets the value projection weights tensor for JIT compilation.
    /// </summary>
    public Tensor<T> GetValueWeights()
    {
        EnsureWeightsAllocated();
        return _valueWeights;
    }

    /// <summary>
    /// Gets the output projection weights tensor for JIT compilation.
    /// </summary>
    public Tensor<T> GetOutputWeights()
    {
        EnsureWeightsAllocated();
        return _outputWeights;
    }

    /// <summary>The output projection's bias, allocated if the layer has not run yet. Exposed for weight import.</summary>
    internal Tensor<T> GetOutputBias()
    {
        EnsureWeightsAllocated();
        return _outputBias;
    }

    /// <summary>The query projection's bias, or null when it has none. Exposed for weight import.</summary>
    internal Tensor<T>? GetQueryBias()
    {
        EnsureWeightsAllocated();
        return _queryBias;
    }

    /// <summary>The value projection's bias, or null when it has none. Exposed for weight import.</summary>
    internal Tensor<T>? GetValueBias()
    {
        EnsureWeightsAllocated();
        return _valueBias;
    }

    /// <summary>
    /// Creates a new multi-head attention layer with the specified dimensions and head count.
    /// </summary>
    /// <param name="sequenceLength">The length of the input sequence.</param>
    /// <param name="embeddingDimension">The dimension of each element in the sequence.</param>
    /// <param name="headCount">The number of attention heads to use.</param>
    /// <param name="activationFunction">The activation function to apply (defaults to identity function if null).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor sets up the attention mechanism with:
    /// - sequenceLength: How many items are in your sequence (like words in a sentence)
    /// - embeddingDimension: How much information is stored about each item
    /// - headCount: How many different "perspectives" or "experts" will analyze the data
    /// </para>
    /// </remarks>
    public MultiHeadAttentionLayer(
        [LayerState] int headCount,
        [LayerState] int headDimension,
        IActivationFunction<T>? activationFunction = null,
        IInitializationStrategy<T>? initializationStrategy = null)
        : base(new[] { -1, headCount * headDimension }, new[] { -1, headCount * headDimension },
               activationFunction ?? new IdentityActivation<T>())
    {
        AuxiliaryLossWeight = NumOps.FromDouble(0.005);
        HeadDiversityWeight = NumOps.FromDouble(0.01);
        _lastEntropyLoss = NumOps.Zero;
        _lastDiversityLoss = NumOps.Zero;

        if (headCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(headCount),
                $"headCount must be positive, got {headCount}.");
        if (headDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(headDimension),
                $"headDimension must be positive, got {headDimension}.");

        _headCount = headCount;
        _headDimension = headDimension;
        _embeddingDimension = headCount * headDimension;
        InitializationStrategy = initializationStrategy;

        // Always lazy now. Q/K/V/O projection weights are allocated on first forward
        // (or via EnsureInitialized when GetParameters is called before forward).
        _queryWeights = new Tensor<T>([0, 0]);
        _keyWeights = new Tensor<T>([0, 0]);
        _valueWeights = new Tensor<T>([0, 0]);
        _outputWeights = new Tensor<T>([0, 0]);
        _outputBias = new Tensor<T>([0]);
        _isInitialized = false;
    }

    /// <summary>
    /// Creates a new multi-head attention layer with the specified dimensions and head count.
    /// </summary>
    /// <param name="sequenceLength">The length of the input sequence.</param>
    /// <param name="embeddingDimension">The dimension of each element in the sequence.</param>
    /// <param name="headCount">The number of attention heads to use.</param>
    /// <param name="vectorActivationFunction">The vector activation function to apply (required to disambiguate from IActivationFunction overload).</param>
    public MultiHeadAttentionLayer(
        int headCount,
        int headDimension,
        IVectorActivationFunction<T> vectorActivationFunction,
        IInitializationStrategy<T>? initializationStrategy = null)
        : base(new[] { -1, headCount * headDimension }, new[] { -1, headCount * headDimension }, vectorActivationFunction)
    {
        AuxiliaryLossWeight = NumOps.FromDouble(0.005);
        HeadDiversityWeight = NumOps.FromDouble(0.01);
        _lastEntropyLoss = NumOps.Zero;
        _lastDiversityLoss = NumOps.Zero;

        if (headCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(headCount));
        if (headDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(headDimension));

        _headCount = headCount;
        _headDimension = headDimension;
        _embeddingDimension = headCount * headDimension;
        InitializationStrategy = initializationStrategy;

        _queryWeights = new Tensor<T>([0, 0]);
        _keyWeights = new Tensor<T>([0, 0]);
        _valueWeights = new Tensor<T>([0, 0]);
        _outputWeights = new Tensor<T>([0, 0]);
        _outputBias = new Tensor<T>([0]);
        _isInitialized = false;
    }

    /// <summary>
    /// Resolves shape on first forward; passthrough since output equals input shape.
    /// Validates that input.Shape[^1] == headCount * headDimension.
    /// </summary>
    /// <summary>
    /// Allocates Q/K/V/O, which are sized entirely by <c>_embeddingDimension</c>.
    /// </summary>
    /// <remarks>
    /// The weights never depended on the input — only the sequence axis does — but the allocation
    /// lived solely in <see cref="OnFirstForward"/>, so a layer that had not run a forward reported
    /// five placeholder tensors totalling zero scalars. Deserialize then had 2,328 values and a
    /// layer that believed it had none. Reading the parameter surface now materializes through the
    /// same idempotent path a forward would use, and that path deliberately does NOT re-randomize
    /// weights already installed by a restore or a copy-on-write clone.
    /// </remarks>
    /// <inheritdoc />
    /// <remarks>
    /// Q/K/V/O are <c>embeddingDimension</c> square; only the sequence axis is input-dependent.
    /// </remarks>
    protected override bool ParametersAreConstructionSized => true;

    /// <inheritdoc />
    protected override void EnsureInitialized()
    {
        // Metadata walks may bring up child structure, but must not allocate Q/K/V/O values.
        if (!IsResolvingShapesOnly) EnsureWeightsAllocated();
        base.EnsureInitialized();
    }

    /// <inheritdoc />
    protected override void OnFirstForward(Tensor<T> input)
    {
        int rank = input.Shape.Length;
        if (rank < 2)
            throw new ArgumentException(
                $"MultiHeadAttentionLayer requires rank>=2 input; got rank {rank}.",
                nameof(input));

        int actualEmbed = input.Shape[rank - 1];
        if (actualEmbed != _embeddingDimension)
            throw new ArgumentException(
                $"MultiHeadAttentionLayer was constructed with embeddingDimension={_embeddingDimension} " +
                $"(headCount={_headCount} * headDimension={_headDimension}), but input.Shape[^1]={actualEmbed}.",
                nameof(input));

        // Self-attention preserves the sequence axis rather than fixing it, and the shape reaching
        // this layer during chain resolution can carry a guessed length (seq=1). Adopting that as a
        // concrete commitment made the layer report [1, 128] and then produce [4, 128] per sample.
        // Only the embedding width is fixed at construction.
        var shape = input.Shape.ToArray();
        var declaredOutput = new int[shape.Length];
        for (int i = 0; i < shape.Length; i++) declaredOutput[i] = LayerShape.Dynamic;
        declaredOutput[shape.Length - 1] = _embeddingDimension;
        ResolveShapes(shape, declaredOutput);

        // ResolveShapesOnly (used by InferenceOptimizer.ResolveLazyLayers
        // and similar shape-walker callers) sets IsResolvingShapesOnly so
        // we can skip Q/K/V/O allocation — that path explicitly does NOT
        // call EnsureInitialized and must remain RNG-neutral. Every other
        // entry point (real Forward, ResolveFromShape, GetParameters) does
        // expect weights to be allocated by the time OnFirstForward
        // returns, so the default branch keeps the previous eager
        // allocation behaviour.
        if (!IsResolvingShapesOnly)
        {
            EnsureWeightsAllocated();
        }
    }

    /// <summary>
    /// Configures positional encoding for this attention layer.
    /// </summary>
    /// <param name="encodingType">The type of positional encoding to use.</param>
    /// <param name="ropeTheta">Base frequency for RoPE (default: 10000.0).</param>
    /// <param name="maxSequenceLength">Maximum sequence length for pre-computation (default: 2048).</param>
    public void ConfigurePositionalEncoding(
        PositionalEncodingType encodingType,
        double ropeTheta = 10000.0,
        int maxSequenceLength = 2048)
    {
        PositionalEncoding = encodingType;
        _ropeTheta = ropeTheta;
        _positionalMaxSequenceLength = maxSequenceLength;

        // Keep the recursive layer graph synchronized when positional encoding
        // is configured more than once or after generated sub-layer discovery.
        if (_ropeLayer is not null) UnregisterSubLayer(_ropeLayer);
        if (_alibiLayer is not null) UnregisterSubLayer(_alibiLayer);
        _ropeLayer = null;
        _alibiLayer = null;

        switch (encodingType)
        {
            case PositionalEncodingType.Rotary:
                _ropeLayer = new RotaryPositionalEncodingLayer<T>(
                    maxSequenceLength, _headDimension, ropeTheta);
                RegisterSubLayer(_ropeLayer);
                break;
            case PositionalEncodingType.ALiBi:
                _alibiLayer = new ALiBiPositionalBiasLayer<T>(_headCount, maxSequenceLength);
                RegisterSubLayer(_alibiLayer);
                break;
            case PositionalEncodingType.None:
                break;
            default:
                throw new ArgumentException(
                    $"Unsupported positional encoding type for MultiHeadAttentionLayer: {encodingType}.",
                    nameof(encodingType));
        }
    }

    /// <summary>
    /// Ensures the Q/K/V/O/bias tensors are allocated and populated. Cheap no-op
    /// after the first call. Takes <see cref="LayerBase{T}.InitializationLock"/> so
    /// concurrent forward/parameter queries from different threads observe a single
    /// initialization event.
    /// </summary>
    // Not an override of EnsureInitialized — the TrainableParameterGenerator
    // auto-emits an EnsureInitialized override on MHA because _ropeLayer /
    // _alibiLayer are sub-layers that need sub-layer registration. Our lazy-init
    // logic lives in this differently-named private helper and gets explicitly
    // called from Forward / GetParameters / SetParameters.
    //
    // Called by TryDeclareShape() (AiDotNet#1370) to allocate the Q/K/V/O
    // matrices from constructor-known _embeddingDimension without requiring
    // a forward pass — enabling AiModelBuilder's LoRA wrap path to skip its
    // warmup forward when every layer can declare from ctor args.
    // Kept private because every caller is in this file (PR #1388 review
    // C7e3Y — "Prefer private over internal when the member is only used
    // within its own class"); TryDeclareShape lives in this same partial
    // class so the visibility doesn't need to widen for that path.
    private void EnsureWeightsAllocated()
    {
        if (_isInitialized) return;

        lock (InitializationLock)
        {
            if (_isInitialized) return;

            // Idempotent allocation. If correctly-shaped Q/K/V/O weights are ALREADY present — because
            // they were installed by SetTrainableParameters (deserialize) or shared by a copy-on-write
            // clone before this first forward — mark the layer initialized WITHOUT re-allocating. Re-
            // initializing would overwrite restored/shared TRAINED weights with fresh random ones on a
            // cloned or deserialized model's first forward, silently dropping the training (the #1221
            // Clone_AfterTraining failure class for lazy attention stacks). Those install paths already
            // register the tensors as trainable, so we only flip the initialized flag here.
            // A structurally pruned layer's projections are narrower inside (embedding -> heads x pruned head width).
            int inner = _headCount * InnerHeadDimension;
            if (WeightsAlreadyAllocated(_queryWeights, _embeddingDimension, inner)
                && WeightsAlreadyAllocated(_keyWeights, _embeddingDimension, inner)
                && WeightsAlreadyAllocated(_valueWeights, _embeddingDimension, inner)
                && WeightsAlreadyAllocated(_outputWeights, inner, _embeddingDimension)
                && WeightsAlreadyAllocated(_outputBias, _embeddingDimension)
                && (!_useQueryBias || (_queryBias is not null && WeightsAlreadyAllocated(_queryBias, inner)))
                && (!_useValueBias || (_valueBias is not null && WeightsAlreadyAllocated(_valueBias, inner))))
            {
                _isInitialized = true;
                return;
            }

            // Route lazy-weight allocation through AllocateLazyWeight: when
            // streaming is engaged on the parent network, this calls
            // WeightRegistry.AllocateStreaming which pre-evicts competing
            // pool entries to disk BEFORE the new GC byte[] lands —
            // bounding peak GC heap by the pool budget. For PaLM-E 562B's
            // 64 MHA layers × 4×2.1 GB Q/K/V/O matrices, this is the
            // difference between 134 GB and ~budget-sized peak. When
            // streaming is off (small/medium models), falls back to plain
            // new Tensor<T>(shape) with no overhead.
            // Output bias is small (embed-dim sized) — also routes through
            // AllocateLazyWeight for consistency, but the eviction step is
            // a near-no-op for it.
            _queryWeights = AllocateLazyWeight([_embeddingDimension, _embeddingDimension]);
            _keyWeights = AllocateLazyWeight([_embeddingDimension, _embeddingDimension]);
            _valueWeights = AllocateLazyWeight([_embeddingDimension, _embeddingDimension]);
            _outputWeights = AllocateLazyWeight([_embeddingDimension, _embeddingDimension]);
            _outputBias = AllocateLazyWeight([_embeddingDimension]);

            if (InitializationStrategy is not null && !InitializationStrategy.IsLazy)
            {
                InitializeLayerWeights(_queryWeights, _embeddingDimension, _embeddingDimension);
                InitializeLayerWeights(_keyWeights, _embeddingDimension, _embeddingDimension);
                InitializeLayerWeights(_valueWeights, _embeddingDimension, _embeddingDimension);
                InitializeLayerWeights(_outputWeights, _embeddingDimension, _embeddingDimension);
                InitializeLayerBiases(_outputBias);
            }
            else
            {
                // Fall back to the existing Xavier + zero-bias init; also covers the
                // "lazy strategy" case where the strategy only advertises the deferral
                // contract but expects the layer's own parameter setup to run.
                InitializeParameters();
            }

            RegisterTrainableParameter(_queryWeights, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_keyWeights, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_valueWeights, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_outputWeights, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_outputBias, PersistentTensorRole.Biases);

            // Projection biases start at zero, as nn.Linear's bias does in PyTorch's Whisper only after loading; a
            // zero start keeps the configured layer computing what the bias-free one did until training moves it.
            if (_useQueryBias)
            {
                _queryBias = AllocateLazyWeight([_embeddingDimension]);
                _queryBias.Fill(NumOps.Zero);
                RegisterTrainableParameter(_queryBias, PersistentTensorRole.Biases);
            }

            if (_useValueBias)
            {
                _valueBias = AllocateLazyWeight([_embeddingDimension]);
                _valueBias.Fill(NumOps.Zero);
                RegisterTrainableParameter(_valueBias, PersistentTensorRole.Biases);
            }

            _isInitialized = true;
        }
    }

    /// <summary>
    /// AiDotNet#1370 shape oracle override: MultiHeadAttentionLayer's constructor
    /// takes <c>(headCount, headDimension)</c> from which the embedding dim
    /// <c>= headCount * headDimension</c> is fully determined, and the four
    /// projection weight matrices (Q / K / V / O) all have shape
    /// <c>[embeddingDim, embeddingDim]</c> — known without any input tensor.
    /// Only the input sequence length is genuinely dynamic.
    /// <para>
    /// This override allocates the Q/K/V/O weight matrices via
    /// <see cref="EnsureWeightsAllocated"/> and returns <c>true</c> so that
    /// downstream consumers (LoRA wrapping, parameter introspection) can size
    /// themselves from the weight matrices without a warmup forward pass.
    /// </para>
    /// <para>
    /// <b>Asymmetry with <see cref="LayerBase{T}.IsShapeResolved"/>:</b> this
    /// method returns <c>true</c> even though <see cref="LayerBase{T}.InputShape"/>
    /// still contains a <c>-1</c> placeholder for the sequence dim. LoRA wrapping
    /// needs only the weight matrix shape (which is fully concrete); the seq
    /// placeholder is resolved by the first real forward call.
    /// </para>
    /// </summary>
    internal override bool TryDeclareShape()
    {
        if (_isInitialized) return true;
        EnsureWeightsAllocated();
        return _isInitialized;
    }

    /// <summary>
    /// Initializes the weights and biases of the layer.
    /// </summary>
    private void InitializeParameters()
    {
        // Xavier scale based on query weight shape
        int rows = _queryWeights.Shape[0];
        int cols = _queryWeights.Shape[1];
        T scale = NumOps.Sqrt(NumOps.FromDouble(2.0 / (rows + cols)));

        // Use SimdRandom for vectorized initialization (4x faster than Vector.CreateRandom
        // which uses LockedRandom with per-element locking). Honour the
        // layer-level deterministic seed (LayerBase<T>.RandomSeed) when set
        // so attention weights follow the layer-level reproducibility
        // contract — without this hook, TransformerArchitecture.RandomSeed
        // wouldn't reach MHA's init and attention weights would be
        // non-deterministic across runs even with a fixed architecture
        // seed. Closes review-comment #1270.y2-E.
        SimdRandom rng = RandomSeed.HasValue
            ? new SimdRandom(RandomSeed.Value)
            : new SimdRandom();
        FillTensorRandomScaled(_queryWeights, rng, scale);
        FillTensorRandomScaled(_keyWeights, rng, scale);
        FillTensorRandomScaled(_valueWeights, rng, scale);
        FillTensorRandomScaled(_outputWeights, rng, scale);

        // Initialize bias tensor to zeros
        _outputBias.Fill(NumOps.Zero);
    }

    /// <summary>
    /// Fills a tensor with scaled random values in [-0.5, 0.5] * scale using SimdRandom.
    /// </summary>
    private void FillTensorRandomScaled(Tensor<T> tensor, SimdRandom rng, T scale)
    {
        var span = tensor.Data.Span;
        int total = span.Length;
        if (total == 0) return; // zero-sized tensor: nothing to fill
        double scaleD = NumOps.ToDouble(scale);

        // For double/float, write via a rented temp array + array-level reinterpret so
        // the SIMD-batched xoshiro256** path still applies. Span<T> can't be
        // reinterpreted across generic T (MemoryMarshal.Cast needs T:struct;
        // Unsafe.As<Span<T>,...> rejects the ref-struct; MemoryMarshal.CreateSpan is
        // missing on net471). Arrays are reference types so Unsafe.As<double[], T[]>
        // is unconstrained and safe when T == double/float at runtime.
        //
        // Use ArrayPool to avoid allocating a fresh full-sized buffer on every init
        // (attention weight tensors can be multi-million elements across many layers).
        if (typeof(T) == typeof(double))
        {
            var buffer = ArrayPool<double>.Shared.Rent(total);
            try
            {
                rng.NextDoubles(buffer.AsSpan(0, total));
                for (int i = 0; i < total; i++)
                    buffer[i] = (buffer[i] - 0.5) * scaleD;
                var reinterpreted = System.Runtime.CompilerServices.Unsafe.As<double[], T[]>(ref buffer);
                reinterpreted.AsSpan(0, total).CopyTo(span);
            }
            finally
            {
                ArrayPool<double>.Shared.Return(buffer);
            }
        }
        else if (typeof(T) == typeof(float))
        {
            var buffer = ArrayPool<float>.Shared.Rent(total);
            try
            {
                rng.NextFloats(buffer.AsSpan(0, total));
                float scaleF = (float)scaleD;
                for (int i = 0; i < total; i++)
                    buffer[i] = (buffer[i] - 0.5f) * scaleF;
                var reinterpreted = System.Runtime.CompilerServices.Unsafe.As<float[], T[]>(ref buffer);
                reinterpreted.AsSpan(0, total).CopyTo(span);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(buffer);
            }
        }
        else
        {
            const int batchSize = 4096;
            var tempBuf = ArrayPool<double>.Shared.Rent(Math.Min(total, batchSize));
            try
            {
                int offset = 0;
                while (offset < total)
                {
                    int chunk = Math.Min(batchSize, total - offset);
                    rng.NextDoubles(tempBuf.AsSpan(0, chunk));
                    for (int j = 0; j < chunk; j++)
                        span[offset + j] = NumOps.FromDouble((tempBuf[j] - 0.5) * scaleD);
                    offset += chunk;
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(tempBuf);
            }
        }
    }

    /// <summary>
    /// Returns layer-specific metadata required for cloning/serialization.
    /// </summary>
    /// <remarks>
    /// Multi-head attention requires the configured head count to reconstruct the layer correctly from shapes alone.
    /// </remarks>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["HeadCount"] = _headCount.ToString();
        // Serialize the fixed embedding dimension (headCount × headDimension, set at construction).
        // The lazy Q/K/V/O weights aren't allocated until the first Forward, so a model cloned/
        // serialized before any forward reports a placeholder input shape ([seq, 1]); without this,
        // deserialization derived embeddingDimension from that placeholder (1) and threw
        // "embeddingDimension 1 is not divisible by headCount N".
        metadata["EmbeddingDimension"] = _embeddingDimension.ToString();
        WriteConfigurationMetadata(metadata, string.Empty);
        return metadata;
    }

    /// <summary>
    /// Writes the settings that are configured AFTER construction -- the causal mask, the attention dropout rate and
    /// the positional encoding -- under <paramref name="prefix"/>.
    /// </summary>
    /// <param name="metadata">The metadata dictionary to write into.</param>
    /// <param name="prefix">Key prefix; empty for this layer's own metadata, or a sublayer name (for example
    /// <c>"Attn."</c>) when a composite block persists the attention layer it hosts.</param>
    /// <remarks>
    /// None of these settings is a constructor argument, so a composite block that rebuilds its attention from its
    /// own constructor loses them unless it persists them here and restores them through
    /// <c>DeserializationHelper</c>. A causal decoder block then came back bidirectional, which changes what every
    /// position attends to without any error.
    /// </remarks>
    internal void WriteConfigurationMetadata(Dictionary<string, string> metadata, string prefix)
    {
        if (metadata is null) throw new ArgumentNullException(nameof(metadata));
        if (prefix is null) throw new ArgumentNullException(nameof(prefix));
        var ci = System.Globalization.CultureInfo.InvariantCulture;
        metadata[prefix + "PositionalEncoding"] = PositionalEncoding.ToString();
        metadata[prefix + "UseCausalMask"] = UseCausalMask.ToString();
        metadata[prefix + "RopeTheta"] = _ropeTheta.ToString("R", ci);
        metadata[prefix + "PositionalMaxSequenceLength"] = _positionalMaxSequenceLength.ToString(ci);
        metadata[prefix + "AttentionDropoutRate"] = _attentionDropoutRate.ToString("R", ci);
        metadata[prefix + "QueryBias"] = _useQueryBias.ToString();
        metadata[prefix + "ValueBias"] = _useValueBias.ToString();
        // Structured pruning removes rotation pairs; the restored rotary table must keep the same pairs' frequencies.
        if (RotaryKeptPairsText.Length > 0) metadata[prefix + "RotaryKeptPairs"] = RotaryKeptPairsText;
    }

    /// <summary>
    /// Computes the auxiliary loss for attention regularization (entropy + head diversity).
    /// </summary>
    /// <returns>The computed attention regularization auxiliary loss.</returns>
    /// <remarks>
    /// <para>
    /// This method computes two types of regularization:
    /// 1. Attention Entropy: Encourages attention to be distributed (not too peaked)
    /// 2. Head Diversity: Encourages different heads to learn different patterns
    /// Formula: L = entropy_weight * Σ_heads H(attention) + diversity_weight * Σ_pairs CosineSim(head_i, head_j)
    /// </para>
    /// <para><b>For Beginners:</b> This calculates penalties to improve attention quality.
    ///
    /// Attention regularization works by:
    /// 1. Measuring attention entropy for each head (prevents over-focusing)
    /// 2. Measuring similarity between different heads (prevents redundancy)
    /// 3. Combining these into a single auxiliary loss
    ///
    /// This helps because:
    /// - Prevents attention from collapsing to single positions
    /// - Ensures different heads specialize in different patterns
    /// - Improves model robustness and interpretability
    ///
    /// The auxiliary loss is minimized during training alongside the main task loss.
    /// </para>
    /// </remarks>
    public T ComputeAuxiliaryLoss()
    {
        if (!UseAuxiliaryLoss || _lastAttentionScores == null)
        {
            _lastEntropyLoss = NumOps.Zero;
            _lastDiversityLoss = NumOps.Zero;
            return NumOps.Zero;
        }

        T totalLoss = NumOps.Zero;

        // 1. Compute entropy regularization per head
        // H = -Σ(p * log(p)) for attention weights
        // We want to maximize entropy (minimize -H), so we minimize Σ(p * log(p))
        // Use GPU-accelerated tensor operations
        T epsilon = NumOps.FromDouble(1e-10);

        // Clamp values to avoid log(0)
        var clamped = Engine.TensorMax(_lastAttentionScores, epsilon);
        var logP = Engine.TensorLog(clamped);
        var pLogP = Engine.TensorMultiply(clamped, logP);

        // Sum over all elements (Batch, Head, Seq, Seq)
        T sumPLogP = Engine.TensorSum(pLogP);

        // Entropy = -sumPLogP. We want to maximize Entropy, so minimize -Entropy = sumPLogP.
        // Wait, original code minimized -H.
        // H = -sum(p log p). -H = sum(p log p).
        // So we minimize sum(p log p).

        // Actually, higher entropy = more uniform.
        // If we want to prevent collapse (too peaked), we want high entropy.
        // Loss = -Entropy = sum(p log p).
        // p log p is negative (since p < 1). Sum is negative.
        // Entropy is positive.
        // -Entropy is negative.
        // Minimizing a negative number -> making it more negative -> increasing magnitude of entropy -> increasing entropy.

        // Original code calculated totalNegativeEntropy = -H. And returned weighted loss.
        // So returning sumPLogP is correct.

        T totalNegativeEntropy = sumPLogP; // This is -Entropy

        _lastEntropyLoss = totalNegativeEntropy;
        totalLoss = NumOps.Add(totalLoss, NumOps.Multiply(AuxiliaryLossWeight, totalNegativeEntropy));

        // 2. Compute head diversity penalty
        // Penalize high cosine similarity between head outputs
        if (_lastHeadOutputs != null && _lastHeadOutputs.Count > 0)
        {
            // Stacked heads tensor: [H, B, S, D]
            var headStack = _lastHeadOutputs[0];
            int flattenDim = headStack.Shape[1] * headStack.Shape[2] * headStack.Shape[3];

            // Flatten heads to [H, K]
            var headsFlat = headStack.Reshape([_headCount, flattenDim]);

            // Normalize each head vector
            var squared = Engine.TensorMultiply(headsFlat, headsFlat);
            var normSquared = Engine.ReduceSum(squared, new[] { 1 }, keepDims: true); // [H,1]
            var norm = Engine.TensorSqrt(normSquared);
            var normSafe = Engine.TensorMax(norm, NumOps.FromDouble(1e-12));
            var normalized = Engine.TensorDivide(headsFlat, normSafe); // broadcast divide

            // Cosine similarity matrix: [H, H]
            var normalizedT = Engine.TensorTranspose(normalized);
            var cosine = Engine.TensorMatMul(normalized, normalizedT);

            // Sum off-diagonal entries
            T sumAll = Engine.TensorSum(cosine);
            T sumDiag = NumOps.FromDouble(_headCount); // diag ~1 after normalization
            T offDiagSum = NumOps.Subtract(sumAll, sumDiag);
            T pairCount = NumOps.FromDouble(_headCount * (_headCount - 1)); // counts upper+lower

            var diversityPenalty = NumericalStabilityHelper.SafeDiv(offDiagSum, pairCount);

            _lastDiversityLoss = diversityPenalty;
            totalLoss = NumOps.Add(totalLoss, NumOps.Multiply(HeadDiversityWeight, diversityPenalty));
        }

        return totalLoss;
    }

    /// <summary>
    /// Computes cosine similarity between two tensors.
    /// </summary>
    private T ComputeCosineSimilarity(Tensor<T> a, Tensor<T> b)
    {
        // GPU-accelerated cosine similarity using tensor operations
        // Use Engine.TensorMultiply for element-wise multiplication and TensorSum for reduction
        var dotTensor = Engine.TensorMultiply(a, b);
        T dotProduct = Engine.TensorSum(dotTensor);

        // Compute norms using GPU-accelerated tensor operations
        var normATensor = Engine.TensorMultiply(a, a);
        var normBTensor = Engine.TensorMultiply(b, b);

        T normA = NumOps.Sqrt(Engine.TensorSum(normATensor));
        T normB = NumOps.Sqrt(Engine.TensorSum(normBTensor));

        T denominator = NumOps.Multiply(normA, normB);
        return NumericalStabilityHelper.SafeDiv(dotProduct, denominator);
    }

    /// <summary>
    /// Gets diagnostic information about the attention regularization auxiliary loss.
    /// </summary>
    /// <returns>A dictionary containing diagnostic information about attention regularization.</returns>
    /// <remarks>
    /// <para>
    /// This method returns detailed diagnostics about attention regularization, including
    /// entropy loss, diversity loss, and configuration parameters.
    /// This information is useful for monitoring training progress and debugging.
    /// </para>
    /// <para><b>For Beginners:</b> This provides information about how attention regularization is working.
    ///
    /// The diagnostics include:
    /// - Total entropy loss (how distributed attention patterns are)
    /// - Total diversity loss (how different heads are from each other)
    /// - Weights applied to each loss component
    /// - Whether regularization is enabled
    /// - Number of attention heads
    ///
    /// This helps you:
    /// - Monitor if attention is becoming too sharp or redundant
    /// - Debug issues with head specialization
    /// - Understand the impact of regularization on learning
    ///
    /// You can use this information to adjust regularization weights for better results.
    /// </para>
    /// </remarks>
    public Dictionary<string, string> GetAuxiliaryLossDiagnostics()
    {
        return new Dictionary<string, string>
        {
            { "TotalEntropyLoss", System.Convert.ToString(_lastEntropyLoss) ?? "0" },
            { "TotalDiversityLoss", System.Convert.ToString(_lastDiversityLoss) ?? "0" },
            { "EntropyWeight", System.Convert.ToString(AuxiliaryLossWeight) ?? "0.005" },
            { "DiversityWeight", System.Convert.ToString(HeadDiversityWeight) ?? "0.01" },
            { "UseAttentionRegularization", UseAuxiliaryLoss.ToString() },
            { "NumberOfHeads", _headCount.ToString() },
            { "AttentionScoresCached", (_lastAttentionScores != null).ToString() },
            { "AttentionKernelPath", LastAttentionKernelPath.ToString() },
            { "HeadOutputsCached", (_lastHeadOutputs != null).ToString() }
        };
    }

    /// <summary>
    /// Gets diagnostic information about this component's state and behavior.
    /// Overrides <see cref="LayerBase{T}.GetDiagnostics"/> to include auxiliary loss diagnostics.
    /// </summary>
    /// <returns>
    /// A dictionary containing diagnostic metrics including both base layer diagnostics and
    /// auxiliary loss diagnostics from <see cref="GetAuxiliaryLossDiagnostics"/>.
    /// </returns>
    public override Dictionary<string, string> GetDiagnostics()
    {
        var diagnostics = base.GetDiagnostics();

        // Merge auxiliary loss diagnostics
        var auxDiagnostics = GetAuxiliaryLossDiagnostics();
        foreach (var kvp in auxDiagnostics)
        {
            diagnostics[kvp.Key] = kvp.Value;
        }

        return diagnostics;
    }

    /// <summary>
    /// Declares named input ports for this multi-input layer.
    /// </summary>
    private IReadOnlyList<LayerPort>? _inputPortsCache;
    public override IReadOnlyList<LayerPort> InputPorts =>
        _inputPortsCache ??=
        [
            new LayerPort("query", GetInputShape()),
            new LayerPort("key", GetInputShape(), Required: false),
            new LayerPort("value", GetInputShape(), Required: false)
        ];

    /// <summary>
    /// Named multi-input forward pass.
    /// </summary>
    protected override Tensor<T> ForwardTracedPorts(IReadOnlyDictionary<string, Tensor<T>> inputs)
    {
        if (inputs == null) throw new ArgumentNullException(nameof(inputs));
        if (!inputs.TryGetValue("query", out var query) || query == null)
            throw new ArgumentException("MultiHeadAttentionLayer requires a 'query' input.", nameof(inputs));
        inputs.TryGetValue("key", out var key);
        inputs.TryGetValue("value", out var value);
        // Default resolution: K defaults to V (if provided), then query.
        // V defaults to K (if provided), then query.
        // This keeps K/V aligned per standard transformer convention.
        var resolvedKey = key ?? value ?? query;
        var resolvedValue = value ?? key ?? query;
        return ForwardInternal(query, resolvedKey, resolvedValue);
    }

    /// <summary>
    /// Performs the forward pass of the multi-head attention layer.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <returns>The output tensor after applying multi-head attention.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The forward pass is where the layer processes the input data. 
    /// Here's what happens:
    /// 1. The input is transformed into three different representations: queries, keys, and values
    /// 2. These are split into multiple "heads" (different perspectives)
    /// 3. Each head calculates how much attention to pay to different parts of the input
    /// 4. The results from all heads are combined to create the final output
    /// 
    /// Think of it like this: If you're reading a book, you might pay attention to different aspects
    /// like characters, plot, and setting all at once. Each "head" is like focusing on one of these aspects.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        return ForwardInternal(input, input, input);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTracedMany(params Tensor<T>[] inputs)
    {
        if (inputs.Length == 1) return ForwardInternal(inputs[0], inputs[0], inputs[0]);
        if (inputs.Length == 2) return ForwardInternal(inputs[0], inputs[1], inputs[1]); // Q, K=V (Cross Attention)
        if (inputs.Length == 3) return ForwardInternal(inputs[0], inputs[1], inputs[2]); // Q, K, V
        // Q, K, V and a key-padding mask: [batch, seqKv] (or [seqKv] for one sequence), 1 for a real key and 0 for
        // padding. A masked key gets a -1e9 logit, so no query attends to it (torch's key_padding_mask, HF's
        // attention_mask); a null mask is the unmasked forward.
        if (inputs.Length == 4) return ForwardInternal(inputs[0], inputs[1], inputs[2], inputs[3]);
        // ... and an additive attention-score bias [batch, heads, seqQ, seqKv], added to the scaled scores before the
        // softmax (LayoutLMv2/v3's relative-position and spatial biases, T5's position bias). Either may be null.
        if (inputs.Length == 5) return ForwardInternal(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4]);
        throw new ArgumentException("MultiHeadAttentionLayer supports 1, 2, 3, 4 (Q, K, V, key mask) or 5 (and a score bias) inputs.");
    }

    /// <summary>
    /// Gets the attention kernel the most recent forward pass executed.
    /// </summary>
    /// <remarks>
    /// The fused kernel cannot return the score matrix, so a forward that needs the scores
    /// (auxiliary losses, or a manual tape-free backward) reports
    /// <see cref="AttentionKernelPath.ScoreMaterializing"/> instead. Exposed so the choice is
    /// assertable rather than only visible as a change in allocation (#2312).
    /// </remarks>
    public AttentionKernelPath LastAttentionKernelPath { get; private set; }
        = AttentionKernelPath.None;

    /// <summary>
    /// The additive logit bias of a key-padding mask, <c>[batch * heads, seqQ, seqKv]</c>: 0 where the mask is 1 and
    /// -1e9 where it is 0. A finite value (HF's choice) rather than -inf keeps a fully padded row finite.
    /// </summary>
    private Tensor<T> KeyPaddingBias(Tensor<T> keyMask, int batch, int seqKv, int seqQ)
    {
        if (keyMask.Length != batch * seqKv)
            throw new ArgumentException(
                $"The key-padding mask has {keyMask.Length} values; [batch, seqKv] = [{batch}, {seqKv}] needs {batch * seqKv}.",
                nameof(keyMask));
        var perKey = Engine.TensorMultiplyScalar(Engine.TensorAddScalar(Engine.Reshape(keyMask, [batch, 1, 1, seqKv]),
            NumOps.FromDouble(-1.0)), NumOps.FromDouble(1e9));
        var expanded = Engine.TensorBroadcastTo(perKey, [batch, _headCount, seqQ, seqKv]);
        return Engine.Reshape(expanded, [batch * _headCount, seqQ, seqKv]);
    }

    /// <summary>
    /// Materializes the <c>[batch, heads, seq_q, seq_kv]</c> boolean causal mask that
    /// <c>Engine.ScaledDotProductAttention</c> consumes, where <c>true</c> means "attend here".
    /// </summary>
    /// <remarks>
    /// The fused kernel does not broadcast the batch and head dimensions, so the plane is built
    /// once and block-copied across them. The fused FlashAttention path does not need this at
    /// all — it takes <c>isCausal</c> and masks in-kernel — so this is only built for the
    /// auxiliary-loss / manual-backward forwards that still need the score matrix.
    /// </remarks>
    private static Tensor<bool> CausalAttentionMask(int batch, int heads, int seqQ, int seqKv)
    {
        var plane = new bool[seqQ * seqKv];

        // A query at position i (over the last seqQ keys) attends to keys [0 .. keyOffset + i].
        int keyOffset = seqKv - seqQ;
        for (int i = 0; i < seqQ; i++)
        {
            int lastAllowed = Math.Min(keyOffset + i, seqKv - 1);
            int rowBase = i * seqKv;
            for (int j = 0; j <= lastAllowed; j++)
            {
                plane[rowBase + j] = true;
            }
        }

        int planeLength = seqQ * seqKv;
        var data = new bool[batch * heads * planeLength];
        for (int k = 0; k < batch * heads; k++)
        {
            Array.Copy(plane, 0, data, k * planeLength, planeLength);
        }

        return new Tensor<bool>(data, [batch, heads, seqQ, seqKv]);
    }

    /// <summary>
    /// The additive logit bias of the explicit (attention-dropout) path, [batchHeads, seqQ, seqKv]: the ALiBi bias
    /// when configured (which already carries the causal mask when <see cref="UseCausalMask"/> is set), otherwise
    /// <c>-inf</c> on the future keys of a causal layer. Null when neither applies.
    /// </summary>
    /// <remarks>
    /// The causal rule matches <see cref="CausalAttentionMask"/>: query i (over the last seqQ keys) attends keys
    /// <c>[0 .. seqKv - seqQ + i]</c>. A true <c>-inf</c> gives <c>exp(-inf) = 0</c> exactly after the softmax.
    /// </remarks>
    private Tensor<T>? AttentionDropoutLogitBias(int batchHeads, int seqQ, int seqKv)
    {
        var positional = PositionalLogitBias(batchHeads, seqQ, seqKv);
        var mask = AdditiveAttentionMask;
        if (mask is null)
            return positional;

        var tiledMask = TileAdditiveMask(mask, batchHeads, seqQ, seqKv);
        return positional is null ? tiledMask : Engine.TensorAdd(positional, tiledMask);
    }

    /// <summary>
    /// <see cref="AdditiveAttentionMask"/> as <c>[batch * heads, seqQ, seqKv]</c>, batch-major so slice
    /// <c>b * H + h</c> gets batch item b's mask.
    /// </summary>
    private Tensor<T> TileAdditiveMask(Tensor<T> mask, int batchHeads, int seqQ, int seqKv)
    {
        if (mask.Rank < 2 || mask.Shape[mask.Rank - 2] != seqQ || mask.Shape[mask.Rank - 1] != seqKv)
            throw new ArgumentException(
                $"The attention mask must be [{seqQ}, {seqKv}] or [batch, {seqQ}, {seqKv}]; got [{string.Join(", ", mask.Shape.ToArray())}].");

        int maskBatch = mask.Length / (seqQ * seqKv);
        if (maskBatch == 1)
            return Engine.TensorTile(Engine.Reshape(mask, [1, seqQ, seqKv]), [batchHeads, 1, 1]);

        if (batchHeads % maskBatch != 0)
            throw new ArgumentException(
                $"The attention mask has {maskBatch} batch items, which does not divide the {batchHeads} (batch x head) slices.");

        int heads = batchHeads / maskBatch;
        var perHead = Engine.TensorTile(Engine.Reshape(mask, [maskBatch, 1, seqQ, seqKv]), [1, heads, 1, 1]);
        return Engine.Reshape(perHead, [batchHeads, seqQ, seqKv]);
    }

    /// <summary>The ALiBi / causal part of <see cref="AttentionDropoutLogitBias"/>.</summary>
    private Tensor<T>? PositionalLogitBias(int batchHeads, int seqQ, int seqKv)
    {
        Tensor<T> plane;
        int planes;
        if (_alibiLayer != null)
        {
            plane = _alibiLayer.ComputeBias(seqQ, seqKv, useCausalMask: UseCausalMask);
            planes = _headCount;
        }
        else if (UseCausalMask)
        {
            // Key j is in the future of query i when j > (seqKv - seqQ) + i.
            int keyOffset = seqKv - seqQ;
            var maskValues = new double[seqQ * seqKv];
            for (int qi = 0; qi < seqQ; qi++)
            {
                int lastAllowed = keyOffset + qi;
                int rowStart = qi * seqKv;
                for (int kj = lastAllowed + 1; kj < seqKv; kj++)
                {
                    if (kj >= 0)
                        maskValues[rowStart + kj] = double.NegativeInfinity;
                }
            }

            plane = new Tensor<double>(maskValues, [1, seqQ, seqKv]).Cast<T>();
            planes = 1;
        }
        else
        {
            return null;
        }

        // Tile to every (batch, head) slice; batch-major so slice b*H + h receives head h's plane.
        var contiguousPlane = AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive ? plane : plane.Contiguous();
        var source = Engine.Reshape(contiguousPlane, [planes, seqQ, seqKv]);
        int repeats = (batchHeads + planes - 1) / planes;
        var tiled = Engine.TensorTile(source, [repeats, 1, 1]);
        return repeats * planes == batchHeads
            ? tiled
            : Engine.TensorSlice(tiled, [0, 0, 0], [batchHeads, seqQ, seqKv]);
    }

    private int[] _originalQueryShape = [];
    private int[] _originalKeyShape = [];
    private int[] _originalValueShape = [];

    /// <summary>
    /// Attempts the single fused multi-head-attention inference kernel
    /// (<c>IEngine.MultiHeadAttentionForward</c>) for a pure self-attention block.
    /// Returns false (and the caller uses the decomposed <see cref="ForwardInternal"/>
    /// walk) whenever the block isn't representable by the fused kernel.
    /// </summary>
    /// <remarks>
    /// Eligibility — all required:
    /// <list type="bullet">
    /// <item><description>Inference mode (the fused kernel is forward-only; gating on
    /// <see cref="LayerBase{T}.IsTrainingMode"/> also avoids a per-train-step throw/catch).</description></item>
    /// <item><description>Self-attention: Q, K, V are the same tensor reference (the kernel
    /// projects one input for all three).</description></item>
    /// <item><description>No RoPE / ALiBi / causal masking (the kernel applies no positional bias;
    /// the non-ALiBi decomposed path already passes <c>mask: null</c>, so a fused call with
    /// <c>mask: null</c> is behaviour-equivalent for self-attention).</description></item>
    /// <item><description>Weights materialized (lazy-init networks start at <c>[0,0]</c>).</description></item>
    /// </list>
    /// The fused kernel omits the output-projection bias and the layer activation, so the
    /// fused output adds <c>_outputBias</c> (broadcast) and runs <see cref="LayerBase{T}.ApplyActivation(Tensor{T})"/>,
    /// matching the decomposed path's <c>FusedLinear(context, _outputWeights, _outputBias, None)</c> +
    /// <c>ApplyActivation</c> tail. The output is restored to the caller's rank.
    /// </remarks>
    private bool TryFusedAttentionInference(Tensor<T> query, Tensor<T> key, Tensor<T> value, out Tensor<T> output)
    {
        output = Tensor<T>.Empty();

        if (_attentionGroupSize != 1) return false;

        if (IsTrainingMode) return false;
        // The fused kernel is inference-only. Do not rely on a backend throwing when a tape is
        // active: the float CPU/OpenCL path can execute successfully but records no Q/K/V graph,
        // silently publishing zero gradients. Every precision must select the decomposed,
        // differentiable path explicitly while recording.
        if (AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>.Current is not null) return false;
        if (_ropeLayer != null || _alibiLayer != null || UseCausalMask) return false;
        if (AdditiveAttentionMask is not null) return false;
        if (DeStationaryTau is not null || DeStationaryDelta is not null || AdditiveLogitBias is not null) return false;
        if (!ReferenceEquals(query, key) || !ReferenceEquals(key, value)) return false;

        // Weights must be materialized (lazy-init Q/K/V start at [0,0]).
        if (_queryWeights.Rank != 2 || _queryWeights.Shape[0] == 0 || _queryWeights.Shape[1] == 0)
            return false;
        // The fused kernel takes bias-free Q/K/V projections.
        if (HasProjectionBiases) return false;

        int rank = query.Rank;
        if (rank < 1) return false;
        int dModel = query.Shape[^1];
        // dModel mismatch is a real error the decomposed path reports with full context.
        if (dModel != _embeddingDimension) return false;
        // The fused kernel assumes square projections; a pruned attention width takes the decomposed path.
        if (InnerHeadDimension != _headDimension) return false;
        // numHeads must divide dModel (always true by construction, but the kernel asserts it).
        if (_headCount <= 0 || dModel % _headCount != 0) return false;

        int[] originalShape = query._shape;
        int seqLen;
        int batch = 1;
        if (rank == 1)
        {
            seqLen = 1;
        }
        else
        {
            seqLen = query.Shape[^2];
            for (int i = 0; i < rank - 2; i++) batch *= query.Shape[i];
        }

        // The kernel requires a contiguous rank-3 [batch, seq, dModel] input.
        Tensor<T> input3D = rank == 3 ? query : Engine.Reshape(query, [batch, seqLen, dModel]);
        try
        {
            var fused = Engine.MultiHeadAttentionForward(
                input3D, _queryWeights, _keyWeights, _valueWeights, _outputWeights, _headCount, mask: null);

            // Output-projection bias + layer activation (the fused kernel applies neither).
            Tensor<T> biased;
            if (!AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
                && (Engine is CpuEngine || Engine is DirectGpuTensorEngine))
            {
                Engine.TensorBroadcastAddInPlace(fused, _outputBias);
                biased = fused;
            }
            else
            {
                biased = Engine.TensorAdd(fused, _outputBias);
            }
            var activated = ApplyActivation(biased);

            // Restore the caller's rank: [dModel] for 1D, [seq, dModel] for 2D,
            // [origBatch..., seq, dModel] otherwise.
            if (rank == 1)
            {
                output = Engine.Reshape(activated, [dModel]);
            }
            else if (rank == 2)
            {
                output = Engine.Reshape(activated, [seqLen, dModel]);
            }
            else if (rank == 3)
            {
                output = activated;
            }
            else
            {
                int[] outShape = new int[rank];
                for (int i = 0; i < rank - 2; i++) outShape[i] = originalShape[i];
                outShape[^2] = seqLen;
                outShape[^1] = dModel;
                output = Engine.Reshape(activated, outShape);
            }
            return true;
        }
        catch (InvalidOperationException)
        {
            // Forward-only kernel hit an active GradientTape; use the decomposed path.
            output = Tensor<T>.Empty();
            return false;
        }
    }

    private Tensor<T> ForwardInternal(Tensor<T> query, Tensor<T> key, Tensor<T> value, Tensor<T>? keyMask = null,
        Tensor<T>? scoreBias = null)
    {
        // Enter the common lazy-initialization gate rather than calling the private allocator
        // directly. Besides resolving and allocating Q/K/V/O, the gate commits streaming
        // allocations to WeightRegistry immediately. Custom model forward loops do not pass
        // through NeuralNetworkBase.PredictEagerStreaming's post-layer registration hook; the old
        // direct calls therefore left every attention matrix as an outstanding reservation, with
        // nothing evictable, until a paper-scale VLM exhausted the host.
        EnsureInitializedFromInput(query);

        // Fused inference fast path: pure self-attention with no positional bias
        // collapses Q/K/V projection + multi-head SDPA + output projection into ONE
        // engine call (5+ engine dispatches / 6 transpose materializations -> 1),
        // the path the AIsEval Transformer-inference benchmark needs (the bs128
        // 50x scaling cliff is the decomposed per-op walk, not SDPA itself).
        // Inference-only (the forward kernel throws under a GradientTape); falls
        // back to the decomposed walk for anything it can't represent.
        if (keyMask is null && scoreBias is null && TryFusedAttentionInference(query, key, value, out var fusedResult))
            return fusedResult;

        // Industry standard: Support any-rank tensors (like PyTorch's MultiheadAttention)
        // Last two dimensions are [sequence, embedding_dim]
        // All preceding dimensions are treated as batch dimensions
        // Examples:
        //   2D [seq, dim] -> batch=1, seq, dim
        //   3D [batch, seq, dim] -> batch, seq, dim
        //   4D [batch1, batch2, seq, dim] -> batch1*batch2, seq, dim
        //   5D [b1, b2, b3, seq, dim] -> b1*b2*b3, seq, dim

        _originalQueryShape = query._shape;
        _originalKeyShape = key._shape;
        _originalValueShape = value._shape;

        // Self-attention passes one tensor as query, key and value. Each reshape below then happens once and is shared:
        // separate reshapes of one tensor are separate graph nodes whose gradients each had to be added into the
        // input's (two extra accumulation kernels per layer per training step), where one shared reshape gives the
        // three projections one gradient buffer to accumulate into.
        bool keyIsQuery = ReferenceEquals(key, query);
        bool valueIsKey = ReferenceEquals(value, key);
        bool valueIsQuery = ReferenceEquals(value, query);

        // Handle 1D input by reshaping to 2D [1, dim]
        bool was1D = query.Rank == 1;
        if (was1D)
        {
            // Treat 1D [dim] as single token sequence [1, dim]
            query = Engine.Reshape(query, [1, query.Shape[0]]);
            key = keyIsQuery ? query : Engine.Reshape(key, [1, key.Shape[0]]);
            value = valueIsKey ? key : valueIsQuery ? query : Engine.Reshape(value, [1, value.Shape[0]]);
        }

        // Flatten all batch dimensions to get 3D [batch, seq, dim]
        int seqLenQ = query.Shape[^2];
        int dimQ = query.Shape[^1];
        int batchQ = 1;
        for (int i = 0; i < query.Rank - 2; i++)
            batchQ *= query.Shape[i];
        if (query.Rank == 2) batchQ = 1; // 2D case: [seq, dim] -> [1, seq, dim]

        int seqLenK = key.Shape[^2];
        int dimK = key.Shape[^1];
        int batchK = 1;
        for (int i = 0; i < key.Rank - 2; i++)
            batchK *= key.Shape[i];
        if (key.Rank == 2) batchK = 1;

        int seqLenV = value.Shape[^2];
        int dimV = value.Shape[^1];
        int batchV = 1;
        for (int i = 0; i < value.Rank - 2; i++)
            batchV *= value.Shape[i];
        if (value.Rank == 2) batchV = 1;

        // Reshape to 3D for processing
        query = Engine.Reshape(query, [batchQ, seqLenQ, dimQ]);
        key = keyIsQuery ? query : Engine.Reshape(key, [batchK, seqLenK, dimK]);
        value = valueIsKey ? key : valueIsQuery ? query : Engine.Reshape(value, [batchV, seqLenV, dimV]);

        // #1624: these _last* fields are manual-backward caches that are write-only
        // under tape autodiff (the engine ops record their own backward state, and
        // the gradient flows through the tape, not the layer's caches). Skip them
        // when a GradientTape is recording so they don't pin a redundant reference
        // to every attention activation. _lastAttentionScores / _lastHeadOutputs are
        // the exception — they ARE read by ComputeAuxiliaryLoss — so those are kept
        // whenever UseAuxiliaryLoss is on. See LayerBase.ShouldCacheActivationsForManualBackward.
        bool cacheForManualBackward = ShouldCacheActivationsForManualBackward;
        if (cacheForManualBackward)
        {
            _lastInput = query;
            _lastQueryInput = query;
            _lastKeyInput = key;
            _lastValueInput = value;
        }

        int batchSize = query.Shape[0];
        int seqLengthQ = query.Shape[1];
        int embeddingDimension = query.Shape[2];
        int seqLengthKV = key.Shape[1];

        // 1. Project Input to Q, K, V
        // Validate that input embedding dimension matches weights
        int weightsEmbedDim = _queryWeights.Shape[0];
        if (embeddingDimension != weightsEmbedDim)
        {
            throw new ArgumentException(
                $"Input embedding dimension ({embeddingDimension}) does not match weight dimension ({weightsEmbedDim}). " +
                $"Query shape: [{string.Join(", ", query._shape)}], Weights shape: [{string.Join(", ", _queryWeights._shape)}]");
        }

        // One shared reshape where query, key and value are one tensor (see the self-attention note above).
        var q2D = Engine.Reshape(query, [batchSize * seqLengthQ, embeddingDimension]);
        var k2D = ReferenceEquals(key, query) ? q2D : Engine.Reshape(key, [batchSize * seqLengthKV, embeddingDimension]);
        var v2D = ReferenceEquals(value, key) ? k2D
            : ReferenceEquals(value, query) ? q2D
            : Engine.Reshape(value, [batchSize * seqLengthKV, embeddingDimension]);

        static Tensor<T> ApplyQkvTransform(Tensor<T>? produced, Tensor<T> original, string method)
        {
            if (produced is null)
                throw new InvalidOperationException(
                    $"IQkvTransform.{method} returned null; it must return a tensor.");

            // A transform that changes the element count would break the head reshape a few lines
            // below with a confusing message about Q_flat. Failing here names the real culprit.
            if (produced.Length != original.Length)
                throw new InvalidOperationException(
                    $"IQkvTransform.{method} must preserve shape: got [{string.Join(", ", produced._shape)}] " +
                    $"({produced.Length} elements) from [{string.Join(", ", original._shape)}] " +
                    $"({original.Length} elements).");

            return produced;
        }

        bool canPackGpuSelfAttention = typeof(T) == typeof(float)
            && AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsInferenceTrace
            && Engine.Unwrap() is DirectGpuTensorEngine
            && ReferenceEquals(q2D, k2D) && ReferenceEquals(q2D, v2D)
            && _queryBias is null && _valueBias is null && QkvTransform is null
            && !(IsTrainingMode && _attentionDropout is not null)
            && _ropeLayer == null && _alibiLayer == null && _attentionGroupSize <= 1 && !UseAuxiliaryLoss;

        // The per-head width the projections produce: the constructed head dimension, or fewer after structured
        // pruning narrowed the attention width.
        int headDim = InnerHeadDimension, innerWidth = _headCount * headDim;
        Tensor<T> Q_flat;
        Tensor<T> K_flat;
        Tensor<T> V_flat;
        if (canPackGpuSelfAttention)
        {
            int qkvRows = batchSize * seqLengthQ;
            int headsWidth = _headCount * headDim;
            var packedWeights = Engine.TensorConcatenate(new[] { _queryWeights, _keyWeights, _valueWeights }, axis: 1);
            var packedQkv = Engine.TensorMatMul(q2D, packedWeights);
            Q_flat = Engine.TensorSlice(packedQkv, new[] { 0, 0 }, new[] { qkvRows, headsWidth });
            K_flat = Engine.TensorSlice(packedQkv, new[] { 0, headsWidth }, new[] { qkvRows, headsWidth });
            V_flat = Engine.TensorSlice(packedQkv, new[] { 0, 2 * headsWidth }, new[] { qkvRows, headsWidth });
        }
        else
        {
            Q_flat = Engine.TensorMatMul(q2D, _queryWeights);
            K_flat = Engine.TensorMatMul(k2D, _keyWeights);
            V_flat = Engine.TensorMatMul(v2D, _valueWeights);
        }
        if (_queryBias is not null)
            Q_flat = Engine.TensorAdd(Q_flat, Engine.TensorBroadcastTo(Engine.Reshape(_queryBias, [1, innerWidth]), Q_flat._shape));
        if (_valueBias is not null)
            V_flat = Engine.TensorAdd(V_flat, Engine.TensorBroadcastTo(Engine.Reshape(_valueBias, [1, innerWidth]), V_flat._shape));

        // Q/K/V steering hook (see IQkvTransform). Applied HERE — after projection, before the head
        // split — because methods that rewrite Q/K/V need the projected tensors, and the only other
        // wrapping point available (IAttentionBlockDecorator.PostProcess) sees the post-softmax
        // OUTPUT instead. Null unless a caller attaches one, so the default path is unchanged.
        if (QkvTransform is not null)
        {
            Q_flat = ApplyQkvTransform(QkvTransform.TransformQuery(Q_flat), Q_flat, "TransformQuery");
            K_flat = ApplyQkvTransform(QkvTransform.TransformKey(K_flat), K_flat, "TransformKey");
            V_flat = ApplyQkvTransform(QkvTransform.TransformValue(V_flat), V_flat, "TransformValue");
        }

        // De-stationary attention: tau * Q K^T is (tau Q) K^T, so tau scales each series' queries.
        bool deStationary = DeStationaryTau is not null || DeStationaryDelta is not null || AdditiveLogitBias is not null;
        if (DeStationaryTau is { } deStationaryTau)
        {
            if (deStationaryTau.Length != batchSize)
                throw new InvalidOperationException(
                    $"DeStationaryTau has {deStationaryTau.Length} values for a batch of {batchSize}.");
            int queryWidth = Q_flat.Length / (batchSize * seqLengthQ);
            var queriesByRow = Engine.Reshape(Q_flat, [batchSize, seqLengthQ, queryWidth]);
            var rowScale = Engine.TensorBroadcastTo(Engine.Reshape(deStationaryTau, [batchSize, 1, 1]), queriesByRow._shape);
            Q_flat = Engine.Reshape(Engine.TensorMultiply(queriesByRow, rowScale), Q_flat._shape);
        }

        // Reshape and Transpose to [Batch, HeadCount, Seq, HeadDim]
        int targetQElems = batchSize * seqLengthQ * _headCount * headDim;
        if (Q_flat.Length != targetQElems)
        {
            throw new ArgumentException(
                $"Q_flat reshape mismatch: Q_flat has {Q_flat.Length} elements, " +
                $"but target shape [{batchSize}, {seqLengthQ}, {_headCount}, {headDim}] needs {targetQElems}. " +
                $"Q_flat shape: [{string.Join(", ", Q_flat._shape)}], " +
                $"q2D shape: [{string.Join(", ", q2D._shape)}], " +
                $"_queryWeights shape: [{string.Join(", ", _queryWeights._shape)}]");
        }

        // Head-interleaved fused attention: Engine.MultiHeadAttentionCore reads the projected Q/K/V in their
        // [batch, seq, heads*headDim] layout and returns the merged-head context, so the three head-split permutes,
        // the decomposed SDPA and the merge permute become one differentiable op (on the CPU, one fused kernel each
        // way, with no [batch, heads, seq, seq] score tensor). Taken whenever the layer needs nothing that op does not
        // express: a positional bias (RoPE, ALiBi), grouped attention, the attention weights (auxiliary loss), or the
        // manual backward's per-head caches (neither inference nor a compiled trace runs the manual backward).
        // Only for float: the engine fuses this op on the host for float alone and composes it from
        // ScaledDotProductAttention (which materializes the score matrix) for every other element type, while
        // the FlashAttention path below is fused for every precision.
        // Attention-probability dropout needs the softmax output as a tensor, which neither fused kernel exposes,
        // so a training forward with a positive rate takes the explicit composition further down.
        bool attentionDropoutActive = IsTrainingMode && _attentionDropout is not null;

        // A key-padding mask is an additive logit bias, which only the explicit composition below takes.
        Tensor<T>? keyMaskBias = null;
        if (keyMask is not null)
        {
            if (_attentionGroupSize > 1)
                throw new NotSupportedException("A key-padding mask is not supported with grouped attention.");
            keyMaskBias = KeyPaddingBias(keyMask, batchSize, seqLengthKV, seqLengthQ);
        }

        if (scoreBias is not null)
        {
            if (_attentionGroupSize > 1)
                throw new NotSupportedException("An attention-score bias is not supported with grouped attention.");
            if (scoreBias.Length != batchSize * _headCount * seqLengthQ * seqLengthKV)
                throw new ArgumentException(
                    $"The score bias has {scoreBias.Length} values; [batch, heads, seqQ, seqKv] = " +
                    $"[{batchSize}, {_headCount}, {seqLengthQ}, {seqLengthKV}] needs {batchSize * _headCount * seqLengthQ * seqLengthKV}.",
                    nameof(scoreBias));
            var reshaped = Engine.Reshape(scoreBias, [batchSize * _headCount, seqLengthQ, seqLengthKV]);
            keyMaskBias = keyMaskBias is null ? reshaped : Engine.TensorAdd(keyMaskBias, reshaped);
        }

        // An additive mask (e.g. a data-flow graph) is not expressible by the fused op either.
        if (keyMaskBias is null && typeof(T) == typeof(float) && !attentionDropoutActive && !deStationary
            && AdditiveAttentionMask is null
            && _ropeLayer == null && _alibiLayer == null && _attentionGroupSize <= 1 && !UseAuxiliaryLoss
            && (!cacheForManualBackward || !IsTrainingMode || AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive))
        {
            int headsWidth = _headCount * headDim;
            var fusedContext = Engine.MultiHeadAttentionCore(
                Engine.Reshape(Q_flat, [batchSize, seqLengthQ, headsWidth]),
                Engine.Reshape(K_flat, [batchSize, seqLengthKV, headsWidth]),
                Engine.Reshape(V_flat, [batchSize, seqLengthKV, headsWidth]),
                _headCount, 1.0 / Math.Sqrt(headDim), UseCausalMask);
            _lastAttentionScores = null;
            _lastHeadOutputs = null;
            LastAttentionKernelPath = AttentionKernelPath.FusedMultiHeadCore;
            return ProjectAttentionContext(
                Engine.Reshape(fusedContext, [batchSize * seqLengthQ, innerWidth]),
                batchSize, seqLengthQ, embeddingDimension, cacheForManualBackward);
        }

        // Every shape op must go through Engine so the gradient tape records the
        // transformation — direct Tensor<T>.Transpose bypasses the tape and breaks
        // gradient flow through Q/K/V projections and back to the weight tensors.
        var queriesReshaped = Engine.Reshape(Q_flat, [batchSize, seqLengthQ, _headCount, headDim]);
        var keysReshaped = Engine.Reshape(K_flat, [batchSize, seqLengthKV, _headCount, headDim]);
        var valuesReshaped = Engine.Reshape(V_flat, [batchSize, seqLengthKV, _headCount, headDim]);
        var queries = Engine.TensorPermute(queriesReshaped, new[] { 0, 2, 1, 3 });
        var keys = Engine.TensorPermute(keysReshaped, new[] { 0, 2, 1, 3 });
        var values = Engine.TensorPermute(valuesReshaped, new[] { 0, 2, 1, 3 });

        // Apply RoPE to Q and K if configured
        if (_ropeLayer != null)
        {
            (queries, keys) = _ropeLayer.ApplyRoPE(queries, keys, startPosition: 0);
        }

        int attentionSeqLengthQ = seqLengthQ;
        int attentionSeqLengthKV = seqLengthKV;
        int attentionHeadDimension = headDim;
        int groupedPadding = 0;

        if (_attentionGroupSize > 1)
        {
            if (seqLengthQ != seqLengthKV || seqLenV != seqLengthKV
                || batchQ != batchK || batchV != batchK)
            {
                throw new NotSupportedException(
                    "Grouped attention requires self-attention with matching query, key, and value shapes.");
            }

            groupedPadding = (_attentionGroupSize - (seqLengthQ % _attentionGroupSize))
                % _attentionGroupSize;
            int paddedSequenceLength = seqLengthQ + groupedPadding;
            if (groupedPadding > 0)
            {
                var padding = new Tensor<T>(
                    [batchSize, _headCount, groupedPadding, headDim]);
                padding.Fill(NumOps.Zero);
                queries = Engine.TensorConcatenate([queries, padding], axis: 2);
                keys = Engine.TensorConcatenate([keys, padding], axis: 2);
                values = Engine.TensorConcatenate([values, padding], axis: 2);
            }

            attentionSeqLengthQ = paddedSequenceLength / _attentionGroupSize;
            attentionSeqLengthKV = attentionSeqLengthQ;
            attentionHeadDimension = headDim * _attentionGroupSize;
            queries = Engine.Reshape(
                queries, [batchSize, _headCount, attentionSeqLengthQ, attentionHeadDimension]);
            keys = Engine.Reshape(
                keys, [batchSize, _headCount, attentionSeqLengthKV, attentionHeadDimension]);
            values = Engine.Reshape(
                values, [batchSize, _headCount, attentionSeqLengthKV, attentionHeadDimension]);
        }

        // Cache projected Q, K, V for backward pass (4D: [batch, heads, seq, head_dim])
        if (cacheForManualBackward)
        {
            _lastProjectedQueries = queries;
            _lastProjectedKeys = keys;
            _lastProjectedValues = values;
        }

        // 2. Compute Scaled Dot-Product Attention
        // ScaledDotProductAttention computes: softmax(Q @ K^T / scale) @ V
        // Input shapes: [batch, heads, seq, head_dim]
        // Output shape: [batch, heads, seq_q, head_dim]

        // Compute Scaled Dot-Product Attention (with optional ALiBi bias)
        Tensor<T> context_4D;
        Tensor<T> attentionWeights4D;

        // Whether anything will READ the [B, H, seq_q, seq_kv] score matrix. Only two consumers
        // do: the manual (tape-free) backward, and the training-time auxiliary losses
        // (attention entropy / head diversity). When neither will, the fused kernel below
        // computes the same attention without ever materializing it.
        bool scoresNeeded = cacheForManualBackward || (UseAuxiliaryLoss && IsTrainingMode);

        if ((attentionDropoutActive && _attentionDropout is not null)
            || AdditiveAttentionMask is not null
            || keyMaskBias is not null
            || AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            || deStationary)
        {
            // Training-time attention dropout or GraphMode trace (Engine.FlashAttention has no GraphMode
            // training recorder for non-float/causal attention): P = softmax(QK^T * scale + bias),
            // context = Dropout(P) V (or P V when attention dropout is inactive).
            int bh = batchSize * _headCount;
            var q3 = Engine.Reshape(queries, [bh, attentionSeqLengthQ, attentionHeadDimension]);
            var kT3 = Engine.Reshape(
                Engine.TensorPermute(keys, new[] { 0, 1, 3, 2 }),
                [bh, attentionHeadDimension, attentionSeqLengthKV]);
            var v3 = Engine.Reshape(values, [bh, attentionSeqLengthKV, attentionHeadDimension]);

            var logits = Engine.TensorMultiplyScalar(
                Engine.BatchMatMul(q3, kT3),
                NumOps.FromDouble(1.0 / Math.Sqrt(attentionHeadDimension)));
            var bias = AttentionDropoutLogitBias(bh, attentionSeqLengthQ, attentionSeqLengthKV);
            if (bias is not null)
                logits = Engine.TensorAdd(logits, bias);
            if (keyMaskBias is not null)
                logits = Engine.TensorAdd(logits, keyMaskBias);
            if (DeStationaryDelta is { } deStationaryDelta)
            {
                if (deStationaryDelta.Length != batchSize * attentionSeqLengthKV)
                    throw new InvalidOperationException(
                        $"DeStationaryDelta has {deStationaryDelta.Length} values; expected [{batchSize}, {attentionSeqLengthKV}].");
                var keyOffset = Engine.TensorMultiplyScalar(
                    Engine.Reshape(deStationaryDelta, [batchSize, 1, 1, attentionSeqLengthKV]),
                    NumOps.FromDouble(1.0 / Math.Sqrt(attentionHeadDimension)));
                logits = Engine.TensorAdd(logits, Engine.Reshape(
                    Engine.TensorBroadcastTo(keyOffset, [batchSize, _headCount, attentionSeqLengthQ, attentionSeqLengthKV]),
                    [bh, attentionSeqLengthQ, attentionSeqLengthKV]));
            }
            if (AdditiveLogitBias is { } additiveLogitBias)
            {
                if (additiveLogitBias.Length != bh * attentionSeqLengthQ * attentionSeqLengthKV)
                    throw new InvalidOperationException(
                        $"AdditiveLogitBias has {additiveLogitBias.Length} values; expected "
                        + $"[{batchSize}, {_headCount}, {attentionSeqLengthQ}, {attentionSeqLengthKV}].");
                logits = Engine.TensorAdd(logits,
                    Engine.Reshape(additiveLogitBias, [bh, attentionSeqLengthQ, attentionSeqLengthKV]));
            }

            var probabilities = Engine.Softmax(logits, -1);
            var effectiveWeights = attentionDropoutActive && _attentionDropout is { } attentionDropout
                ? attentionDropout.Forward(probabilities)
                : probabilities;
            context_4D = Engine.Reshape(
                Engine.BatchMatMul(effectiveWeights, v3),
                [batchSize, _headCount, attentionSeqLengthQ, attentionHeadDimension]);
            attentionWeights4D = scoresNeeded
                ? Engine.Reshape(probabilities, [batchSize, _headCount, attentionSeqLengthQ, attentionSeqLengthKV])
                : Tensor<T>.Empty();
            LastAttentionKernelPath = AttentionKernelPath.ScoreMaterializing;
        }
        else if (_alibiLayer != null)
        {
            // Use FlashAttention with ALiBi bias injection.
            // queries/keys/values are non-contiguous views (Engine.TensorPermute above),
            // and the fused-attention kernel's double->float conversion path
            // (FusedAttention.DoubleToFloat) requires a contiguous span. The non-ALiBi
            // branch routes through Engine.ScaledDotProductAttention, which tolerates
            // views, so only this fused path needs the inputs materialized contiguous.
            var qContig = queries.Contiguous();
            var kContig = keys.Contiguous();
            var vContig = values.Contiguous();
            var aliBiBias = _alibiLayer.ComputeBias(
                attentionSeqLengthQ, attentionSeqLengthKV, useCausalMask: UseCausalMask);
            var flashConfig = FlashAttentionConfig.Default;
            flashConfig.ReturnAttentionWeights = true;
            var (flashOutput, flashWeights) = FlashAttention<T>.Forward(qContig, kContig, vContig, flashConfig, attentionBias: aliBiBias);
            context_4D = flashOutput;
            attentionWeights4D = flashWeights ?? new Tensor<T>(
                [batchSize, _headCount, attentionSeqLengthQ, attentionSeqLengthKV]);
            LastAttentionKernelPath = AttentionKernelPath.AdditiveBias;
        }
        else if (!scoresNeeded)
        {
            // #2312: ONE fused kernel for inference AND training. Engine.FlashAttention is the
            // tape-aware FlashAttention-2 kernel: it saves one log-sum-exp per query row instead
            // of the [B, H, seq_q, seq_kv] score tensor Engine.ScaledDotProductAttention returns,
            // so attention memory is O(seq) per head, and BackwardFunctions<T>.FlashAttentionBackward
            // recomputes the probability tiles from that log-sum-exp when the tape unwinds. The
            // score tensor was the only reason training could not take this path (#1622 / #1630
            // fused attention shipped it for inference alone), and it is the attention memory
            // behind foundation-model training OOM at long sequence lengths.
            //
            // It also replaces the managed FlashAttention<T> wrapper this branch used to call,
            // which converted its inputs to float (FusedAttention.DoubleToFloat) and so had to
            // exclude T = double to keep a model and its clone bit-identical. The engine kernel
            // has a native double path (CpuEngine.FlashAttentionDouble), so every precision now
            // runs the same exact kernel, and it reads strided [B, H, seq, dH] views without the
            // Contiguous() copies that conversion needed.
            //
            // Causal masking is applied IN-KERNEL here. It used to be applied nowhere on this
            // path: UseCausalMask was read only by the ALiBi branch's bias and by the fused
            // inference eligibility check, so a decoder self-attention layer with
            // UseCausalMask = true attended to its own future (measured: perturbing the last
            // token of a 6-token sequence moved row 3 by 2.5e-2).
            context_4D = Engine.FlashAttention(
                queries,
                keys,
                values,
                scale: 1.0 / Math.Sqrt(attentionHeadDimension),
                isCausal: UseCausalMask,
                out _,
                attentionBias: null);
            attentionWeights4D = Tensor<T>.Empty();
            LastAttentionKernelPath = AttentionKernelPath.FusedFlashAttention;
        }
        else
        {
            // The auxiliary-loss terms and the manual (tape-free) backward read the score
            // matrix, so those forwards keep the score-materializing kernel. The causal mask
            // has to be built explicitly here because this kernel takes a mask rather than a
            // flag; true means "attend to this position".
            context_4D = Engine.ScaledDotProductAttention(
                queries, keys, values,
                mask: UseCausalMask
                    ? CausalAttentionMask(
                        batchSize, _headCount, attentionSeqLengthQ, attentionSeqLengthKV)
                    : null,
                scale: 1.0 / Math.Sqrt(attentionHeadDimension),
                out attentionWeights4D);
            LastAttentionKernelPath = AttentionKernelPath.ScoreMaterializing;
        }

        if (_attentionGroupSize > 1)
        {
            int paddedSequenceLength = seqLengthQ + groupedPadding;
            context_4D = Engine.Reshape(
                context_4D, [batchSize, _headCount, paddedSequenceLength, headDim]);
            if (groupedPadding > 0)
                context_4D = Engine.TensorNarrow(context_4D, 2, 0, seqLengthQ);
        }

        // Cache attention weights — read by the manual backward (no tape) AND by
        // ComputeAuxiliaryLoss (entropy/diversity) when UseAuxiliaryLoss is on, so
        // keep them whenever either consumer needs them. Only real weights: an eval-mode forward with
        // the auxiliary loss on takes the fused branch, whose placeholder is empty, and caching that made
        // the entropy read 0 and the diagnostics report scores that were never computed.
        if (cacheForManualBackward || UseAuxiliaryLoss)
            _lastAttentionScores = attentionWeights4D.Length > 0 ? attentionWeights4D : null;

        // 3. Cache Head Outputs — only when the auxiliary loss path will
        // read them. ComputeAuxiliaryLoss is the sole consumer of
        // _lastHeadOutputs (head-diversity penalty), and it short-circuits
        // when UseAuxiliaryLoss is false (default). Skipping the Permute
        // + List<T> allocation here saves one engine op + one tape entry
        // per MHA forward; on a 12-layer LayoutLM × 30 training iters
        // that's 360 dead permute/tape entries per Train_ShouldReduceLoss
        // run, each one tracked + walked by the gradient tape backward.
        // Training only: an inference forward never asks for the auxiliary loss.
        if (UseAuxiliaryLoss && IsTrainingMode)
        {
            // via Engine so the tape records the transpose
            var permutedForCache = Engine.TensorPermute(context_4D, new[] { 1, 0, 2, 3 }); // [H, B, S, D]
            _lastHeadOutputs = new List<Tensor<T>> { permutedForCache }; // store stacked heads
        }
        else
        {
            _lastHeadOutputs = null;
        }

        // 5. Concatenate and Project Output
        // [B, H, S, D] -> [B, S, H, D] -> [B, S, E] (Engine op keeps tape connected)
        var context_transposed = Engine.TensorPermute(context_4D, new[] { 0, 2, 1, 3 });
        var context_flat = Engine.Reshape(context_transposed, [batchSize * seqLengthQ, innerWidth]);
        return ProjectAttentionContext(context_flat, batchSize, seqLengthQ, embeddingDimension, cacheForManualBackward);
    }

    /// <summary>
    /// Whether <see cref="ProjectKeysAndValues"/> and <see cref="Attend"/> compute what the forward pass computes: plain
    /// scaled dot-product attention, without a positional bias, grouping, a query/key/value hook or a score mask.
    /// </summary>
    internal bool SupportsSteps => _ropeLayer is null && _alibiLayer is null && _attentionGroupSize <= 1 && QkvTransform is null
        && AdditiveAttentionMask is null && DeStationaryTau is null && DeStationaryDelta is null && AdditiveLogitBias is null;

    /// <summary>The keys and values <c>[batch, heads, seq, headDim]</c> of <paramref name="source"/> <c>[batch, seq, dim]</c>.</summary>
    internal (Tensor<T> Keys, Tensor<T> Values) ProjectKeysAndValues(Tensor<T> source)
    {
        EnsureInitializedFromInput(source);
        return (SplitHeads(source, _keyWeights, null), SplitHeads(source, _valueWeights, _valueBias));
    }

    /// <summary>
    /// Attends from <paramref name="query"/> <c>[batch, seq, dim]</c> to keys and values projected before, every one of
    /// them visible except where <paramref name="keyMask"/> <c>[batch, keys]</c> is 0. For generation, one position at a time.
    /// </summary>
    internal Tensor<T> Attend(Tensor<T> query, (Tensor<T> Keys, Tensor<T> Values) memory, Tensor<T>? keyMask)
    {
        EnsureInitializedFromInput(query);
        int batch = query.Shape[0], positions = query.Shape[1], keys = memory.Keys.Shape[2], headDim = InnerHeadDimension;
        int rows = batch * _headCount;
        var q = Engine.Reshape(SplitHeads(query, _queryWeights, _queryBias), [rows, positions, headDim]);
        var kT = Engine.Reshape(Engine.TensorPermute(memory.Keys, new[] { 0, 1, 3, 2 }), [rows, headDim, keys]);
        var scores = Engine.TensorMultiplyScalar(Engine.BatchMatMul(q, kT), NumOps.FromDouble(1.0 / Math.Sqrt(headDim)));
        if (keyMask is not null) scores = Engine.TensorAdd(scores, KeyPaddingBias(keyMask, batch, keys, positions));
        var heads = Engine.BatchMatMul(Engine.Softmax(scores, 2), Engine.Reshape(memory.Values, [rows, keys, headDim]));
        var merged = Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(heads, [batch, _headCount, positions, headDim]), new[] { 0, 2, 1, 3 }),
            [batch * positions, _headCount * headDim]);
        var output = Engine.FusedLinear(merged, _outputWeights, _outputBias, FusedActivationType.None);
        return ApplyActivation(Engine.Reshape(output, [batch, positions, query.Shape[2]]));
    }

    private Tensor<T> SplitHeads(Tensor<T> source, Tensor<T> weights, Tensor<T>? bias)
    {
        int batch = source.Shape[0], positions = source.Shape[1], headDim = InnerHeadDimension;
        var projected = Engine.TensorMatMul(Engine.Reshape(source, [batch * positions, source.Shape[2]]), weights);
        if (bias is not null)
            projected = Engine.TensorAdd(projected, Engine.TensorBroadcastTo(Engine.Reshape(bias, [1, _headCount * headDim]), projected._shape));
        return Engine.TensorPermute(Engine.Reshape(projected, [batch, positions, _headCount, headDim]), new[] { 0, 2, 1, 3 });
    }

    /// <summary>
    /// Output projection of the merged-head context <paramref name="context_flat"/> ([batch * seqQ, embedding]) and
    /// the reshape back to the caller's batch dimensions.
    /// </summary>
    private Tensor<T> ProjectAttentionContext(
        Tensor<T> context_flat, int batchSize, int seqLengthQ, int embeddingDimension, bool cacheForManualBackward)
    {
        // Cache pre-projection context for the manual weight-gradient backward. Not under a compiled trace: no manual
        // backward runs there, and the cache's reshape would be a second consumer of context_flat, which turns the
        // output projection's specialized backward into the generic accumulating one (measured: 2.1 ms of a 19 ms
        // CPU Transformer step).
        if (cacheForManualBackward && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive)
            _lastAttentionContext = Engine.Reshape(context_flat, [batchSize, seqLengthQ, context_flat.Shape[1]]);

        // Fused matmul+bias: collapses MatMul + Reshape + Reshape + BroadcastAdd
        // (4 engine dispatches) into FusedLinear + Reshape (2 dispatches). Same fused
        // kernel DenseLayer / FeedForwardLayer use. PersistentParallelExecutor's per-op
        // signal cost dominates wall-clock on small tensors (Tensors#313 profile),
        // so reducing dispatch count is a measured user-side win.
        var output_flat_with_bias = Engine.FusedLinear(context_flat, _outputWeights, _outputBias, FusedActivationType.None);
        var outputWithBias = Engine.Reshape(output_flat_with_bias, [batchSize, seqLengthQ, embeddingDimension]);
        var result = ApplyActivation(outputWithBias);

        // Only store for backward pass during training - skip during inference
        if (IsTrainingMode && cacheForManualBackward)
        {
            _lastOutput = result;
            _lastPreActivationOutput = outputWithBias;
        }

        // Reshape output back to original batch dimensions
        // Output is currently [flatBatch, seq, dim], need to reshape to [origBatch..., seq, dim]
        if (_originalQueryShape.Length == 1)
        {
            // 1D input -> 1D output [dim]
            return Engine.Reshape(result, [embeddingDimension]);
        }

        int[] outputShape = new int[_originalQueryShape.Length];
        for (int i = 0; i < _originalQueryShape.Length - 2; i++)
        {
            outputShape[i] = _originalQueryShape[i];
        }
        outputShape[^2] = seqLengthQ;
        outputShape[^1] = embeddingDimension;

        return Engine.Reshape(result, outputShape);
    }



    [AiDotNet.Attributes.Buffer]
    private Tensor<T>? _queryWeightsVelocity;
    [AiDotNet.Attributes.Buffer]
    private Tensor<T>? _keyWeightsVelocity;
    [AiDotNet.Attributes.Buffer]
    private Tensor<T>? _valueWeightsVelocity;
    [AiDotNet.Attributes.Buffer]
    private Tensor<T>? _outputWeightsVelocity;
    [AiDotNet.Attributes.Buffer]
    private Tensor<T>? _outputBiasVelocity;

    /// <summary>
    /// Updates the layer's parameters (weights and biases) using the calculated gradients.
    /// </summary>
    /// <param name="learningRate">The learning rate that controls how much to adjust the parameters.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method is like adjusting a recipe based on feedback. The learning rate 
    /// is how bold we are with our changes - a higher rate means bigger adjustments, while a lower 
    /// rate means more cautious, smaller adjustments. The gradients tell us which direction to adjust 
    /// each parameter to improve the network's performance.
    /// </para>
    /// </remarks>
    public override void UpdateParameters(T learningRate)
    {
        if (_queryWeightsGradient == null || _keyWeightsGradient == null || _valueWeightsGradient == null || _outputWeightsGradient == null || _outputBiasGradient == null)
            throw new InvalidOperationException("Backward pass must be called before updating parameters.");

        if (Engine is DirectGpuTensorEngine gpuEngine)
        {
            float lr = (float)NumOps.ToDouble(learningRate);

            if (_queryWeightsVelocity == null)
            {
                _queryWeightsVelocity = new Tensor<T>(_queryWeights._shape);
                _queryWeightsVelocity.Fill(NumOps.Zero);
                gpuEngine.RegisterPersistentTensor(_queryWeightsVelocity, PersistentTensorRole.OptimizerState);

                _keyWeightsVelocity = new Tensor<T>(_keyWeights._shape);
                _keyWeightsVelocity.Fill(NumOps.Zero);
                gpuEngine.RegisterPersistentTensor(_keyWeightsVelocity, PersistentTensorRole.OptimizerState);

                _valueWeightsVelocity = new Tensor<T>(_valueWeights._shape);
                _valueWeightsVelocity.Fill(NumOps.Zero);
                gpuEngine.RegisterPersistentTensor(_valueWeightsVelocity, PersistentTensorRole.OptimizerState);

                _outputWeightsVelocity = new Tensor<T>(_outputWeights._shape);
                _outputWeightsVelocity.Fill(NumOps.Zero);
                gpuEngine.RegisterPersistentTensor(_outputWeightsVelocity, PersistentTensorRole.OptimizerState);

                _outputBiasVelocity = new Tensor<T>(_outputBias._shape);
                _outputBiasVelocity.Fill(NumOps.Zero);
                gpuEngine.RegisterPersistentTensor(_outputBiasVelocity, PersistentTensorRole.OptimizerState);
            }

            gpuEngine.SgdMomentumUpdateGpu(_queryWeights, _queryWeightsGradient, _queryWeightsVelocity, lr, 0.0f, 0.0f);
            gpuEngine.SgdMomentumUpdateGpu(_keyWeights, _keyWeightsGradient, (_keyWeightsVelocity ?? throw new InvalidOperationException("_keyWeightsVelocity is null where it is required.")), lr, 0.0f, 0.0f);
            gpuEngine.SgdMomentumUpdateGpu(_valueWeights, _valueWeightsGradient, (_valueWeightsVelocity ?? throw new InvalidOperationException("_valueWeightsVelocity is null where it is required.")), lr, 0.0f, 0.0f);
            gpuEngine.SgdMomentumUpdateGpu(_outputWeights, _outputWeightsGradient, (_outputWeightsVelocity ?? throw new InvalidOperationException("_outputWeightsVelocity is null where it is required.")), lr, 0.0f, 0.0f);
            gpuEngine.SgdMomentumUpdateGpu(_outputBias, _outputBiasGradient, (_outputBiasVelocity ?? throw new InvalidOperationException("_outputBiasVelocity is null where it is required.")), lr, 0.0f, 0.0f);
        }
        else
        {
            // Update weights using tensor operations (production-ready pattern - no conversions)
            _queryWeights = _queryWeights.Subtract(_queryWeightsGradient.Multiply(learningRate));
            _keyWeights = _keyWeights.Subtract(_keyWeightsGradient.Multiply(learningRate));
            _valueWeights = _valueWeights.Subtract(_valueWeightsGradient.Multiply(learningRate));
            _outputWeights = _outputWeights.Subtract(_outputWeightsGradient.Multiply(learningRate));
            _outputBias = _outputBias.Subtract(_outputBiasGradient.Multiply(learningRate));

            // Notify GPU that tensor data has changed
            Engine.InvalidatePersistentTensor(_queryWeights);
            Engine.InvalidatePersistentTensor(_keyWeights);
            Engine.InvalidatePersistentTensor(_valueWeights);
            Engine.InvalidatePersistentTensor(_outputWeights);
            Engine.InvalidatePersistentTensor(_outputBias);
        }
    }

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        _queryWeightsGradient = null; _keyWeightsGradient = null; _valueWeightsGradient = null;
    }

    /// <summary>
    /// Its forward caches serve only the next backward and are rewritten by every forward, except when
    /// <see cref="UseAuxiliaryLoss"/> is on: <see cref="ComputeAuxiliaryLoss"/> reads the attention weights after the
    /// forward that cached them. A RoPE or ALiBi sublayer keeps its own tables (ALiBi reuses its bias across calls), an
    /// attached <see cref="QkvTransform"/> may keep a projection it was handed for a later call, and a derived layer may
    /// keep more; only this exact type without those has been checked.
    /// </summary>
    protected internal override bool KeepsResultsBetweenCalls =>
        GetType() != typeof(MultiHeadAttentionLayer<T>) || UseAuxiliaryLoss || _alibiLayer is not null || _ropeLayer is not null
        || QkvTransform is not null;

    /// <inheritdoc />
    public override void ResetState()
    {
        // Clear cached values from forward and backward passes
        _lastInput = null;
        _lastOutput = null;
        _lastPreActivationOutput = null;
        _lastAttentionContext = null;
        _lastAttentionScores = null;
        _lastHeadOutputs = null;  // Clear per-head output cache
        _lastProjectedQueries = null;
        _lastProjectedKeys = null;
        _lastProjectedValues = null;

        // #1340 / #1359: these three fields were previously missed by ResetState
        // and accumulated across forward passes — contributing to the per-call
        // heap retention measured at ~79 KB/call on AiDotNet 0.198.0 (down from
        // 1.55 MB on 0.75.4 after Tensors PR #360 closed the CompiledDelegateChain
        // gap, but still measurable). They also caused the stale-reference NaN
        // bug for deeper-layer MHA documented in #1359.
        _lastQueryInput = null;
        _lastKeyInput = null;
        _lastValueInput = null;

        _queryWeightsGradient = null;
        _keyWeightsGradient = null;
        _valueWeightsGradient = null;
        _outputWeightsGradient = null;
        _outputBiasGradient = null;
    }

    /// <summary>
    /// Overrides the base SetTrainingMode to drop training-only caches when
    /// transitioning to eval mode. Without this, the Forward path's
    /// unconditional cache writes (lines 992-1094) retain tensors across
    /// inference calls — the source of the per-call retention measured in
    /// #1340 and the stale-reference NaN bugs in #1359.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The cache fields (<c>_lastQueryInput</c>, <c>_lastProjectedQueries</c>,
    /// <c>_lastAttentionScores</c>, etc.) are written unconditionally inside
    /// Forward because the backward pass needs them. When the consumer switches
    /// to eval mode via <c>model.SetTrainingMode(false)</c>, those caches are
    /// no longer needed but were previously leaked until the model itself was
    /// disposed. This override drops them on the mode transition.
    /// </para>
    /// <para>
    /// Training-mode → training-mode (re-entrant) is a no-op: the next Forward
    /// will overwrite the cache fields anyway, so we only clear on
    /// <c>training=false</c> to avoid pointless work.
    /// </para>
    /// </remarks>
    public override void SetTrainingMode(bool isTraining)
    {
        // CodeRabbit feedback on #1366: only ResetState on a true
        // training→eval transition. Calling SetTrainingMode(false) when the
        // layer is ALREADY in eval mode (e.g. consumer re-asserts eval after
        // a Predict batch) shouldn't clear caches a second time — the caches
        // are already null and the bookkeeping would be wasted work + risk
        // clearing other state the layer might have set since the last
        // transition. Capture the previous mode before delegating to base,
        // then gate the ResetState() on the actual edge.
        bool wasTraining = IsTrainingMode;
        base.SetTrainingMode(isTraining);
        if (wasTraining && !isTraining)
        {
            ResetState();
        }
    }

    /// <inheritdoc />
    internal override long EstimateStructuralParameterCount(int inputChannelsOrFeatures, out int outputChannelsOrFeatures)
    {
        int dim = _embeddingDimension > 0 ? _embeddingDimension : Math.Max(1, inputChannelsOrFeatures);
        long d = dim;
        outputChannelsOrFeatures = dim;
        return 4L * d * d + d + (_useQueryBias ? d : 0L) + (_useValueBias ? d : 0L);
    }
}

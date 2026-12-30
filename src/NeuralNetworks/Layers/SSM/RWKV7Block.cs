using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Memory;

namespace AiDotNet.NeuralNetworks.Layers.SSM;

/// <summary>
/// Implements a single RWKV-7 "Goose" block with the WKV-7 kernel featuring dynamic state evolution.
/// </summary>
/// <remarks>
/// <para>
/// RWKV-7 is the seventh generation of the RWKV architecture, introducing expressive dynamic state
/// evolution that replaces the fixed exponential decay of previous versions with learnable, data-dependent
/// transition matrices. This allows the model to dynamically control how information is stored, retained,
/// and forgotten in the recurrent state.
/// </para>
/// <para>
/// Each block contains two sub-layers with residual connections:
/// <code>
///   Time Mixing (WKV-7 kernel):
///     1. Token shift: lerp between current and previous token
///     2. Compute r, k, v, a, b from shifted inputs via linear projections
///     3. WKV-7 state update: state_t = diag(a_t) * state_{t-1} + b_t^T * (k_t * v_t^T)
///     4. Output: sigmoid(r_t) * GroupNorm(state_t * k_t)
///     5. Linear output projection
///
///   Channel Mixing (squared-ReLU FFN, no receptance gate):
///     1. Token shift: lerp between current and previous token
///     2. k_t = W_k * shifted_k
///     3. output = W_v * ReLU(k_t)^2
/// </code>
/// </para>
/// <para>
/// Key innovations over RWKV-6 "Finch":
/// <list type="bullet">
///   <item>Learnable transition vectors a_t (diagonal state decay) and b_t (additive state injection)</item>
///   <item>State evolution: S_t = diag(a_t) * S_{t-1} + b_t * (k_t * v_t), replacing fixed exp decay</item>
///   <item>Group normalization on WKV output for stability</item>
///   <item>Channel mixing drops RWKV-6's receptance gate and keeps the squared-ReLU FFN</item>
/// </list>
/// </para>
/// <para><b>For Beginners:</b> This is one layer in the RWKV-7 model. Think of it as a smart
/// information processor that:
/// 1. Reads the current word and blends it with the previous word
/// 2. Decides what to remember and what to forget (using learnable transition rules)
/// 3. Produces an output that captures both local and long-range context
///
/// Unlike Transformers that re-read the entire text each time, RWKV-7 keeps a compact running
/// summary (the "state") that gets updated with each new word, making it very efficient.
/// </para>
/// <para>
/// <b>Reference:</b> Peng et al., "RWKV-7 Goose with Expressive Dynamic State Evolution", 2025.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.StateSpaceModel)]
[LayerCategory(LayerCategory.Recurrent)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, IsStateful = true, Cost = ComputeCost.High, TestInputShape = "4, 16", TestConstructorArgs = "4, 16, 2")]
// Shape-preserving. Relations discovered by probing; roles read from the forward - this folder's
// convention is seqLen = Shape[rank-2], modelDim = Shape[rank-1], so rank 2 is [Time, Features].
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class RWKV7Block<T> : LayerBase<T>, IShapeContract
{
    // Configuration
    private readonly int _modelDimension;
    private readonly int _numHeads;
    private readonly int _headDimension;
    private readonly int _ffnDimension;

    // ============ Time Mixing Parameters ============

    // Token shift mixing coefficients: [modelDim]
    private Tensor<T> _timeMixR;
    private Tensor<T> _timeMixK;
    private Tensor<T> _timeMixV;
    private Tensor<T> _timeMixA;  // v7: shift coefficient for 'a' (state decay)
    private Tensor<T> _timeMixB;  // v7: shift coefficient for 'b' (state injection)

    // Linear projections: [modelDim, modelDim]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _receptanceWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _keyWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _valueWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _outputWeights;

    // v7: Dynamic state evolution projections
    /// <summary>
    /// Low-rank decay projection, first factor: <c>w1</c> in <c>w = w0 + tanh(x_w @ w1) @ w2</c>.
    /// </summary>
    /// <remarks>
    /// The reference (RWKV-LM RWKV-v7) makes the data-dependent part of the decay both LOW-RANK and
    /// tanh-BOUNDED, and initialises this factor to ZERO so the decay starts exactly at the w0 ramp
    /// and the projection only earns influence through training. A full-rank unbounded projection
    /// initialised to noise â€” which is what this layer used to have â€” perturbs the ramp from the
    /// first step and lets the decay logit drift without limit, which is how a state with
    /// near-1.0 retention channels runs away.
    /// </remarks>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _w1;        // [modelDim, decayLoraRank], zeros

    /// <summary>Low-rank decay projection, second factor: <c>w2</c>. Orthogonal init, gain 0.1.</summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _w2;        // [decayLoraRank, modelDim]

    /// <summary>
    /// Low-rank ICL-rate projection, first factor: <c>a1</c> in <c>a = sigmoid(a0 + (x_a @ a1) @ a2)</c>.
    /// Zero-initialised for the same reason as <see cref="_w1"/>; note the reference applies NO tanh
    /// on this path, the sigmoid alone bounds it.
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _a1;        // [modelDim, iclLoraRank], zeros

    /// <summary>Low-rank ICL-rate projection, second factor: <c>a2</c>. Orthogonal init, gain 0.1.</summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _a2;        // [iclLoraRank, modelDim]

    /// <summary>
    /// LoRA rank shared by the decay and ICL-rate projections:
    /// <c>max(32, round(2.5*sqrt(C)/32)*32)</c>, per the reference.
    /// </summary>
    private readonly int _loraRank;

    /// <summary>Gate LoRA rank: <c>max(32, round(5*sqrt(C)/32)*32)</c> â€” wider than the decay/ICL rank.</summary>
    private readonly int _gateLoraRank;

    /// <summary>Value-residual LoRA rank: <c>max(32, round(1.7*sqrt(C)/32)*32)</c> â€” the narrowest of the three.</summary>
    private readonly int _mvLoraRank;

    /// <summary>Bias of the value-residual gate, <c>v0</c>. Init <c>0.73 - linear*0.4</c>.</summary>
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _v0;        // [modelDim]

    /// <summary>Value-residual LoRA first factor, zero-initialised.</summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _v1;        // [modelDim, mvLoraRank]

    /// <summary>Value-residual LoRA second factor. Orthogonal init, gain 0.1.</summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _v2;        // [mvLoraRank, modelDim]

    /// <summary>
    /// The value-residual gate parameters (v0, v1, v2), in that order.
    /// </summary>
    /// <remarks>
    /// Exposed so the cross-layer gradient tests can target exactly these. They are the only
    /// parameters whose gradient depends on a DIFFERENT layer's output, so they are the ones a
    /// broken cross-layer edge silently starves.
    /// </remarks>
    internal Tensor<T>[] ValueResidualParameters => [_v0, _v1, _v2];

    /// <summary>The value projection weights, which the first layer publishes as v_first.</summary>
    internal Tensor<T> ValueProjectionWeights => _valueWeights;

    /// <summary>
    /// The time-mixing output projection, which RWKV-7 initializes to exactly zero.
    /// </summary>
    /// <remarks>
    /// Exposed for gradient tests, which must move it off zero first. While it is zero the whole
    /// time-mixing branch contributes nothing, so <c>dL/dW = normed^T (dL/dout) W_out^T = 0</c> for
    /// EVERY parameter upstream of it. That zero is correct, not a defect â€” but it means a gradient
    /// test run at initialization measures nothing at all.
    /// </remarks>
    internal Tensor<T> OutputProjectionWeights => _outputWeights;

    /// <summary>v_first handed in for THIS forward pass; null when this block is the first layer.</summary>
    [AiDotNet.Attributes.Scratch]
    [KeepsActivation("Cross-layer value-residual tensor passed into ForwardWithValueResidual and consumed during the forward pass")]
    private Tensor<T>? _incomingVFirst;

    /// <summary>v_first this block publishes for the next one. Per-pass, never carried across calls.</summary>
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _publishedVFirst;

    /// <summary>
    /// Per-head, per-channel bonus scale: <c>x += (r (*) k (*) r_k).sum(-1) * v</c>, applied AFTER
    /// the group norm (arXiv:2503.14456).
    /// </summary>
    /// <remarks>
    /// A direct current-token path that bypasses the recurrent state entirely â€” the head's own rÂ·k
    /// agreement, scaled per channel, gates a copy of v straight into the output. Omitting it does
    /// not break shapes, so it compiles and trains while quietly removing one of the two routes
    /// information can take through the block. Reference init: zeros(H, N) - 0.04.
    /// </remarks>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _rk;        // [numHeads, headDim]

    /// <summary>Token-shift mix for the gate branch, <c>x_g</c> in the reference.</summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _timeMixG;  // [modelDim]

    /// <summary>Gate LoRA first factor, zero-initialised: <c>g = sigmoid(x_g @ g1) @ g2</c>.</summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _g1;        // [modelDim, gateLoraRank]

    /// <summary>Gate LoRA second factor. Orthogonal init, gain 0.1.</summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _g2;        // [gateLoraRank, modelDim]
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _aBias;     // [modelDim]
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _bBias;     // [modelDim]

    /// <summary>
    /// Per-channel scale forming the removal key: kappa_t = k_t (*) k_k (arXiv:2503.14456, Eq. 17).
    /// </summary>
    /// <remarks>
    /// The kernel L2-normalises kappa per head, so only this vector's DIRECTION per head matters to
    /// the removal term; its magnitude is divided out. Reference init (RWKV-LM RWKV-v7):
    /// <c>k_k = 0.71 - linear*0.1</c> with <c>linear[n] = n/(C-1) - 0.5</c>.
    /// </remarks>
    private Tensor<T> _kk;        // [modelDim]

    /// <summary>
    /// Per-channel scale forming the value-injection key: kTilde_t = k_t (*) (1 + (a_t - 1) (*) k_a).
    /// </summary>
    /// <remarks>
    /// Interpolates the key toward its ICL-rate-modulated form. At a_t = 1 this is the identity
    /// (kTilde = k), so the block degrades to a plain delta rule when the in-context learning rate
    /// saturates. Reference init: <c>k_a = 1.02</c>.
    /// </remarks>
    private Tensor<T> _ka;        // [modelDim]

    // v7: Group norm on WKV output (per head)
    private Tensor<T> _groupNormGamma;  // [modelDim]
    private Tensor<T> _groupNormBeta;   // [modelDim]

    // ============ Channel Mixing Parameters ============

    private Tensor<T> _channelMixK;  // [modelDim]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _channelKeyWeights;        // [modelDim, ffnDim]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _channelValueWeights;      // [ffnDim, modelDim]

    // ============ Layer Norms ============

    private Tensor<T> _normGamma1;
    private Tensor<T> _normBeta1;
    private Tensor<T> _normGamma2;
    private Tensor<T> _normBeta2;

    // ============ Cached values for backward ============

    private int[]? _originalInputShape;

    // Time mixing forward caches
    [Scratch]
    private Tensor<T>? _cachedWkvOut;
    [Scratch]
    private Tensor<T>? _cachedR;       // [batch, seqLen, modelDim] receptance projection
    [Scratch]
    private Tensor<T>? _cachedK;       // [batch, seqLen, modelDim] key projection
    [Scratch]
    private Tensor<T>? _cachedV;       // [batch, seqLen, modelDim] value projection
    [Scratch]
    private Tensor<T>? _cachedTimeMixNormed1; // [batch, seqLen, modelDim] normed input to time mixing
    // WKV pre-gate values are reconstructed from _cachedWkvGated / sigmoid(r) during backward
    [Scratch]
    private Tensor<T>? _cachedWkvGated;    // [batch, seqLen, modelDim] after gate, before groupNorm
    // Previous tokens per timestep reconstructed from _cachedTimeMixNormed1 during backward

    // Channel mixing forward caches

    // ============ Gradients ============

    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _timeMixRGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _timeMixKGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _timeMixVGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _timeMixAGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _timeMixBGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _receptanceWeightsGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _keyWeightsGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _valueWeightsGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _outputWeightsGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _w1Grad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _w2Grad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _aBiasGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _a1Grad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _a2Grad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _bBiasGrad;
    // Must exist and sit at the same index as _kk/_ka in GetAllParameterTensors: the two lists are
    // zipped positionally by UpdateParameters and GetParameterGradients.
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _v0Grad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _v1Grad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _v2Grad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _rkGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _timeMixGGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _g1Grad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _g2Grad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _kkGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _kaGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _groupNormGammaGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _groupNormBetaGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _channelMixKGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _channelKeyWeightsGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _channelValueWeightsGrad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _normGamma1Grad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _normBeta1Grad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _normGamma2Grad;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _normBeta2Grad;

    // Recurrent state for autoregressive inference, sized by the last call's batch. As plain buffers they joined the
    // parameter layout once a forward had created them (96 values at d 8, batch 2), so a model could not be restored
    // from its own GetParameters after a forecast (#3099). Input-sized state stays out of the flat parameter vector
    // but is still serialized and cloned, so a full copy continues the source's stream.
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Tensor<T>? _recurrentState;       // [batch, numHeads, headDim, headDim]
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Tensor<T>? _prevToken;            // [batch, modelDim] for time mixing token shift
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Tensor<T>? _prevChannelToken;     // [batch, modelDim] for channel mixing token shift

    /// <summary>
    /// Training support is approximate: gradients flow through residual connections and weight
    /// gradients are accumulated, but full backpropagation through the WKV-7 recurrent kernel
    /// is not yet implemented. Suitable for fine-tuning with small learning rates.
    /// </summary>
    public override bool SupportsTraining => true;

    /// <summary>Gets the model dimension.</summary>
    public int ModelDimension => _modelDimension;

    /// <summary>Gets the number of attention heads.</summary>
    public int NumHeads => _numHeads;

    /// <summary>Gets the dimension per head.</summary>
    public int HeadDimension => _headDimension;

    /// <summary>Gets the feed-forward network dimension.</summary>
    public int FFNDimension => _ffnDimension;

    /// <summary>
    /// RWKV-7's Global ICLR Multiplier <c>c</c>, applied to the state transition's removal term.
    /// </summary>
    private readonly double _globalIclrMultiplier;

    /// <summary>
    /// The paper's clamping lower bound <c>u = exp(-e^(-1/2))</c> on the decay multiplier
    /// (arXiv:2503.14456, Eq. 12 and Appendix C, Theorem 1 â€” quoted there as 0.5452...).
    /// </summary>
    private static readonly double DecayClampLowerBound = Math.Exp(-Math.Exp(-0.5));

    /// <summary>Construction state: the 'sequenceLength' the layer was built with.</summary>
    private readonly int _sequenceLength;

    /// <summary>Construction state: the 'ffnMultiplier' the layer was built with.</summary>
    private readonly double _ffnMultiplier;

    /// <summary>
    /// Creates a new RWKV-7 block.
    /// </summary>
    /// <param name="sequenceLength">Maximum sequence length.</param>
    /// <param name="modelDimension">Model dimension (d_model). Default: 256.</param>
    /// <param name="numHeads">Number of heads for multi-headed states. Default: 4. Must divide modelDimension.</param>
    /// <param name="ffnMultiplier">FFN expansion multiplier. Default: 3.5 (RWKV-7 standard).</param>
    /// <param name="activationFunction">Optional activation on final output.</param>
    public RWKV7Block(
        int sequenceLength,
        int modelDimension = 256,
        int numHeads = 4,
        double ffnMultiplier = 3.5,
        IActivationFunction<T>? activationFunction = null,
        IInitializationStrategy<T>? initializationStrategy = null,
        double globalIclrMultiplier = 1.0)
        : base(
            [sequenceLength, modelDimension],
            [sequenceLength, modelDimension],
            activationFunction ?? new IdentityActivation<T>())
    {
        _ffnMultiplier = ffnMultiplier;
        _sequenceLength = sequenceLength;
        // Theorem 1 (arXiv 2503.14456, Appendix C) is stated for c in (0, 1 + u); outside that range
        // the eigenvalue bound it proves no longer applies, so reject rather than silently accept.
        if (globalIclrMultiplier <= 0.0 || globalIclrMultiplier >= 1.0 + DecayClampLowerBound)
            throw new ArgumentOutOfRangeException(
                nameof(globalIclrMultiplier),
                globalIclrMultiplier,
                $"Global ICLR multiplier must lie in (0, {1.0 + DecayClampLowerBound}).");
        _globalIclrMultiplier = globalIclrMultiplier;

        InitializationStrategy = initializationStrategy ?? InitializationStrategies<T>.Eager;

        if (sequenceLength <= 0)
            throw new ArgumentException($"Sequence length ({sequenceLength}) must be positive.", nameof(sequenceLength));
        if (modelDimension <= 0)
            throw new ArgumentException($"Model dimension ({modelDimension}) must be positive.", nameof(modelDimension));
        if (numHeads <= 0)
            throw new ArgumentException($"Number of heads ({numHeads}) must be positive.", nameof(numHeads));
        if (modelDimension % numHeads != 0)
            throw new ArgumentException($"Model dimension ({modelDimension}) must be divisible by numHeads ({numHeads}).", nameof(numHeads));
        if (ffnMultiplier <= 0)
            throw new ArgumentException($"FFN multiplier ({ffnMultiplier}) must be positive.", nameof(ffnMultiplier));

        _modelDimension = modelDimension;
        _numHeads = numHeads;
        _headDimension = modelDimension / numHeads;
        _ffnDimension = (int)(modelDimension * ffnMultiplier);

        // Time mixing
        _timeMixR = new Tensor<T>([modelDimension]);
        _timeMixK = new Tensor<T>([modelDimension]);
        _timeMixV = new Tensor<T>([modelDimension]);
        _timeMixA = new Tensor<T>([modelDimension]);
        _timeMixB = new Tensor<T>([modelDimension]);

        _receptanceWeights = new Tensor<T>([modelDimension, modelDimension]);
        _keyWeights = new Tensor<T>([modelDimension, modelDimension]);
        _valueWeights = new Tensor<T>([modelDimension, modelDimension]);
        _outputWeights = new Tensor<T>([modelDimension, modelDimension]);

        // LoRA rank shared by both projections: max(32, round(2.5*sqrt(C)/32)*32), per the reference.
        _loraRank = Math.Max(32, (int)Math.Round(2.5 * Math.Sqrt(modelDimension) / 32.0) * 32);

        _w1 = new Tensor<T>([modelDimension, _loraRank]);
        _w2 = new Tensor<T>([_loraRank, modelDimension]);
        _aBias = new Tensor<T>([modelDimension]);
        _a1 = new Tensor<T>([modelDimension, _loraRank]);
        _a2 = new Tensor<T>([_loraRank, modelDimension]);
        _bBias = new Tensor<T>([modelDimension]);
        _gateLoraRank = Math.Max(32, (int)Math.Round(5.0 * Math.Sqrt(modelDimension) / 32.0) * 32);
        _mvLoraRank = Math.Max(32, (int)Math.Round(1.7 * Math.Sqrt(modelDimension) / 32.0) * 32);
        _v0 = new Tensor<T>([modelDimension]);
        _v1 = new Tensor<T>([modelDimension, _mvLoraRank]);
        _v2 = new Tensor<T>([_mvLoraRank, modelDimension]);
        _rk = new Tensor<T>([numHeads, modelDimension / numHeads]);
        _timeMixG = new Tensor<T>([modelDimension]);
        _g1 = new Tensor<T>([modelDimension, _gateLoraRank]);
        _g2 = new Tensor<T>([_gateLoraRank, modelDimension]);
        _kk = new Tensor<T>([modelDimension]);
        _ka = new Tensor<T>([modelDimension]);

        _groupNormGamma = new Tensor<T>([modelDimension]);
        _groupNormBeta = new Tensor<T>([modelDimension]);

        // Channel mixing
        _channelMixK = new Tensor<T>([modelDimension]);
        _channelKeyWeights = new Tensor<T>([modelDimension, _ffnDimension]);
        _channelValueWeights = new Tensor<T>([_ffnDimension, modelDimension]);

        // Layer norms
        _normGamma1 = new Tensor<T>([modelDimension]);
        _normBeta1 = new Tensor<T>([modelDimension]);
        _normGamma2 = new Tensor<T>([modelDimension]);
        _normBeta2 = new Tensor<T>([modelDimension]);

        InitializeParameters();

        // Register trainable parameters for tape-based autodiff
        RegisterTrainableParameter(_receptanceWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_keyWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_valueWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_outputWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_w1, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_w2, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_aBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_a1, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_a2, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_v0, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_v1, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_v2, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_rk, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_timeMixG, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_g1, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_g2, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_kk, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_ka, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_channelKeyWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_channelValueWeights, PersistentTensorRole.Weights);

        // Token-shift interpolation (mu) vectors, group-norm and layer-norm affine
        // parameters are all learnable in RWKV-7. With the forward now fully
        // tape-connected they receive correct gradients, so register them too.
        RegisterTrainableParameter(_timeMixR, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_timeMixK, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_timeMixV, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_timeMixA, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_timeMixB, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_channelMixK, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_groupNormGamma, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_groupNormBeta, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_normGamma1, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_normBeta1, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_normGamma2, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_normBeta2, PersistentTensorRole.Biases);

        NoteConstructorInitialization();
    }

    /// <summary>
    /// Set when the constructor initialised without a seed, with the parameter fingerprint at that point.
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    private bool _initializedWithoutSeed;

    [AiDotNet.Attributes.Scratch]
    private long _unseededInitFingerprint;

    // The tensors InitializeParameters writes, in a fixed order, for the construction fingerprint.
    private Tensor<T>[] InitializedTensors() => new[]
    {
        _receptanceWeights, _keyWeights, _valueWeights, _outputWeights, _w1, _w2, _aBias, _a1, _a2, _bBias, _v0, _v1, _v2, _rk, _timeMixG, _g1, _g2, _kk, _ka, _channelKeyWeights, _channelValueWeights, _timeMixR, _timeMixK, _timeMixV, _timeMixA, _timeMixB, _channelMixK, _groupNormGamma, _groupNormBeta, _normGamma1, _normBeta1, _normGamma2, _normBeta2
    };

    /// <summary>
    /// Records a constructor initialisation that ran without a seed, so a seed assigned later can redo it.
    /// </summary>
    private void NoteConstructorInitialization()
    {
        // A seed drawn from a construction scope an earlier model left armed was chosen by nobody; the model that
        // adopts this layer replaces it, and that replacement must redo the draw like a first seed does.
        if (RandomSeed.HasValue && !RandomSeedCameFromConstructionScope) return;
        _initializedWithoutSeed = true;
        _unseededInitFingerprint = ComputeParameterFingerprint(InitializedTensors());
    }

    /// <inheritdoc />
    /// <remarks>
    /// This layer draws random values in its constructor. Built into an explicit architecture layer list it is
    /// constructed before the network opens its seed scope, so it initialised unseeded and the seed arrives
    /// later, when the network wires layer seeds. If the parameters are still exactly what construction made,
    /// the initialisation is redone from the seed, so equal seeds reproduce the initial weights (#2290 review).
    /// Weights that were trained, loaded or set since are left alone.
    /// </remarks>
    protected override void OnRandomSeedAssigned()
    {
        if (!_initializedWithoutSeed) return;
        _initializedWithoutSeed = false;
        if (ComputeParameterFingerprint(InitializedTensors()) != _unseededInitFingerprint) return;
        RestartSeededInitializationSequence();
        InitializeParameters();
    }

    // Where the block stands in its stack: the reference's layer_id and n_layer. A block on its own is the first of one.
    [AiDotNet.Attributes.Scratch]
    private int _stackIndex;

    [AiDotNet.Attributes.Scratch]
    private int _stackCount = 1;

    /// <summary>Tells a new block its place in a stack, on which the reference's starting ramps depend.</summary>
    internal void SetStackPosition(int index, int count)
    {
        if (index < 0 || index >= count) throw new ArgumentOutOfRangeException(nameof(index));
        _stackIndex = index;
        _stackCount = count;
        InitializeRamps();
        if (_initializedWithoutSeed) _unseededInitFingerprint = ComputeParameterFingerprint(InitializedTensors());
    }

    /// <summary>
    /// The starting values that depend on the channel and on the block's place in the stack (RWKV-LM,
    /// RWKV-v7/train_temp/src/model.py): the token-shift mixes, the decay logit w0 and the in-context rate a0.
    /// </summary>
    private void InitializeRamps()
    {
        double fromFirst = _stackCount > 1 ? (double)_stackIndex / (_stackCount - 1) : 0.0;
        double toLast = 1.0 - (double)_stackIndex / _stackCount;
        var channel = Engine.TensorArange<double>(0.0, _modelDimension, 1.0);

        // The reference stores x = 1 - (n/C)^p, the share of the PREVIOUS token (x + (shift(x) - x) * x_r). The mixes here
        // are the share of the current token, (n/C)^p.
        var ratio = Engine.TensorDivideScalar(channel, (double)_modelDimension);
        void Mix(Tensor<T> mix, double power) => Engine.TensorCopy(Engine.TensorPower(ratio, power).Cast<T>(), mix);
        Mix(_timeMixR, 0.2 * toLast);
        Mix(_timeMixK, 0.7 * toLast);
        Mix(_timeMixV, 0.7 * toLast);
        Mix(_timeMixA, 0.9 * toLast);
        Mix(_timeMixB, 0.9 * toLast);
        Mix(_timeMixG, 0.2 * toLast);
        Mix(_channelMixK, Math.Pow(toLast, 4));

        // The ramps are evaluated in double and rounded to T once, as the reference does: w0 is a sum of terms near +/-6
        // that cancels toward 0, so evaluating it in a narrow T such as Half loses ulps.
        var fraction = _modelDimension > 1
            ? Engine.TensorDivideScalar(channel, (double)(_modelDimension - 1))
            : new Tensor<double>([_modelDimension]);

        // zz is the channel's position within its head mapped to [-1, 1]; the head pattern repeats numHeads times.
        Tensor<double> zz;
        if (_headDimension > 1)
        {
            double halfSpan = (_headDimension - 1) / 2.0;
            var inHead = Engine.TensorTile(Engine.TensorArange<double>(0.0, _headDimension, 1.0), [_numHeads]);
            zz = Engine.TensorDivideScalar(Engine.TensorAddScalar(inHead, -halfSpan), halfSpan);
        }
        else
        {
            zz = new Tensor<double>([_modelDimension]);
        }

        var zigzag = Engine.TensorMultiply(zz, Engine.TensorAbs(zz));
        double exponent = fromFirst > 0.0 ? 1.0 + Math.Pow(fromFirst, 0.3) : 1.0;
        var curve = fromFirst > 0.0 ? Engine.TensorPower(fraction, exponent) : fraction;
        Engine.TensorCopy(
            Engine.TensorAdd(
                Engine.TensorAddScalar(Engine.TensorMultiplyScalar(curve, 6.0), -6.0 + 0.5),
                Engine.TensorMultiplyScalar(zigzag, 2.5)).Cast<T>(),
            _aBias);

        // a0 = -0.19 + 0.3 zigzag + 0.4 (n/(C-1) - 0.5)
        var centred = _modelDimension > 1 ? Engine.TensorAddScalar(fraction, -0.5) : fraction;
        Engine.TensorCopy(
            Engine.TensorAdd(
                Engine.TensorAddScalar(Engine.TensorMultiplyScalar(centred, 0.4), -0.19),
                Engine.TensorMultiplyScalar(zigzag, 0.3)).Cast<T>(),
            _bBias);
    }

    private void InitializeParameters()
    {
        InitializeRamps();

        // Channel index n = 0..C-1 and its fraction n/(C-1) (all zeros when C == 1), shared by the ramps below.
        // The ramps are evaluated in double and rounded to T once, as the reference does: w0 is a sum of
        // terms near +/-6 that cancels toward 0, so evaluating it in a narrow T such as Half loses ulps.
        var channelIndex = Engine.TensorArange<double>(0.0, _modelDimension, 1.0);
        var channelFraction = _modelDimension > 1
            ? Engine.TensorDivideScalar(channelIndex, (double)(_modelDimension - 1))
            : new Tensor<double>([_modelDimension]);

        InitializeProjection(_receptanceWeights);
        InitializeProjection(_keyWeights);
        InitializeProjection(_valueWeights);
        // RWKV's reference initialization keeps the time-mix output projection
        // at zero so each newly initialized block begins as an exact residual
        // identity. A generic Xavier matrix here lets some otherwise-valid seeds
        // amplify the recurrent state on the very first optimizer step, producing
        // non-finite gradients before global clipping can act.
        _outputWeights.Fill(NumOps.Zero);

        // v7: State evolution projections - initialized for stable decay
        // Decay LoRA. w1 is ZERO so the data-dependent term starts at exactly tanh(0) = 0 and the
        // decay begins precisely at the w0 ramp below; w2 is orthogonal with gain 0.1. This is the
        // reference scheme, and the zero start is the load-bearing part â€” the previous full-rank
        // InitializeProjection(_aWeights) injected noise into the decay logit before a single step.
        _w1.Fill(NumOps.Zero);
        OrthogonalLoRA().InitializeWeights(_w2, _loraRank, _modelDimension);
        // Decay logit init, per the reference implementation (RWKV-LM RWKV-v7):
        //     www[n] = -6 + 6 * (n/(C-1))^(1 + ratio_0_to_1^0.3)
        //     w0[n]  = www[n] + 0.5 + zigzag[n] * 2.5
        // giving a per-channel RAMP of timescales rather than one shared value. Under the kernel's
        // w_t = exp(-e^(-1/2) * sigmoid(d_t)) this spans retention from about 0.55 (fast-forgetting
        // channels) to nearly 1.0 (near-permanent memory), which is the paper's (0.5453, 1) range.
        //
        // This replaces a flat Fill(-1.0), whose comment claimed "sigmoid(-1) ~ 0.27 retention". That
        // was true of the OLD kernel, which used sigmoid(d) directly as the retention; under Eq. 17
        // the same value gives ~0.85 on EVERY channel â€” uniform, long, and outside the spread the
        // architecture relies on to mix short- and long-range memory.
        //
        // InitializeRamps writes it.

        // ICL-rate LoRA, same scheme. No tanh on this path in the reference â€” the sigmoid applied to
        // the sum bounds it.
        _a1.Fill(NumOps.Zero);
        OrthogonalLoRA().InitializeWeights(_a2, _loraRank, _modelDimension);

        // Removal- and injection-key scales, initialised as in the reference implementation
        // (RWKV-LM RWKV-v7): k_k = 0.71 - linear*0.1 with linear[n] = n/(C-1) - 0.5, and
        // k_a = 1.02. The k_k ramp gives early channels a slightly larger removal scale than late
        // ones; k_a just above 1 starts the injection key a touch beyond a plain delta rule.
        // linear[n] = n/(C-1) - 0.5, or 0 when C == 1.
        var linearRamp = _modelDimension > 1
            ? Engine.TensorAddScalar(channelFraction, -0.5)
            : new Tensor<double>([_modelDimension]);
        Engine.TensorCopy(Engine.ScalarMinusTensor(0.71, Engine.TensorMultiplyScalar(linearRamp, 0.1)).Cast<T>(), _kk);
        _ka.Fill(NumOps.FromDouble(1.02));

        // r_k bonus scale, and the gate LoRA (same zero/orthogonal scheme as the decay and ICL pairs).
        _rk.Fill(NumOps.FromDouble(-0.04));

        // Value-residual gate. v0 = 0.73 - linear*0.4 puts sigmoid(v0) near 0.6-0.7 at init, so a fresh
        // deeper layer already leans toward the first layer.s values and learns its way off that.
        Engine.TensorCopy(Engine.ScalarMinusTensor(0.73, Engine.TensorMultiplyScalar(linearRamp, 0.4)).Cast<T>(), _v0);
        _v1.Fill(NumOps.Zero);
        OrthogonalLoRA().InitializeWeights(_v2, _mvLoraRank, _modelDimension);
        _g1.Fill(NumOps.Zero);
        OrthogonalLoRA().InitializeWeights(_g2, _gateLoraRank, _modelDimension);
        _groupNormGamma.Fill(NumOps.One);
        _groupNormBeta.Fill(NumOps.Zero);

        InitializeProjection(_channelKeyWeights);
        // The channel-mix value projection is likewise zero-initialized in the
        // reference RWKV recipe. The key path still receives gradients through
        // this projection after the first update while the residual stream starts
        // numerically stable.
        _channelValueWeights.Fill(NumOps.Zero);

        _normGamma1.Fill(NumOps.One);
        _normBeta1.Fill(NumOps.Zero);
        _normGamma2.Fill(NumOps.One);
        _normBeta2.Fill(NumOps.Zero);

        // Arena workspace: pre-allocate forward pass buffers for zero-allocation hot path
        Workspace = new LayerWorkspace<T>(timestepCount: 10, sequenceCount: 12);
        // TimeMixing timestep buffers
        Workspace.DeclareTimestep(TsRInput, _modelDimension);
        Workspace.DeclareTimestep(TsKInput, _modelDimension);
        Workspace.DeclareTimestep(TsVInput, _modelDimension);
        Workspace.DeclareTimestep(TsAInput, _modelDimension);
        Workspace.DeclareTimestep(TsBInput, _modelDimension);
        Workspace.DeclareTimestep(TsWkvOut, _modelDimension);
        // ChannelMixing timestep buffers
        Workspace.DeclareTimestep(TsCmKInput, _modelDimension);
        Workspace.DeclareTimestep(TsCmKSquared, _ffnDimension);
        // TimeMixing sequence buffers
        Workspace.DeclareSequence(SqAllR, _modelDimension);
        Workspace.DeclareSequence(SqAllK, _modelDimension);
        Workspace.DeclareSequence(SqAllV, _modelDimension);
        Workspace.DeclareSequence(SqAllA, _modelDimension);
        Workspace.DeclareSequence(SqAllB, _modelDimension);
        Workspace.DeclareSequence(SqAllWkv, _modelDimension);
        Workspace.DeclareSequence(SqAllWkvPre, _modelDimension);
        Workspace.DeclareSequence(SqAllWkvGated, _modelDimension);
        // ChannelMixing sequence buffers
        Workspace.DeclareSequence(SqCmAllVProj, _modelDimension);
        Workspace.DeclareSequence(SqCmAllKSquared, _ffnDimension);
        Workspace.DeclareSequence(SqCmAllKProj, _ffnDimension);
    }

    /// <summary>Gets the workspace, throwing if not initialized.</summary>
    private LayerWorkspace<T> Ws => Workspace
        ?? throw new InvalidOperationException("RWKV7Block workspace not initialized.");

    // Workspace buffer indices â€” TimeMixing timestep buffers
    private const int TsRInput = 0, TsKInput = 1, TsVInput = 2;
    private const int TsAInput = 3, TsBInput = 4, TsWkvOut = 5;
    // Workspace buffer indices â€” ChannelMixing timestep buffers
    private const int TsCmKInput = 8, TsCmKSquared = 9;
    // Workspace buffer indices â€” TimeMixing sequence buffers
    private const int SqAllR = 0, SqAllK = 1, SqAllV = 2, SqAllA = 3;
    private const int SqAllB = 4, SqAllWkv = 5, SqAllWkvPre = 6, SqAllWkvGated = 7;
    // Workspace buffer indices â€” ChannelMixing sequence buffers
    private const int SqCmAllVProj = 9;
    // FFN-dimension sequence buffers (separate indices since different shape suffix)
    private const int SqCmAllKSquared = 10, SqCmAllKProj = 11;

    /// <summary>
    /// The reference's orthogonal LoRA initialisation (gain 0.1), driven by this layer's seeded stream
    /// when it has a <see cref="LayerBase{T}.RandomSeed"/>. A bare strategy drew from the process-shared
    /// generator, so a seeded RWKV-7 never reproduced its initial weights (#2290).
    /// </summary>
    private IInitializationStrategy<T> OrthogonalLoRA()
    {
        var strategy = new OrthogonalInitializationStrategy<T>(0.1);
        return RandomSeed.HasValue ? strategy.WithSeededRandom(Random) : strategy;
    }

    private void InitializeProjection(Tensor<T> tensor)
    {
        InitializeLayerWeights(tensor, tensor.Shape[0], tensor.Shape[1]);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => ForwardWithValueResidual(input, null).Output;

    /// <summary>
    /// Forward pass that also threads the RWKV-7 value residual, mirroring the reference's
    /// <c>x, v_first = block(x, v_first)</c>.
    /// </summary>
    /// <param name="input">The block input.</param>
    /// <param name="vFirst">The first layer's value projection, or <c>null</c> when this IS the first layer.</param>
    /// <returns>The block output, and the v_first to hand to the next block.</returns>
    /// <remarks>
    /// v_first travels as an ordinary VALUE through the call chain rather than through shared mutable
    /// state. That is what keeps it a normal edge on the tape â€” the same reason PyTorch expresses it
    /// as a plain tuple return â€” and it removes any question of which block is "first" at clone or
    /// deserialize time: whoever is handed <c>null</c> is first.
    /// </remarks>
    internal (Tensor<T> Output, Tensor<T> VFirst) ForwardWithValueResidual(Tensor<T> input, Tensor<T>? vFirst)
    {
        _incomingVFirst = vFirst;
        _publishedVFirst = null;
        _originalInputShape = input._shape;

        int rank = input.Shape.Length;
        int seqLen = rank >= 2 ? input.Shape[rank - 2] : 1;
        int modelDim = input.Shape[rank - 1];

        int batchSize = 1;
        for (int d = 0; d < rank - 2; d++)
            batchSize *= input.Shape[d];
        if (rank < 3) batchSize = 1;

        var input3D = rank == 2
            ? Engine.Reshape(input, new[] { 1, seqLen, modelDim })
            : Engine.Reshape(input, new[] { batchSize, seqLen, modelDim });

        // Pre-size workspace for this forward pass
        Ws.BeginForward(batchSize, seqLen);

        // Time mixing sub-layer with residual
        var normed1 = ApplyLayerNorm(input3D, _normGamma1, _normBeta1, batchSize, seqLen);
        var timeMixOut = TimeMixingForward(normed1, batchSize, seqLen);
        var afterTimeMix = Engine.TensorAdd(input3D, timeMixOut);

        // Channel mixing sub-layer with residual
        var normed2 = ApplyLayerNorm(afterTimeMix, _normGamma2, _normBeta2, batchSize, seqLen);
        var channelMixOut = ChannelMixingForward(normed2, batchSize, seqLen);
        var output3D = Engine.TensorAdd(afterTimeMix, channelMixOut);

        var result = ApplyActivation(output3D);

        if (rank == 2)
            return (Engine.Reshape(result, new[] { seqLen, _modelDimension }),
                    _publishedVFirst ?? vFirst ?? result);

        var outputShape = new int[rank];
        for (int i = 0; i < rank - 2; i++)
            outputShape[i] = input.Shape[i];
        outputShape[rank - 2] = seqLen;
        outputShape[rank - 1] = _modelDimension;
        // _publishedVFirst is set by TimeMixingForward: this block's own value projection when it is
        // the first layer, otherwise the one it was handed, passed straight through.
        return (Engine.Reshape(result, outputShape), _publishedVFirst ?? vFirst ?? result);
    }

    /// <summary>
    /// Drops the streaming caches (WKV state and both token-shift tokens) when they were produced by a call with a
    /// different batch size than <paramref name="batchSize"/>.
    /// </summary>
    private void DiscardCarriedStateFromAnotherBatch(int batchSize)
    {
        bool fromAnotherBatch =
            (_prevToken != null && _prevToken.Length != batchSize * _modelDimension)
            || (_prevChannelToken != null && _prevChannelToken.Length != batchSize * _modelDimension)
            || (_recurrentState != null && _recurrentState.Length != batchSize * _numHeads * _headDimension * _headDimension);
        if (!fromAnotherBatch) return;
        _recurrentState = null;
        _prevToken = null;
        _prevChannelToken = null;
    }

    /// <summary>
    /// Time mixing forward with WKV-7 dynamic state evolution kernel.
    /// </summary>
    private Tensor<T> TimeMixingForward(Tensor<T> x, int batchSize, int seqLen)
    {
        // The carried streaming state belongs to the batch that produced it. A call with a different batch size
        // cannot continue that stream, so it starts from a zero shift and a zero state rather than reshaping
        // another batch's last token (and WKV state) into this one, which threw for every batch-size change.
        DiscardCarriedStateFromAnotherBatch(batchSize);

        // State: [batch, numHeads, headDim, headDim] - matrix-valued per head.
        // Statefulness is for autoregressive streaming inference only; in training each
        // sequence is independent, so start from a fresh zero state every Forward (otherwise
        // repeated forwards over the same input are not idempotent â€” carried state poisons
        // finite-difference gradient checks). Streaming callers run in inference mode.
        bool continuing = !IsTrainingMode && _recurrentState != null && _recurrentState.Shape[0] == batchSize;
        var state = continuing && _recurrentState is not null
            ? _recurrentState
            : new Tensor<T>(new[] { batchSize, _numHeads, _headDimension, _headDimension });
        var xPrev = (!IsTrainingMode && _prevToken != null)
            ? _prevToken
            : new Tensor<T>(new[] { batchSize, _modelDimension });

        // Cache intermediate values for backward â€” zero allocation via workspace
        var allR = Ws.Sequence(SqAllR);
        var allK = Ws.Sequence(SqAllK);
        var allV = Ws.Sequence(SqAllV);
        var allA = Ws.Sequence(SqAllA);
        var allB = Ws.Sequence(SqAllB);
        var allWkv = Ws.Sequence(SqAllWkv);
        var allWkvPreGate = Ws.Sequence(SqAllWkvPre);
        var allWkvGated = Ws.Sequence(SqAllWkvGated);

        // Token-shift mix coefficients as [1, modelDim] rows for broadcasting over
        // batch. Computed once (tape-connected to the mix vectors) and reused each
        // timestep. Expressing the lerp mix*x_t + (1-mix)*x_prev in Engine ops means
        // (a) every matmul input is a FRESH tensor â€” the prior code wrote each
        // timestep's r/k/v/a/b input into a single reused workspace buffer, so the
        // tape (which saves references, not snapshots) read only the LAST timestep's
        // values during backward and produced wrong projection-weight gradients â€” and
        // (b) the mix coefficients stay on the autodiff graph.
        // ---- #1464 throughput: token-shift + the r/k/v/a/b projections do NOT depend on the
        // recurrent WKV state, so they are computed for the WHOLE sequence in ONE batched GEMM each
        // (over [batch*seqLen, modelDim]) instead of seqLen separate per-timestep GEMMs. Only the
        // WKV state recurrence below stays sequential. Every op is still on the autodiff tape, so
        // the projection-weight gradients are identical to the per-step formulation â€” clone-parity
        // and training results are unchanged; this is purely a per-step-overhead reduction.
        var ones1D = Tensor<T>.CreateDefault(new[] { _modelDimension }, NumOps.One);
        // Mix coefficients as [1, 1, modelDim] so they broadcast over [batch, seqLen, modelDim].
        var mixR3 = Engine.Reshape(_timeMixR, new[] { 1, 1, _modelDimension });
        var mixK3 = Engine.Reshape(_timeMixK, new[] { 1, 1, _modelDimension });
        var mixV3 = Engine.Reshape(_timeMixV, new[] { 1, 1, _modelDimension });
        var mixA3 = Engine.Reshape(_timeMixA, new[] { 1, 1, _modelDimension });
        var mixB3 = Engine.Reshape(_timeMixB, new[] { 1, 1, _modelDimension });
        var mixG3 = Engine.Reshape(_timeMixG, new[] { 1, 1, _modelDimension });
        var invR3 = Engine.Reshape(Engine.TensorSubtract(ones1D, _timeMixR), new[] { 1, 1, _modelDimension });
        var invK3 = Engine.Reshape(Engine.TensorSubtract(ones1D, _timeMixK), new[] { 1, 1, _modelDimension });
        var invV3 = Engine.Reshape(Engine.TensorSubtract(ones1D, _timeMixV), new[] { 1, 1, _modelDimension });
        var invA3 = Engine.Reshape(Engine.TensorSubtract(ones1D, _timeMixA), new[] { 1, 1, _modelDimension });
        var invB3 = Engine.Reshape(Engine.TensorSubtract(ones1D, _timeMixB), new[] { 1, 1, _modelDimension });
        var invG3 = Engine.Reshape(Engine.TensorSubtract(ones1D, _timeMixG), new[] { 1, 1, _modelDimension });

        // Token-shifted input over the whole sequence: xShifted[:, t, :] = x[:, t-1, :], with the
        // t=0 slot taken from the previous token (zeros in training; the streaming cache otherwise).
        // GetSliceAlongDimension / TensorSliceAxis / TensorConcatenate record their backward on the
        // tape (AiDotNet.Tensors >= 0.85.3, PR #487), so the shift's gradient scatters to the right
        // positions exactly as the prior per-step zero-copy slice did.
        var xPrev0 = (!IsTrainingMode && _prevToken != null)
            ? Engine.Reshape(_prevToken, new[] { batchSize, 1, _modelDimension })
            : new Tensor<T>(new[] { batchSize, 1, _modelDimension });
        Tensor<T> xShifted = seqLen > 1
            ? Engine.TensorConcatenate(new[] { xPrev0, Engine.TensorNarrow(x, 1, 0, seqLen - 1) }, axis: 1)
            : xPrev0;

        // Batched token-shift lerps: mix*x_t + (1-mix)*x_prev over all timesteps at once.
        var rIn = Engine.TensorAdd(Engine.TensorMultiply(x, mixR3), Engine.TensorMultiply(xShifted, invR3));
        var kIn = Engine.TensorAdd(Engine.TensorMultiply(x, mixK3), Engine.TensorMultiply(xShifted, invK3));
        var vIn = Engine.TensorAdd(Engine.TensorMultiply(x, mixV3), Engine.TensorMultiply(xShifted, invV3));
        var aIn = Engine.TensorAdd(Engine.TensorMultiply(x, mixA3), Engine.TensorMultiply(xShifted, invA3));
        var bIn = Engine.TensorAdd(Engine.TensorMultiply(x, mixB3), Engine.TensorMultiply(xShifted, invB3));
        var gIn = Engine.TensorAdd(Engine.TensorMultiply(x, mixG3), Engine.TensorMultiply(xShifted, invG3));

        // Batched projections: [batch*seqLen, modelDim] @ [modelDim, modelDim] -> reshape back to 3D.
        int bsl = batchSize * seqLen;
        var Rall = Engine.Reshape(Engine.TensorMatMul(Engine.Reshape(rIn, new[] { bsl, _modelDimension }), _receptanceWeights), new[] { batchSize, seqLen, _modelDimension });
        var Kall = Engine.Reshape(Engine.TensorMatMul(Engine.Reshape(kIn, new[] { bsl, _modelDimension }), _keyWeights), new[] { batchSize, seqLen, _modelDimension });
        var Vall = Engine.Reshape(Engine.TensorMatMul(Engine.Reshape(vIn, new[] { bsl, _modelDimension }), _valueWeights), new[] { batchSize, seqLen, _modelDimension });
        // Value residual (arXiv:2503.14456). The first layer publishes its value projection; every
        // layer above blends toward it, per channel:
        //     v = v + (v_first - v) * sigmoid(v0 + (x_v @ v1) @ v2)
        // Built entirely from IEngine ops so the blend is a normal set of tape edges and the gradient
        // reaches v0/v1/v2 AND flows back down into the producing layer's value projection.
        if (_incomingVFirst is null)
        {
            _publishedVFirst = Vall;
        }
        else
        {
            var vGate = Engine.Sigmoid(Engine.TensorAdd(
                Engine.Reshape(
                    Engine.TensorMatMul(
                        Engine.TensorMatMul(Engine.Reshape(vIn, new[] { bsl, _modelDimension }), _v1),
                        _v2),
                    new[] { batchSize, seqLen, _modelDimension }),
                Engine.Reshape(_v0, new[] { 1, 1, _modelDimension })));
            Vall = Engine.TensorAdd(
                Vall,
                Engine.TensorMultiply(Engine.TensorSubtract(_incomingVFirst, Vall), vGate));
            _publishedVFirst = _incomingVFirst;
        }

        var aBias3 = Engine.Reshape(_aBias, new[] { 1, 1, _modelDimension });
        var bBias3 = Engine.Reshape(_bBias, new[] { 1, 1, _modelDimension });
        // Decay logit:  w = w0 + tanh(x_w @ w1) @ w2      (low-rank, tanh-bounded)
        // ICL logit:    a = a0 + (x_a @ a1) @ a2          (low-rank; sigmoid applied below)
        // Both per the reference. The tanh on the decay path is what keeps the logit from drifting
        // once channels are initialised near the top of the paper's (0.5453, 1) retention range.
        var Aall = Engine.TensorAdd(
            Engine.Reshape(
                Engine.TensorMatMul(
                    Engine.Tanh(Engine.TensorMatMul(Engine.Reshape(aIn, new[] { bsl, _modelDimension }), _w1)),
                    _w2),
                new[] { batchSize, seqLen, _modelDimension }),
            aBias3);
        var Ball = Engine.TensorAdd(
            Engine.Reshape(
                Engine.TensorMatMul(
                    Engine.TensorMatMul(Engine.Reshape(bIn, new[] { bsl, _modelDimension }), _a1),
                    _a2),
                new[] { batchSize, seqLen, _modelDimension }),
            bBias3);

        // ---- #1464: the entire WKV state recurrence (diagonal decay + rank-1 injection + gated
        // readout) runs in ONE fused, differentiable engine op instead of ~10 tape micro-ops per
        // timestep. The kernel applies the r/a/b sigmoids internally and records a single tape node
        // whose backward is the BPTT adjoint of the recurrence, so the projection-weight gradients
        // are identical to the per-step formulation (clone-parity preserved) â€” it just removes the
        // per-timestep tape-dispatch overhead that made the memorization test exceed the 180s budget.
        //   S_t[di,vi] = sigmoid(a)[di]*S_{t-1}[di,vi] + (sigmoid(b)[di]*k[di])*v[vi]
        //   wkv_t[di]  = sigmoid(r)[di] * sum_vi S_t[di,vi]*k[vi]
        // MERGE NOTE (master -> this branch): master adapted this call when Tensors 0.120.2
        // replaced the old (r, k, v, a, b) surface with the paper-faithful generalised delta rule
        // (rProj, kappa, kTilde, vProj, decayLogit, iclRate, numHeads). That adaptation passed Kall
        // straight through as kappa and used kTilde = iclRate (*) Kall. This branch supersedes it:
        // it forms kappa and kTilde from the LEARNED _kk / _ka parameters per Eq. 7 and applies the
        // Global ICLR Multiplier to the transition term. Taking master's side here would have left
        // _kk, _ka and _globalIclrMultiplier declared and trained but with no effect on the output.

        // Generalised delta rule inputs (arXiv:2503.14456, Eq. 17). The kernel takes kappa
        // PRE-normalisation and forms -kappaHat and (a (*) kappaHat) itself, matching the reference
        // kernel call RWKV7_CLAMPW_CUDA(r, w, kTilde, v, -kk, kk*a); it likewise derives
        // w_t = exp(-e^(-1/2) * sigmoid(d_t)) from the decay LOGIT, so Aall is passed unactivated.
        //
        //   a_t      = sigmoid(Ball)              in-context learning rate, in (0,1)
        //   kappa_t  = k_t (*) k_k                removal key, L2-normalised per head in-kernel
        //   kTilde_t = k_t (*) (1 + (a_t-1)(*)k_a) value-injection key
        //
        // a_t is materialised here rather than inside the kernel because kTilde needs it too.
        var kk3 = Engine.Reshape(_kk, new[] { 1, 1, _modelDimension });
        var ka3 = Engine.Reshape(_ka, new[] { 1, 1, _modelDimension });
        var iclRate = Engine.Sigmoid(Ball);
        var kappa = Engine.TensorMultiply(Kall, kk3);
        var kTilde = Engine.TensorMultiply(
            Kall,
            Engine.TensorAddScalar(
                Engine.TensorMultiply(Engine.TensorSubtractScalar(iclRate, NumOps.One), ka3),
                NumOps.One));

        // Apply the paper's Global ICLR Multiplier c to the TRANSITION's removal term only. Scaling
        // the in-context learning rate here is exactly equivalent to
        //   A_t = diag(w_t) - c * kappaHat^T(a (*) kappaHat)
        // because the kernel forms the removal as kappaHat^T(a (*) kappaHat). It must NOT be applied
        // to the replacement key: Eq. 7 defines kTilde = k (*) lerp(1, a, alpha) with no c, so the
        // kTilde above deliberately keeps the unscaled iclRate.
        var iclRateTransition = _globalIclrMultiplier == 1.0
            ? iclRate
            : Engine.TensorMultiplyScalar(iclRate, NumOps.FromDouble(_globalIclrMultiplier));

        // The fused kernel starts from a zero state. An inference forward that continues a sequence (a carried
        // state from the previous call) runs the same recurrence from that state instead, and every inference
        // forward ends with the state the next call continues from.
        Tensor<T> wkvAll;
        Tensor<T>? finalWkvState = null;
        if (continuing)
        {
            wkvAll = WkvRecurrence(state, Rall, kappa, kTilde, Vall, Aall, iclRateTransition,
                batchSize, seqLen, computeOutputs: true, out var carried);
            finalWkvState = carried;
        }
        else
        {
            wkvAll = Engine.Rwkv7SequenceForward(Rall, kappa, kTilde, Vall, Aall, iclRateTransition, _numHeads);
            if (!IsTrainingMode)
            {
                WkvRecurrence(state, Rall, kappa, kTilde, Vall, Aall, iclRateTransition,
                    batchSize, seqLen, computeOutputs: false, out var carried);
                finalWkvState = carried;
            }
        }

        // Group-normalize (per head, per position) and project to the output â€” both batched over all
        // positions as [batch*seqLen, modelDim], so NO per-timestep ops remain in time-mixing.
        var wkv2d = Engine.Reshape(wkvAll, new[] { bsl, _modelDimension });
        var normed2d = ApplyGroupNorm(wkv2d, bsl);

        // r_k bonus, AFTER the group norm and before the gate, per the reference:
        //     x = x + ((r (*) k (*) r_k).sum(dim=-1, keepdim=True) * v)
        // A direct current-token route that bypasses the recurrent state: the head's own r-k
        // agreement, scaled per channel by r_k, admits a copy of v straight to the output. Reduced
        // over headDim and broadcast back across it.
        var rHeads = Engine.Reshape(Rall, new[] { bsl, _numHeads, _headDimension });
        // The key here is the replacement key kTilde (RWKV_Tmix_x070 reassigns k before the bonus); the raw key
        // was used before (#3020).
        var kHeads = Engine.Reshape(kTilde, new[] { bsl, _numHeads, _headDimension });
        var vHeads = Engine.Reshape(Vall, new[] { bsl, _numHeads, _headDimension });
        var rk3 = Engine.Reshape(_rk, new[] { 1, _numHeads, _headDimension });
        var rkAgreement = Engine.ReduceSum(
            Engine.TensorMultiply(Engine.TensorMultiply(rHeads, kHeads), rk3),
            new[] { 2 }, keepDims: true);                       // [bsl, numHeads, 1]
        var bonus2d = Engine.Reshape(
            Engine.TensorMultiply(vHeads, rkAgreement),          // broadcasts over headDim
            new[] { bsl, _modelDimension });
        normed2d = Engine.TensorAdd(normed2d, bonus2d);

        // Output gate: g = sigmoid(x_g @ g1) @ g2, applied multiplicatively before the projection.
        // g1 is zero-initialised, so sigmoid(0) = 0.5 and g starts as a constant 0.5 @ g2 rather
        // than at zero â€” the gate is live from step one, unlike the decay/ICL LoRAs.
        var gate2d = Engine.TensorMatMul(
            Engine.Sigmoid(Engine.TensorMatMul(Engine.Reshape(gIn, new[] { bsl, _modelDimension }), _g1)),
            _g2);
        normed2d = Engine.TensorMultiply(normed2d, gate2d);
        // These projections are paper-faithfully initialized to exactly zero, but
        // they are trainable parameters. Keep an explicit graph dependency on the
        // parameter so compilation cannot mistake the initial value for a static
        // sparse inference constant and discard its backward path.
        var trainableOutputWeights = Engine.Reshape(
            _outputWeights, _outputWeights.Shape.ToArray());
        var output = Engine.Reshape(
            Engine.TensorMatMul(normed2d, trainableOutputWeights),
            new[] { batchSize, seqLen, _modelDimension });

        // Recurrent-state persistence. In TRAINING each sequence is independent and the carried state is
        // never read back, so the recurrence is not rerun. In INFERENCE the next call continues from the final
        // WKV state, computed above by WkvRecurrence with the kernel's own recurrence. (The state used to be
        // computed with a different, sigmoid-decay recurrence and was never read back, so a sequence fed in chunks
        // restarted from zero at every call.)
        if (IsTrainingMode)
        {
            // Training sequences are independent â€” clear ALL carried state,
            // including the token-shift caches. Leaving _prevToken /
            // _prevChannelToken live would mix the first inference token with
            // the last training token if the block is reused for streaming
            // without an explicit ResetState().
            _recurrentState = null;
            _prevToken = null;
            _prevChannelToken = null;
        }
        else
        {
            _recurrentState = finalWkvState;
            _prevToken = seqLen > 0 ? x.GetSliceAlongDimension(seqLen - 1, 1) : xPrev;
        }

        // Cache for backward
        _cachedWkvOut = allWkv;
        _cachedR = allR;
        _cachedK = allK;
        _cachedV = allV;
        _cachedTimeMixNormed1 = x;
        _cachedWkvGated = allWkvGated;

        // Previous tokens reconstructed from _cachedTimeMixNormed1 during backward:
        // prevToken[t=0] = zeros, prevToken[t>0] = x[t-1]

        return output;
    }

    /// <summary>
    /// The WKV-7 recurrence the fused <c>Rwkv7SequenceForward</c> kernel applies, run from <paramref name="seed"/>
    /// (zeros, or the state a previous inference call ended in), for streaming inference. Per head, with the state
    /// <c>S</c> as [value, key]:
    /// <c>S_t = S_{t-1} (diag(w_t) - kappaHat_t^T (a_t * kappaHat_t)) + v_t^T kTilde_t</c>, <c>o_t = S_t r_t</c>,
    /// where <c>w_t = exp(-e^(-1/2) sigmoid(decayLogit_t))</c> and kappaHat is kappa L2-normalized per head.
    /// Off the tape: the streaming state carries no gradient.
    /// </summary>
    /// <returns>The readout o [batch, seqLen, modelDim] when <paramref name="computeOutputs"/>, otherwise the seed.</returns>
    private Tensor<T> WkvRecurrence(
        Tensor<T> seed, Tensor<T> r, Tensor<T> kappa, Tensor<T> kTilde, Tensor<T> v, Tensor<T> decayLogit,
        Tensor<T> iclRate, int batchSize, int seqLen, bool computeOutputs, out Tensor<T> finalState)
    {
        int hd = _headDimension, bh = batchSize * _numHeads;
        int[] stateShape = [batchSize, _numHeads, hd, hd];
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            // Whole-sequence element-wise parts first: the decay, and kappa normalized per head (eps as the kernel).
            var decay = Engine.TensorExp(Engine.TensorMultiplyScalar(
                Engine.Sigmoid(decayLogit), NumOps.FromDouble(-Math.Exp(-0.5))));
            var kappaHeads = Engine.Reshape(kappa, new[] { batchSize, seqLen, _numHeads, hd });
            var norm = Engine.TensorSqrt(Engine.TensorAddScalar(
                Engine.ReduceSum(Engine.TensorSquare(kappaHeads), new[] { 3 }, keepDims: true), NumOps.FromDouble(1e-12)));
            // The epsilon rounds to zero in Half, so an all-zero kappa head has a zero norm: its reciprocal is taken as
            // zero (kappa_hat = 0) rather than infinity, whose product with kappa would store a NaN streaming state.
            var inverseNorm = Engine.TensorWhere(Engine.TensorGreaterThan(norm, NumOps.Zero),
                Engine.TensorReciprocal(norm), new Tensor<T>((int[])norm._shape.Clone()));
            var kappaHat = Engine.Reshape(Engine.TensorMultiply(kappaHeads, inverseNorm), new[] { batchSize, seqLen, _modelDimension });
            var removal = Engine.TensorNegate(Engine.TensorMultiply(kappaHat, iclRate));

            Tensor<T> Step(Tensor<T> source, int t, int rows, int cols)
                => Engine.Reshape(Engine.TensorSliceAxis(source, axis: 1, index: t), new[] { bh, rows, cols });

            var s = Engine.Reshape(seed, new[] { bh, hd, hd }).Clone();
            var outputs = computeOutputs ? new Tensor<T>[seqLen] : Array.Empty<Tensor<T>>();
            for (int t = 0; t < seqLen; t++)
            {
                // S diag(w): w scales the key columns. S kappaHat^T (a * kappaHat) with the sign folded into removal.
                s = Engine.TensorAdd(
                    Engine.TensorAdd(
                        Engine.TensorMultiply(s, Step(decay, t, 1, hd)),
                        Engine.BatchMatMul(Engine.BatchMatMul(s, Step(kappaHat, t, hd, 1)), Step(removal, t, 1, hd))),
                    Engine.BatchMatMul(Step(v, t, hd, 1), Step(kTilde, t, 1, hd)));
                if (computeOutputs)
                    outputs[t] = Engine.Reshape(Engine.BatchMatMul(s, Step(r, t, hd, 1)), new[] { batchSize, 1, _modelDimension });
            }

            finalState = Engine.Reshape(s, stateShape);
            return computeOutputs ? Engine.TensorConcatenate(outputs, 1) : seed;
        }
    }

    /// <summary>
    /// Channel mixing forward: RWKV-7's squared-ReLU FFN, <c>W_v relu(W_k x_k)^2</c>, with no receptance gate.
    /// </summary>
    private Tensor<T> ChannelMixingForward(Tensor<T> x, int batchSize, int seqLen)
    {
        // ---- #1464: channel mixing is purely position-wise (token-shift + an FFN, NO recurrence), so the whole
        // sub-layer runs as batched GEMMs over [batch*seqLen, modelDim], with no per-timestep loop.
        //
        // RWKV-7 (RWKV-LM RWKV_CMix_x070): k = x + (shift(x) - x) * x_k; return value(relu(key(k)) ** 2).
        // This used RWKV-6's receptance-gated SiLU FFN, sigmoid(W_r x_r) * W_v SiLU(W_k x_k), instead (#3020).
        // _channelMixK is the lerp weight on the current token, i.e. 1 - x_k.
        int bsl = batchSize * seqLen;
        var ones1D = Tensor<T>.CreateDefault(new[] { _modelDimension }, NumOps.One);
        var mixK3 = Engine.Reshape(_channelMixK, new[] { 1, 1, _modelDimension });
        var invK3 = Engine.Reshape(Engine.TensorSubtract(ones1D, _channelMixK), new[] { 1, 1, _modelDimension });

        // Token-shift over the whole sequence: xShifted[:, t, :] = x[:, t-1, :].
        var xPrev0 = (!IsTrainingMode && _prevChannelToken != null)
            ? Engine.Reshape(_prevChannelToken, new[] { batchSize, 1, _modelDimension })
            : new Tensor<T>(new[] { batchSize, 1, _modelDimension });
        Tensor<T> xShifted = seqLen > 1
            ? Engine.TensorConcatenate(new[] { xPrev0, Engine.TensorNarrow(x, 1, 0, seqLen - 1) }, axis: 1)
            : xPrev0;

        var kIn = Engine.TensorAdd(Engine.TensorMultiply(x, mixK3), Engine.TensorMultiply(xShifted, invK3));

        var kProj = Engine.TensorMatMul(Engine.Reshape(kIn, new[] { bsl, _modelDimension }), _channelKeyWeights); // [bsl, ffnDim]
        var kRelu = Engine.ReLU(kProj);
        var kSquared = Engine.TensorMultiply(kRelu, kRelu);
        // Preserve the trainable dependency for the other zero-initialized RWKV
        // projection for the same reason as the time-mix output projection above.
        var trainableChannelValueWeights = Engine.Reshape(
            _channelValueWeights, _channelValueWeights.Shape.ToArray());
        var y = Engine.TensorMatMul(kSquared, trainableChannelValueWeights); // [bsl, modelDim]

        // Carry the channel token-shift cache only for the inference streaming
        // contract; in training the sequences are independent and a live cache
        // would leak the last training token into a later inference call.
        if (!IsTrainingMode && seqLen > 0)
        {
            _prevChannelToken = x.GetSliceAlongDimension(seqLen - 1, 1);
        }

        return Engine.Reshape(y, new[] { batchSize, seqLen, _modelDimension });
    }

    /// <summary>
    /// Applies group normalization across heads. Each head's dimensions are normalized independently.
    /// </summary>
    private Tensor<T> ApplyGroupNorm(Tensor<T> input, int batchSize)
    {
        // Group normalization per head: each head's _headDimension contiguous
        // channels share a (mean, variance), with independent gamma/beta per
        // channel. That's exactly Engine.GroupNorm with numGroups=numHeads over
        // a [batchSize, modelDimension, 1, 1] 4D reshape. The previous manual
        // loop did 4 Ã— batchSize Ã— numHeads Ã— headDimension scalar NumOps calls
        // (mean + variance + normalize + scale/bias passes); this is one fused
        // call.
        int modelDim = _numHeads * _headDimension;
        var input4D = Engine.Reshape(input, new[] { batchSize, modelDim, 1, 1 });
        // eps = 64e-5, per the reference (nn.GroupNorm(H, C, eps=64e-5)) â€” NOT the 1e-6 that was here.
        // The WKV readout can leave a head with near-zero variance, and 1/sqrt(var + 1e-6) then
        // amplifies that head enormously; 64e-5 is ~640x larger and deliberately damps it. This is a
        // stability choice in the architecture, not a rounding detail.
        var output4D = Engine.GroupNorm(input4D, _numHeads, _groupNormGamma, _groupNormBeta, 64e-5, out _, out _);
        return Engine.Reshape(output4D, input._shape);
    }

    /// <summary>
    /// Applies layer normalization.
    /// </summary>
    private Tensor<T> ApplyLayerNorm(Tensor<T> input, Tensor<T> gamma, Tensor<T> beta,
        int batchSize, int seqLen)
    {
        var shaped = Engine.Reshape(input, new[] { batchSize, seqLen, _modelDimension });
        return Engine.LayerNorm(shaped, gamma, beta, 1e-6, out _, out _);
    }



    private void InitializeGradients()
    {
        _timeMixRGrad = new Tensor<T>([_modelDimension]);
        _timeMixKGrad = new Tensor<T>([_modelDimension]);
        _timeMixVGrad = new Tensor<T>([_modelDimension]);
        _timeMixAGrad = new Tensor<T>([_modelDimension]);
        _timeMixBGrad = new Tensor<T>([_modelDimension]);
        _receptanceWeightsGrad = new Tensor<T>([_modelDimension, _modelDimension]);
        _keyWeightsGrad = new Tensor<T>([_modelDimension, _modelDimension]);
        _valueWeightsGrad = new Tensor<T>([_modelDimension, _modelDimension]);
        _outputWeightsGrad = new Tensor<T>([_modelDimension, _modelDimension]);
        _w1Grad = new Tensor<T>([_modelDimension, _loraRank]);
        _w2Grad = new Tensor<T>([_loraRank, _modelDimension]);
        _aBiasGrad = new Tensor<T>([_modelDimension]);
        _a1Grad = new Tensor<T>([_modelDimension, _loraRank]);
        _a2Grad = new Tensor<T>([_loraRank, _modelDimension]);
        _bBiasGrad = new Tensor<T>([_modelDimension]);
        _v0Grad = new Tensor<T>([_modelDimension]);
        _v1Grad = new Tensor<T>([_modelDimension, _mvLoraRank]);
        _v2Grad = new Tensor<T>([_mvLoraRank, _modelDimension]);
        _rkGrad = new Tensor<T>([_numHeads, _headDimension]);
        _timeMixGGrad = new Tensor<T>([_modelDimension]);
        _g1Grad = new Tensor<T>([_modelDimension, _gateLoraRank]);
        _g2Grad = new Tensor<T>([_gateLoraRank, _modelDimension]);
        _kkGrad = new Tensor<T>([_modelDimension]);
        _kaGrad = new Tensor<T>([_modelDimension]);
        _groupNormGammaGrad = new Tensor<T>([_modelDimension]);
        _groupNormBetaGrad = new Tensor<T>([_modelDimension]);
        _channelMixKGrad = new Tensor<T>([_modelDimension]);
        _channelKeyWeightsGrad = new Tensor<T>([_modelDimension, _ffnDimension]);
        _channelValueWeightsGrad = new Tensor<T>([_ffnDimension, _modelDimension]);
        _normGamma1Grad = new Tensor<T>([_modelDimension]);
        _normBeta1Grad = new Tensor<T>([_modelDimension]);
        _normGamma2Grad = new Tensor<T>([_modelDimension]);
        _normBeta2Grad = new Tensor<T>([_modelDimension]);
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        if (_timeMixRGrad == null)
            throw new InvalidOperationException("Backward pass must be called before updating parameters.");

        T negLR = NumOps.Negate(learningRate);

        var allParams = GetAllParameterTensors();
        var allGrads = GetAllGradientTensors();

        for (int i = 0; i < allParams.Length; i++)
        {
            var grad = allGrads[i];
            if (grad != null)
            {
                var updated = Engine.TensorAdd(allParams[i],
                    Engine.TensorMultiplyScalar(grad, negLR));
                CopyTensorData(updated, allParams[i]);
            }
        }
    }

    private static void CopyTensorData(Tensor<T> source, Tensor<T> destination)
    {
        AiDotNetEngine.Current.TensorCopy(source, destination);
    }

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        _timeMixRGrad = null;
        _timeMixKGrad = null;
        _timeMixVGrad = null;
        _timeMixAGrad = null;
        _timeMixBGrad = null;
        _receptanceWeightsGrad = null;
        _keyWeightsGrad = null;
        _valueWeightsGrad = null;
        _outputWeightsGrad = null;
        _w1Grad = null;
        _w2Grad = null;
        _aBiasGrad = null;
        _a1Grad = null;
        _a2Grad = null;
        _bBiasGrad = null;
        _v0Grad = null;
        _v1Grad = null;
        _v2Grad = null;
        _rkGrad = null;
        _timeMixGGrad = null;
        _g1Grad = null;
        _g2Grad = null;
        _kkGrad = null;
        _kaGrad = null;
        _groupNormGammaGrad = null;
        _groupNormBetaGrad = null;
        _channelMixKGrad = null;
        _channelKeyWeightsGrad = null;
        _channelValueWeightsGrad = null;
        _normGamma1Grad = null;
        _normBeta1Grad = null;
        _normGamma2Grad = null;
        _normBeta2Grad = null;
    }

    /// <summary>
    /// Gets the recurrent state for autoregressive continuation.
    /// </summary>
    public Tensor<T>? GetRecurrentState() => _recurrentState?.Clone();

    /// <summary>
    /// Sets the recurrent state for autoregressive continuation.
    /// </summary>
    public void SetRecurrentState(Tensor<T>? state)
    {
        _recurrentState = state?.Clone();
    }

    /// <summary>
    /// Gets the previous token for token-shift continuation.
    /// </summary>
    public Tensor<T>? GetPreviousToken() => _prevToken?.Clone();

    /// <summary>
    /// Sets the previous token for token-shift continuation.
    /// </summary>
    public void SetPreviousToken(Tensor<T>? token)
    {
        _prevToken = token?.Clone();
        _prevChannelToken = null;  // Channel prev token resets with time mixing prev token
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _originalInputShape = null;
        _cachedWkvOut = null;
        _recurrentState = null;
        _prevToken = null;
        _prevChannelToken = null;
        ClearAllGradients();
    }

    private void ClearAllGradients()
    {
        _timeMixRGrad = null;
        _timeMixKGrad = null;
        _timeMixVGrad = null;
        _timeMixAGrad = null;
        _timeMixBGrad = null;
        _receptanceWeightsGrad = null;
        _keyWeightsGrad = null;
        _valueWeightsGrad = null;
        _outputWeightsGrad = null;
        _w1Grad = null;
        _w2Grad = null;
        _aBiasGrad = null;
        _a1Grad = null;
        _a2Grad = null;
        _bBiasGrad = null;
        _v0Grad = null;
        _v1Grad = null;
        _v2Grad = null;
        _rkGrad = null;
        _timeMixGGrad = null;
        _g1Grad = null;
        _g2Grad = null;
        _kkGrad = null;
        _kaGrad = null;
        _groupNormGammaGrad = null;
        _groupNormBetaGrad = null;
        _channelMixKGrad = null;
        _channelKeyWeightsGrad = null;
        _channelValueWeightsGrad = null;
        _normGamma1Grad = null;
        _normBeta1Grad = null;
        _normGamma2Grad = null;
        _normBeta2Grad = null;
    }

    /// <summary>All trainable tensors, for gradient diagnostics in tests.</summary>
    internal Tensor<T>[] ParameterTensorsForDiagnostics => GetAllParameterTensors();

    /// <summary>Names positionally matching <see cref="ParameterTensorsForDiagnostics"/>.</summary>
    internal static string[] ParameterNamesForDiagnostics =>
    [
        "timeMixR", "timeMixK", "timeMixV", "timeMixA", "timeMixB",
        "receptanceWeights", "keyWeights", "valueWeights", "outputWeights",
        "w1", "w2", "aBias", "a1", "a2", "bBias", "kk", "ka", "rk", "timeMixG", "g1", "g2", "v0", "v1", "v2",
        "groupNormGamma", "groupNormBeta",
        "channelMixK",
        "channelKeyWeights", "channelValueWeights",
        "normGamma1", "normBeta1", "normGamma2", "normBeta2"
    ];

    private Tensor<T>[] GetAllParameterTensors() =>
    [
        _timeMixR, _timeMixK, _timeMixV, _timeMixA, _timeMixB,
        _receptanceWeights, _keyWeights, _valueWeights, _outputWeights,
        _w1, _w2, _aBias, _a1, _a2, _bBias, _kk, _ka, _rk, _timeMixG, _g1, _g2, _v0, _v1, _v2,
        _groupNormGamma, _groupNormBeta,
        _channelMixK,
        _channelKeyWeights, _channelValueWeights,
        _normGamma1, _normBeta1, _normGamma2, _normBeta2
    ];

    private Tensor<T>?[] GetAllGradientTensors() =>
    [
        _timeMixRGrad, _timeMixKGrad, _timeMixVGrad, _timeMixAGrad, _timeMixBGrad,
        _receptanceWeightsGrad, _keyWeightsGrad, _valueWeightsGrad, _outputWeightsGrad,
        _w1Grad, _w2Grad, _aBiasGrad, _a1Grad, _a2Grad, _bBiasGrad, _kkGrad, _kaGrad, _rkGrad, _timeMixGGrad, _g1Grad, _g2Grad, _v0Grad, _v1Grad, _v2Grad,
        _groupNormGammaGrad, _groupNormBetaGrad,
        _channelMixKGrad,
        _channelKeyWeightsGrad, _channelValueWeightsGrad,
        _normGamma1Grad, _normBeta1Grad, _normGamma2Grad, _normBeta2Grad
    ];

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["ModelDimension"] = _modelDimension.ToString();
        metadata["NumHeads"] = _numHeads.ToString();
        metadata["HeadDimension"] = _headDimension.ToString();
        metadata["FFNDimension"] = _ffnDimension.ToString();
        metadata["Architecture"] = "RWKV-7";
        return metadata;
    }
}

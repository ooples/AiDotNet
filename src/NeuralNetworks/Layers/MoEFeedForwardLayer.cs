using System;
using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Sparse mixture-of-experts feed-forward sublayer (Mixtral / sparse-MoE): a linear router selects the
/// top-<c>k</c> of <c>E</c> gated-SwiGLU experts per token and mixes their outputs by the renormalized
/// router weights — <c>y = Σ_{e∈topk(x)} softmax(router(x))_e · down_e(act(gate_e(x)) · up_e(x))</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Inference-oriented (loaded from a pretrained checkpoint, not trained here): the routing is a
/// non-differentiable top-k selection, so <see cref="SupportsTraining"/> is <c>false</c> and the forward
/// pass gathers each expert's routed tokens, runs that expert's SwiGLU FFN, and scatters the weighted
/// result back. Weights are the router plus, per expert, gate/up/down projections (all bias-free).
/// </para>
/// </remarks>
[LayerCategory(LayerCategory.FeedForward)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = false, HasTrainingMode = false, TestInputShape = "1, 4, 8", TestConstructorArgs = "8, 16, 2, 1")]
// Sparse routing changes WHICH weights a token sees, never how many numbers come back. The last line of
// ForwardTraced is `Engine.Reshape(output, input._shape)` - the caller's exact shape, at any rank - and
// the accumulator it reshapes is [n, _hidden], so the trailing width is preserved too (the input's own
// width must already be _hidden for the expert projections to type). _ffnDim, _numExperts and _topK all
// size intermediates and never reach an output axis.
[ElementWiseShape(Note = "Top-k expert routing per token; every token keeps its slot and its width.")]
[AutoParameters]
public partial class MoEFeedForwardLayer<T> : LayerBase<T>, IShapeContract
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    // Every child reads the token, not its predecessor's output. Chained sizing assumed otherwise and
    // built each expert against the ROUTER's numExperts-wide output, so a restore met [2, 16] where
    // the checkpoint held [8, 16] and refused it. The experts are siblings, so one declared width
    // covers the whole bank.
    [SubLayerInput("_hidden")]
    private readonly DenseLayer<T> _router;               // hidden -> numExperts (no bias, identity)
    [SubLayerInput("_hidden")]
    private readonly DenseLayer<T>[] _gate;               // per expert: hidden -> ffn (activation)
    [SubLayerInput("_hidden")]
    private readonly DenseLayer<T>[] _up;                 // per expert: hidden -> ffn (identity)
    [SubLayerInput("_ffnDim")]
    private readonly DenseLayer<T>[] _down;               // per expert: ffn -> hidden (identity)
    private readonly int _hidden;
    private readonly int _ffnDim;
    private readonly int _numExperts;
    private readonly int _topK;

    // Optional always-on shared expert (Qwen2-MoE): its SwiGLU output, gated by sigmoid(sharedGate(x)), is
    // added to the routed output for every token. Null when the model has no shared expert (Mixtral).
    [SubLayerInput("_hidden")]
    private readonly DenseLayer<T>? _sharedGate;          // hidden -> sharedFfn (activation)
    [SubLayerInput("_hidden")]
    private readonly DenseLayer<T>? _sharedUp;            // hidden -> sharedFfn (identity)
    [SubLayerInput("_sharedFfnDim")]
    private readonly DenseLayer<T>? _sharedDown;          // sharedFfn -> hidden (identity)
    [SubLayerInput("_hidden")]
    private readonly DenseLayer<T>? _sharedGateLogit;     // hidden -> 1 (sigmoid gate)
    private readonly int _sharedFfnDim;

    /// <inheritdoc />
    public override bool SupportsTraining => false;

    /// <summary>The router (gating) linear projection, hidden -&gt; numExperts (bias-free).</summary>
    public DenseLayer<T> Router => _router;

    /// <summary>The number of experts.</summary>
    public int NumExperts => _numExperts;

    /// <summary>The number of experts activated per token.</summary>
    public int TopK => _topK;

    /// <summary>Whether the kept top-k router probabilities are renormalized to sum to 1 (Mixtral, Qwen2-MoE) or
    /// used as the softmax over all experts gave them (OLMoE, <c>norm_topk_prob = false</c>).</summary>
    public bool NormalizeTopK => _normalizeTopK;

    /// <summary>Construction state: the 'normalizeTopK' the layer was built with.</summary>
    private readonly bool _normalizeTopK;

    /// <summary>The gate projection of expert <paramref name="e"/>.</summary>
    public DenseLayer<T> ExpertGate(int e) => PerExpert(_gate, e);

    /// <summary>The up (value) projection of expert <paramref name="e"/>.</summary>
    public DenseLayer<T> ExpertUp(int e) => PerExpert(_up, e);

    /// <summary>The down projection of expert <paramref name="e"/>.</summary>
    public DenseLayer<T> ExpertDown(int e) => PerExpert(_down, e);

    /// <summary>Whether this layer has an always-on shared expert (Qwen2-MoE).</summary>
    public bool HasSharedExpert => _sharedGate is not null;

    /// <summary>The shared expert's gate projection (null when absent).</summary>
    public DenseLayer<T>? SharedGate => _sharedGate;

    /// <summary>The shared expert's up projection (null when absent).</summary>
    public DenseLayer<T>? SharedUp => _sharedUp;

    /// <summary>The shared expert's down projection (null when absent).</summary>
    public DenseLayer<T>? SharedDown => _sharedDown;

    /// <summary>The shared expert's sigmoid gate (hidden -&gt; 1; null when absent).</summary>
    public DenseLayer<T>? SharedGateLogit => _sharedGateLogit;

    /// <summary>Construction state: the 'hiddenSize' the layer was built with.</summary>
    private readonly int _hiddenSize;

    /// <summary>Construction state: the gate 'activation' the layer was built with (SiLU when none was given). Named
    /// for the parameter so the generated factory persists it; without it a rebuild fell back to SiLU.</summary>
    private readonly IActivationFunction<T> _activation;

    /// <summary>Construction state: the 'packedExperts' the layer was built with.</summary>
    private readonly bool _packedExperts;

    /// <summary>
    /// Whether the routed experts are held as one packed bank (gate and up [E, hidden, ffn], down [E, ffn, hidden])
    /// and run as a single fused op (<see cref="AiDotNet.Tensors.Engines.MixtureOfExperts.SwiGluExperts{T}"/>):
    /// routing, a counting sort of the selected (token, expert) pairs, both projections and the gated combine, with only
    /// the top-k experts of each token computed. False holds one dense layer per projection per expert.
    /// </summary>
    public bool PackedExperts => _packedExperts;

    /// <summary>Packed gate projections [E, hidden, ffn] (packed layers only).</summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights, Shape = "_numExperts, _hidden, _ffnDim", Condition = nameof(PackedExperts))]
    private Tensor<T> _packedGate;

    /// <summary>Packed up projections [E, hidden, ffn] (packed layers only).</summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights, Shape = "_numExperts, _hidden, _ffnDim", Condition = nameof(PackedExperts))]
    private Tensor<T> _packedUp;

    /// <summary>Packed down projections [E, ffn, hidden] (packed layers only).</summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights, Shape = "_numExperts, _ffnDim, _hidden", Condition = nameof(PackedExperts))]
    private Tensor<T> _packedDown;

    private bool _packedAllocated;

    // Experts of a bank allocated by SetPackedExpertWeights that no write has reached yet, or null when every expert
    // holds its values. Such a bank is allocated without the random fill a loader would overwrite; any expert still
    // unwritten gets that init (FillUnwrittenPackedExperts) before the bank is otherwise used.
    private bool[]? _packedUnwritten;

    /// <summary>
    /// While set, a packed layer's forward computes the router but leaves the expert bank unallocated and adds no routed
    /// output. A loader sets it for the shape-discovery forward it runs before loading, so that forward neither
    /// allocates every block's bank at full precision nor uploads it to a device; <see cref="Materialize"/> clears it.
    /// </summary>
    internal bool DeferPackedExperts { get; set; }

    /// <summary>Values of the packed bank given a random initial value so far (diagnostics, tests).</summary>
    internal long PackedRandomFillValues { get; private set; }

    /// <summary>Creates a sparse MoE feed-forward layer.</summary>
    /// <param name="hiddenSize">Model (residual stream) dimension.</param>
    /// <param name="ffnDim">Each expert's inner (intermediate) dimension.</param>
    /// <param name="numExperts">Total expert count E.</param>
    /// <param name="topK">Experts activated per token k (1 ≤ k ≤ E).</param>
    /// <param name="activation">Gate activation (SiLU for Mixtral).</param>
    /// <param name="sharedFfnDim">If &gt; 0, adds an always-on shared expert of this inner dimension
    /// (Qwen2-MoE); its gated output, weighted by <c>sigmoid(sharedGate(x))</c>, is added for every token.</param>
    public MoEFeedForwardLayer(int hiddenSize, int ffnDim, int numExperts, int topK, IActivationFunction<T>? activation,
        int sharedFfnDim)
        : this(hiddenSize, ffnDim, numExperts, topK, activation, sharedFfnDim, normalizeTopK: true)
    {
    }

    /// <summary>Creates a sparse MoE feed-forward layer, choosing whether the kept top-k router probabilities are
    /// renormalized.</summary>
    /// <param name="hiddenSize">Model (residual stream) dimension.</param>
    /// <param name="ffnDim">Each expert's inner (intermediate) dimension.</param>
    /// <param name="numExperts">Total expert count E.</param>
    /// <param name="topK">Experts activated per token k (1 ≤ k ≤ E).</param>
    /// <param name="activation">Gate activation (SiLU when null).</param>
    /// <param name="sharedFfnDim">Inner dimension of an always-on shared expert; 0 for none.</param>
    /// <param name="normalizeTopK">Renormalize the kept top-k probabilities to sum to 1 (Mixtral). False keeps the
    /// softmax-over-all-experts probabilities of the chosen experts (OLMoE and Qwen2-MoE, <c>norm_topk_prob = false</c>).</param>
    public MoEFeedForwardLayer(int hiddenSize, int ffnDim, int numExperts, int topK, IActivationFunction<T>? activation,
        int sharedFfnDim, bool normalizeTopK)
        : this(hiddenSize, ffnDim, numExperts, topK, activation, sharedFfnDim, normalizeTopK, packedExperts: false)
    {
    }

    /// <summary>Creates a sparse MoE feed-forward layer, choosing the top-k normalization and the expert storage.</summary>
    /// <param name="hiddenSize">Model (residual stream) dimension.</param>
    /// <param name="ffnDim">Each expert's inner (intermediate) dimension.</param>
    /// <param name="numExperts">Total expert count E.</param>
    /// <param name="topK">Experts activated per token k (1 ≤ k ≤ min(E, 16) when packed).</param>
    /// <param name="activation">Gate activation (SiLU when null; packed experts require SiLU).</param>
    /// <param name="sharedFfnDim">Inner dimension of an always-on shared expert; 0 for none.</param>
    /// <param name="normalizeTopK">Renormalize the kept top-k probabilities to sum to 1 (Mixtral); false keeps the
    /// softmax-over-all-experts probabilities of the chosen experts (norm_topk_prob = false).</param>
    /// <param name="packedExperts">Hold the routed experts as one packed bank run by the fused SwiGLU expert op (see
    /// <see cref="PackedExperts"/>), so only each token's top-k experts are computed on every engine. Its weights are
    /// written with <see cref="SetPackedExpertWeights"/>; <see cref="ExpertGate"/>, <see cref="ExpertUp"/> and
    /// <see cref="ExpertDown"/> are unavailable.</param>
    public MoEFeedForwardLayer(int hiddenSize, int ffnDim, int numExperts, int topK, IActivationFunction<T>? activation = null,
        int sharedFfnDim = 0, bool normalizeTopK = true, bool packedExperts = false)
        : base(new[] { -1, hiddenSize }, new[] { -1, hiddenSize })
    {
        _hiddenSize = hiddenSize;
        if (hiddenSize <= 0) throw new ArgumentOutOfRangeException(nameof(hiddenSize));
        if (ffnDim <= 0) throw new ArgumentOutOfRangeException(nameof(ffnDim));
        if (numExperts <= 0) throw new ArgumentOutOfRangeException(nameof(numExperts));
        if (topK <= 0 || topK > numExperts) throw new ArgumentOutOfRangeException(nameof(topK));
        if (sharedFfnDim < 0) throw new ArgumentOutOfRangeException(nameof(sharedFfnDim));

        _hidden = hiddenSize;
        _ffnDim = ffnDim;
        _numExperts = numExperts;
        _topK = topK;
        _sharedFfnDim = sharedFfnDim;
        _normalizeTopK = normalizeTopK;
        var act = activation ?? new SiLUActivation<T>();
        _activation = act;

        _packedExperts = packedExperts;
        if (packedExperts && act is not SiLUActivation<T>)
            throw new ArgumentException("Packed experts compute silu(x Wgate) * (x Wup); the gate activation must be SiLU.", nameof(activation));
        if (packedExperts && topK > MaxPackedTopK)
            throw new ArgumentOutOfRangeException(nameof(topK), $"Packed experts route at most {MaxPackedTopK} experts per token.");
        // Zero-length placeholders until the bank is materialized (and for an unpacked layer, permanently: the
        // Condition on these fields keeps them out of its parameters).
        _packedGate = new Tensor<T>(new[] { 0, 0, 0 });
        _packedUp = new Tensor<T>(new[] { 0, 0, 0 });
        _packedDown = new Tensor<T>(new[] { 0, 0, 0 });

        int perExpertLayers = packedExperts ? 0 : numExperts;
        _router = new DenseLayer<T>(numExperts, activationFunction: new IdentityActivation<T>());
        _gate = new DenseLayer<T>[perExpertLayers];
        _up = new DenseLayer<T>[perExpertLayers];
        _down = new DenseLayer<T>[perExpertLayers];
        RegisterSubLayer(_router);
        for (int e = 0; e < perExpertLayers; e++)
        {
            _gate[e] = new DenseLayer<T>(ffnDim, activationFunction: act);
            _up[e] = new DenseLayer<T>(ffnDim, activationFunction: new IdentityActivation<T>());
            _down[e] = new DenseLayer<T>(hiddenSize, activationFunction: new IdentityActivation<T>());
            RegisterSubLayer(_gate[e]);
            RegisterSubLayer(_up[e]);
            RegisterSubLayer(_down[e]);
        }

        if (sharedFfnDim > 0)
        {
            _sharedGate = new DenseLayer<T>(sharedFfnDim, activationFunction: act);
            _sharedUp = new DenseLayer<T>(sharedFfnDim, activationFunction: new IdentityActivation<T>());
            _sharedDown = new DenseLayer<T>(hiddenSize, activationFunction: new IdentityActivation<T>());
            _sharedGateLogit = new DenseLayer<T>(1, activationFunction: new IdentityActivation<T>());
            RegisterSubLayer(_sharedGate);
            RegisterSubLayer(_sharedUp);
            RegisterSubLayer(_sharedDown);
            RegisterSubLayer(_sharedGateLogit);
        }
    }

    /// <summary>
    /// Forces lazy weight allocation for the router and every expert's gate/up/down projections. A warmup
    /// forward only routes tokens to the top-k experts, so the remaining experts would stay unshaped and
    /// could not be weight-loaded; call this once after construction to materialize them all.
    /// </summary>
    public void Materialize() => MaterializeCore(fillPackedBank: true);

    /// <summary>
    /// <see cref="Materialize"/> for a loader about to write every packed expert with
    /// <see cref="SetPackedExpertWeights"/>: the bank is allocated without the random init those writes would overwrite.
    /// An expert the loader leaves unwritten still gets that init before the bank is used.
    /// </summary>
    internal void MaterializeForLoad() => MaterializeCore(fillPackedBank: false);

    private void MaterializeCore(bool fillPackedBank)
    {
        var dummyHidden = new Tensor<T>(new[] { 1, _hidden });
        dummyHidden.Fill(Ops.Zero);
        var dummyFfn = new Tensor<T>(new[] { 1, _ffnDim });
        dummyFfn.Fill(Ops.Zero);

        _router.Forward(dummyHidden);
        for (int e = 0; e < _gate.Length; e++)
        {
            _gate[e].Forward(dummyHidden);
            _up[e].Forward(dummyHidden);
            _down[e].Forward(dummyFfn);
        }
        if (_sharedGate is not null && _sharedUp is not null && _sharedDown is not null && _sharedGateLogit is not null)
        {
            var dummyShared = new Tensor<T>(new[] { 1, _sharedFfnDim });
            dummyShared.Fill(Ops.Zero);
            _sharedGate.Forward(dummyHidden);
            _sharedUp.Forward(dummyHidden);
            _sharedDown.Forward(dummyShared);
            _sharedGateLogit.Forward(dummyHidden);
        }
        if (_packedExperts)
        {
            DeferPackedExperts = false;
            EnsurePackedBank(fillPackedBank);
        }
    }

    /// <summary>The most experts per token the packed expert op routes.</summary>
    public const int MaxPackedTopK = 16;

    // Rows per fused expert call: its per-call intermediates hold k rows of max(2 * ffn, hidden) values per token, so a
    // long batch runs in chunks of about 2^27 such values (512 MiB in float) instead of one allocation of the whole batch.
    private const long PackedChunkValues = 1L << 27;

    private DenseLayer<T> PerExpert(DenseLayer<T>[] projections, int e)
    {
        if (_packedExperts)
            throw new InvalidOperationException(
                "This layer holds its experts as a packed bank; write them with SetPackedExpertWeights.");
        return projections[e];
    }

    /// <inheritdoc/>
    protected override void EnsureInitialized()
    {
        base.EnsureInitialized();
        if (_packedExperts && !DeferPackedExperts) EnsurePackedBank();
    }

    private void EnsurePackedBank() => EnsurePackedBank(fill: true);

    // fill: false allocates a new bank without its random init, every expert marked unwritten (a loader's first write).
    // fill: true completes the init of any expert still unwritten.
    private void EnsurePackedBank(bool fill)
    {
        if (_packedAllocated)
        {
            if (fill && _packedUnwritten is not null) FillUnwrittenPackedExperts();
            return;
        }
        lock (InitializationLock)
        {
            if (_packedAllocated)
            {
                if (fill && _packedUnwritten is not null) FillUnwrittenPackedExperts();
                return;
            }
            if (!(WeightsAlreadyAllocated(_packedGate, _numExperts, _hidden, _ffnDim)
                  && WeightsAlreadyAllocated(_packedUp, _numExperts, _hidden, _ffnDim)
                  && WeightsAlreadyAllocated(_packedDown, _numExperts, _ffnDim, _hidden)))
            {
                _packedGate = AllocateLazyWeight(new[] { _numExperts, _hidden, _ffnDim });
                _packedUp = AllocateLazyWeight(new[] { _numExperts, _hidden, _ffnDim });
                _packedDown = AllocateLazyWeight(new[] { _numExperts, _ffnDim, _hidden });
                if (fill)
                {
                    FillUniform(_packedGate, _hidden);
                    FillUniform(_packedUp, _hidden);
                    FillUniform(_packedDown, _ffnDim);
                }
                else
                {
                    var unwritten = new bool[_numExperts];
                    for (int e = 0; e < unwritten.Length; e++) unwritten[e] = true;
                    _packedUnwritten = unwritten;
                }
            }
            RegisterTrainableParameter(_packedGate, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_packedUp, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_packedDown, PersistentTensorRole.Weights);
            _packedAllocated = true;
        }
    }

    // U(-1/sqrt(fanIn), 1/sqrt(fanIn)), the dense layers' default scale.
    private void FillUniform(Tensor<T> weight, int fanIn) => FillUniform(weight.AsWritableSpan(), fanIn);

    [AiDotNet.Attributes.ScalarKernel("One-time random initialization of packed experts no loader writes.")]
    private void FillUniform(Span<T> span, int fanIn)
    {
        PackedRandomFillValues += span.Length;
        double bound = 1.0 / Math.Sqrt(fanIn);
        var random = Random;
        for (int i = 0; i < span.Length; i++) span[i] = Ops.FromDouble((random.NextDouble() * 2 - 1) * bound);
    }

    /// <summary>
    /// Writes expert <paramref name="expert"/>'s projections into a packed bank, each row-major as [in, out]: gate and up
    /// [hidden, ffn], down [ffn, hidden].
    /// </summary>
    public void SetPackedExpertWeights(int expert, ReadOnlySpan<T> gate, ReadOnlySpan<T> up, ReadOnlySpan<T> down)
    {
        if (!_packedExperts) throw new InvalidOperationException("This layer holds one dense layer per expert projection.");
        if (expert < 0 || expert >= _numExperts) throw new ArgumentOutOfRangeException(nameof(expert));
        int slice = checked(_hidden * _ffnDim);
        if (gate.Length != slice) throw new ArgumentException($"Expected {slice} gate values, got {gate.Length}.", nameof(gate));
        if (up.Length != slice) throw new ArgumentException($"Expected {slice} up values, got {up.Length}.", nameof(up));
        if (down.Length != slice) throw new ArgumentException($"Expected {slice} down values, got {down.Length}.", nameof(down));
        DeferPackedExperts = false;
        EnsurePackedBank(fill: false);
        int offset = checked(expert * slice);
        gate.CopyTo(_packedGate.AsWritableSpan().Slice(offset, slice));
        up.CopyTo(_packedUp.AsWritableSpan().Slice(offset, slice));
        down.CopyTo(_packedDown.AsWritableSpan().Slice(offset, slice));
        lock (InitializationLock)
        {
            if (_packedUnwritten is { } unwritten)
            {
                unwritten[expert] = false;
                if (Array.IndexOf(unwritten, true) < 0) _packedUnwritten = null;
            }
        }
    }

    // Gives every expert no write has reached the dense layers' default init, in expert order (gate, up, down each).
    private void FillUnwrittenPackedExperts()
    {
        lock (InitializationLock)
        {
            if (_packedUnwritten is not { } unwritten) return;
            int slice = checked(_hidden * _ffnDim);
            for (int e = 0; e < unwritten.Length; e++)
            {
                if (!unwritten[e]) continue;
                int offset = checked(e * slice);
                FillUniform(_packedGate.AsWritableSpan().Slice(offset, slice), _hidden);
                FillUniform(_packedUp.AsWritableSpan().Slice(offset, slice), _hidden);
                FillUniform(_packedDown.AsWritableSpan().Slice(offset, slice), _ffnDim);
            }
            _packedUnwritten = null;
        }
    }

    // The packed bank through the fused op. Its gates are the selected probabilities over their sum (Mixtral); without
    // top-k normalization (norm_topk_prob = false) each token's output is scaled back by that sum, giving the probabilities themselves.
    private Tensor<T> PackedRoutedOutput(Tensor<T> flat, Tensor<T> routerOut, int n)
    {
        if (DeferPackedExperts)
        {
            var none = new Tensor<T>(new[] { n, _hidden });
            none.Fill(Ops.Zero);
            return none;
        }
        EnsurePackedBank();
        var probs = Engine.Softmax(routerOut, 1); // [n, E]
        long perToken = (long)_topK * Math.Max(2L * _ffnDim, _hidden);
        int chunk = (int)Math.Max(1, Math.Min(n, PackedChunkValues / perToken));
        var parts = new Tensor<T>[(n + chunk - 1) / chunk];
        for (int c = 0, start = 0; start < n; c++, start += chunk)
        {
            int rows = Math.Min(chunk, n - start);
            var x = parts.Length == 1 ? flat : Engine.TensorNarrow(flat, 0, start, rows);
            var p = parts.Length == 1 ? probs : Engine.TensorNarrow(probs, 0, start, rows);
            var y = AiDotNet.Tensors.Engines.MixtureOfExperts.SwiGluExperts(Engine, x, p, null,
                _packedGate, _packedUp, _packedDown, _topK, 1, out _);
            if (!_normalizeTopK)
            {
                var top = Engine.TensorTopK(p, _topK, 1, out Tensor<int> _);              // [rows, k]
                y = Engine.TensorMultiply(y, Engine.ReduceSum(top, new[] { 1 }, keepDims: true));
            }
            parts[c] = y;
        }
        return parts.Length == 1 ? parts[0] : Engine.TensorConcatenate(parts, 0);
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int rank = input.Shape.Length;
        int featureDim = input.Shape[rank - 1];
        int n = 1;
        for (int i = 0; i < rank - 1; i++) n *= input.Shape[i];

        var flat = Engine.Reshape(input, new[] { n, featureDim });

        // Router logits -> per-token renormalized top-k expert weights.
        var routerOut = _router.Forward(flat); // [n, E]
        var output = _packedExperts ? PackedRoutedOutput(flat, routerOut, n) : PerExpertRoutedOutput(flat, routerOut, n);

        // Always-on shared expert (Qwen2-MoE): output += sigmoid(sharedGate(x)) * sharedSwiGLU(x) for all tokens.
        if (_sharedGate is not null && _sharedUp is not null && _sharedDown is not null && _sharedGateLogit is not null)
        {
            var sg = _sharedGate.Forward(flat);
            var su = _sharedUp.Forward(flat);
            var sh = _sharedDown.Forward(Engine.TensorMultiply(sg, su)); // [n, hidden]
            var gateLogit = _sharedGateLogit.Forward(flat);             // [n, 1]
            using (new NoGradScope<T>())
            {
                output = Engine.TensorAdd(output, Engine.TensorMultiply(Engine.Sigmoid(gateLogit), sh));
            }
        }

        return Engine.Reshape(output, input._shape);
    }

    // One dense layer per projection per expert: on a device engine (or under graph capture) every expert runs on every
    // token, masked to its routed rows (static shapes); otherwise each expert gathers its routed rows (a host read of the
    // routing per expert).
    private Tensor<T> PerExpertRoutedOutput(Tensor<T> flat, Tensor<T> routerOut, int n)
    {
            var weightPerExpert = ComputeRouting(routerOut, n);

            Tensor<T> output = new Tensor<T>(new[] { n, _hidden });
            output.Fill(Ops.Zero);

            bool useDevicePredicated =
                AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
                || AiDotNet.NeuralNetworks.GraphCaptureCompatibility.IsActive
                || (AiDotNet.Configuration.CompilationRuntimeSettings.DevicePredicatedDynamicRoutingEnabled
                    && Engine.Unwrap() is AiDotNet.Tensors.Engines.DirectGpuTensorEngine);

            if (useDevicePredicated)
            {
                // Static-shape device-predicated expert mixing: zero TensorNonzero / host shape syncs so the entire
                // sparse Top-K MoE block traces into compiled plans and static-shape CUDA Graphs seamlessly.
                T zero = Ops.Zero;
                for (int e = 0; e < _numExperts; e++)
                {
                    var g = _gate[e].Forward(flat);
                    var u = _up[e].Forward(flat);
                    var prod = Engine.TensorMultiply(g, u);
                    var d = _down[e].Forward(prod);
                    using (new NoGradScope<T>())
                    {
                        var weightCol = Engine.TensorNarrow(weightPerExpert, 1, e, 1); // [n, 1]
                        // Select zero for tokens not routed to expert e before weighting: a zero routing weight does not
                        // neutralize a non-finite expert output (0 * Inf = NaN), and the sparse host path never evaluates
                        // an unselected expert at all. Selected outputs pass through unchanged.
                        var selected = Engine.TensorBroadcastTo(Engine.TensorGreaterThan(weightCol, zero), d._shape);
                        var routed = Engine.TensorWhere(selected, d, Engine.TensorZerosLike(d));
                        output = Engine.TensorAdd(output, Engine.TensorMultiply(routed, weightCol));
                    }
                }
            }
            else
            {
                T zero = Ops.Zero;
                for (int e = 0; e < _numExperts; e++)
                {
                    // Gather the tokens routed to expert e (with their weights), in token order.
                    Tensor<T> column;
                    Tensor<int> rows;
                    using (new NoGradScope<T>())
                    {
                        column = Engine.Reshape(Engine.TensorNarrow(weightPerExpert, 1, e, 1), new[] { n });
                        var selected = Engine.TensorNonzero(Engine.TensorGreaterThan(column, zero)); // [m, 1]
                        rows = Engine.Reshape(selected, new[] { selected.Shape[0] });
                    }
                    int m = rows.Shape[0];
                    if (m == 0) continue;

                    var gathered = Engine.TensorIndexSelect(flat, rows, 0); // [m, hidden]

                    var g = _gate[e].Forward(gathered);          // act(gate(x)) : [m, ffn]
                    var u = _up[e].Forward(gathered);            // up(x)        : [m, ffn]
                    var prod = Engine.TensorMultiply(g, u);      // gated hidden : [m, ffn]
                    var d = _down[e].Forward(prod);              // down(...)    : [m, hidden]

                    // Scatter-add the weighted expert output back onto its tokens.
                    using (new NoGradScope<T>())
                    {
                        var weight = Engine.Reshape(Engine.TensorIndexSelect(column, rows, 0), new[] { m, 1 });
                        output = Engine.TensorIndexAdd(output, 0, rows, Engine.TensorMultiply(d, weight));
                    }
                }
            }

        return output;
    }

    // For each token: softmax over experts, keep the top-k, renormalize their weights (Mixtral convention; OLMoE
    // keeps them unnormalized).
    private Tensor<T> ComputeRouting(Tensor<T> routerOut, int n)
    {
        // Routing weights are a fresh constant table, built off the tape.
        using var noGrad = new NoGradScope<T>();
        int experts = _numExperts;
        var probs = Engine.Softmax(routerOut, 1); // [n, E]

        // Select top-k experts by probability, ties broken toward the lower expert index (master's
        // first-max selection). Only token-by-expert storage is used:
        //   t     = the k-th largest probability per token (a value, so independent of TopK's tie order);
        //   above = experts with p > t, all kept;
        //   quota = k - |above| slots left for experts with p == t, filled in ascending index order by
        //           keeping a tied expert when its inclusive running count of ties is <= quota.
        int[] tokenByExpert = new[] { n, experts };
        var topValues = Engine.TensorTopK(probs, _topK, 1, out Tensor<int> _);           // [n, k]
        var kth = Engine.TensorBroadcastTo(
            Engine.TensorNarrow(topValues, 1, _topK - 1, 1), tokenByExpert);              // [n, E]
        var above = Engine.TensorGreaterThan(probs, kth);                                 // [n, E]
        var tied = Engine.TensorEquals(probs, kth);                                       // [n, E]
        var aboveCount = Engine.ReduceSum(above, new[] { 1 }, keepDims: true);            // [n, 1]
        var quotaPlusOne = Engine.TensorBroadcastTo(
            Engine.TensorSubtract(
                Tensor<T>.CreateDefault(new[] { n, 1 }, Ops.FromDouble(_topK + 1)), aboveCount),
            tokenByExpert);                                                               // [n, E]
        var tiedRank = Engine.TensorCumSum(tied, 1);                                      // inclusive
        var tiedKept = Engine.TensorMultiply(tied, Engine.TensorLessThan(tiedRank, quotaPlusOne));
        var chosen = Engine.TensorAdd(above, tiedKept);

        var kept = Engine.TensorMultiply(probs, chosen);
        if (!_normalizeTopK) return kept;
        var topSum = Engine.ReduceSum(kept, new[] { 1 }, keepDims: true);
        return Engine.TensorDivide(kept, topSum); // renormalize
    }

    private IEnumerable<LayerBase<T>> SubLayers()
    {
        yield return _router;
        for (int e = 0; e < _gate.Length; e++) { yield return _gate[e]; yield return _up[e]; yield return _down[e]; }
        if (_sharedGate is not null && _sharedUp is not null && _sharedDown is not null && _sharedGateLogit is not null)
        {
            yield return _sharedGate;
            yield return _sharedUp;
            yield return _sharedDown;
            yield return _sharedGateLogit;
        }
    }

    /// <inheritdoc/>
    public override void ClearGradients()
    {
        base.ClearGradients();
        foreach (var l in SubLayers()) l.ClearGradients();
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        foreach (var l in SubLayers()) l.UpdateParameters(learningRate);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var l in SubLayers()) l.ResetState();
    }
}

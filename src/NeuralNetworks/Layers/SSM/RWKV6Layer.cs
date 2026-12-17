using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers.SSM;

/// <summary>
/// Implements one RWKV-6 "Finch" block: data-dependent token shift and data-dependent decay on top of the RWKV-5
/// multi-head matrix-valued state, followed by channel mixing.
/// </summary>
/// <remarks>
/// <para>
/// Each block is two pre-LayerNorm residual sub-layers, following the reference implementation
/// (BlinkDL RWKV-LM, <c>RWKV_Tmix_x060</c> and <c>RWKV_CMix_x060</c>):
/// <code>
///   Time mixing, with d = x_{t-1} - x (x_{t-1} zero before the first token):
///     ddlerp: [m_w, m_k, m_v, m_r, m_g] = tanh((x + d * mu_x) A) B      // LoRA, rank mixLoraRank per branch
///             x_* = x + d * (mu_* + m_*)
///     r = W_r x_r,  k = W_k x_k,  v = W_v x_v,  g = SiLU(W_g x_g)
///     w_t = exp(-exp(time_decay + tanh(x_w D1) D2))                       // data-dependent decay, LoRA rank decayLoraRank
///     per head:  out_t = r_t (diag(u) k_tᵀ v_t + S_{t-1}),  S_t = diag(w_t) S_{t-1} + k_tᵀ v_t
///     y = W_o (GroupNorm_heads(out) * g)                                 // GroupNorm eps = 64e-5
///
///   Channel mixing:
///     out = sigmoid(W_r (x + d * mu_r)) * W_v (ReLU(W_k (x + d * mu_k))^2)
/// </code>
/// </para>
/// <para>
/// The two additions over <see cref="RWKV5Layer{T}"/> are the ones the paper names: the token-shift interpolation
/// and the decay both depend on the current input through low-rank (LoRA) projections.
/// </para>
/// <para><b>For Beginners:</b> Like Eagle, each head keeps a small matrix summarizing what it has read. Finch also
/// lets every token decide how quickly each row of that matrix fades and how much of the previous token to blend
/// in, instead of using fixed learned amounts.</para>
/// <para>
/// <b>Reference:</b> Peng et al., "Eagle and Finch: RWKV with Matrix-Valued States and Dynamic Recurrence", 2024.
/// https://arxiv.org/abs/2404.05892
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.StateSpaceModel)]
[LayerCategory(LayerCategory.Recurrent)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerTask(LayerTask.TemporalProcessing)]
[LayerProperty(IsTrainable = true, Cost = ComputeCost.High, TestInputShape = "4, 16", TestConstructorArgs = "4, 16, 2")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class RWKV6Layer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank is not (2 or 3) || _modelDimension <= 0) return null;

        var time = new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time));
        var features = new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_modelDimension));

        return inputRank == 2
            ? new[] { time, features }
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                time, features,
            };
    }

    private const double LayerNormEpsilon = 1e-5;

    // GroupNorm eps of the reference, 1e-5 * head_size_divisor^2 with head_size_divisor = 8.
    private const double GroupNormEpsilon = 64e-5;

    private readonly int _modelDimension;
    private readonly int _numHeads;
    private readonly int _headDimension;
    private readonly int _ffnDimension;
    private readonly int _sequenceLength;
    private readonly int _mixLoraRank;
    private readonly int _decayLoraRank;

    // The declaration order below is the parameter-vector order.

    // ---- Time mixing ----
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _normGamma1;
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _normBeta1;

    // time_maa_x / w / k / v / r / g: static parts of the token-shift interpolation, [modelDim] each.
    [TrainableParameter(Role = PersistentTensorRole.ScaleParameters)]
    private Tensor<T> _maaX;
    [TrainableParameter(Role = PersistentTensorRole.ScaleParameters)]
    private Tensor<T> _maaW;
    [TrainableParameter(Role = PersistentTensorRole.ScaleParameters)]
    private Tensor<T> _maaK;
    [TrainableParameter(Role = PersistentTensorRole.ScaleParameters)]
    private Tensor<T> _maaV;
    [TrainableParameter(Role = PersistentTensorRole.ScaleParameters)]
    private Tensor<T> _maaR;
    [TrainableParameter(Role = PersistentTensorRole.ScaleParameters)]
    private Tensor<T> _maaG;

    // time_maa_w1 [modelDim, 5 * mixLoraRank] and time_maa_w2 [5 * mixLoraRank, modelDim] (the reference's
    // [5, mixLoraRank, modelDim] in row-major order). Branch order: w, k, v, r, g.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _maaLoraA;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _maaLoraB;

    // time_decay [modelDim] plus the decay LoRA time_decay_w1 [modelDim, decayLoraRank], time_decay_w2 [decayLoraRank, modelDim].
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _timeDecay;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _decayLoraA;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _decayLoraB;

    // time_faaaa: the current-token bonus u, [numHeads * headDim].
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _timeFirst;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _receptanceWeights;  // [modelDim, modelDim]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _keyWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _valueWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _gateWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _outputWeights;

    // ln_x: the per-head GroupNorm affine.
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _groupNormGamma;
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _groupNormBeta;

    // ---- Channel mixing ----
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _normGamma2;
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _normBeta2;

    [TrainableParameter(Role = PersistentTensorRole.ScaleParameters)]
    private Tensor<T> _channelMixK;
    [TrainableParameter(Role = PersistentTensorRole.ScaleParameters)]
    private Tensor<T> _channelMixR;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _channelKeyWeights;        // [modelDim, ffnDim]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _channelValueWeights;      // [ffnDim, modelDim]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _channelReceptanceWeights; // [modelDim, modelDim]

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    protected override bool ParametersAreConstructionSized => true;

    /// <summary>Gets the model dimension.</summary>
    public int ModelDimension => _modelDimension;

    /// <summary>Gets the number of heads.</summary>
    public int NumHeads => _numHeads;

    /// <summary>Gets the head size.</summary>
    public int HeadDimension => _headDimension;

    /// <summary>Gets the rank of each of the five token-shift LoRA branches.</summary>
    public int MixLoraRank => _mixLoraRank;

    /// <summary>Gets the rank of the decay LoRA.</summary>
    public int DecayLoraRank => _decayLoraRank;

    /// <summary>
    /// Creates an RWKV-6 block.
    /// </summary>
    /// <param name="sequenceLength">Maximum sequence length. Used for validation only; no weight depends on it.</param>
    /// <param name="modelDimension">Model dimension (d_model). Default: 256.</param>
    /// <param name="numHeads">
    /// Number of heads. Default: 8. Must divide <paramref name="modelDimension"/>.
    /// <para><b>For Beginners:</b> Each head keeps its own headDim x headDim state matrix. The reference
    /// models use a head size of 64.</para>
    /// </param>
    /// <param name="mixLoraRank">Rank of each data-dependent token-shift LoRA branch. Default: 32 (the reference D_MIX_LORA).</param>
    /// <param name="decayLoraRank">Rank of the data-dependent decay LoRA. Default: 64 (the reference D_DECAY_LORA).</param>
    /// <param name="activationFunction">Optional activation applied to the block output.</param>
    /// <param name="initializationStrategy">Optional initialization strategy.</param>
    public RWKV6Layer(
        [LayerState] int sequenceLength,
        [LayerState] int modelDimension = 256,
        [LayerState] int numHeads = 8,
        [LayerState] int mixLoraRank = 32,
        [LayerState] int decayLoraRank = 64,
        IActivationFunction<T>? activationFunction = null,
        IInitializationStrategy<T>? initializationStrategy = null)
        : base(
            // Sequence is a free axis (see RWKVLayer): only the width is structural.
            [-1, modelDimension],
            [-1, modelDimension],
            activationFunction ?? new IdentityActivation<T>())
    {
        if (sequenceLength <= 0)
            throw new ArgumentException($"Sequence length ({sequenceLength}) must be positive.", nameof(sequenceLength));
        if (modelDimension <= 0)
            throw new ArgumentException($"Model dimension ({modelDimension}) must be positive.", nameof(modelDimension));
        if (numHeads <= 0)
            throw new ArgumentException($"Number of heads ({numHeads}) must be positive.", nameof(numHeads));
        if (modelDimension % numHeads != 0)
            throw new ArgumentException($"Model dimension ({modelDimension}) must be divisible by numHeads ({numHeads}).", nameof(numHeads));
        if (mixLoraRank <= 0)
            throw new ArgumentException($"Mix LoRA rank ({mixLoraRank}) must be positive.", nameof(mixLoraRank));
        if (decayLoraRank <= 0)
            throw new ArgumentException($"Decay LoRA rank ({decayLoraRank}) must be positive.", nameof(decayLoraRank));

        InitializationStrategy = initializationStrategy ?? InitializationStrategies<T>.Eager;
        _sequenceLength = sequenceLength;
        _modelDimension = modelDimension;
        _numHeads = numHeads;
        _headDimension = modelDimension / numHeads;
        _mixLoraRank = mixLoraRank;
        _decayLoraRank = decayLoraRank;
        // Eagle and Finch use a 3.5x channel-mix width (Peng et al. 2024, Section 4).
        _ffnDimension = (int)(modelDimension * 3.5);

        _normGamma1 = new Tensor<T>([modelDimension]);
        _normBeta1 = new Tensor<T>([modelDimension]);
        _maaX = new Tensor<T>([modelDimension]);
        _maaW = new Tensor<T>([modelDimension]);
        _maaK = new Tensor<T>([modelDimension]);
        _maaV = new Tensor<T>([modelDimension]);
        _maaR = new Tensor<T>([modelDimension]);
        _maaG = new Tensor<T>([modelDimension]);
        _maaLoraA = new Tensor<T>([modelDimension, 5 * mixLoraRank]);
        _maaLoraB = new Tensor<T>([5 * mixLoraRank, modelDimension]);
        _timeDecay = new Tensor<T>([modelDimension]);
        _decayLoraA = new Tensor<T>([modelDimension, decayLoraRank]);
        _decayLoraB = new Tensor<T>([decayLoraRank, modelDimension]);
        _timeFirst = new Tensor<T>([modelDimension]);
        _receptanceWeights = new Tensor<T>([modelDimension, modelDimension]);
        _keyWeights = new Tensor<T>([modelDimension, modelDimension]);
        _valueWeights = new Tensor<T>([modelDimension, modelDimension]);
        _gateWeights = new Tensor<T>([modelDimension, modelDimension]);
        _outputWeights = new Tensor<T>([modelDimension, modelDimension]);
        _groupNormGamma = new Tensor<T>([modelDimension]);
        _groupNormBeta = new Tensor<T>([modelDimension]);
        _normGamma2 = new Tensor<T>([modelDimension]);
        _normBeta2 = new Tensor<T>([modelDimension]);
        _channelMixK = new Tensor<T>([modelDimension]);
        _channelMixR = new Tensor<T>([modelDimension]);
        _channelKeyWeights = new Tensor<T>([modelDimension, _ffnDimension]);
        _channelValueWeights = new Tensor<T>([_ffnDimension, modelDimension]);
        _channelReceptanceWeights = new Tensor<T>([modelDimension, modelDimension]);

        InitializeParameters(Random);
        NoteConstructorInitialization(ParameterTensors());
    }

    // Every tensor the constructor fills, so a fingerprint mismatch detects any later training, loading or
    // SetParameters write and the seeded redraw never overwrites it.
    private Tensor<T>[] ParameterTensors() => new[]
    {
        _normGamma1, _normBeta1, _maaX, _maaW, _maaK, _maaV, _maaR, _maaG, _maaLoraA, _maaLoraB, _timeDecay, _decayLoraA, _decayLoraB, _timeFirst, _receptanceWeights, _keyWeights, _valueWeights, _gateWeights, _outputWeights, _groupNormGamma, _groupNormBeta, _normGamma2, _normBeta2, _channelMixK, _channelMixR, _channelKeyWeights, _channelValueWeights, _channelReceptanceWeights,
    };

    /// <inheritdoc />
    /// <remarks>
    /// A layer built into an explicit architecture list is constructed before its model assigns the seed; redo the
    /// constructor draw from that seed so equal seeds give equal initial weights (unless the weights were since
    /// trained, loaded or assigned).
    /// </remarks>
    protected override void OnRandomSeedAssigned()
    {
        // Runs from the base constructor too, before these fields exist.
        if (_receptanceWeights is null || _channelReceptanceWeights is null) return;
        // A strategy that loads external weights, or a custom one outside InitializationStrategyBase, does not
        // draw from the seed, so a redraw cannot honour it.
        if (InitializationStrategy is { IsLazy: false } configured
            && (configured.LoadFromExternal || configured is not Initialization.InitializationStrategyBase<T>))
            return;
        var drawn = ParameterTensors();
        if (TryBeginSeededReinitialization(drawn, out var seededStream))
        {
            RestartSeededInitializationSequence();
            InitializeParameters(seededStream);
            CompleteSeededReinitialization(drawn);
        }
    }

    private void InitializeParameters(Random random)
    {
        // The reference initialization (RWKV-LM x060) at ratio_0_to_1 = 0, i.e. its first-layer schedule: the block
        // does not receive a layer index. ddd[i] = i / C.
        //   time_maa_x = time_maa_w = time_maa_k = time_maa_v = 1 - ddd, time_maa_r = time_maa_g = 1 - ddd^0.5
        //   time_maa_w1 = 0, time_maa_w2 ~ U(-0.01, 0.01); time_decay_w1 = 0, time_decay_w2 ~ U(-0.01, 0.01)
        //   time_decay[n] = -6 + 5 (n / (C-1))^0.7, time_faaaa[n] = ((n+1) % 3 - 1) * 0.1
        //   channel time_maa_k = time_maa_r = 1 - ddd
        // The zero first LoRA factors make both data-dependent terms start at exactly tanh(0) = 0.
        var ramps = RwkvInitialization.Create(_modelDimension);
        CopyInto(ramps.OneMinusDdd, _maaX);
        CopyInto(ramps.OneMinusDdd, _maaW);
        CopyInto(ramps.OneMinusDdd, _maaK);
        CopyInto(ramps.OneMinusDdd, _maaV);
        CopyInto(ramps.OneMinusDddSqrt, _maaR);
        CopyInto(ramps.OneMinusDddSqrt, _maaG);
        _maaLoraA.Fill(NumOps.Zero);
        CopyInto(RwkvInitialization.Uniform(_maaLoraB.Shape.ToArray(), 0.01, random), _maaLoraB);
        CopyInto(ramps.DecaySpeed, _timeDecay);
        _decayLoraA.Fill(NumOps.Zero);
        CopyInto(RwkvInitialization.Uniform(_decayLoraB.Shape.ToArray(), 0.01, random), _decayLoraB);
        CopyInto(ramps.Bonus, _timeFirst);
        CopyInto(ramps.OneMinusDdd, _channelMixK);
        CopyInto(ramps.OneMinusDdd, _channelMixR);

        InitializeProjection(_receptanceWeights);
        InitializeProjection(_keyWeights);
        InitializeProjection(_valueWeights);
        InitializeProjection(_gateWeights);
        // The projections that write into the residual stream (time-mix output, channel-mix value) start at zero,
        // as in the reference, so a fresh block is an identity residual.
        _outputWeights.Fill(NumOps.Zero);
        InitializeProjection(_channelKeyWeights);
        InitializeProjection(_channelReceptanceWeights);
        _channelValueWeights.Fill(NumOps.Zero);

        _normGamma1.Fill(NumOps.One);
        _normBeta1.Fill(NumOps.Zero);
        _normGamma2.Fill(NumOps.One);
        _normBeta2.Fill(NumOps.Zero);
        _groupNormGamma.Fill(NumOps.One);
        _groupNormBeta.Fill(NumOps.Zero);
    }

    private void CopyInto(Tensor<double> values, Tensor<T> target) => Engine.TensorCopy(values.Cast<T>(), target);

    private void InitializeProjection(Tensor<T> tensor) => InitializeLayerWeights(tensor, tensor.Shape[0], tensor.Shape[1]);

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int rank = input.Shape.Length;
        int seqLen = input.Shape[rank - 2];
        int modelDim = input.Shape[rank - 1];
        int batchSize = 1;
        for (int d = 0; d < rank - 2; d++)
            batchSize *= input.Shape[d];

        var x = Engine.Reshape(input, new[] { batchSize, seqLen, modelDim });

        var h1 = Engine.LayerNorm(x, _normGamma1, _normBeta1, LayerNormEpsilon, out _, out _);
        var afterTimeMix = Engine.TensorAdd(x, TimeMixing(h1, batchSize, seqLen));
        var h2 = Engine.LayerNorm(afterTimeMix, _normGamma2, _normBeta2, LayerNormEpsilon, out _, out _);
        var output = Engine.TensorAdd(afterTimeMix, ChannelMixing(h2, batchSize, seqLen));

        var result = ApplyActivation(output);
        if (rank == 2)
            return Engine.Reshape(result, new[] { seqLen, _modelDimension });

        var outputShape = new int[rank];
        for (int i = 0; i < rank - 2; i++)
            outputShape[i] = input.Shape[i];
        outputShape[rank - 2] = seqLen;
        outputShape[rank - 1] = _modelDimension;
        return Engine.Reshape(result, outputShape);
    }

    private Tensor<T> TimeMixing(Tensor<T> h, int batchSize, int seqLen)
    {
        int bsl = batchSize * seqLen;
        var shifted = TokenShift(h, batchSize, seqLen);

        var delta = Engine.TensorSubtract(shifted, h);  // x_{t-1} - x_t

        // ddlerp: one shared first LoRA factor for the five branches, then a rank-mixLoraRank second factor each.
        var lora = Engine.Tanh(Engine.TensorMatMul(
            Engine.Reshape(Interpolate(h, delta, _maaX, null), new[] { bsl, _modelDimension }), Trainable(_maaLoraA))); // [bsl, 5R]
        Tensor<T> Branch(int index) => Engine.Reshape(
            Engine.TensorMatMul(
                Engine.TensorNarrow(lora, 1, index * _mixLoraRank, _mixLoraRank),
                Engine.TensorNarrow(_maaLoraB, 0, index * _mixLoraRank, _mixLoraRank)),
            new[] { batchSize, seqLen, _modelDimension });
        var xw = Interpolate(h, delta, _maaW, Branch(0));
        var xk = Interpolate(h, delta, _maaK, Branch(1));
        var xv = Interpolate(h, delta, _maaV, Branch(2));
        var xr = Interpolate(h, delta, _maaR, Branch(3));
        var xg = Interpolate(h, delta, _maaG, Branch(4));

        var r = Project(xr, _receptanceWeights, batchSize, seqLen);
        var k = Project(xk, _keyWeights, batchSize, seqLen);
        var v = Project(xv, _valueWeights, batchSize, seqLen);
        var gPre = Project(xg, _gateWeights, batchSize, seqLen);
        var g = Engine.TensorMultiply(gPre, Engine.Sigmoid(gPre));  // SiLU

        // Data-dependent decay w_t = exp(-exp(time_decay + tanh(x_w D1) D2)).
        var decayLogit = Engine.TensorAdd(
            Project(Engine.Tanh(Project(xw, _decayLoraA, batchSize, seqLen)), _decayLoraB, batchSize, seqLen),
            Engine.Reshape(_timeDecay, new[] { 1, 1, _modelDimension }));
        var decay = Engine.TensorExp(Engine.TensorNegate(Engine.TensorExp(decayLogit)));

        var wkv = RwkvMatrixStateKernel.Run(Engine, r, k, v, decay, _timeFirst, batchSize, seqLen, _numHeads, _headDimension);

        // Per-head GroupNorm (ln_x) over each head's channels, then the SiLU gate and the output projection.
        var normed = Engine.Reshape(
            Engine.GroupNorm(Engine.Reshape(wkv, new[] { bsl, _modelDimension, 1, 1 }),
                _numHeads, _groupNormGamma, _groupNormBeta, GroupNormEpsilon, out _, out _),
            new[] { batchSize, seqLen, _modelDimension });
        return Project(Engine.TensorMultiply(normed, g), _outputWeights, batchSize, seqLen);
    }

    private Tensor<T> ChannelMixing(Tensor<T> h, int batchSize, int seqLen)
    {
        var delta = Engine.TensorSubtract(TokenShift(h, batchSize, seqLen), h);
        var rGate = Engine.Sigmoid(Project(Interpolate(h, delta, _channelMixR, null), _channelReceptanceWeights, batchSize, seqLen));
        var kRelu = Engine.ReLU(Engine.TensorMatMul(
            Engine.Reshape(Interpolate(h, delta, _channelMixK, null), new[] { batchSize * seqLen, _modelDimension }),
            Trainable(_channelKeyWeights)));
        var value = Engine.Reshape(
            Engine.TensorMatMul(Engine.TensorMultiply(kRelu, kRelu), Trainable(_channelValueWeights)),
            new[] { batchSize, seqLen, _modelDimension });
        return Engine.TensorMultiply(rGate, value);
    }

    /// <summary>x_{t-1} for every t, zero before the first token.</summary>
    private Tensor<T> TokenShift(Tensor<T> h, int batchSize, int seqLen)
    {
        var first = new Tensor<T>(new[] { batchSize, 1, _modelDimension });
        return seqLen > 1
            ? Engine.TensorConcatenate(new[] { first, Engine.TensorNarrow(h, 1, 0, seqLen - 1) }, axis: 1)
            : first;
    }

    /// <summary>
    /// RWKV-6 token-shift interpolation x + d * (mu + m), where <paramref name="dynamic"/> is the data-dependent
    /// LoRA term m (null for a static interpolation).
    /// </summary>
    private Tensor<T> Interpolate(Tensor<T> h, Tensor<T> delta, Tensor<T> mix, Tensor<T>? dynamic)
    {
        var mix3 = Engine.Reshape(mix, new[] { 1, 1, _modelDimension });
        var amount = dynamic is null ? Engine.TensorMultiply(delta, mix3) : Engine.TensorMultiply(delta, Engine.TensorAdd(dynamic, mix3));
        return Engine.TensorAdd(h, amount);
    }

    private Tensor<T> Project(Tensor<T> x, Tensor<T> weights, int batchSize, int seqLen) =>
        Engine.Reshape(
            Engine.TensorMatMul(Engine.Reshape(x, new[] { batchSize * seqLen, x.Shape[x.Shape.Length - 1] }), Trainable(weights)),
            new[] { batchSize, seqLen, weights.Shape[1] });

    /// <summary>
    /// Routes a weight through a recorded op. Several weights start at exactly zero (the residual-writing projections
    /// and the first LoRA factors); as in RWKV7Block, the explicit graph dependency keeps compilation from treating
    /// the initial zeros as a constant and dropping their backward path.
    /// </summary>
    private Tensor<T> Trainable(Tensor<T> weights) => Engine.Reshape(weights, weights.Shape.ToArray());

    /// <inheritdoc />
    public override void ResetState()
    {
        // The block keeps no state between calls: every forward starts from a zero WKV state and a zero shift.
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["ModelDimension"] = _modelDimension.ToString();
        metadata["NumHeads"] = _numHeads.ToString();
        metadata["HeadDimension"] = _headDimension.ToString();
        metadata["MixLoraRank"] = _mixLoraRank.ToString();
        metadata["DecayLoraRank"] = _decayLoraRank.ToString();
        return metadata;
    }
}

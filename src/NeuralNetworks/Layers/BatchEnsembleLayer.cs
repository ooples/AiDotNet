using AiDotNet.Attributes;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Implements a BatchEnsemble layer that provides parameter-efficient ensembling.
/// </summary>
/// <remarks>
/// <para>
/// BatchEnsemble creates multiple ensemble members that share base weights but have
/// their own small rank-1 matrices. For a weight matrix W, each member i computes:
/// W_i = W âŠ™ (r_i âŠ— s_i)
/// where r_i and s_i are per-member rank vectors, âŠ™ is element-wise multiplication,
/// and âŠ— is outer product.
/// </para>
/// <para>
/// <b>For Beginners:</b> BatchEnsemble is a clever way to create multiple models
/// (ensemble members) that share most of their weights.
///
/// Traditional ensemble: Train N separate models with NÃ—parameters
/// BatchEnsemble: Train 1 base model + N small vectors = ~1Ã—parameters + small overhead
///
/// How it works:
/// 1. A single shared weight matrix W captures the main learned patterns
/// 2. Each ensemble member has two small vectors (r and s)
/// 3. Member i's effective weights = W Ã— (r_i outer-product s_i)
/// 4. This modulates the shared weights to create diversity
///
/// Benefits:
/// - Ensemble predictions (averaging multiple members) are usually more accurate
/// - Parameter cost is only slightly more than a single model
/// - Can process all members in parallel using batch operations
/// - Easy to implement and train
///
/// Example with 256-dim hidden layer and 4 members:
/// - Shared weights: 256 Ã— 256 = 65,536 parameters
/// - Per-member vectors: 4 Ã— (256 + 256) = 2,048 parameters
/// - Total overhead: ~3% more parameters for 4Ã— ensemble benefit
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
// Rank 2 only: ForwardTraced reads `input.Shape[0]` as the batch and reshapes straight to
// [batchSize, 1, _inputDim], so the feature axis must be the second and last one.
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class BatchEnsembleLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Hand-written because THE BATCH AXIS GROWS, which is unusual enough that a generated
    /// <c>Same(Batch)</c> would be quietly wrong for every caller downstream. <c>ForwardTraced</c> tiles
    /// each sample once per ensemble member -
    /// <c>expandedBatchSize = batchSize * _numMembers</c> - and returns
    /// <c>[expandedBatchSize, _outputDim]</c>, which its own docs restate: "The output has
    /// batchSize x numMembers rows, with consecutive numMembers rows belonging to the same input sample."
    /// </para>
    /// <para>
    /// <c>Scaled</c> rather than <c>Window</c> because this is an exact multiplication with no boundary
    /// case - every sample is tiled the same number of times - and the feature axis is
    /// <c>Fixed(_outputDim)</c>, the width of the shared weight matrix the constructor allocates as
    /// <c>[inputDim, outputDim]</c>.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 2 || _numMembers <= 0 || _outputDim <= 0) return null;

        return new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Scaled(TensorAxis.Batch, _numMembers, 1)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputDim)),
        };
    }

    private readonly int _inputDim;
    private readonly int _outputDim;
    private readonly int _numMembers;
    private readonly bool _useBias;

    /// <summary>
    /// Distinguishes the r-vector and s-vector initializations when a fixed <c>RandomSeed</c> is set.
    /// </summary>
    private long _rankInitCallCounter;

    // Shared base weights
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _weights;      // Shape: [inputDim, outputDim]
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T>? _bias;        // Shape: [outputDim] (shared across members)

    // Per-member rank vectors
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T>? _rVectors;     // Shape: [numMembers, inputDim]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T>? _sVectors;     // Shape: [numMembers, outputDim]

    // Gradients
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _weightsGrad;
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _biasGrad;
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _rVectorsGrad;
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _sVectorsGrad;

    /// <summary>
    /// Gets the input dimension.
    /// </summary>
    public int InputDim => _inputDim;

    /// <summary>
    /// Gets the output dimension.
    /// </summary>
    public int OutputDim => _outputDim;

    /// <summary>
    /// Gets the number of ensemble members.
    /// </summary>
    public int NumMembers => _numMembers;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>Construction state: the 'rankInitScale' the layer was built with.</summary>
    private readonly double _rankInitScale;
    private readonly int _signColumns;
    private readonly bool _ownWeights;
    private readonly bool _sharedBias = true;

    /// <summary>
    /// Initializes a new instance of the BatchEnsembleLayer class.
    /// </summary>
    /// <param name="inputDim">Input dimension.</param>
    /// <param name="outputDim">Output dimension.</param>
    /// <param name="numMembers">Number of ensemble members.</param>
    /// <param name="useBias">Whether to use bias.</param>
    /// <param name="rankInitScale">Initialization scale for rank vectors.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creating a BatchEnsemble layer:
    /// - inputDim: Size of the input features
    /// - outputDim: Size of the output
    /// - numMembers: Number of ensemble members (typically 2-8)
    /// - useBias: Usually true, adds a learnable offset
    /// - rankInitScale: Controls initial diversity (0.3-0.7 typical)
    /// </para>
    /// </remarks>
    public BatchEnsembleLayer(
        int inputDim,
        int outputDim,
        int numMembers,
        bool useBias = true,
        double rankInitScale = 0.5)
        : base([inputDim], [outputDim])
    {
        _rankInitScale = rankInitScale;
        _inputDim = inputDim;
        _outputDim = outputDim;
        _numMembers = numMembers;
        _useBias = useBias;

        // Initialize shared weights with Xavier/Glorot initialization
        _weights = new Tensor<T>([inputDim, outputDim]);
        InitializeXavier(_weights);

        // Initialize bias to zeros
        if (useBias)
        {
            _bias = new Tensor<T>([outputDim]);
            _bias.Fill(NumOps.Zero);
        }

        // Initialize r vectors (input modulation)
        _rVectors = new Tensor<T>([numMembers, inputDim]);
        InitializeRankVectors(_rVectors, rankInitScale);

        // Initialize s vectors (output modulation)
        _sVectors = new Tensor<T>([numMembers, outputDim]);
        InitializeRankVectors(_sVectors, rankInitScale);
    }

    /// <summary>Creates a layer that starts like the layers of TabM (Gorishniy et al. 2024).</summary>
    /// <param name="inputDim">The number of input columns.</param>
    /// <param name="outputDim">The number of output columns.</param>
    /// <param name="numMembers">The number of members.</param>
    /// <param name="useBias">Whether each member adds its own bias.</param>
    /// <param name="rankInitScale">The half width of the uniform noise added to the scalings, which otherwise start at 1 or -1.</param>
    /// <param name="signColumns">The number of input columns that share one random starting sign; 0 starts every input scaling at 1.</param>
    /// <param name="ownWeights">Whether each member has its own weights, without scalings, as in TabM's output layer.</param>
    /// <param name="sharedBias">Whether the members share one bias, as layers from the public constructor do.</param>
    internal BatchEnsembleLayer(
        [LayerState] int inputDim, [LayerState] int outputDim, [LayerState] int numMembers, [LayerState] bool useBias,
        [LayerState] double rankInitScale, [LayerState] int signColumns, [LayerState] bool ownWeights, [LayerState] bool sharedBias)
        : base([inputDim], [outputDim])
    {
        _rankInitScale = rankInitScale;
        _signColumns = signColumns;
        _ownWeights = ownWeights;
        _sharedBias = sharedBias;
        _inputDim = inputDim;
        _outputDim = outputDim;
        _numMembers = numMembers;
        _useBias = useBias;

        var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
        var start = new Initialization.TorchDefaultInitializationStrategy<T>(random);
        _weights = new Tensor<T>(ownWeights ? new[] { numMembers, inputDim, outputDim } : new[] { inputDim, outputDim });
        start.InitializeWeights(_weights, inputDim, outputDim);
        if (useBias)
        {
            _bias = new Tensor<T>(sharedBias ? new[] { outputDim } : new[] { numMembers, outputDim });
            start.InitializeBiases(_bias);
        }

        if (ownWeights) return;

        double sign = 1;
        int column = 0;
        _rVectors = new Tensor<T>([numMembers, inputDim]);
        ConversionsHelper.FillFromSamples(_rVectors.AsWritableSpan(), () =>
        {
            if (signColumns > 0 && column % inputDim % signColumns == 0) sign = random.Next(2) == 0 ? -1 : 1;
            column++;
            return sign + ((random.NextDouble() * 2 - 1) * rankInitScale);
        });
        _sVectors = new Tensor<T>([numMembers, outputDim]);
        ConversionsHelper.FillFromSamples(_sVectors.AsWritableSpan(), () => 1 + ((random.NextDouble() * 2 - 1) * rankInitScale));
    }

    /// <summary>
    /// Initializes a tensor with Xavier/Glorot initialization.
    /// </summary>
    /// <remarks>
    /// Delegates rather than hand-rolling. The Box-Muller loop this replaced computed the RIGHT
    /// distribution - normal scaled by <c>sqrt(2/(fanIn+fanOut))</c>, genuine Xavier, unlike
    /// <c>CrossAttentionLayer</c>'s - but got there two wrong ways. It drew from
    /// <c>RandomHelper.CreateSecureRandom()</c>, which is entropy-seeded per call and so ignored
    /// <c>RandomSeed</c>, making an identically-seeded model initialize differently on every
    /// construction. And that RNG is a <c>LockedRandom</c>, taking a lock on each of its TWO draws per
    /// element; the base path fills the raw array with an unlocked local RNG instead.
    /// </remarks>
    private void InitializeXavier(Tensor<T> tensor)
    {
        int fanIn = tensor.Shape[0];
        int fanOut = tensor.Shape.Length > 1 ? tensor.Shape[1] : 1;
        InitializeLayerWeights(tensor, fanIn, fanOut);
    }

    /// <summary>
    /// Initializes rank vectors centered around 1 with some variation.
    /// </summary>
    /// <remarks>
    /// KEEPS ITS OWN LOOP, DELIBERATELY. This is not Xavier and must not be routed to the base
    /// initializer: BatchEnsemble's rank-1 fast weights are centred on 1.0 so that an untrained ensemble
    /// member starts as a no-op multiplicative perturbation of the shared weights (Wen et al. 2020).
    /// Replacing it with a zero-centred initializer would zero the shared weights' contribution instead
    /// of leaving it untouched. Only the RNG changes here - to the seeded convention used across the
    /// layer library - so an identically-seeded model reproduces its rank vectors. These tensors are
    /// small (members x dim), so the per-call lock is not worth restructuring the loop over.
    /// </remarks>
    private void InitializeRankVectors(Tensor<T> tensor, double scale)
    {
        // MIXED WITH A CALL COUNTER, not RandomSeed alone. This method initializes BOTH _rVectors and
        // _sVectors, and BatchEnsemble's perturbation is their outer product r (x) s - so seeding both
        // calls identically would make s == r elementwise, collapsing a rank-1 perturbation into a
        // symmetric one and giving every ensemble member the same fast weights. LayerBase derives its
        // per-tensor seeds the same way and for the same reason.
        long call = System.Threading.Interlocked.Increment(ref _rankInitCallCounter);
        var random = RandomSeed.HasValue
            ? RandomHelper.CreateSeededRandom(
                unchecked((int)((uint)RandomSeed.Value * 2654435761u ^ (uint)call)))
            : RandomHelper.CreateSecureRandom();

        for (int i = 0; i < tensor.Length; i++)
        {
            // Initialize around 1.0 with uniform noise in [-scale, +scale]
            double value = 1.0 + (random.NextDouble() * 2.0 - 1.0) * scale;
            tensor[i] = NumOps.FromDouble(value);
        }
    }

    /// <summary>
    /// Performs the forward pass through the BatchEnsemble layer.
    /// </summary>
    /// <param name="input">Input tensor [batchSize, inputDim].</param>
    /// <returns>Output tensor [batchSize * numMembers, outputDim].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The forward pass processes input through all ensemble members:
    ///
    /// 1. Each input sample is replicated for each ensemble member
    /// 2. Input is scaled by each member's r vector (input modulation)
    /// 3. Scaled input is multiplied by shared weights
    /// 4. Output is scaled by each member's s vector (output modulation)
    /// 5. Bias is added (shared across members)
    ///
    /// The output has batchSize Ã— numMembers rows, with consecutive numMembers
    /// rows belonging to the same input sample.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int batchSize = input.Shape[0];
        // Row b of the input becomes rows b * members to b * members + members - 1.
        var tiled = Engine.TensorTile(Engine.Reshape(input, [batchSize, 1, _inputDim]), [1, _numMembers, 1]);
        return ForwardExpanded(Engine.Reshape(tiled, [batchSize * _numMembers, _inputDim]));
    }

    /// <summary>
    /// Forward pass for input that is ALREADY expanded along the member axis
    /// (<c>[batchSize * numMembers, inputDim]</c>, members in consecutive rows).
    /// </summary>
    /// <remarks>
    /// Unlike <see cref="Forward"/>, this does not tile the input â€” it lets a stack of
    /// BatchEnsemble layers run member-aware without re-expanding the batch at every layer.
    /// The per-member r/s vectors are still tiled to match. All Engine ops, so the autodiff
    /// tape records the computation.
    /// </remarks>
    /// <param name="expandedInput">Input of shape [batchSize * numMembers, inputDim].</param>
    /// <returns>Output of shape [batchSize * numMembers, outputDim].</returns>
    public Tensor<T> ForwardExpanded(Tensor<T> expandedInput)
    {
        int expandedBatchSize = expandedInput.Shape[0];
        if (expandedBatchSize % _numMembers != 0)
        {
            throw new ArgumentException(
                $"ForwardExpanded requires the leading dimension ({expandedBatchSize}) to be an exact " +
                $"multiple of the member count ({_numMembers}); got a remainder. The input must already " +
                "be member-expanded to [batchSize * numMembers, inputDim].",
                nameof(expandedInput));
        }
        int batchSize = expandedBatchSize / _numMembers;

        Tensor<T> output;
        if (_rVectors is not null && _sVectors is not null)
        {
            var scaledInput = Engine.TensorMultiply(expandedInput, PerRow(_rVectors, batchSize, _inputDim));
            var product = Engine.TensorMatMul(scaledInput, Engine.Reshape(_weights, [_inputDim, _outputDim]));
            output = Engine.TensorMultiply(product, PerRow(_sVectors, batchSize, _outputDim));
        }
        else
        {
            // Every member multiplies its own rows by its own weights: [members, batch, in] x [members, in, out].
            var rows = Engine.TensorPermute(Engine.Reshape(expandedInput, [batchSize, _numMembers, _inputDim]), [1, 0, 2]);
            var product = Engine.TensorPermute(Engine.BatchMatMul(rows, _weights), [1, 0, 2]);
            output = Engine.Reshape(product, [expandedBatchSize, _outputDim]);
        }

        if (_bias is null) return output;
        return _bias.Rank == 1
            ? Engine.TensorAdd(output, Engine.Reshape(_bias, [1, _outputDim]))
            : Engine.TensorAdd(output, PerRow(_bias, batchSize, _outputDim));
    }

    // Repeats one row per member for every row of the batch: [members, columns] to [batch * members, columns].
    private Tensor<T> PerRow(Tensor<T> members, int batchSize, int columns)
        => Engine.Reshape(
            Engine.TensorTile(Engine.Reshape(members, [1, _numMembers, columns]), [batchSize, 1, 1]),
            [batchSize * _numMembers, columns]);

    /// <summary>
    /// Averages the outputs across ensemble members.
    /// </summary>
    /// <param name="output">Output tensor [batchSize * numMembers, outputDim].</param>
    /// <returns>Averaged output [batchSize, outputDim].</returns>
    public Tensor<T> AverageMembers(Tensor<T> output)
    {
        int expandedBatchSize = output.Shape[0];
        int batchSize = expandedBatchSize / _numMembers;

        // The output is laid out as [batchSize*numMembers, outputDim] with the
        // members for one batch item stored in consecutive rows â€” so reshape to
        // [batchSize, numMembers, outputDim] and reduce-mean over the member axis
        // to collapse the ensemble. One Engine call replaces
        // batchSize Ã— outputDim Ã— numMembers scalar NumOps.Add dispatches.
        var reshaped = Engine.Reshape(output, [batchSize, _numMembers, _outputDim]);
        return Engine.ReduceMean(reshaped, new[] { 1 }, keepDims: false);
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        if (_weightsGrad != null)
        {
            Engine.TensorSubtractInPlace(_weights, Engine.TensorMultiplyScalar(_weightsGrad, learningRate));
        }

        if (_bias != null && _biasGrad != null)
        {
            Engine.TensorSubtractInPlace(_bias, Engine.TensorMultiplyScalar(_biasGrad, learningRate));
        }

        if (_rVectors != null && _rVectorsGrad != null)
        {
            Engine.TensorSubtractInPlace(_rVectors, Engine.TensorMultiplyScalar(_rVectorsGrad, learningRate));
        }

        if (_sVectors != null && _sVectorsGrad != null)
        {
            Engine.TensorSubtractInPlace(_sVectors, Engine.TensorMultiplyScalar(_sVectorsGrad, learningRate));
        }

        // Register trainable parameters for tape-based autodiff
        RegisterTrainableParameter(_weights, PersistentTensorRole.Weights);
        if (_rVectors != null) RegisterTrainableParameter(_rVectors, PersistentTensorRole.Weights);
        if (_sVectors != null) RegisterTrainableParameter(_sVectors, PersistentTensorRole.Weights);

    }

    /// <summary>
    /// Resets all gradients.
    /// </summary>
    public void ResetGradients()
    {
        _weightsGrad = null;
        _biasGrad = null;
        _rVectorsGrad = null;
        _sVectorsGrad = null;
    }

    /// <summary>
    /// Gets the shared weights tensor.
    /// </summary>
    public override Tensor<T>? GetWeights() => _weights;

    /// <summary>
    /// Gets the r vectors tensor.
    /// </summary>
    public Tensor<T> GetRVectors() => _rVectors
        ?? throw new InvalidOperationException("The members of this layer have their own weights instead of scalings.");

    /// <summary>
    /// Gets the s vectors tensor.
    /// </summary>
    public Tensor<T> GetSVectors() => _sVectors
        ?? throw new InvalidOperationException("The members of this layer have their own weights instead of scalings.");

    /// <inheritdoc/>
    public override void ResetState()
    {
        _weightsGrad = null;
        _biasGrad = null;
        _rVectorsGrad = null;
        _sVectorsGrad = null;
    }
}

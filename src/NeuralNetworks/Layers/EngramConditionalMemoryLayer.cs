using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Engram conditional memory: an O(1) hashed multi-gram embedding lookup keyed by the token-id suffix, gated
/// by the hidden state, refined by a short causal depthwise convolution and added residually.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Implements the Engram module of arXiv:2601.07372 ("Conditional Memory via Scalable Lookup"). For each
/// position <c>t</c> and each n-gram order <c>n ∈ {2, …, N}</c> the suffix <c>g_{t,n} = (x_{t-n+1}, …, x_t)</c>
/// is hashed by <c>K</c> independent multiplicative-XOR hash heads into prime-sized embedding tables
/// (Eq. 1: <c>e_{t,n,k} = E_{n,k}[φ_{n,k}(g_{t,n})]</c>). All retrieved rows are concatenated (Eq. 2) and
/// projected to a key and a value (Eq. 3: <c>k_t = W_K e_t</c>, <c>v_t = W_V e_t</c>). The hidden state acts
/// as the query of a context-aware scalar gate (Eq. 4):
/// </para>
/// <code>
/// α_t = sigmoid( RMSNorm(h_t) · RMSNorm(k_t) / sqrt(d) ),   ṽ_t = α_t · v_t
/// Y   = SiLU( CausalDepthwiseConv1D( RMSNorm(Ṽ) ) ) + Ṽ       (kernel 4, dilation N; Eq. 5)
/// H  ← H + Y
/// </code>
/// <para>
/// The convolution parameters start at zero, as in the paper, so the convolution branch starts as the
/// identity on <c>Ṽ</c>. Every operation reads only positions <c>≤ t</c>: the n-gram suffixes look backwards
/// (positions before the start of the sequence hash a fixed padding id) and the convolution is causal, so
/// the output at <c>t</c> never depends on later tokens. The paper's optional tokenizer compression (a
/// surjective map that merges equivalent token ids) is a preprocessing step: apply it to the ids before
/// passing them in. Table sizes are rounded up to distinct primes per hash head.
/// </para>
/// <para>
/// <b>Inputs.</b> Call <c>Forward(hidden, tokenIds)</c> with <c>hidden</c> shaped <c>[B, T, D]</c> (or
/// <c>[T, D]</c>) and <c>tokenIds</c> shaped <c>[B, T]</c> (or <c>[T]</c>, or with a trailing axis of 1),
/// holding integer token ids stored in <typeparamref name="T"/> — the same convention as
/// <see cref="EmbeddingLayer{T}"/>. Ids are rounded to the nearest integer and hashed as integer keys; since
/// they only key a hash, any finite integer (including a negative sentinel such as a padding id) is valid. For a plain sequential stack the layer also accepts one tensor
/// <c>[..., D + 1]</c> whose last channel carries the token id. The output is <c>[..., D]</c>.
/// </para>
/// <para><b>For Beginners:</b> Many facts a language model needs are tied to short, fixed phrases. Instead of
/// recomputing them with attention every time, this layer looks up a learned vector for the last two and
/// three tokens in a big hash table (constant cost, however large the table), lets the current hidden state
/// decide how much of that memory to trust, and adds it to the hidden state.</para>
/// <example>
/// <code>
/// var engram = new EngramConditionalMemoryLayer&lt;float&gt;(modelDimension: 64, tableSize: 10007);
/// var hidden = Tensor&lt;float&gt;.CreateRandom(2, 16, 64);
/// var ids = new Tensor&lt;float&gt;(new[] { 2, 16 }); // token ids
/// var output = engram.Forward(hidden, ids);       // [2, 16, 64]
/// </code>
/// </example>
/// </remarks>
[LayerCategory(LayerCategory.Memory)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, HasTrainingMode = false, ChangesShape = true,
    TestInputShape = "1, 4, 9", TestConstructorArgs = "8, 31, 4")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Input,
    Note = "Single-tensor form: D hidden features followed by one token-id channel.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class EngramConditionalMemoryLayer<T> : LayerBase<T>, IShapeContract
{
    // Hash key standing in for positions before the start of the sequence. Outside the range of any id a
    // caller can pass (ids are bounded by int.MaxValue in magnitude), so it never collides with a real token.
    private const long PaddingTokenId = long.MinValue;

    private readonly int _modelDimension;
    private readonly int _tableSize;
    private readonly int _embeddingDimensionPerHead;
    private readonly int _headsPerOrder;
    private readonly int _maxNgramOrder;
    private readonly int _convolutionKernelSize;
    private readonly double _rmsEpsilon;

    // Per hash head (order-major, then head): table size (prime), row offset into the shared table, and the
    // per-position odd multipliers of the multiplicative-XOR hash.
    private readonly int[] _headTableSizes;
    private readonly int[] _headOffsets;
    private readonly ulong[][] _headMultipliers;
    private readonly int _totalRows;

    /// <summary>All hash-head tables stacked row-wise: [Σ M_{n,k}, embeddingDimensionPerHead].</summary>
    [TrainableParameter(Role = PersistentTensorRole.Embeddings, Order = 0)]
    private Tensor<T> _memoryTable;

    /// <summary>Depthwise causal convolution taps: [kernel, D]. Zero-initialised (paper).</summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights, Order = 1)]
    private Tensor<T> _convolutionWeights;

    /// <summary>Depthwise convolution bias: [D]. Zero-initialised.</summary>
    [TrainableParameter(Role = PersistentTensorRole.Biases, Order = 2)]
    private Tensor<T> _convolutionBias;

    private readonly BiasFreeLinearLayer<T> _keyProjection;
    private readonly BiasFreeLinearLayer<T> _valueProjection;
    private readonly RMSNormalizationLayer<T> _hiddenNorm;
    private readonly RMSNormalizationLayer<T> _keyNorm;
    private readonly RMSNormalizationLayer<T> _convolutionNorm;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public override bool RequiresMultipleInputs => true;

    /// <inheritdoc />
    /// <remarks>
    /// The hash indices are computed on the host from the token-id values, so a compiled plan would replay the
    /// first batch's indices for every later batch. Training stays on the eager tape.
    /// </remarks>
    internal override string? CompiledTrainingGraphBreakReason =>
        "EngramConditionalMemoryLayer computes its hashed table indices from the token ids on the host.";

    /// <inheritdoc />
    /// <remarks>
    /// The same host-computed indices would make a compiled inference replay return the traced batch's lookups for
    /// different token ids of the same shape, so predictions stay on the eager forward.
    /// </remarks>
    internal override string? CompiledInferenceGraphBreakReason => CompiledTrainingGraphBreakReason;

    /// <summary>Number of hash heads, |orders| × headsPerOrder.</summary>
    internal int HeadCount => _headTableSizes.Length;

    /// <summary>
    /// Creates an Engram conditional-memory layer.
    /// </summary>
    /// <param name="modelDimension">Hidden width <c>D</c> of the backbone.</param>
    /// <param name="tableSize">Minimum rows per hash-head table; each head uses a distinct prime at or above it.</param>
    /// <param name="embeddingDimensionPerHead">Width of each retrieved row.</param>
    /// <param name="headsPerOrder">Hash heads <c>K</c> per n-gram order.</param>
    /// <param name="maxNgramOrder">Largest n-gram order <c>N</c>; orders 2..N are used (paper: 3).</param>
    /// <param name="convolutionKernelSize">Taps of the causal depthwise convolution (paper: 4). Its dilation is <paramref name="maxNgramOrder"/>.</param>
    /// <param name="rmsEpsilon">Epsilon of the three RMSNorms.</param>
    public EngramConditionalMemoryLayer(
        [LayerState] int modelDimension,
        [LayerState] int tableSize = 4093,
        [LayerState] int embeddingDimensionPerHead = 16,
        [LayerState] int headsPerOrder = 2,
        [LayerState] int maxNgramOrder = 3,
        [LayerState] int convolutionKernelSize = 4,
        [LayerState] double rmsEpsilon = 1e-6)
        : base(new[] { -1, modelDimension + 1 }, new[] { -1, modelDimension })
    {
        if (modelDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(modelDimension), modelDimension, "modelDimension must be positive.");
        if (tableSize < 2)
            throw new ArgumentOutOfRangeException(nameof(tableSize), tableSize, "tableSize must be at least 2.");
        if (embeddingDimensionPerHead <= 0)
            throw new ArgumentOutOfRangeException(nameof(embeddingDimensionPerHead), embeddingDimensionPerHead, "embeddingDimensionPerHead must be positive.");
        if (headsPerOrder <= 0)
            throw new ArgumentOutOfRangeException(nameof(headsPerOrder), headsPerOrder, "headsPerOrder must be positive.");
        if (maxNgramOrder < 2)
            throw new ArgumentOutOfRangeException(nameof(maxNgramOrder), maxNgramOrder, "maxNgramOrder must be at least 2.");
        if (convolutionKernelSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(convolutionKernelSize), convolutionKernelSize, "convolutionKernelSize must be positive.");
        if (!(rmsEpsilon > 0.0) || double.IsInfinity(rmsEpsilon))
            throw new ArgumentOutOfRangeException(nameof(rmsEpsilon), rmsEpsilon, "rmsEpsilon must be positive and finite.");

        _modelDimension = modelDimension;
        _tableSize = tableSize;
        _embeddingDimensionPerHead = embeddingDimensionPerHead;
        _headsPerOrder = headsPerOrder;
        _maxNgramOrder = maxNgramOrder;
        _convolutionKernelSize = convolutionKernelSize;
        _rmsEpsilon = rmsEpsilon;

        int heads = (maxNgramOrder - 1) * headsPerOrder;
        _headTableSizes = new int[heads];
        _headOffsets = new int[heads];
        _headMultipliers = new ulong[heads][];
        long rows = 0;
        int candidate = tableSize;
        for (int h = 0; h < heads; h++)
        {
            int order = 2 + h / headsPerOrder;
            int prime = NextPrime(candidate);
            _headTableSizes[h] = prime;
            _headOffsets[h] = checked((int)rows);
            rows += prime;
            candidate = prime + 1;
            _headMultipliers[h] = new ulong[order];
            for (int i = 0; i < order; i++)
                _headMultipliers[h][i] = SplitMix64(((ulong)(uint)order << 40) ^ ((ulong)(uint)h << 20) ^ (uint)i) | 1UL;
        }

        _totalRows = checked((int)rows);
        int concatWidth = heads * embeddingDimensionPerHead;

        _memoryTable = new Tensor<T>(new[] { _totalRows, embeddingDimensionPerHead });
        _convolutionWeights = new Tensor<T>(new[] { convolutionKernelSize, modelDimension });
        _convolutionBias = new Tensor<T>(new[] { modelDimension });
        InitializeMemoryTable();
        RegisterTrainableParameter(_memoryTable, PersistentTensorRole.Embeddings);
        RegisterTrainableParameter(_convolutionWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_convolutionBias, PersistentTensorRole.Biases);

        _keyProjection = new BiasFreeLinearLayer<T>(concatWidth, modelDimension);
        _valueProjection = new BiasFreeLinearLayer<T>(concatWidth, modelDimension);
        _hiddenNorm = new RMSNormalizationLayer<T>(modelDimension, rmsEpsilon);
        _keyNorm = new RMSNormalizationLayer<T>(modelDimension, rmsEpsilon);
        _convolutionNorm = new RMSNormalizationLayer<T>(modelDimension, rmsEpsilon);
        RegisterSubLayer(_keyProjection);
        RegisterSubLayer(_valueProjection);
        RegisterSubLayer(_hiddenNorm);
        RegisterSubLayer(_keyNorm);
        RegisterSubLayer(_convolutionNorm);
    }

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        var features = new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_modelDimension));
        return inputRank switch
        {
            2 => new[]
            {
                new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
                features,
            },
            3 => new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
                features,
            },
            _ => null,
        };
    }

    /// <summary>Single-tensor form: <c>[..., D + 1]</c>, the last channel holding the token id.</summary>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int last = input.Shape.Length - 1;
        if (input.Shape.Length < 2 || input.Shape[last] != _modelDimension + 1)
            throw new ArgumentException(
                $"EngramConditionalMemoryLayer's single-tensor form expects {_modelDimension} hidden features followed " +
                $"by one token-id channel ({_modelDimension + 1} on the last axis), but got " +
                $"[{string.Join(",", input.Shape.ToArray())}]. Call Forward(hidden, tokenIds) to pass them separately.",
                nameof(input));

        var hidden = Engine.TensorNarrow(input, dim: last, start: 0, length: _modelDimension);
        Tensor<T> ids;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            ids = Engine.TensorNarrow(input, dim: last, start: _modelDimension, length: 1);
        }

        return ForwardCore(hidden, ids);
    }

    /// <summary>Positional form: <c>inputs[0]</c> the hidden states, <c>inputs[1]</c> the token ids.</summary>
    protected override Tensor<T> ForwardTracedMany(params Tensor<T>[] inputs)
    {
        if (inputs is null || inputs.Length == 0)
            throw new ArgumentException("At least one input tensor is required.", nameof(inputs));
        if (inputs.Length == 1)
            return Forward(inputs[0]);
        if (inputs.Length != 2)
            throw new ArgumentException(
                $"EngramConditionalMemoryLayer takes the hidden states and the token ids; got {inputs.Length} inputs.",
                nameof(inputs));
        if (inputs[0] is null || inputs[1] is null)
            throw new ArgumentException("Neither input may be null.", nameof(inputs));
        return ForwardCore(inputs[0], inputs[1]);
    }

    // Token ids must lie on the same positional axes as the hidden states: [B, T] for [B, T, D] and [T] (or [1, T])
    // for [T, D], each optionally with a trailing singleton (packed input). Matching only the element count would let
    // [3, 2] ids stand in for a [2, 3] batch and silently move the sequence boundaries.
    private static bool TokenIdAxesMatch(int[] idShape, int batch, int seqLen, int hiddenRank)
    {
        bool Matches(int length) => hiddenRank == 3
            ? length == 2 && idShape[0] == batch && idShape[1] == seqLen
            : (length == 1 && idShape[0] == seqLen) || (length == 2 && idShape[0] == 1 && idShape[1] == seqLen);
        int full = idShape.Length;
        return Matches(full) || (full > 1 && idShape[full - 1] == 1 && Matches(full - 1));
    }

    private Tensor<T> ForwardCore(Tensor<T> hidden, Tensor<T> tokenIds)
    {
        int rank = hidden.Shape.Length;
        if (rank != 2 && rank != 3)
            throw new ArgumentException(
                $"Expected hidden states [B, T, {_modelDimension}] or [T, {_modelDimension}], got rank {rank}.",
                nameof(hidden));
        if (hidden.Shape[rank - 1] != _modelDimension)
            throw new ArgumentException(
                $"Expected a hidden width of {_modelDimension}, got {hidden.Shape[rank - 1]}.", nameof(hidden));

        int batch = rank == 3 ? hidden.Shape[0] : 1;
        int seqLen = hidden.Shape[rank - 2];
        int tokens = batch * seqLen;
        if (tokenIds.Length != tokens || !TokenIdAxesMatch(tokenIds.Shape.ToArray(), batch, seqLen, rank))
            throw new ArgumentException(
                $"Expected {tokens} token ids (one per position of [{string.Join(",", hidden.Shape.ToArray())}]), " +
                $"got a tensor of shape [{string.Join(",", tokenIds.Shape.ToArray())}].",
                nameof(tokenIds));

        // 1. Hashed n-gram lookup (Eq. 1-2): one shared table, head h's rows offset by _headOffsets[h].
        var indices = ComputeHashIndices(tokenIds, batch, seqLen);
        int heads = _headTableSizes.Length;
        var rows = Engine.TensorEmbeddingLookup<T, int>(_memoryTable, indices);
        var retrieved = Engine.Reshape(rows, new[] { tokens, heads * _embeddingDimensionPerHead });

        // 2. Key / value projections (Eq. 3).
        var key = _keyProjection.Forward(retrieved);
        var value = _valueProjection.Forward(retrieved);

        // 3. Context-aware gate (Eq. 4): α = σ(RMSNorm(h)·RMSNorm(k)/√d), one scalar per position.
        var hidden2D = Engine.Reshape(hidden, new[] { tokens, _modelDimension });
        var query = _hiddenNorm.Forward(hidden2D);
        var keyNormed = _keyNorm.Forward(key);
        var dot = Engine.ReduceSum(Engine.TensorMultiply(query, keyNormed), new[] { 1 }, keepDims: true);
        var gate = Engine.TensorSigmoid(
            Engine.TensorDivideScalar(dot, NumOps.FromDouble(Math.Sqrt(_modelDimension))));
        var gatedValue = Engine.TensorMultiply(value, gate);

        // 4. Y = SiLU(CausalDepthwiseConv(RMSNorm(Ṽ))) + Ṽ (Eq. 5), per sequence.
        var gated3D = Engine.Reshape(gatedValue, new[] { batch, seqLen, _modelDimension });
        var convIn = _convolutionNorm.Forward(gated3D);
        var conv = CausalDepthwiseConvolution(convIn, batch, seqLen);
        var memory = Engine.TensorAdd(Engine.TensorSiLU(conv), gated3D);

        // 5. Residual into the hidden stream.
        var hidden3D = Engine.Reshape(hidden, new[] { batch, seqLen, _modelDimension });
        var output = Engine.TensorAdd(hidden3D, memory);
        return rank == 3 ? output : Engine.Reshape(output, new[] { seqLen, _modelDimension });
    }

    // y_t = b + Σ_j w_j ⊙ x_{t - j·dilation}, with x_{<0} = 0. Built from narrow/concat so it stays on the tape.
    private Tensor<T> CausalDepthwiseConvolution(Tensor<T> x, int batch, int seqLen)
    {
        int dilation = _maxNgramOrder;
        Tensor<T>? sum = null;
        for (int j = 0; j < _convolutionKernelSize; j++)
        {
            int shift = j * dilation;
            if (shift >= seqLen) break;
            var tap = Engine.Reshape(
                Engine.TensorNarrow(_convolutionWeights, dim: 0, start: j, length: 1),
                new[] { 1, 1, _modelDimension });
            Tensor<T> shifted;
            if (shift == 0)
            {
                shifted = x;
            }
            else
            {
                var zeros = new Tensor<T>(new[] { batch, shift, _modelDimension });
                var kept = Engine.TensorNarrow(x, dim: 1, start: 0, length: seqLen - shift);
                shifted = Engine.TensorConcatenate(new[] { zeros, kept }, 1);
            }

            var term = Engine.TensorMultiply(shifted, tap);
            sum = sum is null ? term : Engine.TensorAdd(sum, term);
        }

        var bias = Engine.Reshape(_convolutionBias, new[] { 1, 1, _modelDimension });
        return sum is null ? Engine.TensorAdd(Engine.TensorMultiplyScalar(x, NumOps.Zero), bias) : Engine.TensorAdd(sum, bias);
    }

    /// <summary>
    /// Row indices into the stacked table, ordered (position, head): position-major so a reshape to
    /// [tokens, heads·d] concatenates each position's heads.
    /// </summary>
    internal Tensor<int> ComputeHashIndices(Tensor<T> tokenIds, int batch, int seqLen)
    {
        int heads = _headTableSizes.Length;
        var ids = new long[batch * seqLen];
        double[] raws;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            raws = tokenIds.Cast<double>().ToArray();
        }

        for (int i = 0; i < ids.Length; i++)
        {
            double raw = raws[i];
            if (double.IsNaN(raw) || double.IsInfinity(raw) || Math.Abs(raw) > int.MaxValue)
                throw new ArgumentException(
                    $"Token ids must be finite integers; found {raw} at flat position {i}.", nameof(tokenIds));
            ids[i] = (long)Math.Round(raw);
        }

        var indices = new int[batch * seqLen * heads];
        int cursor = 0;
        for (int b = 0; b < batch; b++)
        {
            int rowStart = b * seqLen;
            for (int t = 0; t < seqLen; t++)
            {
                for (int h = 0; h < heads; h++)
                {
                    var multipliers = _headMultipliers[h];
                    ulong hash = 0;
                    for (int i = 0; i < multipliers.Length; i++)
                    {
                        int position = t - i;
                        long token = position >= 0 ? ids[rowStart + position] : PaddingTokenId;
                        hash ^= unchecked((ulong)token * multipliers[i]);
                    }

                    hash ^= hash >> 29;
                    indices[cursor++] = _headOffsets[h] + (int)(hash % (ulong)_headTableSizes[h]);
                }
            }
        }

        return new Tensor<int>(indices, new[] { indices.Length });
    }

    private void InitializeMemoryTable()
    {
        // N(0, 1/d) rows, the usual embedding initialisation scale; the projections then set the output scale.
        var rng = Random;
        double std = 1.0 / Math.Sqrt(_embeddingDimensionPerHead);
        var values = new double[_memoryTable.Length];
        for (int i = 0; i < values.Length; i++)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = rng.NextDouble();
            values[i] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2) * std;
        }

        new Tensor<double>(values, _memoryTable.Shape.ToArray()).Cast<T>().AsSpan().CopyTo(_memoryTable.AsWritableSpan());
    }

    private static ulong SplitMix64(ulong x)
    {
        unchecked
        {
            x += 0x9E3779B97F4A7C15UL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
            return x ^ (x >> 31);
        }
    }

    private static int NextPrime(int n)
    {
        if (n <= 2) return 2;
        int candidate = n % 2 == 0 ? n + 1 : n;
        while (!IsPrime(candidate)) candidate += 2;
        return candidate;
    }

    private static bool IsPrime(int n)
    {
        if (n < 2) return false;
        if (n % 2 == 0) return n == 2;
        for (int d = 3; (long)d * d <= n; d += 2)
            if (n % d == 0) return false;
        return true;
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in GetSubLayers())
            layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var ci = System.Globalization.CultureInfo.InvariantCulture;
        metadata["ModelDimension"] = _modelDimension.ToString(ci);
        metadata["TableSize"] = _tableSize.ToString(ci);
        metadata["EmbeddingDimensionPerHead"] = _embeddingDimensionPerHead.ToString(ci);
        metadata["HeadsPerOrder"] = _headsPerOrder.ToString(ci);
        metadata["MaxNgramOrder"] = _maxNgramOrder.ToString(ci);
        metadata["ConvolutionKernelSize"] = _convolutionKernelSize.ToString(ci);
        metadata["RmsEpsilon"] = _rmsEpsilon.ToString("R", ci);
        return metadata;
    }
}

using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Swin Transformer block layer with windowed multi-head self-attention.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This layer implements the core Swin Transformer block with:
/// - Window-based multi-head self-attention (W-MSA or SW-MSA)
/// - Shifted window partitioning for cross-window connections
/// - Two-layer MLP with GELU activation
/// - Pre-norm architecture with residual connections
/// - Learnable relative position bias
/// </para>
/// <para>
/// <b>For Beginners:</b> Unlike standard transformers that compute attention across all tokens
/// (which is expensive for images), Swin Transformer divides the image into windows and
/// computes attention only within each window. To allow information flow between windows,
/// alternate layers use "shifted" windows that overlap the original window boundaries.
/// </para>
/// <para>
/// Reference: Liu et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows", ICCV 2021
/// </para>
/// </remarks>
[LayerCategory(LayerCategory.Transformer)]
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.AttentionComputation)]
[LayerTask(LayerTask.SpatialProcessing)]
[LayerProperty(IsTrainable = true, Cost = ComputeCost.High, TestInputShape = "1, 16, 16", TestConstructorArgs = "16, 2, 4")]
// Shape-preserving at rank 3, so the generator derives Same on every axis and there is no hand-written
// OutputAxesFor here. That is not an assumption about transformer blocks in general - it falls out of
// ForwardTraced, which ends in AddTensors(residual1, DropPath(mlpOut, batch)) with residual1 itself an
// AddTensors against the raw input. A residual add is only defined between matching shapes, so both
// branches are pinned to the input's shape and so is the result. The windowing is internal: the block
// partitions the token axis into windows, attends inside each, and stitches the sequence back together.
//
// NOT [ElementWiseShape], even though the shape is untouched - that shorthand claims preservation at ANY
// rank, and this layer is rank-3 only. ForwardTraced reads Shape[0] and Shape[1] as batch and sequence
// length without a rank check, and WindowAttention reads Shape[1] again; the roles are those of the
// method's own summary, "[batch, seqLen, dim]". The sequence axis is Time rather than Height/Width
// because the 2D grid arrives already flattened - this layer re-derives h and w by factorizing seqLen.
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class SwinTransformerBlockLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _dim;
    private readonly int _numHeads;
    private readonly int _headDim;
    private readonly int _windowSize;
    private readonly int _shiftSize;
    private readonly double _scale;
    private readonly int _mlpRatio;
    // Stochastic depth (DropPath) rate per Swin (Liu et al. 2021): each residual branch is dropped
    // per-sample with this probability during training and scaled by 1/(1-rate) so the expected
    // activation is preserved; at inference it is the identity. 0 (default) keeps the block unchanged.
    private readonly double _dropPathRate;
    // The reference Swin MLP (Liu et al. 2021; HTS-AT, Chen et al. 2022) is Linear -> nn.GELU -> Linear, and
    // nn.GELU is the exact erf form. The historical default here is the tanh approximation (up to ~1e-3 apart),
    // so the exact form is opt-in: models loaded from a PyTorch checkpoint need it to reproduce the reference.
    private readonly bool _exactGelu;
    // Forward-call counter so RandomSeed-seeded drop masks are bit-identical across reruns at the
    // same step (mirrors DropoutLayer's determinism contract).
    private long _dropPathForwardCounter;

    /// <inheritdoc />
    internal override long? StochasticDrawCounter
    {
        get => System.Threading.Interlocked.Read(ref _dropPathForwardCounter);
        set => System.Threading.Interlocked.Exchange(ref _dropPathForwardCounter, value ?? 0L);
    }

    // Pre-norm layer normalizations
    // Pre-norm Swin: every child reads the block width except the MLP contraction, which reads the
    // expanded one. Chained sizing got _outProj wrong -- it handed it the QKV projection's 3*dim
    // output, where the real forward reshapes into heads and gives it dim.
    [SubLayerInput("_dim")]
    private readonly LayerNormalizationLayer<T> _norm1;
    [SubLayerInput("_dim")]
    private readonly LayerNormalizationLayer<T> _norm2;

    // Window attention projections
    [SubLayerInput("_dim")]
    private readonly DenseLayer<T> _qkvProj;
    [SubLayerInput("_dim")]
    private readonly DenseLayer<T> _outProj;

    // Relative position bias table: (2*windowSize-1)^2 entries for each head
    private Tensor<T> _relativePositionBiasTable;
    private readonly int[,] _relativePositionIndex;
    [Scratch]
    private readonly Tensor<int> _relativePositionIndexTensor;

    // Cached index/mask tensors keyed by spatial dimensions to avoid per-step allocations
    private readonly System.Collections.Concurrent.ConcurrentDictionary<(int H, int W, int Shift), Tensor<int>> _cyclicShiftIndexCache = new();
    private readonly System.Collections.Concurrent.ConcurrentDictionary<(int H, int W), (Tensor<int> PartitionOrder, Tensor<int> ReverseOrder, int NumWindowsH, int NumWindowsW)> _windowOrderCache = new();
    private readonly System.Collections.Concurrent.ConcurrentDictionary<(int Batch, int H, int W, int NumWindowsH, int NumWindowsW, int Shift), Tensor<T>> _attentionMaskCache = new();

    // MLP layers
    [SubLayerInput("_dim")]
    private readonly DenseLayer<T> _mlpFc1;
    [SubLayerInput("_dim * _mlpRatio")]
    private readonly DenseLayer<T> _mlpFc2;

    // Cached values for backward pass
    private int _cachedNumWindows;
    private int _cachedWindowArea;
    private int _cachedH;
    private int _cachedW;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>
    /// Gets whether this block uses shifted windows.
    /// </summary>
    public bool UsesShiftedWindows => _shiftSize > 0;

    /// <summary>Whether the MLP uses the exact (erf) GELU rather than the tanh approximation.</summary>
    public bool UsesExactGelu => _exactGelu;

    /// <summary>The attention window side.</summary>
    public int WindowSize => _windowSize;

    /// <summary>Height of the token map the block reads; 0 when only square maps are accepted.</summary>
    public int InputHeight { get; }

    /// <summary>Width of the token map the block reads; 0 when only square maps are accepted.</summary>
    public int InputWidth { get; }

    /// <summary>The block's sub-modules in the reference Swin naming (<c>norm1</c>, <c>attn.qkv</c>,
    /// <c>attn.proj</c>, <c>attn.relative_position_bias_table</c>, <c>norm2</c>, <c>mlp.fc1</c>, <c>mlp.fc2</c>), for
    /// loading published checkpoints.</summary>
    internal (LayerNormalizationLayer<T> Norm1, DenseLayer<T> Qkv, DenseLayer<T> Projection, Tensor<T> RelativePositionBiasTable,
        LayerNormalizationLayer<T> Norm2, DenseLayer<T> Fc1, DenseLayer<T> Fc2) ReferenceModules =>
        (_norm1, _qkvProj, _outProj, _relativePositionBiasTable, _norm2, _mlpFc1, _mlpFc2);

    /// <summary>
    /// Creates a new Swin Transformer block layer.
    /// </summary>
    /// <param name="dim">Number of input/output channels.</param>
    /// <param name="numHeads">Number of attention heads.</param>
    /// <param name="windowSize">Window size for attention (default: 7 from paper, 10 for Donut).</param>
    /// <param name="shiftSize">Shift size for SW-MSA (0 for W-MSA, windowSize/2 for SW-MSA).</param>
    /// <param name="mlpRatio">Ratio of MLP hidden dim to embedding dim (default: 4).</param>
    /// <param name="dropPathRate">Stochastic-depth rate of both residual branches (default: 0).</param>
    /// <param name="exactGelu">Use the exact (erf) GELU in the MLP, as PyTorch's <c>nn.GELU</c> does, instead of the
    /// tanh approximation (default: false). Required to reproduce a published PyTorch Swin checkpoint.</param>
    /// <param name="inputHeight">Height of the row-major token map the block reads (transformers
    /// <c>input_dimensions</c>). 0 with <paramref name="inputWidth"/> 0 accepts only square maps, whose side is the
    /// square root of the token count; a non-square count then throws instead of guessing a factorization.</param>
    /// <param name="inputWidth">Width of the token map; see <paramref name="inputHeight"/>.</param>
    /// <exception cref="ArgumentException">Thrown if dim is not divisible by numHeads.</exception>
    public SwinTransformerBlockLayer(
        int dim,
        int numHeads,
        int windowSize = 7,
        int shiftSize = 0,
        int mlpRatio = 4,
        double dropPathRate = 0.0,
        bool exactGelu = false,
        int inputHeight = 0,
        int inputWidth = 0)
        : base([dim], [dim])
    {
        SwinTokenGrid.Validate(inputHeight, inputWidth);
        InputHeight = inputHeight;
        InputWidth = inputWidth;
        if (dim % numHeads != 0)
            throw new ArgumentException($"Dimension ({dim}) must be divisible by number of heads ({numHeads}).", nameof(dim));
        if (dropPathRate < 0.0 || dropPathRate >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(dropPathRate), "Drop-path rate must be in [0, 1).");

        _dim = dim;
        _numHeads = numHeads;
        _headDim = dim / numHeads;
        _windowSize = windowSize;
        _shiftSize = shiftSize;
        _mlpRatio = mlpRatio;
        _dropPathRate = dropPathRate;
        _exactGelu = exactGelu;
        _scale = 1.0 / Math.Sqrt(_headDim);

        // Layer normalizations (pre-norm architecture)
        _norm1 = new LayerNormalizationLayer<T>();
        _norm2 = new LayerNormalizationLayer<T>();

        // QKV projection (3 * dim for Q, K, V combined)
        _qkvProj = new DenseLayer<T>(dim * 3);
        _outProj = new DenseLayer<T>(dim);

        // Relative position bias table
        int biasTableSize = (2 * windowSize - 1) * (2 * windowSize - 1);
        _relativePositionBiasTable = new Tensor<T>([biasTableSize, numHeads]);
        InitializeRelativePositionBias();
        RegisterTrainableParameter(_relativePositionBiasTable, PersistentTensorRole.Weights);

        // Compute relative position index for windows
        _relativePositionIndex = ComputeRelativePositionIndex(windowSize);
        int windowArea = windowSize * windowSize;
        var flatBiasIndices = new int[windowArea * windowArea];
        for (int i = 0; i < windowArea; i++)
            for (int j = 0; j < windowArea; j++)
                flatBiasIndices[i * windowArea + j] = _relativePositionIndex[i, j];
        _relativePositionIndexTensor = new Tensor<int>(flatBiasIndices, [flatBiasIndices.Length]);

        // MLP (2-layer with GELU)
        int mlpHiddenDim = dim * mlpRatio;
        _mlpFc1 = exactGelu
            ? new DenseLayer<T>(mlpHiddenDim, (IActivationFunction<T>)new IdentityActivation<T>())
            : new DenseLayer<T>(mlpHiddenDim, (IActivationFunction<T>)new GELUActivation<T>());
        _mlpFc2 = new DenseLayer<T>(dim);

        RegisterSubLayer(_norm1);
        RegisterSubLayer(_norm2);
        RegisterSubLayer(_qkvProj);
        RegisterSubLayer(_outProj);
        RegisterSubLayer(_mlpFc1);
        RegisterSubLayer(_mlpFc2);
    }

    private void InitializeRelativePositionBias()
    {
        // Initialize with truncated normal distribution (std=0.02 from paper)
        var random = Tensors.Helpers.RandomHelper.CreateSeededRandom(42);
        int length = _relativePositionBiasTable.Length;
        var values = new double[length];
        for (int i = 0; i < length; i++)
        {
            values[i] = random.NextGaussian(0, 0.02);
        }
        var raw = new Tensor<double>(values, _relativePositionBiasTable.Shape.ToArray());
        Engine.TensorClamp(raw, -0.04, 0.04).Cast<T>().AsSpan().CopyTo(_relativePositionBiasTable.AsWritableSpan());
    }

    private static int[,] ComputeRelativePositionIndex(int windowSize)
    {
        int windowArea = windowSize * windowSize;
        var relativePositionIndex = new int[windowArea, windowArea];

        for (int i = 0; i < windowArea; i++)
        {
            int h1 = i / windowSize;
            int w1 = i % windowSize;

            for (int j = 0; j < windowArea; j++)
            {
                int h2 = j / windowSize;
                int w2 = j % windowSize;

                // Relative position
                int relH = h1 - h2 + windowSize - 1;
                int relW = w1 - w2 + windowSize - 1;

                // Index into bias table
                relativePositionIndex[i, j] = relH * (2 * windowSize - 1) + relW;
            }
        }

        return relativePositionIndex;
    }

    /// <summary>
    /// Performs the forward pass through the Swin Transformer block.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch, seqLen, dim].</param>
    /// <returns>Output tensor of shape [batch, seqLen, dim].</returns>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // input: [batch, seq_len, dim]
        int batch = input.Shape[0];
        int seqLen = input.Shape[1];

        // The real grid: the one the block was built for, or a square map. Guessing a factorization read an
        // 8 x 12 map as 12 x 8 and grouped non-neighbouring tokens into windows.
        var (h, w) = SwinTokenGrid.Resolve(seqLen, InputHeight, InputWidth, nameof(SwinTransformerBlockLayer<T>));
        _cachedH = h;
        _cachedW = w;

        // Pre-norm + Window attention + residual
        var normed1 = _norm1.Forward(input);

        var attnOut = WindowAttention(normed1, h, w, batch);

        // Stochastic depth on the attention residual branch (Swin, Liu et al. 2021).
        var residual1 = AddTensors(input, DropPath(attnOut, batch));

        // Pre-norm + MLP + residual
        var normed2 = _norm2.Forward(residual1);

        var mlpOut = ApplyMLP(normed2);
        // Stochastic depth on the MLP residual branch (independent draw from the attention branch).
        var output = AddTensors(residual1, DropPath(mlpOut, batch));

        return output;
    }

    private Tensor<T> WindowAttention(Tensor<T> x, int h, int w, int batch)
    {
        int seqLen = x.Shape[1];

        int effectiveShift = h <= _windowSize || w <= _windowSize
            ? 0
            : Math.Min(_shiftSize, _windowSize - 1);

        // Work in sequence form throughout. The gather-based rearrangements
        // below preserve the autodiff edge while expressing the same spatial
        // window layout as [B,H,W,C].
        var shifted = x;

        // Apply cyclic shift if needed
        if (effectiveShift > 0)
        {
            shifted = CyclicShift(shifted, h, w, -effectiveShift);
        }

        // Partition into windows: [numWindows*B, windowSize*windowSize, C]
        var (windows, numWindowsH, numWindowsW) = WindowPartition(shifted, h, w);

        // Apply attention within each window
        var attnOut = WindowedSelfAttention(
            windows, batch, h, w, numWindowsH, numWindowsW, effectiveShift);

        // Merge windows back: [B, H*W, C]
        var merged = WindowReverse(attnOut, numWindowsH, numWindowsW, batch, h, w);

        // Reverse cyclic shift if applied
        if (effectiveShift > 0)
        {
            merged = CyclicShift(merged, h, w, effectiveShift);
        }

        return merged;
    }

    private Tensor<T> CyclicShift(Tensor<T> x, int h, int w, int shift)
    {
        if (_cyclicShiftIndexCache.Count > 16) _cyclicShiftIndexCache.Clear();
        var indices = _cyclicShiftIndexCache.GetOrAdd((h, w, shift), static key =>
        {
            int kh = key.H, kw = key.W, ks = key.Shift;
            var order = new int[kh * kw];
            for (int i = 0; i < kh; i++)
            {
                for (int j = 0; j < kw; j++)
                {
                    int srcI = (i - ks % kh + kh) % kh;
                    int srcJ = (j - ks % kw + kw) % kw;
                    order[i * kw + j] = srcI * kw + srcJ;
                }
            }
            return new Tensor<int>(order, [order.Length]);
        });
        return Engine.TensorGather(x, indices, axis: 1);
    }

    private (Tensor<int> PartitionOrder, Tensor<int> ReverseOrder, int NumWindowsH, int NumWindowsW) GetWindowOrders(int h, int w)
    {
        if (_windowOrderCache.Count > 16) _windowOrderCache.Clear();
        return _windowOrderCache.GetOrAdd((h, w), key =>
        {
            int kh = key.H, kw = key.W;
            int padH = (_windowSize - kh % _windowSize) % _windowSize;
            int padW = (_windowSize - kw % _windowSize) % _windowSize;
            int paddedH = kh + padH;
            int paddedW = kw + padW;
            int numWindowsH = paddedH / _windowSize;
            int numWindowsW = paddedW / _windowSize;

            var partOrder = new int[paddedH * paddedW];
            int destination = 0;
            int padIndex = kh * kw;
            for (int wh = 0; wh < numWindowsH; wh++)
            {
                for (int ww = 0; ww < numWindowsW; ww++)
                {
                    for (int i = 0; i < _windowSize; i++)
                    {
                        for (int j = 0; j < _windowSize; j++)
                        {
                            int row = wh * _windowSize + i;
                            int col = ww * _windowSize + j;
                            partOrder[destination++] = row < kh && col < kw
                                ? row * kw + col
                                : padIndex;
                        }
                    }
                }
            }

            var revOrder = new int[kh * kw];
            int winArea = _windowSize * _windowSize;
            for (int row = 0; row < kh; row++)
            {
                int wh = row / _windowSize;
                int localRow = row % _windowSize;
                for (int col = 0; col < kw; col++)
                {
                    int ww = col / _windowSize;
                    int localCol = col % _windowSize;
                    int window = wh * numWindowsW + ww;
                    revOrder[row * kw + col] = window * winArea + localRow * _windowSize + localCol;
                }
            }

            return (new Tensor<int>(partOrder, [partOrder.Length]),
                    new Tensor<int>(revOrder, [revOrder.Length]),
                    numWindowsH,
                    numWindowsW);
        });
    }

    private (Tensor<T> windows, int numWindowsH, int numWindowsW) WindowPartition(
        Tensor<T> x, int h, int w)
    {
        int batch = x.Shape[0];
        int c = x.Shape[2];

        // Pad if necessary to make dimensions divisible by window size
        int padH = (_windowSize - h % _windowSize) % _windowSize;
        int padW = (_windowSize - w % _windowSize) % _windowSize;

        Tensor<T> source;
        if (padH > 0 || padW > 0)
        {
            // Append one zero token and point every padded position at it.
            // The constant pad has no gradient; valid gathers remain connected.
            source = Engine.TensorConcatenate(
                [x, new Tensor<T>([batch, 1, c])], axis: 1);
        }
        else
        {
            source = x;
        }

        var (partOrder, _, numWindowsH, numWindowsW) = GetWindowOrders(h, w);
        int numWindows = numWindowsH * numWindowsW;
        int windowArea = _windowSize * _windowSize;

        var gathered = Engine.TensorGather(source, partOrder, axis: 1);
        var windows = Engine.Reshape(gathered, [batch * numWindows, windowArea, c]);
        return (windows, numWindowsH, numWindowsW);
    }

    private Tensor<T> WindowReverse(Tensor<T> windows, int numWindowsH, int numWindowsW, int batch, int h, int w)
    {
        int numWindows = numWindowsH * numWindowsW;
        int c = windows.Shape[2];

        var windowSequence = Engine.Reshape(
            windows, [batch, numWindows * _windowSize * _windowSize, c]);
        var (_, revOrder, _, _) = GetWindowOrders(h, w);
        return Engine.TensorGather(windowSequence, revOrder, axis: 1);
    }

    private Tensor<T> WindowedSelfAttention(
        Tensor<T> windows,
        int batch,
        int h,
        int w,
        int numWindowsH,
        int numWindowsW,
        int effectiveShift)
    {
        int numWindows = windows.Shape[0];
        int windowArea = windows.Shape[1];
        int c = windows.Shape[2];

        // Project to Q, K, V for all windows (batched for correct backward)
        var flatWindows = Engine.Reshape(windows, [numWindows * windowArea, c]);
        var flatQkv = _qkvProj.Forward(flatWindows);
        var qkv = Engine.Reshape(flatQkv, [numWindows, windowArea, 3 * c]);
        _cachedNumWindows = numWindows;
        _cachedWindowArea = windowArea;

        var qFlat = Engine.TensorSlice(qkv, [0, 0, 0], [numWindows, windowArea, c]);
        var kFlat = Engine.TensorSlice(qkv, [0, 0, c], [numWindows, windowArea, c]);
        var vFlat = Engine.TensorSlice(qkv, [0, 0, 2 * c], [numWindows, windowArea, c]);
        var q = Engine.TensorPermute(
            Engine.Reshape(qFlat, [numWindows, windowArea, _numHeads, _headDim]),
            [0, 2, 1, 3]);
        var k = Engine.TensorPermute(
            Engine.Reshape(kFlat, [numWindows, windowArea, _numHeads, _headDim]),
            [0, 2, 3, 1]);
        var v = Engine.TensorPermute(
            Engine.Reshape(vFlat, [numWindows, windowArea, _numHeads, _headDim]),
            [0, 2, 1, 3]);

        var scores = Engine.TensorMultiplyScalar(
            Engine.BatchMatMul(q, k), NumOps.FromDouble(_scale));

        // Gather the paper's learned relative-position bias table into
        // [1, heads, windowArea, windowArea] and broadcast across windows.
        var relativeBias = Engine.TensorGather(
            _relativePositionBiasTable, _relativePositionIndexTensor, axis: 0);
        relativeBias = Engine.Reshape(relativeBias, [windowArea, windowArea, _numHeads]);
        relativeBias = Engine.TensorPermute(relativeBias, [2, 0, 1]);
        relativeBias = Engine.Reshape(relativeBias, [1, _numHeads, windowArea, windowArea]);
        scores = Engine.TensorAdd(scores, relativeBias);

        var mask = CreateAttentionMask(
            batch, h, w, numWindowsH, numWindowsW, effectiveShift);
        if (mask is not null)
            scores = Engine.TensorAdd(scores, mask);

        var probabilities = Engine.Softmax(scores, axis: -1);
        var context = Engine.BatchMatMul(probabilities, v);
        context = Engine.TensorPermute(context, [0, 2, 1, 3]);
        var output = Engine.Reshape(context, [numWindows * windowArea, c]);

        // Batch output projection across ALL windows and tokens for correct backward
        var flatProjOut = _outProj.Forward(output);
        return Engine.Reshape(flatProjOut, [numWindows, windowArea, c]);
    }

    private Tensor<T>? CreateAttentionMask(
        int batch,
        int h,
        int w,
        int numWindowsH,
        int numWindowsW,
        int shift)
    {
        int paddedH = numWindowsH * _windowSize;
        int paddedW = numWindowsW * _windowSize;
        bool hasPadding = paddedH != h || paddedW != w;
        if (shift == 0 && !hasPadding) return null;

        var cacheKey = (batch, h, w, numWindowsH, numWindowsW, shift);
        if (_attentionMaskCache.TryGetValue(cacheKey, out var cachedMask))
            return cachedMask;

        int windowArea = _windowSize * _windowSize;
        int windowsPerBatch = numWindowsH * numWindowsW;
        T blocked = NumOps.FromDouble(-100.0);

        static int Region(int coordinate, int length, int windowSize, int shiftSize)
        {
            if (shiftSize == 0) return 0;
            if (coordinate < length - windowSize) return 0;
            if (coordinate < length - shiftSize) return 1;
            return 2;
        }

        // Region label of every padded pixel: Region(row) * 3 + Region(column), in 0..8.
        var rowRegion = new int[paddedH];
        for (int i = 0; i < paddedH; i++) rowRegion[i] = Region(i, paddedH, _windowSize, shift) * 3;
        var columnRegion = new int[paddedW];
        for (int j = 0; j < paddedW; j++) columnRegion[j] = Region(j, paddedW, _windowSize, shift);

        // The mask depends only on the grid, so it is computed here and now, outside any graph recording: recorded,
        // its integer ops became nodes of a training trace and the cast to T read their result back on the host
        // inside it, which a closure objective's plan refuses as an unreplayable host read.
        // It is also cached across calls (_attentionMaskCache), so it must not come from the inference arena: Predict
        // resets the arena between layers and on the next call, and a cached mask rented from it was overwritten by
        // later activations, so every Predict after the first one masked attention with garbage.
        Tensor<T> mask;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
        using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
        {
            var label = Engine.TensorAdd(
                new Tensor<int>(rowRegion, [paddedH, 1]),
                new Tensor<int>(columnRegion, [1, paddedW]));

            // A padding key (row >= h or column >= w) is always blocked: shift its label out of 0..8.
            var paddingRow = Engine.Reshape(
                Engine.TensorGreaterThan(Engine.TensorArange<int>(0, paddedH, 1), h - 1), [paddedH, 1]);
            var paddingColumn = Engine.Reshape(
                Engine.TensorGreaterThan(Engine.TensorArange<int>(0, paddedW, 1), w - 1), [1, paddedW]);
            var isPadding = Engine.TensorGreaterThan(Engine.TensorAdd(paddingRow, paddingColumn), 0);
            var keyLabel = Engine.TensorAdd(label, Engine.TensorMultiplyScalar(isPadding, 9));

            // [paddedH, paddedW] -> [windowsPerBatch, windowArea] in window-major, row-major-within-window order.
            Tensor<int> PerWindow(Tensor<int> grid) => Engine.Reshape(
                Engine.TensorPermute(Engine.Reshape(grid, [numWindowsH, _windowSize, numWindowsW, _windowSize]), [0, 2, 1, 3]),
                [windowsPerBatch, windowArea]);

            var queryLabels = Engine.Reshape(PerWindow(label), [windowsPerBatch, windowArea, 1]);
            var keyLabels = Engine.Reshape(PerWindow(keyLabel), [windowsPerBatch, 1, windowArea]);
            var differs = Engine.TensorNotEquals(Engine.TensorSubtract(queryLabels, keyLabels), 0);
            var windowMask = Engine.Reshape(
                Engine.TensorMultiplyScalar(differs.Cast<T>(), blocked),
                [1, windowsPerBatch, 1, windowArea, windowArea]);
            mask = Engine.Reshape(
                Engine.TensorTile(windowMask, [batch, 1, 1, 1, 1]),
                [batch * windowsPerBatch, 1, windowArea, windowArea]);
        }

        if (_attentionMaskCache.Count > 16) _attentionMaskCache.Clear();
        // The engine reuses the memory of a prediction's tensors afterwards, so the kept mask owns its values. Without the copy
        // the second prediction of a shifted window attended through whatever had been written there since.
        mask = new Tensor<T>(mask.ToArray(), mask.Shape.ToArray());
        _attentionMaskCache[cacheKey] = mask;
        return mask;
    }

    private Tensor<T> ApplyMLP(Tensor<T> x)
    {
        int batch = x.Shape[0];
        int seqLen = x.Shape[1];

        // Batch all tokens for correct Forward/Backward (single _lastInput)
        var flat = x.Reshape([batch * seqLen, _dim]);
        var hidden = _mlpFc1.Forward(flat);
        if (_exactGelu) hidden = ActivationHelper.ExactGelu(hidden, Engine);
        var flatOut = _mlpFc2.Forward(hidden);
        return flatOut.Reshape([batch, seqLen, _dim]);
    }

    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorAdd(a, b);
    }

    /// <summary>
    /// Stochastic depth (drop-path), as used by the Swin Transformer (Liu et al. 2021, following
    /// Huang et al. 2016). During training each sample's entire residual <paramref name="branch"/> is
    /// dropped with probability <c>_dropPathRate</c> and the survivors are scaled by <c>1/(1-rate)</c>
    /// so the expected contribution is preserved; at inference (or when the rate is 0) it is the
    /// identity. The per-sample keep/drop mask is applied with the tape-recorded
    /// <see cref="IEngine.TensorMultiply{T}"/> so the gradient flows back through it automatically
    /// (grad·mask), exactly like Dropout. The mask is constant w.r.t. the parameters, so the attention
    /// and MLP sub-layers see their gradients scaled by the same factor that scaled their forward output.
    /// </summary>
    private Tensor<T> DropPath(Tensor<T> branch, int batch)
    {
        if (_dropPathRate <= 0.0 || !IsTrainingMode)
            return branch;

        double keepProb = 1.0 - _dropPathRate;
        T scale = NumOps.FromDouble(1.0 / keepProb);

        int seqLen = branch.Shape[1];
        int dim = branch.Shape[2];
        // The mask is a per-step draw, so a compiled training plan refills it before every replay instead of
        // replaying the traced step's mask for the whole run.
        var mask = AiDotNet.Training.CompiledStepRandom<T>.Draw(new[] { batch, seqLen, dim },
            m => FillDropPathMask(m, batch, seqLen * dim, scale));
        return Engine.TensorMultiply(branch, mask);
    }

    // One keep/drop decision per sample: the whole branch survives or vanishes together. The seed is derived from
    // RandomSeed and a draw counter, so identically seeded models draw bit-identical masks at the same step (the
    // DropoutLayer determinism contract); with no seed a cryptographically secure generator is used. The counter
    // advances per fill, which is once per eager forward and once per compiled replay alike.
    // long (not ulong): .NET Framework 4.7.1 has no Interlocked.Increment(ref ulong) overload.
    private void FillDropPathMask(Tensor<T> mask, int batch, int perSample, T scale)
    {
        long counter = System.Threading.Interlocked.Increment(ref _dropPathForwardCounter);
        var rng = StochasticDrawSeed(unchecked((ulong)counter)) is int drawSeed
            ? RandomHelper.CreateSeededRandom(drawSeed)
            : RandomHelper.CreateSecureRandom();
        var span = mask.AsWritableSpan();
        for (int b = 0; b < batch; b++)
        {
            T v = rng.NextDouble() < _dropPathRate ? NumOps.Zero : scale;
            span.Slice(b * perSample, perSample).Fill(v);
        }
    }

    /// <summary>
    /// Emits the constructor-level settings that cannot be inferred from the layer's
    /// input/output shapes alone, so the deserializer can rebuild this block with the
    /// exact same configuration (and therefore the exact same per-sublayer parameter
    /// counts). Without these keys the reflection-driven deserialization fallback
    /// reconstructs the block with default head/window/MLP settings, producing a
    /// different ParameterCount than was serialized and throwing in SetParameters.
    /// </summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        // dim is recoverable from the input shape, but persist it too so the
        // metadata-match scorer locks onto the intended constructor unambiguously.
        metadata["Dim"] = _dim.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["NumHeads"] = _numHeads.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["WindowSize"] = _windowSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["ShiftSize"] = _shiftSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["MlpRatio"] = _mlpRatio.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["DropPathRate"] = _dropPathRate.ToString("R", System.Globalization.CultureInfo.InvariantCulture);
        metadata["ExactGelu"] = _exactGelu.ToString();
        metadata["InputHeight"] = InputHeight.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["InputWidth"] = InputWidth.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }

    /// <inheritdoc/>
    public override void ClearGradients()
    {
        base.ClearGradients();
        _norm1.ClearGradients(); _norm2.ClearGradients();
        _qkvProj.ClearGradients(); _outProj.ClearGradients();
        _mlpFc1.ClearGradients(); _mlpFc2.ClearGradients();
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        _norm1.ResetState();
        _norm2.ResetState();
        _qkvProj.ResetState();
        _outProj.ResetState();
        _mlpFc1.ResetState();
        _mlpFc2.ResetState();
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        _norm1.UpdateParameters(learningRate);
        _norm2.UpdateParameters(learningRate);
        _qkvProj.UpdateParameters(learningRate);
        _outProj.UpdateParameters(learningRate);
        _mlpFc1.UpdateParameters(learningRate);
        _mlpFc2.UpdateParameters(learningRate);

        // Update relative position bias table (simplified gradient descent)
        // In a full implementation, this would use stored gradients
    }

}

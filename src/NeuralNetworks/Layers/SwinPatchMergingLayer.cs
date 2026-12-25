using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Patch merging layer for Swin Transformer that performs downsampling between stages.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This layer merges 2x2 neighboring patches into a single patch, reducing spatial
/// resolution by half while doubling the channel dimension. This creates the hierarchical
/// structure characteristic of Swin Transformer.
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of this like pooling in CNNs, but instead of taking
/// max or average, we concatenate 4 neighboring patches together (2x2 grid) and then
/// use a linear layer to reduce the combined channels. This lets the network process
/// information at multiple scales.
/// </para>
/// <para>
/// Reference: Liu et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows", ICCV 2021
/// </para>
/// </remarks>
[LayerCategory(LayerCategory.Transformer)]
[LayerTask(LayerTask.DownSampling)]
[LayerTask(LayerTask.SpatialProcessing)]
[LayerProperty(NormalizesInput = true, IsTrainable = true, ChangesShape = true, TestInputShape = "1, 16, 8", TestConstructorArgs = "8")]
// Roles straight from ForwardTraced, which reads batch = Shape[0], seqLen = Shape[1], dim = Shape[2]
// and from the summary on that method - "[batch, seqLen, dim] where seqLen = H*W". The sequence axis is
// Time rather than Height/Width because that is how the tensor is actually laid out here: the 2D patch
// grid has already been flattened into one token axis; h and w come from the constructor's grid (or a square
// map) rather than from separate axes.
//
// Rank 3 only, and batch is NOT optional: the three Shape[...] reads above are unconditional, so a
// rank-2 input would throw rather than be treated as unbatched.
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class SwinPatchMergingLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputDim;
    private readonly int _outputDim;

    /// <summary>
    /// Linear reduction layer that projects concatenated patches to output dimension.
    /// Input: 4 * inputDim (concatenated 2x2 patches), Output: 2 * inputDim
    /// </summary>
    /// <remarks>
    /// Both children are built with their output size alone, so both stayed shape-deferred and
    /// ParameterCount -- which does not materialize -- reported 0. What GetParameters produced
    /// instead was worse than a missing count: with nothing declared, the base sized the children by
    /// CHAINING them in registration order, so reduction was built from this layer's own 8-wide
    /// input and norm from reduction's 16-wide output, for 176 values. The forward feeds both the
    /// 4x-concatenated tensor, and norm runs BEFORE reduction, so the real block is 576 values (592 while the reduction still carried a bias) and
    /// every one of those 176 had the wrong shape. Declaring the width states what the doc comments
    /// above already say.
    /// </remarks>
    [SubLayerInput("_inputDim * 4")]
    private readonly DenseLayer<T> _reduction;

    /// <summary>
    /// Layer normalization applied before reduction.
    /// </summary>
    [SubLayerInput("_inputDim * 4")]
    private readonly LayerNormalizationLayer<T> _norm;

    /// <summary>The LayerNorm over the concatenated patches (reference <c>norm</c>).</summary>
    internal LayerNormalizationLayer<T> Norm => _norm;

    /// <summary>The bias-free 4C → 2C reduction (reference <c>reduction</c>).</summary>
    internal DenseLayer<T> Reduction => _reduction;

    // Cached values for backward pass
    private int _cachedBatch;
    private int _cachedH;
    private int _cachedW;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>Height of the token map the merge reads; 0 when only square maps are accepted.</summary>
    public int InputHeight { get; }

    /// <summary>Width of the token map the merge reads; 0 when only square maps are accepted.</summary>
    public int InputWidth { get; }

    /// <summary>Persists the grid so a deserialized merge reads the same token map.</summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["InputDim"] = _inputDim.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["InputHeight"] = InputHeight.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["InputWidth"] = InputWidth.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }

    /// <summary>
    /// Creates a new Swin patch merging layer.
    /// </summary>
    /// <param name="inputDim">Input channel dimension.</param>
    /// <param name="inputHeight">Height of the row-major token map (transformers <c>input_dimensions</c>). 0 with
    /// <paramref name="inputWidth"/> 0 accepts only square maps; a non-square token count then throws instead of
    /// guessing a factorization.</param>
    /// <param name="inputWidth">Width of the token map; see <paramref name="inputHeight"/>.</param>
    /// <exception cref="ArgumentException">Thrown if inputDim is not positive.</exception>
    public SwinPatchMergingLayer(int inputDim, int inputHeight = 0, int inputWidth = 0)
        : base([inputDim], [inputDim * 2])
    {
        SwinTokenGrid.Validate(inputHeight, inputWidth);
        InputHeight = inputHeight;
        InputWidth = inputWidth;
        if (inputDim <= 0)
            throw new ArgumentException("Input dimension must be positive.", nameof(inputDim));

        _inputDim = inputDim;
        _outputDim = inputDim * 2;

        // Layer normalization over concatenated dimension (4 * inputDim)
        _norm = new LayerNormalizationLayer<T>();

        // Linear reduction: 4 * inputDim -> 2 * inputDim, WITHOUT a bias. The reference PatchMerging
        // (Liu et al. 2021, microsoft/Swin-Transformer, and every Swin derivative such as HTS-AT) declares
        // nn.Linear(4 * dim, 2 * dim, bias=False); the reduction follows a LayerNorm whose beta already
        // supplies the offset, so a bias here is a redundant parameter the published checkpoints do not have.
        _reduction = new DenseLayer<T>(_outputDim, biasMode: BiasMode.Never);

        RegisterSubLayer(_reduction);
        RegisterSubLayer(_norm);
    }

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Hand-written because the sequence axis shrinks. From <c>ForwardTraced</c>: an odd side is padded by one
    /// zero row or column, so <c>newH = (h + 1) / 2</c>, <c>newW = (w + 1) / 2</c>, <c>newSeqLen = newH * newW</c>.
    /// With a constructor grid the token count is fixed, so the output length is the constant
    /// <c>Fixed(newH * newW)</c> (exact for odd sides too). Without one the map is square, and
    /// <c>Scaled(Time, 1, 4)</c> is exact for every even side; its refusal to divide unevenly marks the odd squares,
    /// whose padded length the ratio cannot express.
    /// </para>
    /// <para>
    /// The feature axis is <c>Fixed(_outputDim)</c>, not <c>Scaled(Features, 2)</c>, even though
    /// <c>_outputDim == _inputDim * 2</c> by construction. The width is produced by
    /// <c>_reduction</c>, a <c>DenseLayer&lt;T&gt;(_outputDim)</c>, which projects to that size
    /// whatever the incoming width happens to be - so the constant is the real claim, and the
    /// doubling is only how that constant was chosen.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 3 || _outputDim <= 0) return null;

        var time = InputHeight > 0
            ? AxisRelation.Fixed(((InputHeight + 1) / 2) * ((InputWidth + 1) / 2))
            : AxisRelation.Scaled(TensorAxis.Time, 1, 4);
        return new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, time),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputDim)),
        };
    }

    /// <summary>
    /// Performs the forward pass, merging 2x2 patches.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch, seqLen, dim] where seqLen = H*W.</param>
    /// <returns>Output tensor of shape [batch, ceil(H/2) * ceil(W/2), dim*2].</returns>
    /// <exception cref="ArgumentException">Thrown if the sequence does not match the layer's token map.</exception>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int batch = input.Shape[0];
        int seqLen = input.Shape[1];
        int dim = input.Shape[2];

        // The real grid: the one the merge was built for, or a square map (a guessed factorization read an
        // 8 x 12 map as 12 x 8).
        var (h, w) = SwinTokenGrid.Resolve(seqLen, InputHeight, InputWidth, nameof(SwinPatchMergingLayer<T>));

        // An odd side is padded with one zero row (bottom) or column (right) before the 2 x 2 merge, as the Swin
        // backbones of the detection and segmentation reference code do (Mask2Former's D2SwinTransformer
        // PatchMerging: F.pad(x, (0, 0, 0, W % 2, 0, H % 2)); transformers SwinPatchMerging.maybe_pad), so a
        // 2 x 3 map merges to 1 x 2. The padded zeros pass through the merge's LayerNorm like any other input.
        if (h % 2 != 0 || w % 2 != 0)
        {
            var grid = Engine.Reshape(input, [batch, h, w, dim]);
            grid = Engine.PadNd(grid, [0, 0, 0, w % 2, 0, h % 2], AiDotNet.Tensors.Engines.PadMode.Constant, NumOps.Zero);
            h += h % 2;
            w += w % 2;
            input = Engine.Reshape(grid, [batch, h * w, dim]);
        }

        _cachedBatch = batch;
        _cachedH = h;
        _cachedW = w;

        int newH = h / 2;
        int newW = w / 2;
        int newSeqLen = newH * newW;

        // Gather the four interleaved spatial grids and concatenate their
        // channels. TensorGather/TensorConcatenate are tape-tracked; a manual
        // element copy here would detach the reduction branch in compiled
        // training and prevent gradients from reaching the preceding stage.
        //
        // The channel order is the reference's: x0 = x[0::2, 0::2], x1 = x[1::2, 0::2],
        // x2 = x[0::2, 1::2], x3 = x[1::2, 1::2], concatenated as [x0, x1, x2, x3]. It used to be
        // [x0, x2, x1, x3], which trains identically from a random start but scrambles the reduction
        // weights of any published Swin / HTS-AT checkpoint: its column blocks 1 and 2 would read the
        // wrong neighbours.
        var corners = CornerIndices(h, w);

        var merged = Engine.TensorConcatenate(
            [
                Engine.TensorGather(input, corners.TopLeft, axis: 1),
                Engine.TensorGather(input, corners.BottomLeft, axis: 1),
                Engine.TensorGather(input, corners.TopRight, axis: 1),
                Engine.TensorGather(input, corners.BottomRight, axis: 1)
            ],
            axis: 2);

        // Apply layer normalization
        var normalized = _norm.Forward(merged);

        // Apply linear reduction: [batch*newSeqLen, 4*dim] -> [batch*newSeqLen, 2*dim]
        // Batch all tokens into a single matmul for correctness (single _lastInput for backward)
        var flatNorm = Engine.Reshape(normalized, [batch * newSeqLen, dim * 4]);
        var flatOut = _reduction.Forward(flatNorm);
        var output = Engine.Reshape(flatOut, [batch, newSeqLen, _outputDim]);

        return output;
    }

    // The gather indices of the last grid size. They depend only on the grid, so they are host tensors built once.
    private readonly object _cornerLock = new object();
    private CornerIndexSet? _corners;

    private sealed class CornerIndexSet
    {
        public CornerIndexSet(int height, int width, Tensor<int> topLeft, Tensor<int> topRight, Tensor<int> bottomLeft,
            Tensor<int> bottomRight)
        {
            Height = height;
            Width = width;
            TopLeft = topLeft;
            TopRight = topRight;
            BottomLeft = bottomLeft;
            BottomRight = bottomRight;
        }

        public int Height { get; }
        public int Width { get; }
        public Tensor<int> TopLeft { get; }
        public Tensor<int> TopRight { get; }
        public Tensor<int> BottomLeft { get; }
        public Tensor<int> BottomRight { get; }
    }

    /// <summary>
    /// The token positions of the four corners of every 2 x 2 patch: <c>topLeft[i * newW + j] = (2i) * w + 2j</c>, and
    /// the other three at offsets +1, +w and +w+1.
    /// </summary>
    /// <remarks>
    /// Host tensors, not engine arithmetic on <c>Tensor&lt;int&gt;</c> inside the forward. A compiled training trace
    /// records such arithmetic as integer nodes that the gather does not depend on, so the plan's first step gathered
    /// through indices that had not been computed yet (all zero: every merged token was token 0) and only its replays
    /// read the right ones. AiDotNet.Tensors' capture contract is that gather indices are computed before the graph
    /// is recorded (<c>TensorIndexSelect</c> refuses indices "produced inside the same graph"); the Swin block's
    /// window gathers already follow it.
    /// </remarks>
    private CornerIndexSet CornerIndices(int h, int w)
    {
        lock (_cornerLock)
        {
            if (_corners is { } cached && cached.Height == h && cached.Width == w)
                return cached;

            int newH = h / 2, newW = w / 2;
            var topLeft = new int[newH * newW];
            var topRight = new int[topLeft.Length];
            var bottomLeft = new int[topLeft.Length];
            var bottomRight = new int[topLeft.Length];
            for (int i = 0; i < newH; i++)
            {
                for (int j = 0; j < newW; j++)
                {
                    int at = i * newW + j, corner = 2 * i * w + 2 * j;
                    topLeft[at] = corner;
                    topRight[at] = corner + 1;
                    bottomLeft[at] = corner + w;
                    bottomRight[at] = corner + w + 1;
                }
            }

            var shape = new[] { topLeft.Length };
            var built = new CornerIndexSet(h, w, new Tensor<int>(topLeft, shape), new Tensor<int>(topRight, shape),
                new Tensor<int>(bottomLeft, shape), new Tensor<int>(bottomRight, shape));
            _corners = built;
            return built;
        }
    }


    /// <inheritdoc/>
    public override void ClearGradients()
    {
        base.ClearGradients();
        _reduction.ClearGradients();
        _norm.ClearGradients();
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        _norm.ResetState();
        _reduction.ResetState();
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        _norm.UpdateParameters(learningRate);
        _reduction.UpdateParameters(learningRate);
    }

    /// <inheritdoc />
}

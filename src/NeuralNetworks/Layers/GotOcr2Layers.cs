using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.ComputerVision;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The SAM ViTDet image encoder that GOT-OCR2 uses (Kirillov et al. 2023; Wei et al. 2024; HF
/// <c>GotOcr2VisionEncoder</c>).
/// </summary>
/// <remarks>
/// <list type="bullet">
/// <item>A <c>patchSize</c>-stride patch convolution, then an absolute position table.</item>
/// <item>Pre-LN blocks <c>x += attn(LN x); x += MLP(LN x)</c>. Attention is windowed, except in every
/// <c>globalEvery</c>-th block, which attends over the whole grid. For ViTDet-B that is blocks 2, 5, 8 and
/// 11.</item>
/// <item>Each block adds decomposed relative positions (Li et al. 2022, MViTv2). The bias between query
/// (qh, qw) and key (kh, kw) is <c>q . Rh[qh - kh] + q . Rw[qw - kw]</c>, using the unscaled query.</item>
/// <item>A neck of conv1x1, LN2d, conv3x3, LN2d down to <c>neckChannels</c>, with bias-free convolutions.</item>
/// </list>
/// The position and relative tables start at zero, as the reference initialises them.
/// </remarks>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 3, Cost = ComputeCost.High, TestInputShape = "3, 32, 32", TestConstructorArgs = "32, 8, 8, 2, 2, 16, 2, 2, 4")]
[TensorLayout(TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output, Note = "The neck's map at the patch stride.")]
[AutoParameters]
public partial class SamViTDetEncoderLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _imageSize;
    private readonly int _patchSize;
    private readonly int _dim;
    private readonly int _numLayers;
    private readonly int _numHeads;
    private readonly int _mlpDim;
    private readonly int _windowSize;
    private readonly int _globalEvery;
    private readonly int _neckChannels;
    private readonly int _grid;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _absolutePositions;

    // Relative tables, one slice per block: windowed blocks [windowLayers, 2*window - 1, headDim], global blocks
    // [globalLayers, 2*grid - 1, headDim].
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _relativeWindowHeight;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _relativeWindowWidth;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _relativeGlobalHeight;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _relativeGlobalWidth;

    private readonly ConvolutionalLayer<T> _patchEmbedding;
    [SubLayerInput("_dim")] private readonly List<LayerNormalizationLayer<T>> _norm1 = new();
    [SubLayerInput("_dim")] private readonly List<DenseLayer<T>> _qkv = new();
    [SubLayerInput("_dim")] private readonly List<DenseLayer<T>> _proj = new();
    [SubLayerInput("_dim")] private readonly List<LayerNormalizationLayer<T>> _norm2 = new();
    [SubLayerInput("_dim")] private readonly List<DenseLayer<T>> _fc1 = new();
    [SubLayerInput("_mlpDim")] private readonly List<DenseLayer<T>> _fc2 = new();
    private readonly ConvolutionalLayer<T> _neckConv1;
    private readonly LayerNormalizationLayer<T> _neckNorm1;
    private readonly ConvolutionalLayer<T> _neckConv2;
    private readonly LayerNormalizationLayer<T> _neckNorm2;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    public SamViTDetEncoderLayer([LayerState] int imageSize, [LayerState] int patchSize, [LayerState] int dim,
        [LayerState] int numLayers, [LayerState] int numHeads, [LayerState] int mlpDim, [LayerState] int windowSize,
        [LayerState] int globalEvery, [LayerState] int neckChannels)
        : base(new[] { 3, imageSize, imageSize }, new[] { neckChannels, imageSize / patchSize, imageSize / patchSize })
    {
        if (patchSize <= 0 || imageSize <= 0 || imageSize % patchSize != 0)
            throw new ArgumentException($"imageSize ({imageSize}) must be a positive multiple of patchSize ({patchSize}).", nameof(patchSize));
        if (dim <= 0 || numHeads <= 0 || dim % numHeads != 0)
            throw new ArgumentException($"dim ({dim}) must be a positive multiple of numHeads ({numHeads}).", nameof(numHeads));
        if (numLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numLayers));
        if (mlpDim <= 0) throw new ArgumentOutOfRangeException(nameof(mlpDim));
        if (windowSize <= 0) throw new ArgumentOutOfRangeException(nameof(windowSize));
        if (globalEvery < 2 || globalEvery > numLayers) throw new ArgumentOutOfRangeException(nameof(globalEvery));
        if (neckChannels <= 0) throw new ArgumentOutOfRangeException(nameof(neckChannels));
        _imageSize = imageSize;
        _patchSize = patchSize;
        _dim = dim;
        _numLayers = numLayers;
        _numHeads = numHeads;
        _mlpDim = mlpDim;
        _windowSize = windowSize;
        _globalEvery = globalEvery;
        _neckChannels = neckChannels;
        _grid = imageSize / patchSize;

        int headDim = dim / numHeads;
        _absolutePositions = new Tensor<T>(new[] { _grid * _grid, dim });
        RegisterTrainableParameter(_absolutePositions, PersistentTensorRole.Weights);
        var identity = (IActivationFunction<T>)new IdentityActivation<T>();
        int globalLayers = numLayers / globalEvery, windowLayers = numLayers - globalLayers;
        _relativeWindowHeight = new Tensor<T>(new[] { windowLayers, (2 * windowSize) - 1, headDim });
        _relativeWindowWidth = new Tensor<T>(new[] { windowLayers, (2 * windowSize) - 1, headDim });
        _relativeGlobalHeight = new Tensor<T>(new[] { globalLayers, (2 * _grid) - 1, headDim });
        _relativeGlobalWidth = new Tensor<T>(new[] { globalLayers, (2 * _grid) - 1, headDim });
        RegisterTrainableParameter(_relativeWindowHeight, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_relativeWindowWidth, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_relativeGlobalHeight, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_relativeGlobalWidth, PersistentTensorRole.Weights);
        _patchEmbedding = ConvolutionalLayer<T>.WithInputDepth(3, dim, patchSize, patchSize, activationFunction: identity);
        for (int i = 0; i < numLayers; i++)
        {
            _norm1.Add(new LayerNormalizationLayer<T>(dim, 1e-6));
            _qkv.Add(new DenseLayer<T>(3 * dim, identity));
            _proj.Add(new DenseLayer<T>(dim, identity));
            _norm2.Add(new LayerNormalizationLayer<T>(dim, 1e-6));
            _fc1.Add(new DenseLayer<T>(mlpDim, identity));
            _fc2.Add(new DenseLayer<T>(dim, identity));
        }
        _neckConv1 = ConvolutionalLayer<T>.WithInputDepth(dim, neckChannels, 1, 1, activationFunction: identity, biasMode: BiasMode.Never);
        _neckNorm1 = new LayerNormalizationLayer<T>(neckChannels, 1e-6);
        _neckConv2 = ConvolutionalLayer<T>.WithInputDepth(neckChannels, neckChannels, 3, 1, padding: 1, activationFunction: identity, biasMode: BiasMode.Never);
        _neckNorm2 = new LayerNormalizationLayer<T>(neckChannels, 1e-6);
        foreach (var layer in SubLayers()) RegisterSubLayer(layer);
    }

    private bool IsGlobal(int layer) => (layer + 1) % _globalEvery == 0;

    // The block's row in the tables of its kind.
    private int Slot(int layer) => IsGlobal(layer) ? ((layer + 1) / _globalEvery) - 1 : layer - ((layer + 1) / _globalEvery);

    /// <summary>Block <paramref name="layer"/>'s height or width table <c>[2S - 1, headDim]</c>.</summary>
    private Tensor<T> RelativeTable(int layer, bool height)
    {
        bool global = IsGlobal(layer);
        int slot = Slot(layer);
        var table = global ? (height ? _relativeGlobalHeight : _relativeGlobalWidth) : (height ? _relativeWindowHeight : _relativeWindowWidth);
        int rows = table.Shape[1], hd = table.Shape[2];
        return Engine.Reshape(Engine.TensorSlice(table, new[] { slot, 0, 0 }, new[] { 1, rows, hd }), new[] { rows, hd });
    }

    /// <summary>Side of the output map.</summary>
    public int Grid => _grid;

    /// <summary>Channels of the output map.</summary>
    public int NeckChannels => _neckChannels;

    private IEnumerable<LayerBase<T>> SubLayers()
    {
        yield return _patchEmbedding;
        for (int i = 0; i < _numLayers; i++)
        {
            yield return _norm1[i]; yield return _qkv[i]; yield return _proj[i];
            yield return _norm2[i]; yield return _fc1[i]; yield return _fc2[i];
        }
        yield return _neckConv1;
        yield return _neckNorm1;
        yield return _neckConv2;
        yield return _neckNorm2;
    }

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank is 3 or 4
        ? new[]
        {
            new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(_neckChannels)),
            new OutputAxisContract(TensorAxis.Height, AxisRelation.Fixed(_grid)),
            new OutputAxisContract(TensorAxis.Width, AxisRelation.Fixed(_grid)),
        }
        : null;

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var image = input.Rank == 3 ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] }) : input;
        if (image.Rank != 4 || image.Shape[0] != 1 || image.Shape[1] != 3 || image.Shape[2] != _imageSize || image.Shape[3] != _imageSize)
            throw new ArgumentException(
                $"SamViTDetEncoderLayer expects one image of shape [3, {_imageSize}, {_imageSize}]; got shape [{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));
        var x = Tokens(_patchEmbedding.Forward(image));
        x = Engine.TensorAdd(x, _absolutePositions);
        for (int i = 0; i < _numLayers; i++)
        {
            x = Engine.TensorAdd(x, Attention(i, _norm1[i].Forward(x)));
            x = Engine.TensorAdd(x, _fc2[i].Forward(ActivationHelper.ExactGelu(_fc1[i].Forward(_norm2[i].Forward(x)), Engine)));
        }
        var map = Map(x, _dim);
        map = Map(_neckNorm1.Forward(Tokens(_neckConv1.Forward(map))), _neckChannels);
        map = Map(_neckNorm2.Forward(Tokens(_neckConv2.Forward(map))), _neckChannels);
        return Engine.Reshape(map, new[] { _neckChannels, _grid, _grid });
    }

    /// <summary>Block <paramref name="layer"/>'s attention over row-major tokens <c>[grid^2, dim]</c>.</summary>
    internal Tensor<T> Attention(int layer, Tensor<T> x)
    {
        bool global = IsGlobal(layer);
        int side = global ? _grid : _windowSize, perWindow = side * side, headDim = _dim / _numHeads;
        int windows = 1;
        int[]? inverse = null;
        var rows = x;
        if (!global)
        {
            var (gather, back, count) = WindowPartition.Indices(_grid, _grid, side);
            rows = WindowPartition.Partition(x, gather);
            inverse = back;
            windows = count;
        }
        int batch = windows * _numHeads;
        var qkv = Engine.Reshape(_qkv[layer].Forward(rows), new[] { windows, perWindow, 3, _numHeads, headDim });
        qkv = Engine.Reshape(Engine.TensorPermute(qkv, new[] { 2, 0, 3, 1, 4 }), new[] { 3, batch, perWindow, headDim });
        Tensor<T> Part(int i) => Engine.Reshape(
            Engine.TensorSlice(qkv, new[] { i, 0, 0, 0 }, new[] { 1, batch, perWindow, headDim }), new[] { batch, perWindow, headDim });
        var q = Part(0);
        var k = Part(1);
        var v = Part(2);
        var scores = Engine.TensorBatchMatMul<T>(
            Engine.TensorMultiplyScalar(q, NumOps.FromDouble(Math.Pow(headDim, -0.5))), Engine.TensorPermute(k, new[] { 0, 2, 1 }));
        scores = Engine.TensorAdd(scores, RelativeBias(layer, q, side, batch));
        var context = Engine.TensorBatchMatMul<T>(Engine.TensorSoftmax(scores, 2), v);              // [B', S^2, hd]
        context = Engine.TensorPermute(Engine.Reshape(context, new[] { windows, _numHeads, perWindow, headDim }), new[] { 0, 2, 1, 3 });
        var projected = _proj[layer].Forward(Engine.Reshape(context, new[] { windows * perWindow, _dim }));
        return inverse is null ? projected : WindowPartition.Merge(projected, inverse);
    }

    /// <summary>
    /// The decomposed relative-position bias <c>[B', S^2, S^2]</c> for queries <c>[B', S^2, hd]</c>. It is
    /// <c>q . Rh[qh - kh + S - 1]</c> summed over key columns plus <c>q . Rw[qw - kw + S - 1]</c> summed over key rows.
    /// </summary>
    internal Tensor<T> RelativeBias(int layer, Tensor<T> q, int side, int batch)
    {
        int s = side, hd = q.Shape[2];
        var index = new int[s * s];
        for (int a = 0; a < s; a++)
            for (int b = 0; b < s; b++) index[(a * s) + b] = a - b + s - 1;
        var rh = Engine.Reshape(CvTensorOps<T>.Select(RelativeTable(layer, true), index, 0), new[] { s, s, hd });   // [qh, kh, hd]
        var rw = Engine.Reshape(CvTensorOps<T>.Select(RelativeTable(layer, false), index, 0), new[] { s, s, hd });  // [qw, kw, hd]

        var grid = Engine.Reshape(q, new[] { batch, s, s, hd });                                                // [B', qh, qw, hd]
        // rel_h[b, qh, qw, kh] = q[b, qh, qw] . rh[qh, kh]: batch over qh.
        var byRow = Engine.Reshape(Engine.TensorPermute(grid, new[] { 1, 0, 2, 3 }), new[] { s, batch * s, hd });
        var relH = Engine.TensorBatchMatMul<T>(byRow, Engine.TensorPermute(rh, new[] { 0, 2, 1 }));            // [qh, B'*qw, kh]
        relH = Engine.TensorPermute(Engine.Reshape(relH, new[] { s, batch, s, s }), new[] { 1, 0, 2, 3 });      // [B', qh, qw, kh]
        // rel_w[b, qh, qw, kw] = q[b, qh, qw] . rw[qw, kw]: batch over qw.
        var byColumn = Engine.Reshape(Engine.TensorPermute(grid, new[] { 2, 0, 1, 3 }), new[] { s, batch * s, hd });
        var relW = Engine.TensorBatchMatMul<T>(byColumn, Engine.TensorPermute(rw, new[] { 0, 2, 1 }));         // [qw, B'*qh, kw]
        relW = Engine.TensorPermute(Engine.Reshape(relW, new[] { s, batch, s, s }), new[] { 1, 2, 0, 3 });      // [B', qh, qw, kw]

        // Spread each term over the other key axis with a 0/1 expansion: key k = kh * S + kw.
        // expandRow[kh, kh * S + kw] = 1 repeats each identity column S times; expandColumn[kw, kh * S + kw] = 1
        // tiles the identity S times along the key axis.
        var identity = Engine.TensorEye<T>(s);
        var expandRow = Engine.TensorRepeatInterleave(identity, s, 1);
        var expandColumn = Engine.TensorTile(identity, new[] { 1, s });
        var bias = Engine.TensorAdd(
            Engine.TensorMatMul(Engine.Reshape(relH, new[] { batch * s * s, s }), expandRow),
            Engine.TensorMatMul(Engine.Reshape(relW, new[] { batch * s * s, s }), expandColumn));
        return Engine.Reshape(bias, new[] { batch, s * s, s * s });
    }

    private Tensor<T> Tokens(Tensor<T> map)
    {
        int c = map.Shape[1], h = map.Shape[2], w = map.Shape[3];
        return Engine.TensorPermute(Engine.Reshape(map, new[] { c, h * w }), new[] { 1, 0 });
    }

    private Tensor<T> Map(Tensor<T> tokens, int channels) =>
        Engine.Reshape(Engine.TensorPermute(tokens, new[] { 1, 0 }), new[] { 1, channels, _grid, _grid });

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["ImageSize"] = _imageSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["PatchSize"] = _patchSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["Dim"] = _dim.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["NumLayers"] = _numLayers.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["NumHeads"] = _numHeads.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["MlpDim"] = _mlpDim.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["WindowSize"] = _windowSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["GlobalEvery"] = _globalEvery.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["NeckChannels"] = _neckChannels.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }

    /// <summary>Loads the encoder's tensors, named as in Hugging Face's <c>GotOcr2VisionEncoder</c>.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        int headDim = _dim / _numHeads;
        void Dense(DenseLayer<T> layer, string name, int inputs, int outputs) =>
            TorchParameters.Linear(Engine, layer, inputs, outputs, source, name + ".weight", name + ".bias");
        void Norm(LayerNormalizationLayer<T> layer, string name) =>
            TorchParameters.LayerNorm(Engine, layer, source, name + ".weight", name + ".bias");
        TorchParameters.Conv2d(_patchEmbedding, source, "patch_embed.projection.weight", new[] { _dim, 3, _patchSize, _patchSize },
            "patch_embed.projection.bias");
        source.CopyTo("pos_embed", new[] { 1, _grid, _grid, _dim }, _absolutePositions);
        for (int i = 0; i < _numLayers; i++)
        {
            string name = $"layers.{i}.";
            Norm(_norm1[i], name + "layer_norm1");
            Dense(_qkv[i], name + "attn.qkv", _dim, 3 * _dim);
            Dense(_proj[i], name + "attn.proj", _dim, _dim);
            bool global = IsGlobal(i);
            int rows = (2 * (global ? _grid : _windowSize)) - 1, slot = Slot(i);
            source.CopyTo(name + "attn.rel_pos_h", new[] { rows, headDim }, global ? _relativeGlobalHeight : _relativeWindowHeight, slot * rows * headDim);
            source.CopyTo(name + "attn.rel_pos_w", new[] { rows, headDim }, global ? _relativeGlobalWidth : _relativeWindowWidth, slot * rows * headDim);
            Norm(_norm2[i], name + "layer_norm2");
            Dense(_fc1[i], name + "mlp.lin1", _dim, _mlpDim);
            Dense(_fc2[i], name + "mlp.lin2", _mlpDim, _dim);
        }
        TorchParameters.Conv2d(_neckConv1, source, "neck.conv1.weight", new[] { _neckChannels, _dim, 1, 1 }, null);
        Norm(_neckNorm1, "neck.layer_norm1");
        TorchParameters.Conv2d(_neckConv2, source, "neck.conv2.weight", new[] { _neckChannels, _neckChannels, 3, 3 }, null);
        Norm(_neckNorm2, "neck.layer_norm2");
        foreach (var table in new[] { _absolutePositions, _relativeWindowHeight, _relativeWindowWidth, _relativeGlobalHeight, _relativeGlobalWidth })
            Engine.InvalidatePersistentTensor(table);
    }

    /// <inheritdoc />
    public override void ResetState() { foreach (var layer in SubLayers()) layer.ResetState(); }
}

/// <summary>
/// GOT-OCR2's vision-to-language projector (HF <c>GotOcr2MultiModalProjector</c>). Two bias-free stride-2 3x3
/// convolutions (C to 2C, then 2C to <c>textDim</c>) cut the map 4x per side. The tokens are then flattened and
/// pass a linear layer. ViTDet-B's 64x64x256 neck output becomes 256 tokens.
/// </summary>
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 3, Cost = ComputeCost.Medium, TestInputShape = "4, 8, 8", TestConstructorArgs = "4, 6, 8")]
[TensorLayout(TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output, Note = "One token per position of the 4x-downsampled map.")]
[AutoParameters]
public partial class GotOcr2ProjectorLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _visionChannels;
    private readonly int _textDim;
    private readonly int _grid;

    private readonly ConvolutionalLayer<T> _down1;
    private readonly ConvolutionalLayer<T> _down2;
    [SubLayerInput("_textDim")] private readonly DenseLayer<T> _projection;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    public GotOcr2ProjectorLayer([LayerState] int visionChannels, [LayerState] int textDim, [LayerState] int grid)
        : base(new[] { visionChannels, grid, grid }, new[] { (grid / 4) * (grid / 4), textDim })
    {
        if (visionChannels <= 0) throw new ArgumentOutOfRangeException(nameof(visionChannels));
        if (textDim <= 0) throw new ArgumentOutOfRangeException(nameof(textDim));
        if (grid <= 0 || grid % 4 != 0)
            throw new ArgumentException($"grid ({grid}) must be a positive multiple of 4: the projector halves it twice.", nameof(grid));
        _visionChannels = visionChannels;
        _textDim = textDim;
        _grid = grid;
        var identity = (IActivationFunction<T>)new IdentityActivation<T>();
        _down1 = ConvolutionalLayer<T>.WithInputDepth(visionChannels, 2 * visionChannels, 3, 2, padding: 1, activationFunction: identity, biasMode: BiasMode.Never);
        _down2 = ConvolutionalLayer<T>.WithInputDepth(2 * visionChannels, textDim, 3, 2, padding: 1, activationFunction: identity, biasMode: BiasMode.Never);
        _projection = new DenseLayer<T>(textDim, identity);
        RegisterSubLayer(_down1);
        RegisterSubLayer(_down2);
        RegisterSubLayer(_projection);
    }

    /// <summary>Number of image tokens produced.</summary>
    public int TokenCount => (_grid / 4) * (_grid / 4);

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank is 3 or 4
        ? new[]
        {
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Fixed(TokenCount)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_textDim)),
        }
        : null;

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var map = input.Rank == 3 ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] }) : input;
        if (map.Rank != 4 || map.Shape[0] != 1 || map.Shape[1] != _visionChannels || map.Shape[2] != _grid || map.Shape[3] != _grid)
            throw new ArgumentException(
                $"GotOcr2ProjectorLayer expects a map of shape [{_visionChannels}, {_grid}, {_grid}]; got shape [{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));
        var reduced = _down2.Forward(_down1.Forward(map));                                                 // [1, D, g/4, g/4]
        int n = TokenCount;
        var tokens = Engine.TensorPermute(Engine.Reshape(reduced, new[] { _textDim, n }), new[] { 1, 0 }); // [N, D]
        return _projection.Forward(tokens);
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["VisionChannels"] = _visionChannels.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["TextDim"] = _textDim.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["Grid"] = _grid.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }

    /// <summary>Loads the projector's tensors, named as in Hugging Face's <c>GotOcr2MultiModalProjector</c>.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        TorchParameters.Conv2d(_down1, source, "conv_upsampler1.weight", new[] { 2 * _visionChannels, _visionChannels, 3, 3 }, null);
        TorchParameters.Conv2d(_down2, source, "conv_upsampler2.weight", new[] { _textDim, 2 * _visionChannels, 3, 3 }, null);
        TorchParameters.Linear(Engine, _projection, _textDim, _textDim, source, "multimodal_projector.weight", "multimodal_projector.bias");
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _down1.ResetState();
        _down2.ResetState();
        _projection.ResetState();
    }
}

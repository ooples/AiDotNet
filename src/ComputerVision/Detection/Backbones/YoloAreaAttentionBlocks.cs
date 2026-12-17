using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using System.Linq;

namespace AiDotNet.ComputerVision.Detection.Backbones;

// YOLOv12's area-attention blocks (Tian, Ye, Doermann 2025, "YOLOv12: Attention-Centric Real-Time Object Detectors";
// ultralytics/nn/modules/block.py AAttn, ABlock and A2C2f). Rank-4 [batch, channels, H, W].

/// <summary>
/// YOLOv12's <c>ABlock</c>: area attention (<c>AAttn</c>) with a 7x7 depth-wise positional term, then a two-layer
/// 1x1 MLP, each added back to its input.
/// </summary>
/// <remarks>
/// Area attention splits the <c>H·W</c> tokens, in row-major order, into <c>area</c> equal runs and attends within
/// each run only, as <c>AAttn</c> does by reshaping <c>[B, N, C]</c> to <c>[B·area, N / area, C]</c>. The reference's
/// one <c>qkv</c> convolution is held as three convolutions over the same rows; batch norm is per channel, so they
/// compute the same function, and <see cref="LoadTorchWeights"/> reads each from its rows of <c>qkv</c>.
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.AttentionComputation)]
[LayerProperty(IsTrainable = true, ChangesShape = false, ExpectedInputRank = 4, TestInputShape = "1, 32, 4, 4", TestConstructorArgs = "32, 1, 1.2, 2")]
[AutoParameters]
internal partial class AreaAttentionBlock<T> : LayerBase<T>, IShapeContract
{
    private readonly int _channels;
    private readonly int _heads;
    private readonly int _area;
    private readonly double _mlpRatio;
    private readonly YoloConv<T> _q;
    private readonly YoloConv<T> _k;
    private readonly YoloConv<T> _v;
    private readonly YoloConv<T> _pe;
    private readonly YoloConv<T> _proj;
    private readonly YoloConv<T> _mlp1;
    private readonly YoloConv<T> _mlp2;

    /// <summary>Creates the block: <c>ABlock(dim=channels, num_heads=heads, mlp_ratio, area)</c>.</summary>
    public AreaAttentionBlock([LayerState] int channels, [LayerState] int heads, [LayerState] double mlpRatio = 1.2, [LayerState] int area = 1)
        : base(new[] { channels, -1, -1 }, new[] { channels, -1, -1 }, (IActivationFunction<T>)new IdentityActivation<T>())
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (heads <= 0 || channels % heads != 0)
            throw new ArgumentException($"{channels} channels do not split evenly into {heads} heads.", nameof(heads));
        if (mlpRatio <= 0) throw new ArgumentOutOfRangeException(nameof(mlpRatio));
        _channels = channels;
        _heads = heads;
        _area = Math.Max(1, area);
        _mlpRatio = mlpRatio;
        _q = new YoloConv<T>(channels, act: false);
        _k = new YoloConv<T>(channels, act: false);
        _v = new YoloConv<T>(channels, act: false);
        _pe = new YoloConv<T>(channels, 7, groups: channels, act: false);
        _proj = new YoloConv<T>(channels, act: false);
        _mlp1 = new YoloConv<T>(Math.Max(1, (int)(channels * mlpRatio)));
        _mlp2 = new YoloConv<T>(channels, act: false);
    }

    internal IEnumerable<LayerBase<T>> Children()
    {
        yield return _q; yield return _k; yield return _v; yield return _pe; yield return _proj;
        yield return _mlp1; yield return _mlp2;
    }

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank != 4 ? null : new[]
    {
        new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
        new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(_channels)),
        new OutputAxisContract(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
        new OutputAxisContract(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
    };

    /// <inheritdoc/>
    protected internal override ShapeRelationKind OutputShapeRelation => ShapeRelationKind.Identity;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        EnsureInitializedFromInput(input);
        var engine = AiDotNetEngine.Current;
        int batch = input.Shape[0], height = input.Shape[2], width = input.Shape[3], tokens = height * width;
        // AAttn reshapes the token axis into `area` runs; it needs them equal (the reference's reshape fails otherwise).
        int area = _area > 1 ? _area : 1;
        if (tokens % area != 0)
            throw new ArgumentException($"Area attention splits {tokens} tokens into {area} equal areas; they do not divide.", nameof(input));
        int groups = batch * area, perArea = tokens / area, headDim = _channels / _heads;

        // [B, C, H, W] -> [B, N, C] -> [B·area, N/area, heads, d] -> [B·area, heads, N/area, d].
        Tensor<T> Heads(Tensor<T> map) => engine.TensorPermute(
            engine.Reshape(engine.TensorPermute(engine.Reshape(map, new[] { batch, _channels, tokens }), new[] { 0, 2, 1 }),
                new[] { groups, perArea, _heads, headDim }),
            new[] { 0, 2, 1, 3 });

        var vMap = _v.Forward(input);
        var context = engine.ScaledDotProductAttention(Heads(_q.Forward(input)), Heads(_k.Forward(input)), Heads(vMap),
            mask: null, scale: 1.0 / Math.Sqrt(headDim), out _);
        // Back: [B·area, heads, N/area, d] -> [B·area, N/area, heads, d] -> [B, H, W, C] -> [B, C, H, W].
        var attended = engine.TensorPermute(
            engine.Reshape(engine.TensorPermute(context, new[] { 0, 2, 1, 3 }), new[] { batch, height, width, _channels }),
            new[] { 0, 3, 1, 2 });
        // The positional term reads v in the same [B, C, H, W] layout the reshape returns it to: v's own map.
        var x = BackboneOps<T>.AddResidual(_proj.Forward(engine.TensorAdd(attended, _pe.Forward(vMap))), input);
        return BackboneOps<T>.AddResidual(_mlp2.Forward(_mlp1.Forward(x)), x);
    }

    /// <summary>
    /// Loads an ultralytics <c>ABlock</c>. <c>attn.qkv</c>'s output is viewed per token as
    /// <c>[heads, 3 · head_dim]</c>, so each head's query, key and value rows are interleaved.
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        int headDim = _channels / _heads, stored = 3 * _channels;
        var q = new List<int>(); var k = new List<int>(); var v = new List<int>();
        for (int h = 0; h < _heads; h++)
        {
            q.AddRange(YoloTorchWeights.Range(3 * h * headDim, headDim));
            k.AddRange(YoloTorchWeights.Range(3 * h * headDim + headDim, headDim));
            v.AddRange(YoloTorchWeights.Range(3 * h * headDim + 2 * headDim, headDim));
        }
        _q.LoadTorchWeightRows(source, prefix + ".attn.qkv", stored, q);
        _k.LoadTorchWeightRows(source, prefix + ".attn.qkv", stored, k);
        _v.LoadTorchWeightRows(source, prefix + ".attn.qkv", stored, v);
        _pe.LoadTorchWeights(source, prefix + ".attn.pe");
        _proj.LoadTorchWeights(source, prefix + ".attn.proj");
        _mlp1.LoadTorchWeights(source, prefix + ".mlp.0");
        _mlp2.LoadTorchWeights(source, prefix + ".mlp.1");
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate) { foreach (var l in Children()) l.UpdateParameters(learningRate); }

    /// <inheritdoc/>
    public override void SetTrainingMode(bool isTraining) { base.SetTrainingMode(isTraining); foreach (var l in Children()) l.SetTrainingMode(isTraining); }

    /// <inheritdoc/>
    public override void ResetState() { foreach (var l in Children()) l.ResetState(); }
}

/// <summary>
/// YOLOv12's <c>A2C2f</c>: a 1x1 reduction, <c>n</c> stages that are either two <see cref="AreaAttentionBlock{T}"/>s
/// (<c>a2=True</c>) or a <see cref="C3kBlock{T}"/>, and a 1x1 fusion of the reduction and every stage's output. With
/// <c>a2</c> and <c>residual</c> (the l and x scales) the result is <c>x + gamma · y</c>, gamma a learned per-channel
/// scale that starts at 0.01.
/// </summary>
/// <remarks>The per-channel scale is held as a bias-free depth-wise 1x1 convolution, which computes <c>gamma · y</c>.</remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.FeatureFusion)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 4, TestInputShape = "1, 64, 4, 4", TestConstructorArgs = "64, 1, true, 1, false, 2.0")]
[AutoParameters]
internal partial class A2C2fBlock<T> : LayerBase<T>, IShapeContract
{
    private readonly int _outChannels;
    private readonly int _depth;
    private readonly bool _areaAttention;
    private readonly int _blocksPerStage;
    private readonly int _area;
    private readonly bool _residual;
    private readonly double _mlpRatio;
    private readonly YoloConv<T> _cv1;
    private readonly List<LayerBase<T>> _blocks;
    private readonly YoloConv<T> _cv2;
    private readonly ConvolutionalLayer<T>? _gamma;

    /// <summary>
    /// Creates <c>A2C2f(c1, c2=outChannels, n=depth, a2=areaAttention, area, residual, mlp_ratio, e=0.5)</c>.
    /// </summary>
    public A2C2fBlock([LayerState] int outChannels, [LayerState] int depth, [LayerState] bool areaAttention, [LayerState] int area = 1,
        [LayerState] bool residual = false, [LayerState] double mlpRatio = 2.0)
        : base(new[] { -1, -1, -1 }, new[] { outChannels, -1, -1 }, (IActivationFunction<T>)new IdentityActivation<T>())
    {
        int hidden = outChannels / 2;
        if (areaAttention && (hidden <= 0 || hidden % 32 != 0))
            throw new ArgumentException($"A2C2f's area-attention width ({hidden}) must be a positive multiple of 32.", nameof(outChannels));
        _outChannels = outChannels;
        _depth = Math.Max(1, depth);
        _areaAttention = areaAttention;
        _blocksPerStage = areaAttention ? 2 : 1;
        _area = area;
        _residual = residual;
        _mlpRatio = mlpRatio;
        _cv1 = new YoloConv<T>(Math.Max(1, hidden));
        _blocks = new List<LayerBase<T>>();
        for (int i = 0; i < _depth; i++)
        {
            if (areaAttention)
                for (int j = 0; j < 2; j++) _blocks.Add(new AreaAttentionBlock<T>(hidden, hidden / 32, mlpRatio, area));
            else
                _blocks.Add(new C3kBlock<T>(Math.Max(1, hidden), 2, true));
        }
        _cv2 = new YoloConv<T>(outChannels);
        if (areaAttention && residual)
        {
            IActivationFunction<T>? linear = null;
            _gamma = new ConvolutionalLayer<T>(outChannels, 1, 1, 0, linear, initializationStrategy: null,
                nonlinearityForInit: null, groups: outChannels, biasMode: BiasMode.Never);
        }
    }

    internal IEnumerable<LayerBase<T>> Children()
    {
        yield return _cv1;
        foreach (var b in _blocks) yield return b;
        yield return _cv2;
        if (_gamma is not null) yield return _gamma;
    }

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank != 4 ? null : new[]
    {
        new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
        new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(_outChannels)),
        new OutputAxisContract(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
        new OutputAxisContract(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
    };

    /// <inheritdoc/>
    protected internal override ShapeRelationKind OutputShapeRelation => ShapeRelationKind.Convolutional;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        EnsureInitializedFromInput(input);
        var parts = new List<Tensor<T>> { _cv1.Forward(input) };
        for (int stage = 0; stage < _depth; stage++)
        {
            var y = parts[^1];
            for (int j = 0; j < _blocksPerStage; j++) y = _blocks[stage * _blocksPerStage + j].Forward(y);
            parts.Add(y);
        }
        var fused = _cv2.Forward(AiDotNetEngine.Current.TensorConcatenate(parts.ToArray(), axis: 1));
        return _gamma is null ? fused : BackboneOps<T>.AddResidual(_gamma.Forward(fused), input);
    }

    /// <summary>Sets gamma to the reference's initial 0.01 (once the layer has been materialized by a forward pass).</summary>
    internal void InitializeResidualScale()
    {
        if (_gamma is null) return;
        var weights = _gamma.GetFilters();
        weights.Fill(MathHelper.GetNumericOperations<T>().FromDouble(0.01));
        AiDotNetEngine.Current.InvalidatePersistentTensor(weights);
    }

    /// <summary>
    /// Loads an ultralytics <c>A2C2f</c>: <c>cv1</c>, <c>m.i</c> (a <c>Sequential</c> of two ABlocks, or a C3k),
    /// <c>cv2</c> and, for the residual form, <c>gamma</c>.
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        _cv1.LoadTorchWeights(source, prefix + ".cv1");
        for (int stage = 0; stage < _depth; stage++)
        {
            if (_areaAttention)
            {
                for (int j = 0; j < 2; j++)
                    ((AreaAttentionBlock<T>)_blocks[stage * 2 + j]).LoadTorchWeights(source, $"{prefix}.m.{stage}.{j}");
            }
            else
            {
                ((C3kBlock<T>)_blocks[stage]).LoadTorchWeights(source, $"{prefix}.m.{stage}");
            }
        }
        _cv2.LoadTorchWeights(source, prefix + ".cv2");
        // gamma is stored as [c2]; the depth-wise kernel holds the same values as [c2, 1, 1, 1].
        if (_gamma is not null)
        {
            var kernel = _gamma.GetFilters();
            YoloTorchWeights.Copy(source, prefix + ".gamma", kernel, new[] { kernel.Shape[0] });
        }
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate) { foreach (var l in Children()) l.UpdateParameters(learningRate); }

    /// <inheritdoc/>
    public override void SetTrainingMode(bool isTraining) { base.SetTrainingMode(isTraining); foreach (var l in Children()) l.SetTrainingMode(isTraining); }

    /// <inheritdoc/>
    public override void ResetState() { foreach (var l in Children()) l.ResetState(); }
}

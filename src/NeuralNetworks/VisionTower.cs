using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.Training;

namespace AiDotNet.NeuralNetworks;

/// <summary>What a <see cref="VisionTower{T}"/> computes for a batch of images.</summary>
/// <param name="Tokens">Every token after the final norm (if there is one), <c>[B, prefix + patches, Hidden]</c>: the class token, the
/// registers, then the patches row by row.</param>
/// <param name="Pooled">The image embedding <c>[B, Hidden]</c> (or the projection's width); null without pooling.</param>
/// <param name="HiddenStates">The first block's input, then every block's output before the final norm; empty unless asked for.</param>
/// <param name="GridHeight">Patch rows.</param>
/// <param name="GridWidth">Patch columns.</param>
internal sealed record VisionTowerOutput<T>(Tensor<T> Tokens, Tensor<T>? Pooled, IReadOnlyList<Tensor<T>> HiddenStates,
    int GridHeight, int GridWidth);

/// <summary>What a caller changes inside a <see cref="VisionTower{T}"/>'s forward pass.</summary>
internal sealed record VisionTowerCall<T>
{
    /// <summary>Keep the input of the first block and the output of every block.</summary>
    public bool HiddenStates { get; init; }

    /// <summary>1 where a patch is replaced by the mask token, else 0: <c>[B, patches]</c>.</summary>
    public Tensor<T>? MaskedPatches { get; init; }

    /// <summary>Called with the block number, tokens and class-token index (-1 without a class token). A hook may insert
    /// tokens anywhere before the patches. Return the new tokens and the class token's updated index.</summary>
    public Func<int, Tensor<T>, int, (Tensor<T> Tokens, int ClassTokenIndex)>? BeforeBlock { get; init; }

    /// <summary>What a block adds to its attention scores: <c>[B or 1, N, N]</c>, or null for nothing.</summary>
    public Func<int, Tensor<T>?>? AttentionBias { get; init; }

    /// <summary>The generator of the dropped branches and values; null outside training.</summary>
    public Random? DropPath { get; init; }
}

/// <summary>
/// The vision transformer the published image encoders share (Dosovitskiy et al. 2021): a patch projection, optional class
/// and register tokens, learned or rotary positions, and pre-norm blocks of self-attention and a feed-forward layer.
/// <see cref="VisionTowerConfiguration"/> selects the parts in which ViT, CLIP, SigLIP, DINOv2 and DINOv3 differ.
/// </summary>
/// <remarks>
/// <para>Images are normalized <c>[B, C, H, W]</c>. A size other than the configured one resizes the position table;
/// pixels beyond the last whole patch are ignored, as the reference's strided convolution does.</para>
/// <para>The layers go into the list the owner passes, so its parameters, saving and cloning include them. A model that holds the
/// tower in a field needs nothing else: loading and cloning replace the layers, and the generated rebinding points the tower at the
/// new ones.</para>
/// </remarks>
internal sealed class VisionTower<T> : ILayerAliasOwner<T>
{
    /// <inheritdoc />
    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "vision transformer");

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    internal sealed record Block(LayerBase<T> Norm1, LayerBase<T> Query, LayerBase<T> Key, LayerBase<T> Value, LayerBase<T>? QueryNorm,
        LayerBase<T>? KeyNorm, LayerBase<T> Output, BiasFreeLinearLayer<T>? Scale1, LayerBase<T> Norm2, LayerBase<T>? Gate,
        LayerBase<T> Up, LayerBase<T>? InnerNorm, LayerBase<T> Down, BiasFreeLinearLayer<T>? Scale2);

    /// <summary>SigLIP's pooling head.</summary>
    internal sealed record AttentionHead(BiasFreeLinearLayer<T> Probe, LayerBase<T> Query, LayerBase<T> Key, LayerBase<T> Value,
        LayerBase<T> Output, LayerBase<T> Norm, LayerBase<T> Fc1, LayerBase<T> Fc2);

    public VisionTower(IEngine engine, List<LayerBase<T>> layers, VisionTowerConfiguration configuration)
    {
        configuration.Validate();
        _constructionEngine = engine;
        Configuration = configuration;
        var c = configuration;
        int h = c.Hidden;
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        LayerBase<T> Linear(int inputs, int outputs, bool bias = true) => bias
            ? Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()))
            : Add(new BiasFreeLinearLayer<T>(inputs, outputs));
        LayerBase<T> Norm(int? width = null) => c.Norm == VisionNorm.RmsNorm
            ? Add(new RMSNormalizationLayer<T>(width ?? h, c.NormEpsilon))
            : Add(new LayerNormalizationLayer<T>(width ?? h, c.NormEpsilon));
        BiasFreeLinearLayer<T> Values(int count) => Add(new BiasFreeLinearLayer<T>(1, count));

        PatchEmbedding = Linear(PatchValues, h, c.PatchBias);
        ClassToken = c.ClassToken ? Values(h) : null;
        RegisterTokens = c.RegisterTokens > 0 ? Values(c.RegisterTokens * h) : null;
        MaskToken = c.MaskToken ? Values(h) : null;
        Positions = c.PositionCount > 0 ? Values(c.PositionCount * h) : null;
        PreNorm = c.PreNorm ? Norm() : null;
        for (int i = 0; i < c.Layers; i++)
            Blocks.Add(new Block(Norm(), Linear(h, h, c.QueryKeyValueBias), Linear(h, h, c.QueryKeyValueBias && c.KeyBias),
                Linear(h, h, c.QueryKeyValueBias), c.QueryKeyNorm ? Norm() : null, c.QueryKeyNorm ? Norm() : null, Linear(h, h),
                c.LayerScale is null ? null : Values(h), Norm(), c.GatedFeedForward ? Linear(h, c.Intermediate) : null,
                Linear(h, c.Intermediate), c.FeedForwardNorm ? Norm(c.Intermediate) : null, Linear(c.Intermediate, h), c.LayerScale is null ? null : Values(h)));
        FinalNorm = c.FinalNorm ? Norm() : null;
        Head = c.Pooling == VisionPooling.AttentionHead
            ? new AttentionHead(Values(h), Linear(h, h), Linear(h, h), Linear(h, h), Linear(h, h), Norm(), Linear(h, c.Intermediate),
                Linear(c.Intermediate, h))
            : null;
        Projection = c.ProjectionDim > 0 ? Add(new BiasFreeLinearLayer<T>(h, c.ProjectionDim)) : null;
    }

    public VisionTowerConfiguration Configuration { get; }

    public LayerBase<T> PatchEmbedding { get; }

    public BiasFreeLinearLayer<T>? ClassToken { get; }

    public BiasFreeLinearLayer<T>? RegisterTokens { get; }

    public BiasFreeLinearLayer<T>? MaskToken { get; }

    public BiasFreeLinearLayer<T>? Positions { get; }

    public LayerBase<T>? PreNorm { get; }

    public List<Block> Blocks { get; } = new();

    public LayerBase<T>? FinalNorm { get; }

    public AttentionHead? Head { get; }

    public BiasFreeLinearLayer<T>? Projection { get; }

    private int PatchValues => Configuration.Channels * Configuration.PatchSize * Configuration.PatchSize;

    // ------------------------------------------------------------------ forward

    private Tensor<T> Value(BiasFreeLinearLayer<T> holder) =>
        holder.Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One })));

    /// <summary>A holder's rows for every image: <c>[B, rows, Hidden]</c>.</summary>
    private Tensor<T> Tokens(BiasFreeLinearLayer<T> holder, int batch, int rows) => _engine.TensorBroadcastTo(
        _engine.Reshape(Value(holder), new[] { 1, rows, Configuration.Hidden }), new[] { batch, rows, Configuration.Hidden });

    private Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    /// <summary>Encodes normalized images <c>[B, Channels, H, W]</c>.</summary>
    public VisionTowerOutput<T> Forward(Tensor<T> images, VisionTowerCall<T>? call = null)
    {
        var x = EmbedPatches(images);
        int gh = images.Shape[2] / Configuration.PatchSize, gw = images.Shape[3] / Configuration.PatchSize;
        if (call?.MaskedPatches is { } masked) x = Mask(x, masked);
        return Encode(AddPositions(x, gh, gw), gh, gw, call);
    }

    /// <summary>The patches of normalized images <c>[B, Channels, H, W]</c> as tokens <c>[B, patches, Hidden]</c>, row by row and
    /// without positions.</summary>
    public Tensor<T> EmbedPatches(Tensor<T> images)
    {
        var c = Configuration;
        if (images.Rank != 4 || images.Shape[1] != c.Channels)
            throw new ArgumentException($"The vision tower reads [B, {c.Channels}, H, W] images.", nameof(images));
        int b = images.Shape[0], p = c.PatchSize, gh = images.Shape[2] / p, gw = images.Shape[3] / p;
        if (gh < 1 || gw < 1) throw new ArgumentException($"The image must hold at least one {p}-pixel patch.", nameof(images));
        if (images.Shape[2] != gh * p || images.Shape[3] != gw * p)
            images = _engine.TensorSlice(images, new[] { 0, 0, 0, 0 }, new[] { b, c.Channels, gh * p, gw * p });

        var columns = _engine.Unfold(images, new[] { p, p }, new[] { p, p }, new[] { 0, 0 });              // [B, C·p·p, P]
        return Rows(PatchEmbedding, _engine.TensorPermute(columns, new[] { 0, 2, 1 }));                    // [B, P, H]
    }

    /// <summary>Adds the learned positions of a grid to its patch tokens <c>[B, gridHeight · gridWidth, Hidden]</c>; a tower without a
    /// position table returns them unchanged.</summary>
    public Tensor<T> AddPositions(Tensor<T> patches, int gridHeight, int gridWidth)
    {
        RequirePatches(patches);
        if (patches.Shape[1] != gridHeight * gridWidth)
            throw new ArgumentException($"A grid of {gridHeight}x{gridWidth} has {gridHeight * gridWidth} patches, not {patches.Shape[1]}.", nameof(patches));
        return Positions is null ? patches
            : _engine.TensorAdd(patches, _engine.TensorBroadcastTo(PatchPositions(gridHeight, gridWidth), patches.Shape.ToArray()));
    }

    private void RequirePatches(Tensor<T> patches)
    {
        if (patches.Rank != 3 || patches.Shape[2] != Configuration.Hidden)
            throw new ArgumentException($"Patch tokens are [B, patches, {Configuration.Hidden}].", nameof(patches));
    }

    /// <summary>
    /// Runs the blocks on patch tokens <c>[B, n, Hidden]</c> that have their positions, behind the class and register tokens.
    /// The patches may be any subset of the grid's, except with rotary positions or windows, which need all of them in order.
    /// </summary>
    public VisionTowerOutput<T> Encode(Tensor<T> patches, int gridHeight, int gridWidth, VisionTowerCall<T>? call = null)
    {
        call ??= new VisionTowerCall<T>();
        var c = Configuration;
        RequirePatches(patches);
        int b = patches.Shape[0], count = patches.Shape[1], h = c.Hidden, gh = gridHeight, gw = gridWidth;
        if (count != gh * gw && (c.RotaryBase is not null || c.WindowSize > 0))
            throw new ArgumentException($"Rotary positions and windowed attention need all {gh * gw} patches of the grid.", nameof(patches));
        var x = patches;
        var prefix = new List<Tensor<T>>();
        if (ClassToken is not null)
        {
            var token = Tokens(ClassToken, b, 1);
            if (c.Positions == VisionPositions.ClassAndPatches)
                token = _engine.TensorAdd(token, _engine.TensorBroadcastTo(PositionRows(0, 1), new[] { b, 1, h }));
            prefix.Add(token);
        }
        if (RegisterTokens is not null) prefix.Add(Tokens(RegisterTokens, b, c.RegisterTokens));
        if (prefix.Count > 0) x = _engine.TensorConcatenate(prefix.Append(x).ToArray(), 1);
        x = Dropped(x, c.Dropout, call.DropPath);
        if (PreNorm is not null) x = Rows(PreNorm, x);

        (Tensor<T>, Tensor<T>)? Turns(int rows, int columns) => c.RotaryBase is { } rotaryBase ? Rotary(rows, columns, rotaryBase) : null;
        var rotary = Turns(gh, gw);
        var windowRotary = c.WindowSize > 0 ? Turns(c.WindowSize, c.WindowSize) : null;
        int classTokenIndex = c.ClassToken ? 0 : -1;
        var states = new List<Tensor<T>>();
        for (int i = 0; i < Blocks.Count; i++)
        {
            if (call.BeforeBlock is { } before)
            {
                (x, classTokenIndex) = before(i, x, classTokenIndex);
                if (x.Rank != 3 || x.Shape[0] != b || x.Shape[2] != h || x.Shape[1] < count + c.PrefixTokens)
                    throw new ArgumentException($"Invalid token shape before block {i}.", nameof(call));
                int prefixLength = x.Shape[1] - count;
                if (c.ClassToken ? classTokenIndex < 0 || classTokenIndex >= prefixLength : classTokenIndex != -1)
                    throw new ArgumentException($"Invalid class token index {classTokenIndex} before block {i}.", nameof(call));
            }
            if (call.HiddenStates && i == 0) states.Add(x);
            bool windowed = c.WindowSize > 0 && !c.GlobalBlocks.Contains(i);
            double dropPath = !c.DropPathIncreases ? c.DropPathRate : Blocks.Count > 1 ? c.DropPathRate * i / (Blocks.Count - 1) : 0;
            x = Run(Blocks[i], x, windowed ? windowRotary : rotary, call.AttentionBias?.Invoke(i), dropPath, call.DropPath, windowed ? (gh, gw) : null);
            if (call.HiddenStates) states.Add(x);
        }
        if (FinalNorm is not null) x = Rows(FinalNorm, x);
        return new VisionTowerOutput<T>(x, Pool(x, count, classTokenIndex), states, gh, gw);
    }

    /// <summary>The patch tokens of <paramref name="tokens"/> (which end with the patches) as a map <c>[B, Hidden, gridHeight, gridWidth]</c>.</summary>
    public Tensor<T> PatchMap(Tensor<T> tokens, int gridHeight, int gridWidth)
    {
        int b = tokens.Shape[0], patches = gridHeight * gridWidth, h = Configuration.Hidden;
        var last = _engine.TensorSlice(tokens, new[] { 0, tokens.Shape[1] - patches, 0 }, new[] { b, patches, h });
        return _engine.Reshape(_engine.TensorPermute(last, new[] { 0, 2, 1 }), new[] { b, h, gridHeight, gridWidth });
    }

    private Tensor<T> Mask(Tensor<T> x, Tensor<T> masked)
    {
        if (MaskToken is null) throw new InvalidOperationException("Masked patches need a tower with a mask token.");
        int b = x.Shape[0], n = x.Shape[1];
        if (masked.Rank != 2 || masked.Shape[0] != b || masked.Shape[1] != n)
            throw new ArgumentException($"The patch mask must be [{b}, {n}].");
        var shape = x.Shape.ToArray();
        var weight = _engine.TensorBroadcastTo(_engine.Reshape(masked, new[] { b, n, 1 }), shape);
        var token = _engine.TensorBroadcastTo(_engine.Reshape(Value(MaskToken), new[] { 1, 1, shape[2] }), shape);
        return _engine.TensorAdd(x, _engine.TensorMultiply(weight, _engine.TensorSubtract(token, x)));
    }

    /// <summary>Rows of the position table: <c>[1, count, H]</c>.</summary>
    private Tensor<T> PositionRows(int start, int count)
    {
        var c = Configuration;
        var holder = Positions ?? throw new InvalidOperationException("The tower has no position table.");
        var table = _engine.Reshape(Value(holder), new[] { 1, c.PositionCount, c.Hidden });
        return count == c.PositionCount ? table : _engine.TensorSlice(table, new[] { 0, start, 0 }, new[] { 1, count, c.Hidden });
    }

    /// <summary>The positions <c>[1, gh·gw, H]</c> of a grid's patches.</summary>
    private Tensor<T> PatchPositions(int gh, int gw)
    {
        var c = Configuration;
        int h = c.Hidden, h0 = c.GridHeight, w0 = c.GridWidth;
        var table = PositionRows(c.PositionCount - h0 * w0, h0 * w0);
        if (gh == h0 && gw == w0) return table;
        double[,] Weights(int input, int output) => c.PositionResize switch
        {
            VisionPositionResize.BicubicAntialias => SpatialResampling.BicubicAntialias(input, output),
            VisionPositionResize.BilinearAntialias => SpatialResampling.BilinearAntialias(input, output),
            VisionPositionResize.BicubicOffset => SpatialResampling.Bicubic(input, output, input / (output + 0.1)),
            _ => SpatialResampling.Bicubic(input, output),
        };
        var planes = _engine.TensorPermute(_engine.Reshape(table, new[] { 1, h0, w0, h }), new[] { 0, 3, 1, 2 });
        var resized = SpatialResampling.Apply(_engine, planes, Weights(h0, gh), Weights(w0, gw));
        return _engine.Reshape(_engine.TensorPermute(resized, new[] { 0, 2, 3, 1 }), new[] { 1, gh * gw, h });
    }

    /// <summary>Zeroes values with probability <paramref name="rate"/> and scales the others up; unchanged without a generator.</summary>
    private Tensor<T> Dropped(Tensor<T> x, double rate, Random? random)
    {
        if (rate <= 0 || random is null) return x;
        return _engine.TensorMultiply(x, CompiledStepRandom<T>.InvertedDropoutMask(x.Shape.ToArray(), random, rate));
    }

    /// <summary>Drops a residual branch of whole samples with probability <paramref name="rate"/>, as <see cref="Dropped"/> does values.</summary>
    private Tensor<T> DropPath(Tensor<T> branch, double rate, Random? random)
    {
        if (rate <= 0 || random is null) return branch;
        var mask = CompiledStepRandom<T>.InvertedDropoutMask(new[] { branch.Shape[0], 1, 1 }, random, rate);
        return _engine.TensorMultiply(branch, _engine.TensorBroadcastTo(mask, branch.Shape.ToArray()));
    }

    /// <summary>
    /// The axial rotary table <c>[1, 1, gh·gw, headDim]</c>: half of the channel pairs are turned by the row and half by the
    /// column, each pair's two channels sharing one angle.
    /// </summary>
    private (Tensor<T> Cos, Tensor<T> Sin) Rotary(int gh, int gw, double rotaryBase)
    {
        var c = Configuration;
        bool indexed = c.RotaryLayout == VisionRotaryLayout.Indexed;
        int headDim = c.Hidden / c.Heads;
        double Place(int index, int count) => !indexed ? 2 * Math.PI * (2 * (index + 0.5) / count - 1)
            : c.RotaryReferenceGrid > 0 ? (double)index * c.RotaryReferenceGrid / count : index;
        int quarter = headDim / 4;
        var cos = new double[gh * gw * headDim];
        var sin = new double[cos.Length];
        for (int y = 0; y < gh; y++)
            for (int x = 0; x < gw; x++)
                for (int k = 0; k < quarter; k++)
                {
                    double frequency = Math.Pow(rotaryBase, -4.0 * k / headDim);
                    double row = Place(y, gh) * frequency, column = Place(x, gw) * frequency;
                    int start = (y * gw + x) * headDim;
                    for (int half = 0; half < 2; half++)
                    {
                        // The pair's channel: k and k + headDim / 2, or the neighbours 2k and 2k + 1.
                        int o = start + (indexed ? 2 * k + half : half * headDim / 2 + k);
                        int next = indexed ? 2 * quarter : quarter;
                        cos[o] = Math.Cos(row);
                        sin[o] = Math.Sin(row);
                        cos[o + next] = Math.Cos(column);
                        sin[o + next] = Math.Sin(column);
                    }
                }
        var shape = new[] { 1, 1, gh * gw, headDim };
        return (new Tensor<double>(cos, shape).Cast<T>(), new Tensor<double>(sin, shape).Cast<T>());
    }

    /// <summary>Turns the last tokens of <c>[B, heads, N, headDim]</c>, which are the patches; those before keep their values.</summary>
    private Tensor<T> Rotate(Tensor<T> x, (Tensor<T> Cos, Tensor<T> Sin) rotary)
    {
        int b = x.Shape[0], heads = x.Shape[1], n = x.Shape[2], d = x.Shape[3], patches = rotary.Cos.Shape[2], before = n - patches;
        if (before < 0) throw new InvalidOperationException("A block has fewer tokens than the image has patches.");
        var shape = new[] { b, heads, patches, d };
        var tail = before == 0 ? x : _engine.TensorSlice(x, new[] { 0, 0, before, 0 }, shape);
        // Channel pairs as an axis of 2: the first of the last four for halves, the last for neighbours.
        bool indexed = Configuration.RotaryLayout == VisionRotaryLayout.Indexed;
        var pairs = _engine.Reshape(tail, indexed ? new[] { b * heads, patches, d / 2, 2 } : new[] { b * heads, patches, 2, d / 2 });
        int axis = indexed ? 3 : 2;
        var partShape = pairs.Shape.ToArray();
        partShape[axis] = 1;
        var secondStart = new int[4];
        secondStart[axis] = 1;
        var low = _engine.TensorSlice(pairs, new int[4], partShape);
        var high = _engine.TensorSlice(pairs, secondStart, partShape);
        var turned = _engine.Reshape(_engine.TensorConcatenate(new[] { _engine.TensorNegate(high), low }, axis), shape);
        var y = _engine.TensorAdd(_engine.TensorMultiply(tail, _engine.TensorBroadcastTo(rotary.Cos, shape)),
            _engine.TensorMultiply(turned, _engine.TensorBroadcastTo(rotary.Sin, shape)));
        return before == 0 ? y : _engine.TensorConcatenate(new[] { _engine.TensorSlice(x, new[] { 0, 0, 0, 0 }, new[] { b, heads, before, d }), y }, 2);
    }

    private Tensor<T> Run(Block block, Tensor<T> x, (Tensor<T>, Tensor<T>)? rotary, Tensor<T>? bias, double dropPath, Random? random,
        (int Height, int Width)? windowsOf)
    {
        double dropout = Configuration.Dropout;
        var normed = Rows(block.Norm1, x);
        if (windowsOf is { } grid)
        {
            if (bias is not null) throw new NotSupportedException("An attention bias is only added in blocks that attend over the whole image.");
            normed = Windows(normed, grid.Height, grid.Width);
        }
        var q = Rows(block.Query, normed);
        var k = Rows(block.Key, normed);
        var v = Rows(block.Value, normed);
        if (block.QueryNorm is not null) q = Rows(block.QueryNorm, q);
        if (block.KeyNorm is not null) k = Rows(block.KeyNorm, k);
        var attended = Dropped(Rows(block.Output, Attend(q, k, v, rotary, bias, random)), dropout, random);
        if (windowsOf is { } whole) attended = Joined(attended, whole.Height, whole.Width);
        var branch = Scale(block.Scale1, attended);
        x = _engine.TensorAdd(x, DropPath(branch, dropPath, random));
        normed = Rows(block.Norm2, x);
        var hidden = Activate(Rows(block.Gate ?? block.Up, normed));
        if (block.Gate is not null) hidden = _engine.TensorMultiply(hidden, Rows(block.Up, normed));
        hidden = Dropped(hidden, dropout, random);
        if (block.InnerNorm is not null) hidden = Rows(block.InnerNorm, hidden);
        branch = Scale(block.Scale2, Dropped(Rows(block.Down, hidden), dropout, random));
        return _engine.TensorAdd(x, DropPath(branch, dropPath, random));
    }

    /// <summary>The windows <c>[B · windows, size², H]</c> of patch tokens <c>[B, gh·gw, H]</c>; a grid that does not divide is filled
    /// up with zeros at the bottom and right, as ViTDet does.</summary>
    private Tensor<T> Windows(Tensor<T> x, int gh, int gw)
    {
        int b = x.Shape[0], h = x.Shape[2], w = Configuration.WindowSize, rows = (gh + w - 1) / w, columns = (gw + w - 1) / w;
        if (x.Shape[1] != gh * gw) throw new InvalidOperationException("Windowed attention takes the patch tokens only.");
        var map = _engine.Reshape(x, new[] { b, gh, gw, h });
        if (columns * w > gw) map = _engine.TensorConcatenate(new[] { map, new Tensor<T>(new[] { b, gh, columns * w - gw, h }) }, 2);
        if (rows * w > gh) map = _engine.TensorConcatenate(new[] { map, new Tensor<T>(new[] { b, rows * w - gh, columns * w, h }) }, 1);
        var split = _engine.TensorPermute(_engine.Reshape(map, new[] { b, rows, w, columns, w, h }), new[] { 0, 1, 3, 2, 4, 5 });
        return _engine.Reshape(split, new[] { b * rows * columns, w * w, h });
    }

    /// <summary>The patch tokens <c>[B, gh·gw, H]</c> of <see cref="Windows"/>' result, without the filled-up rows and columns.</summary>
    private Tensor<T> Joined(Tensor<T> x, int gh, int gw)
    {
        int h = x.Shape[2], w = Configuration.WindowSize, rows = (gh + w - 1) / w, columns = (gw + w - 1) / w, b = x.Shape[0] / (rows * columns);
        var split = _engine.TensorPermute(_engine.Reshape(x, new[] { b, rows, columns, w, w, h }), new[] { 0, 1, 3, 2, 4, 5 });
        var map = _engine.Reshape(split, new[] { b, rows * w, columns * w, h });
        if (rows * w > gh || columns * w > gw) map = _engine.TensorSlice(map, new[] { 0, 0, 0, 0 }, new[] { b, gh, gw, h });
        return _engine.Reshape(map, new[] { b, gh * gw, h });
    }

    private Tensor<T> Scale(BiasFreeLinearLayer<T>? scale, Tensor<T> x) => scale is null ? x
        : _engine.TensorMultiply(x, _engine.TensorBroadcastTo(_engine.Reshape(Value(scale), new[] { 1, 1, x.Shape[2] }), x.Shape.ToArray()));

    private Tensor<T> Activate(Tensor<T> x) => Configuration.Activation switch
    {
        VisionActivation.GeluTanh => _engine.GELU(x),
        VisionActivation.QuickGelu =>
            _engine.TensorMultiply(x, _engine.Sigmoid(_engine.TensorMultiplyScalar(x, NumOps.FromDouble(1.702)))),
        VisionActivation.Silu => _engine.Swish(x),
        _ => ActivationHelper.ExactGelu(x, _engine),
    };

    /// <summary>Multi-head attention of projected queries <c>[B, M, H]</c> over keys and values <c>[B, N, H]</c>.</summary>
    private Tensor<T> Attend(Tensor<T> q, Tensor<T> k, Tensor<T> v, (Tensor<T>, Tensor<T>)? rotary, Tensor<T>? bias, Random? random = null)
    {
        int b = q.Shape[0], m = q.Shape[1], n = k.Shape[1], h = Configuration.Hidden, heads = Configuration.Heads, d = h / heads;
        Tensor<T> Split(Tensor<T> x) =>
            _engine.TensorPermute(_engine.Reshape(x, new[] { b, x.Shape[1], heads, d }), new[] { 0, 2, 1, 3 });
        var qh = Split(q);
        var kh = Split(k);
        var vh = Split(v);
        if (rotary is { } table)
        {
            qh = Rotate(qh, table);
            kh = Rotate(kh, table);
        }
        double scale = 1.0 / Math.Sqrt(d), dropout = random is null ? 0 : Configuration.AttentionDropout;
        Tensor<T> attended;
        if (bias is null && dropout == 0 && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive)
            attended = _engine.FlashAttention(qh, kh, vh, scale: scale, isCausal: false, out _, attentionBias: null);
        else if (bias is null && dropout == 0)
            attended = _engine.ScaledDotProductAttention(qh, kh, vh, mask: null, scale: scale, out _);
        else
        {
            Tensor<T> Flat(Tensor<T> x) => _engine.Reshape(x, new[] { b * heads, x.Shape[2], d });
            var scores = _engine.TensorMultiplyScalar(
                _engine.BatchMatMul(Flat(qh), _engine.TensorPermute(Flat(kh), new[] { 0, 2, 1 })), NumOps.FromDouble(scale));
            if (bias is not null)
            {
                if (bias.Rank != 3 || (bias.Shape[0] != b && bias.Shape[0] != 1) || bias.Shape[1] != m || bias.Shape[2] != n)
                    throw new ArgumentException($"The attention bias must be [{b} or 1, {m}, {n}].", nameof(bias));
                var perHead = _engine.TensorBroadcastTo(_engine.Reshape(bias, new[] { bias.Shape[0], 1, m, n }), new[] { b, heads, m, n });
                scores = _engine.TensorAdd(scores, _engine.Reshape(perHead, new[] { b * heads, m, n }));
            }
            var weights = Dropped(_engine.Softmax(scores, axis: 2), dropout, random);
            attended = _engine.Reshape(_engine.BatchMatMul(weights, Flat(vh)), new[] { b, heads, m, d });
        }
        return _engine.Reshape(_engine.TensorPermute(attended, new[] { 0, 2, 1, 3 }), new[] { b, m, h });
    }

    private Tensor<T>? Pool(Tensor<T> tokens, int patches, int classTokenIndex)
    {
        var c = Configuration;
        int b = tokens.Shape[0], h = c.Hidden;
        Tensor<T> pooled;
        switch (c.Pooling)
        {
            case VisionPooling.None:
                return null;
            case VisionPooling.ClassToken:
                pooled = _engine.Reshape(_engine.TensorSlice(tokens, new[] { 0, classTokenIndex, 0 }, new[] { b, 1, h }), new[] { b, h });
                break;
            case VisionPooling.Mean:
                pooled = _engine.ReduceMean(_engine.TensorSlice(tokens, new[] { 0, tokens.Shape[1] - patches, 0 }, new[] { b, patches, h }), new[] { 1 }, false);
                break;
            default:
                var head = Head ?? throw new InvalidOperationException("The tower has no pooling head.");
                var attended = Rows(head.Output, Attend(Rows(head.Query, Tokens(head.Probe, b, 1)), Rows(head.Key, tokens), Rows(head.Value, tokens), null, null));
                var hidden = Rows(head.Fc2, Activate(Rows(head.Fc1, Rows(head.Norm, attended))));
                pooled = _engine.Reshape(_engine.TensorAdd(attended, hidden), new[] { b, h });
                break;
        }
        return Projection is null ? pooled : Rows(Projection, pooled);
    }

    // ------------------------------------------------------------------ weights

    /// <summary>Loads a published state dict from <paramref name="source"/>, whose names <paramref name="names"/> describes.</summary>
    public void LoadTorchWeights(TorchTensorSource source, VisionTowerNames names)
    {
        var c = Configuration;
        int h = c.Hidden;
        void Linear(LayerBase<T> layer, string name, int inputs, int outputs, TorchTensorSource? from = null, int[]? shape = null)
        {
            if (layer is DenseLayer<T> dense)
                TorchParameters.Linear(_engine, dense, inputs, outputs, from ?? source, $"{name}.weight", $"{name}.bias", shape);
            else
                TorchParameters.Linear((BiasFreeLinearLayer<T>)layer, inputs, outputs, from ?? source, $"{name}.weight", shape);
        }
        void Norm(LayerBase<T>? norm, string name, int? width = null)
        {
            if (norm is LayerNormalizationLayer<T> layerNorm)
                TorchParameters.LayerNorm(_engine, layerNorm, source, $"{name}.weight", $"{name}.bias");
            else if (norm is not null)
                TorchParameters.Parameters(norm, source, $"{name}.weight", new[] { width ?? h });
        }
        void Values(BiasFreeLinearLayer<T>? holder, string name, int rows, int[]? shape = null)
        {
            if (holder is not null) TorchParameters.Linear(holder, 1, rows * h, source, name, shape ?? names.TokenShape(name, rows, h));
        }
        // Projections of the same width stored one after another as the rows of one.
        void Fused(string weight, string? bias, int outputs, params LayerBase<T>[] parts)
        {
            var weights = source.Read(weight, new[] { parts.Length * outputs, h });
            var biases = bias is null ? null : source.Read(bias, new[] { parts.Length * outputs });
            for (int i = 0; i < parts.Length; i++)
            {
                int part = i;
                Linear(parts[i], "part", h, outputs, TorchTensorSource.From((name, _) => name == "part.weight"
                    ? weights.AsSpan(part * outputs * h, outputs * h).ToArray()
                    : (biases ?? throw new InvalidOperationException("The projection has no bias.")).AsSpan(part * outputs, outputs).ToArray()));
            }
        }

        Linear(PatchEmbedding, names.PatchEmbedding, PatchValues, h, shape: new[] { h, c.Channels, c.PatchSize, c.PatchSize });
        Values(ClassToken, names.ClassToken, 1);
        Values(RegisterTokens, names.RegisterTokens, c.RegisterTokens);
        Values(MaskToken, names.MaskToken, 1);
        Values(Positions, names.Positions, c.PositionCount);
        Norm(PreNorm, names.PreNorm);
        for (int i = 0; i < Blocks.Count; i++)
        {
            var block = Blocks[i];
            string At(string name) => name.Replace("{0}", i.ToString(System.Globalization.CultureInfo.InvariantCulture));
            Norm(block.Norm1, At(names.Norm1));
            if (names.QueryKeyValue is { } fused)
                Fused($"{At(fused)}.weight", c.QueryKeyValueBias ? $"{At(fused)}.bias" : null, h, block.Query, block.Key, block.Value);
            else
            {
                Linear(block.Query, At(names.Query), h, h);
                Linear(block.Key, At(names.Key), h, h);
                Linear(block.Value, At(names.Value), h, h);
            }
            Norm(block.QueryNorm, At(names.QueryNorm));
            Norm(block.KeyNorm, At(names.KeyNorm));
            Linear(block.Output, At(names.Output), h, h);
            Values(block.Scale1, At(names.Scale1), 1, new[] { h });
            Norm(block.Norm2, At(names.Norm2));
            if (block.Gate is not null && names.GateAndUp is { } gated)
                Fused($"{At(gated)}.weight", $"{At(gated)}.bias", c.Intermediate, block.Gate, block.Up);
            else
            {
                if (block.Gate is not null) Linear(block.Gate, At(names.Gate), h, c.Intermediate);
                Linear(block.Up, At(names.Up), h, c.Intermediate);
            }
            Norm(block.InnerNorm, At(names.FeedForwardNorm), c.Intermediate);
            Linear(block.Down, At(names.Down), c.Intermediate, h);
            Values(block.Scale2, At(names.Scale2), 1, new[] { h });
        }
        Norm(FinalNorm, names.FinalNorm);
        if (Head is { } head)
        {
            Values(head.Probe, $"{names.Head}.probe", 1, new[] { 1, 1, h });
            Fused($"{names.Head}.attention.in_proj_weight", $"{names.Head}.attention.in_proj_bias", h, head.Query, head.Key, head.Value);
            Linear(head.Output, $"{names.Head}.attention.out_proj", h, h);
            Norm(head.Norm, $"{names.Head}.layernorm");
            Linear(head.Fc1, $"{names.Head}.mlp.fc1", h, c.Intermediate);
            Linear(head.Fc2, $"{names.Head}.mlp.fc2", c.Intermediate, h);
        }
        if (Projection is not null) TorchParameters.Linear(Projection, h, c.ProjectionDim, source, names.Projection);
    }

    /// <summary>
    /// Draws the untrained weights as Hugging Face's <c>_init_weights</c> of the configured
    /// <see cref="VisionInitialization"/> does.
    /// </summary>
    public void InitializeLikeReference(Random random)
    {
        var c = Configuration;
        double h = c.Hidden;
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        double[] Draw(int count, Func<double> sample)
        {
            var values = new double[count];
            for (int i = 0; i < count; i++) values[i] = sample();
            return values;
        }
        // Normal values beyond the bound are drawn again, as a truncated normal distribution has none.
        Func<double> Truncated(double deviation, double bound) => () =>
        {
            double value;
            do value = deviation * Normal();
            while (Math.Abs(value) > bound);
            return value;
        };
        double Uniform(double bound) => (2.0 * random.NextDouble() - 1.0) * bound;

        LoadTorchWeights(TorchTensorSource.From((name, shape) =>
        {
            int count = shape.Aggregate(1, (a, s) => a * s);
            bool bias = name.EndsWith("bias", StringComparison.Ordinal);
            bool norm = name.Contains("norm");
            if (norm) return Draw(count, () => bias ? 0.0 : 1.0);
            if (name.Contains("layer_scale")) return Draw(count, () => c.LayerScale ?? 1.0);
            if (name.EndsWith("mask_token", StringComparison.Ordinal)) return new double[count];
            if (c.Initialization == VisionInitialization.Dinov2)
            {
                if (name.EndsWith("class_embedding", StringComparison.Ordinal) || name.EndsWith("register_tokens", StringComparison.Ordinal))
                    return Draw(count, () => 1e-6 * Normal());
                // PyTorch's default for a convolution and its bias: uniform within 1 / sqrt(fan-in).
                if (name.StartsWith("embeddings.patch_embedding", StringComparison.Ordinal))
                    return Draw(count, () => Uniform(1.0 / Math.Sqrt(PatchValues)));
                return bias ? new double[count] : Draw(count, Truncated(0.02, 2.0));
            }
            if (name.EndsWith("register_tokens", StringComparison.Ordinal))
                return c.Positions == VisionPositions.None ? Draw(count, Truncated(c.InitializerRange, 2.0)) : new double[count];
            switch (c.Initialization)
            {
                case VisionInitialization.Clip:
                    if (bias) return new double[count];
                    double projection = Math.Pow(h, -0.5) * Math.Pow(2.0 * c.Layers, -0.5);
                    double deviation = name.EndsWith("class_embedding", StringComparison.Ordinal) || name.Contains("out_proj")
                        || name.StartsWith("visual_projection", StringComparison.Ordinal) ? Math.Pow(h, -0.5)
                        : name.StartsWith("embeddings.", StringComparison.Ordinal) ? 0.02
                        : name.Contains("fc1") ? Math.Pow(2.0 * h, -0.5)
                        : projection;
                    return Draw(count, () => deviation * Normal());
                case VisionInitialization.Siglip:
                    if (bias) return name.Contains(".mlp.") ? Draw(count, () => 1e-6 * Normal()) : new double[count];
                    if (name.Contains("position_embedding")) return Draw(count, () => Normal() / Math.Sqrt(h));
                    // Fan-in and fan-out as PyTorch counts them: the probe [1, 1, H] has H each.
                    double fanIn = name.EndsWith("probe", StringComparison.Ordinal) ? h : (double)count / shape[0];
                    double fanOut = name.EndsWith("probe", StringComparison.Ordinal) ? h : shape[0];
                    // The patch projection is LeCun-normal; the constant is a normal distribution's deviation when cut at 2.
                    return name.StartsWith("embeddings.", StringComparison.Ordinal)
                        ? Draw(count, Truncated(Math.Sqrt(1.0 / fanIn) / 0.87962566103423978, 2.0 * Math.Sqrt(1.0 / fanIn) / 0.87962566103423978))
                        : Draw(count, () => Uniform(Math.Sqrt(6.0 / (fanIn + fanOut))));
                default:
                    return bias ? new double[count] : Draw(count, Truncated(c.InitializerRange, 2.0));
            }
        }), new VisionTowerNames());
    }
}

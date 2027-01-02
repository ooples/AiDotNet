using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.ComputerVision.Segmentation;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.Video.Inpainting;

/// <summary>
/// The transformer of FuseFormer (Liu et al. 2021, Sec. 3.2 and 3.3) over the encoded frames of one clip, <c>[T, C, H, W]</c>: a
/// soft split into overlapping patches, blocks of attention over the patches of all frames, and a soft composition added to the
/// input.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>A block is pre-normalized attention and the paper's Fusion Feed Forward Network (F3N, Sec. 3.3): between its two linear
/// layers the patches are put back in the picture, where they overlap they are averaged, and they are cut out again, so that
/// neighbors exchange detail. As in the authors' release, a token has 4 values per channel (512 at 128 channels, Sec. 4.1), the
/// soft split is followed by a learned position for every patch of a frame, the same in all frames, and the soft composition by a
/// learned bias for every value of a frame.</para>
/// <para>The positions and the bias have the size of the encoded frames the model is built for. The release takes no other size.
/// Resizing both bilinearly for frames of another size is this library's addition, not the paper's.</para>
/// <para><b>For Beginners:</b> Every patch of every frame looks at all others, so a hole can be filled with what another frame
/// shows in that place. Because the patches overlap, no seams are left between them.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class FuseFormerTransformerLayer<T> : LayerBase<T>, IShapeContract
{
    private const int LinearsPerBlock = 4;

    private readonly int _channels;
    private readonly int _blocks;
    private readonly int _heads;
    private readonly int _patchSize;
    private readonly int _encodedHeight;
    private readonly int _encodedWidth;

    // One row per patch of a frame, [L, token].
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _positions;
    // Of the soft composition, [C, H, W].
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _compositionBias;
    // Per block: query, key and value in one, the attention's output, then the two of F3N. After the blocks the soft split's
    // and the soft composition's.
    private readonly DenseLayer<T>[] _linear;
    // Per block: before the attention and before F3N.
    private readonly LayerNormalizationLayer<T>[] _norms;

    /// <summary>Initializes the transformer.</summary>
    /// <param name="channels">Channels of the encoded frames.</param>
    /// <param name="blocks">Transformer blocks.</param>
    /// <param name="heads">Attention heads.</param>
    /// <param name="patchSize">Height and width of a patch.</param>
    /// <param name="encodedHeight">Height of the encoded frames the model is built for.</param>
    /// <param name="encodedWidth">Width of the encoded frames the model is built for.</param>
    public FuseFormerTransformerLayer([LayerState] int channels, [LayerState] int blocks, [LayerState] int heads, [LayerState] int patchSize,
        [LayerState] int encodedHeight, [LayerState] int encodedWidth)
        : base(new[] { channels, -1, -1 }, new[] { channels, -1, -1 })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (blocks <= 0) throw new ArgumentOutOfRangeException(nameof(blocks));
        if (patchSize <= 0) throw new ArgumentOutOfRangeException(nameof(patchSize));
        if (encodedHeight <= 0) throw new ArgumentOutOfRangeException(nameof(encodedHeight));
        if (encodedWidth <= 0) throw new ArgumentOutOfRangeException(nameof(encodedWidth));
        if (heads <= 0 || 4 * channels % heads != 0)
            throw new ArgumentException($"{heads} heads do not divide {4 * channels} features.", nameof(heads));
        _channels = channels;
        _blocks = blocks;
        _heads = heads;
        _patchSize = patchSize;
        _encodedHeight = encodedHeight;
        _encodedWidth = encodedWidth;

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        _linear = Sizes.Select(s => new DenseLayer<T>(s.Out, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always)).ToArray();
        _positions = new Tensor<T>(new[] { PatchesAlong(encodedHeight) * PatchesAlong(encodedWidth), TokenWidth });
        _compositionBias = new Tensor<T>(new[] { channels, encodedHeight, encodedWidth });
        Draw(random);
        _norms = Enumerable.Range(0, 2 * blocks).Select(_ => new LayerNormalizationLayer<T>(TokenWidth, 1e-5)).ToArray();
        RegisterTrainableParameter(_positions, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_compositionBias, PersistentTensorRole.Biases);
        NoteConstructorInitialization(Drawn);
    }

    private int TokenWidth => 4 * _channels;

    // Sec. 3.3: 10 x floor(4d / (10 k^2)) for tokens of d values, which is 40 at d = 512 and k = 7. Below 4d = 10 k^2 that is zero,
    // which the paper does not cover: small models then take floor(4d / k^2), at least 1.
    private int FusedChannels
    {
        get
        {
            int expanded = 4 * TokenWidth, area = _patchSize * _patchSize, fused = 10 * (expanded / (10 * area));
            return fused > 0 ? fused : Math.Max(1, expanded / area);
        }
    }

    // The paper's patches of 5 and of 7 both lie 3 apart (Sec. 4.2). Smaller ones lie side by side at most, so none is skipped over.
    private int Stride => Math.Min(3, _patchSize);

    private int Padding => _patchSize / 2;

    // At least 1: the padding alone holds all but at most one pixel of a patch.
    private int PatchesAlong(int length) => ((length + 2 * Padding - _patchSize) / Stride) + 1;

    private (int In, int Out)[] Sizes
    {
        get
        {
            int area = _patchSize * _patchSize, patch = _channels * area, fused = FusedChannels * area;
            (int In, int Out)[] block = [(TokenWidth, 3 * TokenWidth), (TokenWidth, TokenWidth), (TokenWidth, fused), (fused, TokenWidth)];
            return Enumerable.Repeat(block, _blocks).SelectMany(sizes => sizes).Concat(new[] { (patch, TokenWidth), (TokenWidth, patch) }).ToArray();
        }
    }

    private Tensor<T>[] Drawn => _linear.SelectMany(layer => new[] { layer.GetWeights(), layer.GetBiases() })
        .Concat(new[] { _positions, _compositionBias }).ToArray();

    // The release draws every linear layer and the positions from a normal distribution of 0.02 and starts all biases at zero.
    [AiDotNet.Attributes.ScalarKernel("One-time initialization from host random draws.")]
    private void Draw(Random random)
    {
        double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
        var sizes = Sizes;
        for (int i = 0; i < sizes.Length; i++) TorchParameters.Linear(Engine, _linear[i], sizes[i].In, sizes[i].Out, () => 0.02 * Normal(), () => 0);
        var positions = _positions.AsWritableSpan();
        for (int i = 0; i < positions.Length; i++) positions[i] = NumOps.FromDouble(0.02 * Normal());
    }

    /// <inheritdoc />
    /// <remarks>A layer that a caller built before the model existed starts again from the model's seed.</remarks>
    protected override void OnRandomSeedAssigned()
    {
        // The base constructor can assign a seed before there is anything to draw.
        if (_linear is null) return;
        var drawn = Drawn;
        if (TryBeginSeededReinitialization(drawn, out var random))
        {
            Draw(random);
            CompleteSeededReinitialization(drawn);
        }

        PropagateSeedToSubLayers();
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 4 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Same(TensorAxis.Channels)),
            new(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
            new(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != _channels)
            throw new ArgumentException($"Expected [frames, {_channels}, height, width], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        int frames = input.Shape[0], height = input.Shape[2], width = input.Shape[3], first = LinearsPerBlock * _blocks;
        var overlaps = Overlaps(height, width);

        var x = Engine.TensorAdd(_linear[first].Forward(Split(input)), Positions(frames, height, width));
        for (int block = 0; block < _blocks; block++)
        {
            int linear = LinearsPerBlock * block;
            x = Engine.TensorAdd(x, Attention(linear, _norms[2 * block].Forward(x)));
            var patches = _linear[linear + 2].Forward(_norms[2 * block + 1].Forward(x));
            var picture = Compose(patches, FusedChannels, frames, height, width);
            picture = Engine.TensorDivide(picture, Engine.TensorBroadcastTo(overlaps, picture._shape));
            x = Engine.TensorAdd(x, _linear[linear + 3].Forward(Engine.ReLU(Split(picture))));
        }

        var composed = Compose(_linear[first + 1].Forward(x), _channels, frames, height, width);
        var bias = SpatialResampling.Resize(Engine, Engine.Reshape(_compositionBias, new[] { 1, _channels, _encodedHeight, _encodedWidth }), height, width);
        return Engine.TensorAdd(input, Engine.TensorAdd(composed, Engine.TensorBroadcastTo(bias, composed._shape)));
    }

    /// <summary>The position of every patch of every frame, <c>[1, T x L, token]</c>.</summary>
    private Tensor<T> Positions(int frames, int height, int width)
    {
        int rows = PatchesAlong(_encodedHeight), columns = PatchesAlong(_encodedWidth), down = PatchesAlong(height), across = PatchesAlong(width);
        var table = _positions;
        if (down != rows || across != columns)
        {
            var grid = Engine.TensorPermute(Engine.Reshape(table, new[] { 1, rows, columns, TokenWidth }), new[] { 0, 3, 1, 2 }).Contiguous();
            table = Engine.TensorPermute(SpatialResampling.Resize(Engine, grid, down, across), new[] { 0, 2, 3, 1 }).Contiguous();
        }

        int perFrame = down * across;
        var repeated = Engine.TensorBroadcastTo(Engine.Reshape(table, new[] { 1, perFrame, TokenWidth }), new[] { frames, perFrame, TokenWidth });
        return Engine.Reshape(repeated.Contiguous(), new[] { 1, frames * perFrame, TokenWidth });
    }

    private int[] Square(int size) => new[] { size, size };

    /// <summary>The patches of all frames after each other, <c>[1, T x L, C x k x k]</c>.</summary>
    private Tensor<T> Split(Tensor<T> picture)
    {
        var columns = Engine.Unfold(picture, Square(_patchSize), Square(Stride), Square(Padding));
        int frames = columns.Shape[0], size = columns.Shape[1], perFrame = columns.Shape[2];
        return Engine.Reshape(Engine.TensorPermute(columns, new[] { 0, 2, 1 }).Contiguous(), new[] { 1, frames * perFrame, size });
    }

    /// <summary>The sum of the patches in their places, <c>[T, C, H, W]</c>.</summary>
    private Tensor<T> Compose(Tensor<T> patches, int channels, int frames, int height, int width)
    {
        int size = channels * _patchSize * _patchSize;
        var columns = Engine.TensorPermute(Engine.Reshape(patches, new[] { frames, patches.Shape[1] / frames, size }), new[] { 0, 2, 1 }).Contiguous();
        return Engine.Fold(columns, new[] { height, width }, Square(_patchSize), Square(Stride), Square(Padding));
    }

    /// <summary>How many patches cover each pixel, <c>[1, 1, H, W]</c>. A last row or column that 3 x 3 patches do not reach counts
    /// as one, so that its sum of zero is not divided by zero. No patch reads it back.</summary>
    private Tensor<T> Overlaps(int height, int width)
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var ones = new Tensor<T>(new[] { 1, 1, height, width });
        ones.AsWritableSpan().Fill(NumOps.One);
        return Engine.TensorMax(Compose(Split(ones), 1, 1, height, width), ones);
    }

    private Tensor<T> Attention(int linear, Tensor<T> x)
    {
        int tokens = x.Shape[1], size = TokenWidth / _heads;
        var all = Engine.TensorPermute(Engine.Reshape(_linear[linear].Forward(x), new[] { tokens, 3, _heads, size }), new[] { 1, 2, 0, 3 }).Contiguous();
        Tensor<T> Part(int part) => Engine.Reshape(Engine.TensorSlice(all, new[] { part, 0, 0, 0 }, new[] { 1, _heads, tokens, size }), new[] { _heads, tokens, size });
        var scores = Engine.BatchMatMul(Engine.TensorMultiplyScalar(Part(0), NumOps.FromDouble(1 / Math.Sqrt(size))), Engine.TensorPermute(Part(1), new[] { 0, 2, 1 }).Contiguous());
        var mixed = Engine.TensorPermute(Engine.BatchMatMul(Engine.Softmax(scores, 2), Part(2)), new[] { 1, 0, 2 }).Contiguous();
        return _linear[linear + 1].Forward(Engine.Reshape(mixed, new[] { 1, tokens, TokenWidth }));
    }

    private IEnumerable<LayerBase<T>> Parts => _linear.Concat<LayerBase<T>>(_norms);

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in Parts) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in Parts) layer.ResetState();
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        try
        {
            if (disposing) AiDotNet.Helpers.DisposeOnceGuard.DisposeAll(Parts, GetType().Name);
        }
        finally
        {
            base.Dispose(disposing);
        }
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(culture);
        metadata["Blocks"] = _blocks.ToString(culture);
        metadata["Heads"] = _heads.ToString(culture);
        metadata["PatchSize"] = _patchSize.ToString(culture);
        metadata["EncodedHeight"] = _encodedHeight.ToString(culture);
        metadata["EncodedWidth"] = _encodedWidth.ToString(culture);
        return metadata;
    }
}

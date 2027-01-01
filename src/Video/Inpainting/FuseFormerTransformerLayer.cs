using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.Video.Inpainting;

/// <summary>
/// The transformer of FuseFormer (Liu et al. 2021, Sec. 3) over the encoded frames of one clip, <c>[T, C, H, W]</c>: a soft split
/// into overlapping patches, blocks of attention over the patches of all frames, and a soft composition added to the input.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>A block is pre-normalized attention and the paper's Fusion Feed Forward Network (F3N): between its two linear layers the
/// patches are put back in the picture, where they overlap they are averaged, and they are cut out again, so that neighbors
/// exchange detail. The widths are those of the authors' release, relative to the channels: a token has 4 values per channel,
/// and F3N holds 40 values per pixel at 128 channels.</para>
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
    public FuseFormerTransformerLayer([LayerState] int channels, [LayerState] int blocks, [LayerState] int heads, [LayerState] int patchSize)
        : base(new[] { channels, -1, -1 }, new[] { channels, -1, -1 })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (blocks <= 0) throw new ArgumentOutOfRangeException(nameof(blocks));
        if (patchSize <= 0) throw new ArgumentOutOfRangeException(nameof(patchSize));
        if (heads <= 0 || 4 * channels % heads != 0)
            throw new ArgumentException($"{heads} heads do not divide {4 * channels} features.", nameof(heads));
        _channels = channels;
        _blocks = blocks;
        _heads = heads;
        _patchSize = patchSize;

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        _linear = Sizes.Select(s => new DenseLayer<T>(s.Out, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always)).ToArray();
        Draw(random);
        _norms = Enumerable.Range(0, 2 * blocks).Select(_ => new LayerNormalizationLayer<T>(Width, 1e-5)).ToArray();
        NoteConstructorInitialization(Drawn);
    }

    private int Width => 4 * _channels;

    private int FusedChannels => Math.Max(1, (int)Math.Round(40.0 * _channels / 128));

    // The paper's 7 x 7 patches lie 3 apart (Sec. 4). Other sizes keep that proportion.
    private int Stride => Math.Max(1, (int)Math.Round(3.0 * _patchSize / 7));

    private int Padding => _patchSize / 2;

    private (int In, int Out)[] Sizes
    {
        get
        {
            int area = _patchSize * _patchSize, patch = _channels * area, fused = FusedChannels * area;
            (int In, int Out)[] block = [(Width, 3 * Width), (Width, Width), (Width, fused), (fused, Width)];
            return Enumerable.Repeat(block, _blocks).SelectMany(sizes => sizes).Concat(new[] { (patch, Width), (Width, patch) }).ToArray();
        }
    }

    private Tensor<T>[] Drawn => _linear.SelectMany(layer => new[] { layer.GetWeights(), layer.GetBiases() }).ToArray();

    // The release draws every linear layer from a normal distribution of 0.02 and starts the biases at zero.
    private void Draw(Random random)
    {
        double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
        var sizes = Sizes;
        for (int i = 0; i < sizes.Length; i++) TorchParameters.Linear(Engine, _linear[i], sizes[i].In, sizes[i].Out, () => 0.02 * Normal(), () => 0);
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

        var x = _linear[first].Forward(Split(input));
        for (int block = 0; block < _blocks; block++)
        {
            int linear = LinearsPerBlock * block;
            x = Engine.TensorAdd(x, Attention(linear, _norms[2 * block].Forward(x)));
            var patches = _linear[linear + 2].Forward(_norms[2 * block + 1].Forward(x));
            var picture = Compose(patches, FusedChannels, frames, height, width);
            picture = Engine.TensorDivide(picture, Engine.TensorBroadcastTo(overlaps, picture._shape));
            x = Engine.TensorAdd(x, _linear[linear + 3].Forward(Engine.ReLU(Split(picture))));
        }

        return Engine.TensorAdd(input, Compose(_linear[first + 1].Forward(x), _channels, frames, height, width));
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

    /// <summary>How many patches cover each pixel, <c>[1, 1, H, W]</c>.</summary>
    private Tensor<T> Overlaps(int height, int width)
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var ones = new Tensor<T>(new[] { 1, 1, height, width });
        ones.AsWritableSpan().Fill(NumOps.One);
        return Compose(Split(ones), 1, 1, height, width);
    }

    private Tensor<T> Attention(int linear, Tensor<T> x)
    {
        int tokens = x.Shape[1], size = Width / _heads;
        var all = Engine.TensorPermute(Engine.Reshape(_linear[linear].Forward(x), new[] { tokens, 3, _heads, size }), new[] { 1, 2, 0, 3 }).Contiguous();
        Tensor<T> Part(int part) => Engine.Reshape(Engine.TensorSlice(all, new[] { part, 0, 0, 0 }, new[] { 1, _heads, tokens, size }), new[] { _heads, tokens, size });
        var scores = Engine.BatchMatMul(Engine.TensorMultiplyScalar(Part(0), NumOps.FromDouble(1 / Math.Sqrt(size))), Engine.TensorPermute(Part(1), new[] { 0, 2, 1 }).Contiguous());
        var mixed = Engine.TensorPermute(Engine.BatchMatMul(Engine.Softmax(scores, 2), Part(2)), new[] { 1, 0, 2 }).Contiguous();
        return _linear[linear + 1].Forward(Engine.Reshape(mixed, new[] { 1, tokens, Width }));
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
        return metadata;
    }
}

using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Video.Inpainting;

/// <summary>
/// The spatial-temporal transformer of STTN (Zeng et al. 2020, Sec. 3.2) over the encoded frames of one clip, <c>[T, C, H, W]</c>:
/// blocks of multi-scale patch-based multi-head attention over the patches of all frames, each followed by a convolutional feed
/// forward network.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>As in the authors' release (model/sttn.py), a block is <c>x + attention(x)</c> followed by <c>x + feedForward(x)</c>, with
/// no normalization. The attention embeds query, key and value with 1 x 1 convolutions and splits their channels among the heads.
/// Each head cuts its channels of every frame into non-overlapping patches of its own size, lets every patch of every frame attend
/// to all of them, puts the patches back, and the heads' results pass a 3 x 3 convolution with LeakyReLU(0.2). The feed forward
/// network is a 3 x 3 convolution of dilation 2 and a 3 x 3 convolution, each followed by LeakyReLU(0.2).</para>
/// <para>The release's four heads use four patch sizes that split its 108 x 60 encoded frames into 1, 3, 6 and 12 patches along
/// each side: one scale per head. Here head <c>h</c> takes scale <c>h mod scales</c>, scale 0 being the whole frame and scale
/// <c>s &gt; 0</c> <c>3 x 2^(s-1)</c> patches along a side. A side is split into the fewest equal patches that are at least that
/// many, so that they tile the frame as the release's do; on its 108 x 60 frames that gives its sizes exactly.</para>
/// <para>The release also keeps every query from the keys of patches that are mostly hole. Here the layer sees only the encoded
/// frames; the network reads the hole from the mask channel its encoder takes in.</para>
/// <para><b>For Beginners:</b> Large patches let a hole be filled with the rough layout another frame shows there, small ones with
/// its fine texture. Every head looks at all frames at once, so what is missing in one frame can be copied from another.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class STTNTransformerLayer<T> : LayerBase<T>, IShapeContract
{
    private const int ConvolutionsPerBlock = 4;
    private const double Slope = 0.2;

    private readonly int _channels;
    private readonly int _blocks;
    private readonly int _heads;
    private readonly int _scales;

    // Per block: query, key and value in one 1 x 1 convolution, the attention's output, then the feed forward network's two.
    private readonly Conv2DLayer<T>[] _convolutions;

    /// <summary>Initializes the transformer.</summary>
    /// <param name="channels">Channels of the encoded frames.</param>
    /// <param name="blocks">Transformer blocks.</param>
    /// <param name="heads">Attention heads. They share the channels, so they have to divide them.</param>
    /// <param name="scales">Patch sizes the heads use, at most one per head.</param>
    public STTNTransformerLayer([LayerState] int channels, [LayerState] int blocks, [LayerState] int heads, [LayerState] int scales)
        : base(new[] { channels, -1, -1 }, new[] { channels, -1, -1 })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (blocks <= 0) throw new ArgumentOutOfRangeException(nameof(blocks));
        if (heads <= 0 || channels % heads != 0)
            throw new ArgumentException($"{heads} heads do not divide {channels} channels.", nameof(heads));
        if (scales <= 0 || scales > heads)
            throw new ArgumentException($"{scales} scales need at least as many heads, not {heads}: every scale is a head's patch size.", nameof(scales));
        _channels = channels;
        _blocks = blocks;
        _heads = heads;
        _scales = scales;

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        _convolutions = Enumerable.Range(0, blocks).SelectMany(_ => new[]
        {
            new Conv2DLayer<T>(channels, 3 * channels, 1, 1, 1, 1, 0, 0),
            new Conv2DLayer<T>(channels, channels, 3, 3, 1, 1, 1, 1),
            new Conv2DLayer<T>(channels, channels, 3, 3, 1, 1, 2, 2, dilationHeight: 2, dilationWidth: 2),
            new Conv2DLayer<T>(channels, channels, 3, 3, 1, 1, 1, 1),
        }).ToArray();
        Draw(random);
        NoteConstructorInitialization(Drawn);
    }

    private Tensor<T>[] Drawn => _convolutions.SelectMany(layer => new[] { layer.Kernel, layer.Bias }).ToArray();

    // The release's InpaintGenerator draws every convolution from a normal distribution of 0.02 and starts all biases at zero
    // (model/sttn.py, BaseNetwork.init_weights with init_type "normal" and gain 0.02).
    [AiDotNet.Attributes.ScalarKernel("One-time initialization from host random draws.")]
    private void Draw(Random random)
    {
        foreach (var layer in _convolutions)
        {
            var kernel = layer.Kernel.AsWritableSpan();
            SeededNoiseTensors.WriteStandardNormalPairs(kernel, random, 0.02);
            layer.Bias.AsWritableSpan().Fill(NumOps.Zero);
            Engine.InvalidatePersistentTensor(layer.Kernel);
            Engine.InvalidatePersistentTensor(layer.Bias);
        }
    }

    /// <inheritdoc />
    /// <remarks>A layer that a caller built before the model existed starts again from the model's seed.</remarks>
    protected override void OnRandomSeedAssigned()
    {
        // The base constructor can assign a seed before there is anything to draw.
        if (_convolutions is null) return;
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
        var slope = NumOps.FromDouble(Slope);
        var x = input;
        for (int block = 0; block < _blocks; block++)
        {
            int first = ConvolutionsPerBlock * block;
            x = Engine.TensorAdd(x, Attention(first, x));
            var hidden = Engine.LeakyReLU(_convolutions[first + 2].Forward(x), slope);
            x = Engine.TensorAdd(x, Engine.LeakyReLU(_convolutions[first + 3].Forward(hidden), slope));
        }

        return x;
    }

    private Tensor<T> Attention(int first, Tensor<T> x)
    {
        int height = x.Shape[2], width = x.Shape[3], size = _channels / _heads;
        var embedded = _convolutions[first].Forward(x);
        var heads = new Tensor<T>[_heads];
        for (int head = 0; head < _heads; head++)
        {
            int scale = head % _scales;
            var patch = new[] { PatchLength(height, scale), PatchLength(width, scale) };
            Tensor<T> Tokens(int part) => Split(Engine.TensorNarrow(embedded, 1, part * _channels + head * size, size).Contiguous(), patch);
            var query = Tokens(0);
            int tokens = query.Shape[1], length = query.Shape[2];
            var scores = Engine.BatchMatMul(Engine.TensorMultiplyScalar(query, NumOps.FromDouble(1 / Math.Sqrt(length))),
                Engine.TensorPermute(Tokens(1), new[] { 0, 2, 1 }).Contiguous());
            heads[head] = Compose(Engine.BatchMatMul(Engine.Softmax(scores, 2), Tokens(2)), x.Shape[0], size, height, width, patch);
        }

        var mixed = _heads == 1 ? heads[0] : Engine.TensorConcatenate(heads, 1);
        return Engine.LeakyReLU(_convolutions[first + 1].Forward(mixed), NumOps.FromDouble(Slope));
    }

    /// <summary>The height or width of a patch of <paramref name="scale"/> along a side of <paramref name="length"/>.</summary>
    private static int PatchLength(int length, int scale)
    {
        long wanted = scale == 0 ? 1 : 3L << Math.Min(scale - 1, 32);
        if (wanted >= length) return 1;
        int count = (int)wanted;
        while (length % count != 0) count++;
        return length / count;
    }

    /// <summary>The patches of all frames after each other, <c>[1, T x L, C x h x w]</c>.</summary>
    private Tensor<T> Split(Tensor<T> picture, int[] patch)
    {
        var columns = Engine.Unfold(picture, patch, patch, new[] { 0, 0 });
        int frames = columns.Shape[0], values = columns.Shape[1], perFrame = columns.Shape[2];
        return Engine.Reshape(Engine.TensorPermute(columns, new[] { 0, 2, 1 }).Contiguous(), new[] { 1, frames * perFrame, values });
    }

    /// <summary>The patches put back in their places, <c>[T, C, H, W]</c>.</summary>
    private Tensor<T> Compose(Tensor<T> patches, int frames, int channels, int height, int width, int[] patch)
    {
        int values = channels * patch[0] * patch[1];
        var columns = Engine.TensorPermute(Engine.Reshape(patches, new[] { frames, patches.Shape[1] / frames, values }), new[] { 0, 2, 1 }).Contiguous();
        return Engine.Fold(columns, new[] { height, width }, patch, patch, new[] { 0, 0 });
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in _convolutions) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in _convolutions) layer.ResetState();
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        try
        {
            if (disposing) AiDotNet.Helpers.DisposeOnceGuard.DisposeAll(_convolutions, GetType().Name);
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
        metadata["Scales"] = _scales.ToString(culture);
        return metadata;
    }
}

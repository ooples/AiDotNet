using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The self-attention block of SAGAN (Zhang et al. 2019, "Self-Attention Generative Adversarial Networks", eq. 1-3)
/// over a [batch, channels, height, width] feature map.
/// </summary>
/// <remarks>
/// <para>
/// With N = height·width positions and 1x1 convolutions f, g (channels → channels/8) and h (channels → channels):
/// s_ij = f(x_i)ᵀ g(x_j), β_ij = softmax_j(s_ij), o_i = Σ_j β_ij h(x_j), and the output is y = γ·o + x with the learned
/// scalar γ initialized to 0, so the block starts as the identity and learns how much non-local evidence to add.
/// This is the form of the authors' PyTorch release (query, key and value convolutions with bias).
/// </para>
/// <para>
/// <b>For Beginners:</b> A convolution only sees a small neighbourhood. This block lets every position look at every
/// other position of the feature map, so far-apart parts of an image (two eyes, the legs of a table) can be made
/// consistent with each other.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[ElementWiseShape(Note = "o = γ·attention(x) + x has the input's shape.")]
[AutoParameters]
internal partial class SelfAttention2DLayer<T> : LayerBase<T>
{
    private readonly int _channels;
    private readonly int _keyChannels;
    private readonly ConvolutionalLayer<T> _query;
    private readonly ConvolutionalLayer<T> _key;
    private readonly ConvolutionalLayer<T> _value;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _gamma;

    /// <summary>Creates the block for feature maps with <paramref name="channels"/> channels.</summary>
    /// <param name="channels">The channel count of the input and output feature map.</param>
    public SelfAttention2DLayer([LayerState] int channels)
        : base(new[] { channels, -1, -1 }, new[] { channels, -1, -1 })
    {
        if (channels <= 0)
            throw new ArgumentOutOfRangeException(nameof(channels), "The channel count must be positive.");
        _channels = channels;
        _keyChannels = Math.Max(1, channels / 8);
        var identity = (IActivationFunction<T>)new IdentityActivation<T>();
        _query = ConvolutionalLayer<T>.WithInputDepth(channels, _keyChannels, kernelSize: 1, stride: 1, padding: 0,
            activationFunction: identity);
        _key = ConvolutionalLayer<T>.WithInputDepth(channels, _keyChannels, kernelSize: 1, stride: 1, padding: 0,
            activationFunction: identity);
        _value = ConvolutionalLayer<T>.WithInputDepth(channels, channels, kernelSize: 1, stride: 1, padding: 0,
            activationFunction: identity);
        _gamma = new Tensor<T>(new[] { 1 });

        RegisterSubLayer(_query);
        RegisterSubLayer(_key);
        RegisterSubLayer(_value);
        RegisterTrainableParameter(_gamma, PersistentTensorRole.Weights);
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>The channels of the query and key projections, channels / 8 (at least 1).</summary>
    public int KeyChannels => _keyChannels;

    internal ConvolutionalLayer<T> Query => _query;
    internal ConvolutionalLayer<T> Key => _key;
    internal ConvolutionalLayer<T> Value => _value;
    internal Tensor<T> Gamma => _gamma;

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        bool unbatched = input.Rank == 3;
        if (!unbatched && input.Rank != 4)
            throw new ArgumentException(
                $"Self-attention takes [batch, channels, height, width] or [channels, height, width]; got rank {input.Rank}.",
                nameof(input));
        var x = unbatched ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] }) : input;
        int batch = x.Shape[0], channels = x.Shape[1], height = x.Shape[2], width = x.Shape[3];
        if (channels != _channels)
            throw new ArgumentException($"The block was built for {_channels} channels; got {channels}.", nameof(input));
        int positions = height * width;

        var f = Engine.Reshape(_query.Forward(x), new[] { batch, _keyChannels, positions });
        var g = Engine.Reshape(_key.Forward(x), new[] { batch, _keyChannels, positions });
        var h = Engine.Reshape(_value.Forward(x), new[] { batch, channels, positions });

        // energy[b, i, j] = f(x_i)·g(x_j); each row i is normalized over the positions j it attends to.
        var energy = Engine.TensorBatchMatMul(Engine.TensorSwapAxes(f, 1, 2), g);
        var attention = Engine.Softmax(energy, 2);
        // o[b, :, i] = Σ_j attention[b, i, j] h[b, :, j]
        var attended = Engine.TensorBatchMatMul(h, Engine.TensorSwapAxes(attention, 1, 2));
        var o = Engine.Reshape(attended, new[] { batch, channels, height, width });

        var gamma = Engine.TensorBroadcastTo(Engine.Reshape(_gamma, new[] { 1, 1, 1, 1 }), new[] { batch, channels, height, width });
        var output = Engine.TensorAdd(Engine.TensorMultiply(gamma, o), x);
        return unbatched ? Engine.Reshape(output, new[] { channels, height, width }) : output;
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _query.ResetState();
        _key.ResetState();
        _value.ResetState();
    }
}

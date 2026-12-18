using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Depthwise 3D convolution (<c>nn.Conv3d(C, C, k, stride, k // 2, groups=C)</c>): every channel of a volume
/// <c>[B, C, D, H, W]</c> is convolved with its own <c>k x k x k</c> filter, plus a per-channel bias.
/// </summary>
/// <remarks>
/// Computed as a sum over the kernel's depth taps of the engine's depthwise 2D convolution applied to every depth
/// slice, so it costs what the depthwise convolution costs and stays on the autodiff tape. The kernel is stored as
/// PyTorch stores it, <c>[C, 1, k, k, k]</c>.
/// </remarks>
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.FeatureExtraction)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Depth, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Depth, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class DepthwiseConv3DLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _channels;
    private readonly int _kernelSize;
    private readonly int _stride;
    private readonly int _padding;

    private Tensor<T> _kernel;   // [channels, 1, k, k, k]

    private Tensor<T> _bias;     // [channels]

    /// <param name="channels">Input and output channels.</param>
    /// <param name="kernelSize">Kernel side (odd).</param>
    /// <param name="stride">1, or 2 to halve every side.</param>
    /// <remarks>Public on the internal type so a saved model can rebuild the layer from its recorded state.</remarks>
    public DepthwiseConv3DLayer([LayerState] int channels, [LayerState] int kernelSize, [LayerState] int stride = 1)
        : base(new[] { channels, -1, -1, -1 }, new[] { channels, -1, -1, -1 }, (IActivationFunction<T>)new IdentityActivation<T>())
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (kernelSize <= 0 || kernelSize % 2 == 0) throw new ArgumentOutOfRangeException(nameof(kernelSize), "The kernel side must be odd.");
        if (stride != 1 && stride != 2) throw new ArgumentOutOfRangeException(nameof(stride), "The stride must be 1 or 2.");
        _channels = channels;
        _kernelSize = kernelSize;
        _stride = stride;
        _padding = kernelSize / 2;
        _kernel = AllocateLazyWeight([channels, 1, kernelSize, kernelSize, kernelSize]);
        _bias = AllocateLazyWeight([channels]);
        // One filter per channel: the fan-in is the kernel volume.
        InitializeLayerWeights(_kernel, kernelSize * kernelSize * kernelSize, channels);
        InitializeLayerBiases(_bias);
        RegisterTrainableParameter(_kernel, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
        // The channel count fixes every parameter; the spatial sides stay free.
        ResolveShapes(new[] { channels, kernelSize, kernelSize, kernelSize },
            new[] { channels, LayerShape.Dynamic, LayerShape.Dynamic, LayerShape.Dynamic });
    }

    /// <inheritdoc/>
    /// <remarks>Batched volumes <c>[B, C, D, H, W]</c>: the channels are kept and each side is the convolution window's
    /// <c>floor((n + 2p − k) / s) + 1</c>.</remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank != 5 ? null : new[]
    {
        new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
        new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(_channels)),
        new OutputAxisContract(TensorAxis.Depth, AxisRelation.Window(TensorAxis.Depth, _kernelSize, _stride, _padding)),
        new OutputAxisContract(TensorAxis.Height, AxisRelation.Window(TensorAxis.Height, _kernelSize, _stride, _padding)),
        new OutputAxisContract(TensorAxis.Width, AxisRelation.Window(TensorAxis.Width, _kernelSize, _stride, _padding)),
    };

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>The kernel <c>[C, 1, k, k, k]</c>.</summary>
    internal Tensor<T> GetKernelTensor() => _kernel;

    /// <summary>The bias <c>[C]</c>.</summary>
    internal Tensor<T> GetBiasTensor() => _bias;

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 5 || input.Shape[1] != _channels)
            throw new ArgumentException($"DepthwiseConv3DLayer needs [B, {_channels}, D, H, W]; got rank {input.Rank}.", nameof(input));
        int b = input.Shape[0], d = input.Shape[2], h = input.Shape[3], w = input.Shape[4];
        int k = _kernelSize, p = _padding;

        // Zero-pad the depth axis, then for each depth tap run the depthwise 2D convolution over every depth slice.
        var zeros = new Tensor<T>(new[] { b, _channels, p, h, w });
        var padded = p > 0 ? Engine.TensorConcatenate(new[] { zeros, input, zeros }, 2) : input;
        int depthOut = d + 2 * p - k + 1;
        Tensor<T>? sum = null;
        int hOut = 0, wOut = 0;
        for (int tap = 0; tap < k; tap++)
        {
            var window = Engine.TensorNarrow(padded, 2, tap, depthOut);                       // [B, C, D', H, W]
            var slices = Engine.Reshape(Engine.TensorPermute(window, new[] { 0, 2, 1, 3, 4 }),
                new[] { b * depthOut, _channels, h, w });                                     // [B·D', C, H, W]
            var filter = Engine.Reshape(Engine.TensorNarrow(_kernel, 2, tap, 1), new[] { _channels, 1, k, k });
            var term = Engine.DepthwiseConv2D(slices, filter, new[] { _stride, _stride }, new[] { p, p });
            hOut = term.Shape[2];
            wOut = term.Shape[3];
            sum = sum is null ? term : Engine.TensorAdd(sum, term);
        }
        if (sum is null) throw new InvalidOperationException("The kernel has no depth taps.");

        var volume = Engine.TensorPermute(Engine.Reshape(sum, new[] { b, depthOut, _channels, hOut, wOut }),
            new[] { 0, 2, 1, 3, 4 });                                                         // [B, C, D', H', W']
        if (_stride == 2)
        {
            // Keep depth positions 0, 2, 4, ...: pad to an even length, split into pairs and take the first of each.
            int kept = (depthOut + 1) / 2;
            if (depthOut % 2 == 1)
                volume = Engine.TensorConcatenate(new[] { volume, new Tensor<T>(new[] { b, _channels, 1, hOut, wOut }) }, 2);
            volume = Engine.Reshape(Engine.TensorNarrow(
                Engine.Reshape(volume, new[] { b, _channels, kept, 2, hOut * wOut }), 3, 0, 1),
                new[] { b, _channels, kept, hOut, wOut });
            depthOut = kept;
        }
        var bias = Engine.TensorBroadcastTo(Engine.Reshape(_bias, new[] { 1, _channels, 1, 1, 1 }),
            new[] { b, _channels, depthOut, hOut, wOut });
        return Engine.TensorAdd(volume, bias);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString();
        metadata["KernelSize"] = _kernelSize.ToString();
        metadata["Stride"] = _stride.ToString();
        return metadata;
    }
}

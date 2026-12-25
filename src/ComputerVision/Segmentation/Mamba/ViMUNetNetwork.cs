using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.Mamba;

/// <summary>
/// ViM-UNet as torch_em builds it (<c>get_vimunet_model</c>): a Vision Mamba encoder and the convolutional decoder of
/// torch_em's <c>UNETR</c> without skip connections, with a sigmoid output.
/// </summary>
/// <remarks>
/// <para>
/// <b>Encoder.</b> torch_em's <c>ViM</c>: the shared <see cref="VimNetwork{T}"/> with a class token in the middle of
/// the sequence, an absolute position table and bidirectional ("v2") Mamba layers, returning every token after the
/// final RMSNorm. The forward drops the sequence's first token (a patch token: torch_em removes index 0 although the
/// class token sits in the middle) and reshapes the remaining tokens to the square patch grid <c>[B, D, g, g]</c>.
/// </para>
/// <para>
/// <b>Decoder.</b> With <c>initial_features</c> 64 the decoder widths are 512, 256, 128 and 64:
/// <list type="bullet">
/// <item><c>deconv1..4</c> upsample the encoder map in a chain (each a bilinear ×2 upsampler with a 1x1 convolution, a
/// 3x3 convolution, BatchNorm and ReLU), giving maps at 2, 4, 8 and 16 times the grid.</item>
/// <item><c>base</c> (a <c>ConvBlock2d</c>: instance norm without affine, 3x3 convolution, ReLU, twice) turns the
/// encoder map into 512 channels; three decoder levels each upsample (bilinear ×2, 1x1 convolution), concatenate the
/// middle channels of the matching <c>deconv</c> map (torch_em's <c>_crop</c> centers the skip on the channel axis as
/// well) and run a <c>ConvBlock2d</c>.</item>
/// <item><c>deconv_out</c> upsamples once more, the result is concatenated with <c>deconv4</c>'s map, then
/// <c>decoder_head</c> (a <c>ConvBlock2d</c>), a 1x1 output convolution and a sigmoid.</item>
/// </list>
/// An image smaller than the encoder's size is padded with zeros at the bottom and right, as the UNETR preprocesses
/// it, and the output is cropped back.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class ViMUNetNetwork<T> : ILayerAliasOwner<T>
{
    /// <inheritdoc />
    /// <remarks>A restore or clone that replaces the model's layers repoints this graph at them, so prediction runs the
    /// restored weights; a saved model of another configuration (another layer count) is rejected.</remarks>
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "ViM-UNet");

    private const int InitialFeatures = 64;
    private static readonly int[] Widths = { InitialFeatures * 8, InitialFeatures * 4, InitialFeatures * 2, InitialFeatures };

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly DeconvolutionBlock[] _deconvolutions;
    private readonly ConvolutionBlock _base;
    private readonly Upsampler[] _samplers;
    private readonly ConvolutionBlock[] _blocks;
    private readonly Upsampler _outputUpsampler;
    private readonly ConvolutionBlock _head;
    private readonly ConvolutionalLayer<T> _outputConvolution;

    /// <summary>Builds the network; its layers are appended to <paramref name="layers"/>.</summary>
    /// <param name="engine">The engine the forward pass runs on.</param>
    /// <param name="layers">The owner's layer list.</param>
    /// <param name="encoder">The Vim encoder's configuration (class token, square image).</param>
    /// <param name="outputChannels">The number of output channels.</param>
    internal ViMUNetNetwork(IEngine engine, List<LayerBase<T>> layers, VimConfiguration encoder, int outputChannels)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        if (encoder is null) throw new ArgumentNullException(nameof(encoder));
        if (!encoder.ClassToken) throw new ArgumentException("ViM-UNet's encoder has a class token.", nameof(encoder));
        if (encoder.ImageHeight != encoder.ImageWidth || encoder.PatchSize != encoder.Stride || encoder.ImageHeight % encoder.PatchSize != 0)
            throw new ArgumentException("ViM-UNet needs a square image that is a whole number of non-overlapping patches.", nameof(encoder));
        if (encoder.PatchSize != 16)
            throw new ArgumentException("The decoder upsamples the patch grid 16 times, so the patches are 16 pixels.", nameof(encoder));
        if (outputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outputChannels));
        _constructionEngine = engine;
        Encoder = new VimNetwork<T>(engine, layers, encoder);

        LayerBase<T> Own(LayerBase<T> layer)
        {
            layers.Add(layer);
            return layer;
        }
        ConvolutionalLayer<T> Convolution(int inputs, int outputs, int kernel)
            => (ConvolutionalLayer<T>)Own(ConvolutionalLayer<T>.WithInputDepth(inputs, outputs, kernel, 1, padding: kernel / 2,
                biasMode: Enums.BiasMode.Always));
        Upsampler Sampler(int inputs, int outputs) => new(Convolution(inputs, outputs, 1));
        ConvolutionBlock Block(int inputs, int outputs)
            => new((InstanceNormalizationLayer<T>)Own(new InstanceNormalizationLayer<T>(inputs, 1e-5, affine: false)),
                Convolution(inputs, outputs, 3),
                (InstanceNormalizationLayer<T>)Own(new InstanceNormalizationLayer<T>(outputs, 1e-5, affine: false)),
                Convolution(outputs, outputs, 3));

        int dim = encoder.Dim;
        _deconvolutions = new DeconvolutionBlock[4];
        for (int i = 0; i < 4; i++)
        {
            int inputs = i == 0 ? dim : Widths[i - 1];
            var sampler = Sampler(inputs, Widths[i]);
            var conv = Convolution(Widths[i], Widths[i], 3);
            var norm = (BatchNormalizationLayer<T>)Own(new BatchNormalizationLayer<T>(Widths[i], 1e-5, 0.9));
            _deconvolutions[i] = new DeconvolutionBlock(sampler, conv, norm);
        }

        _base = Block(dim, Widths[0]);
        _samplers = new Upsampler[3];
        _blocks = new ConvolutionBlock[3];
        for (int i = 0; i < 3; i++)
        {
            _samplers[i] = Sampler(Widths[i], Widths[i + 1]);
            _blocks[i] = Block(Widths[i], Widths[i + 1]);
        }

        _outputUpsampler = Sampler(Widths[3], Widths[3]);
        _head = Block(2 * Widths[3], Widths[3]);
        _outputConvolution = Convolution(Widths[3], outputChannels, 1);
    }

    /// <summary>The Vim encoder.</summary>
    internal VimNetwork<T> Encoder { get; }

    /// <summary>The encoder's image side; smaller images are padded to it.</summary>
    internal int ImageSize => Encoder.Configuration.ImageHeight;

    /// <summary>The sigmoid output <c>[B, outputs, H, W]</c> for images <c>[B, C, H, W]</c> no larger than <see cref="ImageSize"/>.</summary>
    internal Tensor<T> Forward(Tensor<T> images, bool training, Random random)
    {
        if (images is null) throw new ArgumentNullException(nameof(images));
        if (images.Rank != 4) throw new ArgumentException($"Expected images [B, C, H, W], got rank {images.Rank}.", nameof(images));
        int batch = images.Shape[0], channels = images.Shape[1], height = images.Shape[2], width = images.Shape[3];
        int size = ImageSize;
        if (height > size || width > size)
            throw new ArgumentException($"The image {height}x{width} is larger than the encoder's {size}x{size}.", nameof(images));

        var x = images;
        if (width < size) x = _engine.TensorConcatenate(new[] { x, new Tensor<T>(new[] { batch, channels, height, size - width }) }, 3);
        if (height < size) x = _engine.TensorConcatenate(new[] { x, new Tensor<T>(new[] { batch, channels, size - height, size }) }, 2);

        var c = Encoder.Configuration;
        var tokens = Encoder.Forward(x, training, random);                                       // [B, M + 1, D]
        int grid = c.GridHeight;
        var kept = _engine.TensorNarrow(tokens, 1, 1, c.Patches);                                 // torch_em drops token 0
        var map = _engine.TensorPermute(_engine.Reshape(kept, new[] { batch, grid, grid, c.Dim }), new[] { 0, 3, 1, 2 });

        var skips = new Tensor<T>[4];
        var z = map;
        for (int i = 0; i < 4; i++) skips[i] = z = _deconvolutions[i].Forward(_engine, z);

        var y = _base.Forward(_engine, map);
        for (int i = 0; i < 3; i++)
        {
            y = _samplers[i].Forward(_engine, y);
            var skip = skips[i];
            int wanted = y.Shape[1];
            skip = _engine.TensorNarrow(skip, 1, (skip.Shape[1] - wanted) / 2, wanted);
            y = _blocks[i].Forward(_engine, _engine.TensorConcatenate(new[] { y, skip }, 1));
        }

        y = _outputUpsampler.Forward(_engine, y);
        y = _head.Forward(_engine, _engine.TensorConcatenate(new[] { y, skips[3] }, 1));
        y = _engine.Sigmoid(_outputConvolution.Forward(y));
        if (height < size) y = _engine.TensorNarrow(y, 2, 0, height);
        if (width < size) y = _engine.TensorNarrow(y, 3, 0, width);
        return y;
    }

    /// <summary>Loads torch_em's ViM-UNet state dict (<c>encoder.*</c> without its unused classifier head, then the decoder).</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        Encoder.LoadTorchWeights(source, "encoder.");
        for (int i = 0; i < 4; i++) _deconvolutions[i].Load(source, $"deconv{i + 1}.block");
        _base.Load(source, "base.block");
        for (int i = 0; i < 3; i++)
        {
            _samplers[i].Load(source, $"decoder.samplers.{i}");
            _blocks[i].Load(source, $"decoder.blocks.{i}.block");
        }
        _outputUpsampler.Load(source, "deconv_out");
        _head.Load(source, "decoder_head.block");
        LoadConvolution(_outputConvolution, source, "out_conv");
    }

    private static void LoadConvolution(ConvolutionalLayer<T> conv, TorchTensorSource source, string prefix)
    {
        int k = conv.KernelSize;
        TorchParameters.Conv2d(conv, source, prefix + ".weight", new[] { conv.OutputDepth, conv.InputDepth, k, k }, prefix + ".bias");
    }

    /// <summary>torch_em's <c>Upsampler2d</c>: bilinear ×2 (<c>align_corners=False</c>), then a 1x1 convolution.</summary>
    private sealed class Upsampler
    {
        private readonly ConvolutionalLayer<T> _conv;

        internal Upsampler(ConvolutionalLayer<T> conv) => _conv = conv;

        internal Tensor<T> Forward(IEngine engine, Tensor<T> x)
            => _conv.Forward(SpatialResampling.Resize(engine, x, 2 * x.Shape[2], 2 * x.Shape[3]));

        internal void Load(TorchTensorSource source, string prefix) => LoadConvolution(_conv, source, prefix + ".conv");
    }

    /// <summary>torch_em's <c>ConvBlock2d</c> with instance norm: norm, 3x3 convolution, ReLU, twice.</summary>
    private sealed class ConvolutionBlock
    {
        private readonly InstanceNormalizationLayer<T> _norm1, _norm2;
        private readonly ConvolutionalLayer<T> _conv1, _conv2;

        internal ConvolutionBlock(InstanceNormalizationLayer<T> norm1, ConvolutionalLayer<T> conv1,
            InstanceNormalizationLayer<T> norm2, ConvolutionalLayer<T> conv2)
        {
            _norm1 = norm1;
            _conv1 = conv1;
            _norm2 = norm2;
            _conv2 = conv2;
        }

        internal Tensor<T> Forward(IEngine engine, Tensor<T> x)
            => engine.ReLU(_conv2.Forward(_norm2.Forward(engine.ReLU(_conv1.Forward(_norm1.Forward(x))))));

        internal void Load(TorchTensorSource source, string prefix)
        {
            LoadConvolution(_conv1, source, prefix + ".1");
            LoadConvolution(_conv2, source, prefix + ".4");
        }
    }

    /// <summary>torch_em's <c>Deconv2DBlock</c> with the resampling upsampler: upsample, 3x3 convolution, BatchNorm, ReLU.</summary>
    private sealed class DeconvolutionBlock
    {
        private readonly Upsampler _sampler;
        private readonly ConvolutionalLayer<T> _conv;
        private readonly BatchNormalizationLayer<T> _norm;

        internal DeconvolutionBlock(Upsampler sampler, ConvolutionalLayer<T> conv, BatchNormalizationLayer<T> norm)
        {
            _sampler = sampler;
            _conv = conv;
            _norm = norm;
        }

        internal Tensor<T> Forward(IEngine engine, Tensor<T> x)
            => engine.ReLU(_norm.Forward(_conv.Forward(_sampler.Forward(engine, x))));

        internal void Load(TorchTensorSource source, string prefix)
        {
            _sampler.Load(source, prefix + ".0");
            LoadConvolution(_conv, source, prefix + ".1.block");
            TorchParameters.BatchNorm(_norm, source, prefix + ".2.", _conv.OutputDepth);
        }
    }
}

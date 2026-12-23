using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.Control;

/// <summary>
/// BrushNet's second network (Ju et al. 2024, section 4.1): a copy of the text-to-image U-Net without its attention, which reads
/// the noisy latent, the latent of the image with the hole and the mask. A 1x1 convolution that starts at zero follows every
/// layer; its output is added to the same layer of the U-Net.
/// </summary>
/// <remarks>
/// It starts from the U-Net's weights, as the official <c>BrushNetModel.from_unet</c> does. The input convolution's weights serve
/// both latents and are 0 for the mask. They are copied when the network is first used, so building a model allocates nothing.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class BrushNetBranch<T> : ControlLayerSet<T>
{
    private readonly UNetNoisePredictor<T> _unet;
    private readonly UNetNoisePredictor<T>.ConvolutionalCopy _copy;
    private readonly List<ConvolutionalLayer<T>> _encoderOutputs = new();
    private readonly ConvolutionalLayer<T> _middleOutput;
    private readonly List<ConvolutionalLayer<T>> _decoderOutputs = new();
    private readonly int _latentChannels;

    internal BrushNetBranch(UNetNoisePredictor<T> unet)
    {
        _unet = unet ?? throw new ArgumentNullException(nameof(unet));
        _latentChannels = unet.InputChannels;
        _copy = unet.CreateConvolutionalCopy(2 * _latentChannels + 1);

        int width = unet.BaseChannels;
        _encoderOutputs.Add(Output(width));
        foreach (var block in _copy.Encoder)
        {
            if (block.Downsample is null) width = block.AttentionChannels;
            _encoderOutputs.Add(Output(width));
        }

        _middleOutput = Output(width);
        foreach (var block in _copy.Decoder)
        {
            if (block.Upsample is null) width = block.AttentionChannels;
            _decoderOutputs.Add(Output(width));
        }
    }

    private static ConvolutionalLayer<T> Output(int width) => ControlResiduals.ZeroConvolution<T>(width, width, kernelSize: 1);

    /// <summary>Whether the network has its starting weights: the U-Net's, or ones it was given.</summary>
    internal bool IsInitialized { get; set; }

    /// <inheritdoc />
    protected override IEnumerable<ILayer<T>> Layers() =>
        _copy.Layers().Concat(_encoderOutputs).Append(_middleOutput).Concat(_decoderOutputs);

    /// <summary>Every layer, for a caller that switches them between training and prediction.</summary>
    internal IEnumerable<ILayer<T>> AllLayers => Layers();

    /// <inheritdoc />
    protected override void OnParametersSet() => IsInitialized = true;

    /// <inheritdoc />
    protected override void EnsureReady() => EnsureInitialized();

    /// <summary>Copies the U-Net's weights unless the network already has its own.</summary>
    internal void EnsureInitialized()
    {
        if (IsInitialized || LayerBase<T>.IsInferringShapes) return;
        ControlResiduals.CopyLayers(_unet.PairConvolutionalCopy(_copy));

        var source = _unet.InputConvolution;
        source.MaterializeParameters();
        _copy.InputConv.MaterializeParameters();
        var engine = AiDotNetEngine.Current;
        var filters = source.GetFilters();
        var noMask = new Tensor<T>(new[] { filters.Shape[0], 1, filters.Shape[2], filters.Shape[3] });
        Copy(engine.TensorConcatenate(new[] { filters, filters, noMask }, 1), _copy.InputConv.GetFilters());
        if (source.GetBiases() is { } bias && _copy.InputConv.GetBiases() is { } biasCopy) Copy(bias, biasCopy);
        IsInitialized = true;
    }

    private static void Copy(Tensor<T> source, Tensor<T> destination)
    {
        source.Contiguous().Data.Span.CopyTo(destination.Data.Span);
        AiDotNetEngine.Current.InvalidatePersistentTensor(destination);
    }

    /// <summary>What the network adds to the U-Net's layers.</summary>
    /// <param name="noisySample">The noisy latent.</param>
    /// <param name="mask">The mask at the latent's size: 1 where the image is drawn, 0 where it is kept.</param>
    /// <param name="maskedLatent">The latent of the image whose masked area is black.</param>
    /// <param name="sinusoid">The timestep's sinusoids.</param>
    /// <param name="conditioning">The text, of which only an SDXL network reads the pooled part.</param>
    /// <param name="scale">The conditioning scale.</param>
    /// <param name="guessMode">Whether the scale rises over the layers from a tenth of <paramref name="scale"/>.</param>
    internal UNetNoisePredictor<T>.LayerAdditions Forward(
        Tensor<T> noisySample, Tensor<T> mask, Tensor<T> maskedLatent, Tensor<T> sinusoid, Tensor<T>? conditioning,
        double scale, bool guessMode)
    {
        EnsureInitialized();
        var engine = AiDotNetEngine.Current;
        // The published network's mask says what is kept.
        var kept = engine.ScalarMinusTensor(MathHelper.GetNumericOperations<T>().One, mask);
        var features = _unet.ForwardConvolutionalCopy(_copy,
            engine.TensorConcatenate(new[] { noisySample, maskedLatent, kept }, 1), noisySample, sinusoid, conditioning);

        int count = _encoderOutputs.Count + 1 + _decoderOutputs.Count;
        double Scale(int layer) => guessMode ? scale * Math.Pow(10.0, -1.0 + (double)layer / (count - 1)) : scale;
        Tensor<T> Add(ConvolutionalLayer<T> output, Tensor<T> feature, int layer) =>
            ControlResiduals.Scale(output.Forward(feature), Scale(layer));

        int middle = _encoderOutputs.Count;
        return new UNetNoisePredictor<T>.LayerAdditions(
            _encoderOutputs.Select((output, i) => Add(output, features.Encoder[i], i)).ToList(),
            Add(_middleOutput, features.Middle, middle),
            _decoderOutputs.Select((output, i) => Add(output, features.Decoder[i], middle + 1 + i)).ToList());
    }

    /// <summary>Loads the state dict of an official <c>BrushNetModel</c> with the sizes of this network.</summary>
    /// <exception cref="System.IO.InvalidDataException">A tensor is missing or has another shape.</exception>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        _unet.LoadConvolutionalCopy(_copy, 2 * _latentChannels + 1, source);
        for (int i = 0; i < _encoderOutputs.Count; i++) Load(_encoderOutputs[i], $"brushnet_down_blocks.{i}");
        Load(_middleOutput, "brushnet_mid_block");
        for (int i = 0; i < _decoderOutputs.Count; i++) Load(_decoderOutputs[i], $"brushnet_up_blocks.{i}");
        IsInitialized = true;

        void Load(ConvolutionalLayer<T> layer, string name) =>
            UNetNoisePredictor<T>.Load(layer, layer.InputDepth, layer.OutputDepth, 1, source, name);
    }
}

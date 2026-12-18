using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.Control;

/// <summary>
/// A light control branch that mirrors a U-Net's encoder levels with one convolution per encoder block and turns its
/// features into residuals for the U-Net's skip connections and middle block through zero convolutions.
/// </summary>
/// <remarks>
/// <para>
/// The control image is encoded onto the latent grid by the ControlNet hint encoder (cldm.py <c>input_hint_block</c>).
/// When the branch reads the noisy latent (a reduced ControlNet), the latent's own input convolution is added to it, as
/// a ControlNet adds its encoded hint after the input convolution. One 3x3 convolution then follows each of the
/// U-Net's encoder blocks (stride 2 at its downsamples, so every feature lands at its skip's resolution) at
/// <c>1 / widthDivisor</c> of the U-Net's width, and a 1x1 zero convolution maps each to the skip's width, plus one for
/// the input convolution's skip (on the encoded control image) and one for the middle block. The U-Net adds the residuals to its skips and middle block, as for a ControlNet (Zhang et al.
/// 2023, section 3.3). With the zero convolutions a fresh branch leaves the base prediction unchanged.
/// </para>
/// <para>
/// Unlike <see cref="ControlNetBranch{T}"/> it holds no copy of the U-Net's residual, attention or cross-attention
/// blocks and does not read the timestep or text, which is what makes it light.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class ControlFeaturePyramid<T> : ControlLayerSet<T>
{
    private readonly UNetNoisePredictor<T> _unet;
    private readonly List<ConvolutionalLayer<T>> _hintEncoder;
    private readonly ConvolutionalLayer<T>? _latentInput;
    private readonly ConvolutionalLayer<T> _inputZero;
    private readonly List<(bool Downsample, ConvolutionalLayer<T> Conv, ConvolutionalLayer<T> Zero)> _levels;
    private readonly ConvolutionalLayer<T> _middleConv;
    private readonly ConvolutionalLayer<T> _middleZero;

    /// <summary>The number of control-image channels the branch reads.</summary>
    internal int HintChannels { get; }

    /// <summary>Whether the branch reads the noisy latent as well as the control image.</summary>
    internal bool ReadsLatent => _latentInput is not null;

    /// <summary>The zero convolutions on the skip features, in skip order, then the middle block's.</summary>
    internal IReadOnlyList<ConvolutionalLayer<T>> ZeroConvolutions =>
        new[] { _inputZero }.Concat(_levels.Select(level => level.Zero)).Append(_middleZero).ToList();

    /// <summary>Builds a branch for <paramref name="unet"/>.</summary>
    /// <param name="unet">The U-Net whose skips and middle block receive the residuals.</param>
    /// <param name="hintChannels">Channels of the control image.</param>
    /// <param name="readsLatent">Whether the branch also reads the noisy latent.</param>
    /// <param name="widthDivisor">The branch's width as a fraction of the U-Net's (1 for the same width).</param>
    internal ControlFeaturePyramid(UNetNoisePredictor<T> unet, int hintChannels, bool readsLatent, int widthDivisor)
    {
        _unet = unet ?? throw new ArgumentNullException(nameof(unet));
        if (hintChannels <= 0) throw new ArgumentOutOfRangeException(nameof(hintChannels));
        if (widthDivisor <= 0) throw new ArgumentOutOfRangeException(nameof(widthDivisor));
        HintChannels = hintChannels;

        int Width(int channels) => Math.Max(1, channels / widthDivisor);

        var (layout, middleChannels) = unet.ControlResidualLayout();
        int width = Width(unet.BaseChannels);
        var (hint, hintWidth) = ControlResiduals.HintEncoder<T>(hintChannels);
        hint.Add(ControlResiduals.Convolution<T>(hintWidth, width, 3, 1, silu: false));
        _hintEncoder = hint;
        if (readsLatent)
            _latentInput = ControlResiduals.Convolution<T>(unet.InputChannels, width, 3, 1, silu: false);

        // One zero projection per U-Net skip connection: the input convolution's, then every encoder block's.
        _inputZero = ControlResiduals.ZeroConvolution<T>(width, unet.BaseChannels, 1);
        _levels = new List<(bool, ConvolutionalLayer<T>, ConvolutionalLayer<T>)>(layout.Count);
        foreach (var (downsample, channels) in layout)
        {
            if (downsample)
            {
                _levels.Add((true, ControlResiduals.Convolution<T>(width, width, 3, 2, silu: true),
                    ControlResiduals.ZeroConvolution<T>(width, channels, 1)));
                continue;
            }

            int levelWidth = Width(channels);
            _levels.Add((false, ControlResiduals.Convolution<T>(width, levelWidth, 3, 1, silu: true),
                ControlResiduals.ZeroConvolution<T>(levelWidth, channels, 1)));
            width = levelWidth;
        }

        int middleWidth = Width(middleChannels);
        _middleConv = ControlResiduals.Convolution<T>(width, middleWidth, 3, 1, silu: true);
        _middleZero = ControlResiduals.ZeroConvolution<T>(middleWidth, middleChannels, 1);
    }

    /// <inheritdoc />
    protected override IEnumerable<ILayer<T>> Layers()
    {
        foreach (var conv in _hintEncoder) yield return conv;
        if (_latentInput is not null) yield return _latentInput;
        yield return _inputZero;
        foreach (var (_, conv, zero) in _levels)
        {
            yield return conv;
            yield return zero;
        }
        yield return _middleConv;
        yield return _middleZero;
    }

    /// <summary>Encodes the control image onto the latent grid at the branch's first width.</summary>
    /// <param name="controlImage">The control image, [batch, hint channels, 8 x latent height, 8 x latent width].</param>
    internal Tensor<T> EncodeHint(Tensor<T> controlImage)
    {
        if (controlImage is null) throw new ArgumentNullException(nameof(controlImage));
        if (controlImage.Shape.Length != 4 || controlImage.Shape[1] != HintChannels)
            throw new ArgumentException(
                $"The control image must be [batch, {HintChannels}, height, width]; got [{string.Join(", ", controlImage.Shape)}].",
                nameof(controlImage));
        return ControlResiduals.InInferenceMode(_hintEncoder, () =>
        {
            var x = controlImage;
            foreach (var conv in _hintEncoder) x = conv.Forward(x);
            return x;
        });
    }

    /// <summary>Computes the residuals for the U-Net's skip connections and middle block.</summary>
    /// <param name="noisyLatent">The noisy latent; read only when <see cref="ReadsLatent"/>.</param>
    /// <param name="encodedHint">The control image encoded by <see cref="EncodeHint"/>.</param>
    internal (List<Tensor<T>> Skips, Tensor<T> Middle) ComputeResiduals(Tensor<T> noisyLatent, Tensor<T> encodedHint) =>
        ControlResiduals.InInferenceMode(Layers(), () => ForwardResiduals(noisyLatent, encodedHint));

    private (List<Tensor<T>> Skips, Tensor<T> Middle) ForwardResiduals(Tensor<T> noisyLatent, Tensor<T> encodedHint)
    {
        var x = encodedHint;
        if (_latentInput is not null)
        {
            var latentFeatures = _latentInput.Forward(noisyLatent);
            if (!latentFeatures.Shape.ToArray().SequenceEqual(x.Shape.ToArray()))
                throw new ArgumentException(
                    $"The encoded control image [{string.Join(", ", x.Shape)}] does not match the latent's features " +
                    $"[{string.Join(", ", latentFeatures.Shape)}]; the control image must be 8 times the latent's size.",
                    nameof(encodedHint));
            x = AiDotNetEngine.Current.TensorAdd(latentFeatures, x);
        }

        var skips = new List<Tensor<T>> { _inputZero.Forward(x) };
        foreach (var (_, conv, zero) in _levels)
        {
            x = conv.Forward(x);
            skips.Add(zero.Forward(x));
        }
        return (skips, _middleZero.Forward(_middleConv.Forward(x)));
    }

    /// <summary>Predicts noise with this branch's residuals, scaled by <paramref name="strength"/>, in the U-Net.</summary>
    internal Tensor<T> PredictNoise(
        UNetNoisePredictor<T> unet, Tensor<T> noisyLatent, int timestep, Tensor<T>? conditioning, Tensor<T> encodedHint,
        double strength)
    {
        if (!ReferenceEquals(unet, _unet))
            throw new ArgumentException("The control branch was built for a different U-Net.", nameof(unet));
        var (skips, middle) = ComputeResiduals(noisyLatent, encodedHint);
        return unet.PredictNoiseWithControlResiduals(
            noisyLatent, timestep, conditioning, ControlResiduals.Scale(skips, strength), ControlResiduals.Scale(middle, strength));
    }
}

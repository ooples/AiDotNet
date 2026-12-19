using AiDotNet.ActivationFunctions;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Helpers;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.Control;

/// <summary>
/// The ControlNet of Zhang et al. (2023), "Adding Conditional Control to Text-to-Image Diffusion Models": a trainable
/// copy of a U-Net's encoder and middle block, a small network that encodes the control image to the latent's
/// resolution, and zero convolutions that turn the copy's features into residuals for the locked U-Net.
/// </summary>
/// <remarks>
/// <para>
/// Section 3.2: the copy reads the noisy latent, the timestep and the text like the locked U-Net, plus the encoded
/// control image added after its input convolution. Each of its encoder outputs and its middle-block output passes
/// through a 1x1 convolution initialized to zero, and the locked U-Net adds the result to the matching skip connection
/// and to its middle-block output (section 3.3). With the zero initialization the residuals start at exactly zero, so
/// an untrained ControlNet leaves the base model's prediction unchanged.
/// </para>
/// <para>
/// The control-image encoder follows the reference implementation's <c>input_hint_block</c> (cldm.py): 3x3
/// convolutions of widths 16, 16, 32, 32, 96, 96 and 256 with SiLU, three of them stride 2, so a control image eight
/// times the latent's size lands on the latent grid; a final zero-initialized 3x3 convolution maps it to the U-Net's
/// base width.
/// </para>
/// <para>
/// The residuals follow the U-Net's own skip layout: one per encoder residual block (the decoder's skip inputs) and one
/// for the middle block.
/// </para>
/// <para>
/// Section 3.2 also fixes the copy's starting point: it is a copy of the locked U-Net's encoder and middle block, not a
/// fresh draw. The copy is taken when the branch's weights are first needed (its first residual computation or its
/// first <see cref="GetParameters"/>), not at construction, so building a ControlNet does not materialize the base
/// U-Net's weights. Weights given to <see cref="SetParameters"/> before then (a checkpoint) win and the copy is skipped;
/// a clone carries the source's state with <see cref="IsInitialized"/>.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class ControlNetBranch<T> : IParameterSource<T>, AiDotNet.Models.Parameters.IParameterLayoutSource
{
    /// <summary>The control-image encoder's widths and strides (cldm.py input_hint_block), before the zero projection.</summary>
    private static readonly (int Width, int Stride)[] HintStages =
    {
        (16, 1), (16, 1), (32, 2), (32, 1), (96, 2), (96, 1), (256, 2),
    };

    private readonly ConvolutionalLayer<T> _inputConv;
    private readonly DenseLayer<T> _timeMlp1;
    private readonly DenseLayer<T> _timeMlp2;
    private readonly DenseLayer<T>? _addMlp1;
    private readonly DenseLayer<T>? _addMlp2;
    private readonly List<UNetNoisePredictor<T>.UNetBlock> _encoderBlocks;
    private readonly List<UNetNoisePredictor<T>.UNetBlock> _middleBlocks;
    private readonly List<ConvolutionalLayer<T>> _hintBlock;
    private readonly List<ConvolutionalLayer<T>> _zeroConvs;
    private readonly ConvolutionalLayer<T> _middleZeroConv;

    /// <summary>The locked U-Net whose encoder and middle block the copy starts from.</summary>
    private readonly UNetNoisePredictor<T> _unet;

    /// <summary>Whether the copy holds its starting weights: copied from the U-Net, or set from outside.</summary>
    private bool _initialized;

    /// <summary>The number of control-image channels the branch reads.</summary>
    internal int HintChannels { get; }

    /// <summary>The zero convolutions on the encoder outputs, in skip order.</summary>
    internal IReadOnlyList<ConvolutionalLayer<T>> ZeroConvolutions => _zeroConvs;

    /// <summary>The zero convolution on the middle-block output.</summary>
    internal ConvolutionalLayer<T> MiddleZeroConvolution => _middleZeroConv;

    /// <summary>
    /// Builds a ControlNet for <paramref name="unet"/>: the encoder copy takes the U-Net's exact topology.
    /// </summary>
    /// <param name="unet">The locked U-Net whose encoder is copied.</param>
    /// <param name="hintChannels">Channels of the control image (1 for an edge map, 3 for an RGB map).</param>
    internal ControlNetBranch(UNetNoisePredictor<T> unet, int hintChannels)
    {
        if (unet is null) throw new ArgumentNullException(nameof(unet));
        if (hintChannels <= 0) throw new ArgumentOutOfRangeException(nameof(hintChannels));

        HintChannels = hintChannels;
        _unet = unet;
        var copy = unet.CreateEncoderCopy();
        _inputConv = copy.InputConv;
        _timeMlp1 = copy.TimeMlp1;
        _timeMlp2 = copy.TimeMlp2;
        _addMlp1 = copy.AddMlp1;
        _addMlp2 = copy.AddMlp2;
        _encoderBlocks = copy.Encoder;
        _middleBlocks = copy.Middle;

        _hintBlock = new List<ConvolutionalLayer<T>>();
        int channels = hintChannels;
        foreach (var (width, stride) in HintStages)
        {
            _hintBlock.Add(ConvolutionalLayer<T>.WithInputDepth(
                channels, width, kernelSize: 3, stride: stride, padding: 1,
                activationFunction: new SiLUActivation<T>(),
                initializationStrategy: InitializationStrategies<T>.Lazy));
            channels = width;
        }
        _hintBlock.Add(ZeroConvolution(channels, unet.BaseChannels, kernelSize: 3));

        // One zero convolution per U-Net skip connection: the input convolution's output, then every encoder block's
        // output, downsamplers included (diffusers' controlnet_down_blocks).
        var (layout, _) = unet.ControlResidualLayout();
        _zeroConvs = new List<ConvolutionalLayer<T>> { ZeroConvolution(unet.BaseChannels, unet.BaseChannels, kernelSize: 1) };
        foreach (var (_, width) in layout)
            _zeroConvs.Add(ZeroConvolution(width, width, kernelSize: 1));

        int middleChannels = _middleBlocks.Count > 0 ? _middleBlocks[0].AttentionChannels : unet.BaseChannels;
        _middleZeroConv = ZeroConvolution(middleChannels, middleChannels, kernelSize: 1);
    }

    /// <summary>Whether the copy holds its starting weights yet: copied from the U-Net, or set from outside.</summary>
    /// <remarks>
    /// Set by the model's clone from the source branch: a copy-on-write clone binds the source's tensors directly, so
    /// without the flag the clone's first use would replace trained weights with the U-Net's.
    /// </remarks>
    internal bool IsInitialized
    {
        get => _initialized;
        set => _initialized = value;
    }

    /// <summary>Each layer of the U-Net the copy starts from, with the copy's layer.</summary>
    internal IReadOnlyList<(ILayer<T> Source, ILayer<T> Copy)> CopiedLayers() =>
        _unet.PairEncoderCopyLayers(_inputConv, _timeMlp1, _timeMlp2, _encoderBlocks, _middleBlocks, _addMlp1, _addMlp2);

    /// <summary>
    /// Copies the locked U-Net's input convolution, time-embedding projection, encoder and middle block into the
    /// trainable copy (Zhang et al. 2023, section 3.2), once, unless weights were already given to the branch.
    /// </summary>
    internal void EnsureInitializedFromBase()
    {
        // Shape inference allocates nothing, so it must not trigger the copy either.
        if (_initialized || LayerBase<T>.IsInferringShapes) return;

        foreach (var (source, copy) in CopiedLayers())
        {
            if (copy is LayerBase<T> target) target.MaterializeParameters();
            if (source is LayerBase<T> from) from.MaterializeParameters();
            AiDotNet.Models.Parameters.ParameterTransfer.CopyLayer(source, copy);
        }

        _initialized = true;
    }

    private static ConvolutionalLayer<T> ZeroConvolution(int inputChannels, int outputChannels, int kernelSize) =>
        ConvolutionalLayer<T>.WithInputDepth(
            inputChannels, outputChannels, kernelSize, stride: 1, padding: kernelSize / 2,
            activationFunction: new IdentityActivation<T>(),
            initializationStrategy: InitializationStrategies<T>.Zero);

    /// <summary>Encodes a control image onto the latent grid at the U-Net's base width.</summary>
    /// <param name="controlImage">The control image, [batch, hint channels, 8 x latent height, 8 x latent width].</param>
    /// <summary>
    /// The copy's input-convolution features of <paramref name="noisyLatent"/> (diffusers' conv_in output before the
    /// control image is added), for models such as ControlNet-Union that derive the addition from them.
    /// </summary>
    internal Tensor<T> InputFeatures(Tensor<T> noisyLatent)
    {
        if (noisyLatent is null) throw new ArgumentNullException(nameof(noisyLatent));
        EnsureInitializedFromBase();
        return ControlResiduals.InInferenceMode(new ILayer<T>[] { _inputConv }, () => _inputConv.Forward(noisyLatent));
    }

    internal Tensor<T> EncodeHint(Tensor<T> controlImage)
    {
        controlImage = ControlResiduals.AsHintImage(controlImage, HintChannels);

        return ControlResiduals.InInferenceMode(_hintBlock, () =>
        {
            var x = controlImage;
            foreach (var conv in _hintBlock) x = conv.Forward(x);
            return x;
        });
    }

    /// <summary>
    /// Runs the encoder copy on the noisy latent with the encoded control image and returns the zero-convolution
    /// residuals for the locked U-Net's skip connections and middle block.
    /// </summary>
    /// <param name="unet">The locked U-Net the branch was built for.</param>
    /// <param name="noisyLatent">The noisy latent the U-Net reads.</param>
    /// <param name="timestep">The timestep.</param>
    /// <param name="conditioning">Optional cross-attention conditioning.</param>
    /// <param name="encodedHint">The control image encoded by <see cref="EncodeHint"/>.</param>
    /// <param name="addedTimeEmbedding">
    /// Optional embedding added to the copy's time embedding (ControlNet-Union's control-type embedding).
    /// </param>
    internal (List<Tensor<T>> Skips, Tensor<T> Middle) ComputeResiduals(
        UNetNoisePredictor<T> unet, Tensor<T> noisyLatent, int timestep, Tensor<T>? conditioning, Tensor<T> encodedHint,
        Tensor<T>? addedTimeEmbedding = null)
    {
        if (unet is null) throw new ArgumentNullException(nameof(unet));
        if (!ReferenceEquals(unet, _unet))
            throw new ArgumentException("The ControlNet was built for a different U-Net.", nameof(unet));
        EnsureInitializedFromBase();
        return ControlResiduals.InInferenceMode(Layers(), () => ForwardResiduals(
            unet, noisyLatent, timestep, conditioning, encodedHint, addedTimeEmbedding));
    }

    private (List<Tensor<T>> Skips, Tensor<T> Middle) ForwardResiduals(
        UNetNoisePredictor<T> unet, Tensor<T> noisyLatent, int timestep, Tensor<T>? conditioning, Tensor<T> encodedHint,
        Tensor<T>? addedTimeEmbedding)
    {
        var (skips, middle) = unet.ForwardEncoderCopy(
            _inputConv, _timeMlp1, _timeMlp2, _encoderBlocks, _middleBlocks,
            noisyLatent, timestep, conditioning, encodedHint, addedTimeEmbedding, _addMlp1, _addMlp2);

        if (skips.Count != _zeroConvs.Count)
            throw new InvalidOperationException(
                $"The encoder copy produced {skips.Count} skip features for {_zeroConvs.Count} zero convolutions.");

        var residuals = new List<Tensor<T>>(skips.Count);
        for (int i = 0; i < skips.Count; i++) residuals.Add(_zeroConvs[i].Forward(skips[i]));
        return (residuals, _middleZeroConv.Forward(middle));
    }

    /// <summary>
    /// Predicts noise with this ControlNet's residuals, scaled by <paramref name="strength"/>, added to the locked
    /// U-Net's skip connections and middle block (Zhang et al. 2023, section 3.3).
    /// </summary>
    internal Tensor<T> PredictNoise(
        UNetNoisePredictor<T> unet, Tensor<T> noisyLatent, int timestep, Tensor<T>? conditioning, Tensor<T> encodedHint,
        double strength, Tensor<T>? addedTimeEmbedding = null)
    {
        var (skips, middle) = ComputeResiduals(unet, noisyLatent, timestep, conditioning, encodedHint, addedTimeEmbedding);
        return unet.PredictNoiseWithControlResiduals(
            noisyLatent, timestep, conditioning, ControlResiduals.Scale(skips, strength), ControlResiduals.Scale(middle, strength));
    }

    /// <summary>Every layer of the branch, in parameter order.</summary>
    private IEnumerable<ILayer<T>> Layers()
    {
        yield return _inputConv;
        yield return _timeMlp1;
        yield return _timeMlp2;
        if (_addMlp1 is not null) yield return _addMlp1;
        if (_addMlp2 is not null) yield return _addMlp2;
        foreach (var block in _encoderBlocks.Concat(_middleBlocks))
        {
            if (block.ResBlock is not null) yield return block.ResBlock;
            if (block.AttentionBlock is not null) yield return block.AttentionBlock;
            if (block.CrossAttentionBlock is not null) yield return block.CrossAttentionBlock;
            if (block.Downsample is not null) yield return block.Downsample;
        }
        foreach (var conv in _hintBlock) yield return conv;
        foreach (var conv in _zeroConvs) yield return conv;
        yield return _middleZeroConv;
    }

    /// <inheritdoc />
    public long ParameterCount
    {
        get
        {
            long count = 0;
            foreach (var layer in Layers()) count += layer.ParameterCount;
            return count;
        }
    }

    /// <inheritdoc />
    public Vector<T> GetParameters()
    {
        EnsureInitializedFromBase();
        var parts = new List<Vector<T>>();
        foreach (var layer in Layers())
        {
            if (layer is LayerBase<T> lazy) lazy.MaterializeParameters();
            parts.Add(layer.GetParameters());
        }
        return Vector<T>.Concatenate(parts.ToArray());
    }

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (parameters.Length != ParameterCount)
            throw new ArgumentException(
                $"Expected {ParameterCount} ControlNet parameters, got {parameters.Length}.", nameof(parameters));

        int offset = 0;
        foreach (var layer in Layers())
        {
            int count = checked((int)layer.ParameterCount);
            if (count == 0) continue;
            if (layer is LayerBase<T> lazy) lazy.MaterializeParameters();
            layer.SetParameters(parameters.GetSubVector(offset, count));
            offset += count;
        }

        // Given weights replace the copy for good; a later first use must not overwrite them with the U-Net's.
        _initialized = true;
    }

    /// <summary>
    /// Describes the branch as the one slot its flat GetParameters/SetParameters carry, with the readiness its layers
    /// actually have: lazy until first use, except the zero convolutions.
    /// </summary>
    IReadOnlyList<AiDotNet.Models.Parameters.ParameterSlotDescriptor> AiDotNet.Models.Parameters.IParameterLayoutSource.GetParameterLayout()
    {
        long total = ParameterCount;
        long materialized = 0;
        foreach (var layer in Layers())
        {
            if (layer is not LayerBase<T> layerBase) continue;
            foreach (var slot in layerBase.GetParameterLayout()) materialized += slot.MaterializedParameterCount;
        }

        var readiness = total == 0
            ? AiDotNet.Models.Parameters.ParameterReadiness.ParameterFree
            : materialized >= total
                ? AiDotNet.Models.Parameters.ParameterReadiness.Materialized
                : AiDotNet.Models.Parameters.ParameterReadiness.ShapeResolvedUnmaterialized;
        return new[]
        {
            new AiDotNet.Models.Parameters.ParameterSlotDescriptor(
                "$", AiDotNet.Models.Parameters.ParameterSlotRole.Trainable, readiness, total,
                materializedParameterCount: System.Math.Min(materialized, total))
        };
    }
}

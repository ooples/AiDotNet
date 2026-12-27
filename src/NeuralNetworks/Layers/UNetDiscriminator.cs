using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// U-Net Discriminator as used in Real-ESRGAN for improved perceptual quality.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This implements the U-Net discriminator from the Real-ESRGAN paper (Wang et al., 2021).
/// Unlike traditional patch discriminators, U-Net discriminator provides pixel-level feedback
/// which helps the generator produce finer details.
/// </para>
/// <para>
/// The layout is the release's <c>UNetDiscriminatorSN</c> (xinntao/Real-ESRGAN, realesrgan/archs/discriminator_arch.py),
/// which has three downsampling stages:
/// <code>
/// conv0: 3x3, 64 channels
/// conv1..conv3: 4x4 stride 2, 128 / 256 / 512 channels
/// conv4..conv6: bilinear x2, 3x3 to 256 / 128 / 64 channels, then the encoder's features of that size are added
/// conv7, conv8: 3x3, 64 channels
/// conv9: 3x3 to one logit per pixel
/// </code>
/// conv1 to conv8 are spectrally normalized and have no bias. LeakyReLU(0.2) follows every convolution but the last.
/// </para>
/// <para>
/// <b>For Beginners:</b> The discriminator judges whether an image is real or fake.
///
/// Traditional discriminators output a single "real/fake" score for the whole image.
/// U-Net discriminator outputs a "real/fake" prediction for EVERY PIXEL, which:
/// - Provides more detailed feedback to the generator
/// - Helps produce sharper details and textures
/// - Enables better reconstruction of fine features
///
/// The U-Net architecture (encoder + decoder with skip connections) allows the
/// discriminator to consider both local details and global context.
/// </para>
/// <para>
/// <b>Reference:</b> Wang et al., "Real-ESRGAN: Training Real-World Blind Super-Resolution
/// with Pure Synthetic Data", ICCV 2021. https://arxiv.org/abs/2107.10833
/// </para>
/// </remarks>
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.SpatialProcessing)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 3, Cost = ComputeCost.High, TestInputShape = "1, 3, 8, 8", TestConstructorArgs = "8, 2")]
// Both ranks are declared because OnFirstForward accepts both by name - "requires rank-3 [C,H,W] or
// rank-4 [B,C,H,W] input" - and the layer's own [LayerProperty] claims one of each (ExpectedInputRank
// = 3, TestInputShape rank 4). Written as two declarations rather than one BatchOptional layout so
// that BOTH ranks appear literally, which is what the rank cross-check reads.
//
// OutputAxesFor below is HAND-WRITTEN: the channel axis is not carried through, so the generator's
// Same(role)-per-axis derivation would be wrong for it.
[TensorLayout(TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class UNetDiscriminator<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// SPATIAL DIMENSIONS SURVIVE THE PYRAMID, which is the whole point of a U-Net discriminator: it
    /// scores every pixel rather than the image as a whole. OnFirstForward states it directly -
    /// <c>ResolveShapes(new[] { inC, inH, inW }, new[] { 1, inH, inW })</c> - and the encoder/decoder
    /// walk in that same method shows why it is exact rather than approximate: each of the
    /// <c>_numBlocks</c> encoder stages does <c>currentH /= 2</c> and each decoder
    /// stage does <c>currentH *= 2</c>, and the guard above them rejects any input whose H or W is not
    /// divisible by <c>2^numBlocks</c>. Under that guard halving and doubling cancel exactly, so
    /// <c>Same</c> is the true relation and no <c>Window</c> is needed.
    /// </para>
    /// <para>
    /// The channel count is read off this layer's OWN declared output shape rather than written as the
    /// literal 1. The single channel is architectural - <c>_convLast</c> is built with
    /// <c>outputDepth: 1</c> and the constructor declares <c>base([-1,-1,-1], [1,-1,-1])</c>
    /// "Per-pixel output" - but reading it keeps the contract tied to the declaration instead of
    /// duplicating it, so the two cannot drift apart.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        var declaredOutput = GetOutputShape();
        if (declaredOutput is null || declaredOutput.Length != 3) return null;

        int outChannels = declaredOutput[0];
        if (outChannels <= 0) return null;

        var channels = new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(outChannels));
        var height = new OutputAxisContract(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height));
        var width = new OutputAxisContract(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width));

        return inputRank switch
        {
            3 => new[] { channels, height, width },
            4 => new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                channels, height, width,
            },
            _ => null,
        };
    }

    #region Fields

    /// <summary>
    /// Encoder blocks (downsampling path).
    /// </summary>
    private readonly UNetConvBlock<T>[] _encoderBlocks;

    /// <summary>
    /// Decoder blocks (upsampling path).
    /// </summary>
    private readonly UNetUpBlock<T>[] _decoderBlocks;

    /// <summary>
    /// The two 3x3 convolutions after the decoder (conv7 and conv8).
    /// </summary>
    private readonly UNetConvBlock<T>[] _extraBlocks;

    /// <summary>
    /// Initial convolution.
    /// </summary>
    private readonly ConvolutionalLayer<T> _convFirst;

    /// <summary>
    /// Final 3x3 convolution to one logit per pixel.
    /// </summary>
    private readonly ConvolutionalLayer<T> _convLast;

    /// <summary>
    /// Number of encoder/decoder blocks.
    /// </summary>
    private readonly int _numBlocks;

    /// <summary>
    /// Base number of channels.
    /// </summary>
    private readonly int _numChannels;

    /// <summary>
    /// LeakyReLU activation.
    /// </summary>
    private readonly LeakyReLUActivation<T> _leakyReLU;

    /// <summary>
    /// Encoder features of the last forward pass, which the decoder adds.
    /// </summary>
    private Tensor<T>[]? _skipConnections;

    #endregion

    #region Properties

    /// <summary>
    /// Gets the number of encoder/decoder blocks.
    /// </summary>
    public int NumBlocks => _numBlocks;

    /// <summary>
    /// Gets the base number of channels.
    /// </summary>
    public int NumChannels => _numChannels;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new U-Net discriminator.
    /// </summary>
    /// <param name="numChannels">Base number of channels. Default: 64.</param>
    /// <param name="numBlocks">Number of encoder/decoder blocks. Default: 3, as in the release.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Create a U-Net discriminator for Real-ESRGAN:
    /// <code>
    /// var discriminator = new UNetDiscriminator&lt;float&gt;(
    ///     numChannels: 64,
    ///     numBlocks: 3
    /// );
    /// </code>
    /// </para>
    /// </remarks>
    public UNetDiscriminator(
        int numChannels = 64,
        int numBlocks = 3)
        : base(
            [-1, -1, -1],
            [1, -1, -1]) // Per-pixel output
    {
        if (numBlocks <= 0)
            throw new ArgumentOutOfRangeException(nameof(numBlocks), "Number of blocks must be positive.");
        if (numChannels <= 0)
            throw new ArgumentOutOfRangeException(nameof(numChannels), "Number of channels must be positive.");

        _numBlocks = numBlocks;
        _numChannels = numChannels;
        _leakyReLU = new LeakyReLUActivation<T>(0.2);

        // Initial convolution: inputChannels (lazy) → numChannels.
        _convFirst = UNetConvBlock<T>.Convolution(numChannels, kernelSize: 3, stride: 1, bias: true);

        // Encoder blocks (progressively downsample and double channels — capped at 8×).
        _encoderBlocks = new UNetConvBlock<T>[numBlocks];
        int currentChannels = numChannels;
        for (int i = 0; i < numBlocks; i++)
        {
            int outChannels = Math.Min(currentChannels * 2, numChannels * 8);
            _encoderBlocks[i] = new UNetConvBlock<T>(outChannels, downsample: true);
            currentChannels = outChannels;
        }

        // Decoder blocks (progressively upsample, use skip connections).
        _decoderBlocks = new UNetUpBlock<T>[numBlocks];
        for (int i = numBlocks - 1; i >= 0; i--)
        {
            // Stage i returns to the size and width of the features that entered encoder block i, and adds them.
            int channels = Math.Min(numChannels * (1 << Math.Min(i, 3)), numChannels * 8);
            _decoderBlocks[numBlocks - 1 - i] = new UNetUpBlock<T>(channels, channels);
        }

        _extraBlocks = new[]
        {
            new UNetConvBlock<T>(numChannels, downsample: false),
            new UNetConvBlock<T>(numChannels, downsample: false),
        };

        // Final convolution: numChannels → 1 (per-pixel prediction).
        _convLast = UNetConvBlock<T>.Convolution(1, kernelSize: 3, stride: 1, bias: true);

        RegisterSubLayer(_convFirst);
        RegisterSubLayer(_convLast);
        foreach (var block in _encoderBlocks) RegisterSubLayer(block);
        foreach (var block in _decoderBlocks) RegisterSubLayer(block);
        foreach (var block in _extraBlocks) RegisterSubLayer(block);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Resolves spatial dims and per-input channel count, then drives
    /// each sub-layer's lazy resolution along the encoder→decoder spatial
    /// pyramid so weights are allocated up front.
    /// </remarks>
    protected override void OnFirstForward(Tensor<T> input)
    {
        var s = input._shape;
        int inC, inH, inW;
        if (s.Length == 3) { inC = s[0]; inH = s[1]; inW = s[2]; }
        else if (s.Length == 4) { inC = s[1]; inH = s[2]; inW = s[3]; }
        else throw new ArgumentException(
            $"UNetDiscriminator requires rank-3 [C,H,W] or rank-4 [B,C,H,W] input; got rank {s.Length}.",
            nameof(input));

        // U-Net pyramid contract: each encoder stage halves H/W (stride 2),
        // each decoder stage doubles them (×2 upsample). After N down-then-
        // up passes we must land on the same spatial dims to align with the
        // skip connections — that requires H and W divisible by 2^numBlocks.
        // Reject upfront with a clear message instead of producing
        // shape-mismatched skip-add later inside Forward.
        int divisor = 1 << _numBlocks;
        if (inH % divisor != 0 || inW % divisor != 0)
            throw new ArgumentException(
                $"UNetDiscriminator with numBlocks={_numBlocks} requires input H/W " +
                $"divisible by 2^{_numBlocks}={divisor}; got [{inH}, {inW}]. " +
                "Resize or pad the input so the encoder/decoder pyramid aligns.",
                nameof(input));

        _convFirst.ResolveFromShape(new[] { inC, inH, inW });
        _convFirst.SetTrainingMode(IsTrainingMode);

        int currentChannels = _numChannels;
        int currentH = inH;
        int currentW = inW;
        for (int i = 0; i < _numBlocks; i++)
        {
            _encoderBlocks[i].ResolveFromShape(new[] { currentChannels, currentH, currentW });
            _encoderBlocks[i].SetTrainingMode(IsTrainingMode);
            int outChannels = Math.Min(currentChannels * 2, _numChannels * 8);
            currentChannels = outChannels;
            currentH /= 2;
            currentW /= 2;
        }

        for (int i = 0; i < _numBlocks; i++)
        {
            _decoderBlocks[i].ResolveFromShape(new[] { currentChannels, currentH, currentW });
            _decoderBlocks[i].SetTrainingMode(IsTrainingMode);
            int decoderIndex = _numBlocks - 1 - i;
            int outChannels = Math.Min(_numChannels * (1 << Math.Min(decoderIndex, 3)), _numChannels * 8);
            currentChannels = outChannels;
            currentH *= 2;
            currentW *= 2;
        }

        foreach (var block in _extraBlocks)
        {
            block.ResolveFromShape(new[] { currentChannels, currentH, currentW });
            block.SetTrainingMode(IsTrainingMode);
        }

        _convLast.ResolveFromShape(new[] { currentChannels, currentH, currentW });
        _convLast.SetTrainingMode(IsTrainingMode);

        ResolveShapes(
            new[] { inC, inH, inW },
            new[] { 1, inH, inW });

        // Replay any Deserialize-buffered parameters now that block shapes are resolved.
        if (_pendingParameters is not null)
        {
            var pending = _pendingParameters;
            _pendingParameters = null;
            int offset = 0;
            offset = SetLayerParams(_convFirst, pending, offset);
            foreach (var block in _encoderBlocks)
                offset = SetLayerParams(block, pending, offset);
            foreach (var block in _decoderBlocks)
                offset = SetLayerParams(block, pending, offset);
            foreach (var block in _extraBlocks)
                offset = SetLayerParams(block, pending, offset);
            SetLayerParams(_convLast, pending, offset);
        }
    }

    #endregion

    #region Forward Pass

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (!IsShapeResolved) OnFirstForward(input);

        // Initial conv + activation
        var x = _convFirst.Forward(input);
        x = ApplyLeakyReLU(x);

        // Encoder path - store skip connections
        _skipConnections = new Tensor<T>[_numBlocks];
        for (int i = 0; i < _numBlocks; i++)
        {
            _skipConnections[i] = x; // Store before downsampling
            x = _encoderBlocks[i].Forward(x);
        }

        // Decoder path - use skip connections
        for (int i = 0; i < _numBlocks; i++)
        {
            int skipIdx = _numBlocks - 1 - i;
            x = _decoderBlocks[i].Forward(x, _skipConnections[skipIdx]);
        }

        foreach (var block in _extraBlocks) x = block.Forward(x);

        // Final conv
        x = _convLast.Forward(x);

        return x;
    }

    #endregion

    #region Backward Pass

    #endregion

    #region Helper Methods

    private Tensor<T> ApplyLeakyReLU(Tensor<T> input)
    {
        return Engine.LeakyReLU(input, _leakyReLU.Alpha);
    }

    private Tensor<T> BackwardLeakyReLU(Tensor<T> forwardInput, Tensor<T> gradient)
    {
        // gradient * LeakyReLU'(forwardInput), element-wise.
        return Engine.TensorMultiply(gradient, _leakyReLU.Derivative(Engine.Reshape(forwardInput, gradient._shape)));
    }

    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorAdd(a, b);
    }

    #endregion

    #region Parameter Management

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        _convFirst.UpdateParameters(learningRate);
        foreach (var block in _encoderBlocks)
        {
            block.UpdateParameters(learningRate);
        }
        foreach (var block in _decoderBlocks)
        {
            block.UpdateParameters(learningRate);
        }
        foreach (var block in _extraBlocks)
        {
            block.UpdateParameters(learningRate);
        }
        _convLast.UpdateParameters(learningRate);
    }

    [Scratch]
    private Vector<T>? _pendingParameters;

    private static void AddParamsToList(List<T> list, Vector<T> parameters)
    {
        list.AddRange(parameters);
    }

    private static int SetLayerParams(ILayer<T> layer, Vector<T> parameters, int offset)
    {
        int count = layer.GetParameters().Length;
        layer.SetParameters(parameters.SubVector(offset, count));
        return offset + count;
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _skipConnections = null;

        _convFirst.ResetState();
        foreach (var block in _encoderBlocks)
        {
            block.ResetState();
        }
        foreach (var block in _decoderBlocks)
        {
            block.ResetState();
        }
        foreach (var block in _extraBlocks)
        {
            block.ResetState();
        }
        _convLast.ResetState();
    }

    #endregion


}

#region Helper Blocks

/// <summary>
/// One spectrally normalized, bias-free convolution with LeakyReLU(0.2): 4x4 with stride 2 when it downsamples, 3x3 otherwise.
/// </summary>
// Rank 3 [C,H,W] or rank 4 [B,C,H,W] - the two forms OnFirstForward names explicitly, so one
// BatchOptional layout covers both.
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class UNetConvBlock<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Restates <c>OnFirstForward</c>'s own arithmetic:
    /// <c>ResolveShapes([inC, inH, inW], [_outChannels, outH, outW])</c> where
    /// <c>outH = _downsample ? inH / 2 : inH</c>. Channels become the configured width; the
    /// spatial axes either halve or pass through, depending on how this block was constructed.
    /// </para>
    /// <para>
    /// The downsampling convolution is 4x4 with stride 2 and padding 1, which is that <c>Window</c>: <c>floor(n / 2)</c>.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 3 && inputRank != 4) return null;

        AxisRelation Spatial(TensorAxis axis) => _downsample
            ? AxisRelation.Window(axis, kernel: 4, stride: 2, padding: 1)
            : AxisRelation.Same(axis);

        var axes = new List<OutputAxisContract>(inputRank);
        if (inputRank == 4)
        {
            axes.Add(new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)));
        }

        axes.Add(new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(_outChannels)));
        axes.Add(new OutputAxisContract(TensorAxis.Height, Spatial(TensorAxis.Height)));
        axes.Add(new OutputAxisContract(TensorAxis.Width, Spatial(TensorAxis.Width)));
        return axes;
    }

    // Spectral normalization on every convolution but the discriminator's first and last (Wang et al. 2021).
    private readonly SpectralNormalizationLayer<T> _conv;
    private readonly LeakyReLUActivation<T> _leakyReLU;
    private readonly bool _downsample;

    private readonly int _outChannels;

    public UNetConvBlock(int outChannels, bool downsample)
        : base([-1, -1, -1], [outChannels, -1, -1])
    {
        _outChannels = outChannels;
        _downsample = downsample;
        _leakyReLU = new LeakyReLUActivation<T>(0.2);

        _conv = new SpectralNormalizationLayer<T>(Convolution(outChannels, downsample ? 4 : 3, downsample ? 2 : 1, bias: false));

        // No manual RegisterSubLayer here — the source generator's
        // EnsureSubLayersRegistered (called from EnsureInitialized) auto-
        // discovers _conv. Manual registration would double-count
        // it in ParameterCount.
    }

    // PyTorch's Conv2d with padding 1 and its default initialization.
    internal static ConvolutionalLayer<T> Convolution(int outChannels, int kernelSize, int stride, bool bias)
        => new(outChannels, kernelSize, stride, 1, (IActivationFunction<T>?)null,
            new AiDotNet.Initialization.TorchDefaultInitializationStrategy<T>(), null, 1,
            bias ? AiDotNet.Enums.BiasMode.Always : AiDotNet.Enums.BiasMode.Never);

    /// <inheritdoc />
    protected override void OnFirstForward(Tensor<T> input)
    {
        var s = input._shape;
        int inC, inH, inW;
        if (s.Length == 3) { inC = s[0]; inH = s[1]; inW = s[2]; }
        else if (s.Length == 4) { inC = s[1]; inH = s[2]; inW = s[3]; }
        else throw new ArgumentException(
            $"UNetConvBlock requires rank-3 or rank-4 input; got rank {s.Length}.", nameof(input));

        int outH = _downsample ? inH / 2 : inH;
        int outW = _downsample ? inW / 2 : inW;
        _conv.ResolveInnerFromShape(new[] { inC, inH, inW });
        _conv.SetTrainingMode(IsTrainingMode);

        ResolveShapes(
            new[] { inC, inH, inW },
            new[] { _outChannels, outH, outW });

        if (_pendingParameters is not null)
        {
            var pending = _pendingParameters;
            _pendingParameters = null;
            _conv.SetParameters(pending);
        }
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (!IsShapeResolved) OnFirstForward(input);

        return ApplyLeakyReLU(_conv.Forward(input));
    }

    private Tensor<T> ApplyLeakyReLU(Tensor<T> input)
    {
        return Engine.LeakyReLU(input, _leakyReLU.Alpha);
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        _conv.UpdateParameters(learningRate);
    }

    [AiDotNet.Attributes.Scratch]
    private Vector<T>? _pendingParameters;

    /// <inheritdoc />
    public override void ResetState()
    {
        _conv.ResetState();
    }


}

/// <summary>
/// Bilinear x2 upsampling, a spectrally normalized bias-free 3x3 convolution and LeakyReLU(0.2), after which the encoder's
/// features of the same size are added (conv4 to conv6 of the release's <c>UNetDiscriminatorSN</c>).
/// </summary>
// Rank 3 [C,H,W] or rank 4 [B,C,H,W] - the two forms OnFirstForward names explicitly, so one
// BatchOptional layout covers both.
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class UNetUpBlock<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Restates <c>OnFirstForward</c>: <c>ResolveShapes([inC, inH, inW], [_outChannels, upH, upW])</c>
    /// with <c>upH = inH * 2</c>, a bilinear upsampling. The convolution is 3x3 stride 1
    /// padding 1, so it preserves the upsampled extent and only the channel count changes.
    /// </para>
    /// <para>
    /// <see cref="AxisRelation.Scaled"/> is correct here where it was wrong for the encoder block:
    /// doubling is exact for every input, so there is no uneven division to refuse. The skip
    /// connection is added to the output, so this stays a single-input contract.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 3 && inputRank != 4) return null;

        var axes = new List<OutputAxisContract>(inputRank);
        if (inputRank == 4)
        {
            axes.Add(new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)));
        }

        axes.Add(new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(_outChannels)));
        axes.Add(new OutputAxisContract(
            TensorAxis.Height, AxisRelation.Scaled(TensorAxis.Height, 2, 1)));
        axes.Add(new OutputAxisContract(
            TensorAxis.Width, AxisRelation.Scaled(TensorAxis.Width, 2, 1)));
        return axes;
    }

    // Spectral normalization on every convolution but the discriminator's first and last (Wang et al. 2021).
    private readonly SpectralNormalizationLayer<T> _conv;
    private readonly LeakyReLUActivation<T> _leakyReLU;
    private readonly int _skipChannels;

    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _lastInput;
    [Scratch]
    private Tensor<T>? _lastSkip;
    private readonly int _outChannels;

    public UNetUpBlock(int skipChannels, int outChannels)
        : base([-1, -1, -1], [outChannels, -1, -1])
    {
        if (skipChannels != 0 && skipChannels != outChannels)
            throw new ArgumentException(
                $"The skip connection is added to the output, so it needs {outChannels} channels; got {skipChannels}.",
                nameof(skipChannels));
        _skipChannels = skipChannels;
        _outChannels = outChannels;
        _leakyReLU = new LeakyReLUActivation<T>(0.2);

        _conv = new SpectralNormalizationLayer<T>(UNetConvBlock<T>.Convolution(outChannels, 3, 1, bias: false));

        // No manual RegisterSubLayer — the source generator's
        // EnsureSubLayersRegistered (called from EnsureInitialized) auto-
        // discovers _conv.
    }

    /// <inheritdoc />
    protected override void OnFirstForward(Tensor<T> input)
    {
        var s = input._shape;
        int inC, inH, inW;
        if (s.Length == 3) { inC = s[0]; inH = s[1]; inW = s[2]; }
        else if (s.Length == 4) { inC = s[1]; inH = s[2]; inW = s[3]; }
        else throw new ArgumentException(
            $"UNetUpBlock requires rank-3 or rank-4 input; got rank {s.Length}.", nameof(input));

        int upH = inH * 2;
        int upW = inW * 2;
        _conv.ResolveInnerFromShape(new[] { inC, upH, upW });
        _conv.SetTrainingMode(IsTrainingMode);

        ResolveShapes(
            new[] { inC, inH, inW },
            new[] { _outChannels, upH, upW });

        if (_pendingParameters is not null)
        {
            var pending = _pendingParameters;
            _pendingParameters = null;
            _conv.SetParameters(pending);
        }
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        return Forward(input, null);
    }

    public Tensor<T> Forward(Tensor<T> input, Tensor<T>? skip)
    {
        // Not the layer's own forward, so the convolution would otherwise miss later switches of the training mode.
        EnsureInitializedFromInput(input);

        // #1668: forward uses locals; the fields hold only what the backward reads.
        SaveForBackward(ref _lastInput, input);
        if (skip is not null)
            SaveForBackward(ref _lastSkip, skip);
        else
            _lastSkip = null;

        return Run(input, skip);
    }

    private Tensor<T> Run(Tensor<T> input, Tensor<T>? skip)
    {
        // torch.nn.functional.interpolate(scale_factor=2, mode='bilinear', align_corners=False), which takes batches.
        bool batched = input.Rank == 4;
        var images = batched ? input : Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] });
        int upH = images.Shape[2] * 2, upW = images.Shape[3] * 2;
        var upsampled = Engine.Interpolate(images, new[] { upH, upW }, InterpolateMode.Bilinear, false);
        if (!batched) upsampled = Engine.Reshape(upsampled, new[] { input.Shape[0], upH, upW });

        var output = Engine.LeakyReLU(_conv.Forward(upsampled), _leakyReLU.Alpha);
        if (skip is null) return output;
        if (_skipChannels == 0)
            throw new InvalidOperationException("This block was built without a skip connection (skipChannels: 0).");
        return Engine.TensorAdd(output, skip);
    }

    /// <summary>The gradients of the last forward's input and skip connection for the given output gradient.</summary>
    public (Tensor<T> mainGrad, Tensor<T> skipGrad) BackwardWithSkip(Tensor<T> outputGradient)
    {
        if (_lastInput is not { } input)
            throw new InvalidOperationException("Forward pass must be called before backward pass.");

        // The evaluation path reads the spectral vectors the forward left; the training path would refine them again.
        bool training = IsTrainingMode;
        _conv.SetTrainingMode(false);
        try
        {
            var mainGrad = new Tensor<T>(input._shape);
            AiDotNet.Training.TapeGradients<T>.Of(
                () =>
                {
                    var product = Engine.TensorMultiply(Run(input, null), outputGradient);
                    return Engine.ReduceSum(product, Enumerable.Range(0, product.Rank).ToArray(), false);
                },
                new[] { input },
                gradients =>
                {
                    // The gradient lives in the tape's memory, so it is copied out.
                    if (gradients.TryGetValue(input, out var gradient)) mainGrad = gradient.Clone();
                });
            // The skip connection is added, so its gradient is the output's.
            return (mainGrad, _lastSkip is null ? new Tensor<T>(new[] { 1 }) : outputGradient);
        }
        finally
        {
            _conv.SetTrainingMode(training);
        }
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        _conv.UpdateParameters(learningRate);
    }

    [AiDotNet.Attributes.Scratch]
    private Vector<T>? _pendingParameters;

    /// <inheritdoc />
    public override void ResetState()
    {
        _lastInput = null;
        _lastSkip = null;
        _conv.ResetState();
    }



}

#endregion

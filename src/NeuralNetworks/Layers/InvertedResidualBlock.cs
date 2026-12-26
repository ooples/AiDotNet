using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Implements an Inverted Residual Block (MBConv) used in MobileNetV2 and MobileNetV3.
/// </summary>
/// <remarks>
/// <para>
/// The Inverted Residual Block is the core building block for MobileNet architectures.
/// Unlike traditional residual blocks that narrow then widen, inverted residual blocks
/// expand then narrow, hence the name "inverted."
/// </para>
/// <para>
/// Architecture:
/// <code>
/// Input ────────────────────────────────────────────────────────────────┐
///   │                                                                   │
///   └─► [Expand 1x1 ─► BN ─► Act] ─► DW 3x3 ─► BN ─► Act ─► [SE] ─►    │
///                                                              │        │
///                                           Project 1x1 ─► BN ─┘─► (+) ─► Output
///                                                                    ↑
///                                                             (if skip connection)
/// </code>
/// </para>
/// <para>
/// <b>For Beginners:</b> The Inverted Residual Block is designed for efficient mobile inference.
///
/// Key innovations:
/// - Expansion: First EXPANDS the channels (opposite of traditional bottlenecks)
/// - Depthwise separable convolution: Filters each channel independently, then mixes
/// - Linear bottleneck: The final projection has NO activation (preserves information)
/// - Skip connection: Only when input and output dimensions match
///
/// This design reduces computational cost while maintaining model accuracy.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.Residual)]
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerTask(LayerTask.SpatialProcessing)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 4, Cost = ComputeCost.Medium, TestInputShape = "1, 4, 8, 8", TestConstructorArgs = "8")]
// MobileNetV2 inverted residual: expand -> depthwise -> project. Only the depthwise stage is strided,
// and only the projection changes the channel count, so the shape rule is a channel replacement plus a
// single 3x3/stride/padding-1 window on each spatial axis. OutputAxesFor below is HAND-WRITTEN because
// both halves depend on constructor arguments the roles cannot express.
// BatchOptional covers rank 3 as well as rank 4, and both are genuinely accepted - OnFirstForward
// branches on exactly those two and throws for anything else ("requires rank-3 [C,H,W] or rank-4
// [B,C,H,W] input"). Rank 4 is the tested form.
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class InvertedResidualBlock<T> : LayerBase<T>, ILayerSerializationExtras<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Derived from the two lines <see cref="OnFirstForward"/> uses to size its own output, not from
    /// the block's structure:
    /// <code>
    /// int dwOutH = (inputHeight + 2 - 3) / Stride + 1; // padding=1, kernel=3
    /// ResolveShapes(new[] { inChannels, inputHeight, inputWidth },
    ///               new[] { OutChannels, dwOutH, dwOutW });
    /// </code>
    /// <c>Window(axis, kernel: 3, stride: Stride, padding: 1)</c> expands to
    /// <c>floor((in + 2*1 - (3-1) - 1) / Stride) + 1</c>, which is that expression exactly.
    /// </para>
    /// <para>
    /// The residual path does NOT make this shape-preserving, and that is the trap worth naming. It is
    /// conditional — <c>_useResidual = Stride == 1 &amp;&amp; inChannels == OutChannels</c> — so a probe
    /// run at stride 1 with matching channels would fit every axis as <c>Same</c> and declare a
    /// downsampling block shape-preserving. The relations below stay correct at stride 2 because they
    /// read <see cref="Stride"/> and <see cref="OutChannels"/> rather than an observed size.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank is not (3 or 4) || OutChannels <= 0 || Stride <= 0) return null;

        var channels = new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(OutChannels));
        var height = new OutputAxisContract(
            TensorAxis.Height, AxisRelation.Window(TensorAxis.Height, kernel: KernelSize, stride: Stride, padding: KernelSize / 2));
        var width = new OutputAxisContract(
            TensorAxis.Width, AxisRelation.Window(TensorAxis.Width, kernel: KernelSize, stride: Stride, padding: KernelSize / 2));

        return inputRank == 3
            ? new[] { channels, height, width }
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                channels, height, width,
            };
    }

    // Non-readonly: lazy ctor leaves these null until OnFirstForward
    // observes input.Shape and allocates each against the resolved
    // hiddenDim = inChannels × expansionRatio.
    private ConvolutionalLayer<T>? _expandConv;
    private BatchNormalizationLayer<T>? _expandBn;
    private ConvolutionalLayer<T>? _dwConv;
    private BatchNormalizationLayer<T>? _dwBn;
    private SqueezeAndExcitationLayer<T>? _se;
    private ConvolutionalLayer<T>? _projectConv;
    private BatchNormalizationLayer<T>? _projectBn;

    // Buffered parameters for the pre-Forward Deserialize → SetParameters
    // path: sub-layers are still null then, so we stash the vector here
    // and replay it inside OnFirstForward once the channel-count-driven
    // layout is known and sub-layers exist.
    [Scratch]
    private Vector<T>? _pendingParameters;

    // Non-readonly: lazy ctor leaves _useResidual = false until
    // OnFirstForward observes input channel count.
    private bool _useResidual;
    // Provisional until OnFirstForward: the expansion exists when the expanded width differs from the input width.
    private bool _hasExpansion;
    private readonly bool _useSE;

    [Scratch]
    private Tensor<T>? _lastInput;
    [Scratch]
    private Tensor<T>? _lastExpandOut;
    [Scratch]
    private Tensor<T>? _lastExpandBnOut;
    [Scratch]
    private Tensor<T>? _lastExpandActOut;
    [Scratch]
    private Tensor<T>? _lastDwOut;
    [Scratch]
    private Tensor<T>? _lastDwBnOut;
    [Scratch]
    private Tensor<T>? _lastDwActOut;
    [Scratch]
    private Tensor<T>? _lastSeOut;
    [Scratch]
    private Tensor<T>? _lastProjectOut;
    [Scratch]
    private Tensor<T>? _lastProjectBnOut;

    /// <summary>
    /// Gets a value indicating whether this layer supports training.
    /// </summary>
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        _expandConv?.ClearGradients(); _expandBn?.ClearGradients();
        _dwConv?.ClearGradients(); _dwBn?.ClearGradients();
        _se?.ClearGradients();
        _projectConv?.ClearGradients(); _projectBn?.ClearGradients();
    }

    /// <summary>
    /// Gets the number of input channels.
    /// </summary>
    public int InChannels { get; private set; }

    /// <summary>
    /// Gets the number of output channels.
    /// </summary>
    public int OutChannels { get; }

    /// <summary>
    /// Gets the expansion ratio.
    /// </summary>
    public int ExpansionRatio { get; }

    /// <summary>
    /// Gets the stride used in the depthwise convolution.
    /// </summary>
    public int Stride { get; }

    /// <summary>
    /// Gets the depthwise convolution's kernel size (odd; padded by <c>KernelSize / 2</c>). MobileNetV3 uses 3 and 5.
    /// </summary>
    public int KernelSize { get; }

    /// <summary>
    /// Gets the explicit expanded (hidden) width, torchvision's <c>expanded_channels</c>, or 0 when the width is
    /// <c>inChannels × ExpansionRatio</c>. MobileNetV3's exp sizes (72, 88, 200, 184, ...) are not multiples of the
    /// block's input width, so they cannot be written as an integer ratio.
    /// </summary>
    public int ExpandedChannels { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="InvertedResidualBlock{T}"/> class.
    /// </summary>
    /// <param name="inChannels">The number of input channels.</param>
    /// <param name="outChannels">The number of output channels.</param>
    /// <param name="inputHeight">The height of the input feature map.</param>
    /// <param name="inputWidth">The width of the input feature map.</param>
    /// <param name="expansionRatio">The expansion ratio for the hidden layer (default: 6).</param>
    /// <param name="stride">The stride for the depthwise convolution (default: 1).</param>
    /// <param name="useSE">Whether to use Squeeze-and-Excitation (for MobileNetV3).</param>
    /// <param name="seRatio">The reduction ratio for SE block (default: 4).</param>
    /// <param name="activation">The activation function to use. Default is ReLU6.</param>
    /// <summary>
    /// Lazy ctor — input depth/height/width come from the first
    /// <see cref="Forward"/> call (<see cref="OnFirstForward"/>); only
    /// <c>outChannels</c>, <c>expansionRatio</c>, <c>stride</c>, and SE
    /// configuration are required at construction. The expansion conv's
    /// <c>hiddenDim = inChannels × expansionRatio</c> isn't known until
    /// input.Shape is observed, so the expansion / depthwise / SE
    /// sub-layers are allocated in <see cref="OnFirstForward"/>.
    /// </summary>
    public InvertedResidualBlock(
        int outChannels,
        int expansionRatio = 6,
        int stride = 1,
        bool useSE = false,
        int seRatio = 4,
        IActivationFunction<T>? activationFunction = null,
        int kernelSize = 3,
        int expandedChannels = 0)
        : base(
            inputShape: [-1, -1, -1],
            outputShape: [outChannels, -1, -1],
            scalarActivation: activationFunction ?? new ReLU6Activation<T>())
    {
        if (outChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outChannels));
        if (expansionRatio <= 0) throw new ArgumentOutOfRangeException(nameof(expansionRatio));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        if (kernelSize <= 0 || kernelSize % 2 == 0)
            throw new ArgumentOutOfRangeException(nameof(kernelSize), kernelSize, "The depthwise kernel size must be odd and positive.");
        if (expandedChannels < 0) throw new ArgumentOutOfRangeException(nameof(expandedChannels));

        InChannels = -1; // resolved in OnFirstForward
        KernelSize = kernelSize;
        ExpandedChannels = expandedChannels;
        OutChannels = outChannels;
        ExpansionRatio = expansionRatio;
        Stride = stride;
        _seRatio = seRatio;

        _hasExpansion = expandedChannels > 0 || expansionRatio != 1;
        _useSE = useSE;

        // _expandConv, _expandBn, _dwConv, _dwBn, _se, _projectConv,
        // _projectBn are allocated in OnFirstForward — their channel
        // dimensions all derive from the resolved inChannels.
        _projectConv = null;
        _projectBn = null;
        _dwConv = null;
        _dwBn = null;
    }

    private readonly int _seRatio;

    /// <summary>
    /// The published network this block belongs to, which fixes its normalization, its convolution biases and its
    /// squeeze-and-excitation gate. Set it before the first forward pass.
    /// </summary>
    internal InvertedResidualReference Reference { get; set; }

    private ConvolutionalLayer<T> Convolution(int outputs, int kernel, int stride, int groups = 1)
        => new(outputs, kernel, stride, kernel / 2, new IdentityActivation<T>(), groups: groups,
            // The batch norm after each convolution has the shift; the reference's convolutions have no bias.
            biasMode: Reference == InvertedResidualReference.None ? BiasMode.Auto : BiasMode.Never);

    private BatchNormalizationLayer<T> Norm() => Reference == InvertedResidualReference.MobileNetV3
        ? new(epsilon: LayerHelper<T>.MobileNetV3NormEpsilon, momentum: LayerHelper<T>.MobileNetV3NormMomentum)
        : new();

    /// <inheritdoc/>
    /// <remarks>
    /// Resolves input channels + spatial dims, allocates expansion /
    /// depthwise / SE / projection sub-layers against the resolved
    /// <c>hiddenDim = inChannels × expansionRatio</c>, and propagates
    /// shape to each so ParameterCount reports the real weight count
    /// before any sub-layer's first Forward fires.
    /// </remarks>
    protected override void OnFirstForward(Tensor<T> input)
    {
        var s = input._shape;
        int inChannels, inputHeight, inputWidth;
        if (s.Length == 3) { inChannels = s[0]; inputHeight = s[1]; inputWidth = s[2]; }
        else if (s.Length == 4) { inChannels = s[1]; inputHeight = s[2]; inputWidth = s[3]; }
        else
            throw new ArgumentException(
                $"InvertedResidualBlock requires rank-3 [C,H,W] or rank-4 [B,C,H,W] input; got rank {s.Length}.",
                nameof(input));

        InChannels = inChannels;
        int hiddenDim = ExpandedChannels > 0 ? ExpandedChannels : inChannels * ExpansionRatio;
        // torchvision's InvertedResidual: the 1x1 expansion exists only when the expanded width differs from the input.
        _hasExpansion = hiddenDim != inChannels;
        _useResidual = Stride == 1 && inChannels == OutChannels;

        // Expansion layer (1×1 conv) — only if expansion ratio > 1.
        if (_hasExpansion)
        {
            _expandConv = Convolution(hiddenDim, kernel: 1, stride: 1);
            _expandBn = Norm();
        }

        int dwInputChannels = _hasExpansion ? hiddenDim : inChannels;
        // #639: this is the DEPTHWISE stage of the inverted residual — it must convolve
        // each channel independently (groups == channels), not run a dense [C,C,3,3]
        // conv. The old code omitted groups, so it did C× more FLOPs than MobileNet's
        // design (the dominant cost on the heavy-channel blocks). groups=dwInputChannels
        // routes ConvolutionalLayer to Engine.DepthwiseConv2D with a [C,1,3,3] kernel.
        _dwConv = Convolution(dwInputChannels, KernelSize, Stride, groups: dwInputChannels);
        _dwBn = Norm();

        if (_useSE)
        {
            // MobileNetV3 (Howard et al. 2019, Sec. 5.3): the bottleneck is a quarter of the expansion, rounded to a
            // multiple of 8 as every width of the network, and the gate is a hard sigmoid.
            _se = Reference == InvertedResidualReference.MobileNetV3
                ? SqueezeAndExcitationLayer<T>.ForMobileNetV3(dwInputChannels,
                    LayerHelper<T>.MakeDivisibleChannels(dwInputChannels / _seRatio, 1.0))
                : new SqueezeAndExcitationLayer<T>(
                    dwInputChannels,
                    _seRatio,
                    firstActivation: (IActivationFunction<T>?)null,
                    secondActivation: (IActivationFunction<T>?)null);
        }

        _projectConv = Convolution(OutChannels, kernel: 1, stride: 1);
        _projectBn = Norm();

        RegisterSubLayer(_dwConv);
        RegisterSubLayer(_dwBn);
        RegisterSubLayer(_projectConv);
        RegisterSubLayer(_projectBn);
        if (_expandConv is not null) RegisterSubLayer(_expandConv);
        if (_expandBn is not null) RegisterSubLayer(_expandBn);
        if (_se is not null) RegisterSubLayer(_se);

        // Propagate the parent's current training mode to the sub-layers
        // we just allocated — without this, a layer toggled to eval mode
        // before its first Forward sees fresh sub-layers in default
        // training mode and BN collapses to zero on batch=1 inputs.
        _expandConv?.SetTrainingMode(IsTrainingMode);
        _expandBn?.SetTrainingMode(IsTrainingMode);
        _dwConv.SetTrainingMode(IsTrainingMode);
        _dwBn.SetTrainingMode(IsTrainingMode);
        _se?.SetTrainingMode(IsTrainingMode);
        _projectConv.SetTrainingMode(IsTrainingMode);
        _projectBn.SetTrainingMode(IsTrainingMode);

        int pad = KernelSize / 2;
        int dwOutH = (inputHeight + 2 * pad - KernelSize) / Stride + 1;
        int dwOutW = (inputWidth + 2 * pad - KernelSize) / Stride + 1;

        // Use ResolveFromShape so weights are allocated up front — needed
        // for buffered Deserialize parameters to slice correctly.
        if (_hasExpansion)
        {
            (_expandConv ?? throw new InvalidOperationException("_expandConv is null where it is required.")).ResolveFromShape(new[] { inChannels, inputHeight, inputWidth });
            (_expandBn ?? throw new InvalidOperationException("_expandBn is null where it is required.")).ResolveFromShape(new[] { 1, hiddenDim, inputHeight, inputWidth });
        }
        _dwConv.ResolveFromShape(new[] { dwInputChannels, inputHeight, inputWidth });
        _dwBn.ResolveFromShape(new[] { 1, dwInputChannels, dwOutH, dwOutW });
        _projectConv.ResolveFromShape(new[] { dwInputChannels, dwOutH, dwOutW });
        _projectBn.ResolveFromShape(new[] { 1, OutChannels, dwOutH, dwOutW });

        ResolveShapes(
            new[] { inChannels, inputHeight, inputWidth },
            new[] { OutChannels, dwOutH, dwOutW });

        // Replay parameters that arrived via Deserialize → SetParameters
        // before sub-layers existed. Doing this AFTER ResolveShapes (which
        // also forces ResolveFromShape on the sub-layers above when called
        // through EnsureInitializedFromInput) means each sub-layer's
        // GetParameters().Length now reports the correct count.
        if (_pendingParameters is not null)
        {
            var pending = _pendingParameters;
            _pendingParameters = null;
            ApplyParameters(pending);
        }

        // Replay BN running-state extras buffered by
        // ILayerSerializationExtras.SetExtraParameters before _expandBn /
        // _dwBn / _projectBn were allocated. Without this, BN state for
        // a deserialized checkpoint stays at zero and inference diverges.
        if (_pendingExtraParameters is not null)
        {
            var pendingExtras = _pendingExtraParameters;
            _pendingExtraParameters = null;
            ApplyExtraParametersUnsafe(pendingExtras);
        }
    }

    private void ApplyParameters(Vector<T> parameters)
    {
        int offset = 0;
        if (_expandConv is not null)
        {
            int count = _expandConv.GetParameters().Length;
            _expandConv.SetParameters(parameters.SubVector(offset, count));
            offset += count;
        }
        if (_expandBn is not null)
        {
            int count = _expandBn.GetParameters().Length;
            _expandBn.SetParameters(parameters.SubVector(offset, count));
            offset += count;
        }
        if (_dwConv is not null)
        {
            int count = _dwConv.GetParameters().Length;
            _dwConv.SetParameters(parameters.SubVector(offset, count));
            offset += count;
        }
        if (_dwBn is not null)
        {
            int count = _dwBn.GetParameters().Length;
            _dwBn.SetParameters(parameters.SubVector(offset, count));
            offset += count;
        }
        if (_se is not null)
        {
            int count = _se.GetParameters().Length;
            _se.SetParameters(parameters.SubVector(offset, count));
            offset += count;
        }
        if (_projectConv is not null)
        {
            int count = _projectConv.GetParameters().Length;
            _projectConv.SetParameters(parameters.SubVector(offset, count));
            offset += count;
        }
        if (_projectBn is not null)
        {
            int count = _projectBn.GetParameters().Length;
            _projectBn.SetParameters(parameters.SubVector(offset, count));
        }
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        // Propagate to internal layers allocated lazily on first forward.
        // Null-guard for the pre-Forward state where sub-layers haven't been allocated yet.
        _expandConv?.SetTrainingMode(isTraining);
        _expandBn?.SetTrainingMode(isTraining);
        _dwConv?.SetTrainingMode(isTraining);
        _dwBn?.SetTrainingMode(isTraining);
        _se?.SetTrainingMode(isTraining);
        _projectConv?.SetTrainingMode(isTraining);
        _projectBn?.SetTrainingMode(isTraining);
    }

    /// <summary>
    /// Performs the forward pass of the Inverted Residual Block.
    /// </summary>
    /// <param name="input">The input tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>The output tensor after the inverted residual computation.</returns>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // Lazy ctor leaves all sub-layers null until OnFirstForward
        // resolves the input channel count and allocates them. Subsequent
        // calls short-circuit via IsShapeResolved.
        if (!IsShapeResolved) BuildLateSubLayers(() => OnFirstForward(input));

        // Post-OnFirstForward contract: the four mandatory sub-layers are
        // non-null. Capture as locals so flow analysis stops complaining
        // and the body reads cleanly.
        var dwConv = _dwConv ?? throw new InvalidOperationException("OnFirstForward did not allocate _dwConv.");
        var dwBn = _dwBn ?? throw new InvalidOperationException("OnFirstForward did not allocate _dwBn.");
        var projectConv = _projectConv ?? throw new InvalidOperationException("OnFirstForward did not allocate _projectConv.");
        var projectBn = _projectBn ?? throw new InvalidOperationException("OnFirstForward did not allocate _projectBn.");

        // #1668: every per-stage activation below is read by the NEXT stage (chained),
        // so compute into locals and mirror to the backward-cache fields only when an
        // eager Backward will read them. In an InferenceMode arena loop the fields stay
        // null, so nothing references recycled scratch across the per-step Reset.
        bool cacheBwd = ShouldCacheForBackward;
        _lastInput = cacheBwd ? input : null;
        if (!cacheBwd)
        {
            // A fused stage below skips the assignments of the stage it replaces, so drop what a previous training
            // forward cached here rather than keep its tensors alive through inference.
            _lastExpandOut = _lastExpandBnOut = _lastExpandActOut = null;
            _lastDwOut = _lastDwBnOut = _lastDwActOut = null;
            _lastSeOut = _lastProjectOut = _lastProjectBnOut = null;
        }
        Tensor<T> x = input;

        // In inference each convolution's batch norm (and the block activation after it) folds into the convolution,
        // and the depthwise stage, whose batch norm cannot fold, runs batch norm and activation as one pass: a
        // MobileNetV2 predict otherwise spent most of its time in separate batch-norm and four-op ReLU6 passes. Each
        // helper declines (training, a tape, a capture, an observer) and the stage then runs unfused, as below.
        var blockActivation = FusedActivationType.None;
        bool fuse = !cacheBwd && ConvolutionBatchNormFolding<T>.TryGetFusedActivation(ScalarActivation, out blockActivation);

        // Expansion phase (if expansion > 1)
        if (_hasExpansion && _expandConv is not null && _expandBn is not null
            && fuse && ConvolutionBatchNormFolding<T>.TryForward(_expandConv, _expandBn, x, blockActivation, out var expanded))
        {
            x = expanded;
        }
        else if (_hasExpansion && _expandConv is not null && _expandBn is not null)
        {
            var expandOut = _expandConv.Forward(x);
            _lastExpandOut = cacheBwd ? expandOut : null;
            var expandBnOut = _expandBn.Forward(expandOut);
            _lastExpandBnOut = cacheBwd ? expandBnOut : null;
            var expandActOut = ApplyBlockActivation(expandBnOut);
            _lastExpandActOut = cacheBwd ? expandActOut : null;
            x = expandActOut;
        }

        // Depthwise convolution phase
        if (fuse && ConvolutionBatchNormFolding<T>.TryDepthwiseBatchNormActivation(dwConv, dwBn, x, blockActivation, out var dwFolded))
        {
            x = dwFolded;
        }
        else
        {
            var dwOut = dwConv.Forward(x);
            _lastDwOut = cacheBwd ? dwOut : null;
            if (fuse && ConvolutionBatchNormFolding<T>.TryBatchNormActivation(dwBn, dwOut, blockActivation, out var dwFused))
            {
                x = dwFused;
            }
            else
            {
                var dwBnOut = dwBn.Forward(dwOut);
                _lastDwBnOut = cacheBwd ? dwBnOut : null;
                var dwActOut = ApplyBlockActivation(dwBnOut);
                _lastDwActOut = cacheBwd ? dwActOut : null;
                x = dwActOut;
            }
        }

        // Squeeze-and-Excitation phase (optional)
        // Note: SE layer expects NHWC format, but our tensors are in NCHW format
        if (_useSE && _se is not null)
        {
            // Transpose NCHW [B, C, H, W] -> NHWC [B, H, W, C]
            var seInput = TransposeNCHWToNHWC(x);
            var seOutput = _se.Forward(seInput);
            // Transpose NHWC [B, H, W, C] -> NCHW [B, C, H, W]
            var seOut = TransposeNHWCToNCHW(seOutput);
            _lastSeOut = cacheBwd ? seOut : null;
            x = seOut;
        }

        // Projection phase (LINEAR - no activation). Its fold needs no block activation, so a block whose activation the
        // fused kernels do not compute (hard-swish) still folds it; the helper itself declines training, a tape, a
        // capture and an observer.
        Tensor<T> projectBnOut;
        if (!cacheBwd && ConvolutionBatchNormFolding<T>.TryForward(projectConv, projectBn, x, FusedActivationType.None, out var projected))
        {
            projectBnOut = projected;
        }
        else
        {
            var projectOut = projectConv.Forward(x);
            _lastProjectOut = cacheBwd ? projectOut : null;
            projectBnOut = projectBn.Forward(projectOut);
            _lastProjectBnOut = cacheBwd ? projectBnOut : null;
        }

        // Residual connection (only if dimensions match)
        if (_useResidual)
        {
            return AddTensors(projectBnOut, input);
        }

        return projectBnOut;
    }

    /// <summary>
    /// Updates the parameters of all sub-layers.
    /// </summary>
    /// <param name="learningRate">The learning rate for parameter updates.</param>
    public override void UpdateParameters(T learningRate)
    {
        _expandConv?.UpdateParameters(learningRate);
        _expandBn?.UpdateParameters(learningRate);
        _dwConv?.UpdateParameters(learningRate);
        _dwBn?.UpdateParameters(learningRate);
        _se?.UpdateParameters(learningRate);
        _projectConv?.UpdateParameters(learningRate);
        _projectBn?.UpdateParameters(learningRate);
    }

    /// <summary>
    /// Loads torchvision <c>InvertedResidual</c> weights (bias-free convolutions + batch norms) into this block.
    /// A forward pass must have run first so lazy sub-layers are materialized.
    /// </summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string prefix)
    {
        if (_dwConv is null || _dwBn is null || _projectConv is null || _projectBn is null)
            throw new InvalidOperationException(
                "Run a forward pass before loading weights so the inverted residual block's lazy sub-layers are initialized.");

        if (Reference == InvertedResidualReference.MobileNetV3)
        {
            LoadMobileNetV3Weights(source, prefix);
            return;
        }

        static void CopyConvZeroBias(ConvolutionalLayer<T> conv, AiDotNet.ModelLoading.TorchTensorSource src, string weightName)
        {
            conv.MaterializeParameters();
            var filters = conv.GetFilters();
            src.CopyTo(weightName, filters.Shape.ToArray(), filters);
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(filters);
            var biases = conv.GetBiases();
            if (biases is not null && biases.Length > 0)
            {
                biases.AsWritableSpan().Clear();
                biases.IncrementVersion();
                AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(biases);
            }
        }

        int convIndex = 0;
        if (_expandConv is not null && _expandBn is not null)
        {
            CopyConvZeroBias(_expandConv, source, $"{prefix}.conv.{convIndex}.0.weight");
            AiDotNet.TextToSpeech.CodecBased.TorchParameters.BatchNorm(
                _expandBn, source, $"{prefix}.conv.{convIndex}.1.", _expandConv.OutputDepth);
            convIndex++;
        }

        CopyConvZeroBias(_dwConv, source, $"{prefix}.conv.{convIndex}.0.weight");
        AiDotNet.TextToSpeech.CodecBased.TorchParameters.BatchNorm(
            _dwBn, source, $"{prefix}.conv.{convIndex}.1.", _dwConv.OutputDepth);
        convIndex++;

        CopyConvZeroBias(_projectConv, source, $"{prefix}.conv.{convIndex}.weight");
        AiDotNet.TextToSpeech.CodecBased.TorchParameters.BatchNorm(
            _projectBn, source, $"{prefix}.conv.{convIndex + 1}.", _projectConv.OutputDepth);
    }

    // torchvision's mobilenet_v3 InvertedResidual: block.0 (expansion), then the depthwise stage, the squeeze-and-excitation
    // (fc1, fc2 as 1x1 convolutions) and the projection, each a Conv2dNormActivation (0: convolution, 1: batch norm).
    private void LoadMobileNetV3Weights(AiDotNet.ModelLoading.TorchTensorSource source, string prefix)
    {
        int index = 0;
        foreach (var (conv, norm) in Stages())
        {
            if (ReferenceEquals(conv, _projectConv) && _se is not null) _se.LoadTorchWeights(source, $"{prefix}.block.{index++}");
            conv.MaterializeParameters();
            AiDotNet.TextToSpeech.CodecBased.TorchParameters.Conv2d(conv, source, $"{prefix}.block.{index}.0.weight",
                conv.GetFilters().Shape.ToArray(), null);
            AiDotNet.TextToSpeech.CodecBased.TorchParameters.BatchNorm(norm, source, $"{prefix}.block.{index++}.1.", conv.OutputDepth);
        }
    }

    // The convolutions with their batch norms, in the order they run.
    private IEnumerable<(ConvolutionalLayer<T> Conv, BatchNormalizationLayer<T> Norm)> Stages()
    {
        if (_expandConv is not null && _expandBn is not null) yield return (_expandConv, _expandBn);
        if (_dwConv is not null && _dwBn is not null) yield return (_dwConv, _dwBn);
        if (_projectConv is not null && _projectBn is not null) yield return (_projectConv, _projectBn);
    }

    /// <summary>
    /// torchvision's initialization of MobileNetV2 and V3: every convolution N(0, 2 / fan-out), biases zero. The batch norms
    /// start at scale one and shift zero already. The block's shape must be resolved.
    /// </summary>
    internal void InitializeLikeReference(Random random)
    {
        foreach (var (conv, _) in Stages()) MobileNetInitialization.Convolution(conv, random);
        _se?.InitializeLikeReference(random);
    }

    // --- ILayerSerializationExtras: serialize internal BN running stats ---

    int ILayerSerializationExtras<T>.ExtraParameterCount
    {
        get
        {
            int count = 0;
            if (_expandBn is ILayerSerializationExtras<T> eb) count += eb.ExtraParameterCount;
            if (_dwBn is ILayerSerializationExtras<T> db) count += db.ExtraParameterCount;
            if (_projectBn is ILayerSerializationExtras<T> pb) count += pb.ExtraParameterCount;
            return count;
        }
    }

    Vector<T> ILayerSerializationExtras<T>.GetExtraParameters()
    {
        var parts = new List<T>();
        if (_expandBn is ILayerSerializationExtras<T> eb)
            parts.AddRange(eb.GetExtraParameters().ToArray());
        if (_dwBn is ILayerSerializationExtras<T> db)
            parts.AddRange(db.GetExtraParameters().ToArray());
        if (_projectBn is ILayerSerializationExtras<T> pb)
            parts.AddRange(pb.GetExtraParameters().ToArray());
        return new Vector<T>(parts.ToArray());
    }

    void ILayerSerializationExtras<T>.SetExtraParameters(Vector<T> extraParameters)
    {
        // Buffer until OnFirstForward resolves shapes when arriving pre-
        // resolution: _expandBn/_dwBn/_projectBn are null at construction
        // (lazy ctor; allocated in OnFirstForward once inChannels is
        // observed), so the type-checks below all skip and the extras
        // are silently dropped. Without buffering, BN running mean/var
        // for a deserialized checkpoint stay at zero and inference
        // diverges from the trained model.
        if (!IsShapeResolved)
        {
            _pendingExtraParameters = extraParameters;
            return;
        }
        ApplyExtraParametersUnsafe(extraParameters);
    }

    /// <summary>
    /// Buffer for ILayerSerializationExtras.SetExtraParameters when
    /// called pre-OnFirstForward. Replayed inside OnFirstForward once
    /// _expandBn/_dwBn/_projectBn are allocated.
    /// </summary>
    [Scratch]
    private Vector<T>? _pendingExtraParameters;

    private void ApplyExtraParametersUnsafe(Vector<T> extraParameters)
    {
        int offset = 0;
        if (_expandBn is ILayerSerializationExtras<T> eb)
        {
            int count = eb.ExtraParameterCount;
            if (offset + count > extraParameters.Length)
                throw new ArgumentException(
                    $"Truncated extra-parameters for expand BN: need {offset + count} but got {extraParameters.Length}.");
            eb.SetExtraParameters(extraParameters.SubVector(offset, count));
            offset += count;
        }
        if (_dwBn is ILayerSerializationExtras<T> db)
        {
            int count = db.ExtraParameterCount;
            if (offset + count > extraParameters.Length)
                throw new ArgumentException(
                    $"Truncated extra-parameters for depthwise BN: need {offset + count} but got {extraParameters.Length}.");
            db.SetExtraParameters(extraParameters.SubVector(offset, count));
            offset += count;
        }
        if (_projectBn is ILayerSerializationExtras<T> pb)
        {
            int count = pb.ExtraParameterCount;
            if (offset + count > extraParameters.Length)
                throw new ArgumentException(
                    $"Truncated extra-parameters for project BN: need {offset + count} but got {extraParameters.Length}.");
            pb.SetExtraParameters(extraParameters.SubVector(offset, count));
        }
    }

    /// <summary>
    /// Resets the internal state of the block.
    /// </summary>
    public override void ResetState()
    {
        _lastInput = null;
        _lastExpandOut = null;
        _lastExpandBnOut = null;
        _lastExpandActOut = null;
        _lastDwOut = null;
        _lastDwBnOut = null;
        _lastDwActOut = null;
        _lastSeOut = null;
        _lastProjectOut = null;
        _lastProjectBnOut = null;

        // All sub-layers stay null until OnFirstForward resolves the
        // input channel count; null-guard so ResetState before any
        // forward is a no-op rather than throwing.
        _expandConv?.ResetState();
        _expandBn?.ResetState();
        _dwConv?.ResetState();
        _dwBn?.ResetState();
        _se?.ResetState();
        _projectConv?.ResetState();
        _projectBn?.ResetState();
    }



    #region Helper Methods

    private Tensor<T> ApplyBlockActivation(Tensor<T> input)
    {
        if (ScalarActivation is null)
            return input;
        return ScalarActivation.Activate(input);
    }

    private Tensor<T> ApplyBlockActivationDerivative(Tensor<T> input, Tensor<T> gradient)
    {
        if (ScalarActivation is null)
            return gradient;
        var derivative = ScalarActivation.Derivative(input);
        return MultiplyTensors(gradient, derivative);
    }

    /// <summary>
    /// Multiplies two tensors element-wise using vectorized Engine operations.
    /// </summary>
    private Tensor<T> MultiplyTensors(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorMultiply(a, b);
    }

    /// <summary>
    /// Adds two tensors element-wise using vectorized Engine operations.
    /// </summary>
    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorAdd(a, b);
    }

    /// <summary>
    /// Transposes a tensor from NCHW to NHWC format.
    /// Supports both 3D [C, H, W] and 4D [B, C, H, W] inputs.
    /// Uses vectorized Engine.TensorPermute operation.
    /// </summary>
    private Tensor<T> TransposeNCHWToNHWC(Tensor<T> input)
    {
        int rank = input.Shape.Length;
        if (rank == 3)
        {
            // 3D input [C, H, W] -> add batch dimension -> [1, C, H, W]
            var input4D = input.Reshape([1, input.Shape[0], input.Shape[1], input.Shape[2]]);
            // NCHW [0, 1, 2, 3] -> NHWC [0, 2, 3, 1]
            var result4D = Engine.TensorPermute(input4D, [0, 2, 3, 1]);
            // Remove batch dimension -> [H, W, C]
            return result4D.Reshape([result4D.Shape[1], result4D.Shape[2], result4D.Shape[3]]);
        }
        else if (rank == 4)
        {
            // 4D input: NCHW [0, 1, 2, 3] -> NHWC [0, 2, 3, 1]
            return Engine.TensorPermute(input, [0, 2, 3, 1]);
        }
        else
        {
            // Higher rank: flatten leading dims, transpose, restore
            int flatBatch = 1;
            for (int d = 0; d < rank - 3; d++)
                flatBatch *= input.Shape[d];
            var input4D = input.Reshape([flatBatch, input.Shape[rank - 3], input.Shape[rank - 2], input.Shape[rank - 1]]);
            var result4D = Engine.TensorPermute(input4D, [0, 2, 3, 1]);
            var outputShape = new int[rank];
            for (int d = 0; d < rank - 3; d++)
                outputShape[d] = input.Shape[d];
            outputShape[rank - 3] = result4D.Shape[1];
            outputShape[rank - 2] = result4D.Shape[2];
            outputShape[rank - 1] = result4D.Shape[3];
            return result4D.Reshape(outputShape);
        }
    }

    /// <summary>
    /// Transposes a tensor from NHWC to NCHW format.
    /// Supports both 3D [H, W, C] and 4D [B, H, W, C] inputs.
    /// Uses vectorized Engine.TensorPermute operation.
    /// </summary>
    private Tensor<T> TransposeNHWCToNCHW(Tensor<T> input)
    {
        int rank = input.Shape.Length;
        if (rank == 3)
        {
            // 3D input [H, W, C] -> add batch dimension -> [1, H, W, C]
            var input4D = input.Reshape([1, input.Shape[0], input.Shape[1], input.Shape[2]]);
            // NHWC [0, 1, 2, 3] -> NCHW [0, 3, 1, 2]
            var result4D = Engine.TensorPermute(input4D, [0, 3, 1, 2]);
            // Remove batch dimension -> [C, H, W]
            return result4D.Reshape([result4D.Shape[1], result4D.Shape[2], result4D.Shape[3]]);
        }
        else if (rank == 4)
        {
            // 4D input: NHWC [0, 1, 2, 3] -> NCHW [0, 3, 1, 2]
            return Engine.TensorPermute(input, [0, 3, 1, 2]);
        }
        else
        {
            // Higher rank: flatten leading dims, transpose, restore
            int flatBatch = 1;
            for (int d = 0; d < rank - 3; d++)
                flatBatch *= input.Shape[d];
            var input4D = input.Reshape([flatBatch, input.Shape[rank - 3], input.Shape[rank - 2], input.Shape[rank - 1]]);
            var result4D = Engine.TensorPermute(input4D, [0, 3, 1, 2]);
            var outputShape = new int[rank];
            for (int d = 0; d < rank - 3; d++)
                outputShape[d] = input.Shape[d];
            outputShape[rank - 3] = result4D.Shape[1];
            outputShape[rank - 2] = result4D.Shape[2];
            outputShape[rank - 1] = result4D.Shape[3];
            return result4D.Reshape(outputShape);
        }
    }

    #endregion

    /// <summary>
    /// Returns layer-specific metadata for serialization purposes.
    /// </summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["InChannels"] = InChannels.ToString();
        metadata["OutChannels"] = OutChannels.ToString();
        metadata["ExpansionRatio"] = ExpansionRatio.ToString();
        metadata["Stride"] = Stride.ToString();
        metadata["UseSE"] = _useSE.ToString();
        metadata["KernelSize"] = KernelSize.ToString();
        metadata["ExpandedChannels"] = ExpandedChannels.ToString();
        metadata["SERatio"] = _seRatio.ToString();
        metadata["Reference"] = Reference.ToString();
        return metadata;
    }

}

/// <summary>The published network an <see cref="InvertedResidualBlock{T}"/> reproduces.</summary>
internal enum InvertedResidualReference
{
    /// <summary>None: the block's own arguments decide.</summary>
    None = 0,

    /// <summary>Sandler et al. 2018: convolutions without bias.</summary>
    MobileNetV2 = 1,

    /// <summary>Howard et al. 2019: convolutions without bias, batch norm ε 1e-3 with an average decay of 0.99, and a
    /// hard-sigmoid squeeze-and-excitation gate over a bottleneck that is a multiple of 8.</summary>
    MobileNetV3 = 2,
}

/// <summary>torchvision's initialization shared by MobileNetV2 and MobileNetV3.</summary>
internal static class MobileNetInitialization
{
    /// <summary>N(0, 2 / fan-out) for a convolution's weights, and zero for its bias.</summary>
    internal static void Convolution<T>(ConvolutionalLayer<T> conv, Random random)
    {
        conv.MaterializeParameters();
        double fanOut = (double)conv.OutputDepth / conv.Groups * conv.KernelSize * conv.KernelSize;
        Normal(conv.GetFilters(), random, Math.Sqrt(2.0 / fanOut));
        if (conv.UseBias) Zero(conv.GetBiases());
    }

    /// <summary>N(0, <paramref name="std"/>²).</summary>
    internal static void Normal<T>(Tensor<T> weights, Random random, double std)
    {
        AiDotNet.TextToSpeech.CodecBased.TorchParameters.Gaussian<T>(random, weights.Length, std).AsSpan().CopyTo(weights.AsWritableSpan());
        Written(weights);
    }

    internal static void Zero<T>(Tensor<T>? values)
    {
        if (values is null) return;
        values.AsWritableSpan().Clear();
        Written(values);
    }

    private static void Written<T>(Tensor<T> values)
    {
        values.IncrementVersion();
        AiDotNetEngine.Current.InvalidatePersistentTensor(values);
    }

    /// <summary>
    /// Sizes the layers of a new network for its picture, one after the other, and gives every one torchvision's initial
    /// weights: convolutions by <see cref="Convolution{T}"/>, linear layers N(0, 0.01²) with a zero bias. The last layer has
    /// <paramref name="outputs"/> outputs.
    /// </summary>
    internal static void Initialize<T>(IEnumerable<ILayer<T>> layers, int channels, int height, int width, int outputs, Random random)
    {
        var shape = new[] { 1, channels, height, width };
        foreach (var layer in layers.OfType<LayerBase<T>>())
        {
            layer.ResolveFromShape(shape);
            switch (layer)
            {
                case ConvolutionalLayer<T> conv when conv.KernelSize == 1 && shape[2] == 1 && shape[3] == 1 && conv.UseBias:
                    // MobileNetV3's first classifier layer, a linear layer written as a convolution of one pixel.
                    conv.MaterializeParameters();
                    Normal(conv.GetFilters(), random, 0.01);
                    Zero(conv.GetBiases());
                    break;
                case ConvolutionalLayer<T> conv:
                    Convolution(conv, random);
                    break;
                case InvertedResidualBlock<T> block:
                    block.InitializeLikeReference(random);
                    break;
                case DenseLayer<T> dense:
                    int inputs = shape.Skip(1).Aggregate(1, (a, b) => a * b);
                    var weights = AiDotNet.TextToSpeech.CodecBased.TorchParameters.Gaussian<double>(random, inputs * outputs, 0.01);
                    AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(AiDotNetEngine.Current, dense, inputs, outputs,
                        weights.ToArray(), null);
                    break;
                case DropoutLayer<T>:
                    // Keeps the shape; its own output shape is not known before the first forward.
                    continue;
            }

            var output = layer.GetOutputShape();
            // Layers report the shape of one picture or of a batch of one.
            shape = output.Length switch
            {
                4 => output,
                3 => new[] { 1, output[0], output[1], output[2] },
                2 => new[] { 1, output[1] },
                1 => new[] { 1, output[0] },
                _ => throw new InvalidOperationException($"{layer.GetType().Name} reports no usable output shape."),
            };
        }
    }
}

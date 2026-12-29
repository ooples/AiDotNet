using AiDotNet.Helpers;
using AiDotNet.ActivationFunctions;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.Enhancement;

/// <summary>
/// The MIA-VSR network (Zhou et al., CVPR 2024, arXiv:2401.06312): shallow features, SPyNet patch
/// alignment, bidirectional second-order propagation through inter-and-intra-frame attention blocks
/// with adaptive masked processing, and a pixel-shuffle reconstruction head.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>Propagation.</b> Branch m (backward, forward, backward, forward) refines every frame from the
/// previous branch's output: X_{m+1}^t = FPM(X_m^t, X_{m+1}^{t-1}, X_{m+1}^{t-2}), where t-1 and t-2
/// are the two frames this branch already processed in its own direction. A branch is a residual group
/// of attention blocks closed by a 3x3 convolution.
/// </para>
/// <para>
/// <b>Inter-and-intra-frame attention (IIAB).</b> Within each window, queries come from the current
/// frame only, while keys and values come from [X^{t-2}; X^{t-1}; X^t] through projections shared between
/// inter and intra tokens, plus a learnable relative position bias. LayerNorm and an FFN follow,
/// Swin-style.
/// </para>
/// <para>
/// <b>Patch alignment</b> follows PSRT, which MIA-VSR builds on. SPyNet estimates flow between
/// low-resolution frames. Two-hop motion is composed on the destination lattice before the
/// motion is averaged over 8x8 patches and used to sample features with nearest interpolation.
/// The moves are discrete, so no gradient reaches
/// the flow estimator through them. A pretrained SPyNet stays frozen as in PSRT, its flow computed outside
/// the gradient tape; when SPyNet trains (built from scratch, or a pretrained one opted into BasicVSR++-style
/// fine-tuning), each flow is estimated on the tape and a photometric warp loss trains it.
/// </para>
/// <para>
/// <b>Adaptive masked processing.</b> A 1x1 projection of |LN(X^t) − LN(X^{t-1})|, the same block's
/// input on consecutive frames, scores each position. In training a two-way Gumbel-softmax at
/// temperature τ samples a binary keep-mask, with straight-through gradients to the scorer. The
/// difference of the two Gumbel draws is a logistic variable, so the keep probability is
/// σ((score + logistic) / τ); its soft values feed the mask-sparsity loss. At inference a position is
/// kept when its score is positive. Both after the attention and after the FFN, a dropped position
/// copies that block's previous-frame result. At inference this is real sparse computation: only kept
/// positions run the query projection, attention, output projection and FFN, while keys and values are
/// always computed, as in the paper's cost analysis (Fig. 3).
/// </para>
/// </remarks>
internal sealed class MiaVsrNetwork<T>
{
    private readonly int _inputChannels;
    private readonly int _channels;
    private readonly int _window;
    private readonly int _heads;
    private readonly int _ffnRatio;
    private readonly int _branches;
    private readonly int _blocksPerBranch;
    private readonly int _scale;
    private readonly int _reconChannels;
    private readonly double _temperature;
    private readonly Tensor<T> _relativeIndex;

    private readonly List<ILayer<T>> _layers = new();
    private IReadOnlyList<ILayer<T>>? _bindSource;

    // Roles over _layers, assigned by Build.
    private ConvolutionalLayer<T> _shallow;
    // The SPyNet flow estimator for PSRT patch alignment: the caller's pretrained one, or a fresh one trained
    // from scratch. It is the final entry of the graph published through Layers, so it is serialized and cloned
    // with the network. While it is frozen, flow is estimated under NoGradScope and it receives no gradient; the
    // owning model sets its LearningRateScale only for a step in which flow trains.
    private SpyNetLayer<T> _flow;
    private readonly SpyNetLayer<T>? _flowSource;
    // Gumbel noise is a function of (seed, training step, mask position), not of draw order, so a compiled
    // replay that runs the masks in another order samples exactly what the eager tape does, and every
    // forward of one optimizer step (a step may evaluate the objective more than once) shares one draw.
    private readonly NoiseClock _noiseClock;
    private int? _noiseSeed;
    private readonly List<AttentionBlock[]> _branchBlocks = new();
    private readonly List<ConvolutionalLayer<T>> _branchConvs = new();
    private readonly List<(ConvolutionalLayer<T> Conv, PixelShuffleLayer<T> Shuffle)> _upsample = new();
    // Missing only in older saved graphs and supplied layers built to that layout.
    private ConvolutionalLayer<T>? _beforeUpsample;
    private ConvolutionalLayer<T> _hrConv;
    private ConvolutionalLayer<T> _lastConv;

    public MiaVsrNetwork(MIAVSROptions options, int inputChannels, SpyNetLayer<T>? flowEstimator)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        if (inputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inputChannels));
        // A supplied estimator already resolved for other frames would reject the first flow pass; say so here.
        if (flowEstimator is not null && flowEstimator.ResolvedFrameChannels > 0 && flowEstimator.ResolvedFrameChannels != inputChannels)
            throw new ArgumentException(
                $"The flow estimator was built for {flowEstimator.ResolvedFrameChannels}-channel frames, but MIA-VSR uses {inputChannels}.",
                nameof(flowEstimator));
        if (options.NumFeatures <= 0) throw new ArgumentOutOfRangeException(nameof(options), "NumFeatures must be positive.");
        if (options.NumHeads <= 0 || options.NumFeatures % options.NumHeads != 0)
            throw new ArgumentException(
                $"NumFeatures ({options.NumFeatures}) must be divisible by NumHeads ({options.NumHeads}).", nameof(options));
        if (options.WindowSize <= 0) throw new ArgumentOutOfRangeException(nameof(options), "WindowSize must be positive.");
        if (options.FeedForwardRatio <= 0) throw new ArgumentOutOfRangeException(nameof(options), "FeedForwardRatio must be positive.");
        if (options.NumPropagationBranches <= 0) throw new ArgumentOutOfRangeException(nameof(options), "NumPropagationBranches must be positive.");
        if (options.BlocksPerBranch <= 0) throw new ArgumentOutOfRangeException(nameof(options), "BlocksPerBranch must be positive.");
        if (options.ScaleFactor <= 0 || (options.ScaleFactor & (options.ScaleFactor - 1)) != 0)
            throw new ArgumentOutOfRangeException(nameof(options), $"ScaleFactor must be a positive power of two; got {options.ScaleFactor}.");
        if (options.ReconstructionChannels <= 0) throw new ArgumentOutOfRangeException(nameof(options), "ReconstructionChannels must be positive.");
        // An infinite temperature scales every score to zero: all soft masks 0.5, all hard masks off.
        if (double.IsNaN(options.GumbelTemperature) || double.IsInfinity(options.GumbelTemperature) || options.GumbelTemperature <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "GumbelTemperature must be finite and positive.");
        // Zero disables the sparsity term; anything negative or non-finite would silently drop or invert it.
        if (double.IsNaN(options.MaskLossWeight) || double.IsInfinity(options.MaskLossWeight) || options.MaskLossWeight < 0)
            throw new ArgumentOutOfRangeException(nameof(options), "MaskLossWeight must be finite and non-negative.");
        if (options.FlowFreezeSteps < 0) throw new ArgumentOutOfRangeException(nameof(options), "FlowFreezeSteps must be non-negative.");
        if (double.IsNaN(options.FlowLearningRateScale) || double.IsInfinity(options.FlowLearningRateScale) || options.FlowLearningRateScale <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "FlowLearningRateScale must be finite and positive.");
        if (double.IsNaN(options.FlowLossWeight) || double.IsInfinity(options.FlowLossWeight) || options.FlowLossWeight < 0)
            throw new ArgumentOutOfRangeException(nameof(options), "FlowLossWeight must be finite and non-negative.");

        _inputChannels = inputChannels;
        _channels = options.NumFeatures;
        _window = options.WindowSize;
        _heads = options.NumHeads;
        _ffnRatio = options.FeedForwardRatio;
        _branches = options.NumPropagationBranches;
        _blocksPerBranch = options.BlocksPerBranch;
        _scale = options.ScaleFactor;
        _flowSource = flowEstimator;
        _reconChannels = options.ReconstructionChannels;
        _temperature = options.GumbelTemperature;
        _noiseClock = new NoiseClock();
        _relativeIndex = BuildRelativeIndex(_window);

        Build();
    }

    /// <summary>Every layer of the network, in a fixed order, for the owning model to publish.</summary>
    public IReadOnlyList<ILayer<T>> Layers => _layers;

    /// <summary>
    /// When true, inference computes every position and blends by the mask instead of computing only the
    /// kept ones. The two are mathematically identical; this exists so tests can prove the sparse path is.
    /// </summary>
    internal bool DenseInference { get; set; }

    /// <summary>The smallest frame side the flow estimator accepts; smaller frames are padded for it.</summary>
    public int MinimumFlowSize => 1 << (_flow.NumLevels - 1);

    /// <summary>The SPyNet flow estimator the alignment uses; the last entry of <see cref="Layers"/>.</summary>
    internal SpyNetLayer<T> FlowEstimator => _flow;

    /// <summary>
    /// When true, the training forward estimates flow on the tape and reports the photometric flow loss, so the
    /// objective trains SPyNet; when false, flow is estimated under NoGradScope and SPyNet receives no gradient.
    /// </summary>
    internal bool TrainFlowEstimator { get; set; }

    /// <summary>
    /// Points every role at the model's current layers, position for position, after a deserialize or
    /// eager clone replaced the instances; does nothing while the graph is unchanged.
    /// </summary>
    public void BindTo(IReadOnlyList<ILayer<T>> layers)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        bool same = layers.Count == _layers.Count;
        for (int i = 0; same && i < layers.Count; i++)
        {
            same = ReferenceEquals(layers[i], _layers[i]);
        }

        if (same) return;
        int publishedCount = _layers.Count + (_beforeUpsample is null ? 1 : 0);
        bool legacy = layers.Count == publishedCount - 1;
        if (!legacy && layers.Count != publishedCount)
            throw new InvalidOperationException(
                $"MIA-VSR needs {publishedCount} layers or {publishedCount - 1} for its earlier layout. Found {layers.Count}.");

        // Rebinding replaces every role at once; a layer of the wrong type part-way through must leave the
        // network exactly as it was, not half-bound.
        var flowBefore = _flow;
        var previous = (Layers: _layers.ToList(), Blocks: _branchBlocks.ToList(), Convs: _branchConvs.ToList(),
            Upsample: _upsample.ToList(), Shallow: _shallow, Projection: _beforeUpsample, Hr: _hrConv, Last: _lastConv);
        _bindSource = layers;
        try
        {
            // Add verifies the type at every position, including the pixel-shuffle pairs.
            Build(includeProjection: !legacy);
        }
        catch
        {
            _layers.Clear(); _layers.AddRange(previous.Layers);
            _branchBlocks.Clear(); _branchBlocks.AddRange(previous.Blocks);
            _branchConvs.Clear(); _branchConvs.AddRange(previous.Convs);
            _upsample.Clear(); _upsample.AddRange(previous.Upsample);
            _shallow = previous.Shallow;
            _beforeUpsample = previous.Projection;
            _hrConv = previous.Hr;
            _lastConv = previous.Last;
            _flow = flowBefore;
            throw;
        }
        finally
        {
            _bindSource = null;
        }
    }

    /// <summary>
    /// Super-resolves a clip <c>[B, T, C, H, W]</c> (or one frame <c>[B, C, H, W]</c>) by the scale factor.
    /// </summary>
    /// <param name="input">The low-resolution clip.</param>
    /// <param name="training">True for the training forward: Gumbel-sampled masks, dense computation.</param>
    /// <param name="random">The noise source for the training-time Gumbel samples.</param>
    /// <param name="maskLoss">In training, the mean of every soft keep-mask as a tape scalar; otherwise null.</param>
    /// <param name="flowLoss">When <see cref="TrainFlowEstimator"/> is set in training, the mean photometric error of
    /// the estimated flows as a tape scalar; otherwise null.</param>
    public Tensor<T> Forward(Tensor<T> input, bool training, Random random, out Tensor<T>? maskLoss, out Tensor<T>? flowLoss)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (random is null) throw new ArgumentNullException(nameof(random));
        bool singleFrame = input.Shape.Length == 4;
        if (!singleFrame && input.Shape.Length != 5)
            throw new ArgumentException(
                $"MIA-VSR expects a clip [B, T, C, H, W] or a frame [B, C, H, W]; got rank {input.Shape.Length}.", nameof(input));

        var engine = AiDotNetEngine.Current;
        var clip = singleFrame
            ? engine.Reshape(input, new[] { input.Shape[0], 1, input.Shape[1], input.Shape[2], input.Shape[3] })
            : input;
        int batch = clip.Shape[0], frames = clip.Shape[1], channels = clip.Shape[2];
        int height = clip.Shape[3], width = clip.Shape[4];
        if (channels != _inputChannels)
            throw new ArgumentException($"MIA-VSR was built for {_inputChannels} input channels; got {channels}.", nameof(input));

        // Frames are zero-padded to whole windows; the output is cropped back.
        int paddedH = (height + _window - 1) / _window * _window;
        int paddedW = (width + _window - 1) / _window * _window;
        var lowRes = PadFrames(engine, clip, paddedH, paddedW);
        var geometry = new WindowGeometry(batch, paddedH, paddedW, _window);
        var shallow = new Tensor<T>[frames];
        for (int t = 0; t < frames; t++)
        {
            shallow[t] = ToTokens(engine, _shallow.Forward(lowRes[t]));
        }

        var alignment = new PatchAlignment(engine, _flow, lowRes, geometry, MinimumFlowSize, _channels,
            trackFlowLoss: training && TrainFlowEstimator, published: _beforeUpsample is not null);
        NoiseSource? noise = null;
        if (training)
        {
            _noiseSeed ??= random.Next();
            noise = new NoiseSource(_noiseSeed.Value, _noiseClock, AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive);
        }

        var context = new ForwardContext(training, noise, _temperature, DenseInference);
        var current = shallow;
        for (int m = 0; m < _branches; m++)
        {
            current = Propagate(engine, m, current, alignment, geometry, context);
        }

        var hr = new Tensor<T>[frames];
        for (int t = 0; t < frames; t++)
        {
            // The released model consumes forward_2 directly. Earlier files added
            // the spatial stream a second time and had no pre-upsampling projection.
            var tokens = _beforeUpsample is null ? engine.TensorAdd(current[t], shallow[t]) : current[t];
            var frame = Reconstruct(engine, tokens, lowRes[t], geometry);
            if (paddedH != height || paddedW != width)
            {
                frame = engine.TensorNarrow(engine.TensorNarrow(frame, dim: 2, start: 0, length: height * _scale),
                    dim: 3, start: 0, length: width * _scale);
            }

            hr[t] = engine.Reshape(frame, new[] { batch, 1, channels, height * _scale, width * _scale });
        }

        maskLoss = context.MaskLoss(engine);
        flowLoss = alignment.FlowLoss();
        var result = frames == 1 ? hr[0] : engine.TensorConcatenate(hr, axis: 1);
        return singleFrame
            ? engine.Reshape(result, new[] { batch, channels, height * _scale, width * _scale })
            : result;
    }

    /// <summary>Splits a clip into frames, zero-padded to whole windows: <c>[B, C, H', W']</c> each.</summary>
    private static Tensor<T>[] PadFrames(IEngine engine, Tensor<T> clip, int paddedH, int paddedW)
    {
        int batch = clip.Shape[0], frames = clip.Shape[1], channels = clip.Shape[2];
        int height = clip.Shape[3], width = clip.Shape[4];
        var zero = MathHelper.GetNumericOperations<T>().Zero;
        var lowRes = new Tensor<T>[frames];
        for (int t = 0; t < frames; t++)
        {
            var frame = engine.Reshape(engine.TensorNarrow(clip, dim: 1, start: t, length: 1),
                new[] { batch, channels, height, width });
            lowRes[t] = paddedH == height && paddedW == width
                ? frame
                : engine.Pad(frame, 0, paddedH - height, 0, paddedW - width, zero);
        }

        return lowRes;
    }

    /// <summary>
    /// One feature propagation module: branch <paramref name="branch"/> refines every frame in its
    /// direction (even branches backward, odd forward) from its own outputs at the two frames it has
    /// already processed, as a residual group of attention blocks closed by a 3x3 convolution.
    /// </summary>
    private Tensor<T>[] Propagate(IEngine engine, int branch, Tensor<T>[] inputs, PatchAlignment alignment,
        WindowGeometry geometry, ForwardContext context)
    {
        int frames = inputs.Length;
        bool backward = branch % 2 == 0;
        int step = backward ? 1 : -1;
        var states = new BlockState[_blocksPerBranch];
        for (int n = 0; n < states.Length; n++) states[n] = new BlockState();

        var outputs = new Tensor<T>?[frames];
        var completed = new Tensor<T>[frames];
        for (int k = 0; k < frames; k++)
        {
            int t = backward ? frames - 1 - k : k;
            // mia_vsr_arch.py starts each direction with [current, current, current].
            // Later frames use [second-order, first-order, current]. Older files used
            // two empty contexts first, then the opposite order for the two neighbours.
            bool published = _beforeUpsample is not null;
            // At the second frame only one neighbour exists. The authors fill both
            // slots with that same aligned feature until a second hop is available.
            var initial = published && k == 0 ? engine.TensorIndexSelect(inputs[t], geometry.Partition, 0) : null;
            var first = initial ?? alignment.Neighbour(outputs, t, step, order: published && k > 1 ? 2 : 1);
            var second = published && k == 1 ? first :
                initial ?? alignment.Neighbour(outputs, t, step, order: published ? 1 : 2);

            var x = inputs[t];
            for (int n = 0; n < _blocksPerBranch; n++)
            {
                x = _branchBlocks[branch][n].Forward(engine, x, first, second, _relativeIndex, geometry, states[n], context);
            }

            completed[t] = engine.TensorAdd(inputs[t], ToTokens(engine, _branchConvs[branch].Forward(ToImage(engine, x, geometry))));
            outputs[t] = completed[t];
        }

        return completed;
    }

    /// <summary>
    /// The reconstruction head on one frame's propagated features: pixel-shuffle upsampling with
    /// LeakyReLU(0.1), a 3x3 convolution to the output channels, plus the bilinearly upsampled input.
    /// </summary>
    private Tensor<T> Reconstruct(IEngine engine, Tensor<T> tokens, Tensor<T> lowRes, WindowGeometry geometry)
    {
        var leaky = MathHelper.GetNumericOperations<T>().FromDouble(0.1);
        var feature = ToImage(engine, tokens, geometry);
        if (_beforeUpsample is not null) feature = _beforeUpsample.Forward(feature);
        foreach (var (conv, shuffle) in _upsample)
        {
            feature = engine.LeakyReLU(shuffle.Forward(conv.Forward(feature)), leaky);
        }

        feature = engine.LeakyReLU(_hrConv.Forward(feature), leaky);
        var residual = engine.Interpolate(lowRes, new[] { geometry.Height * _scale, geometry.Width * _scale }, InterpolateMode.Bilinear);
        return engine.TensorAdd(_lastConv.Forward(feature), residual);
    }

    private static Tensor<T> BuildRelativeIndex(int window)
    {
        // Kept for the object's lifetime: built outside any caller's TensorArena, which would reissue an engine
        // result's buffer after Reset/Dispose, into storage of its own.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        int w2 = window * window, span = 2 * window - 1;
        var numOps = MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;

        // Query q and key k over the window positions, split into rows (p / window) and columns (p mod window)
        var (keys, queries) = engine.TensorMeshgrid(engine.TensorArange<T>(0, w2, 1), engine.TensorArange<T>(0, w2, 1));
        var inverseWindow = numOps.FromDouble(1.0 / window);
        var windowSize = numOps.FromDouble(window);
        var queryRow = engine.TensorFloor(engine.TensorMultiplyScalar(engine.TensorAddScalar(queries, numOps.FromDouble(0.5)), inverseWindow));
        var keyRow = engine.TensorFloor(engine.TensorMultiplyScalar(engine.TensorAddScalar(keys, numOps.FromDouble(0.5)), inverseWindow));
        var queryColumn = engine.TensorSubtract(queries, engine.TensorMultiplyScalar(queryRow, windowSize));
        var keyColumn = engine.TensorSubtract(keys, engine.TensorMultiplyScalar(keyRow, windowSize));

        // (dy + window - 1) * span + (dx + window - 1)
        var offset = numOps.FromDouble(window - 1);
        var dy = engine.TensorAddScalar(engine.TensorSubtract(queryRow, keyRow), offset);
        var dx = engine.TensorAddScalar(engine.TensorSubtract(queryColumn, keyColumn), offset);
        var index = engine.TensorAdd(engine.TensorMultiplyScalar(dy, numOps.FromDouble(span)), dx);
        return ArenaOwnership.Owned(engine.Reshape(index, new[] { w2 * w2 }));
    }

    private static Tensor<T> ToTokens(IEngine engine, Tensor<T> image)
    {
        int b = image.Shape[0], c = image.Shape[1], h = image.Shape[2], w = image.Shape[3];
        return engine.Reshape(engine.TensorPermute(image, new[] { 0, 2, 3, 1 }), new[] { b * h * w, c });
    }

    private Tensor<T> ToImage(IEngine engine, Tensor<T> tokens, WindowGeometry g)
    {
        var grid = engine.Reshape(tokens, new[] { g.Batch, g.Height, g.Width, _channels });
        return engine.Reshape(engine.TensorPermute(grid, new[] { 0, 3, 1, 2 }), new[] { g.Batch, _channels, g.Height, g.Width });
    }

    [System.Diagnostics.CodeAnalysis.MemberNotNull(
        nameof(_shallow), nameof(_hrConv), nameof(_lastConv), nameof(_flow))]
    private void Build(bool includeProjection = true)
    {
        _layers.Clear();
        _branchBlocks.Clear();
        _branchConvs.Clear();
        _upsample.Clear();

        // mia_sliding_arch.py initializes Linear projections and relative position bias with
        // timm.trunc_normal_(std=.02), zeroing the linear biases. Its absolute bounds ±2 are
        // 100 standard deviations away, beyond the Gaussian samples representable by the RNG.
        // The Conv2d layers in mia_vsr_arch.py keep PyTorch's uniform ±1/sqrt(fan_in) start.
        DenseLayer<T> Projection(int width, IActivationFunction<T>? activation = null)
            => new(width, activation ?? new IdentityActivation<T>(), new NormalInitializationStrategy<T>());
        _shallow = Add(BasicVsrBlocks.Conv<T>(_channels, 3, null));

        int span = 2 * _window - 1;
        for (int m = 0; m < _branches; m++)
        {
            var blocks = new AttentionBlock[_blocksPerBranch];
            for (int n = 0; n < blocks.Length; n++)
            {
                blocks[n] = new AttentionBlock(
                    _channels, _heads, _window,
                    norm: Add(new LayerNormalizationLayer<T>(_channels)),
                    query: Add(Projection(_channels)),
                    key: Add(Projection(_channels)),
                    value: Add(Projection(_channels)),
                    bias: Add(new EmbeddingLayer<T>(span * span, _heads) { TableStart = new NormalInitializationStrategy<T>() }),
                    projection: Add(Projection(_channels)),
                    maskNorm: Add(new LayerNormalizationLayer<T>(_channels)),
                    maskScore: Add(Projection(1)),
                    ffnNorm: Add(new LayerNormalizationLayer<T>(_channels)),
                    ffnUp: Add(Projection(_channels * _ffnRatio, new GELUActivation<T>())),
                    ffnDown: Add(Projection(_channels)));
            }

            _branchBlocks.Add(blocks);
            _branchConvs.Add(Add(BasicVsrBlocks.Conv<T>(_channels, 3, null)));
        }

        // conv_before_upsample maps embed_dim to mid_channels without an activation.
        _beforeUpsample = includeProjection ? Add(BasicVsrBlocks.Conv<T>(_reconChannels, 3, null)) : null;
        for (int s = 1; s < _scale; s *= 2)
        {
            _upsample.Add((Add(BasicVsrBlocks.Conv<T>(_reconChannels * 4, 3, null)), Add(new PixelShuffleLayer<T>(2))));
        }

        _hrConv = Add(BasicVsrBlocks.Conv<T>(_reconChannels, 3, null));
        _lastConv = Add(BasicVsrBlocks.Conv<T>(_inputChannels, 3, null));
        _flow = Add(_flowSource ?? new SpyNetLayer<T>());
    }

    private TLayer Add<TLayer>(TLayer layer) where TLayer : class, ILayer<T>
    {
        if (_bindSource is not null)
        {
            int index = _layers.Count;
            if (index >= _bindSource.Count || _bindSource[index] is not TLayer existing)
            {
                throw new InvalidOperationException(
                    $"The layer graph does not match the MIA-VSR layout at position {index}: expected " +
                    $"{typeof(TLayer).Name}, found {(index < _bindSource.Count ? _bindSource[index].GetType().Name : "the end")}.");
            }

            layer = existing;
        }

        _layers.Add(layer);
        return layer;
    }

    /// <summary>Row bookkeeping for window partitioning of a padded <c>[B, H, W]</c> token grid.</summary>
    private sealed class WindowGeometry
    {
        public WindowGeometry(int batch, int height, int width, int window)
        {
            Batch = batch;
            Height = height;
            Width = width;
            Window = window;
            WindowsAcross = width / window;
            WindowsPerImage = height / window * WindowsAcross;
            Tokens = batch * height * width;

            WindowOfRow = new int[Tokens];
            PositionOfRow = new int[Tokens];
            var partition = new int[Tokens];
            var merge = new int[Tokens];
            int w2 = window * window;
            for (int b = 0; b < batch; b++)
            {
                for (int y = 0; y < height; y++)
                {
                    for (int x = 0; x < width; x++)
                    {
                        int row = (b * height + y) * width + x;
                        int windowIndex = b * WindowsPerImage + y / window * WindowsAcross + x / window;
                        int position = y % window * window + x % window;
                        int ordered = windowIndex * w2 + position;
                        WindowOfRow[row] = windowIndex;
                        PositionOfRow[row] = position;
                        partition[ordered] = row;
                        merge[row] = ordered;
                    }
                }
            }

            Partition = new Tensor<int>(partition, new[] { Tokens });
            Merge = new Tensor<int>(merge, new[] { Tokens });
        }

        public int Batch { get; }
        public int Height { get; }
        public int Width { get; }
        public int Window { get; }
        public int WindowsAcross { get; }
        public int WindowsPerImage { get; }
        public int Windows => Batch * WindowsPerImage;
        public int Tokens { get; }
        public int[] WindowOfRow { get; }
        public int[] PositionOfRow { get; }

        /// <summary>Window-ordered position to row-major row.</summary>
        public Tensor<int> Partition { get; }

        /// <summary>Row-major row to window-ordered position (the inverse of <see cref="Partition"/>).</summary>
        public Tensor<int> Merge { get; }

        /// <summary>
        /// Window-ordered rows of a neighbouring frame, each window moved by its own whole-pixel offset
        /// and clamped to the frame.
        /// </summary>
        public Tensor<int> ShiftedPartition(int[] offsetY, int[] offsetX)
        {
            var rows = new int[Tokens];
            int w2 = Window * Window;
            for (int windowIndex = 0; windowIndex < Windows; windowIndex++)
            {
                int b = windowIndex / WindowsPerImage, local = windowIndex % WindowsPerImage;
                int top = local / WindowsAcross * Window, left = local % WindowsAcross * Window;
                for (int p = 0; p < w2; p++)
                {
                    int y = Clamp(top + p / Window + offsetY[windowIndex], Height);
                    int x = Clamp(left + p % Window + offsetX[windowIndex], Width);
                    rows[windowIndex * w2 + p] = (b * Height + y) * Width + x;
                }
            }

            return new Tensor<int>(rows, new[] { Tokens });
        }

        private static int Clamp(int value, int size) => value < 0 ? 0 : value >= size ? size - 1 : value;
    }

    /// <summary>
    /// PSRT patch alignment: per-window whole-pixel motion between frames, from SPyNet flow computed
    /// once per frame pair. The alignment itself is discrete, so no gradient reaches SPyNet through it; when
    /// SPyNet trains, each flow is estimated on the tape and scored photometrically instead.
    /// </summary>
    private sealed class PatchAlignment
    {
        private readonly IEngine _constructionEngine;
        private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
        private readonly SpyNetLayer<T>? _flow;
        private readonly Tensor<T>[] _frames;
        private readonly WindowGeometry _geometry;
        private readonly int _minimumFlowSize;
        private readonly int _channels;
        private readonly Dictionary<(int From, int To), (double[] Dx, double[] Dy)> _fields = new();
        private readonly Dictionary<(int From, int To), Tensor<T>> _flows = new();
        private readonly bool _trackFlowLoss;
        private readonly bool _published;
        private readonly List<Tensor<T>> _flowLosses = new();
        private Tensor<T>? _zeros;

        public PatchAlignment(IEngine engine, SpyNetLayer<T>? flow, Tensor<T>[] frames, WindowGeometry geometry,
            int minimumFlowSize, int channels, bool trackFlowLoss, bool published)
        {
            _trackFlowLoss = trackFlowLoss;
            _published = published;
            _constructionEngine = engine;
            _flow = flow;
            _frames = frames;
            _geometry = geometry;
            _minimumFlowSize = minimumFlowSize;
            _channels = channels;
        }

        /// <summary>
        /// The mean photometric error over every flow this alignment estimated on the tape, or null when SPyNet
        /// is not training or no pair was aligned.
        /// </summary>
        public Tensor<T>? FlowLoss()
        {
            if (!_trackFlowLoss || _flowLosses.Count == 0) return null;
            var total = _flowLosses[0];
            for (int i = 1; i < _flowLosses.Count; i++) total = _engine.TensorAdd(total, _flowLosses[i]);
            return _engine.TensorMultiplyScalar(total, MathHelper.GetNumericOperations<T>().FromDouble(1.0 / _flowLosses.Count));
        }

        /// <summary>
        /// The aligned window-ordered tokens of the frame <paramref name="order"/> steps behind
        /// <paramref name="t"/> in this branch's direction, or zeros when that frame is outside the clip.
        /// </summary>
        public Tensor<T> Neighbour(Tensor<T>?[] outputs, int t, int step, int order)
        {
            int source = t + order * step;
            var neighbour = source >= 0 && source < outputs.Length ? outputs[source] : null;
            if (neighbour is null)
            {
                return _zeros ??= new Tensor<T>(new[] { _geometry.Tokens, _channels });
            }

            // The hops' flows, in order: frame t to t+step, then on to t+2*step.
            var flows = new List<Tensor<T>>();
            for (int hop = 1; _flow is not null && hop <= order; hop++)
            {
                flows.Add(FlowTensor(t + (hop - 1) * step, t + hop * step));
            }

            // mia_vsr_arch.py composes dense flow before pooling. Earlier files
            // pooled and rounded each hop separately on the attention windows.
            if (_published && flows.Count == 2)
            {
                Tensor<T> Crop(Tensor<T> flow) => _engine.TensorNarrow(
                    _engine.TensorNarrow(flow, 2, 0, _geometry.Height), 3, 0, _geometry.Width);
                var first = Crop(flows[0]);
                flows[0] = _engine.TensorAdd(first, BasicVsrBlocks.FlowWarp(_engine, Crop(flows[1]),
                    first, GridSamplePadding.Zeros));
                flows.RemoveAt(1);
            }

            // Out-of-image nearest samples read an extra zero row. Concatenation
            // also removes that row from the gradient on both execution paths.
            var samples = _published ? _engine.TensorConcatenate(
                new[] { neighbour, new Tensor<T>(new[] { 1, _channels }) }, 0) : neighbour;

            if (!AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive)
            {
                var fields = new List<(double[] Dx, double[] Dy)>(flows.Count);
                for (int hop = 1; hop <= flows.Count; hop++)
                {
                    var key = _published ? (t, source) : (t + (hop - 1) * step, t + hop * step);
                    if (!_fields.TryGetValue(key, out var field))
                    {
                        field = ToField(flows[hop - 1]);
                        _fields[key] = field;
                    }

                    fields.Add(field);
                }

                return _engine.TensorIndexSelect(samples, ShiftedPartition(fields), 0);
            }

            // Compiled training: the window shifts depend on this step's flow, so they are computed when the
            // node replays rather than frozen at trace time. The gather's gradient scatters back to the
            // neighbour's rows; the shifts are discrete and pass no gradient to the flow.
            var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.Current
                ?? throw new InvalidOperationException("GraphMode reported active without a scope.");
            var state = new AlignmentReplayState();
            var inputs = new Tensor<T>[flows.Count + 1];
            inputs[0] = samples;
            for (int i = 0; i < flows.Count; i++) inputs[i + 1] = flows[i];
            return scope.RecordVariadic(
                AiDotNet.Tensors.Engines.Compilation.LazyNodeType.Custom,
                "MiaVsrPatchAlignment",
                inputs,
                neighbour._shape,
                (replayEngine, output) =>
                {
                    var fields = new List<(double[] Dx, double[] Dy)>(inputs.Length - 1);
                    for (int i = 1; i < inputs.Length; i++) fields.Add(ToField(inputs[i]));
                    var index = ShiftedPartition(fields);
                    state.Index = index;
                    using var noGrad = new NoGradScope<T>();
                    AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(
                        replayEngine, replayEngine.TensorIndexSelect(inputs[0], index, 0), output);
                },
                (gradOutput, gradInputs, _, savedState, gradEngine, gradAccumulator) =>
                {
                    var replayState = (AlignmentReplayState)savedState[0];
                    var index = replayState.Index
                        ?? throw new InvalidOperationException("MIA-VSR alignment backward ran before its forward.");
                    var source = gradInputs[0];
                    int columns = source.Shape[1];
                    var numOps = MathHelper.GetNumericOperations<T>();
                    // Each output row's gradient goes back to the neighbour row it was gathered from
                    var gradSource = gradEngine.TensorIndexAdd(new Tensor<T>(source._shape), 0, index, gradOutput);

                    AiDotNet.Tensors.Engines.Autodiff.DifferentiableOps.AccumulateGrad(
                        gradAccumulator, source, gradSource, gradEngine);
                },
                new object[] { state });
        }

        /// <summary>The gather indices the compiled alignment chose on its latest replay, for its backward.</summary>
        private sealed class AlignmentReplayState
        {
            public Tensor<int>? Index { get; set; }
        }

        /// <summary>Composes the hops' per-window whole-pixel moves into one shifted window partition.</summary>
        private Tensor<int> ShiftedPartition(IReadOnlyList<(double[] Dx, double[] Dy)> fields)
        {
            if (_published && fields.Count == 1) return PatchPartition(fields[0]);
            int windows = _geometry.Windows;
            var offsetY = new int[windows];
            var offsetX = new int[windows];
            foreach (var (dx, dy) in fields)
            {
                for (int w = 0; w < windows; w++)
                {
                    // Mean motion over the window region where the previous hops left it.
                    var (mx, my) = WindowMean(dx, dy, w, offsetY[w], offsetX[w]);
                    offsetX[w] += (int)Math.Round(mx);
                    offsetY[w] += (int)Math.Round(my);
                }
            }

            return _geometry.ShiftedPartition(offsetY, offsetX);
        }

        // flow_warp_avg_patch uses reflect padding on the flow, then zero padding
        // on the features. Its pooling size is independent of the attention window.
        private Tensor<int> PatchPartition((double[] Dx, double[] Dy) flow)
        {
            const int patch = 8;
            var g = _geometry;
            var rows = new int[g.Tokens];
            static int Reflect(int position, int size)
            {
                if (size <= 1) return 0;
                int period = 2 * (size - 1);
                int folded = position % period;
                return folded < size ? folded : period - folded;
            }

            for (int b = 0; b < g.Batch; b++)
                for (int top = 0; top < g.Height; top += patch)
                    for (int left = 0; left < g.Width; left += patch)
                    {
                        double dx = 0, dy = 0;
                        for (int y = top; y < top + patch; y++)
                            for (int x = left; x < left + patch; x++)
                            {
                                int i = (b * g.Height + Reflect(y, g.Height)) * g.Width + Reflect(x, g.Width);
                                dx += flow.Dx[i];
                                dy += flow.Dy[i];
                            }
                        dx /= patch * patch;
                        dy /= patch * patch;
                        for (int y = top; y < Math.Min(g.Height, top + patch); y++)
                            for (int x = left; x < Math.Min(g.Width, left + patch); x++)
                            {
                                int row = (b * g.Height + y) * g.Width + x;
                                int windowRow = g.WindowOfRow[row] * g.Window * g.Window + g.PositionOfRow[row];
                                int sx = (int)Math.Round(x + dx), sy = (int)Math.Round(y + dy);
                                rows[windowRow] = (uint)sx < (uint)g.Width && (uint)sy < (uint)g.Height
                                    ? (b * g.Height + sy) * g.Width + sx : g.Tokens;
                            }
                    }
            return new Tensor<int>(rows, new[] { rows.Length });
        }

        private (double Dx, double Dy) WindowMean(double[] dx, double[] dy, int windowIndex, int shiftY, int shiftX)
        {
            var g = _geometry;
            int b = windowIndex / g.WindowsPerImage, local = windowIndex % g.WindowsPerImage;
            int top = local / g.WindowsAcross * g.Window + shiftY, left = local % g.WindowsAcross * g.Window + shiftX;
            double sumX = 0, sumY = 0;
            int count = 0;
            for (int i = 0; i < g.Window; i++)
            {
                int y = top + i;
                if (y < 0 || y >= g.Height) continue;
                for (int j = 0; j < g.Window; j++)
                {
                    int x = left + j;
                    if (x < 0 || x >= g.Width) continue;
                    int at = (b * g.Height + y) * g.Width + x;
                    sumX += dx[at];
                    sumY += dy[at];
                    count++;
                }
            }

            return count == 0 ? (0, 0) : (sumX / count, sumY / count);
        }

        /// <summary>SPyNet flow from frame <paramref name="from"/> to <paramref name="to"/>, estimated once per pair.</summary>
        private Tensor<T> FlowTensor(int from, int to)
        {
            if (_flows.TryGetValue((from, to), out var cached)) return cached;

            var g = _geometry;
            int flowH = Math.Max(g.Height, _minimumFlowSize), flowW = Math.Max(g.Width, _minimumFlowSize);
            var numOps = MathHelper.GetNumericOperations<T>();
            var estimator = _flow ?? throw new InvalidOperationException("No flow estimator is configured.");
            // Flow(from, to) gives, for each pixel of `from`, its displacement into `to`.
            var fromFrame = Fit(_frames[from], flowH, flowW, numOps.Zero);
            var toFrame = Fit(_frames[to], flowH, flowW, numOps.Zero);
            Tensor<T> flow;
            if (_trackFlowLoss)
            {
                // Warping `to` back by the flow should reproduce `from`; the L1 error is the self-supervised
                // photometric loss that trains SPyNet (as BasicVSR and PSRT fine-tune theirs).
                flow = estimator.EstimateFlowOfUnitFrames(fromFrame, toFrame);
                var error = _engine.TensorAbs(_engine.TensorSubtract(estimator.WarpByFlow(toFrame, flow), fromFrame));
                _flowLosses.Add(_engine.ReduceMean(error, new[] { 0, 1, 2, 3 }, false));
            }
            else
            {
                using (new NoGradScope<T>())
                {
                    flow = estimator.EstimateFlowOfUnitFrames(fromFrame, toFrame);
                }
            }

            _flows[(from, to)] = flow;
            return flow;
        }

        /// <summary>The per-token motion of a realized flow, with non-finite values treated as no motion.</summary>
        private (double[] Dx, double[] Dy) ToField(Tensor<T> flow)
        {
            var g = _geometry;
            // The [B, 2, H, W] corner of the flow, non-finite components replaced by zero
            var region = _engine.TensorNarrow(_engine.TensorNarrow(_engine.TensorNarrow(
                _engine.TensorNarrow(flow, 0, 0, g.Batch), 1, 0, 2), 2, 0, g.Height), 3, 0, g.Width);
            var finite = _engine.TensorWhere(AiDotNet.Helpers.TensorFiniteness.FiniteMask(_engine, region), region, _engine.TensorZerosLike(region));
            var dx = TensorCopyHelper.CastLogical<T, double>(_engine.TensorNarrow(finite, 1, 0, 1)).ToArray();
            var dy = TensorCopyHelper.CastLogical<T, double>(_engine.TensorNarrow(finite, 1, 1, 1)).ToArray();
            return (dx, dy);
        }

        private Tensor<T> Fit(Tensor<T> frame, int height, int width, T zero)
        {
            int padH = height - frame.Shape[2], padW = width - frame.Shape[3];
            return padH == 0 && padW == 0 ? frame : _engine.Pad(frame, 0, padH, 0, padW, zero);
        }
    }

    /// <summary>
    /// Starts a new optimizer step: every training forward until the next call samples the same masks. The
    /// owning model calls this once per step, on both the eager and the compiled path, so the replayed noise
    /// nodes read the same step the eager forward would.
    /// </summary>
    public void BeginTrainingStep() => _noiseClock.Step++;
    /// <summary>The training-step counter that seeds every mask's noise.</summary>
    private sealed class NoiseClock
    {
        public long Step { get; set; }
    }

    /// <summary>One training forward's noise: the seed, the step clock, and the next mask position.</summary>
    private sealed class NoiseSource
    {
        private int _nextOrdinal;

        public NoiseSource(int seed, NoiseClock clock, bool compiled)
        {
            Seed = seed;
            Clock = clock;
            Compiled = compiled;
        }

        public int Seed { get; }
        public NoiseClock Clock { get; }
        /// <summary>True while a compiled graph is being traced: the noise is then drawn when the node replays.</summary>
        public bool Compiled { get; }

        public int NextOrdinal() => _nextOrdinal++;

        /// <summary>A generator for mask <paramref name="ordinal"/> at the clock's current step.</summary>
        public Random For(int ordinal) => AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(Mix(Seed, Clock.Step, ordinal));

        private static int Mix(int seed, long step, int ordinal)
        {
            // SplitMix64 finalizer over the three coordinates.
            unchecked
            {
                ulong z = ((ulong)(uint)seed * 0x9E3779B97F4A7C15UL)
                    ^ ((ulong)step * 0xBF58476D1CE4E5B9UL)
                    ^ ((ulong)(uint)ordinal * 0x94D049BB133111EBUL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
                z ^= z >> 31;
                return (int)(z & 0x7FFFFFFFUL);
            }
        }
    }

    /// <summary>Per-forward training state: the Gumbel noise source and every soft mask's mean.</summary>
    private sealed class ForwardContext
    {
        private readonly List<Tensor<T>> _maskMeans = new();

        public ForwardContext(bool training, NoiseSource? noise, double temperature, bool denseInference)
        {
            Training = training;
            DenseInference = denseInference;
            Noise = noise;
            Temperature = temperature;
        }

        public bool Training { get; }
        public bool DenseInference { get; }
        /// <summary>The training forward's noise; null at inference.</summary>
        public NoiseSource? Noise { get; }
        public double Temperature { get; }

        public void AddMaskMean(Tensor<T> mean) => _maskMeans.Add(mean);

        /// <summary>L_mask: the mean over blocks and frames of each soft mask's mean, or null.</summary>
        public Tensor<T>? MaskLoss(IEngine engine)
        {
            if (!Training || _maskMeans.Count == 0) return null;
            var total = _maskMeans[0];
            for (int i = 1; i < _maskMeans.Count; i++) total = engine.TensorAdd(total, _maskMeans[i]);
            return engine.TensorMultiplyScalar(total, MathHelper.GetNumericOperations<T>().FromDouble(1.0 / _maskMeans.Count));
        }
    }

    /// <summary>One block's previous-frame tensors within the current branch.</summary>
    private sealed class BlockState
    {
        public Tensor<T>? Input { get; set; }
        public Tensor<T>? AfterAttention { get; set; }
        public Tensor<T>? Output { get; set; }
    }

    /// <summary>The inter-and-intra-frame attention block with adaptive masked processing.</summary>
    private sealed class AttentionBlock
    {
        private readonly int _channels;
        private readonly int _heads;
        private readonly int _headDim;
        private readonly int _window;
        private readonly LayerNormalizationLayer<T> _norm;
        private readonly DenseLayer<T> _query;
        private readonly DenseLayer<T> _key;
        private readonly DenseLayer<T> _value;
        private readonly EmbeddingLayer<T> _bias;
        private readonly DenseLayer<T> _projection;
        private readonly LayerNormalizationLayer<T> _maskNorm;
        private readonly DenseLayer<T> _maskScore;
        private readonly LayerNormalizationLayer<T> _ffnNorm;
        private readonly DenseLayer<T> _ffnUp;
        private readonly DenseLayer<T> _ffnDown;

        public AttentionBlock(int channels, int heads, int window,
            LayerNormalizationLayer<T> norm, DenseLayer<T> query, DenseLayer<T> key, DenseLayer<T> value,
            EmbeddingLayer<T> bias, DenseLayer<T> projection, LayerNormalizationLayer<T> maskNorm,
            DenseLayer<T> maskScore, LayerNormalizationLayer<T> ffnNorm, DenseLayer<T> ffnUp, DenseLayer<T> ffnDown)
        {
            _channels = channels;
            _heads = heads;
            _headDim = channels / heads;
            _window = window;
            _norm = norm;
            _query = query;
            _key = key;
            _value = value;
            _bias = bias;
            _projection = projection;
            _maskNorm = maskNorm;
            _maskScore = maskScore;
            _ffnNorm = ffnNorm;
            _ffnUp = ffnUp;
            _ffnDown = ffnDown;
        }

        /// <summary>
        /// Runs the block on one frame: inter-and-intra-frame attention and the FFN, each followed by the keep-mask
        /// blend with this block's previous-frame result once a previous frame exists.
        /// </summary>
        /// <param name="engine">The engine.</param>
        /// <param name="x">The block input, row-major tokens <c>[B·H·W, C]</c>.</param>
        /// <param name="first">First window-ordered context, the earlier of two available neighbours.</param>
        /// <param name="second">Second window-ordered context, the immediately preceding neighbour.</param>
        /// <param name="relativeIndex">The relative-position index of every (query, key) pair in a window.</param>
        /// <param name="g">The window geometry.</param>
        /// <param name="state">This block's previous-frame tensors in the current branch.</param>
        /// <param name="context">Training mode, the noise source and the mask-loss accumulator.</param>
        public Tensor<T> Forward(IEngine engine, Tensor<T> x, Tensor<T> first, Tensor<T> second,
            Tensor<T> relativeIndex, WindowGeometry g, BlockState state, ForwardContext context)
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            int w2 = _window * _window, windows = g.Windows;

            var normed = _norm.Forward(x);
            var normedWindows = engine.TensorIndexSelect(normed, g.Partition, 0);

            // Keys and values over both neighbours and the current window share projections.
            var keySource = engine.TensorConcatenate(new[]
            {
                engine.Reshape(_norm.Forward(first), new[] { windows, w2, _channels }),
                engine.Reshape(_norm.Forward(second), new[] { windows, w2, _channels }),
                engine.Reshape(normedWindows, new[] { windows, w2, _channels })
            }, axis: 1);
            var keySourceRows = engine.Reshape(keySource, new[] { windows * 3 * w2, _channels });
            var keys = SplitHeads(engine, _key.Forward(keySourceRows), windows, 3 * w2);
            var values = SplitHeads(engine, _value.Forward(keySourceRows), windows, 3 * w2);

            // Relative position bias [heads, W², 3W²]: the same spatial offsets for each key frame.
            var table = engine.Reshape(_bias.Forward(relativeIndex), new[] { w2, w2, _heads });
            var spatialBias = engine.TensorPermute(table, new[] { 2, 0, 1 });
            var bias = engine.TensorConcatenate(new[] { spatialBias, spatialBias, spatialBias }, axis: 2);

            // The keep-mask exists from the second frame of the branch on.
            Tensor<T>? keep = null;
            var previousInput = state.Input;
            if (previousInput is not null)
            {
                var change = engine.TensorAbs(engine.TensorSubtract(_maskNorm.Forward(x), _maskNorm.Forward(previousInput)));
                var score = _maskScore.Forward(change);
                keep = context.Training ? SampleTrainingMask(engine, score, context) : engine.TensorGreaterThan(score, numOps.Zero);
            }

            var previousAttention = state.AfterAttention;
            var previousOutput = state.Output;
            Tensor<T> afterAttention, output;
            if (keep is not null && !context.Training && !context.DenseInference && previousAttention is not null && previousOutput is not null)
            {
                (afterAttention, output) = SparseInference(engine, x, normed, keys, values, bias, keep, g,
                    previousAttention, previousOutput);
            }
            else
            {
                afterAttention = engine.TensorAdd(x, DenseAttention(engine, normedWindows, keys, values, bias, g));
                if (keep is not null && previousAttention is not null) afterAttention = Blend(engine, afterAttention, previousAttention, keep);
                output = engine.TensorAdd(afterAttention, FeedForward(afterAttention));
                if (keep is not null && previousOutput is not null) output = Blend(engine, output, previousOutput, keep);
            }

            state.Input = x;
            state.AfterAttention = afterAttention;
            state.Output = output;
            return output;
        }

        private Tensor<T> FeedForward(Tensor<T> x) => _ffnDown.Forward(_ffnUp.Forward(_ffnNorm.Forward(x)));

        private static Tensor<T> SampleTrainingMask(IEngine engine, Tensor<T> score, ForwardContext context)
        {
            // Two-way Gumbel-softmax: g1 − g2 is logistic, so the soft keep value is σ((s + L)/τ).
            var numOps = MathHelper.GetNumericOperations<T>();
            var soft = engine.Sigmoid(engine.TensorMultiplyScalar(AddLogisticNoise(engine, score, context.Noise ?? throw new InvalidOperationException("Training masks need a noise source.")), numOps.FromDouble(1.0 / context.Temperature)));
            context.AddMaskMean(engine.Reshape(engine.ReduceMean(soft, new[] { 0, 1 }, keepDims: false), new[] { 1 }));

            // Straight-through: the forward uses the binary mask, the backward the soft one.
            var hard = engine.TensorGreaterThan(engine.StopGradient(soft), numOps.FromDouble(0.5));
            return engine.TensorAdd(hard, engine.TensorSubtract(soft, engine.StopGradient(soft)));
        }

        /// <summary>
        /// score + L with logistic noise L for this mask's position at the current training step. Under
        /// compiled training the noise is drawn when the node replays, reading the step the model began, so every
        /// step samples new masks exactly as the eager tape does; the noise does not depend on the score, so
        /// the gradient passes straight through.
        /// </summary>
        private static Tensor<T> AddLogisticNoise(IEngine engine, Tensor<T> score, NoiseSource noise)
        {
            int ordinal = noise.NextOrdinal();
            if (!noise.Compiled)
            {
                return engine.TensorAdd(score, LogisticNoise(score._shape, noise.For(ordinal)));
            }

            var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.Current
                ?? throw new InvalidOperationException("A compiled noise clock was recorded outside GraphMode.");
            var captured = score;
            return scope.RecordUnary(
                AiDotNet.Tensors.Engines.Compilation.LazyNodeType.Custom,
                "MiaVsrLogisticNoise",
                score,
                score._shape,
                (replayEngine, output) =>
                {
                    using var noGrad = new NoGradScope<T>();
                    var perturbed = replayEngine.TensorAdd(captured, LogisticNoise(captured._shape, noise.For(ordinal)));
                    AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(replayEngine, perturbed, output);
                },
                (gradOutput, inputs, _, _, gradEngine, gradAccumulator) =>
                    AiDotNet.Tensors.Engines.Autodiff.DifferentiableOps.AccumulateGrad(
                        gradAccumulator, inputs[0], gradOutput, gradEngine));
        }

        private static Tensor<T> LogisticNoise(int[] shape, Random random)
        {
            int length = 1;
            foreach (int extent in shape) length *= extent;

            // One uniform draw per element, in element order
            var draws = new double[length];
            for (int i = 0; i < length; i++)
            {
                draws[i] = random.NextDouble();
            }

            // logit(u) with u kept inside (1e-10, 1 - 1e-10), computed in double and cast once finished: in a float
            // the upper bound rounds to 1, a draw above 1 - 6e-8 leaves a zero complement, and the noise is infinite.
            var engine = AiDotNetEngine.Current;
            var u = engine.TensorClamp(new Tensor<double>(draws, shape), 1e-10, 1 - 1e-10);
            var complement = engine.TensorSubtract(engine.TensorOnesLike(u), u);
            return TensorCopyHelper.CastLogical<double, T>(engine.TensorSubtract(engine.TensorLog(u), engine.TensorLog(complement)));
        }

        private static Tensor<T> Blend(IEngine engine, Tensor<T> fresh, Tensor<T> previous, Tensor<T> keep)
        {
            // keep ⊙ fresh + (1 − keep) ⊙ previous.
            var gate = engine.TensorBroadcastTo(keep, fresh._shape);
            return engine.TensorAdd(previous, engine.TensorMultiply(gate, engine.TensorSubtract(fresh, previous)));
        }

        private Tensor<T> SplitHeads(IEngine engine, Tensor<T> rows, int groups, int tokens)
        {
            var split = engine.Reshape(rows, new[] { groups, tokens, _heads, _headDim });
            return engine.Reshape(engine.TensorPermute(split, new[] { 0, 2, 1, 3 }), new[] { groups * _heads, tokens, _headDim });
        }

        private Tensor<T> DenseAttention(IEngine engine, Tensor<T> normedWindows, Tensor<T> keys, Tensor<T> values,
            Tensor<T> bias, WindowGeometry g)
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            int w2 = _window * _window, windows = g.Windows;
            var queries = SplitHeads(engine, _query.Forward(normedWindows), windows, w2);
            var scores = engine.TensorMultiplyScalar(
                engine.BatchMatMul(queries, engine.TensorPermute(keys, new[] { 0, 2, 1 })),
                numOps.FromDouble(1.0 / Math.Sqrt(_headDim)));
            scores = engine.Reshape(scores, new[] { windows, _heads, w2, 3 * w2 });
            scores = engine.TensorAdd(scores, engine.TensorBroadcastTo(
                engine.Reshape(bias, new[] { 1, _heads, w2, 3 * w2 }), new[] { windows, _heads, w2, 3 * w2 }));
            var probabilities = engine.Reshape(engine.TensorSoftmax(scores, axis: 3), new[] { windows * _heads, w2, 3 * w2 });

            var attended = engine.Reshape(engine.BatchMatMul(probabilities, values), new[] { windows, _heads, w2, _headDim });
            var rows = engine.Reshape(engine.TensorPermute(attended, new[] { 0, 2, 1, 3 }), new[] { windows * w2, _channels });
            return engine.TensorIndexSelect(_projection.Forward(rows), g.Merge, 0);
        }

        private (Tensor<T> AfterAttention, Tensor<T> Output) SparseInference(IEngine engine, Tensor<T> x, Tensor<T> normed,
            Tensor<T> keys, Tensor<T> values, Tensor<T> bias, Tensor<T> keep, WindowGeometry g,
            Tensor<T> previousAttention, Tensor<T> previousOutput)
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            var keepRows = engine.TensorNarrow(engine.Reshape(keep, new[] { keep.Length }), 0, 0, g.Tokens);
            var keptCoordinates = engine.TensorNonzero(engine.TensorGreaterThan(keepRows, numOps.FromDouble(0.5)));
            var kept = keptCoordinates.ToArray();

            if (kept.Length == 0) return (previousAttention, previousOutput);

            int count = kept.Length, w2 = _window * _window;
            // The mask selects queries, not key/value windows. Materializing a copy of all
            // three frames' keys and values per kept token costs up to W² copies per window.
            // Batch windows with the same number of kept positions so the sparse GEMMs
            // below share each window exactly once, with no padding or discarded queries.
            var groups = kept.GroupBy(row => g.WindowOfRow[row]).GroupBy(window => window.Count()).ToArray();
            var orderedRows = groups.SelectMany(group => group).SelectMany(window => window).ToArray();
            var keptRows = new Tensor<int>(orderedRows, new[] { count });
            var positions = new int[count];
            var map = new int[g.Tokens];
            for (int row = 0; row < g.Tokens; row++) map[row] = row;
            for (int i = 0; i < count; i++)
            {
                positions[i] = g.PositionOfRow[orderedRows[i]];
                map[orderedRows[i]] = g.Tokens + i;
            }

            var queryRows = _query.Forward(engine.TensorIndexSelect(normed, keptRows, 0));
            var biasByPosition = engine.Reshape(engine.TensorPermute(bias, new[] { 1, 0, 2 }), new[] { w2, _heads * 3 * w2 });
            var biasRows = engine.TensorIndexSelect(biasByPosition, new Tensor<int>(positions, new[] { count }), 0);
            var byGroup = new List<Tensor<T>>(groups.Length);
            int offset = 0;
            foreach (var group in groups)
            {
                var indices = group.Select(window => window.Key).ToArray();
                int windows = indices.Length, perWindow = group.Key, rows = windows * perWindow;
                var windowIndex = new Tensor<int>(indices, new[] { windows });
                Tensor<T> Gather(Tensor<T> source) => engine.Reshape(engine.TensorIndexSelect(
                    engine.Reshape(source, new[] { g.Windows, _heads * 3 * w2 * _headDim }), windowIndex, 0),
                    new[] { windows * _heads, 3 * w2, _headDim });
                var queries = SplitHeads(engine, engine.TensorNarrow(queryRows, 0, offset, rows), windows, perWindow);
                var scores = engine.TensorMultiplyScalar(
                    engine.BatchMatMul(queries, engine.TensorPermute(Gather(keys), new[] { 0, 2, 1 })),
                    numOps.FromDouble(1.0 / Math.Sqrt(_headDim)));
                var biasSlice = engine.Reshape(engine.TensorNarrow(biasRows, 0, offset, rows),
                    new[] { windows, perWindow, _heads, 3 * w2 });
                var groupedBias = engine.Reshape(engine.TensorPermute(biasSlice, new[] { 0, 2, 1, 3 }),
                    new[] { windows * _heads, perWindow, 3 * w2 });
                var probabilities = engine.TensorSoftmax(engine.TensorAdd(scores, groupedBias), axis: 2);
                var mixed = engine.Reshape(engine.BatchMatMul(probabilities, Gather(values)),
                    new[] { windows, _heads, perWindow, _headDim });
                byGroup.Add(engine.Reshape(engine.TensorPermute(mixed, new[] { 0, 2, 1, 3 }), new[] { rows, _channels }));
                offset += rows;
            }

            var attended = byGroup.Count == 1 ? byGroup[0] : engine.TensorConcatenate(byGroup.ToArray(), axis: 0);

            var keptAttention = engine.TensorAdd(engine.TensorIndexSelect(x, keptRows, 0), _projection.Forward(attended));
            var keptOutput = engine.TensorAdd(keptAttention, FeedForward(keptAttention));

            var mapTensor = new Tensor<int>(map, new[] { g.Tokens });
            var afterAttention = engine.TensorIndexSelect(engine.TensorConcatenate(new[] { previousAttention, keptAttention }, axis: 0), mapTensor, 0);
            var output = engine.TensorIndexSelect(engine.TensorConcatenate(new[] { previousOutput, keptOutput }, axis: 0), mapTensor, 0);
            return (afterAttention, output);
        }
    }
}

using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.Motion;

/// <summary>
/// Recurrent All-pairs Field Transforms (RAFT) for optical flow estimation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> RAFT is a state-of-the-art optical flow estimation model that predicts
/// the motion between two consecutive video frames. Optical flow represents how pixels move
/// from one frame to the next, useful for:
/// - Motion analysis and tracking
/// - Video stabilization
/// - Action recognition
/// - Video compression
/// - Self-driving car perception
///
/// RAFT iteratively refines its flow estimate using a recurrent update mechanism,
/// making it very accurate while remaining efficient.
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Feature extraction using CNN encoder
/// - 4D correlation volumes for all-pairs matching
/// - GRU-based iterative update operator
/// - Multi-scale feature pyramids
/// </para>
/// <para>
/// <b>Reference:</b> Teed and Deng, "RAFT: Recurrent All-Pairs Field Transforms for Optical Flow"
/// ECCV 2020.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a RAFT model for recurrent optical flow estimation
/// var raft = new RAFT&lt;double&gt;();
///
/// // Or configure with custom architecture
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3, outputSize: 2);
/// var model = new RAFT&lt;double&gt;(architecture, options: new RAFTOptions { NumFeatures = 128, NumIterations = 12 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("RAFT: Recurrent All-Pairs Field Transforms for Optical Flow",
    "https://arxiv.org/abs/2003.12039",
    Year = 2020,
    Authors = "Zachary Teed, Jia Deng")]
public partial class RAFT<T> : OpticalFlowBase<T>
{
    private readonly RAFTOptions _options;

    #region Fields

    private readonly int _height;
    private readonly int _width;
    private readonly int _channels;
    private readonly int _numFeatures;
    private readonly int _correlationLevels;
    private readonly int _correlationRadius;


    // Feature encoder
    private readonly List<ConvolutionalLayer<T>> _featureEncoder;

    // Context encoder
    private readonly List<ConvolutionalLayer<T>> _contextEncoder;

    // Correlation lookup
    private ConvolutionalLayer<T>? _correlationConv;

    // GRU update block
    private ConvolutionalLayer<T>? _gruConvZ;
    private ConvolutionalLayer<T>? _gruConvR;
    private ConvolutionalLayer<T>? _gruConvH;

    // Flow update heads
    private ConvolutionalLayer<T>? _flowHead;
    private ConvolutionalLayer<T>? _deltaFlowHead;

    // Upsampling
    private ConvolutionalLayer<T>? _upsampleConv;

    private const int DefaultNumFeatures = 256;
    private const int DefaultCorrelationLevels = 4;
    private const int DefaultCorrelationRadius = 4;
    private const int DefaultNumIterations = 12;

    #endregion

    #region Properties

    /// <summary>
    /// Gets whether training is supported.
    /// </summary>
    public override bool SupportsTraining => true;

    /// <summary>
    /// Gets the input height for frames.
    /// </summary>
    internal int InputHeight => _height;

    /// <summary>
    /// Gets the input width for frames.
    /// </summary>
    internal int InputWidth => _width;

    /// <summary>
    /// Gets the number of input channels.
    /// </summary>
    internal int InputChannels => _channels;

    /// <summary>
    /// Gets the number of refinement iterations.
    /// </summary>


    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public RAFT()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputHeight: 256, inputWidth: 256, inputDepth: 3,
            outputSize: 2))
    {
    }

    /// <summary>
    /// Initializes a new instance of the RAFT class.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="numFeatures">The number of features in intermediate layers.</param>
    /// <param name="correlationLevels">The number of levels in the correlation pyramid.</param>
    /// <param name="correlationRadius">The search radius for correlation lookup.</param>
    /// <param name="numIterations">The number of GRU refinement iterations.</param>
    public RAFT(
        NeuralNetworkArchitecture<T> architecture,
        RAFTOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture: architecture, new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new RAFTOptions();
        _options.Validate();
        Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 480;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 640;
        _channels = architecture.InputDepth > 0 ? architecture.InputDepth : 3;
        _numFeatures = _options.NumFeatures;
        _correlationLevels = _options.CorrelationLevels;
        _correlationRadius = _options.CorrelationRadius;
        NumIterations = _options.NumIterations;

        _featureEncoder = [];
        _contextEncoder = [];

        // DEFAULT training optimizer (overridable — pass your own `optimizer`, or configure one via the
        // builder). RAFT's correlation-pyramid + GRU-refinement gradients overshoot at the framework
        // default 1e-3 Adam and drive the weights to NaN within a few steps (post-train outputs went NaN);
        // 1e-4 is the standard small optical-flow fine-tune LR and keeps training finite. Gradient clipping
        // is already on (OpticalFlowBase maxGradNorm = 1.0) but is a near-no-op under Adam, so the LR is the
        // effective lever.
        SetBaseTrainOptimizer(optimizer ?? new AiDotNet.Optimizers.AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = 1e-4 }));

        InitializeNativeLayers();
    }

    #endregion

    #region Public Methods

    /// <summary>
    /// Estimates optical flow between two frames.
    /// </summary>
    /// <param name="frame1">The first frame tensor [C, H, W] or [B, C, H, W].</param>
    /// <param name="frame2">The second frame tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>The optical flow tensor [2, H, W] or [B, 2, H, W].</returns>
    public override Tensor<T> EstimateFlow(Tensor<T> frame1, Tensor<T> frame2)
    {
        bool hasBatch = frame1.Rank == 4;
        if (!hasBatch)
        {
            frame1 = AddBatchDimension(frame1);
            frame2 = AddBatchDimension(frame2);
        }

        // Run the iterative refinement graph DIRECTLY rather than going through Predict.
        //
        // Predict is the inference entry point: when the inference arena is enabled it copies its
        // output out of the arena (DetachFromArena), which severs the autodiff tape at the boundary.
        // Routing through it meant EstimateFlow produced a correct flow field that carried no gradient,
        // so any loss differentiating flow with respect to the frames (a flow-consistency term) trained
        // nothing while still reporting a plausible loss value.
        //
        // It was also wasteful: Predict's PredictCore immediately slices the pair back apart, so the
        // concatenate-then-slice round trip did no work. ForwardIterative is the same graph both
        // PredictCore and ForwardForTraining use, so inference results are unchanged.
        var flowIterations = ForwardIterative(frame1, frame2);
        var result = flowIterations[^1];

        if (!hasBatch)
        {
            result = RemoveBatchDimension(result);
        }

        return result;
    }

    /// <summary>
    /// Estimates optical flow with intermediate flow predictions.
    /// </summary>
    /// <param name="frame1">The first frame tensor.</param>
    /// <param name="frame2">The second frame tensor.</param>
    /// <returns>List of flow predictions at each iteration.</returns>
    public List<Tensor<T>> EstimateFlowIterative(Tensor<T> frame1, Tensor<T> frame2)
    {
        bool hasBatch = frame1.Rank == 4;
        if (!hasBatch)
        {
            frame1 = AddBatchDimension(frame1);
            frame2 = AddBatchDimension(frame2);
        }

        var flowIterations = ForwardIterative(frame1, frame2);

        if (!hasBatch)
        {
            for (int i = 0; i < flowIterations.Count; i++)
            {
                flowIterations[i] = RemoveBatchDimension(flowIterations[i]);
            }
        }

        return flowIterations;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Takes a stacked frame pair <c>[batch, 2*channels, height, width]</c> or, unbatched,
    /// <c>[2*channels, height, width]</c> - the two forms the inherited <see cref="OpticalFlowBase{T}"/>
    /// input layout declares. The unbatched pair is promoted to a batch of one and the unit batch axis is
    /// removed from the flow, so it returns <c>[2, height, width]</c>. It used to index <c>Shape[3]</c> of
    /// whatever it was given, so an unbatched pair threw IndexOutOfRange.
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        if (input.Rank == 3)
        {
            var flow = PredictCore(PromoteToBatchedTensor(input));
            return flow.Rank == 4 && flow.Shape[0] == 1
                ? Engine.Reshape(flow, [flow.Shape[1], flow.Shape[2], flow.Shape[3]])
                : flow;
        }

        if (input.Rank != 4)
            throw new ArgumentException(
                "RAFT expects a stacked frame pair [2*channels, height, width] or [batch, 2*channels, height, width], "
                + $"got rank {input.Rank}.", nameof(input));

        // Both frames are sliced from fixed offsets, so any other channel count either overruns the slice or
        // silently drops the extra channels. The rank-3 path promotes and recurses here, so it is covered too.
        if (input.Shape[1] != 2 * _channels)
            throw new ArgumentException(
                $"RAFT expects {2 * _channels} stacked channels (two {_channels}-channel frames), got {input.Shape[1]}.",
                nameof(input));

        var frame1 = SliceChannels(input, 0, _channels);
        var frame2 = SliceChannels(input, _channels, _channels * 2);
        var flowIterations = ForwardIterative(frame1, frame2);
        return flowIterations[^1];
    }

    /// <inheritdoc/>
    /// <remarks>
    /// RAFT's computation graph is the iterative correlation/GRU update in
    /// <see cref="ForwardIterative"/>, NOT a sequential pass over the flat
    /// <c>Layers</c> list. The base <see cref="NeuralNetworkBase{T}.ForwardForTraining"/>
    /// runs the layers sequentially, which feeds the 2-frame channel-concat
    /// into the single-frame feature encoder ("Expected input depth 3, got 6").
    /// Route the training forward through the same graph Predict uses so the
    /// tape records the real operations.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        var frame1 = SliceChannels(input, 0, _channels);
        var frame2 = SliceChannels(input, _channels, _channels * 2);
        var flowIterations = ForwardIterative(frame1, frame2);
        return flowIterations[^1];
    }

    #endregion

    #region Private Methods

    /// <summary>
    /// Throws if the layer fields have not been initialized via <see cref="InitializeNativeLayers"/>.
    /// </summary>
    private void ThrowIfNotInitialized()
    {
        if (_correlationConv is null || _gruConvZ is null || _gruConvR is null ||
            _gruConvH is null || _flowHead is null || _deltaFlowHead is null ||
            _upsampleConv is null)
        {
            throw new InvalidOperationException(
                $"{nameof(RAFT<T>)} has not been initialized. Ensure the constructor completed successfully.");
        }
    }

    private void InitializeNativeLayers()
    {
        // Check for user-provided custom layers
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            var layers = LayerHelper<T>.CreateRAFTLayers(
                channels: _channels, height: _height, width: _width,
                numFeatures: _numFeatures, correlationLevels: _correlationLevels,
                correlationRadius: _correlationRadius).ToList();
            Layers.AddRange(layers);
        }

        // Distribute layers to sub-lists for forward pass
        int idx = 0;
        // Feature encoder (5 layers)
        for (int i = 0; i < 5; i++)
            _featureEncoder.Add((ConvolutionalLayer<T>)Layers[idx++]);
        // Context encoder (5 layers)
        for (int i = 0; i < 5; i++)
            _contextEncoder.Add((ConvolutionalLayer<T>)Layers[idx++]);
        // Correlation conv
        _correlationConv = (ConvolutionalLayer<T>)Layers[idx++];
        // GRU update block
        _gruConvZ = (ConvolutionalLayer<T>)Layers[idx++];
        _gruConvR = (ConvolutionalLayer<T>)Layers[idx++];
        _gruConvH = (ConvolutionalLayer<T>)Layers[idx++];
        // Flow heads
        _flowHead = (ConvolutionalLayer<T>)Layers[idx++];
        _deltaFlowHead = (ConvolutionalLayer<T>)Layers[idx++];
        // Upsample conv
        _upsampleConv = (ConvolutionalLayer<T>)Layers[idx++];
    }

    private List<Tensor<T>> ForwardIterative(Tensor<T> frame1, Tensor<T> frame2)
    {
        ThrowIfNotInitialized();
        AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();

        var correlationConv = _correlationConv ?? throw new InvalidOperationException("Correlation conv not initialized.");
        var flowHead = _flowHead ?? throw new InvalidOperationException("Flow head not initialized.");
        var deltaFlowHead = _deltaFlowHead ?? throw new InvalidOperationException("Delta flow head not initialized.");

        int batchSize = frame1.Shape[0];

        var fmap1 = ExtractFeatures(frame1);
        var fmap2 = ExtractFeatures(frame2);
        var context = ExtractContext(frame1);

        // Derive the flow-field resolution from the ACTUAL feature-map spatial
        // dims rather than architecture._height/8. The feature encoder
        // downsamples whatever input it is given by 8×, so when the real input
        // size differs from the architecture's configured size (e.g. a 64×64
        // test frame against the parameterless ctor's 256×256 default), a
        // _height/8 flow grid (32×32) no longer matches the encoder output
        // (8×8) and the GRU-input ConcatenateChannels fails with
        // "Mismatch at axis 2". Sourcing the grid from fmap1 keeps flow,
        // correlation, and context spatially aligned at any input size.
        int featHeight = fmap1.Shape[2];
        int featWidth = fmap1.Shape[3];

        var flow = new Tensor<T>([batchSize, 2, featHeight, featWidth]);
        var hiddenState = context;

        var flowPredictions = new List<Tensor<T>>();

        // The all-pairs volume depends only on the features: build it once, index it every iteration.
        var correlationPyramid = BuildCorrelationPyramid(fmap1, fmap2);

        for (int iter = 0; iter < NumIterations; iter++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var correlation = LookupCorrelation(correlationPyramid, flow);
            var corrFeatures = correlationConv.Forward(correlation);

            var gruInput = ConcatenateChannels(
                ConcatenateChannels(context, corrFeatures),
                flow);

            hiddenState = GRUUpdate(hiddenState, gruInput);

            var flowFeatures = flowHead.Forward(hiddenState);
            var deltaFlow = deltaFlowHead.Forward(flowFeatures);

            flow = AddTensors(flow, deltaFlow);

            var fullResFlow = UpsampleFlow(flow, hiddenState, 8);
            flowPredictions.Add(fullResFlow);
        }

        return flowPredictions;
    }

    private Tensor<T> ExtractFeatures(Tensor<T> frame)
    {
        var features = frame;
        foreach (var encoder in _featureEncoder)
        {
            features = encoder.Forward(features);
        }
        return features;
    }

    private Tensor<T> ExtractContext(Tensor<T> frame)
    {
        var context = frame;
        foreach (var encoder in _contextEncoder)
        {
            context = encoder.Forward(context);
        }
        return context;
    }

    /// <summary>
    /// The correlation features at the current flow: the pyramid of <see cref="BuildCorrelationPyramid"/> looked up
    /// at <c>x + flow(x)</c> by <see cref="LookupCorrelation"/>, matching torchvision's <c>CorrBlock</c>.
    /// </summary>
    internal Tensor<T> ComputeCorrelation(Tensor<T> fmap1, Tensor<T> fmap2, Tensor<T> flow)
        => LookupCorrelation(BuildCorrelationPyramid(fmap1, fmap2), flow);

    /// <summary>
    /// Builds RAFT's all-pairs correlation pyramid (Teed &amp; Deng 2020, Sec. 3.2; torchvision
    /// <c>CorrBlock.build_pyramid</c>).
    /// </summary>
    /// <remarks>
    /// Level 0 is <c>corr(x, y) = &lt;fmap1(x), fmap2(y)&gt; / sqrt(C)</c> for every pixel pair, stored as one
    /// <c>[H2, W2]</c> map per <c>fmap1</c> pixel (<c>[B*H*W, 1, H2, W2]</c>). Level <c>l</c> average-pools the
    /// <c>fmap2</c> axes of level <c>l - 1</c> with a 2x2 window and stride 2. The volume depends only on the
    /// features, so it is built once per frame pair and only indexed during the iterative refinement. Every
    /// step (batched matmul, scale, pooling) is recorded, so gradients reach both feature encoders.
    /// </remarks>
    internal List<Tensor<T>> BuildCorrelationPyramid(Tensor<T> fmap1, Tensor<T> fmap2)
    {
        int batchSize = fmap1.Shape[0];
        int channels = fmap1.Shape[1];
        int height = fmap1.Shape[2];
        int width = fmap1.Shape[3];
        int height2 = fmap2.Shape[2];
        int width2 = fmap2.Shape[3];

        var left = Engine.TensorPermute(Engine.Reshape(fmap1, [batchSize, channels, height * width]), [0, 2, 1])
            .Contiguous();                                                            // [B, H*W, C]
        var right = Engine.Reshape(fmap2, [batchSize, channels, height2 * width2]);   // [B, C, H2*W2]
        var volume = Engine.TensorMultiplyScalar(Engine.BatchMatMul(left, right),
            NumOps.FromDouble(1.0 / Math.Sqrt(channels)));                            // [B, H*W, H2*W2]

        var level = Engine.Reshape(volume, [batchSize * height * width, 1, height2, width2]);
        var pyramid = new List<Tensor<T>>(_correlationLevels) { level };
        for (int l = 1; l < _correlationLevels; l++)
        {
            // avg_pool2d(corr, 2, stride=2). An axis already down to one cell cannot be halved again (the
            // reference would produce an empty level and fail); it keeps its single cell, which every lookup
            // reads, since a one-pixel axis maps every align_corners coordinate onto that pixel.
            int poolH = Math.Min(2, level.Shape[2]);
            int poolW = Math.Min(2, level.Shape[3]);
            level = poolH == 2 && poolW == 2
                ? Engine.AvgPool2D(level, 2, 2, 0)
                : Engine.AvgPool2D(level, [poolH, poolW], [poolH, poolW]);
            pyramid.Add(level);
        }

        return pyramid;
    }

    /// <summary>
    /// Indexes the correlation pyramid around each pixel's own flow target (torchvision
    /// <c>CorrBlock.index_pyramid</c>).
    /// </summary>
    /// <remarks>
    /// For pixel <c>x</c> and window offset <c>d</c> in <c>[-r, r]^2</c>, level <c>l</c> is sampled bilinearly at
    /// <c>(x + flow(x)) / 2^l + d</c> with <c>grid_sample(align_corners=True)</c> and zero padding. Output channel
    /// <c>level * (2r+1)^2 + i * (2r+1) + j</c> holds the offset <c>(dy, dx) = (i - r, j - r)</c>. The flow enters
    /// only through the sampling grid, so its gradient is the grid gradient of the bilinear lookup.
    /// </remarks>
    internal Tensor<T> LookupCorrelation(List<Tensor<T>> pyramid, Tensor<T> flow)
    {
        int batchSize = flow.Shape[0];
        int height = flow.Shape[2];
        int width = flow.Shape[3];
        int pixels = batchSize * height * width;
        int radius = _correlationRadius;
        int window = 2 * radius + 1;

        // x + flow(x) in pixels, one coordinate pair per (b, y, x): [B*H*W, 1, 1, 1] each.
        var (gridX, gridY) = Engine.TensorMeshgrid(
            Engine.TensorArange<T>(0, width, 1), Engine.TensorArange<T>(0, height, 1));
        var targetX = Engine.TensorAdd(Engine.Reshape(Engine.TensorNarrow(flow, 1, 0, 1), [batchSize, height, width]),
            Engine.TensorBroadcastTo(gridX, [batchSize, height, width]));
        var targetY = Engine.TensorAdd(Engine.Reshape(Engine.TensorNarrow(flow, 1, 1, 1), [batchSize, height, width]),
            Engine.TensorBroadcastTo(gridY, [batchSize, height, width]));
        targetX = Engine.Reshape(targetX, [pixels, 1, 1, 1]);
        targetY = Engine.Reshape(targetY, [pixels, 1, 1, 1]);

        var levels = new Tensor<T>[pyramid.Count];
        for (int l = 0; l < pyramid.Count; l++)
        {
            var volume = pyramid[l];
            int levelHeight = volume.Shape[2];
            int levelWidth = volume.Shape[3];
            double scale = 1.0 / (1 << l);
            // align_corners=True maps pixel p to 2p/(extent-1) - 1; a one-pixel axis maps everything to it.
            double unitX = levelWidth > 1 ? 2.0 / (levelWidth - 1) : 0.0;
            double unitY = levelHeight > 1 ? 2.0 / (levelHeight - 1) : 0.0;

            // Window offsets in normalized units: [1, window, window, 1], (i, j) -> dy = i - r, dx = j - r.
            var ox = new double[window * window];
            var oy = new double[window * window];
            for (int i = 0; i < window; i++)
            {
                for (int j = 0; j < window; j++)
                {
                    ox[i * window + j] = (j - radius) * unitX;
                    oy[i * window + j] = (i - radius) * unitY;
                }
            }
            var offsetX = new Tensor<double>(ox, [1, window, window, 1]).Cast<T>();
            var offsetY = new Tensor<double>(oy, [1, window, window, 1]).Cast<T>();

            var centerX = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(targetX, NumOps.FromDouble(scale * unitX)),
                NumOps.FromDouble(levelWidth > 1 ? -1.0 : 0.0));
            var centerY = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(targetY, NumOps.FromDouble(scale * unitY)),
                NumOps.FromDouble(levelHeight > 1 ? -1.0 : 0.0));
            var sampleX = Engine.TensorAdd(Engine.TensorBroadcastTo(centerX, [pixels, window, window, 1]),
                Engine.TensorBroadcastTo(offsetX, [pixels, window, window, 1]));
            var sampleY = Engine.TensorAdd(Engine.TensorBroadcastTo(centerY, [pixels, window, window, 1]),
                Engine.TensorBroadcastTo(offsetY, [pixels, window, window, 1]));
            var grid = Engine.TensorConcatenate([sampleX, sampleY], axis: 3);         // [B*H*W, win, win, 2]

            var sampled = Engine.GridSample(volume, grid, GridSampleMode.Bilinear, GridSamplePadding.Zeros, true);
            // [B*H*W, 1, win, win] -> [B, H, W, win*win] -> [B, win*win, H, W]
            levels[l] = Engine.TensorPermute(
                Engine.Reshape(sampled, [batchSize, height, width, window * window]), [0, 3, 1, 2]).Contiguous();
        }

        return Engine.TensorConcatenate(levels, axis: 1); // [B, levels * win^2, H, W]
    }

    /// <summary>
    /// Differentiable backward warp of <paramref name="image"/> [B,C,H,W] by <paramref name="flow"/> [B,2,H,W]
    /// (x = dx, y = dy): the reference <c>bilinear_sampler</c>, grid_sample(align_corners=True) with zero padding
    /// at pixel + flow. Gradients flow to both the image and the flow.
    /// </summary>
    /// <remarks>
    /// This used to add a 2/(W - 1)-per-pixel flow offset (the align_corners=True scale) to an affine identity grid
    /// and sample with the two-argument GridSample, the align_corners=False shim, so every lookup was displaced by
    /// a stretch of the flow and the correlation was taken at the wrong positions.
    /// </remarks>
    internal Tensor<T> WarpByFlow(Tensor<T> image, Tensor<T> flow)
        => WarpByFlow(image, flow, GridSamplePadding.Zeros);

    internal Tensor<T> GRUUpdate(Tensor<T> hiddenState, Tensor<T> gruInput)
    {
        ThrowIfNotInitialized();

        var gruConvZ = _gruConvZ ?? throw new InvalidOperationException("GRU conv Z not initialized.");
        var gruConvR = _gruConvR ?? throw new InvalidOperationException("GRU conv R not initialized.");
        var gruConvH = _gruConvH ?? throw new InvalidOperationException("GRU conv H not initialized.");

        // RAFT's ConvGRU (torchvision raft.ConvGRU): both gates see the previous state and the input,
        // z = sigmoid(convz([h, x])), r = sigmoid(convr([h, x])), and the candidate sees the reset state,
        // q = tanh(convq([r * h, x])); then h' = (1 - z) * h + z * q.
        var hx = ConcatenateChannels(hiddenState, gruInput);
        var z = Engine.Sigmoid(gruConvZ.Forward(hx));
        var r = Engine.Sigmoid(gruConvR.Forward(hx));
        var hNew = Engine.Tanh(gruConvH.Forward(ConcatenateChannels(Engine.TensorMultiply(r, hiddenState), gruInput)));

        var ones = Tensor<T>.CreateDefault(z._shape, NumOps.One);
        var oneMinusZ = Engine.TensorSubtract(ones, z);
        var term1 = Engine.TensorMultiply(oneMinusZ, hiddenState);
        var term2 = Engine.TensorMultiply(z, hNew);

        return Engine.TensorAdd(term1, term2);
    }

    private Tensor<T> UpsampleFlow(Tensor<T> flow, Tensor<T> features, int factor)
    {
        // Paper-faithful convex upsampling (Teed & Deng 2020, sec 3.3): predict
        // per-output-pixel 3×3 mask weights from the GRU hidden state, soft-max
        // them so the mask is a convex combination, then synthesize each
        // full-resolution flow pixel as a learnable weighted sum of the 3×3
        // low-resolution flow neighborhood (scaled by `factor` so flow
        // magnitudes match the new pixel grid).
        //
        // mask[b, i·F + j, k, h, w] = softmax_k of upsample_conv(features),
        // up_flow[b, c, h·F + i, w·F + j] = Σ_k mask[…] · factor · flow[b, c, h+dh_k, w+dw_k]
        //
        // The reshape-multiply-reduce-pixel-shuffle sequence is entirely on the
        // tape, so _upsampleConv participates in the backward sweep and trains
        // jointly with the rest of the recurrent flow refiner.
        var upsampleConv = _upsampleConv ?? throw new InvalidOperationException("Upsample conv not initialized.");

        int B = flow.Shape[0];
        int H = flow.Shape[2];
        int W = flow.Shape[3];
        int F2 = factor * factor;

        // 1. Mask: upsampleConv(features) ∈ [B, 9·F², H, W]. Reshape so that
        //    the 9-neighbor axis is contiguous, then soft-max along it to get
        //    a convex combination over the 3×3 source neighborhood per sub-pixel.
        var mask = upsampleConv.Forward(features);
        var maskGrouped = Engine.Reshape(mask, new[] { B, F2, 9, H, W });
        var maskNormalized = Engine.Softmax(maskGrouped, axis: 2);

        // 2. Unfolded flow: ×factor magnitude rescale, then pad+crop nine 3×3
        //    spatial offsets and concat along a new neighbor axis. Result:
        //    [B, 2, 9, H, W] containing each low-res pixel's 3×3 neighborhood.
        var flowScaled = Engine.TensorMultiplyScalar(flow, NumOps.FromDouble(factor));
        var flowPadded = Engine.Pad(flowScaled, 1, 1, 1, 1, NumOps.Zero);

        var patchTensors = new Tensor<T>[9];
        for (int dy = 0; dy < 3; dy++)
        {
            for (int dx = 0; dx < 3; dx++)
            {
                var patch = Engine.Crop(flowPadded, dy, dx, H, W);
                patchTensors[dy * 3 + dx] = Engine.Reshape(patch, new[] { B, 2, 1, H, W });
            }
        }
        var flowUnfolded = Engine.TensorConcatenate(patchTensors, axis: 2);

        // 3. For each flow component c ∈ {0, 1}, slice [B, 1, 9, H, W], broadcast-
        //    multiply against the [B, F², 9, H, W] mask, and sum across the 9-
        //    neighbor axis. Keeps the two flow channels in separate accumulators
        //    so the final stack lands in PixelShuffle's canonical [c, sub-pixel]
        //    channel order — avoids an N-D transpose we don't have on the tape.
        var sliceStart = new int[] { 0, 0, 0, 0, 0 };
        var sliceLen = new int[] { B, 1, 9, H, W };
        var subPixelByChannel = new Tensor<T>[2];
        for (int c = 0; c < 2; c++)
        {
            sliceStart[1] = c;
            var flowC = Engine.TensorSlice(flowUnfolded, sliceStart, sliceLen);
            var product = Engine.TensorMultiply(maskNormalized, flowC);
            subPixelByChannel[c] = Engine.ReduceSum(product, new[] { 2 }, keepDims: false);
        }

        // 4. Stack the per-channel sub-pixel maps in PixelShuffle's expected
        //    layout [B, C·F², H, W] with C outer, F² inner. PixelShuffle then
        //    reshape-permute-reshapes to [B, C, F·H, F·W] (a tape-tracked
        //    depth-to-space — the only N-D permute we have available here).
        var stacked = Engine.TensorConcatenate(subPixelByChannel, axis: 1);
        return Engine.PixelShuffle(stacked, factor);
    }

    private Tensor<T> ConcatenateChannels(Tensor<T> t1, Tensor<T> t2)
    {
        return Engine.TensorConcatenate([t1, t2], axis: 1);
    }

    private Tensor<T> SliceChannels(Tensor<T> input, int startChannel, int endChannel)
    {
        // Tape-aware channel slice (was a scalar copy loop that severed the tape). Input is [B, C, H, W].
        int batchSize = input.Shape[0];
        int numChannels = endChannel - startChannel;
        int height = input.Shape[2];
        int width = input.Shape[3];
        return Engine.TensorSlice(input,
            new[] { 0, startChannel, 0, 0 },
            new[] { batchSize, numChannels, height, width });
    }

    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorAdd(a, b);
    }

    private Tensor<T> AddBatchDimension(Tensor<T> tensor)
    {
        // Convert [C, H, W] to [1, C, H, W].
        //
        // A recorded reshape, NOT a buffer copy. This previously allocated a new tensor and
        // Data.Span.CopyTo'd into it, which is not a recorded operation: it severed the tape at the
        // very entry of EstimateFlow, so no gradient could reach the input frames. Any loss that
        // differentiates flow with respect to the frames (a flow-consistency term) therefore produced
        // a loss value while training nothing. Adding a leading singleton axis does not move data, so
        // a reshape is exactly equivalent and stays on the tape.
        int c = tensor.Shape[0];
        int h = tensor.Shape[1];
        int w = tensor.Shape[2];

        return Engine.Reshape(tensor, [1, c, h, w]);
    }

    private Tensor<T> RemoveBatchDimension(Tensor<T> tensor)
    {
        // Convert [1, C, H, W] to [C, H, W] — a recorded reshape, for the same reason as
        // AddBatchDimension. Dropping a singleton leading axis leaves element order unchanged, so the
        // buffer copy this replaced bought nothing and cost the gradient path on the way back out.
        int c = tensor.Shape[1];
        int h = tensor.Shape[2];
        int w = tensor.Shape[3];

        return Engine.Reshape(tensor, [c, h, w]);
    }

    #endregion

    #region Abstract Implementation

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        ClearLayers();

        foreach (var layer in _featureEncoder) Layers.Add(layer);
        foreach (var layer in _contextEncoder) Layers.Add(layer);
        if (_correlationConv is not null) Layers.Add(_correlationConv);
        if (_gruConvZ is not null) Layers.Add(_gruConvZ);
        if (_gruConvR is not null) Layers.Add(_gruConvR);
        if (_gruConvH is not null) Layers.Add(_gruConvH);
        if (_flowHead is not null) Layers.Add(_flowHead);
        if (_deltaFlowHead is not null) Layers.Add(_deltaFlowHead);
        if (_upsampleConv is not null) Layers.Add(_upsampleConv);
    }

    private bool _shapesProbed;

    /// <inheritdoc/>
    /// <remarks>
    /// RAFT's forward is non-linear — a per-frame feature/context encoder, a correlation volume over
    /// the 6-channel feature pair, and GRU update convs — so the base linear Layers-walk mis-sizes the
    /// correlation / GRU convs (it resolved one to 3 while the real forward feeds 6, throwing
    /// "Expected input depth 3, but got 6"). Resolve every lazy conv through a real forward on a small
    /// dummy frame-pair instead, so each conv sees exactly the input its production forward feeds it.
    /// </remarks>
    protected override void ResolveLazyLayerShapes()
    {
        if (_shapesProbed || _featureEncoder.Count == 0) return;
        _shapesProbed = true;
        int c = _channels > 0 ? _channels : 3;
        // Keep the probe cheap: ONE GRU iteration resolves every conv (the update convs are reused
        // each iteration), and a 32×32 pair downsamples to 4×4 features so the all-pairs correlation
        // is trivial — the full 12-iteration / 64×64 forward here made construction blow the test timeout.
        int savedIters = NumIterations;
        NumIterations = 1;
        try { _ = PredictCore(new Tensor<T>([1, c * 2, 32, 32])); }
        catch
        {
            _shapesProbed = false;
            throw;
        }
        finally { NumIterations = savedIters; }
    }

    // UpdateParameters restated the base verbatim; ModelBase routes it to SetParameters.
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var additionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "RAFT" },
            { "Description", "Recurrent All-Pairs Field Transforms for Optical Flow" },
            { "InputHeight", _height },
            { "InputWidth", _width },
            { "InputChannels", _channels },
            { "NumFeatures", _numFeatures },
            { "CorrelationLevels", _correlationLevels },
            { "CorrelationRadius", _correlationRadius },
            { "NumIterations", NumIterations },
            { "NumLayers", Layers.Count }
        };

        return new ModelMetadata<T>
        {
            AdditionalInfo = additionalInfo,
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    #endregion

    #region Base Class Abstract Methods

    /// <inheritdoc/>
    protected override Tensor<T> PreprocessFrames(Tensor<T> rawFrames)
    {
        return NormalizeFrames(rawFrames);
    }

    /// <inheritdoc/>
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
    {
        return modelOutput;
    }

    #endregion

}

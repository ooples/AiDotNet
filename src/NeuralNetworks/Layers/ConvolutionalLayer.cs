using AiDotNet.Helpers;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Engines;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Represents a convolutional layer in a neural network that applies filters to input data.
/// </summary>
/// <remarks>
/// <para>
/// A convolutional layer applies a set of learnable filters to input data to extract features. 
/// Each filter slides across the input data, performing element-wise multiplication and summing
/// the results. This operation is called convolution and is particularly effective for processing
/// grid-like data such as images.
/// </para>
/// <para><b>For Beginners:</b> A convolutional layer is like a spotlight that scans over data
/// looking for specific patterns.
/// 
/// Think of it like examining a photo with a small magnifying glass:
/// - You move the magnifying glass across the image, one step at a time
/// - At each position, you note what you see in that small area
/// - After scanning the whole image, you have a collection of observations
/// 
/// For example, in image recognition:
/// - One filter might detect vertical edges
/// - Another might detect horizontal edges
/// - Together, they help the network recognize complex shapes
/// 
/// Convolutional layers are fundamental for recognizing patterns in images, audio, and other
/// grid-structured data.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerTask(LayerTask.SpatialProcessing)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 4, Cost = ComputeCost.High, TestInputShape = "1, 1, 8, 8", TestConstructorArgs = "2, 3")]
// 2-D convolution consumes and produces spatial feature maps. Batch is OPTIONAL on both sides because
// this layer is used unbatched ([C,H,W]) inside per-instance paths and batched ([B,C,H,W]) in training,
// and both are correct — declaring only one would force false annotations at real call sites.
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    BatchOptional = true, Direction = TensorLayoutDirection.Input,
    Note = "2-D conv input: spatial feature maps.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    BatchOptional = true, Direction = TensorLayoutDirection.Output,
    Note = "Channel count becomes OutputDepth; H and W follow stride/padding.")]
[AutoParameters]
public partial class ConvolutionalLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// Channel axis is this layer's OutputDepth; spatial axes follow
    /// floor((in + 2*padding - kernel) / stride) + 1.
    /// </remarks>
    protected internal override ShapeRelationKind OutputShapeRelation => ShapeRelationKind.Convolutional;

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// The evaluable form of the relation above. <see cref="ShapeRelationKind.Convolutional"/> names the
    /// rule but carries none of its terms, so nothing can compute a shape from it; these relations read
    /// THIS instance's <see cref="KernelSize"/>, <see cref="Stride"/> and <see cref="Padding"/>, so a
    /// stride-2 layer reports the halving and a stride-1 layer does not.
    /// </para>
    /// <para>
    /// Height and Width get separate relations even though this layer applies one square kernel to both.
    /// They are separate because the INPUTS differ — a 32x64 feature map produces different extents on
    /// the two axes — and because a future rectangular-kernel overload changes only the two literals
    /// here rather than the shape of the declaration.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        // Not yet resolved: OutputDepth is real from construction, but a lazy layer has no input depth
        // and AxisRelation.Fixed rejects a non-positive size. Claiming nothing beats claiming zero.
        if (OutputDepth <= 0) return null;

        var channels = new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(OutputDepth));
        var height = new OutputAxisContract(
            TensorAxis.Height, AxisRelation.Window(TensorAxis.Height, KernelSize, Stride, Padding));
        var width = new OutputAxisContract(
            TensorAxis.Width, AxisRelation.Window(TensorAxis.Width, KernelSize, Stride, Padding));

        return inputRank switch
        {
            // Unbatched [C,H,W] in, unbatched out. Emitting a batch axis here would invent an axis the
            // caller never supplied and the forward never produces.
            3 => new[] { channels, height, width },
            4 => new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                channels, height, width,
            },
            _ => null,
        };
    }

    /// <summary>
    /// Gets the depth (number of channels) of the input data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The input depth represents the number of channels in the input data. For example, RGB images have
    /// a depth of 3 (red, green, and blue channels), while grayscale images have a depth of 1.
    /// </para>
    /// <para><b>For Beginners:</b> Input depth is the number of "layers" in your input data.
    /// 
    /// Think of it like:
    /// - A color photo has 3 layers (red, green, blue)
    /// - A black and white photo has 1 layer
    /// 
    /// Each layer contains different information about the same data.
    /// </para>
    /// </remarks>
    public int InputDepth { get; private set; }

    /// <summary>
    /// Gets the depth (number of filters) of the output data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The output depth represents the number of filters applied to the input data. Each filter looks for
    /// a different pattern in the input, resulting in a different output channel.
    /// </para>
    /// <para><b>For Beginners:</b> Output depth is how many different patterns this layer will look for.
    /// 
    /// For example:
    /// - If output depth is 16, the layer will look for 16 different patterns
    /// - Each pattern creates its own output "layer" or channel
    /// - More output channels means the network can recognize more complex features
    /// 
    /// A higher number usually means the network can learn more details, but also requires more processing power.
    /// </para>
    /// </remarks>
    public int OutputDepth { get; private set; }

    /// <summary>
    /// Gets the size of each filter (kernel) used in the convolution operation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The kernel size determines the area of the input that is examined at each position. A larger kernel
    /// size means a larger area is considered for each output value, potentially capturing more complex patterns.
    /// </para>
    /// <para><b>For Beginners:</b> Kernel size is how big the "spotlight" or "magnifying glass" is.
    /// 
    /// For example:
    /// - A kernel size of 3 means a 3×3 area (9 pixels in an image)
    /// - A kernel size of 5 means a 5×5 area (25 pixels)
    /// 
    /// Smaller kernels (like 3×3) are good for detecting fine details.
    /// Larger kernels (like 7×7) can see broader patterns but may miss small details.
    /// </para>
    /// </remarks>
    public int KernelSize { get; private set; }

    /// <summary>
    /// Gets the step size for moving the kernel across the input data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The stride determines how many positions to move the kernel for each step during the convolution
    /// operation. A stride of 1 means the kernel moves one position at a time, examining every possible
    /// position. A larger stride means fewer positions are examined, resulting in a smaller output.
    /// </para>
    /// <para><b>For Beginners:</b> Stride is how far you move the spotlight each time.
    /// 
    /// Think of it like:
    /// - Stride of 1: Move one step at a time (examine every position)
    /// - Stride of 2: Skip one position between each examination (move two steps each time)
    /// 
    /// Using a larger stride:
    /// - Makes the output smaller (reduces dimensions)
    /// - Speeds up processing
    /// - But might miss some information
    /// </para>
    /// </remarks>
    public int Stride { get; private set; }

    /// <summary>
    /// Gets the amount of zero-padding added to the input data before convolution.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Padding involves adding extra values (typically zeros) around the input data before performing
    /// the convolution. This allows the kernel to slide beyond the edges of the original input,
    /// preserving the spatial dimensions in the output.
    /// </para>
    /// <para><b>For Beginners:</b> Padding is like adding an extra border around your data.
    /// 
    /// Imagine adding a frame around a photo:
    /// - The frame is filled with zeros (blank data)
    /// - This allows the spotlight to analyze edges without going "off the picture"
    /// 
    /// Benefits of padding:
    /// - Maintains the size of your data through the layer
    /// - Ensures border information isn't lost
    /// - Without padding, each layer would make your data smaller
    /// </para>
    /// </remarks>
    public int Padding { get; private set; }

    /// <summary>
    /// Number of convolution groups. 1 = standard (dense) convolution. When
    /// <c>Groups == InputDepth</c> (and OutputDepth == InputDepth) the layer is a
    /// DEPTHWISE convolution: each input channel is convolved by its own kernel and
    /// the kernel shape collapses from [OutputDepth, InputDepth, K, K] to
    /// [OutputDepth, 1, K, K]. This is the MobileNet/EfficientNet inverted-residual
    /// depthwise stage — running it as a dense conv (the old default) did InputDepth×
    /// more FLOPs than necessary (#639). Any other group count that divides both depths
    /// is a general grouped convolution, run as one convolution per group.
    /// </summary>
    public int Groups { get; private set; } = 1;

    /// <summary>True when this layer is configured as a depthwise convolution.</summary>
    private bool IsDepthwise => Groups > 1 && Groups == InputDepth && OutputDepth == InputDepth;

    /// <summary>Per-group input-channel count = kernel's second dimension.</summary>
    private int KernelInChannels => InputDepth / Groups;

    /// <summary>
    /// Gets a value indicating whether this layer supports training through backpropagation.
    /// </summary>
    /// <value>
    /// Always returns <c>true</c> for convolutional layers, as they contain trainable parameters.
    /// </value>
    /// <remarks>
    /// <para>
    /// This property indicates whether the layer can be trained through backpropagation. Convolutional
    /// layers have trainable parameters (kernel weights and biases), so they support training.
    /// </para>
    /// <para><b>For Beginners:</b> This property tells you if the layer can learn from data.
    /// 
    /// For convolutional layers:
    /// - The value is always true
    /// - This means the layer can adjust its pattern detectors (filters) during training
    /// - It will improve its pattern recognition as it processes more data
    /// </para>
    /// </remarks>
    /// <summary>
    /// Gets the filter kernels of the convolutional layer.
    /// </summary>
    /// <returns>The filter tensor used for convolution operations.</returns>
    public Tensor<T> GetFilters()
    {
        return _kernels;
    }

    /// <summary>
    /// Gets the biases tensor of the convolutional layer.
    /// </summary>
    /// <returns>The bias values added to each output channel.</returns>
    public override Tensor<T>? GetBiases()
    {
        return UseBias ? _biases : null;
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>
    /// The collection of filter kernels used for the convolution operation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This tensor stores the weight values for all kernels used in the layer. It has dimensions
    /// [OutputDepth, InputDepth, KernelSize, KernelSize], where each kernel is a set of weights
    /// that define a specific pattern to detect.
    /// </para>
    /// <para><b>For Beginners:</b> _kernels are the "pattern detectors" that the layer uses.
    /// 
    /// Each kernel:
    /// - Is a grid of numbers (weights)
    /// - Looks for a specific pattern in the input
    /// - Is learned during training
    /// 
    /// The layer has multiple kernels to detect different patterns, and these kernels
    /// are what actually get updated when the network learns.
    /// </para>
    /// </remarks>
    [TrainableParameter(Role = PersistentTensorRole.Weights, Shape = "OutputDepth, KernelInChannels, KernelSize, KernelSize")]

    private Tensor<T> _kernels;

    /// <summary>
    /// The bias values added to the convolution results for each output channel.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This tensor stores the bias values for each output channel. _biases are constants that are
    /// added to the convolution results before applying the activation function.
    /// </para>
    /// <para><b>For Beginners:</b> _biases are like "adjustment factors" for each pattern detector.
    ///
    /// Think of biases as:
    /// - A starting point or baseline value
    /// - Added to the result after applying the pattern detector
    /// - Helping the network be more flexible in what it can learn
    ///
    /// For example, biases help the network detect patterns even when the input doesn't
    /// perfectly match what the kernel is looking for.
    /// </para>
    /// </remarks>
    [TrainableParameter(Role = PersistentTensorRole.Biases, Shape = "OutputDepth", Condition = nameof(UseBias))]
    private Tensor<T> _biases;

    /// <summary>What the caller asked for; <see cref="UseBias"/> is the resolved answer.</summary>
    private readonly BiasMode _biasMode;

    /// <summary>The live kernels, for folding a following batch norm (<see cref="ConvolutionBatchNormFolding{T}"/>).</summary>
    internal Tensor<T> KernelsForFolding => _kernels;

    /// <summary>The live bias, or null without one, for folding a following batch norm.</summary>
    internal Tensor<T>? BiasesForFolding => UseBias ? _biases : null;

    /// <summary>
    /// A following batch norm's running mean minus this depthwise convolution's bias, cached across predicts by
    /// <see cref="ConvolutionBatchNormFolding{T}.TryDepthwiseBatchNormActivation"/>.
    /// </summary>
    internal DerivedTensorCache<T> FoldedBatchNormMean { get; } = new();

    /// <summary>
    /// Drops <see cref="FoldedBatchNormMean"/> on a training-mode transition: training moves the bias and the running
    /// mean, and a device-side update need not advance the host tensors' versions the cache keys on.
    /// </summary>
    public override void SetTrainingMode(bool isTraining)
    {
        if (isTraining != IsTrainingMode) FoldedBatchNormMean.Invalidate();
        base.SetTrainingMode(isTraining);
    }

    /// <summary>
    /// Whether a following batch norm can fold into this convolution: a dense (ungrouped) convolution with no
    /// activation of its own whose kernels are allocated, [OutputDepth, InputDepth, KernelSize, KernelSize].
    /// </summary>
    internal bool CanFoldFollowingBatchNorm
        => Groups == 1 && VectorActivation is null
           && (ScalarActivation is null || ScalarActivation is IdentityActivation<T>)
           && _kernels.Rank == 4 && OutputDepth > 0 && _kernels.Shape[0] == OutputDepth
           && _kernels.Shape[1] == InputDepth && _kernels.Shape[2] == KernelSize && _kernels.Shape[3] == KernelSize
           && (!UseBias || _biases.Length == OutputDepth);

    /// <summary>
    /// Whether a following batch norm can absorb this depthwise convolution's bias: a depthwise convolution (one
    /// [1, K, K] kernel per channel) with no activation of its own whose kernels are allocated, [C, 1, K, K]. The batch
    /// norm then runs on the bias-free convolution with its mean shifted by the bias (bn(x + b) = bn'(x), mean' = mean - b),
    /// one pass fewer over the activation.
    /// </summary>
    internal bool CanFoldBiasIntoFollowingBatchNorm
        => IsDepthwise && VectorActivation is null
           && (ScalarActivation is null || ScalarActivation is IdentityActivation<T>)
           && _kernels.Rank == 4 && _kernels.Shape[0] == OutputDepth && _kernels.Shape[1] == 1
           && _kernels.Shape[2] == KernelSize && _kernels.Shape[3] == KernelSize
           && (!UseBias || _biases.Length == OutputDepth);

    /// <summary>
    /// Whether this convolution carries its own additive bias.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Gates <c>_biases</c> through <c>TrainableParameterAttribute.Condition</c>. When false the
    /// bias stays a zero-length placeholder and is absent from ParameterCount, GetParameters,
    /// gradients, checkpoints and clones alike -- it is not merely frozen at zero.
    /// </para>
    /// <para>
    /// <c>BiasMode.Auto</c> resolves to true here. A convolution built on its own cannot see what
    /// consumes its output, and <c>nn.Conv2d</c> defaults to <c>bias=True</c> for the same reason.
    /// A composite that DOES know what follows resolves Auto with <c>LayerBase.ResolveBias</c> and
    /// passes the answer down as <c>Always</c> or <c>Never</c>.
    /// </para>
    /// </remarks>
    /// <remarks>
    /// <c>Unspecified</c> reads as "has a bias", which is what a checkpoint predating this option
    /// contains and therefore what restoring one must reproduce.
    /// </remarks>
    public bool UseBias => _biasMode != BiasMode.Never;

    /// <summary>
    /// The execution engine for GPU-accelerated convolution operations.
    /// </summary>
    /// <remarks>
    /// <para><b>Phase B: US-GPU-016 - Layer GPU Acceleration</b></para>
    /// <para>
    /// This engine provides hardware-accelerated Conv2D operations, replacing manual 6-nested loops.
    /// Using IEngine.Conv2D enables:
    /// - CPU: Optimized BLAS libraries for convolution
    /// - GPU: Massive parallelism for 50-500x speedup on large feature maps
    /// </para>
    /// </remarks>

    /// <summary>
    /// Gradient of the kernels computed during backpropagation via autodiff.
    /// </summary>
    [Scratch]
    private Tensor<T>? _kernelsGradient;

    /// <summary>
    /// The fast-route verification state of every input shape this layer has probed: whether a verdict is final,
    /// whether the fast route reproduced the reference exactly, and how many probes found a mismatch.
    /// </summary>
    /// <remarks>
    /// <para>Keyed by shape because the engine's algorithm choice is shape-dependent: a verdict reached for one input
    /// size says nothing about another. It holds every shape, not the last one: a layer that alternates between two
    /// shapes (a GAN discriminator sees the [real; fake] batch in its own step and the fake batch alone in the
    /// generator's) evicted one verdict with the other, so the probe ran both routes, downloaded both outputs and
    /// compared them on the host on every call, and the mismatch count reset before it could finish. On CUDA that was
    /// a 6 MB download and ~6 ms of host work in every DCGAN step.</para>
    /// <para>The engine tunes its convolution algorithm on the first calls at a shape: the reference can run before
    /// the shape is measured (on the default algorithm) and the fast route after (on the measured one), so the first
    /// probe can differ for a reason that is gone by the next call. A mismatch is therefore re-probed on the following
    /// calls at that shape, up to <see cref="MaxVerificationProbes"/>, before the reference is kept for good. Latching
    /// the first verdict left VGG-11 inference on the three-pass reference (convolution, bias, activation) for the
    /// whole run.</para>
    /// </remarks>
    private readonly List<OptimizedRouteVerdict> _optimizedVerdicts = new();

    private sealed class OptimizedRouteVerdict
    {
        public OptimizedRouteVerdict(int[] shape) => Shape = shape;
        public int[] Shape { get; }
        public bool IsFinal { get; set; }
        public bool MatchesReference { get; set; }
        public int MismatchProbes { get; set; }
    }

    private OptimizedRouteVerdict VerdictFor(Tensor<T> input)
    {
        foreach (var verdict in _optimizedVerdicts)
            if (ShapeMatches(verdict.Shape, input)) return verdict;
        var created = new OptimizedRouteVerdict(ShapeSnapshot(input));
        // Bounded: a workload whose input shape keeps changing re-probes its oldest shape instead of growing this list,
        // which every forward scans, without limit.
        if (_optimizedVerdicts.Count >= MaxVerdictShapes) _optimizedVerdicts.RemoveAt(0);
        _optimizedVerdicts.Add(created);
        return created;
    }

    /// <summary>Whether the fast route is in use for <paramref name="input"/>'s shape: false until a probe at that shape
    /// found it bitwise equal to the reference (tests).</summary>
    internal bool OptimizedRouteMatchesReference(Tensor<T> input) => FinalVerdictFor(input)?.MatchesReference ?? false;

    private OptimizedRouteVerdict? FinalVerdictFor(Tensor<T> input)
    {
        foreach (var verdict in _optimizedVerdicts)
            if (verdict.IsFinal && ShapeMatches(verdict.Shape, input)) return verdict;
        return null;
    }

    // A zero-filled shape probe only compares bias and activation. Two convolution
    // algorithms can agree there and round real inputs differently. Keep the decision
    // cold until a nonzero frame arrives. Never download a device tensor to check it.
    private static bool IsZeroProbe(Tensor<T> input)
    {
        if (!input.IsContiguous || input.HasPendingGpuData) return false;
        var values = input.AsSpanUnmarked();
        var comparer = EqualityComparer<T>.Default;
        var zero = MathHelper.GetNumericOperations<T>().Zero;
        for (int i = 0; i < values.Length; i++)
            if (!comparer.Equals(values[i], zero)) return false;
        return true;
    }

    private const int MaxVerificationProbes = 3;

    // Input shapes a layer keeps verdicts for (see VerdictFor).
    private const int MaxVerdictShapes = 32;

    private static int[] ShapeSnapshot(Tensor<T> tensor)
    {
        var shape = new int[tensor.Rank];
        for (int i = 0; i < shape.Length; i++) shape[i] = tensor.Shape[i];
        return shape;
    }

    private static bool ShapeMatches(int[] snapshot, Tensor<T> tensor)
    {
        if (snapshot.Length != tensor.Rank) return false;
        for (int i = 0; i < snapshot.Length; i++)
            if (snapshot[i] != tensor.Shape[i]) return false;
        return true;
    }

    /// <summary>
    /// Element-wise equality as <c>EqualityComparer&lt;T&gt;.Default</c>: 0 equals -0 and NaN equals NaN, so
    /// the optimized route is kept only when it reproduces every reference value.
    /// </summary>
    private static bool BitwiseEquals(Tensor<T> a, Tensor<T> b)
    {
        if (a.Length != b.Length) return false;
        var comparer = EqualityComparer<T>.Default;
        // Both probe results are fresh contiguous tensors: compare their storage in one pass (one device download
        // each) rather than through the element indexer, which made this probe ~10% of VGG-11's first epoch.
        if (a.IsContiguous && b.IsContiguous)
        {
            var sa = a.AsSpanUnmarked();
            var sb = b.AsSpanUnmarked();
            for (int i = 0; i < sa.Length; i++)
                if (!comparer.Equals(sa[i], sb[i])) return false;
            return true;
        }
        if (a.Length == 0) return true;

        // EqualityComparer<T>.Default: equal values match (0 and -0 included) and NaN matches NaN.
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var flatA = engine.Reshape(a, new[] { a.Length });
        var flatB = engine.Reshape(b, new[] { b.Length });
        var zeros = new Tensor<T>(flatA._shape);
        var ones = new Tensor<T>(flatA._shape);
        ones.Fill(numOps.One);
        var bothNaN = engine.TensorWhere(
            engine.TensorIsNan(flatA), engine.TensorWhere(engine.TensorIsNan(flatB), ones, zeros), zeros);
        var matches = engine.TensorMax(engine.TensorEquals(flatA, flatB), bothNaN);
        return numOps.Equals(engine.TensorMinValue(matches), numOps.One);
    }

    /// <summary>Adds the rank-1 channel bias without retaining a parameter-storage view.</summary>
    private Tensor<T> AddChannelBias(Tensor<T> value)
    {
        if (_biases.Lifetime == WeightLifetime.Streaming)
            WeightRegistry.Materialize(_biases);

        // Channel bias is a semantic operation, not a general NumPy broadcast. Passing the rank-1
        // parameter directly lets eager, tape, compiled, and GPU engines record the real dependency
        // without manufacturing a storage-sharing reshape that outlives graph capture and disables
        // safe copy-on-write cloning.
        return Engine.TensorChannelBiasAdd(value, _biases);
    }


    private Tensor<T>? _biasesGradient;

    /// <summary>
    /// Tracks whether lazy initialization has been completed.
    /// </summary>
    private bool _isInitialized;

    /// <summary>
    /// Optional override for Kaiming init's gain. When non-null, weight init
    /// uses <see cref="KaimingInitHelper.UniformBoundFor"/> with this
    /// activation's gain instead of the layer's own ScalarActivation. Set via
    /// the <c>nonlinearityForInit</c> ctor parameter.
    /// </summary>
    private readonly IActivationFunction<T>? _nonlinearityForInit;

    /// <inheritdoc />
    public override bool IsInitialized => _isInitialized;

    /// <summary>
    /// Stored input data from the most recent forward pass, used for backpropagation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// During the backward pass (training), the layer needs access to the input data from the forward
    /// pass to calculate the gradients for the kernels and the input. This tensor stores that input data.
    /// </para>
    /// <para><b>For Beginners:</b> This is like the network's "short-term memory" of what it just saw.
    /// 
    /// The layer remembers:
    /// - The last data it processed
    /// - So it can figure out how to improve when learning
    /// 
    /// This is similar to looking at a problem you got wrong and the answer you gave,
    /// so you can understand where you made a mistake.
    /// </para>
    /// </remarks>
    // [Scratch]: these hold the last forward's input and output for the backward pass. They are
    // per-forward CACHES, not weights, and [AutoParameters] would otherwise discover them --
    // any non-nullable Tensor<T> field is a candidate. Counting them makes ParameterCount
    // depend on the batch size and spatial extent of whatever ran last: this layer measured
    // 37,120 against its true 3,584, the extra 33,536 being a cached [1,3,16,16] input and a
    // [1,128,16,16] output. It also made a model appear to change size once a forward had run.
    [Scratch]
    [KeepsActivation("Gated on ShouldCacheForBackward; else-branch resets to empty [0,0,0,0] sentinel for non-null Shape access")]
    private Tensor<T> _lastInput;

    /// <summary>
    /// Stored output data from the most recent forward pass, used for backpropagation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// During the backward pass (training), the layer needs access to the output data from the forward
    /// pass to calculate the gradients for the activation function. This tensor stores that output data.
    /// </para>
    /// <para><b>For Beginners:</b> This is the network's memory of what answer it produced.
    /// 
    /// The layer remembers:
    /// - What output it produced for the last input
    /// - So it can calculate how to improve
    /// 
    /// This allows the network to compare what it predicted with the correct answer
    /// and adjust its internal values to make better predictions next time.
    /// </para>
    /// </remarks>
    // [Scratch]: these hold the last forward's input and output for the backward pass. They are
    // per-forward CACHES, not weights, and [AutoParameters] would otherwise discover them --
    // any non-nullable Tensor<T> field is a candidate. Counting them makes ParameterCount
    // depend on the batch size and spatial extent of whatever ran last: this layer measured
    // 37,120 against its true 3,584, the extra 33,536 being a cached [1,3,16,16] input and a
    // [1,128,16,16] output. It also made a model appear to change size once a forward had run.
    [Scratch]
    [KeepsActivation("Gated on ShouldCacheForBackward; else-branch resets to empty [0,0,0,0] sentinel for non-null Shape access")]
    private Tensor<T> _lastOutput;
    [Scratch]
    private Tensor<T>? _lastOutputGpu;

    /// <summary>
    /// Tracks whether a batch dimension was added during the forward pass.
    /// </summary>
    private bool _addedBatchDimension;

    /// <summary>
    /// Stores the original input shape for restoring higher-rank tensor output.
    /// </summary>
    private int[]? _originalInputShape;

    /// <summary>
    /// Random number generator used for weight initialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This random number generator is used to initialize the kernel weights with random values.
    /// Random initialization helps the network break symmetry and learn different patterns in
    /// different kernels.
    /// </para>
    /// <para><b>For Beginners:</b> This creates random starting points for the pattern detectors.
    /// 
    /// The random generator:
    /// - Creates different starting weights each time
    /// - Ensures different kernels learn different patterns
    /// - Gives the network a better chance of learning successfully
    /// 
    /// Without randomness, all pattern detectors might end up looking for the same thing.
    /// </para>
    /// </remarks>

    /// <summary>
    /// Initializes a new instance of the <see cref="ConvolutionalLayer{T}"/> class with the specified parameters
    /// and a scalar activation function.
    /// </summary>
    /// <param name="inputDepth">The number of channels in the input data.</param>
    /// <param name="inputHeight">The height of the input data.</param>
    /// <param name="inputWidth">The width of the input data.</param>
    /// <param name="outputDepth">The number of filters (output channels) to create.</param>
    /// <param name="kernelSize">The size of each filter kernel (width and height).</param>
    /// <param name="stride">The step size for moving the kernel. Defaults to 1.</param>
    /// <param name="padding">The amount of zero-padding to add around the input. Defaults to 0.</param>
    /// <param name="activationFunction">The activation function to apply. Defaults to ReLU if not specified.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a convolutional layer with the specified configuration. The input shape is determined
    /// by the inputDepth, inputHeight, and inputWidth parameters, while the output shape is calculated based on
    /// these values along with the kernel size, stride, and padding. The kernels and biases are initialized with
    /// random values.
    /// </para>
    /// <para><b>For Beginners:</b> This setup method creates a new convolutional layer with specific settings.
    ///
    /// When creating the layer, you specify:
    /// - Input details: How many channels and the dimensions of your data
    /// - How many patterns to look for (outputDepth)
    /// - How big each pattern detector is (kernelSize)
    /// - How to move the detector across the data (stride)
    /// - Whether to add an extra border (padding)
    /// - What mathematical function to apply to the results (activationFunction)
    ///
    /// The layer then creates all the necessary pattern detectors with random starting values
    /// that will be improved during training.
    /// </para>
    /// </remarks>
    public ConvolutionalLayer(
        int outputDepth,
        int kernelSize,
        int stride,
        int padding,
        IActivationFunction<T>? activationFunction,
        IInitializationStrategy<T>? initializationStrategy,
        IActivationFunction<T>? nonlinearityForInit,
        int groups)
        : this(outputDepth, kernelSize, stride, padding, activationFunction,
            initializationStrategy, nonlinearityForInit, groups, BiasMode.Auto)
    {
    }

    public ConvolutionalLayer(
        [LayerState] int outputDepth,
        [LayerState] int kernelSize,
        [LayerState] int stride = 1,
        [LayerState] int padding = 0,
        IActivationFunction<T>? activationFunction = null,
        IInitializationStrategy<T>? initializationStrategy = null,
        IActivationFunction<T>? nonlinearityForInit = null,
        [LayerState] int groups = 1,
        [LayerState] BiasMode biasMode = BiasMode.Auto)
        // Linear by default, matching PyTorch nn.Conv2d and Keras Conv2D, both of which apply no
        // activation unless one is requested. This previously defaulted to ReLU, which is the
        // same defect this PR fixed in DenseLayer: every caller that wanted a plain convolution —
        // a projection, a logit head, a residual branch — silently got its negative
        // pre-activations clamped to zero.
        //
        // It is directly observable: with a uniform input, a convolution outputs
        // sum(w) * value + b, so if that is negative the ReLU maps EVERY uniform input to the
        // same zero. That is what
        // ConvolutionalLayerTests.Forward_DifferentInputs_ShouldProduceDifferentOutputs reported
        // as "Layer produces identical output for inputs [0.1,...] and [0.9,...]" — the layer was
        // not ignoring its input, the default activation was erasing it.
        //
        // Callers wanting a nonlinearity pass one explicitly, exactly as they now do for
        // DenseLayer.
        : base(new[] { -1, -1, -1 }, new[] { outputDepth, -1, -1 }, activationFunction ?? new IdentityActivation<T>())
    {
        if (outputDepth <= 0) throw new ArgumentOutOfRangeException(nameof(outputDepth), "outputDepth must be positive.");
        if (kernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize), "kernelSize must be positive.");
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride), "stride must be positive.");
        if (padding < 0) throw new ArgumentOutOfRangeException(nameof(padding), "padding cannot be negative.");
        if (groups <= 0) throw new ArgumentOutOfRangeException(nameof(groups), "groups must be positive.");

        OutputDepth = outputDepth;
        KernelSize = kernelSize;
        Stride = stride;
        Padding = padding;
        Groups = groups;
        InputDepth = -1; // resolved in OnFirstForward from input.Shape

        // Store the initialization strategy (defaults to LazyInitializationStrategy semantics
        // since shape is always deferred to first forward in this layer now).
        InitializationStrategy = initializationStrategy;

        // Optional override for Kaiming init's variance-preservation gain. When
        // non-null, the layer's weight init uses this activation's Kaiming gain
        // instead of the layer's own activationFunction. Use case: paper-faithful
        // Conv→BN→LeakyReLU chains construct the Conv with activationFunction
        // = identity (because the actual nonlinearity is applied two layers
        // later) but still need the Conv's weights initialized for the
        // *eventual* downstream nonlinearity. Explicit caller-controlled
        // gain mirrors PyTorch's `nn.init.kaiming_uniform_(weight,
        // nonlinearity='leaky_relu', a=...)` convention.
        _nonlinearityForInit = nonlinearityForInit;

        // Always start fully deferred: shape, channel count, and weights resolve on first Forward.
        _kernels = new Tensor<T>([0, 0, 0, 0]);
        _biasMode = biasMode;
        _biases = new Tensor<T>([0]);
        _lastInput = new Tensor<T>([0, 0, 0, 0]);
        _lastOutput = new Tensor<T>([0, 0, 0, 0]);
        _isInitialized = false;
    }

    /// <summary>
    /// Initializes a convolution whose input channel count is already known.
    /// </summary>
    /// <param name="inputDepth">Number of input channels. Must be positive.</param>
    /// <param name="outputDepth">Number of output channels (filters).</param>
    /// <param name="kernelSize">Side length of the square kernel.</param>
    /// <param name="stride">Step between kernel applications.</param>
    /// <param name="padding">Zero-padding added to each spatial edge.</param>
    /// <param name="activationFunction">Optional activation; linear when omitted, as in nn.Conv2d.</param>
    /// <param name="initializationStrategy">Optional weight initialization strategy.</param>
    /// <param name="nonlinearityForInit">Optional activation whose Kaiming gain seeds the weights.</param>
    /// <param name="groups">Number of blocked connections from input to output channels.</param>
    /// <remarks>
    /// <para>
    /// This is the direct counterpart of PyTorch's <c>nn.Conv2d(in_channels, out_channels, ...)</c>
    /// and is the constructor to prefer. Almost every architecture knows its channel widths when it
    /// is built — a ResNet stem takes the image's channels, and every block conv takes the previous
    /// block's output width — so deferring that number to the first forward discards information
    /// the caller already had.
    /// </para>
    /// <para>
    /// Giving it up front is strictly better: <see cref="ParameterCount"/> and
    /// <see cref="GetParameters"/> are exact before any data flows, weights are allocated once
    /// instead of being materialized mid-forward, and serialization round-trips without having to
    /// re-derive the depth from a vector length. Reserve the deferred overload for layers whose
    /// fan-in genuinely is not known until runtime, which is what PyTorch's separate
    /// <c>nn.LazyConv2d</c> exists for.
    /// </para>
    /// </remarks>
    /// <remarks>
    /// A static factory rather than a constructor overload on purpose: the deferred constructor
    /// already begins <c>(int outputDepth, int kernelSize, int stride, int padding, ...)</c>, so an
    /// overload taking a leading <c>inputDepth</c> would be positionally ambiguous with it. Worse
    /// than a compile error, the two could bind silently at some arities and reinterpret every
    /// argument. A named entry point cannot be misread.
    /// </remarks>
    public static ConvolutionalLayer<T> WithInputDepth(
        int inputDepth,
        int outputDepth,
        int kernelSize,
        int stride = 1,
        int padding = 0,
        IActivationFunction<T>? activationFunction = null,
        IInitializationStrategy<T>? initializationStrategy = null,
        IActivationFunction<T>? nonlinearityForInit = null,
        int groups = 1,
        BiasMode biasMode = BiasMode.Auto)
    {
        if (inputDepth <= 0)
            throw new ArgumentOutOfRangeException(nameof(inputDepth), "inputDepth must be positive.");

        var layer = new ConvolutionalLayer<T>(
            outputDepth, kernelSize, stride, padding, activationFunction,
            initializationStrategy, nonlinearityForInit, groups, biasMode);

        // Pin the channel axis only. The spatial axes stay deferred: a convolution's parameters do
        // not depend on height or width, and pinning them would reject the variable-resolution
        // inputs these layers are expected to accept. ResolveFromShape is deliberately NOT used —
        // it requires every axis to be concrete, which is precisely the over-constraint this
        // factory exists to avoid.
        layer.InputDepth = inputDepth;
        return layer;
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="ConvolutionalLayer{T}"/> class with the specified parameters
    /// and a vector activation function.
    /// </summary>
    /// <param name="inputDepth">The number of channels in the input data.</param>
    /// <param name="inputHeight">The height of the input data.</param>
    /// <param name="inputWidth">The width of the input data.</param>
    /// <param name="outputDepth">The number of filters (output channels) to create.</param>
    /// <param name="kernelSize">The size of each filter kernel (width and height).</param>
    /// <param name="stride">The step size for moving the kernel. Defaults to 1.</param>
    /// <param name="padding">The amount of zero-padding to add around the input. Defaults to 0.</param>
    /// <param name="vectorActivationFunction">The vector activation function to apply (required to disambiguate from IActivationFunction overload).</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a convolutional layer with the specified configuration and a vector activation function,
    /// which operates on entire vectors rather than individual elements. This can be useful when applying more complex
    /// activation functions or when performance is a concern.
    /// </para>
    /// <para><b>For Beginners:</b> This setup method is similar to the previous one, but uses a different type of
    /// activation function.
    ///
    /// A vector activation function:
    /// - Works on entire groups of numbers at once
    /// - Can be more efficient for certain types of calculations
    /// - Otherwise works the same as the regular activation function
    ///
    /// You would choose this option if you have a specific mathematical operation that
    /// needs to be applied to groups of outputs rather than individual values.
    /// </para>
    /// </remarks>
    public ConvolutionalLayer(int outputDepth, int kernelSize, int stride, int padding,
                              IVectorActivationFunction<T> vectorActivationFunction,
                              IInitializationStrategy<T>? initializationStrategy)
        : this(outputDepth, kernelSize, stride, padding, vectorActivationFunction,
            initializationStrategy, BiasMode.Auto)
    {
    }

    public ConvolutionalLayer(int outputDepth, int kernelSize, int stride, int padding,
                              IVectorActivationFunction<T> vectorActivationFunction,
                              IInitializationStrategy<T>? initializationStrategy = null,
                              BiasMode biasMode = BiasMode.Auto)
        : base(new[] { -1, -1, -1 }, new[] { outputDepth, -1, -1 }, vectorActivationFunction)
    {
        if (outputDepth <= 0) throw new ArgumentOutOfRangeException(nameof(outputDepth), "outputDepth must be positive.");
        if (kernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize), "kernelSize must be positive.");
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride), "stride must be positive.");
        if (padding < 0) throw new ArgumentOutOfRangeException(nameof(padding), "padding cannot be negative.");

        OutputDepth = outputDepth;
        KernelSize = kernelSize;
        Stride = stride;
        Padding = padding;
        InputDepth = -1; // resolved in OnFirstForward from input.Shape

        // Store the initialization strategy
        InitializationStrategy = initializationStrategy;

        // Always start fully deferred: shape, channel count, and weights resolve on first Forward.
        _kernels = new Tensor<T>([0, 0, 0, 0]);
        _biasMode = biasMode;
        _biases = new Tensor<T>([0]);
        _lastInput = new Tensor<T>([0, 0, 0, 0]);
        _lastOutput = new Tensor<T>([0, 0, 0, 0]);
        _isInitialized = false;
    }

    /// <summary>
    /// Creates a convolutional layer with the specified configuration using a fluent interface.
    /// </summary>
    /// <param name="inputShape">The shape of the input data as [depth, height, width].</param>
    /// <param name="kernelSize">The size of each filter kernel (width and height).</param>
    /// <param name="numberOfFilters">The number of filters (output channels) to create.</param>
    /// <param name="stride">The step size for moving the kernel. Defaults to 1.</param>
    /// <param name="padding">The amount of zero-padding to add around the input. Defaults to 0.</param>
    /// <param name="activationFunction">The activation function to apply. Defaults to ReLU if not specified.</param>
    /// <returns>A new instance of the <see cref="ConvolutionalLayer{T}"/> class.</returns>
    /// <exception cref="ArgumentException">Thrown when the input shape does not have exactly 3 dimensions.</exception>
    /// <remarks>
    /// <para>
    /// This static method provides a more convenient way to create a convolutional layer by specifying the input shape
    /// as an array rather than individual dimensions. It extracts the depth, height, and width from the input shape
    /// array and passes them to the constructor.
    /// </para>
    /// <para><b>For Beginners:</b> This is a simpler way to create a convolutional layer when you already know
    /// your input data's shape.
    /// 
    /// Instead of providing separate numbers for depth, height, and width, you can:
    /// - Pass all three dimensions in a single array
    /// - Specify the other settings in a more intuitive way
    /// 
    /// For example, if your input is 3-channel images that are 28×28 pixels:
    /// - You would use inputShape = [3, 28, 28]
    /// - Rather than listing all dimensions separately
    /// 
    /// This makes your code cleaner and easier to read.
    /// </para>
    /// </remarks>
    public static ConvolutionalLayer<T> Configure(int[] inputShape, int kernelSize, int numberOfFilters, int stride = 1, int padding = 0,
        IActivationFunction<T>? activationFunction = null)
    {
        if (inputShape.Length != 3)
        {
            throw new ArgumentException("Input shape must have 3 dimensions: depth, height, width");
        }

        int inputDepth = inputShape[0];
        int inputHeight = inputShape[1];
        int inputWidth = inputShape[2];

        return new ConvolutionalLayer<T>(
            outputDepth: numberOfFilters,
            kernelSize: kernelSize,
            stride: stride,
            padding: padding,
            activationFunction: activationFunction
        );
    }

    /// <summary>
    /// Creates a convolutional layer with the specified configuration and a vector activation function using a fluent interface.
    /// </summary>
    /// <param name="inputShape">The shape of the input data as [depth, height, width].</param>
    /// <param name="kernelSize">The size of each filter kernel (width and height).</param>
    /// <param name="numberOfFilters">The number of filters (output channels) to create.</param>
    /// <param name="stride">The step size for moving the kernel. Defaults to 1.</param>
    /// <param name="padding">The amount of zero-padding to add around the input. Defaults to 0.</param>
    /// <param name="vectorActivationFunction">The vector activation function to apply. Defaults to ReLU if not specified.</param>
    /// <returns>A new instance of the <see cref="ConvolutionalLayer{T}"/> class with a vector activation function.</returns>
    /// <exception cref="ArgumentException">Thrown when the input shape does not have exactly 3 dimensions.</exception>
    /// <remarks>
    /// <para>
    /// This static method provides a more convenient way to create a convolutional layer with a vector activation function
    /// by specifying the input shape as an array rather than individual dimensions. It is similar to the Configure method
    /// with a scalar activation function, but uses a vector activation function instead.
    /// </para>
    /// <para><b>For Beginners:</b> This is similar to the previous Configure method, but uses a vector activation function.
    /// 
    /// This method:
    /// - Makes it easier to create a layer with an input shape array
    /// - Uses a vector activation function (works on groups of numbers)
    /// - Is otherwise identical to the previous Configure method
    /// 
    /// You would choose this if you need a specific type of mathematical operation
    /// applied to groups of values rather than individual numbers.
    /// </para>
    /// </remarks>
    public static ConvolutionalLayer<T> Configure(int[] inputShape, int kernelSize, int numberOfFilters, int stride = 1, int padding = 0,
        IVectorActivationFunction<T>? vectorActivationFunction = null)
    {
        if (inputShape.Length != 3)
        {
            throw new ArgumentException("Input shape must have 3 dimensions: depth, height, width");
        }

        int inputDepth = inputShape[0];
        int inputHeight = inputShape[1];
        int inputWidth = inputShape[2];

        // Use the appropriate constructor based on whether vectorActivationFunction is provided
        if (vectorActivationFunction is not null)
        {
            return new ConvolutionalLayer<T>(
                outputDepth: numberOfFilters,
                kernelSize: kernelSize,
                stride: stride,
                padding: padding,
                vectorActivationFunction: vectorActivationFunction
            );
        }
        else
        {
            return new ConvolutionalLayer<T>(
                outputDepth: numberOfFilters,
                kernelSize: kernelSize,
                stride: stride,
                padding: padding
            );
        }
    }

    /// <summary>
    /// Calculates the output dimension after applying a convolution operation.
    /// </summary>
    /// <param name="inputDim">The input dimension (height or width).</param>
    /// <param name="kernelSize">The size of the kernel (filter).</param>
    /// <param name="stride">The stride (step size) of the convolution.</param>
    /// <param name="padding">The amount of padding added to the input.</param>
    /// <returns>The calculated output dimension.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates the output dimension (height or width) after applying a convolution operation
    /// with the specified parameters. The formula used is (inputDim - kernelSize + 2 * padding) / stride + 1.
    /// </para>
    /// <para><b>For Beginners:</b> This calculates how big the output will be after applying the layer.
    /// 
    /// The output size depends on:
    /// - How big your input is
    /// - How big your pattern detector (kernel) is
    /// - How much you move the detector each step (stride)
    /// - How much extra border you add (padding)
    /// 
    /// Generally:
    /// - Larger stride = smaller output
    /// - More padding = larger output
    /// - Larger kernel = smaller output
    /// 
    /// This method uses a standard formula to calculate the exact output size.
    /// </para>
    /// </remarks>
    private static int CalculateOutputDimension(int inputDim, int kernelSize, int stride, int padding)
    {
        if (inputDim + 2 * padding < kernelSize)
            throw new ArgumentException("Input dimensions with padding must be at least kernel size.");

        return (inputDim - kernelSize + 2 * padding) / stride + 1;
    }

    /// <summary>
    /// Initializes the kernel weights and biases with random values.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method initializes the kernel weights using the He initialization method, which scales the random
    /// values based on the number of input and output connections. This helps improve training convergence.
    /// The biases are initialized to zero.
    /// </para>
    /// <para><b>For Beginners:</b> This method sets up the starting values for the pattern detectors.
    /// 
    /// When initializing weights:
    /// - Random values are created for each pattern detector
    /// - The values are carefully scaled to work well for training
    /// - _biases start at zero
    /// 
    /// Good initialization is important because:
    /// - It helps the network learn faster
    /// - It prevents certain mathematical problems during training
    /// - It gives each pattern detector a different starting point
    ///
    /// This uses a technique called "He initialization" which works well
    /// with modern neural networks.
    /// </para>
    /// </remarks>

    /// <summary>
    /// Ensures that kernels are allocated and initialized for lazy initialization.
    /// </summary>
    /// <summary>
    /// Resolves spatial dims (H/W) and channel count from the actual input on the first forward
    /// call (PyTorch <c>LazyConv2d</c>-style). Sets <see cref="InputDepth"/>, computes output H/W
    /// via the standard convolution arithmetic, and propagates the resolved shapes to LayerBase.
    /// Weight allocation still happens in <see cref="EnsureInitialized"/> immediately afterward.
    /// </summary>
    protected override void OnFirstForward(Tensor<T> input)
    {
        int rank = input.Shape.Length;
        int inDepth, inH, inW;
        if (rank == 4)
        {
            // Batched [B, C, H, W]
            inDepth = input.Shape[1];
            inH = input.Shape[2];
            inW = input.Shape[3];
        }
        else if (rank == 3)
        {
            // Unbatched [C, H, W]
            inDepth = input.Shape[0];
            inH = input.Shape[1];
            inW = input.Shape[2];
        }
        else
        {
            throw new ArgumentException(
                $"ConvolutionalLayer expects rank-3 [C,H,W] or rank-4 [B,C,H,W] input; got rank {rank}.",
                nameof(input));
        }

        if (inH + 2 * Padding < KernelSize || inW + 2 * Padding < KernelSize)
        {
            throw new ArgumentException(
                $"Input spatial dims after padding ({inH}+2*{Padding}, {inW}+2*{Padding}) must be >= kernelSize ({KernelSize}).",
                nameof(input));
        }

        InputDepth = inDepth;
        int outH = CalculateOutputDimension(inH, KernelSize, Stride, Padding);
        int outW = CalculateOutputDimension(inW, KernelSize, Stride, Padding);

        ResolveShapes(
            new[] { inDepth, inH, inW },
            new[] { OutputDepth, outH, outW });
    }

    /// <inheritdoc />
    /// <remarks>
    /// The kernel is [outputDepth, inputDepth/groups, k, k] and holds no spatial extent, so a resolved
    /// convolution keeps its weights at any height and width with the same channel count, and only its
    /// output extent moves. A different channel count changes the weights and is not a rebind.
    /// </remarks>
    internal override bool TryRebindResolvedInputShape(int[] inputShape)
    {
        if (inputShape.Length != 3 && inputShape.Length != 4) return false;
        int offset = inputShape.Length - 3;
        int inDepth = inputShape[offset], inH = inputShape[offset + 1], inW = inputShape[offset + 2];
        if (inDepth <= 0 || inH <= 0 || inW <= 0 || inDepth != InputDepth) return false;
        if (inH + 2 * Padding < KernelSize || inW + 2 * Padding < KernelSize) return false;

        int outH = CalculateOutputDimension(inH, KernelSize, Stride, Padding);
        int outW = CalculateOutputDimension(inW, KernelSize, Stride, Padding);
        // Keep the payload's rank: a batched resolution stays batched on both sides.
        ResolveShapes(
            (int[])inputShape.Clone(),
            offset == 0 ? new[] { OutputDepth, outH, outW } : new[] { inputShape[0], OutputDepth, outH, outW });
        return true;
    }

    /// <inheritdoc />
    protected override void ReconcileShapeOnlyResolution(Tensor<T> input)
    {
        // A topology-only walk can reach a convolution through an approximate sequential path,
        // while the real model routes a different branch or batch layout into it. No weights have
        // been allocated at that point, so bind the lazy convolution once to the first real tensor.
        // Explicitly-sized convolutions never carry shape-only provenance and remain strict.
        OnFirstForward(input);
    }

    /// <inheritdoc />
    protected override void EnsureInitialized()
    {
        if (_isInitialized) return;

        // Restored before the first forward: keep what arrived. Rule in LayerBase,
        // shapes from the [TrainableParameter(Shape = ...)] annotations.
        if (TryAdoptRestoredParameters())
        {
            _isInitialized = true;
            return;
        }

        // A convolution's WEIGHTS depend only on the channel counts and kernel size — the kernel is
        // [outputDepth, inputDepth/groups, k, k], with no height or width in it, exactly as in
        // PyTorch. So the input CHANNEL count is the whole precondition; spatial extent is not.
        // Requiring every axis (IsShapeResolved) instead forced a layer that already knew its
        // fan-in to wait for a forward pass before it could size weights it could have allocated at
        // construction. Callers that genuinely do not know the channel count still get the
        // LazyConv2d contract: run a Forward first.
        if (InputDepth <= 0)
        {
            throw new InvalidOperationException(
                "ConvolutionalLayer does not yet know its input channel count. " +
                "Run a Forward(input) before calling GetParameters / SetParameters / ParameterCount, " +
                $"or build it with {nameof(ConvolutionalLayer<T>)}<T>.{nameof(WithInputDepth)} when the " +
                "fan-in is known up front.");
        }

        lock (InitializationLock)
        {
            if (_isInitialized) return;

            // Activation caches stay EMPTY here. They are [Scratch]: Forward overwrites both with
            // correctly-sized tensors before anything reads them, and the reset/detach paths in this
            // same file already leave them as [0,0,0,0], so an empty placeholder is the established
            // state that the ParameterCount / Serialize logic reading _lastInput.Shape is written for.
            //
            // Allocating them at full spatial size here was not free. LayerCloning.InstallInto calls
            // ResolveFromShape on the clone, which runs EnsureInitialized for every conv child, so a
            // deep decoder allocated a full activation cache pair per child purely to discard it on
            // the next Forward -- measured as the OutOfMemoryException that VAEDecoder threw while
            // cloning, in a process that had constructed nothing else.

            // Allocate kernels and biases with proper shapes before initializing weights.
            // The lazy path sets _kernels to [0,0,0,0], so we must resize here.
            // Streaming-aware allocation: kernels are the dominant memory
            // contributor for vision backbones (e.g. ResNet50: 25M params,
            // largely conv kernels). When the parent network has engaged
            // streaming, route through AllocateLazyWeight so the pool
            // pre-evicts before the new GC byte[] lands. The non-streaming
            // path allocates kernels from the arena's PINNED tier (#1643):
            // lazy materialization can run inside a training step's active
            // TensorArena (first forward), and the old RentUninitialized
            // scratch path was reissued as transient activations by the next
            // Reset() — corrupting the kernels (eval Predict non-deterministic,
            // weights drifted). RentPinned survives Reset and degrades to a
            // plain heap Tensor<T> with no active arena; the one-time zero-fill
            // is overwritten by InitializeWeights() below.
            if (InputDepth % Groups != 0)
                throw new ArgumentException($"InputDepth ({InputDepth}) must be divisible by Groups ({Groups}).");
            if (OutputDepth % Groups != 0)
                throw new ArgumentException($"OutputDepth ({OutputDepth}) must be divisible by Groups ({Groups}).");
            // Depthwise collapses the kernel's in-channel dim to InputDepth/Groups (== 1 for depthwise).
            int[] kShape = [OutputDepth, KernelInChannels, KernelSize, KernelSize];
            int[] bShape = [OutputDepth];

            // Restore and parameter-buffer rebinding can install the final tensors before this
            // lazy layer sees its first input. In that state the tensors are authoritative: do not
            // replace checkpointed values merely because the initialization latch has not run.
            // DenseLayer and Conv3DLayer follow the same idempotent materialization contract.
            bool hasExpectedKernels =
                _kernels.Rank == 4 &&
                _kernels.Shape[0] == kShape[0] &&
                _kernels.Shape[1] == kShape[1] &&
                _kernels.Shape[2] == kShape[2] &&
                _kernels.Shape[3] == kShape[3];
            // A bias-free convolution's expected bias is the zero-length placeholder it was
            // constructed with, not an [OutputDepth] tensor that is never going to exist.
            bool hasExpectedBiases = UseBias
                ? _biases.Rank == 1 && _biases.Shape[0] == bShape[0]
                : _biases.Length == 0;

            if (hasExpectedKernels && hasExpectedBiases)
            {
                RegisterTrainableParameter(_kernels, PersistentTensorRole.Weights);
                if (UseBias) RegisterTrainableParameter(_biases, PersistentTensorRole.Biases);
                _isInitialized = true;
                return;
            }

            if (_kernels.Length > 0 || _biases.Length > 0)
            {
                throw new InvalidOperationException(
                    $"ConvolutionalLayer parameters do not conform to the resolved shape. " +
                    $"Expected kernels [{string.Join(", ", kShape)}] and biases [{OutputDepth}], " +
                    $"but received kernels [{string.Join(", ", _kernels.Shape.ToArray())}] and " +
                    $"biases [{string.Join(", ", _biases.Shape.ToArray())}].");
            }

            _kernels = AllocateLazyWeight(kShape, () => TensorAllocator.RentPinned<T>(kShape));
            _biases = UseBias ? AllocateLazyWeight(bShape) : new Tensor<T>([0]);

            // Initialize weights (fills _kernels and _biases with He-uniform values), unless a restore overwrites them next.
            if (!InitializationOverwrittenByRestore) InitializeWeights();

            // Register trainable parameters with the engine for GPU persistence
            RegisterTrainableParameter(_kernels, PersistentTensorRole.Weights);
            if (UseBias) RegisterTrainableParameter(_biases, PersistentTensorRole.Biases);

            _isInitialized = true;
        }
    }

    /// <inheritdoc />
    /// <remarks>The kernels and biases are the whole parameter vector and the layer draws nothing else.</remarks>
    private protected override bool RestoreOverwritesAllInitializedValues => true;

    private void InitializeWeights()
    {
        // Kaiming-uniform initialization: U(-bound, bound) where
        //   bound = gain * sqrt(3 / fanIn)
        // per He et al. 2015 §2.2 / PyTorch's nn.init.kaiming_uniform_.
        // The gain is the activation's variance-preservation factor —
        // sqrt(2) for ReLU, sqrt(2/(1+α²)) for LeakyReLU(α), 1.0 for
        // identity. Using the wrong gain on a deep network drives forward
        // variance and backward grad norms enough off-target to cause
        // single-step Adam explosions on small-batch training; e.g. a
        // 53-layer Conv→BN→LeakyReLU(0.2) pyramid (GraFPrint) initialized
        // with the ReLU gain has its first iteration push loss by orders
        // of magnitude.
        //
        // Init gain selection priority:
        //   1. Explicit nonlinearityForInit override (paper-faithful chains
        //      where the layer's own activation slot is identity but the
        //      eventual downstream nonlinearity is something else — Conv→BN→
        //      LeakyReLU is the canonical case).
        //   2. The layer's own ScalarActivation (when no override).
        // Per PyTorch nn.init: fan_in/fan_out divide channel counts by groups
        // (depthwise → fan_in = 1·K·K, not InputDepth·K·K).
        int fanIn = KernelInChannels * KernelSize * KernelSize;
        int fanOut = (OutputDepth / Groups) * KernelSize * KernelSize;
        if (InitializationStrategy is not null && !InitializationStrategy.IsLazy)
        {
            var strategy = RandomSeed.HasValue && InitializationStrategy is InitializationStrategyBase<T> strategyBase
                ? strategyBase.WithSeededRandom(RandomHelper.CreateSeededRandom(RandomSeed.Value))
                : InitializationStrategy;
            strategy.InitializeWeights(_kernels, fanIn, fanOut);
            strategy.InitializeBiases(_biases);
            return;
        }

        var gainActivation = _nonlinearityForInit ?? ScalarActivation;
        double bound = KaimingInitHelper.UniformBoundFor(fanIn, gainActivation);

        // Issue #350 v3: honor LayerBase<T>.RandomSeed (the per-layer-seed
        // mechanism wired by LayerHelper.Wire from architecture.RandomSeed)
        // so weight initialization is REPRODUCIBLE when the architecture
        // pins a seed. The parameterless `new SimdRandom()` form pulls
        // from `Environment.TickCount + Interlocked.Increment` and thus
        // hands every test invocation a DIFFERENT seed — under
        // CompiledTrainingPlan that means each invocation runs the same
        // forward/backward graph against a different initial weight state,
        // and the 53-layer GraFPrint pyramid amplifies the divergence into
        // ~order-of-magnitude per-run swings in final loss. Mirrors the
        // RandomSeed.HasValue gate already in EmbeddingLayer (line 448),
        // FeedForwardLayer (line 314), MultiHeadAttentionLayer (line 574).
        SimdRandom rng = RandomSeed.HasValue
            ? new SimdRandom(RandomSeed.Value)
            : new SimdRandom();
        var span = _kernels.Data.Span;
        int total = span.Length;
        if (total == 0)
        {
            // Zero-sized kernel tensor: no weights to fill, but still zero biases so
            // initialization behavior doesn't depend on tensor-constructor allocator
            // semantics.
            _biases.Fill(NumOps.Zero);
            return;
        }

        // Write via a temp array + array-level reinterpret so the SIMD-batched
        // xoshiro256** fill path still applies. See MultiHeadAttentionLayer for full
        // rationale (Span<T> can't be reinterpreted across generic T without a struct
        // constraint, which we don't have, and CreateSpan isn't on net471).
        // CHUNKED, like the generic branch below. A full-size temp array here cost a second copy of
        // every kernel: materializing a 512x512 VAE decoder allocated 479.9MB for 239.9MB of conv
        // weights, an exact 2.00x, and that transient doubling is what pushed the 339-layer clone
        // sweep into OutOfMemoryException. The buffer exists only so the SIMD-batched xoshiro256**
        // fill still applies, and a fixed-size chunk keeps that while making the allocation O(1) in
        // the kernel size instead of O(n). The RNG is drawn sequentially, so chunking yields the
        // same stream and the same weights, bit for bit.
        const int fillBatch = 4096;
        if (typeof(T) == typeof(double))
        {
            var buffer = new double[Math.Min(total, fillBatch)];
            var reinterpreted = System.Runtime.CompilerServices.Unsafe.As<double[], T[]>(ref buffer);
            int offset = 0;
            while (offset < total)
            {
                int chunk = Math.Min(buffer.Length, total - offset);
                rng.NextDoubles(buffer.AsSpan(0, chunk));
                for (int i = 0; i < chunk; i++)
                    buffer[i] = (buffer[i] * 2.0 - 1.0) * bound;
                reinterpreted.AsSpan(0, chunk).CopyTo(span.Slice(offset, chunk));
                offset += chunk;
            }
        }
        else if (typeof(T) == typeof(float))
        {
            var buffer = new float[Math.Min(total, fillBatch)];
            var reinterpreted = System.Runtime.CompilerServices.Unsafe.As<float[], T[]>(ref buffer);
            float boundF = (float)bound;
            int offset = 0;
            while (offset < total)
            {
                int chunk = Math.Min(buffer.Length, total - offset);
                rng.NextFloats(buffer.AsSpan(0, chunk));
                for (int i = 0; i < chunk; i++)
                    buffer[i] = (buffer[i] * 2f - 1f) * boundF;
                reinterpreted.AsSpan(0, chunk).CopyTo(span.Slice(offset, chunk));
                offset += chunk;
            }
        }
        else
        {
            const int batchSize = 4096;
            var tempBuf = new double[Math.Min(total, batchSize)];
            int offset = 0;
            while (offset < total)
            {
                int chunk = Math.Min(batchSize, total - offset);
                rng.NextDoubles(tempBuf.AsSpan(0, chunk));
                for (int j = 0; j < chunk; j++)
                    tempBuf[j] = (tempBuf[j] * 2.0 - 1.0) * bound;
                ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(tempBuf, 0, chunk), span.Slice(offset, chunk));
                offset += chunk;
            }
        }
        _kernels.MarkModified();

        _biases.Fill(NumOps.Zero);
    }

    /// <summary>
    /// Processes the input data through the convolutional layer.
    /// </summary>
    /// <param name="input">The input tensor to process, with shape [batchSize, inputDepth, height, width].</param>
    /// <returns>The output tensor after convolution and activation, with shape [batchSize, outputDepth, outputHeight, outputWidth].</returns>
    /// <remarks>
    /// <para>
    /// This method performs the forward pass of the convolutional layer. For each position of the kernel on the
    /// input data, it computes the element-wise product of the kernel weights and the corresponding input values,
    /// sums the results, adds the bias, and applies the activation function. The result is a tensor where each
    /// channel represents the activation of a different filter.
    /// </para>
    /// <para><b>For Beginners:</b> This method applies the pattern detectors to your input data.
    /// 
    /// During the forward pass:
    /// - Each pattern detector (kernel) slides across the input
    /// - At each position, it looks for its specific pattern
    /// - If it finds a match, it produces a high value in the output
    /// - The activation function then adjusts these values
    /// 
    /// Think of it like a series of spotlights scanning across your data,
    /// each one lighting up when it finds the pattern it's looking for.
    /// The result shows where each pattern was found in the input.
    /// </para>
    /// </remarks>
    /// <remarks>
    /// Overrides ForwardTraced rather than Forward so this layer is visible to graph tracing: the
    /// base's Forward records which tensor this call consumed and produced, which is how a model's
    /// real dataflow is recovered without the model declaring it. A layer that overrides Forward
    /// directly bypasses that recording and becomes a hole in the traced graph.
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // Shape-inference mode: resolve dims from the input and return a correctly-shaped
        // placeholder WITHOUT allocating the kernel or computing. Lets a model resolve all
        // layer shapes via its real forward topology as the single source of truth.
        if (IsInferringShapes) return ShapeInferenceOutput(input);

        // Resolve deferred shape (PyTorch LazyConv2d-style) and allocate weights on first call.
        EnsureInitializedFromInput(input);

        // Convolution weights are bound to channel counts, not to one image resolution. Callers
        // can legitimately materialize a lazy head from [C,1,1] for parameter initialization and
        // later execute it on [B,C,H,W]. Keep the reported spatial contract synchronized with the
        // real tensor while preserving the strict InputDepth check below. Without this, the
        // convolution computed the correct HxW result but continued reporting the materialization
        // probe's 1x1 extent to shape validation, serialization, and downstream layer sizing.
        int[] reportedInputShape = InputShape;
        int spatialShapeOffset = input.Rank == 4 ? 1 : 0;
        if ((input.Rank == 3 || input.Rank == 4)
            && reportedInputShape.Length == 3
            && reportedInputShape[0] == input.Shape[spatialShapeOffset]
            && (reportedInputShape[1] != input.Shape[spatialShapeOffset + 1]
                || reportedInputShape[2] != input.Shape[spatialShapeOffset + 2]))
        {
            OnFirstForward(input);
        }

        // Accept any rank and canonicalize to 4D [B, C, H, W]. The library's
        // design principle is rank-agnostic ops — a flat feature vector
        // (rank 1) and a batched feature vector (rank 2) are legitimate
        // conv inputs once we pad singleton spatial dims, which is the
        // standard interpretation used by PyTorch/Keras when a caller
        // feeds rank < 4 into a 2D conv (they treat H=W=1). Higher ranks
        // flatten leading dims into the batch axis.
        Tensor<T> input4D;
        _originalInputShape = input._shape;
        int rank = input.Shape.Length;

        if (rank == 1)
        {
            // [F] -> [1, F, 1, 1]: single-sample flat feature treated as C
            _addedBatchDimension = true;
            input4D = Engine.Reshape(input, [1, input.Shape[0], 1, 1]);
        }
        else if (rank == 2)
        {
            // [B, F] -> [B, F, 1, 1]: batch of flat features treated as C
            _addedBatchDimension = false;
            input4D = Engine.Reshape(input, [input.Shape[0], input.Shape[1], 1, 1]);
        }
        else if (rank == 3)
        {
            // 3D [C, H, W] -> 4D [1, C, H, W]
            _addedBatchDimension = true;
            input4D = Engine.Reshape(input, [1, input.Shape[0], input.Shape[1], input.Shape[2]]);
        }
        else if (rank == 4)
        {
            // 4D [B, C, H, W] - no reshaping needed
            _addedBatchDimension = false;
            input4D = input;
        }
        else
        {
            // Higher rank: flatten leading dimensions into batch
            _addedBatchDimension = false;
            int flatBatch = 1;
            for (int d = 0; d < rank - 3; d++)
                flatBatch *= input.Shape[d];
            input4D = Engine.Reshape(input, [flatBatch, input.Shape[rank - 3], input.Shape[rank - 2], input.Shape[rank - 1]]);
        }

        // Validate input channels
        int actualInputChannels = input4D.Shape[1];
        if (actualInputChannels != InputDepth)
        {
            throw new ArgumentException(
                $"Expected input depth {InputDepth}, but got {actualInputChannels}.");
        }

        // Pin _lastInput only when no tape is active. When a tape is active
        // the tape itself retains every intermediate needed by backward; the
        // layer-side _lastInput field would just double-root the activation
        // (Conv1a output at VGG paper-scale is 25.7 MB at fp64) and inflate
        // peak retained memory across the L-layer chain. Skip the assignment
        // in tape mode; use the local input4D directly for the conv ops.
        // Retain the backward-activation caches (_lastInput / _lastOutput) only when an
        // eager manual Backward will read them. The old `!tapeActive` test still cached
        // during inference (no tape), pinning the activation set and — inside the
        // denoise-loop arena — aliasing scratch recycled by the per-step Reset (#1668).
        // ShouldCacheForBackward is additionally false in eval mode and inside an
        // InferenceMode scope.
        if (ShouldCacheForBackward)
        {
            _lastInput = input4D;
        }
        else
        {
            // Empty-shape sentinel matches the ctor's initial state and lets
            // ParameterCount / Serialize logic that reads _lastInput.Shape continue
            // to work without an NRE. Reused statically to avoid per-forward allocation.
            _lastInput = Empty4DSentinel;
        }

        // === Convolution ===
        // Use CalculateOutputDimension here too so a forward call with smaller
        // spatial dims surfaces the same actionable "output would be <= 0"
        // exception the helper already produces, instead of failing deep inside
        // TensorAllocator with a non-positive shape.
        int outputHeight = CalculateOutputDimension(input4D.Shape[2], KernelSize, Stride, Padding);
        int outputWidth = CalculateOutputDimension(input4D.Shape[3], KernelSize, Stride, Padding);
        int batchSize_conv = input4D.Shape[0];

        // === Try FusedConv2D: Conv + Bias + Activation in single kernel ===
        // Eliminates 2 intermediate allocations and enables kernel-level optimization
        var fusedActivation = GetFusedActivationType();
        Tensor<T> result;
        if (IsDepthwise)
        {
            // #639: REAL depthwise convolution — each input channel convolved by its
            // own [1,K,K] kernel (kernel shape [C,1,K,K]), which is InputDepth× fewer
            // FLOPs than running it as a dense conv (the old behaviour — the dominant
            // cost in MobileNet/EfficientNet inverted-residual blocks). DepthwiseConv2D
            // is tape- AND GraphMode-differentiable, so bias-add + activation go through
            // the tape-tracked Engine ops and the backward (DepthwiseConv2DBackward)
            // flows automatically in both eager and compiled-plan training.
            var dw = Engine.DepthwiseConv2D(input4D, _kernels, new[] { Stride, Stride }, new[] { Padding, Padding });
            result = ApplyActivation(UseBias ? AddChannelBias(dw) : dw);
        }
        else if (Groups > 1)
        {
            // General grouped convolution (torch.nn.Conv2d groups): group g convolves input channels
            // [g*In/G, (g+1)*In/G) with kernels [g*Out/G, (g+1)*Out/G), whose in-channel dim is In/G. Narrow,
            // Conv2D and concatenation are all tape operations, so the backward follows from the forward.
            int inPerGroup = InputDepth / Groups, outPerGroup = OutputDepth / Groups;
            var parts = new Tensor<T>[Groups];
            for (int g = 0; g < Groups; g++)
            {
                var groupInput = Engine.TensorNarrow(input4D, 1, g * inPerGroup, inPerGroup);
                var groupKernels = Engine.TensorNarrow(_kernels, 0, g * outPerGroup, outPerGroup);
                parts[g] = Engine.Conv2D(groupInput, groupKernels, Stride, Padding, dilation: 1);
            }
            var grouped = Engine.TensorConcatenate(parts, 1);
            result = ApplyActivation(UseBias ? AddChannelBias(grouped) : grouped);
        }
        // ONE COMPUTATION, WHATEVER THE MODE.
        //
        // These routes used to be selected by whether a gradient tape happened to be recording, and
        // they did not compute the same function. Two defects followed.
        //
        // First, the tape/training route never called ApplyActivation. A convolution whose
        // activation the fused kernel does not cover -- ELU, Mish, Softplus, SELU, anything
        // vector-valued -- therefore TRAINED against its own pre-activation while inference applied
        // the activation correctly. Measured on a 3x3 layer: with Softplus or Mish, 256 of 256
        // outputs under a tape were the pre-activation, and applying the activation to them
        // reproduced the inference output exactly.
        //
        // Second, Conv2D and Conv2DInto do not agree for 3x3 stride 1, where one takes a Winograd
        // path (Lavin and Gray, CVPR 2016, which trades accuracy for speed): 1658 of 2048 outputs
        // differed, by up to 2.3e-4 relative, and against a float64 reference the INFERENCE route
        // was the less accurate of the two (rms 6.77e-08 against 5.13e-08).
        //
        // PyTorch draws the line the other way, and so do we now: recording gradients is orthogonal
        // to what is computed -- no_grad decides whether a graph is built, never the values.
        // Reference() below IS this layer's defined output. The faster routes are used only where
        // they have been shown to reproduce it exactly, or where the caller has explicitly asked for
        // speed over reproducibility via Reproducibility.
        else
        {
            bool tapeActive =
                AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsRecording<T>();

            // Conv2D and Conv2DInto have different platform winners in Tensors 0.129.4.
            // Linux CI makes Conv2D the MiDaS bottleneck, while the Winograd Conv2D path is
            // materially faster on Windows. Whichever kernel is selected must be canonical for
            // both tape and no-tape execution: Conv2DInto does not record its own backward edge,
            // so attach the same metadata CpuEngine.Conv2D records, including a lazy graph node.
            Tensor<T> TrackedConv2DInto()
            {
                const int dilation = 1;
                int[] expectedShape = [batchSize_conv, OutputDepth, outputHeight, outputWidth];

                object[] CreateBackwardState() =>
                [
                    new[] { Stride, Stride },
                    new[] { Padding, Padding },
                    new[] { dilation, dilation },
                ];

                if (AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive)
                {
                    var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.Current;
                    if (scope is null)
                        throw new InvalidOperationException("Active graph mode has no recording scope.");
                    var capturedInput = input4D;
                    var capturedKernel = _kernels;
                    int capturedStride = Stride;
                    int capturedPadding = Padding;
                    return scope.RecordBinary(
                        AiDotNet.Tensors.Engines.Compilation.LazyNodeType.Conv2D,
                        "Conv2D",
                        input4D,
                        _kernels,
                        expectedShape,
                        (engine, output) => engine.Conv2DInto(
                            output,
                            capturedInput,
                            capturedKernel,
                            capturedStride,
                            capturedPadding,
                            dilation),
                        AiDotNet.Tensors.Engines.Autodiff.BackwardFunctions<T>.Conv2DBackward,
                        CreateBackwardState());
                }

                var output = TensorAllocator.Rent<T>(expectedShape);
                Engine.Conv2DInto(output, input4D, _kernels, Stride, Padding, dilation);
                if (tapeActive)
                {
                    AiDotNet.Tensors.Engines.Autodiff.DifferentiableOps.RecordBinary(
                        "Conv2D",
                        output,
                        input4D,
                        _kernels,
                        AiDotNet.Tensors.Engines.Autodiff.BackwardFunctions<T>.Conv2DBackward,
                        CreateBackwardState());
                }

                return output;
            }

            bool preferConv2DInto =
                !System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(
                    System.Runtime.InteropServices.OSPlatform.Windows);

            Tensor<T> CanonicalConvolution()
            {
                // On non-Windows FusedConv2D calls the array overload, so its tape-aware reference
                // must use that exact overload too. Tensors 0.129.4 chooses a different 3x3 algorithm
                // for scalar Conv2D there. Windows keeps its materially faster scalar Winograd route.
                if (preferConv2DInto && UseBias)
                {
                    return Engine.Conv2D(
                        input4D,
                        _kernels,
                        [Stride, Stride],
                        [Padding, Padding],
                        [1, 1]);
                }

                return preferConv2DInto
                    ? TrackedConv2DInto()
                    : Engine.Conv2D(input4D, _kernels, Stride, Padding, dilation: 1);
            }

            // The reference and optimized routes share one convolution algorithm. Only the no-tape
            // optimized epilogue may differ, and exact mode still requires it to match bit for bit.
            Tensor<T> Reference()
            {
                var conv = CanonicalConvolution();
                var biased = UseBias ? AddChannelBias(conv) : conv;
                return ApplyActivation(biased);
            }

            // The fast routes use a fused kernel where one covers this activation, otherwise
            // the platform-selected canonical convolution with an in-place bias add. Training uses
            // Reference because the in-place bias/activation portion is intentionally not tape-tracked.
            Tensor<T> Optimized()
            {
                if (UseBias)
                {
                    // _biases travels as the rank-1 [C] vector. The engine's channel-bias
                    // primitive keeps that semantic shape through eager, tape, graph, and GPU paths.
                    var fused = Engine.FusedConv2D(input4D, _kernels, _biases,
                        Stride, Stride, Padding, Padding, 1, 1, fusedActivation);
                    return fusedActivation == FusedActivationType.None
                        ? ApplyActivation(fused)
                        : fused;
                }

                // Every invocation owns a distinct destination. Reusing a layer-held buffer would
                // change the function when one layer instance is called more than once in a graph:
                // the later call overwrites an earlier result that is still live (shared encoders,
                // recurrent blocks, Siamese networks, any caller retaining multiple outputs).
                var output = CanonicalConvolution();

                return ApplyActivation(output);
            }

            Tensor<T>? decided = null;
            bool useOptimized;

            if (tapeActive || IsTrainingMode)
            {
                // Not a numerical choice: the optimized in-place epilogue is invisible to the
                // tape and would silently produce a leaf with no complete gradient path.
                useOptimized = false;
            }
            else if (Reproducibility == NumericalReproducibility.Fast)
            {
                useOptimized = true;
            }
            else if (FinalVerdictFor(input4D) is { } final)
            {
                useOptimized = final.MatchesReference;
            }
            else if (AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive)
            {
                // A verification probe is an eager decision, not part of the user's graph.
                // Recording both candidates creates a dead branch whose output lifetime is still
                // owned by graph nodes; disposing the losing candidate can then release storage
                // that a later attention reshape consumes. An unverified exact-mode graph records
                // only the canonical route. A prior eager verdict, or explicit Fast mode above,
                // can still select the optimized route without adding a probe to the graph.
                useOptimized = false;
            }
            else if (IsZeroProbe(input4D))
            {
                useOptimized = false;
            }
            else
            {
                // Run both on the first real input at this shape and keep the fast route only
                // when it reproduces the reference bit for bit. AiDotNet.Tensors 0.129.7 unifies
                // the allocating and destination convolution paths, so the optimized route should
                // now pass this guard without sacrificing deterministic serialize/replay behavior.
                var referenceOnce = Reference();
                var optimizedOnce = Optimized();
                bool matchesReference = BitwiseEquals(referenceOnce, optimizedOnce);
                var verdict = VerdictFor(input4D);
                // A match is final; a mismatch is final only once it has repeated (see _optimizedVerdicts).
                if (matchesReference || ++verdict.MismatchProbes >= MaxVerificationProbes)
                {
                    verdict.IsFinal = true;
                    verdict.MatchesReference = matchesReference;
                }
                useOptimized = matchesReference;
                // TensorAllocator may have obtained either candidate from the active TensorArena's
                // wrapper ring. Do not Dispose the losing probe here: the arena retains that wrapper
                // and reissues it after the next training-step Reset, and a disposed wrapper then
                // carries released TensorStorage into an otherwise unrelated operation. The losing
                // candidate has no escaping reference and is reclaimed normally outside an arena;
                // inside an arena its backing storage is intentionally owned and recycled by the
                // arena itself.
                decided = matchesReference ? optimizedOnce : referenceOnce;
            }

            result = decided ?? (useOptimized ? Optimized() : Reference());
        }

        // Only retain _lastOutput when no tape is active. The tape holds
        // `result` as a node already; layer-side retention would double-root
        // the activation and inflate peak memory through the L-layer chain.
        // Keep the assignment alive on BOTH the training-no-tape and the
        // inference paths (the inference path is the common reader for
        // _lastOutput diagnostics; gating on IsTrainingMode kept it stale
        // for the entire inference branch). When the tape IS active, clear
        // the cache so a prior non-tape step's output can't keep its tensor
        // rooted in parallel with the tape's intermediates.
        if (ShouldCacheForBackward)
        {
            _lastOutput = result;
        }
        else
        {
            _lastOutput = Empty4DSentinel;
        }

        // Return with matching dimensions to preserve original tensor rank
        if (_originalInputShape != null && _originalInputShape.Length > 4)
        {
            // Restore original batch dimensions for higher-rank input
            var outputShape = new int[_originalInputShape.Length];
            for (int d = 0; d < _originalInputShape.Length - 3; d++)
                outputShape[d] = _originalInputShape[d];
            outputShape[_originalInputShape.Length - 3] = OutputDepth;
            outputShape[_originalInputShape.Length - 2] = result.Shape[2];
            outputShape[_originalInputShape.Length - 1] = result.Shape[3];
            return Engine.Reshape(result, outputShape);
        }
        if (_addedBatchDimension)
        {
            // Input was 3D [C, H, W], output should also be 3D [OutC, OutH, OutW]
            // Remove the batch dimension we added
            return Engine.Reshape(result, [OutputDepth, result.Shape[2], result.Shape[3]]);
        }

        return result;
    }

    /// <summary>
    /// Computes activation gradient for convolutional layer using GPU-resident backward operations.
    /// </summary>
    private Tensor<T> ComputeConvActivationGradientGpu(DirectGpuTensorEngine gpuEngine, Tensor<T> gradOutput, FusedActivationType activation)
    {
        // For convolutional layers, we need to reshape to 2D for activation backward, then reshape back
        // Most activations are element-wise, so we can flatten the tensor
        int totalElements = gradOutput.Length;
        var flat2DShape = new[] { totalElements, 1 };
        var flatGrad = gradOutput.Reshape(flat2DShape);
        var lastOutputGpu = _lastOutputGpu ?? throw new InvalidOperationException("_lastOutputGpu has not been initialized.");
        var flatOutput = lastOutputGpu.Reshape(flat2DShape);

        Tensor<T> flatResult = activation switch
        {
            FusedActivationType.ReLU => gpuEngine.ReluBackwardGpu<T>(flatGrad, flatOutput), // ReLU uses pre-activation, but we only have post-activation here
            FusedActivationType.Sigmoid => gpuEngine.SigmoidBackwardGpu<T>(flatGrad, flatOutput),
            FusedActivationType.Tanh => gpuEngine.TanhBackwardGpu<T>(flatGrad, flatOutput),
            FusedActivationType.GELU => gpuEngine.GeluBackwardGpu<T>(flatGrad, flatOutput),
            FusedActivationType.Swish => gpuEngine.SwishBackwardGpu<T>(flatGrad, flatOutput),
            FusedActivationType.LeakyReLU => gpuEngine.LeakyReluBackwardGpu<T>(flatGrad, flatOutput, 0.01f),
            _ => flatGrad
        };

        // Reshape back to 4D
        return flatResult.Reshape(gradOutput._shape);
    }

    private static readonly Tensor<T> Empty4DSentinel = new Tensor<T>([0, 0, 0, 0]);

    [AiDotNet.Attributes.Buffer]
    private Tensor<T>? _kernelsVelocity;
    [AiDotNet.Attributes.Buffer]
    private Tensor<T>? _biasesVelocity;

    /// <summary>
    /// Updates the layer's parameters (kernel weights and biases) using the specified learning rate.
    /// </summary>
    /// <param name="learningRate">The learning rate to use for the update.</param>
    /// <remarks>
    /// <para>
    /// This method updates the layer's parameters (kernel weights and biases) based on the gradients
    /// calculated during the backward pass. The learning rate controls the step size of the update,
    /// with a smaller learning rate resulting in smaller, more cautious updates.
    /// </para>
    /// <para><b>For Beginners:</b> This method applies the lessons learned during training.
    /// 
    /// When updating parameters:
    /// - The learning rate controls how big each adjustment is
    /// - Small learning rate = small, careful changes
    /// - Large learning rate = big, faster changes (but might overshoot)
    /// 
    /// Think of it like adjusting your position in a game:
    /// - If you're far from the target, you might take big steps
    /// - As you get closer, you take smaller, more precise steps
    /// 
    /// The learning rate helps balance between learning quickly and learning accurately.
    /// </para>
    /// </remarks>
    public override void UpdateParameters(T learningRate)
    {
        // A bias-free convolution legitimately has no bias gradient. Only a missing KERNEL
        // gradient means nothing has been computed yet.
        if (_kernelsGradient == null || (UseBias && _biasesGradient == null))
            return;

        if (DeviceKernelEngine is { } gpuEngine)
        {
            float lr = (float)NumOps.ToDouble(learningRate);

            // Initialize velocity tensors if needed (for SGD momentum, even if 0 here)
            if (_kernelsVelocity == null)
            {
                _kernelsVelocity = new Tensor<T>(_kernels._shape);
                _kernelsVelocity.Fill(NumOps.Zero);
                gpuEngine.RegisterPersistentTensor(_kernelsVelocity, PersistentTensorRole.OptimizerState);
            }
            if (UseBias && _biasesVelocity == null)
            {
                _biasesVelocity = new Tensor<T>(_biases._shape);
                _biasesVelocity.Fill(NumOps.Zero);
                gpuEngine.RegisterPersistentTensor(_biasesVelocity, PersistentTensorRole.OptimizerState);
            }

            // Perform GPU-resident SGD update
            // Momentum = 0, WeightDecay = 0 to match CPU implementation
            gpuEngine.SgdMomentumUpdateGpu(_kernels, _kernelsGradient, _kernelsVelocity, lr, 0.0f, 0.0f);
            if (UseBias && _biasesGradient is not null && _biasesVelocity is not null)
                gpuEngine.SgdMomentumUpdateGpu(_biases, _biasesGradient, _biasesVelocity, lr, 0.0f, 0.0f);
        }
        else
        {
            // CPU SGD using zero-allocation in-place SIMD ops to preserve tensor identity (cached references like _biasReshaped4D)
            LayerParameterUpdateHelper.SgdUpdateInPlace(_kernels, _kernelsGradient, learningRate, Engine);
            if (UseBias && _biasesGradient is not null)
            {
                LayerParameterUpdateHelper.SgdUpdateInPlace(_biases, _biasesGradient, learningRate, Engine);
            }
        }

        // Notify engine that parameters have changed (for GPU cache invalidation if needed)
        // Note: SgdMomentumUpdateGpu updates in-place on GPU, so cache is valid but CPU is stale.
        // We keep using GPU buffers for forward pass.
        if (DeviceKernelEngine is null)
        {
            Engine.InvalidatePersistentTensor(_kernels);
            Engine.InvalidatePersistentTensor(_biases);
        }
    }

    /// <summary>
    /// Gets all trainable parameters of the layer as a single vector.
    /// </summary>
    /// <returns>A vector containing all kernel weights and biases.</returns>
    /// <remarks>
    /// <para>
    /// This method extracts all trainable parameters (kernel weights and biases) from the layer
    /// and returns them as a single vector. This is useful for optimization algorithms that operate
    /// on all parameters at once, or for saving and loading model weights.
    /// </para>
    /// <para><b>For Beginners:</b> This method gathers all the learned values from the layer.
    /// 
    /// The parameters include:
    /// - All values from all pattern detectors (kernels)
    /// - All bias values
    ///
    /// These are combined into a single long list (vector), which can be used for:
    /// - Saving the model
    /// - Sharing parameters between layers
    /// - Advanced optimization techniques
    ///
    /// This provides access to all the "knowledge" the layer has learned.
    /// </para>
    /// </remarks>
    /// <inheritdoc />
    /// <remarks>
    /// A convolution has weights the moment its input depth is known, and cannot size them before
    /// that. <see cref="HasUninitializedParameters"/> reports the difference so callers never have
    /// to infer it from a count of zero.
    /// </remarks>
    public override bool HasUninitializedParameters => !_isInitialized && InputDepth <= 0;

    /// <summary>
    /// Clears the kernel and bias gradients along with the base layer's gradients.
    /// </summary>
    public override void ClearGradients()
    {
        base.ClearGradients();
        _kernelsGradient = null;
        _biasesGradient = null;
    }

    /// <summary>
    /// Resets the internal state of the layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method clears the cached input and output values from the most recent forward pass.
    /// This is useful when starting to process a new sequence or when implementing stateful layers.
    /// </para>
    /// <para><b>For Beginners:</b> This method clears the layer's memory to start fresh.
    /// 
    /// When resetting the state:
    /// - The layer forgets the last input it processed
    /// - It forgets the last output it produced
    /// 
    /// This is useful for:
    /// - Processing a new, unrelated set of data
    /// - Preventing information from one batch affecting another
    /// - Starting a new training episode
    /// 
    /// Think of it like wiping a whiteboard clean before starting a new calculation.
    /// </para>
    /// </remarks>
    public override void ResetState()
    {
        // Reset has no activations. Keep the same empty NCHW sentinels as
        // construction and taped forward. In particular, a depthwise layer
        // must not allocate two dense [out, in, k, k] buffers to forget a clip.
        _lastInput = new Tensor<T>([0, 0, 0, 0]);
        _lastOutput = new Tensor<T>([0, 0, 0, 0]);
        _addedBatchDimension = false;
        _lastOutputGpu = null;
    }


    /// <summary>
    /// Returns layer-specific metadata for serialization purposes.
    /// </summary>
    /// <returns>A dictionary of metadata key-value pairs including kernel size, stride, and padding.</returns>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["FilterSize"] = KernelSize.ToString();
        metadata["Stride"] = Stride.ToString();
        metadata["Padding"] = Padding.ToString();
        metadata["Groups"] = Groups.ToString(); // #639: depthwise marker — Clone/Deserialize must restore it
        metadata["BiasMode"] = _biasMode.ToString();

        // Serialize activation type so deserialization restores it correctly
        // (default is ReLU, but MobileNetV3 uses Identity)
        if (ScalarActivation is not null)
        {
            metadata["ScalarActivationType"] = ScalarActivation.GetType().AssemblyQualifiedName
                ?? ScalarActivation.GetType().FullName ?? string.Empty;
        }
        return metadata;
    }

    /// <summary>
    /// Releases resources used by this layer, including GPU tensor handles.
    /// </summary>
    /// <param name="disposing">True if called from Dispose(), false if called from finalizer.</param>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            // Release GPU handles for persistent tensors. base.Dispose
            // already Unregisters them; Invalidate evicts the GPU cache so
            // subsequent re-uploads see a clean slate (Unregister alone
            // doesn't free GPU device memory if the runtime is keeping a
            // pinned reference).
            Engine.InvalidatePersistentTensor(_kernels);
            Engine.InvalidatePersistentTensor(_biases);

            // Trainable-parameter pool returns (_kernels, _biases) are
            // handled by the auto-generated ReturnPooledParameters hook
            // invoked from LayerBase.Dispose(bool) — issue #1136 plan part 3.

            // Clear other managed resources (CPU)
            _kernelsGradient = null;
            _biasesGradient = null;
            _lastOutputGpu = null;
        }

        base.Dispose(disposing);
    }

    /// <inheritdoc />
    internal override long EstimateStructuralParameterCount(int inputChannelsOrFeatures, out int outputChannelsOrFeatures)
    {
        int cIn = InputDepth > 0 ? InputDepth : Math.Max(1, inputChannelsOrFeatures);
        int cOut = Math.Max(0, OutputDepth);
        int k = Math.Max(1, KernelSize);
        int groups = Math.Max(1, Groups);
        long cInPerGroup = Math.Max(1, cIn / groups);
        outputChannelsOrFeatures = cOut > 0 ? cOut : inputChannelsOrFeatures;
        return cInPerGroup * cOut * k * k + cOut;
    }
}

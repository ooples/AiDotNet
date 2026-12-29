using AiDotNet.Attributes;

namespace AiDotNet.ComputerVision.Segmentation.PointCloud;

/// <summary>
/// The Point Transformer V3 backbone (Wu et al., CVPR 2024), shared by <see cref="PointTransformerV3{T}"/>
/// and <see cref="Sonata{T}"/>: serialization, a sparse-convolution or linear stem, staged blocks of
/// serialized patch attention with xCPE, grid pooling between stages and, unless it is encoder-only,
/// a U-Net decoder of unpooling plus blocks.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// <b>Input</b>: <c>[points, width]</c> for one cloud or <c>[..., points, width]</c> for a batch of
/// equally sized clouds. The first three channels are the xyz coordinates in metres; the features
/// are the remaining channels, or every channel when coordinates are also features (Sonata feeds
/// coordinate, colour and normal). Grid coordinates are <c>floor((xyz - min) / gridSize)</c> per
/// cloud, as Pointcept's <c>GridSample</c> produces; the input is expected to be grid-sampled
/// already (one point per voxel), as in every PTv3 and Sonata configuration.
/// </para>
/// <para>
/// <b>Output</b>: one feature vector per input point, <c>[..., points, OutputChannels]</c>: the
/// decoder's finest stage, or, encoder-only, Sonata's feature up-casting of every stage concatenated
/// back to full resolution.
/// </para>
/// <para>
/// Only the features flow through <c>T</c>; grid coordinates, codes, orders, neighbour tables and
/// cluster maps are <see cref="int"/>/<see cref="long"/> and coordinates are <see cref="double"/>,
/// so a half-precision network never rounds an index.
/// </para>
/// <para>
/// <b>For Beginners:</b> This layer turns a point cloud into a feature vector for every point.
/// It sorts the points along space-filling curves so that nearby points sit next to each other,
/// lets each small group of neighbours attend to one another, and repeatedly merges neighbouring
/// points into coarser clouds to see larger regions.
/// </para>
/// </remarks>
[LayerCategory(LayerCategory.Transformer)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, HasTrainingMode = true, Cost = ComputeCost.High,
    TestInputShape = "1, 24, 9",
    TestConstructorArgs = "6, false, 0.05, new[] { 2 }, new[] { 1, 1 }, new[] { 8, 16 }, new[] { 2, 2 }, new[] { 16, 16 }, "
        + "new[] { 1 }, new[] { 8 }, new[] { 2 }, new[] { 16 }")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Length, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Length, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public sealed partial class PointTransformerV3Encoder<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputChannels;
    private readonly bool _coordinatesAsFeatures;
    private readonly double _gridSize;
    private readonly int[] _strides;
    private readonly int[] _encoderDepths;
    private readonly int[] _encoderChannels;
    private readonly int[] _encoderNumHeads;
    private readonly int[] _encoderPatchSizes;
    private readonly int[] _decoderDepths;
    private readonly int[] _decoderChannels;
    private readonly int[] _decoderNumHeads;
    private readonly int[] _decoderPatchSizes;
    private readonly double _mlpRatio;
    private readonly double _dropPathRate;
    private readonly bool _enableConditionalPositionalEncoding;
    private readonly bool _preNorm;
    private readonly bool _shuffleOrders;
    private readonly SpaceFillingCurveSet _serializationCurves;
    private readonly PointTransformerV3Revision _revision;
    private readonly bool _encoderOnly;
    private readonly bool _maskToken;
    private readonly int? _seed;

    private readonly PtContext<T> _ctx;
    private readonly ISpaceFillingCurve[] _curves;
    private readonly PtSubmanifoldConv<T>? _stemConv;
    private readonly PtLinear<T>? _stemLinear;
    private readonly PtNorm<T> _stemNorm;
    private readonly int _maskTokenSlot = -1;
    private readonly PointTransformerV3Pooling<T>[] _pooling;
    private readonly PointTransformerV3Block<T>[][] _encoderBlocks;
    private readonly PointTransformerV3Unpooling<T>[] _unpooling;
    private readonly PointTransformerV3Block<T>[][] _decoderBlocks;

    /// <summary>Creates a PTv3 backbone. Every argument left null takes the PTv3 m1 base value.</summary>
    /// <param name="inputChannels">Feature channels per point (6 in PTv3: colour and normal).</param>
    /// <param name="coordinatesAsFeatures">Whether the xyz channels are features too (Sonata: true).</param>
    /// <param name="gridSize">Voxel edge in metres (0.02).</param>
    /// <param name="strides">Pooling stride between stages (2, 2, 2, 2).</param>
    /// <param name="encoderDepths">Blocks per encoder stage (2, 2, 2, 6, 2).</param>
    /// <param name="encoderChannels">Channels per encoder stage (32, 64, 128, 256, 512).</param>
    /// <param name="encoderNumHeads">Heads per encoder stage (2, 4, 8, 16, 32).</param>
    /// <param name="encoderPatchSizes">Patch size per encoder stage (1024 each).</param>
    /// <param name="decoderDepths">Blocks per decoder stage, finest first (2, 2, 2, 2).</param>
    /// <param name="decoderChannels">Channels per decoder stage, finest first (64, 64, 128, 256).</param>
    /// <param name="decoderNumHeads">Heads per decoder stage (4, 4, 8, 16).</param>
    /// <param name="decoderPatchSizes">Patch size per decoder stage (1024 each).</param>
    /// <param name="mlpRatio">MLP hidden width over channels (4).</param>
    /// <param name="dropPathRate">Largest stochastic-depth rate, reached linearly by the last block (0.3).</param>
    /// <param name="enableConditionalPositionalEncoding">Whether each block starts with xCPE (true).</param>
    /// <param name="preNorm">Pre-norm blocks (true).</param>
    /// <param name="shuffleOrders">Whether training permutes the serialization orders after every pooling (true).</param>
    /// <param name="serializationCurves">The curves the blocks cycle through; null uses z, z-trans, hilbert, hilbert-trans.
    /// Saved by registered name, see <see cref="SpaceFillingCurveSet"/>.</param>
    /// <param name="revision">Which Pointcept backbone to build.</param>
    /// <param name="encoderOnly">Drop the decoder and up-cast the encoder features instead (Sonata).</param>
    /// <param name="maskToken">Learn a mask token for Sonata's masked views (m2 only).</param>
    /// <param name="seed">Initialisation seed, or null for a secure random one.</param>
    public PointTransformerV3Encoder(
        [LayerState] int inputChannels = 6,
        [LayerState] bool coordinatesAsFeatures = false,
        [LayerState] double gridSize = 0.02,
        [LayerState] int[]? strides = null,
        [LayerState] int[]? encoderDepths = null,
        [LayerState] int[]? encoderChannels = null,
        [LayerState] int[]? encoderNumHeads = null,
        [LayerState] int[]? encoderPatchSizes = null,
        [LayerState] int[]? decoderDepths = null,
        [LayerState] int[]? decoderChannels = null,
        [LayerState] int[]? decoderNumHeads = null,
        [LayerState] int[]? decoderPatchSizes = null,
        [LayerState] double mlpRatio = 4.0,
        [LayerState] double dropPathRate = 0.3,
        [LayerState] bool enableConditionalPositionalEncoding = true,
        [LayerState] bool preNorm = true,
        [LayerState] bool shuffleOrders = true,
        [LayerState] SpaceFillingCurveSet? serializationCurves = null,
        [LayerState] PointTransformerV3Revision revision = PointTransformerV3Revision.M1Base,
        [LayerState] bool encoderOnly = false,
        [LayerState] bool maskToken = false,
        [LayerState] int? seed = null)
        : base(new[] { InputWidth(inputChannels, coordinatesAsFeatures) },
            new[] { OutputWidth(encoderOnly, encoderChannels ?? DefaultEncoderChannels, decoderChannels ?? DefaultDecoderChannels) })
    {
        _inputChannels = inputChannels;
        _coordinatesAsFeatures = coordinatesAsFeatures;
        _gridSize = gridSize;
        // Every array is copied: the layer owns its configuration, so a caller editing the array it
        // passed (or reusing options for another model) cannot desynchronise the built network.
        _strides = Copy(strides) ?? new[] { 2, 2, 2, 2 };
        _encoderDepths = Copy(encoderDepths) ?? new[] { 2, 2, 2, 6, 2 };
        _encoderChannels = Copy(encoderChannels) ?? (int[])DefaultEncoderChannels.Clone();
        _encoderNumHeads = Copy(encoderNumHeads) ?? new[] { 2, 4, 8, 16, 32 };
        _encoderPatchSizes = Copy(encoderPatchSizes) ?? Repeat(1024, _encoderDepths.Length);
        _decoderDepths = Copy(decoderDepths) ?? new[] { 2, 2, 2, 2 };
        _decoderChannels = Copy(decoderChannels) ?? (int[])DefaultDecoderChannels.Clone();
        _decoderNumHeads = Copy(decoderNumHeads) ?? new[] { 4, 4, 8, 16 };
        _decoderPatchSizes = Copy(decoderPatchSizes) ?? Repeat(1024, _decoderDepths.Length);
        _mlpRatio = mlpRatio;
        _dropPathRate = dropPathRate;
        _enableConditionalPositionalEncoding = enableConditionalPositionalEncoding;
        _preNorm = preNorm;
        _shuffleOrders = shuffleOrders;
        _serializationCurves = serializationCurves ?? new SpaceFillingCurveSet();
        _revision = revision;
        _encoderOnly = encoderOnly;
        _maskToken = maskToken;
        _seed = seed;
        Validate();

        _curves = _serializationCurves.Curves.ToArray();

        var random = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom();
        bool m1 = revision == PointTransformerV3Revision.M1Base;
        _ctx = new PtContext<T>(random, truncatedNormalInit: !m1);

        int stages = _encoderDepths.Length;
        int c0 = _encoderChannels[0];
        if (m1)
        {
            // Embedding: SubMConv3d(in, C0, kernel_size=5, bias=False) -> BatchNorm1d -> GELU.
            _stemConv = new PtSubmanifoldConv<T>(_ctx, inputChannels, c0, 5, bias: false);
            _stemNorm = new PtBatchNorm<T>(_ctx, c0, "embedding.norm");
        }
        else
        {
            // Embedding: Linear(in, C0) -> LayerNorm -> GELU, then an optional mask token.
            _stemLinear = new PtLinear<T>(_ctx, inputChannels, c0);
            _stemNorm = new PtLayerNorm<T>(_ctx, c0);
            if (maskToken) _maskTokenSlot = _ctx.Add(new Tensor<T>(new[] { 1, c0 }), PersistentTensorRole.Embeddings);
        }

        var encoderDrop = Linspace(0.0, dropPathRate, Sum(_encoderDepths));
        _pooling = new PointTransformerV3Pooling<T>[stages - 1];
        _encoderBlocks = new PointTransformerV3Block<T>[stages][];
        int blockIndex = 0;
        for (int s = 0; s < stages; s++)
        {
            if (s > 0)
                _pooling[s - 1] = new PointTransformerV3Pooling<T>(_ctx, _encoderChannels[s - 1], _encoderChannels[s],
                    _strides[s - 1], revision, $"enc{s}.down");
            _encoderBlocks[s] = new PointTransformerV3Block<T>[_encoderDepths[s]];
            for (int i = 0; i < _encoderDepths[s]; i++)
            {
                _encoderBlocks[s][i] = new PointTransformerV3Block<T>(_ctx, _encoderChannels[s], _encoderNumHeads[s],
                    _encoderPatchSizes[s], mlpRatio, encoderDrop[blockIndex++], preNorm, i % _curves.Length,
                    enableConditionalPositionalEncoding);
            }
        }

        _unpooling = new PointTransformerV3Unpooling<T>[encoderOnly ? 0 : stages - 1];
        _decoderBlocks = new PointTransformerV3Block<T>[encoderOnly ? 0 : stages - 1][];
        if (!encoderOnly)
        {
            var decoderDrop = Linspace(0.0, dropPathRate, Sum(_decoderDepths));
            var widths = new int[stages];
            Array.Copy(_decoderChannels, widths, stages - 1);
            widths[stages - 1] = _encoderChannels[stages - 1];
            for (int s = stages - 2; s >= 0; s--)
            {
                int start = Sum(_decoderDepths, s);
                _unpooling[s] = new PointTransformerV3Unpooling<T>(_ctx, widths[s + 1], _encoderChannels[s], widths[s],
                    revision, $"dec{s}.up");
                _decoderBlocks[s] = new PointTransformerV3Block<T>[_decoderDepths[s]];
                for (int i = 0; i < _decoderDepths[s]; i++)
                {
                    // Pointcept reverses each decoder stage's slice of the drop-path schedule.
                    double rate = decoderDrop[start + _decoderDepths[s] - 1 - i];
                    _decoderBlocks[s][i] = new PointTransformerV3Block<T>(_ctx, widths[s], _decoderNumHeads[s],
                        _decoderPatchSizes[s], mlpRatio, rate, preNorm, i % _curves.Length,
                        enableConditionalPositionalEncoding);
                }
            }
        }

        for (int i = 0; i < _ctx.Created.Count; i++) RegisterTrainableParameter(_ctx.Created[i], _ctx.Roles[i]);
        foreach (var (tensor, name) in _ctx.Buffers) RegisterBuffer(tensor, name);
        _ctx.Live = GetTrainableParameters;
    }

    private static readonly int[] DefaultEncoderChannels = { 32, 64, 128, 256, 512 };
    private static readonly int[] DefaultDecoderChannels = { 64, 64, 128, 256 };

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>Feature channels per point the layer expects after the coordinates.</summary>
    public int InputChannels => _inputChannels;

    /// <summary>Width of the input's last axis: three coordinates plus the features, or just the features when they include the coordinates.</summary>
    public int InputWidthChannels => InputWidth(_inputChannels, _coordinatesAsFeatures);

    /// <summary>Feature channels per output point.</summary>
    public int OutputChannels => OutputWidth(_encoderOnly, _encoderChannels, _decoderChannels);

    /// <summary>Whether this backbone has no decoder (Sonata).</summary>
    public bool IsEncoderOnly => _encoderOnly;

    internal IReadOnlyList<int> EncoderChannels => _encoderChannels;

    internal int StageCount => _encoderDepths.Length;

    internal PointTransformerV3Revision Revision => _revision;

    internal PtContext<T> Context => _ctx;

    internal IReadOnlyList<ISpaceFillingCurve> Curves => _curves;

    internal PointTransformerV3Block<T> EncoderBlock(int stage, int index) => _encoderBlocks[stage][index];

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        var features = new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(OutputChannels));
        var points = new OutputAxisContract(TensorAxis.Length, AxisRelation.Same(TensorAxis.Length));
        return inputRank switch
        {
            2 => new[] { points, features },
            3 => new[] { new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), points, features },
            _ => null
        };
    }

    /// <inheritdoc />
    public override void ResetState()
    {
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (_stagedStep is { } staged && IsTrainingMode)
        {
            var shifts = ProjectionShifts();
            var features = ForwardPadded(staged.Cloud, shifts);
            var finest = _encoderOnly ? UpCastPadded(staged.Cloud, features, features.Length - 1) : DecodePadded(staged.Cloud, features, shifts);
            return Engine.Reshape(Engine.TensorIndexSelect(finest, staged.OutputRows, 0), staged.OutputShape);
        }

        var (level, leading, points, voxelInverse) = PrepareInput(input, IsTrainingMode);
        var output = ForwardLevel(level, IsTrainingMode);
        // Points that shared a voxel were encoded as that voxel; each one takes its voxel's features back.
        if (voxelInverse is not null) output = Engine.TensorIndexSelect(output, PtOps.Indices(voxelInverse), 0);
        var shape = new int[leading.Length + 2];
        Array.Copy(leading, shape, leading.Length);
        shape[leading.Length] = points;
        shape[leading.Length + 1] = OutputChannels;
        return Engine.Reshape(output, shape);
    }

    /// <summary>
    /// Computes the next training forward's geometry and draws before the step and hands them to it, padded to a bucket's
    /// capacities, so that the forward is one fixed graph a compiled plan can replay. Until the result is disposed, every
    /// training forward of this layer is a forward of <paramref name="input"/>.
    /// </summary>
    /// <remarks>
    /// The point count is padded as well when <paramref name="loss"/> is the point clouds' cross-entropy, whose mean counts
    /// labelled points only: a padded point has no label. Any other loss may read every row it is given, so its steps keep
    /// their point count, which is then part of the bucket's key.
    /// </remarks>
    internal AiDotNet.Training.StagedTrainingStep<T> StageTrainingStep(Tensor<T> input, Tensor<T> expected,
        ILossFunction<T> loss, int classes)
    {
        var (staged, leading, points) = StageInput(input);
        return Pad(input, expected, staged, leading, points, PaddableTargetWidth(expected, loss, leading, points, classes), classes);
    }

    /// <summary>
    /// The encoder of a network whose steps can be staged: it comes first and only dense layers follow. The staged rows
    /// include padded points, which a dense layer scores one by one; a layer that reads several points at once (batch
    /// normalization, attention) would take the padding into the real points' output.
    /// </summary>
    internal static PointTransformerV3Encoder<T>? StageableIn(IReadOnlyList<ILayer<T>> layers)
        => layers.Count > 0 && layers[0] is PointTransformerV3Encoder<T> encoder && layers.Skip(1).All(layer => layer is DenseLayer<T>)
            ? encoder
            : null;

    /// <summary>
    /// <see cref="StageTrainingStep"/> without a target, for an objective that is given the real points only: the point count
    /// is always padded, whatever that objective reads.
    /// </summary>
    internal AiDotNet.Training.StagedTrainingStep<T> StageForward(Tensor<T> input)
    {
        var (staged, leading, points) = StageInput(input);
        return Pad(input, null, staged, leading, points, 0, 0);
    }

    private StagedStep Pad(Tensor<T> input, Tensor<T>? expected, StagedPointCloud<T> staged, int[] leading, int points,
        int targetWidth, int classes)
    {
        int clouds = staged.BatchCount;
        bool pads = targetWidth > 0 || expected is null;
        var limits = new int[staged.Levels.Count * 2 + 1];
        for (int d = 0; d < limits.Length; d++) limits[d] = int.MaxValue;
        if (!pads) limits[0] = points;
        var capacities = StepBuckets.Select(new[] { clouds, pads ? 0 : points }, Prepend(points, staged.Sizes()), limits,
            Prepend(1, staged.SizeLimits(1)));
        int capacity = capacities[0];
        var cloud = new PaddedPointCloud<T>(staged, capacities, offset: 1, pointCapacity: capacity);
        var stagedInput = PointCloudLeaves.PadPoints(input, clouds, capacity, InputWidthChannels, NumOps.Zero,
            PointShape(leading, capacity, InputWidthChannels));
        var target = expected ?? stagedInput;
        if (expected is not null && pads)
        {
            var shape = expected.Shape.ToArray();
            shape[leading.Length] = capacity;
            // A class index outside the classes, or a row without any mass, is an unlabelled point.
            bool indices = targetWidth == 1 && classes > 1;
            target = PointCloudLeaves.PadPoints(expected, clouds, capacity, targetWidth,
                indices ? NumOps.FromDouble(-1) : NumOps.Zero, shape);
        }

        return new StagedStep(this, cloud, stagedInput, target, clouds, PointShape(leading, capacity, OutputChannels),
            PointShape(leading, points, OutputChannels));
    }

    // Values per point of a target whose padded points the loss leaves out, or 0 when it cannot be padded.
    private static int PaddableTargetWidth(Tensor<T> expected, ILossFunction<T> loss, int[] leading, int points, int classes)
    {
        int rank = leading.Length + 2;
        if (loss.GetType() != typeof(AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<T>)
            || loss is not AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<T> { ClassAxis: { } axis }
            || (axis != -1 && axis != rank - 1))
            return 0;
        if ((expected.Rank != rank && expected.Rank != rank - 1) || expected.Shape[leading.Length] != points) return 0;
        for (int i = 0; i < leading.Length; i++)
            if (expected.Shape[i] != leading[i]) return 0;
        int width = expected.Rank == rank ? expected.Shape[rank - 1] : 1;
        return width == classes || width == 1 ? width : 0;
    }

    private static int[] Prepend(int first, int[] rest)
    {
        var all = new int[rest.Length + 1];
        all[0] = first;
        rest.CopyTo(all, 1);
        return all;
    }

    private static int[] PointShape(int[] leading, int points, int channels)
    {
        var shape = new int[leading.Length + 2];
        leading.CopyTo(shape, 0);
        shape[leading.Length] = points;
        shape[leading.Length + 1] = channels;
        return shape;
    }

    /// <summary>The buckets of <see cref="StageTrainingStep"/>, with their hit and miss counts.</summary>
    internal PointCloudBuckets StepBuckets { get; } = new();

    private StagedStep? _stagedStep;

    private sealed class StagedStep : AiDotNet.Training.StagedTrainingStep<T>
    {
        private readonly PointTransformerV3Encoder<T> _owner;
        private readonly int _clouds;
        private readonly int[] _paddedShape;
        private readonly int[] _realShape;
        private StagedStep? _previous;

        internal StagedStep(PointTransformerV3Encoder<T> owner, PaddedPointCloud<T> cloud, Tensor<T> input, Tensor<T> expected,
            int clouds, int[] outputShape, int[] realShape)
            : base(input, expected)
        {
            _owner = owner;
            _clouds = clouds;
            _paddedShape = outputShape;
            _realShape = realShape;
            Cloud = cloud;
            OutputShape = outputShape;
            OutputRows = cloud.PointRows(0);
            _previous = owner._stagedStep;
            owner._stagedStep = this;
        }

        internal PaddedPointCloud<T> Cloud { get; }

        internal int[] OutputShape { get; private set; }

        /// <summary>The finest level's row of every output point.</summary>
        internal Tensor<int> OutputRows { get; private set; }

        internal override void UseRealShape()
        {
            OutputShape = _realShape;
            OutputRows = PointCloudLeaves.Rows(Cloud.RealPointRows(0));
        }

        internal override AiDotNet.Training.StagedTrainingStep<T> ResumeWithRealShape()
        {
            UseRealShape();
            _previous = _owner._stagedStep;
            _owner._stagedStep = this;
            return this;
        }

        internal override Tensor<T> RemovePadding(Tensor<T> output)
            => Resize(output, output.Shape.ToArray(), _paddedShape, _realShape);

        internal override Tensor<T> PadGradient(Tensor<T> gradient, Tensor<T> output)
            => Resize(gradient, output.Shape.ToArray(), _realShape, _paddedShape);

        // Copies each cloud's points between the two point counts; the layers above change only the last axis.
        private Tensor<T> Resize(Tensor<T> source, int[] shape, int[] from, int[] to)
        {
            int axis = to.Length - 2, width = shape[shape.Length - 1];
            if (shape.Length != to.Length || shape[axis] != _paddedShape[axis] || source.Length != _clouds * from[axis] * width)
                throw new InvalidOperationException("The model's output is not one row per point.");
            var values = source.ToArray();
            var resized = new T[_clouds * to[axis] * width];
            int points = Math.Min(from[axis], to[axis]);
            for (int c = 0; c < _clouds; c++)
                Array.Copy(values, c * from[axis] * width, resized, c * to[axis] * width, points * width);
            shape[axis] = to[axis];
            return new Tensor<T>(resized, shape);
        }

        public override void Dispose()
        {
            if (ReferenceEquals(_owner._stagedStep, this)) _owner._stagedStep = _previous;
        }
    }

    /// <summary>The training geometry and draws of <paramref name="input"/>, taken from the generator in the order the
    /// eager training forward takes them.</summary>
    internal (StagedPointCloud<T> Staged, int[] Leading, int Points) StageInput(Tensor<T> input)
    {
        using var arena = TensorArena.Suspend();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var (level, leading, points, voxelInverse) = PrepareInput(input, true);
        return (Stage(level, voxelInverse, voxelInverse?.Length ?? level.Count), leading, points);
    }

    /// <summary>The geometry of every level below <paramref name="level"/> and the drop-path factors of every block, drawn
    /// in the order of <see cref="Encode"/> and <see cref="Decode"/>.</summary>
    internal StagedPointCloud<T> Stage(PointCloudLevel<T> level, int[]? voxelInverse, int points)
    {
        using var arena = TensorArena.Suspend();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var levels = new List<PointCloudLevel<T>> { level };
        var encoderDraws = new PointCloudBlockDraws[_encoderBlocks.Length][];
        for (int s = 0; s < _encoderBlocks.Length; s++)
        {
            if (s > 0) levels.Add(_pooling[s - 1].Pool(levels[s - 1], _curves, _shuffleOrders, true));
            encoderDraws[s] = DrawBlocks(_encoderBlocks[s], levels[s].Count);
        }

        var decoderDraws = new PointCloudBlockDraws[_decoderBlocks.Length][];
        for (int s = _decoderBlocks.Length - 1; s >= 0; s--) decoderDraws[s] = DrawBlocks(_decoderBlocks[s], levels[s].Count);
        return new StagedPointCloud<T>(levels, encoderDraws, decoderDraws, voxelInverse, points);
    }

    private static PointCloudBlockDraws[] DrawBlocks(PointTransformerV3Block<T>[] blocks, int rows)
    {
        var draws = new PointCloudBlockDraws[blocks.Length];
        for (int i = 0; i < blocks.Length; i++) draws[i] = blocks[i].Draw(rows);
        return draws;
    }

    /// <summary>The embedding and every encoder stage on a padded cloud: each level's features, finest first.</summary>
    internal Tensor<T>[] ForwardPadded(PaddedPointCloud<T> cloud, Tensor<T>?[]? shifts = null)
    {
        var engine = Engine;
        var finest = cloud.Levels[0];
        var x = _stemConv is not null
            ? _stemConv.ForwardPadded(finest, cloud.Features)
            : (_stemLinear ?? throw new InvalidOperationException("The PTv3 stem was not built.")).Forward(cloud.Features);
        x = engine.TensorGELU(_stemNorm.ForwardPadded(x, finest));
        if (_maskTokenSlot >= 0 && cloud.Mask is not null && cloud.Keep is not null)
        {
            var shape = x.Shape.ToArray();
            x = engine.TensorAdd(
                engine.TensorMultiply(x, engine.TensorBroadcastTo(cloud.Keep, shape)),
                engine.TensorMultiply(engine.TensorBroadcastTo(_ctx[_maskTokenSlot], shape),
                    engine.TensorBroadcastTo(cloud.Mask, shape)));
        }

        var features = new Tensor<T>[_encoderBlocks.Length];
        for (int s = 0; s < _encoderBlocks.Length; s++)
        {
            if (s > 0) x = _pooling[s - 1].ForwardPadded(cloud.Levels[s], x, shifts?[s - 1]);
            for (int i = 0; i < _encoderBlocks[s].Length; i++)
                x = _encoderBlocks[s][i].ForwardPadded(cloud.Levels[s], x, cloud.EncoderDraws[s][i].Attention,
                    cloud.EncoderDraws[s][i].Mlp, deferBias: shifts?[s] is not null && i == _encoderBlocks[s].Length - 1);
            features[s] = x;
        }

        return features;
    }

    /// <summary><see cref="Decode"/> on a padded cloud.</summary>
    private Tensor<T> DecodePadded(PaddedPointCloud<T> cloud, Tensor<T>[] features, Tensor<T>?[]? shifts)
    {
        var x = features[features.Length - 1];
        for (int s = features.Length - 2; s >= 0; s--)
        {
            x = _unpooling[s].ForwardPadded(cloud.Levels[s + 1], x, cloud.Levels[s], features[s], shifts?[s]);
            for (int i = 0; i < _decoderBlocks[s].Length; i++)
                x = _decoderBlocks[s][i].ForwardPadded(cloud.Levels[s], x, cloud.DecoderDraws[s][i].Attention,
                    cloud.DecoderDraws[s][i].Mlp);
        }

        return x;
    }

    /// <summary><see cref="UpCast"/> on a padded cloud: the features of level <c>levels - 1 - steps</c>.</summary>
    internal Tensor<T> UpCastPadded(PaddedPointCloud<T> cloud, Tensor<T>[] features, int steps)
    {
        int level = features.Length - 1;
        var x = features[level];
        for (int i = 0; i < steps; i++, level--)
            x = Engine.TensorConcatenate(
                new[] { features[level - 1], Engine.TensorIndexSelect(x, cloud.Levels[level].ParentCells, 0) }, 1);
        return x;
    }

    /// <summary>The mask token, which only a masked view trains, or null without one.</summary>
    internal Tensor<T>? MaskToken => _maskTokenSlot >= 0 ? _ctx[_maskTokenSlot] : null;

    /// <summary>Runs the whole backbone on a prepared level and returns full-resolution features.</summary>
    internal Tensor<T> ForwardLevel(PointCloudLevel<T> level, bool training)
    {
        var shifts = training ? ProjectionShifts() : null;
        var levels = Encode(level, training, shifts);
        if (_encoderOnly) return UpCast(levels, levels.Count - 1).Features;
        return Decode(levels, training, shifts);
    }

    // On a pre-norm stage with no final stochastic depth, its last MLP adds one constant
    // offset to every point. Both consumers (pool and skip) project straight into batch
    // normalization, so carry the offset to each projection. An exposed encoder output,
    // the bottleneck and a post-norm or stochastic block must keep the original features.
    private Tensor<T>?[]? ProjectionShifts()
    {
        if (_encoderOnly || _revision != PointTransformerV3Revision.M1Base) return null;
        Tensor<T>?[]? shifts = null;
        for (int s = 0; s < _encoderBlocks.Length - 1; s++)
        {
            var blocks = _encoderBlocks[s];
            if (blocks.Length > 0 && blocks[blocks.Length - 1].SharedOutputBias is { } bias)
            {
                shifts ??= new Tensor<T>?[_encoderBlocks.Length];
                shifts[s] = bias;
            }
        }
        return shifts;
    }

    /// <summary>
    /// Splits <c>[..., points, width]</c> into the flattened features and the geometry of every cloud,
    /// grid-samples coordinates and serializes them.
    /// </summary>
    /// <remarks>
    /// PTv3 needs one point per voxel (Pointcept's <c>GridSample</c> transform runs before the model): serialization
    /// breaks equal-code ties by input row, so two raw points in one voxel were ordered, grouped into patches and
    /// convolved by their row order, and a point's logits changed when the rows were permuted. Points that share a
    /// voxel are therefore merged first - features and coordinates averaged, which no row order can change - and the
    /// voxels are listed in (cloud, x, y, z) order. <c>VoxelInverse</c> maps every input point to its voxel so the
    /// caller can carry voxel features back to all points; it is null when every point already has its own voxel,
    /// which leaves an already grid-sampled cloud exactly as it was.
    /// </remarks>
    internal (PointCloudLevel<T> Level, int[] Leading, int Points, int[]? VoxelInverse) PrepareInput(
        Tensor<T> input, bool training)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int width = InputWidthChannels;
        if (input.Rank < 2 || input.Shape[input.Rank - 1] != width)
            throw new ArgumentException(
                $"Expected [..., points, {width}] (xyz first), got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        int points = input.Shape[input.Rank - 2];
        var leading = new int[input.Rank - 2];
        int clouds = 1;
        for (int i = 0; i < leading.Length; i++)
        {
            leading[i] = input.Shape[i];
            clouds *= leading[i];
        }

        int total = clouds * points;
        var flat = Engine.Reshape(input, new[] { total, width });
        var coordinates = ReadCoordinates(flat.ToArray(), total, width);

        var features = _coordinatesAsFeatures
            ? flat
            : Engine.TensorSlice(flat, new[] { 0, 3 }, new[] { total, _inputChannels });
        var batch = new int[total];
        for (int i = 0; i < total; i++) batch[i] = i / Math.Max(1, points);

        var grid = GridCells(coordinates, batch, clouds);
        var voxelInverse = VoxelClusters(grid, batch, out var heads);
        if (voxelInverse is null)
            return (BuildLevel(features, coordinates, coordinates, batch, clouds, null, training, grid), leading, points, null);

        int voxels = heads.Length;
        var voxelFeatures = Engine.ScatterMean(features, PtOps.Indices(voxelInverse), out _, 0, voxels);
        var voxelCoordinates = new double[voxels * 3];
        var voxelCounts = new int[voxels];
        for (int i = 0; i < total; i++)
        {
            int v = voxelInverse[i];
            voxelCounts[v]++;
            for (int a = 0; a < 3; a++) voxelCoordinates[v * 3 + a] += coordinates[i * 3 + a];
        }

        var voxelGrid = new int[voxels * 3];
        var voxelBatch = new int[voxels];
        for (int v = 0; v < voxels; v++)
        {
            int head = heads[v];
            voxelBatch[v] = batch[head];
            for (int a = 0; a < 3; a++)
            {
                voxelCoordinates[v * 3 + a] /= voxelCounts[v];
                voxelGrid[v * 3 + a] = grid[head * 3 + a];
            }
        }

        var level = BuildLevel(voxelFeatures, voxelCoordinates, voxelCoordinates, voxelBatch, clouds, null, training,
            voxelGrid);
        return (level, leading, points, voxelInverse);
    }

    /// <summary>
    /// Groups points by (cloud, voxel). Returns each point's voxel index - voxels numbered in ascending
    /// (cloud, x, y, z) order, so the numbering does not depend on row order - and the first point of each voxel in
    /// <paramref name="heads"/>; returns null when no two points share a voxel.
    /// </summary>
    private static int[]? VoxelClusters(int[] grid, int[] batch, out int[] heads)
    {
        int count = batch.Length;
        var keys = new long[count];
        for (int i = 0; i < count; i++)
            keys[i] = ((long)batch[i] << 48) | ((long)grid[i * 3] << 32) | ((long)grid[i * 3 + 1] << 16) | (long)grid[i * 3 + 2];

        var sorted = PointSerialization.StableArgsort(keys);
        var cluster = new int[count];
        var headList = new List<int>(count);
        for (int j = 0; j < count; j++)
        {
            int point = sorted[j];
            if (j == 0 || keys[point] != keys[sorted[j - 1]]) headList.Add(point);
            cluster[point] = headList.Count - 1;
        }

        heads = headList.ToArray();
        return heads.Length == count ? null : cluster;
    }

    /// <summary>
    /// The voxel of every point: <c>floor((p - cloudMin) / gridSize)</c> per axis, relative to its own cloud's minimum.
    /// </summary>
    private int[] GridCells(double[] coordinates, int[] batch, int batchCount)
    {
        int count = batch.Length;
        var min = new double[batchCount * 3];
        for (int i = 0; i < min.Length; i++) min[i] = double.PositiveInfinity;
        for (int i = 0; i < count; i++)
        {
            for (int a = 0; a < 3; a++)
                min[batch[i] * 3 + a] = Math.Min(min[batch[i] * 3 + a], coordinates[i * 3 + a]);
        }

        var grid = new int[count * 3];
        for (int i = 0; i < count; i++)
        {
            for (int a = 0; a < 3; a++)
            {
                double cell = Math.Floor((coordinates[i * 3 + a] - min[batch[i] * 3 + a]) / _gridSize);
                if (cell > 65535)
                    throw new ArgumentException(
                        $"A cloud spans more than 65536 voxels of {_gridSize} m along one axis; use a larger grid size.");
                grid[i * 3 + a] = (int)cell;
            }
        }

        return grid;
    }

    /// <summary>
    /// Builds the full-resolution level: grid sampling coordinates (unless <paramref name="grid"/> already gives each
    /// point's voxel) and serializing them.
    /// </summary>
    internal PointCloudLevel<T> BuildLevel(Tensor<T> features, double[] coordinates, double[] originCoordinates,
        int[] batch, int batchCount, Tensor<T>? mask, bool training, int[]? grid = null)
    {
        grid ??= GridCells(coordinates, batch, batchCount);
        var serialization = PointSerialization.Serialize(grid, batch, PointSerialization.DepthFor(grid), _curves);
        if (_shuffleOrders && training) serialization = serialization.Permute(RandomPermutation(_ctx.Random, _curves.Length));
        return new PointCloudLevel<T>(features, coordinates, originCoordinates, grid, batch, batchCount, serialization)
        {
            Mask = mask
        };
    }

    /// <summary>The embedding and every encoder stage; returns the level of each stage, finest first.</summary>
    internal List<PointCloudLevel<T>> Encode(PointCloudLevel<T> level, bool training, Tensor<T>?[]? shifts = null)
    {
        var engine = Engine;
        Tensor<T> x = _stemConv is not null
            ? _stemConv.Forward(level, level.Features)
            : (_stemLinear ?? throw new InvalidOperationException("The PTv3 stem was not built.")).Forward(level.Features);
        x = engine.TensorGELU(_stemNorm.Forward(x, training));
        if (_maskTokenSlot >= 0 && level.Mask is not null)
        {
            // torch.where(mask, mask_token, feat), written as a blend so the token receives its gradient.
            var shape = x.Shape.ToArray();
            var mask = engine.TensorBroadcastTo(level.Mask, shape);
            var ones = new Tensor<T>(level.Mask.Shape.ToArray());
            ones.Fill(NumOps.One);
            var keep = engine.TensorBroadcastTo(engine.TensorSubtract(ones, level.Mask), shape);
            var token = engine.TensorBroadcastTo(_ctx[_maskTokenSlot], shape);
            x = engine.TensorAdd(engine.TensorMultiply(x, keep), engine.TensorMultiply(token, mask));
        }

        level.Features = x;
        var levels = new List<PointCloudLevel<T>> { level };
        var current = level;
        for (int s = 0; s < _encoderBlocks.Length; s++)
        {
            if (s > 0)
            {
                current = _pooling[s - 1].Forward(current, _curves, _shuffleOrders, training, shifts?[s - 1]);
                levels.Add(current);
            }

            for (int i = 0; i < _encoderBlocks[s].Length; i++)
                current.Features = _encoderBlocks[s][i].Forward(current, current.Features, training,
                    deferBias: shifts?[s] is not null && i == _encoderBlocks[s].Length - 1);
        }

        return levels;
    }

    /// <summary>The decoder: unpool into each finer stage and run its blocks.</summary>
    internal Tensor<T> Decode(List<PointCloudLevel<T>> levels, bool training, Tensor<T>?[]? shifts = null)
    {
        for (int s = levels.Count - 2; s >= 0; s--)
        {
            var target = levels[s];
            target.Features = _unpooling[s].Forward(levels[s + 1], target, training, shifts?[s]);
            foreach (var block in _decoderBlocks[s])
                target.Features = block.Forward(target, target.Features, training);
        }

        return levels[0].Features;
    }

    /// <summary>
    /// Sonata's feature up-casting: walks <paramref name="steps"/> poolings back up, concatenating
    /// each parent's features with its cell's coarse features (<c>cat([parent.feat, point.feat[inverse]])</c>).
    /// </summary>
    internal PointCloudLevel<T> UpCast(List<PointCloudLevel<T>> levels, int steps)
    {
        var current = levels[levels.Count - 1];
        for (int i = 0; i < steps; i++)
        {
            var parent = current.Parent ?? throw new InvalidOperationException("Cannot up-cast past full resolution.");
            var inverse = current.PoolingInverse ?? throw new InvalidOperationException("Missing pooling cluster map.");
            parent.Features = Engine.TensorConcatenate(
                new[] { parent.Features, Engine.TensorIndexSelect(current.Features, PtOps.Indices(inverse), 0) }, 1);
            current = parent;
        }

        return current;
    }

    internal static int[] RandomPermutation(Random random, int count)
    {
        var permutation = new int[count];
        for (int i = 0; i < count; i++) permutation[i] = i;
        for (int i = count - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (permutation[i], permutation[j]) = (permutation[j], permutation[i]);
        }

        return permutation;
    }

    private void Validate()
    {
        int stages = _encoderDepths.Length;
        if (stages < 1) throw new ArgumentException("At least one encoder stage is required.");
        if (_inputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(InputChannels), "Input channels must be positive.");
        if (_coordinatesAsFeatures && _inputChannels < 3)
            throw new ArgumentException("When coordinates are features the feature width must be at least 3.");
        if (!(_gridSize > 0) || double.IsInfinity(_gridSize)) throw new ArgumentException("Grid size must be positive and finite.");
        if (_encoderChannels.Length != stages || _encoderNumHeads.Length != stages || _encoderPatchSizes.Length != stages)
            throw new ArgumentException("Encoder depths, channels, heads and patch sizes must all have one entry per stage.");
        if (_strides.Length != stages - 1) throw new ArgumentException("There must be one pooling stride between each pair of stages.");
        foreach (int stride in _strides)
        {
            if (stride < 1) throw new ArgumentException("Pooling strides must be positive.");
            if (_revision == PointTransformerV3Revision.M1Base && (stride & (stride - 1)) != 0)
                throw new ArgumentException("PTv3 m1 pools by serialized code, so its strides must be powers of two.");
        }

        if (!_encoderOnly
            && (_decoderDepths.Length != stages - 1 || _decoderChannels.Length != stages - 1
                || _decoderNumHeads.Length != stages - 1 || _decoderPatchSizes.Length != stages - 1))
            throw new ArgumentException("Decoder depths, channels, heads and patch sizes need one entry per stage but the last.");
        if (!(_mlpRatio > 0) || double.IsInfinity(_mlpRatio)) throw new ArgumentException("The MLP ratio must be positive and finite.");
        if (!(_dropPathRate >= 0 && _dropPathRate < 1)) throw new ArgumentException("The drop-path rate must be in [0, 1).");
        if (_maskToken && _revision != PointTransformerV3Revision.M2Sonata)
            throw new ArgumentException("The mask token belongs to the Sonata (m2) embedding.");
    }

    private static int InputWidth(int inputChannels, bool coordinatesAsFeatures)
        => coordinatesAsFeatures ? inputChannels : inputChannels + 3;

    private static int OutputWidth(bool encoderOnly, int[] encoderChannels, int[] decoderChannels)
        => encoderOnly ? Sum(encoderChannels) : (decoderChannels.Length > 0 ? decoderChannels[0] : encoderChannels[0]);

    private static int Sum(int[] values, int count = -1)
    {
        int n = count < 0 ? values.Length : count, total = 0;
        for (int i = 0; i < n; i++) total += values[i];
        return total;
    }

    private static int[]? Copy(int[]? values) => values is null ? null : (int[])values.Clone();

    /// <summary>
    /// The xyz of every row, in double. A double tensor is read as is: routing it through float would
    /// merge voxels of a cloud far from the origin (float has a 0.125 m step at 2^20 m). Every other
    /// network type (float, half) is exactly representable in float, so the vectorised float span
    /// conversion is lossless for it.
    /// </summary>
    private double[] ReadCoordinates(T[] values, int total, int width)
    {
        var coordinates = new double[total * 3];
        if (values is double[] asDouble)
        {
            for (int i = 0; i < total; i++)
            {
                coordinates[i * 3] = asDouble[i * width];
                coordinates[i * 3 + 1] = asDouble[i * width + 1];
                coordinates[i * 3 + 2] = asDouble[i * width + 2];
            }

            return coordinates;
        }

        var asFloat = new float[values.Length];
        NumOps.ToFloatSpan(values, asFloat);
        for (int i = 0; i < total; i++)
        {
            coordinates[i * 3] = asFloat[i * width];
            coordinates[i * 3 + 1] = asFloat[i * width + 1];
            coordinates[i * 3 + 2] = asFloat[i * width + 2];
        }

        return coordinates;
    }

    private static int[] Repeat(int value, int count)
    {
        var result = new int[count];
        for (int i = 0; i < count; i++) result[i] = value;
        return result;
    }

    /// <summary><c>torch.linspace(start, end, count)</c>, computed in double.</summary>
    internal static double[] Linspace(double start, double end, int count)
    {
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = count == 1 ? start : start + (end - start) * i / (count - 1);
        return values;
    }
}

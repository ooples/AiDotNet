using System.Collections.Generic;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// A convolution or linear map with an equalized learning rate (Karras et al. 2018, section 4.1): the weights start at
/// N(0, 1) and are multiplied in every pass by He's constant for the layer. With a kernel of 0 it is a linear map.
/// </summary>
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class EqualizedMapLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputs;
    private readonly int _outputs;
    private readonly int _kernelSize;
    private readonly double _gain;
    private readonly bool _equalized;
    private readonly double _scale;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _weights;

    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _biases;

    public EqualizedMapLayer(
        [LayerState] int inputs,
        [LayerState] int outputs,
        [LayerState] int kernelSize,
        [LayerState] double gain,
        [LayerState] bool equalized)
        : base(kernelSize > 0 ? new[] { inputs, -1, -1 } : new[] { inputs }, kernelSize > 0 ? new[] { outputs, -1, -1 } : new[] { outputs })
    {
        _inputs = inputs;
        _outputs = outputs;
        _kernelSize = kernelSize;
        _gain = gain;
        _equalized = equalized;
        double deviation = gain / Math.Sqrt((double)inputs * Math.Max(1, kernelSize * kernelSize));
        _scale = equalized ? deviation : 1.0;
        InitializationStrategy = new NormalInitializationStrategy<T>(0.0, equalized ? 1.0 : deviation);

        _weights = new Tensor<T>(kernelSize > 0 ? new[] { outputs, inputs, kernelSize, kernelSize } : new[] { outputs, inputs });
        InitializeLayerWeights(_weights, inputs, outputs);
        RegisterTrainableParameter(_weights, PersistentTensorRole.Weights);
        _biases = new Tensor<T>(new[] { outputs });
        RegisterTrainableParameter(_biases, PersistentTensorRole.Biases);
    }

    public override bool SupportsTraining => true;

    // A linear weight is [outputs, inputs], unlike the library's dense layers.
    internal override int OutputChannelAxis(Tensor<T> parameter) => parameter.Shape.Length < 2 ? -1 : 0;

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (_kernelSize == 0)
            return inputRank == 2
                ? [new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), new(TensorAxis.Features, AxisRelation.Fixed(_outputs))]
                : null;
        if (inputRank != 4) return null;
        AxisRelation Spatial(TensorAxis axis) => _kernelSize % 2 == 1
            ? AxisRelation.Same(axis)
            : AxisRelation.Unknown($"An even kernel of {_kernelSize} takes {_kernelSize - 1} from the extent.");
        return
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(_outputs)),
            new(TensorAxis.Height, Spatial(TensorAxis.Height)),
            new(TensorAxis.Width, Spatial(TensorAxis.Width)),
        ];
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var weights = _equalized ? Engine.TensorMultiplyScalar(_weights, NumOps.FromDouble(_scale)) : _weights;
        // An odd kernel keeps the size; the discriminator's last, 4x4, one reads the whole map.
        return _kernelSize > 0
            ? Engine.TensorAdd(Engine.Conv2D(input, weights, stride: 1, padding: _kernelSize % 2 == 1 ? _kernelSize / 2 : 0, dilation: 1),
                Engine.Reshape(_biases, new[] { 1, _outputs, 1, 1 }))
            : Engine.TensorAdd(Engine.TensorMatMul(input, Engine.TensorTranspose(weights)), Engine.Reshape(_biases, new[] { 1, _outputs }));
    }

    public override void ResetState()
    {
    }
}

/// <summary>The sizes and pieces both networks of the progressive GAN share.</summary>
internal static class ProgressiveGanArchitecture
{
    internal const double Epsilon = 1e-8;

    internal static readonly double RectifierGain = Math.Sqrt(2.0);

    /// <summary>The width at a resolution level: the budget over the size of the map, up to the largest width (table 2).</summary>
    internal static int Width(int level, int largest, int budget) => Math.Max(1, Math.Min(largest, budget >> (level + 1)));

    /// <summary>Every position's features (or every row) divided by the root of their mean square (section 4.2).</summary>
    internal static Tensor<T> PixelNorm<T>(IEngine engine, Tensor<T> values)
    {
        var numbers = MathHelper.GetNumericOperations<T>();
        var power = engine.ReduceMean(engine.TensorMultiply(values, values), new[] { 1 }, keepDims: true);
        return engine.TensorDivide(values, engine.TensorSqrt(engine.TensorAddScalar(power, numbers.FromDouble(Epsilon))));
    }

    internal static Tensor<T> Halve<T>(IEngine engine, Tensor<T> maps) => engine.AvgPool2D(maps, poolSize: 2, stride: 2, padding: 0);

    /// <summary>from + alpha * (to - from), with alpha a tensor of one value.</summary>
    internal static Tensor<T> Blend<T>(IEngine engine, Tensor<T> from, Tensor<T> to, Tensor<T> alpha)
        => engine.TensorAdd(from, engine.TensorMultiply(engine.TensorSubtract(to, from), engine.Reshape(alpha, new[] { 1, 1, 1, 1 })));
}

/// <summary>
/// The generator of the progressive GAN (Karras et al. 2018, table 2), with the layers of every resolution from the start.
/// </summary>
/// <remarks>
/// Only the layers up to <see cref="Level"/> run. Its images always have the final size: a smaller level's are enlarged by
/// repeating pixels.
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class ProgressiveGeneratorBody<T> : LayerBase<T>, IShapeContract
{
    private readonly int _latentSize;
    private readonly int _imageChannels;
    private readonly int _maxLevel;
    private readonly int _largestWidth;
    private readonly int _channelBudget;
    private readonly double _leakySlope;
    private readonly bool _pixelNormalization;
    private readonly bool _normalizeLatent;
    private readonly bool _equalized;

    // Two per level: the projection and a convolution at 4x4, two convolutions at every larger size.
    private readonly EqualizedMapLayer<T>[] _maps;
    private readonly EqualizedMapLayer<T>[] _toImage;

    public ProgressiveGeneratorBody(
        [LayerState] int latentSize,
        [LayerState] int imageChannels,
        [LayerState] int maxLevel,
        [LayerState] int largestWidth,
        [LayerState] int channelBudget,
        [LayerState] double leakySlope,
        [LayerState] bool pixelNormalization,
        [LayerState] bool normalizeLatent,
        [LayerState] bool equalized)
        : base(new[] { latentSize }, new[] { imageChannels, 4 << maxLevel, 4 << maxLevel })
    {
        _latentSize = latentSize;
        _imageChannels = imageChannels;
        _maxLevel = maxLevel;
        _largestWidth = largestWidth;
        _channelBudget = channelBudget;
        _leakySlope = leakySlope;
        _pixelNormalization = pixelNormalization;
        _normalizeLatent = normalizeLatent;
        _equalized = equalized;

        EqualizedMapLayer<T> Map(int inputs, int outputs, int kernel, double gain)
        {
            var map = new EqualizedMapLayer<T>(inputs, outputs, kernel, gain, equalized);
            RegisterSubLayer(map);
            return map;
        }

        int Width(int level) => ProgressiveGanArchitecture.Width(level, largestWidth, channelBudget);
        double gain = ProgressiveGanArchitecture.RectifierGain;
        _maps = new EqualizedMapLayer<T>[2 * (maxLevel + 1)];
        _toImage = new EqualizedMapLayer<T>[maxLevel + 1];
        for (int level = 0; level <= maxLevel; level++)
        {
            _maps[2 * level] = level == 0 ? Map(latentSize, 16 * Width(0), 0, gain) : Map(Width(level - 1), Width(level), 3, gain);
            _maps[2 * level + 1] = Map(Width(level), Width(level), 3, gain);
            _toImage[level] = Map(Width(level), imageChannels, 1, 1.0);
        }
    }

    public override bool SupportsTraining => true;

    /// <summary>The level whose layers run last: images of 4 * 2^level pixels.</summary>
    [Scratch]
    internal int Level { get; set; }

    /// <summary>How far that level has faded in, from 0 to 1.</summary>
    [Scratch]
    internal double Alpha { get; set; } = 1.0;

    internal override string? CompiledInferenceGraphBreakReason => "The level the network has grown to decides which layers run.";

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank == 2
            ? [new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
               new(TensorAxis.Channels, AxisRelation.Fixed(_imageChannels)),
               new(TensorAxis.Height, AxisRelation.Fixed(4 << _maxLevel)),
               new(TensorAxis.Width, AxisRelation.Fixed(4 << _maxLevel))]
            : null;

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var alpha = new Tensor<T>(new[] { 1 });
        Engine.TensorFill(alpha, NumOps.FromDouble(Alpha));
        var rows = input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Length }) : input;
        var images = Generate(rows, alpha, Level, fading: Alpha < 1.0);
        int enlarge = 1 << (_maxLevel - Level);
        if (enlarge > 1) images = Engine.Upsample(images, enlarge, enlarge);
        return input.Rank == 1 ? Engine.Reshape(images, new[] { images.Shape[1], images.Shape[2], images.Shape[3] }) : images;
    }

    /// <summary>Images of the given level's own size.</summary>
    internal Tensor<T> Generate(Tensor<T> latent, Tensor<T> alpha, int level, bool fading)
    {
        if (latent.Rank != 2 || latent.Shape[1] != _latentSize)
            throw new ArgumentException(
                $"The generator takes [batch, {_latentSize}]; got [{string.Join(", ", latent._shape)}].", nameof(latent));
        if (_normalizeLatent) latent = ProgressiveGanArchitecture.PixelNorm(Engine, latent);
        var projected = _maps[0].Forward(latent);
        var maps = Engine.Reshape(projected, new[] { latent.Shape[0], projected.Shape[1] / 16, 4, 4 });
        maps = Activate(_maps[1].Forward(Activate(maps)));
        Tensor<T>? before = null;
        for (int i = 1; i <= level; i++)
        {
            if (i == level && fading) before = maps;
            maps = Activate(_maps[2 * i].Forward(Engine.Upsample(maps, 2, 2)));
            maps = Activate(_maps[2 * i + 1].Forward(maps));
        }

        var images = _toImage[level].Forward(maps);
        return before is null
            ? images
            : ProgressiveGanArchitecture.Blend(Engine, Engine.Upsample(_toImage[level - 1].Forward(before), 2, 2), images, alpha);
    }

    private Tensor<T> Activate(Tensor<T> maps)
    {
        var active = Engine.LeakyReLU(maps, NumOps.FromDouble(_leakySlope));
        return _pixelNormalization ? ProgressiveGanArchitecture.PixelNorm(Engine, active) : active;
    }

    public override void ResetState()
    {
    }
}

/// <summary>
/// The discriminator of the progressive GAN (Karras et al. 2018, table 2), with the layers of every resolution from the start.
/// </summary>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class ProgressiveDiscriminatorBody<T> : LayerBase<T>, IShapeContract
{
    private readonly int _imageChannels;
    private readonly int _maxLevel;
    private readonly int _largestWidth;
    private readonly int _channelBudget;
    private readonly double _leakySlope;
    private readonly int _statisticGroupSize;
    private readonly bool _minibatchStatistic;
    private readonly bool _equalized;

    private readonly EqualizedMapLayer<T>[] _fromImage;

    // Two per level: two convolutions, the second one to the next smaller level's width; at 4x4 the second reads the whole map.
    private readonly EqualizedMapLayer<T>[] _maps;
    private readonly EqualizedMapLayer<T> _score;

    public ProgressiveDiscriminatorBody(
        [LayerState] int imageChannels,
        [LayerState] int maxLevel,
        [LayerState] int largestWidth,
        [LayerState] int channelBudget,
        [LayerState] double leakySlope,
        [LayerState] bool minibatchStatistic,
        [LayerState] int statisticGroupSize,
        [LayerState] bool equalized)
        : base(new[] { imageChannels, 4 << maxLevel, 4 << maxLevel }, new[] { 1 })
    {
        _imageChannels = imageChannels;
        _maxLevel = maxLevel;
        _largestWidth = largestWidth;
        _channelBudget = channelBudget;
        _leakySlope = leakySlope;
        _minibatchStatistic = minibatchStatistic;
        _statisticGroupSize = statisticGroupSize;
        _equalized = equalized;

        EqualizedMapLayer<T> Map(int inputs, int outputs, int kernel, double gain)
        {
            var map = new EqualizedMapLayer<T>(inputs, outputs, kernel, gain, equalized);
            RegisterSubLayer(map);
            return map;
        }

        int Width(int level) => ProgressiveGanArchitecture.Width(level, largestWidth, channelBudget);
        double gain = ProgressiveGanArchitecture.RectifierGain;
        _fromImage = new EqualizedMapLayer<T>[maxLevel + 1];
        _maps = new EqualizedMapLayer<T>[2 * (maxLevel + 1)];
        for (int level = 0; level <= maxLevel; level++)
        {
            _fromImage[level] = Map(imageChannels, Width(level), 1, gain);
            _maps[2 * level] = Map(Width(level) + (level == 0 && minibatchStatistic ? 1 : 0), Width(level), 3, gain);
            _maps[2 * level + 1] = level == 0 ? Map(Width(0), Width(0), 4, gain) : Map(Width(level), Width(level - 1), 3, gain);
        }

        _score = Map(Width(0), 1, 0, 1.0);
    }

    public override bool SupportsTraining => true;

    /// <summary>The level whose layers run first: images of 4 * 2^level pixels.</summary>
    [Scratch]
    internal int Level { get; set; }

    /// <summary>How far that level has faded in, from 0 to 1.</summary>
    [Scratch]
    internal double Alpha { get; set; } = 1.0;

    internal override string? CompiledInferenceGraphBreakReason => "The level the network has grown to decides which layers run.";

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank == 4
            ? [new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), new(TensorAxis.Features, AxisRelation.Fixed(1))]
            : null;

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var alpha = new Tensor<T>(new[] { 1 });
        Engine.TensorFill(alpha, NumOps.FromDouble(Alpha));
        var images = input.Rank == 3 ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] }) : input;
        int size = 4 << _maxLevel;
        if (images.Rank != 4 || images.Shape[1] != _imageChannels || images.Shape[2] != size || images.Shape[3] != size)
            throw new ArgumentException(
                $"The discriminator takes [batch, {_imageChannels}, {size}, {size}]; got [{string.Join(", ", input._shape)}].", nameof(input));
        return Score(Shrink(images, _maxLevel - Level), alpha, Level, fading: Alpha < 1.0, null);
    }

    /// <summary>Images halved the given number of times.</summary>
    internal Tensor<T> Shrink(Tensor<T> images, int times)
    {
        for (int i = 0; i < times; i++) images = ProgressiveGanArchitecture.Halve(Engine, images);
        return images;
    }

    /// <summary>The scores of images of the given level's own size; <paramref name="features"/> receives the maps of every level.</summary>
    internal Tensor<T> Score(Tensor<T> images, Tensor<T> alpha, int level, bool fading, List<Tensor<T>>? features)
    {
        int batch = images.Shape[0];
        var maps = Activate(_fromImage[level].Forward(images));
        for (int i = level; i > 0; i--)
        {
            maps = Activate(_maps[2 * i].Forward(maps));
            maps = ProgressiveGanArchitecture.Halve(Engine, Activate(_maps[2 * i + 1].Forward(maps)));
            if (i == level && fading)
                maps = ProgressiveGanArchitecture.Blend(Engine,
                    Activate(_fromImage[level - 1].Forward(ProgressiveGanArchitecture.Halve(Engine, images))), maps, alpha);
            features?.Add(maps);
        }

        if (_minibatchStatistic) maps = WithMinibatchStatistic(maps);
        maps = Activate(_maps[0].Forward(maps));
        features?.Add(maps);
        var activated = Activate(_maps[1].Forward(maps));
        return _score.Forward(Engine.Reshape(activated, new[] { batch, activated.Length / batch }));
    }

    // Section 3: the standard deviation of every value over the batch (or over groups of it), averaged to one number and
    // appended as a constant feature map.
    private Tensor<T> WithMinibatchStatistic(Tensor<T> maps)
    {
        int batch = maps.Shape[0], channels = maps.Shape[1], height = maps.Shape[2], width = maps.Shape[3];
        int group = _statisticGroupSize > 0 && batch % _statisticGroupSize == 0 ? _statisticGroupSize : batch;
        int groups = batch / group;
        var grouped = Engine.Reshape(maps, new[] { group, groups, channels * height * width });
        var centred = Engine.TensorSubtract(grouped, Engine.ReduceMean(grouped, new[] { 0 }, keepDims: true));
        var variance = Engine.ReduceMean(Engine.TensorMultiply(centred, centred), new[] { 0 }, keepDims: true);
        var deviation = Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(ProgressiveGanArchitecture.Epsilon)));
        var statistic = Engine.ReduceMean(deviation, new[] { 2 }, keepDims: true);
        var plane = Engine.Reshape(Engine.TensorBroadcastTo(statistic, new[] { group, groups, height * width }), new[] { batch, 1, height, width });
        return Engine.TensorConcatenate(new[] { maps, plane }, 1);
    }

    private Tensor<T> Activate(Tensor<T> maps) => Engine.LeakyReLU(maps, NumOps.FromDouble(_leakySlope));

    public override void ResetState()
    {
    }
}

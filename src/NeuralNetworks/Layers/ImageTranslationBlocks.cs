using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// A transposed convolution with an output padding and an optional bias, linear like PyTorch's <c>ConvTranspose2d</c>:
/// <c>size = (in - 1) * stride - 2 * padding + kernel + outputPadding</c>.
/// </summary>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class ImageUpsamplingLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputChannels;
    private readonly int _outputChannels;
    private readonly int _kernelSize;
    private readonly int _stride;
    private readonly int _padding;
    private readonly int _outputPadding;
    private readonly bool _useBias;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _kernels;

    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _biases;

    public ImageUpsamplingLayer(
        [LayerState] int inputChannels,
        [LayerState] int outputChannels,
        [LayerState] int kernelSize,
        [LayerState] int stride,
        [LayerState] int padding,
        [LayerState] int outputPadding,
        [LayerState] bool useBias,
        IInitializationStrategy<T>? initializationStrategy = null)
        : base(new[] { inputChannels, -1, -1 }, new[] { outputChannels, -1, -1 })
    {
        _inputChannels = inputChannels;
        _outputChannels = outputChannels;
        _kernelSize = kernelSize;
        _stride = stride;
        _padding = padding;
        _outputPadding = outputPadding;
        _useBias = useBias;
        InitializationStrategy = initializationStrategy;

        _kernels = new Tensor<T>(new[] { inputChannels, outputChannels, kernelSize, kernelSize });
        // PyTorch counts a transposed convolution's fan-in over the second axis of its weight.
        int receptiveField = kernelSize * kernelSize;
        InitializeLayerWeights(_kernels, outputChannels * receptiveField, inputChannels * receptiveField);
        RegisterTrainableParameter(_kernels, PersistentTensorRole.Weights);
        _biases = new Tensor<T>(new[] { useBias ? outputChannels : 0 });
        if (useBias) RegisterTrainableParameter(_biases, PersistentTensorRole.Biases);
    }

    public override bool SupportsTraining => true;

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 4) return null;
        int offset = _kernelSize + _outputPadding - _stride - 2 * _padding;
        AxisRelation Spatial(TensorAxis axis) => offset == 0
            ? AxisRelation.Scaled(axis, _stride)
            : AxisRelation.Unknown($"The transposed convolution's extent is in*{_stride} + {offset}.");
        return
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(_outputChannels)),
            new(TensorAxis.Height, Spatial(TensorAxis.Height)),
            new(TensorAxis.Width, Spatial(TensorAxis.Width)),
        ];
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
        => Engine.FusedConvTranspose2D(input, _kernels, _useBias ? _biases : null, _stride, _stride, _padding, _padding,
            _outputPadding, _outputPadding, FusedActivationType.None);

    public override void ResetState()
    {
    }
}

/// <summary>The construction rules the image-translation networks share (Isola et al. 2017, Zhu et al. 2017).</summary>
internal static class ImageTranslationArchitecture
{
    /// <summary>
    /// Whether a convolution in front of the normalization has a bias. The reference implementation gives it one in front
    /// of instance normalization only, also when there is no normalization at all.
    /// </summary>
    internal static bool UsesBias(ImageTranslationNormalization normalization)
        => normalization == ImageTranslationNormalization.Instance;

    internal static ConvolutionalLayer<T> Convolution<T>(int input, int output, int kernel, int stride, int padding,
        bool useBias, IInitializationStrategy<T> initialization)
        => ConvolutionalLayer<T>.WithInputDepth(input, output, kernel, stride, padding,
            initializationStrategy: initialization, biasMode: useBias ? BiasMode.Always : BiasMode.Never);

    /// <summary>The normalization of <paramref name="channels"/> channels, or null when the network has none.</summary>
    internal static LayerBase<T>? Normalize<T>(int channels, ImageTranslationNormalization normalization,
        double initializationGain, int? seed)
    {
        if (normalization == ImageTranslationNormalization.None) return null;
        if (normalization == ImageTranslationNormalization.Instance)
            return new InstanceNormalizationLayer<T>(channels, 1e-5, affine: false);

        // networks.py, init_weights: the scale of a batch normalization starts at N(1, gain), its shift at 0.
        var layer = new BatchNormalizationLayer<T>(channels, 1e-5, 0.9);
        if (initializationGain > 0.0)
        {
            InitializationStrategyBase<T> scale = new NormalInitializationStrategy<T>(1.0, initializationGain);
            var strategy = seed is { } value ? scale.WithSeededRandom(RandomHelper.CreateSeededRandom(unchecked(value * 31 + channels))) : scale;
            strategy.InitializeWeights(layer.GetGamma(), channels, channels);
        }

        return layer;
    }

    internal static IInitializationStrategy<T> Initialization<T>(ImageTranslationInitialization kind, double gain)
        => kind == ImageTranslationInitialization.Normal && gain > 0.0
            ? new NormalInitializationStrategy<T>(0.0, gain)
            : new ImageTranslationWeightInitialization<T>(kind, gain);

    /// <summary>The image as a batch: one image without a batch axis becomes a batch of one.</summary>
    internal static Tensor<T> AsBatch<T>(IEngine engine, Tensor<T> images, int channels, string network)
    {
        var batch = images.Rank == 3
            ? engine.Reshape(images, new[] { 1, images.Shape[0], images.Shape[1], images.Shape[2] })
            : images;
        if (batch.Rank != 4 || batch.Shape[1] != channels)
            throw new ArgumentException(
                $"The {network} takes images of shape [batch, {channels}, height, width]; got [{string.Join(", ", images.Shape.ToArray())}].",
                nameof(images));
        return batch;
    }

    /// <summary>Fills <paramref name="size"/> pixels around the height and the width of an image batch.</summary>
    internal static Tensor<T> Pad<T>(IEngine engine, Tensor<T> images, int size, ImageTranslationPadding mode)
    {
        if (mode == ImageTranslationPadding.Reflect && (images.Shape[2] <= size || images.Shape[3] <= size))
            throw new ArgumentException(
                $"Reflecting {size} pixels needs features larger than that; got {images.Shape[2]}x{images.Shape[3]}. Use larger images.",
                nameof(images));
        return PadAxis(engine, PadAxis(engine, images, 2, size, mode), 3, size, mode);
    }

    private static Tensor<T> PadAxis<T>(IEngine engine, Tensor<T> images, int axis, int size, ImageTranslationPadding mode)
    {
        int length = images.Shape[axis];
        var parts = new Tensor<T>[2 * size + 1];
        parts[size] = images;
        for (int i = 1; i <= size; i++)
        {
            bool reflect = mode == ImageTranslationPadding.Reflect;
            parts[size - i] = engine.TensorNarrow(images, axis, reflect ? i : 0, 1);
            parts[size + i] = engine.TensorNarrow(images, axis, reflect ? length - 1 - i : length - 1, 1);
        }

        return engine.TensorConcatenate(parts, axis);
    }
}

/// <summary>PyTorch's <c>xavier_normal_</c>, <c>kaiming_normal_(a=0, fan_in)</c> and <c>orthogonal_</c> for convolution weights.</summary>
internal sealed class ImageTranslationWeightInitialization<T> : InitializationStrategyBase<T>
{
    private readonly ImageTranslationInitialization _kind;
    private readonly double _gain;

    internal ImageTranslationWeightInitialization(ImageTranslationInitialization kind, double gain)
    {
        _kind = kind;
        _gain = gain;
    }

    public override bool IsLazy => false;

    public override bool LoadFromExternal => false;

    public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize)
    {
        if (_kind == ImageTranslationInitialization.Orthogonal)
        {
            InitializeOrthogonal(weights);
            return;
        }

        double deviation = _kind switch
        {
            ImageTranslationInitialization.Xavier => _gain * Math.Sqrt(2.0 / (inputSize + outputSize)),
            ImageTranslationInitialization.Kaiming => Math.Sqrt(2.0 / inputSize),
            _ => _gain,
        };
        ConversionsHelper.FillFromSamples(weights.AsWritableSpan(), () => SampleGaussian(0.0, deviation));
    }

    public override void InitializeBiases(Tensor<T> biases) => ZeroInitializeBiases(biases);

    // The weight as a matrix with one row for each entry of its first axis: the rows are orthonormal when there are no
    // more rows than columns, the columns otherwise.
    private void InitializeOrthogonal(Tensor<T> weights)
    {
        int rows = weights.Shape[0];
        int columns = weights.Length / rows;
        bool byRow = rows <= columns;
        var basis = OrthonormalRows(byRow ? rows : columns, byRow ? columns : rows);
        if (!byRow) basis = AiDotNetEngine.Current.TensorTranspose(basis);
        int next = 0;
        ConversionsHelper.FillFromSamples(weights.AsWritableSpan(), () => _gain * basis[next / columns, next++ % columns]);
    }

    // Gram-Schmidt on normal draws, a block of rows at a time, so that wide layers are initialized with matrix products.
    private Tensor<double> OrthonormalRows(int count, int width)
    {
        const int BlockRows = 64;
        var engine = AiDotNetEngine.Current;
        using var noGradient = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>();
        Tensor<double>? done = null;
        for (int start = 0; start < count; start += BlockRows)
        {
            int size = Math.Min(BlockRows, count - start);
            var block = new Tensor<double>(new[] { size, width });
            ConversionsHelper.FillFromSamples(block.AsWritableSpan(), () => SampleGaussian(0.0, 1.0));
            // Twice, so the result stays orthogonal to rounding when a draw lies close to the span of the earlier ones.
            for (int pass = 0; pass < 2; pass++)
            {
                if (done is not null)
                    block = engine.TensorSubtract(block,
                        engine.TensorMatMul(engine.TensorMatMul(block, engine.TensorTranspose(done)), done));
                block = OrthonormalBlock(block, size, width);
            }

            done = done is null ? block : engine.TensorConcatenate(new[] { done, block }, 0);
        }

        return done ?? new Tensor<double>(new[] { count, width });
    }

    private static Tensor<double> OrthonormalBlock(Tensor<double> block, int size, int width)
    {
        var flat = block.ToVector();
        var rows = new Vector<double>[size];
        for (int i = 0; i < size; i++)
        {
            var row = flat.GetSubVector(i * width, width);
            for (int j = 0; j < i; j++) row = row.Subtract(rows[j].Multiply(row.DotProduct(rows[j])));
            rows[i] = row.Multiply(1.0 / Math.Sqrt(row.DotProduct(row)));
        }

        return new Tensor<double>(new[] { size, width }, Vector<double>.Concatenate(rows));
    }
}

/// <summary>
/// CycleGAN's generator (Zhu et al. 2017, section 7.2; Johnson et al. 2016): a 7x7 convolution, two downsampling
/// convolutions, residual blocks, two upsampling convolutions and a 7x7 convolution with a hyperbolic tangent.
/// </summary>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
[AutoParameters]
internal sealed partial class ResNetTranslationBody<T> : LayerBase<T>, IShapeContract
{
    private const int DownsamplingSteps = 2;

    private readonly int _inputChannels;
    private readonly int _outputChannels;
    private readonly int _filters;
    private readonly int _residualBlocks;
    private readonly ImageTranslationNormalization _normalization;
    private readonly ImageTranslationPadding _padding;
    private readonly double _dropoutRate;
    private readonly ImageTranslationInitialization _initialization;
    private readonly double _initializationGain;

    // In the order they run: the stem, the downsampling steps, two per residual block, the upsampling steps.
    private readonly LayerBase<T>[] _convolutions;
    private readonly LayerBase<T>[] _norms;
    private readonly DropoutLayer<T>[] _dropouts;
    private readonly ConvolutionalLayer<T> _output;

    public ResNetTranslationBody(
        [LayerState] int inputChannels,
        [LayerState] int outputChannels,
        [LayerState] int filters,
        [LayerState] int residualBlocks,
        [LayerState] ImageTranslationNormalization normalization,
        [LayerState] ImageTranslationPadding padding,
        [LayerState] double dropoutRate,
        [LayerState] ImageTranslationInitialization initialization,
        [LayerState] double initializationGain)
        : base(new[] { inputChannels, -1, -1 }, new[] { outputChannels, -1, -1 })
    {
        _inputChannels = inputChannels;
        _outputChannels = outputChannels;
        _filters = filters;
        _residualBlocks = residualBlocks;
        _normalization = normalization;
        _padding = padding;
        _dropoutRate = dropoutRate;
        _initialization = initialization;
        _initializationGain = initializationGain;

        bool useBias = ImageTranslationArchitecture.UsesBias(normalization);
        var start = ImageTranslationArchitecture.Initialization<T>(initialization, initializationGain);
        var convolutions = new List<LayerBase<T>>();
        var norms = new List<LayerBase<T>>();
        var dropouts = new List<DropoutLayer<T>>();

        void Add(LayerBase<T> convolution, int channels)
        {
            convolutions.Add(convolution);
            RegisterSubLayer(convolution);
            if (ImageTranslationArchitecture.Normalize<T>(channels, normalization, initializationGain,
                    RandomSeed + convolutions.Count) is not { } norm) return;
            norms.Add(norm);
            RegisterSubLayer(norm);
        }

        Add(ImageTranslationArchitecture.Convolution(inputChannels, filters, 7, 1, 0, useBias, start), filters);
        int width = filters;
        for (int i = 0; i < DownsamplingSteps; i++, width *= 2)
            Add(ImageTranslationArchitecture.Convolution(width, width * 2, 3, 2, 1, useBias, start), width * 2);

        int zeroPadding = padding == ImageTranslationPadding.Zero ? 1 : 0;
        for (int i = 0; i < residualBlocks; i++)
        {
            Add(ImageTranslationArchitecture.Convolution(width, width, 3, 1, zeroPadding, useBias, start), width);
            if (dropoutRate > 0.0)
            {
                var dropout = new DropoutLayer<T>(dropoutRate);
                dropouts.Add(dropout);
                RegisterSubLayer(dropout);
            }

            Add(ImageTranslationArchitecture.Convolution(width, width, 3, 1, zeroPadding, useBias, start), width);
        }

        for (int i = 0; i < DownsamplingSteps; i++, width /= 2)
            Add(new ImageUpsamplingLayer<T>(width, width / 2, 3, 2, 1, 1, useBias, start), width / 2);

        _output = ImageTranslationArchitecture.Convolution(filters, outputChannels, 7, 1, 0, useBias: true, start);
        RegisterSubLayer(_output);
        _convolutions = convolutions.ToArray();
        _norms = norms.ToArray();
        _dropouts = dropouts.ToArray();
    }

    public override bool SupportsTraining => true;

    // Two stride-two convolutions and their inverses preserve only sides divisible by four.
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => ImageTranslationShapes.Image(inputRank, _outputChannels);

    internal IReadOnlyList<LayerBase<T>> Norms => _norms;

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var h = ImageTranslationArchitecture.AsBatch(Engine, input, _inputChannels, "ResNet generator");
        if (h.Shape[2] % 4 != 0 || h.Shape[3] % 4 != 0)
            throw new ArgumentException("ResNet generator image dimensions must be divisible by four.", nameof(input));
        int next = 0;
        Tensor<T> Step(Tensor<T> x)
        {
            var y = _convolutions[next].Forward(x);
            if (_norms.Length > 0) y = _norms[next].Forward(y);
            next++;
            return y;
        }

        h = Engine.ReLU(Step(ImageTranslationArchitecture.Pad(Engine, h, 3, ImageTranslationPadding.Reflect)));
        for (int i = 0; i < DownsamplingSteps; i++) h = Engine.ReLU(Step(h));
        for (int i = 0; i < _residualBlocks; i++)
        {
            var y = Engine.ReLU(Step(PadBlock(h)));
            if (_dropouts.Length > 0) y = _dropouts[i].Forward(y);
            h = Engine.TensorAdd(h, Step(PadBlock(y)));
        }

        for (int i = 0; i < DownsamplingSteps; i++) h = Engine.ReLU(Step(h));
        h = Engine.Tanh(_output.Forward(ImageTranslationArchitecture.Pad(Engine, h, 3, ImageTranslationPadding.Reflect)));
        return input.Rank == 3 ? Engine.Reshape(h, new[] { h.Shape[1], h.Shape[2], h.Shape[3] }) : h;
    }

    private Tensor<T> PadBlock(Tensor<T> x)
        => _padding == ImageTranslationPadding.Zero ? x : ImageTranslationArchitecture.Pad(Engine, x, 1, _padding);

    public override void ResetState()
    {
        foreach (var layer in _convolutions) layer.ResetState();
        foreach (var layer in _norms) layer.ResetState();
        foreach (var layer in _dropouts) layer.ResetState();
        _output.ResetState();
    }
}

/// <summary>
/// Pix2pix's generator (Isola et al. 2017, section 6.1.1): 4x4 convolutions of stride 2 down to a bottleneck and
/// transposed convolutions back up, each of which also reads the features of its size from the way down.
/// </summary>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
[AutoParameters]
internal sealed partial class UNetTranslationBody<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputChannels;
    private readonly int _outputChannels;
    private readonly int _filters;
    private readonly int _depth;
    private readonly ImageTranslationNormalization _normalization;
    private readonly double _dropoutRate;
    private readonly ImageTranslationInitialization _initialization;
    private readonly double _initializationGain;

    // Both by level, level 0 at the full image size. The first and the last level have no normalization on the way down,
    // level 0 has none on the way up.
    private readonly ConvolutionalLayer<T>[] _down;
    private readonly LayerBase<T>[] _downNorms;
    private readonly ImageUpsamplingLayer<T>[] _up;
    private readonly LayerBase<T>[] _upNorms;
    private readonly DropoutLayer<T>[] _dropouts;

    public UNetTranslationBody(
        [LayerState] int inputChannels,
        [LayerState] int outputChannels,
        [LayerState] int filters,
        [LayerState] int depth,
        [LayerState] ImageTranslationNormalization normalization,
        [LayerState] double dropoutRate,
        [LayerState] ImageTranslationInitialization initialization,
        [LayerState] double initializationGain)
        : base(new[] { inputChannels, -1, -1 }, new[] { outputChannels, -1, -1 })
    {
        _inputChannels = inputChannels;
        _outputChannels = outputChannels;
        _filters = filters;
        _depth = depth;
        _normalization = normalization;
        _dropoutRate = dropoutRate;
        _initialization = initialization;
        _initializationGain = initializationGain;

        bool useBias = ImageTranslationArchitecture.UsesBias(normalization);
        var start = ImageTranslationArchitecture.Initialization<T>(initialization, initializationGain);
        int Width(int level) => filters * Math.Min(1 << Math.Min(level, 3), 8);
        LayerBase<T>? Norm(int channels, int position)
            => ImageTranslationArchitecture.Normalize<T>(channels, normalization, initializationGain, RandomSeed + position);

        _down = new ConvolutionalLayer<T>[depth];
        var downNorms = new List<LayerBase<T>>();
        for (int level = 0; level < depth; level++)
        {
            _down[level] = ImageTranslationArchitecture.Convolution(level == 0 ? inputChannels : Width(level - 1),
                Width(level), 4, 2, 1, useBias, start);
            RegisterSubLayer(_down[level]);
            if (level == 0 || level == depth - 1 || Norm(Width(level), level) is not { } norm) continue;
            downNorms.Add(norm);
            RegisterSubLayer(norm);
        }

        _up = new ImageUpsamplingLayer<T>[depth];
        var upNorms = new LayerBase<T>[normalization == ImageTranslationNormalization.None ? 0 : depth - 1];
        for (int level = depth - 1; level >= 0; level--)
        {
            int input = level == depth - 1 ? Width(level) : 2 * Width(level);
            _up[level] = new ImageUpsamplingLayer<T>(input, level == 0 ? outputChannels : Width(level - 1), 4, 2, 1, 0,
                useBias || level == 0, start);
            RegisterSubLayer(_up[level]);
            if (level == 0 || Norm(Width(level - 1), depth + level) is not { } norm) continue;
            upNorms[level - 1] = norm;
            RegisterSubLayer(norm);
        }

        _downNorms = downNorms.ToArray();
        _upNorms = upNorms;

        // Dropout is the generator's only source of noise: in the inner levels, but not at the bottleneck.
        _dropouts = new DropoutLayer<T>[dropoutRate > 0.0 ? depth - 5 : 0];
        for (int i = 0; i < _dropouts.Length; i++)
        {
            _dropouts[i] = new DropoutLayer<T>(dropoutRate);
            RegisterSubLayer(_dropouts[i]);
        }
    }

    public override bool SupportsTraining => true;

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => ImageTranslationShapes.Image(inputRank, _outputChannels);

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var x = ImageTranslationArchitecture.AsBatch(Engine, input, _inputChannels, "U-Net generator");
        int multiple = 1 << _depth;
        if (x.Shape[2] % multiple != 0 || x.Shape[3] % multiple != 0)
            throw new ArgumentException(
                $"A U-Net with {_depth} levels needs an image height and width divisible by {multiple}; got {x.Shape[2]}x{x.Shape[3]}. "
                + "Resize the images or set a smaller UNetDepth.", nameof(input));

        var slope = NumOps.FromDouble(0.2);
        var features = new Tensor<T>[_depth];
        features[0] = _down[0].Forward(x);
        for (int level = 1; level < _depth; level++)
        {
            var h = _down[level].Forward(Engine.LeakyReLU(features[level - 1], slope));
            features[level] = level < _depth - 1 && _downNorms.Length > 0 ? _downNorms[level - 1].Forward(h) : h;
        }

        var up = features[_depth - 1];
        for (int level = _depth - 1; level > 0; level--)
        {
            up = _up[level].Forward(Engine.ReLU(up));
            if (_upNorms.Length > 0) up = _upNorms[level - 1].Forward(up);
            if (_dropouts.Length > 0 && level >= 4 && level < _depth - 1) up = _dropouts[level - 4].Forward(up);
            up = Engine.TensorConcatenate(new[] { features[level - 1], up }, axis: 1);
        }

        up = Engine.Tanh(_up[0].Forward(Engine.ReLU(up)));
        return input.Rank == 3 ? Engine.Reshape(up, new[] { up.Shape[1], up.Shape[2], up.Shape[3] }) : up;
    }

    public override void ResetState()
    {
        foreach (var layer in _down) layer.ResetState();
        foreach (var layer in _downNorms) layer.ResetState();
        foreach (var layer in _up) layer.ResetState();
        foreach (var layer in _upNorms) layer.ResetState();
        foreach (var layer in _dropouts) layer.ResetState();
    }
}

/// <summary>
/// The PatchGAN discriminator (Isola et al. 2017, section 6.1.2), or the PixelGAN of 1x1 convolutions when it has no
/// layers: a map of scores without an activation, one for each patch or pixel.
/// </summary>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
[AutoParameters]
internal sealed partial class PatchDiscriminatorBody<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputChannels;
    private readonly int _filters;
    private readonly int _downsamplingLayers;
    private readonly ImageTranslationNormalization _normalization;
    private readonly ImageTranslationInitialization _initialization;
    private readonly double _initializationGain;

    private readonly ConvolutionalLayer<T>[] _convolutions;
    private readonly LayerBase<T>[] _norms;

    public PatchDiscriminatorBody(
        [LayerState] int inputChannels,
        [LayerState] int filters,
        [LayerState] int downsamplingLayers,
        [LayerState] ImageTranslationNormalization normalization,
        [LayerState] ImageTranslationInitialization initialization,
        [LayerState] double initializationGain)
        : base(new[] { inputChannels, -1, -1 }, new[] { 1, -1, -1 })
    {
        _inputChannels = inputChannels;
        _filters = filters;
        _downsamplingLayers = downsamplingLayers;
        _normalization = normalization;
        _initialization = initialization;
        _initializationGain = initializationGain;

        bool useBias = ImageTranslationArchitecture.UsesBias(normalization);
        var start = ImageTranslationArchitecture.Initialization<T>(initialization, initializationGain);
        var convolutions = new List<ConvolutionalLayer<T>>();
        var norms = new List<LayerBase<T>>();

        void Add(int input, int output, int kernel, int stride, int padding, bool bias, bool normalized)
        {
            var convolution = ImageTranslationArchitecture.Convolution(input, output, kernel, stride, padding, bias, start);
            convolutions.Add(convolution);
            RegisterSubLayer(convolution);
            if (!normalized || ImageTranslationArchitecture.Normalize<T>(output, normalization, initializationGain,
                    RandomSeed + convolutions.Count) is not { } norm) return;
            norms.Add(norm);
            RegisterSubLayer(norm);
        }

        if (downsamplingLayers == 0)
        {
            Add(inputChannels, filters, 1, 1, 0, bias: true, normalized: false);
            Add(filters, filters * 2, 1, 1, 0, useBias, normalized: true);
            Add(filters * 2, 1, 1, 1, 0, useBias, normalized: false);
        }
        else
        {
            Add(inputChannels, filters, 4, 2, 1, bias: true, normalized: false);
            int width = filters;
            for (int n = 1; n <= downsamplingLayers; n++)
            {
                int next = filters * Math.Min(1 << Math.Min(n, 3), 8);
                Add(width, next, 4, n < downsamplingLayers ? 2 : 1, 1, useBias, normalized: true);
                width = next;
            }

            Add(width, 1, 4, 1, 1, bias: true, normalized: false);
        }

        _convolutions = convolutions.ToArray();
        _norms = norms.ToArray();
    }

    public override bool SupportsTraining => true;

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => _downsamplingLayers == 0
            ? ImageTranslationShapes.Image(inputRank, 1)
            : ImageTranslationShapes.Image(inputRank, 1, "The score map has one entry for each patch.");

    /// <summary>The side of the score map for an image side of <paramref name="size"/> pixels.</summary>
    internal static int ScoreSize(int size, int downsamplingLayers)
    {
        if (downsamplingLayers == 0) return size;
        for (int i = 0; i < downsamplingLayers; i++) size /= 2;
        return size - 2;
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var h = ImageTranslationArchitecture.AsBatch(Engine, input, _inputChannels, "discriminator");
        var slope = NumOps.FromDouble(0.2);
        h = Engine.LeakyReLU(_convolutions[0].Forward(h), slope);
        for (int i = 1; i < _convolutions.Length - 1; i++)
        {
            h = _convolutions[i].Forward(h);
            if (_norms.Length > 0) h = _norms[i - 1].Forward(h);
            h = Engine.LeakyReLU(h, slope);
        }

        h = _convolutions[_convolutions.Length - 1].Forward(h);
        return input.Rank == 3 ? Engine.Reshape(h, new[] { h.Shape[1], h.Shape[2], h.Shape[3] }) : h;
    }

    public override void ResetState()
    {
        foreach (var layer in _convolutions) layer.ResetState();
        foreach (var layer in _norms) layer.ResetState();
    }
}

/// <summary>The output axes the image-translation networks declare.</summary>
internal static class ImageTranslationShapes
{
    /// <summary>An image with <paramref name="channels"/> channels and the input's size, unless <paramref name="sizeNote"/> says otherwise.</summary>
    internal static IReadOnlyList<OutputAxisContract>? Image(int inputRank, int channels, string? sizeNote = null)
    {
        if (inputRank is not (3 or 4)) return null;
        AxisRelation Size(TensorAxis axis) => sizeNote is null ? AxisRelation.Same(axis) : AxisRelation.Unknown(sizeNote);
        var axes = new List<OutputAxisContract>
        {
            new(TensorAxis.Channels, AxisRelation.Fixed(channels)),
            new(TensorAxis.Height, Size(TensorAxis.Height)),
            new(TensorAxis.Width, Size(TensorAxis.Width)),
        };
        if (inputRank == 4) axes.Insert(0, new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)));
        return axes;
    }
}

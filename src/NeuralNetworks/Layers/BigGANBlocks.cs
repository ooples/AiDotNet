using System.Collections.Generic;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>What a <see cref="SpectralMapLayer{T}"/> computes.</summary>
internal enum SpectralMapKind
{
    /// <summary>A 2-D convolution of stride 1 that keeps the size; its weight is [outputs, inputs, kernel, kernel].</summary>
    Convolution = 0,

    /// <summary>A linear map; its weight is [outputs, inputs].</summary>
    Linear = 1,

    /// <summary>A table with one row per class, [inputs, outputs], read with one-hot rows.</summary>
    Embedding = 2,
}

/// <summary>
/// A convolution, linear map or class table whose weight is divided by an estimate of its largest singular value (Miyato
/// et al. 2018), as BigGAN-PyTorch's <c>SNConv2d</c>, <c>SNLinear</c> and <c>SNEmbedding</c>.
/// </summary>
/// <remarks>
/// Training advances the stored vector by the configured number of iterations. Evaluation estimates
/// the norm with one iteration from that vector and leaves it unchanged.
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class SpectralMapLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly SpectralMapKind _kind;
    private readonly int _inputs;
    private readonly int _outputs;
    private readonly int _kernelSize;
    private readonly bool _useBias;
    private readonly int _powerIterations;
    private readonly double _epsilon;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _weights;

    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _biases;

    // The estimate of the left singular vector, a row as long as the weight's first axis.
    [AiDotNet.Attributes.Buffer(Name = "singular_vector", Role = PersistentTensorRole.Constant)]
    private Tensor<T> _singularVector;

    public SpectralMapLayer(
        [LayerState] SpectralMapKind kind,
        [LayerState] int inputs,
        [LayerState] int outputs,
        [LayerState] int kernelSize,
        [LayerState] bool useBias,
        [LayerState] int powerIterations,
        [LayerState] double epsilon,
        IInitializationStrategy<T>? initializationStrategy = null)
        : base(kind == SpectralMapKind.Convolution ? new[] { inputs, -1, -1 } : new[] { inputs },
            kind == SpectralMapKind.Convolution ? new[] { outputs, -1, -1 } : new[] { outputs })
    {
        _kind = kind;
        _inputs = inputs;
        _outputs = outputs;
        _kernelSize = kernelSize;
        _useBias = useBias;
        _powerIterations = powerIterations;
        _epsilon = epsilon;
        InitializationStrategy = initializationStrategy;

        _weights = new Tensor<T>(kind switch
        {
            SpectralMapKind.Convolution => new[] { outputs, inputs, kernelSize, kernelSize },
            SpectralMapKind.Linear => new[] { outputs, inputs },
            _ => new[] { inputs, outputs },
        });
        int receptiveField = kind == SpectralMapKind.Convolution ? kernelSize * kernelSize : 1;
        InitializeLayerWeights(_weights, inputs * receptiveField, outputs * receptiveField);
        RegisterTrainableParameter(_weights, PersistentTensorRole.Weights);
        _biases = new Tensor<T>(new[] { useBias ? outputs : 0 });
        if (useBias) RegisterTrainableParameter(_biases, PersistentTensorRole.Biases);

        _singularVector = new Tensor<T>(new[] { 1, _weights.Shape[0] });
        new NormalInitializationStrategy<T>(Random, 0.0, 1.0).InitializeWeights(_singularVector, 1, _weights.Shape[0]);
        RegisterBuffer(_singularVector, "singular_vector");
    }

    public override bool SupportsTraining => true;

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => (_kind == SpectralMapKind.Convolution, inputRank) switch
        {
            (true, 4) =>
            [
                new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new(TensorAxis.Channels, AxisRelation.Fixed(_outputs)),
                new(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
                new(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
            ],
            (false, 2) => [new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), new(TensorAxis.Features, AxisRelation.Fixed(_outputs))],
            _ => null,
        };

    internal Tensor<T> Weights => _weights;

    internal Tensor<T> SingularVector => _singularVector;

    // A linear weight is [outputs, inputs], unlike the library's dense layers.
    internal override int OutputChannelAxis(Tensor<T> parameter)
        => parameter.Shape.Length < 2 ? -1 : _kind == SpectralMapKind.Embedding ? 1 : 0;

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var weights = _powerIterations > 0 ? Normalized() : _weights;
        if (_kind == SpectralMapKind.Embedding) return Engine.TensorMatMul(input, weights);

        bool convolution = _kind == SpectralMapKind.Convolution;
        var output = convolution
            ? Engine.Conv2D(input, weights, stride: 1, padding: _kernelSize / 2, dilation: 1)
            : Engine.TensorMatMul(input, Engine.TensorTranspose(weights));
        return _useBias
            ? Engine.TensorAdd(output, Engine.Reshape(_biases, convolution ? new[] { 1, _outputs, 1, 1 } : new[] { 1, _outputs }))
            : output;
    }

    private Tensor<T> Normalized()
    {
        int rows = _weights.Shape[0];
        var matrix = Engine.Reshape(_weights, new[] { rows, _weights.Length / rows });
        Tensor<T> left, right;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var values = Engine.StopGradient(matrix);
            left = _singularVector;
            right = left;
            // BigGAN-PyTorch's SN.W_ reads the stored vector again on every iteration.
            // Only training updates it, so evaluation repeats the same estimate each time.
            int iterations = IsTrainingMode ? _powerIterations : 1;
            for (int i = 0; i < iterations; i++)
            {
                right = UnitLength(Engine.TensorMatMul(left, values));
                left = UnitLength(Engine.TensorMatMul(right, Engine.TensorTranspose(values)));
            }

            // In place, so that a compiled step updates the same vector on every replay.
            if (IsTrainingMode && !AiDotNet.Training.CompiledStepRandom<T>.InNonStepForward)
            {
                AiDotNet.Tensors.Engines.RunningStatistics.UpdateInPlace(Engine, _singularVector, left, NumOps.Zero, NumOps.One);
                _singularVector.IncrementVersion();
                Engine.InvalidatePersistentTensor(_singularVector);
            }
        }

        var norm = Engine.TensorMatMul(Engine.TensorMatMul(Engine.StopGradient(right), Engine.TensorTranspose(matrix)),
            Engine.TensorTranspose(Engine.StopGradient(left)));
        var ones = new int[_weights.Rank];
        for (int axis = 0; axis < ones.Length; axis++) ones[axis] = 1;
        return Engine.TensorDivide(_weights, Engine.Reshape(norm, ones));
    }

    // torch.nn.functional.normalize: divided by its length, or by epsilon when it is shorter.
    private Tensor<T> UnitLength(Tensor<T> row)
    {
        var length = Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorMultiply(row, row), new[] { 1 }, keepDims: true));
        return Engine.TensorDivide(row, Engine.TensorMax(length, NumOps.FromDouble(_epsilon)));
    }

    public override void ResetState()
    {
    }
}

/// <summary>
/// Batch normalization whose scale (1 + gain) and shift are linear in a condition per image: BigGAN-PyTorch's <c>ccbn</c>.
/// </summary>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class ConditionedImageNormalization<T> : LayerBase<T>, IShapeContract
{
    private const double Momentum = 0.1;

    private readonly int _channels;
    private readonly int _conditionSize;
    private readonly int _powerIterations;
    private readonly double _spectralEpsilon;
    private readonly double _epsilon;
    private readonly SpectralMapLayer<T> _gain;
    private readonly SpectralMapLayer<T> _shift;

    [AiDotNet.Attributes.Buffer(Name = "running_mean", Role = PersistentTensorRole.Constant)]
    private Tensor<T> _runningMean;

    [AiDotNet.Attributes.Buffer(Name = "running_variance", Role = PersistentTensorRole.Constant)]
    private Tensor<T> _runningVariance;

    public ConditionedImageNormalization(
        [LayerState] int channels,
        [LayerState] int conditionSize,
        [LayerState] int powerIterations,
        [LayerState] double spectralEpsilon,
        [LayerState] double epsilon,
        IInitializationStrategy<T>? initializationStrategy = null)
        : base(new[] { channels, -1, -1 }, new[] { channels, -1, -1 })
    {
        _channels = channels;
        _conditionSize = conditionSize;
        _powerIterations = powerIterations;
        _spectralEpsilon = spectralEpsilon;
        _epsilon = epsilon;
        _gain = new SpectralMapLayer<T>(SpectralMapKind.Linear, conditionSize, channels, 1, false, powerIterations, spectralEpsilon, initializationStrategy);
        _shift = new SpectralMapLayer<T>(SpectralMapKind.Linear, conditionSize, channels, 1, false, powerIterations, spectralEpsilon, initializationStrategy);
        RegisterSubLayer(_gain);
        RegisterSubLayer(_shift);
        _runningMean = new Tensor<T>(new[] { channels });
        _runningVariance = new Tensor<T>(new[] { channels });
        Engine.TensorFill(_runningVariance, NumOps.One);
        RegisterBuffer(_runningMean, "running_mean");
        RegisterBuffer(_runningVariance, "running_variance");
    }

    public override bool SupportsTraining => true;

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank == 4
            ? [new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), new(TensorAxis.Channels, AxisRelation.Same(TensorAxis.Channels)),
               new(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)), new(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width))]
            : null;

    public Tensor<T> Forward(Tensor<T> images, Tensor<T> condition) => Forward(new[] { images, condition });

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
        => throw new InvalidOperationException("This normalization needs a condition for every image; call Forward(images, condition).");

    protected override Tensor<T> ForwardTracedMany(params Tensor<T>[] inputs)
    {
        if (inputs is null || inputs.Length != 2)
            throw new ArgumentException("Expected the feature maps and one condition per image.", nameof(inputs));
        var (images, condition) = (inputs[0], inputs[1]);
        int[] perChannel = { 1, _channels, 1, 1 }, perImage = { images.Shape[0], _channels, 1, 1 };
        Tensor<T> mean, variance;
        if (IsTrainingMode)
        {
            var axes = new[] { 0, 2, 3 };
            mean = Engine.ReduceMean(images, axes, keepDims: true);
            var centred = Engine.TensorSubtract(images, mean);
            variance = Engine.ReduceMean(Engine.TensorMultiply(centred, centred), axes, keepDims: true);
            UpdateStatistics(mean, variance, images.Length / _channels);
        }
        else
        {
            mean = Engine.Reshape(_runningMean, perChannel);
            variance = Engine.Reshape(_runningVariance, perChannel);
        }

        var gain = Engine.TensorAddScalar(Engine.Reshape(_gain.Forward(condition), perImage), NumOps.One);
        var scale = Engine.TensorDivide(gain, Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(_epsilon))));
        return Engine.TensorAdd(
            Engine.TensorMultiply(Engine.TensorSubtract(images, mean), scale),
            Engine.Reshape(_shift.Forward(condition), perImage));
    }

    // As PyTorch: the stored variance is the unbiased one.
    private void UpdateStatistics(Tensor<T> mean, Tensor<T> variance, int valuesPerChannel)
    {
        if (valuesPerChannel < 2 || AiDotNet.Training.CompiledStepRandom<T>.InNonStepForward) return;
        using var noGradient = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        T kept = NumOps.FromDouble(1.0 - Momentum);
        var shape = new[] { _channels };
        AiDotNet.Tensors.Engines.RunningStatistics.UpdateInPlace(Engine, _runningMean, Engine.Reshape(mean, shape), kept, NumOps.FromDouble(Momentum));
        AiDotNet.Tensors.Engines.RunningStatistics.UpdateInPlace(Engine, _runningVariance, Engine.Reshape(variance, shape), kept,
            NumOps.FromDouble(Momentum * valuesPerChannel / (valuesPerChannel - 1.0)));
        _runningMean.IncrementVersion();
        _runningVariance.IncrementVersion();
        Engine.InvalidatePersistentTensor(_runningMean);
        Engine.InvalidatePersistentTensor(_runningVariance);
    }

    public override void ResetState()
    {
    }
}

/// <summary>
/// The self-attention block of BigGAN and of SAGAN's released code: keys and values are pooled to half the size, and the
/// result enters through a learned gain that starts at zero.
/// </summary>
[ElementWiseShape(Note = "gain * attention(x) + x has the input's shape.")]
[AutoParameters]
internal sealed partial class PooledSelfAttentionLayer<T> : LayerBase<T>
{
    private readonly int _channels;
    private readonly int _powerIterations;
    private readonly double _spectralEpsilon;
    private readonly int _keyChannels;
    private readonly int _valueChannels;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _gain;

    private readonly SpectralMapLayer<T> _query;
    private readonly SpectralMapLayer<T> _key;
    private readonly SpectralMapLayer<T> _value;
    private readonly SpectralMapLayer<T> _output;

    public PooledSelfAttentionLayer(
        [LayerState] int channels,
        [LayerState] int powerIterations,
        [LayerState] double spectralEpsilon,
        IInitializationStrategy<T>? initializationStrategy = null)
        : base(new[] { channels, -1, -1 }, new[] { channels, -1, -1 })
    {
        _channels = channels;
        _powerIterations = powerIterations;
        _spectralEpsilon = spectralEpsilon;
        _keyChannels = Math.Max(1, channels / 8);
        _valueChannels = Math.Max(1, channels / 2);
        _gain = new Tensor<T>(new[] { 1 });
        RegisterTrainableParameter(_gain, PersistentTensorRole.Weights);

        SpectralMapLayer<T> Map(int inputs, int outputs)
        {
            var map = new SpectralMapLayer<T>(SpectralMapKind.Convolution, inputs, outputs, 1, false, powerIterations, spectralEpsilon, initializationStrategy);
            RegisterSubLayer(map);
            return map;
        }

        _query = Map(channels, _keyChannels);
        _key = Map(channels, _keyChannels);
        _value = Map(channels, _valueChannels);
        _output = Map(_valueChannels, channels);
    }

    public override bool SupportsTraining => true;

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int batch = input.Shape[0], height = input.Shape[2], width = input.Shape[3];
        var query = Engine.Reshape(_query.Forward(input), new[] { batch, _keyChannels, height * width });
        var key = Engine.MaxPool2D(_key.Forward(input), 2, 2);
        var value = Engine.MaxPool2D(_value.Forward(input), 2, 2);
        int pooled = key.Shape[2] * key.Shape[3];
        key = Engine.Reshape(key, new[] { batch, _keyChannels, pooled });
        value = Engine.Reshape(value, new[] { batch, _valueChannels, pooled });
        var attention = Engine.Softmax(Engine.TensorBatchMatMul(Engine.TensorSwapAxes(query, 1, 2), key), -1);
        var attended = Engine.Reshape(Engine.TensorBatchMatMul(value, Engine.TensorSwapAxes(attention, 1, 2)),
            new[] { batch, _valueChannels, height, width });
        return Engine.TensorAdd(Engine.TensorMultiply(_output.Forward(attended), Engine.Reshape(_gain, new[] { 1, 1, 1, 1 })), input);
    }

    public override void ResetState()
    {
    }
}

/// <summary>
/// BigGAN's generator (Brock et al. 2019, table 4; BigGAN-PyTorch's <c>Generator</c>): a projection of the first piece of
/// the noise and residual blocks that each double the size, conditioned on the class embedding and a noise piece of their own.
/// </summary>
/// <remarks>
/// A row of the input is noise, or noise followed by the one-hot class. A row without a class is generated with a zero embedding.
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class BigGanGeneratorBody<T> : LayerBase<T>, IShapeContract
{
    private const int LayersPerBlock = 5;

    private readonly int _latentSize;
    private readonly int _numClasses;
    private readonly int _classEmbeddingDim;
    private readonly int _imageChannels;
    private readonly int _imageHeight;
    private readonly int _imageWidth;
    private readonly int _featureMaps;
    private readonly int[] _attentionResolutions;
    private readonly bool _hierarchicalLatent;
    private readonly int _powerIterations;
    private readonly double _spectralEpsilon;
    private readonly double _normalizationEpsilon;
    private readonly ImageTranslationInitialization _initialization;

    private readonly int _stages;
    private readonly int _chunk;
    private readonly SpectralMapLayer<T> _classEmbedding;
    private readonly SpectralMapLayer<T> _projection;

    // Per block: two convolutions, the shortcut and the two normalizations; then the block's attention, if any.
    private readonly SpectralMapLayer<T>[] _convolutions;
    private readonly ConditionedImageNormalization<T>[] _norms;
    private readonly PooledSelfAttentionLayer<T>?[] _attentions;
    private readonly BatchNormalizationLayer<T> _outputNorm;
    private readonly SpectralMapLayer<T> _output;

    public BigGanGeneratorBody(
        [LayerState] int latentSize,
        [LayerState] int numClasses,
        [LayerState] int classEmbeddingDim,
        [LayerState] int imageChannels,
        [LayerState] int imageHeight,
        [LayerState] int imageWidth,
        [LayerState] int featureMaps,
        [LayerState] int[] attentionResolutions,
        [LayerState] bool hierarchicalLatent,
        [LayerState] int powerIterations,
        [LayerState] double spectralEpsilon,
        [LayerState] double normalizationEpsilon,
        [LayerState] ImageTranslationInitialization initialization)
        : base(new[] { latentSize }, new[] { imageChannels, imageHeight, imageWidth })
    {
        _latentSize = latentSize;
        _numClasses = numClasses;
        _classEmbeddingDim = classEmbeddingDim;
        _imageChannels = imageChannels;
        _imageHeight = imageHeight;
        _imageWidth = imageWidth;
        _featureMaps = featureMaps;
        _attentionResolutions = attentionResolutions;
        _hierarchicalLatent = hierarchicalLatent;
        _powerIterations = powerIterations;
        _spectralEpsilon = spectralEpsilon;
        _normalizationEpsilon = normalizationEpsilon;
        _initialization = initialization;

        _stages = BigGanArchitecture.Stages(imageHeight, imageWidth);
        _chunk = BigGanArchitecture.NoiseChunk(latentSize, _stages, hierarchicalLatent);
        int[] widths = BigGanArchitecture.GeneratorWidths(_stages);
        int conditionSize = classEmbeddingDim + (hierarchicalLatent ? _chunk : 0);
        var start = BigGanArchitecture.Initialization<T>(initialization);

        SpectralMapLayer<T> Map(SpectralMapKind kind, int inputs, int outputs, int kernel, bool useBias = true, bool normalize = true)
        {
            var map = new SpectralMapLayer<T>(kind, inputs, outputs, kernel, useBias, normalize ? powerIterations : 0, spectralEpsilon, start);
            RegisterSubLayer(map);
            return map;
        }

        // The embedding stays without spectral normalization, as in the authors' code.
        _classEmbedding = Map(SpectralMapKind.Embedding, numClasses, classEmbeddingDim, 1, useBias: false, normalize: false);
        _projection = Map(SpectralMapKind.Linear, _chunk,
            widths[0] * featureMaps * (imageHeight >> _stages) * (imageWidth >> _stages), 1);
        _convolutions = new SpectralMapLayer<T>[3 * _stages];
        _norms = new ConditionedImageNormalization<T>[2 * _stages];
        _attentions = new PooledSelfAttentionLayer<T>?[_stages];
        for (int stage = 0; stage < _stages; stage++)
        {
            int inputs = widths[stage] * featureMaps, outputs = widths[stage + 1] * featureMaps;
            _convolutions[3 * stage] = Map(SpectralMapKind.Convolution, inputs, outputs, 3);
            _convolutions[3 * stage + 1] = Map(SpectralMapKind.Convolution, outputs, outputs, 3);
            _convolutions[3 * stage + 2] = Map(SpectralMapKind.Convolution, inputs, outputs, 1);
            for (int i = 0; i < 2; i++)
            {
                var norm = new ConditionedImageNormalization<T>(i == 0 ? inputs : outputs, conditionSize, powerIterations,
                    spectralEpsilon, normalizationEpsilon, start);
                _norms[2 * stage + i] = norm;
                RegisterSubLayer(norm);
            }

            int size = Math.Min(imageHeight, imageWidth) >> (_stages - 1 - stage);
            if (Array.IndexOf(attentionResolutions, size) < 0) continue;
            var attention = new PooledSelfAttentionLayer<T>(outputs, powerIterations, spectralEpsilon, start);
            _attentions[stage] = attention;
            RegisterSubLayer(attention);
        }

        int last = widths[_stages] * featureMaps;
        // BigGAN-PyTorch passes BN_eps to the conditioned blocks. Its final unconditional
        // normalization uses the batch norm default even when the conditioned epsilon changes.
        _outputNorm = new BatchNormalizationLayer<T>(last, epsilon: 1e-5, momentum: 0.9);
        RegisterSubLayer(_outputNorm);
        _output = Map(SpectralMapKind.Convolution, last, imageChannels, 3);
    }

    public override bool SupportsTraining => true;

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank == 2
            ? [new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
               new(TensorAxis.Channels, AxisRelation.Fixed(_imageChannels)),
               new(TensorAxis.Height, AxisRelation.Fixed(_imageHeight)),
               new(TensorAxis.Width, AxisRelation.Fixed(_imageWidth))]
            : null;

    internal SpectralMapLayer<T> ClassEmbedding => _classEmbedding;

    internal int AttentionCount => _attentions.Count(attention => attention is not null);

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var rows = input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Length }) : input;
        if (rows.Rank != 2 || (rows.Shape[1] != _latentSize && rows.Shape[1] != _latentSize + _numClasses))
            throw new ArgumentException(
                $"BigGAN's generator takes rows of {_latentSize} (noise) or {_latentSize + _numClasses} (noise and one-hot class) "
                + $"values; got [{string.Join(", ", input._shape)}].", nameof(input));
        int batch = rows.Shape[0];
        var embedding = rows.Shape[1] == _latentSize
            ? new Tensor<T>(new[] { batch, _classEmbeddingDim })
            : _classEmbedding.Forward(Engine.TensorNarrow(rows, 1, _latentSize, _numClasses));
        Tensor<T> Noise(int piece) => Engine.TensorNarrow(rows, 1, piece * _chunk, _chunk);

        var projected = _projection.Forward(Noise(0));
        int height = _imageHeight >> _stages;
        int width = _imageWidth >> _stages;
        var maps = Engine.Reshape(projected, new[] { batch, projected.Shape[1] / (height * width), height, width });
        for (int stage = 0; stage < _stages; stage++)
        {
            var condition = _hierarchicalLatent ? Engine.TensorConcatenate(new[] { embedding, Noise(stage + 1) }, 1) : embedding;
            var residual = Engine.Upsample(Engine.ReLU(_norms[2 * stage].Forward(maps, condition)), 2, 2);
            residual = _convolutions[3 * stage].Forward(residual);
            residual = _convolutions[3 * stage + 1].Forward(Engine.ReLU(_norms[2 * stage + 1].Forward(residual, condition)));
            maps = Engine.TensorAdd(residual, _convolutions[3 * stage + 2].Forward(Engine.Upsample(maps, 2, 2)));
            if (_attentions[stage] is { } attention) maps = attention.Forward(maps);
        }

        var images = Engine.Tanh(_output.Forward(Engine.ReLU(_outputNorm.Forward(maps))));
        return input.Rank == 1 ? Engine.Reshape(images, new[] { _imageChannels, _imageHeight, _imageWidth }) : images;
    }

    public override void ResetState() => _outputNorm.ResetState();
}

/// <summary>
/// BigGAN's discriminator (Brock et al. 2019, table 4; BigGAN-PyTorch's <c>Discriminator</c>): residual blocks, the sum of
/// the features over all positions, and a score that includes the features' projection on the class (Miyato and Koyama 2018).
/// </summary>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class BigGanDiscriminatorBody<T> : LayerBase<T>, IShapeContract
{
    private readonly int _imageChannels;
    private readonly int _imageHeight;
    private readonly int _imageWidth;
    private readonly int _featureMaps;
    private readonly int _numClasses;
    private readonly int[] _attentionResolutions;
    private readonly bool _wide;
    private readonly int _powerIterations;
    private readonly double _spectralEpsilon;
    private readonly ImageTranslationInitialization _initialization;

    private readonly bool[] _downsample;

    // Per block: two convolutions and the shortcut, null where the block changes neither width nor size.
    private readonly SpectralMapLayer<T>?[] _convolutions;
    private readonly PooledSelfAttentionLayer<T>?[] _attentions;
    private readonly SpectralMapLayer<T> _score;
    private readonly SpectralMapLayer<T> _classProjection;

    public BigGanDiscriminatorBody(
        [LayerState] int imageChannels,
        [LayerState] int imageHeight,
        [LayerState] int imageWidth,
        [LayerState] int featureMaps,
        [LayerState] int numClasses,
        [LayerState] int[] attentionResolutions,
        [LayerState] bool wide,
        [LayerState] int powerIterations,
        [LayerState] double spectralEpsilon,
        [LayerState] ImageTranslationInitialization initialization)
        : base(new[] { imageChannels, imageHeight, imageWidth }, new[] { 1 })
    {
        _imageChannels = imageChannels;
        _imageHeight = imageHeight;
        _imageWidth = imageWidth;
        _featureMaps = featureMaps;
        _numClasses = numClasses;
        _attentionResolutions = attentionResolutions;
        _wide = wide;
        _powerIterations = powerIterations;
        _spectralEpsilon = spectralEpsilon;
        _initialization = initialization;

        var (widths, downsample) = BigGanArchitecture.DiscriminatorBlocks(BigGanArchitecture.Stages(imageHeight, imageWidth));
        _downsample = downsample;
        var start = BigGanArchitecture.Initialization<T>(initialization);

        SpectralMapLayer<T> Map(SpectralMapKind kind, int inputs, int outputs, int kernel, bool useBias = true)
        {
            var map = new SpectralMapLayer<T>(kind, inputs, outputs, kernel, useBias, powerIterations, spectralEpsilon, start);
            RegisterSubLayer(map);
            return map;
        }

        _convolutions = new SpectralMapLayer<T>?[3 * widths.Length];
        _attentions = new PooledSelfAttentionLayer<T>?[widths.Length];
        int inputs = imageChannels, size = Math.Min(imageHeight, imageWidth);
        for (int block = 0; block < widths.Length; block++)
        {
            int outputs = widths[block] * featureMaps, hidden = wide ? outputs : inputs;
            _convolutions[3 * block] = Map(SpectralMapKind.Convolution, inputs, hidden, 3);
            _convolutions[3 * block + 1] = Map(SpectralMapKind.Convolution, hidden, outputs, 3);
            if (inputs != outputs || downsample[block])
                _convolutions[3 * block + 2] = Map(SpectralMapKind.Convolution, inputs, outputs, 1);
            if (downsample[block]) size /= 2;
            // The 32-pixel D_arch table labels all four residual blocks with 16 for
            // attention, including the blocks after the second spatial reduction.
            int attentionSize = Math.Min(imageHeight, imageWidth) == 32 ? 16 : size;
            if (Array.IndexOf(attentionResolutions, attentionSize) >= 0)
            {
                var attention = new PooledSelfAttentionLayer<T>(outputs, powerIterations, spectralEpsilon, start);
                _attentions[block] = attention;
                RegisterSubLayer(attention);
            }

            inputs = outputs;
        }

        _score = Map(SpectralMapKind.Linear, inputs, 1, 1);
        _classProjection = Map(SpectralMapKind.Embedding, numClasses, inputs, 1, useBias: false);
    }

    public override bool SupportsTraining => true;

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank == 4
            ? [new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), new(TensorAxis.Features, AxisRelation.Fixed(1))]
            : null;

    internal SpectralMapLayer<T> ClassProjection => _classProjection;

    internal int AttentionCount => _attentions.Count(attention => attention is not null);

    /// <summary>The number of blocks, each of which has a feature map to match.</summary>
    internal int BlockCount => _attentions.Length;

    /// <summary>The scores of images with their one-hot classes.</summary>
    public Tensor<T> Forward(Tensor<T> images, Tensor<T> classes) => Forward(new[] { images, classes });

    protected override Tensor<T> ForwardTraced(Tensor<T> input) => Score(input, null, null);

    protected override Tensor<T> ForwardTracedMany(params Tensor<T>[] inputs)
    {
        if (inputs is null || inputs.Length is < 1 or > 2)
            throw new ArgumentException("Expected the images and, optionally, their one-hot classes.", nameof(inputs));
        return Score(inputs[0], inputs.Length == 2 ? inputs[1] : null, null);
    }

    /// <summary>The scores of the images; <paramref name="features"/> receives the output of every block.</summary>
    internal Tensor<T> Score(Tensor<T> input, Tensor<T>? classes, List<Tensor<T>>? features)
    {
        var maps = input.Rank == 3 ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] }) : input;
        if (maps.Rank != 4 || maps.Shape[1] != _imageChannels || maps.Shape[2] != _imageHeight || maps.Shape[3] != _imageWidth)
            throw new ArgumentException(
                $"BigGAN's discriminator takes [batch, {_imageChannels}, {_imageHeight}, {_imageWidth}]; got "
                + $"[{string.Join(", ", input._shape)}].", nameof(input));
        int batch = maps.Shape[0];
        for (int block = 0; block < _downsample.Length; block++)
        {
            // The first block neither activates its input nor convolves its shortcut before pooling.
            var residual = Convolve(3 * block, block == 0 ? maps : Engine.ReLU(maps));
            residual = Convolve(3 * block + 1, Engine.ReLU(residual));
            Tensor<T> shortcut;
            if (_downsample[block])
            {
                residual = Halve(residual);
                shortcut = block == 0 ? Convolve(3 * block + 2, Halve(maps)) : Halve(Convolve(3 * block + 2, maps));
            }
            else
            {
                shortcut = Convolve(3 * block + 2, maps);
            }

            maps = Engine.TensorAdd(residual, shortcut);
            if (_attentions[block] is { } attention) maps = attention.Forward(maps);
            features?.Add(maps);
        }

        var pooled = Engine.ReduceSum(Engine.ReLU(maps), new[] { 2, 3 }, keepDims: false);
        var score = _score.Forward(pooled);
        if (classes is null) return score;
        if (classes.Length != batch * _numClasses)
            throw new ArgumentException(
                $"Expected one-hot classes [{batch}, {_numClasses}]; got [{string.Join(", ", classes._shape)}].", nameof(classes));
        var embedded = _classProjection.Forward(Engine.Reshape(classes, new[] { batch, _numClasses }));
        return Engine.TensorAdd(score, Engine.ReduceSum(Engine.TensorMultiply(embedded, pooled), new[] { 1 }, keepDims: true));
    }

    private Tensor<T> Convolve(int index, Tensor<T> maps) => _convolutions[index] is { } convolution ? convolution.Forward(maps) : maps;

    private Tensor<T> Halve(Tensor<T> maps) => Engine.AvgPool2D(maps, poolSize: 2, stride: 2, padding: 0);

    public override void ResetState()
    {
    }
}

/// <summary>The width tables of BigGAN-PyTorch's <c>G_arch</c> and <c>D_arch</c>, in multiples of the base width.</summary>
internal static class BigGanArchitecture
{
    /// <summary>The authors' starting weights: orthogonal, Glorot's or He's without a gain, or normal with deviation 0.02.</summary>
    internal static IInitializationStrategy<T> Initialization<T>(ImageTranslationInitialization kind)
        => ImageTranslationArchitecture.Initialization<T>(kind, kind == ImageTranslationInitialization.Normal ? 0.02 : 1.0);

    /// <summary>How often the images are halved until the shorter side has 4 to 7 pixels.</summary>
    internal static int Stages(int height, int width)
    {
        int stages = 0;
        for (int side = Math.Min(height, width); side >= 8; side /= 2) stages++;
        int multiple = 1 << stages;
        if (stages == 0 || height % multiple != 0 || width % multiple != 0)
            throw new ArgumentException(
                $"BigGAN halves {height}x{width} images {stages} times. Use sides of at least 8 pixels that {multiple} divides, "
                + "such as 32, 64, 128 or 256.");
        return stages;
    }

    /// <summary>The length of a piece of the noise: all of it, or one of a piece for the projection and one per block.</summary>
    internal static int NoiseChunk(int latentSize, int stages, bool hierarchical)
    {
        if (!hierarchical) return latentSize;
        if (latentSize % (stages + 1) != 0)
            throw new ArgumentException(
                $"The noise is split over the projection and {stages} blocks, so LatentSize must be a multiple of {stages + 1}; "
                + $"got {latentSize}.");
        return latentSize / (stages + 1);
    }

    /// <summary>The width before the first block and after every block.</summary>
    internal static int[] GeneratorWidths(int stages) => stages switch
    {
        <= 3 => Enumerable.Repeat(4, stages + 1).ToArray(),
        4 => [16, 16, 8, 4, 2],
        5 => [16, 16, 8, 4, 2, 1],
        6 => [16, 16, 8, 8, 4, 2, 1],
        _ => new[] { 16, 16, 8, 8, 4, 2 }.Concat(Enumerable.Repeat(1, stages - 5)).ToArray(),
    };

    /// <summary>The width after every block, and whether the block halves the size.</summary>
    internal static (int[] Widths, bool[] Downsample) DiscriminatorBlocks(int stages)
    {
        // Small images: four blocks of one width, of which only the first two shrink the maps.
        if (stages <= 3) return ([4, 4, 4, 4], [true, stages > 1, false, false]);
        int[] widths = stages switch
        {
            4 => [1, 2, 4, 8, 16],
            5 => [1, 2, 4, 8, 16, 16],
            6 => [1, 2, 4, 8, 8, 16, 16],
            _ => Enumerable.Repeat(1, stages - 5).Concat(new[] { 2, 4, 8, 8, 16, 16 }).ToArray(),
        };
        return (widths, Enumerable.Range(0, widths.Length).Select(block => block < stages).ToArray());
    }
}

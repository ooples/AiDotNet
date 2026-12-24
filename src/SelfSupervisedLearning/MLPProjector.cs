using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// A projection or prediction head made of linear layers, the head of SimCLR, MoCo, BYOL, SimSiam and Barlow Twins.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A projector turns the encoder's output into the vectors a self-supervised loss compares.
/// It is thrown away after pretraining. <see cref="ProjectionHeadOptions"/> sets the number of layers, their widths,
/// biases, normalization, activation and starting weights.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("A Simple Framework for Contrastive Learning of Visual Representations", "https://arxiv.org/abs/2002.05709", Year = 2020, Authors = "Ting Chen, Simon Kornblith, Mohammad Norouzi, Geoffrey Hinton")]
public partial class MLPProjector<T> : IProjectorHead<T>, AiDotNet.Models.Parameters.IParameterChunkSource<T>, AiDotNet.Models.Parameters.IParameterLayoutSource
{
    IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> AiDotNet.Models.Parameters.IParameterChunkSource<T>.GetParameterStateChunks()
        => ProjectorParameterTransfer<T>.StateChunks(this);

    IReadOnlyList<AiDotNet.Models.Parameters.ParameterSlotDescriptor> AiDotNet.Models.Parameters.IParameterLayoutSource.GetParameterLayout()
        => ProjectorParameterTransfer<T>.Layout(this);

    /// <summary>Gets the engine that runs the tensor operations.</summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    private readonly ProjectionHeadOptions _options;
    private readonly HeadLayer<T>[] _layers;
    private bool _isTraining = true;

    /// <inheritdoc />
    public int InputDimension { get; }

    /// <inheritdoc />
    public int OutputDimension => _options.OutputDimension;

    /// <inheritdoc />
    public int? HiddenDimension => _options.Layers > 1 ? _options.HiddenDimension : null;

    /// <inheritdoc />
    public long ParameterCount => GetTrainableTensors().Sum(tensor => (long)tensor.Length);

    /// <summary>
    /// Creates a head of two layers with batch normalization and ReLU between them.
    /// </summary>
    /// <param name="inputDim">The width of the encoder's output.</param>
    /// <param name="hiddenDim">The width of the hidden layer.</param>
    /// <param name="outputDim">The width of the output.</param>
    /// <param name="useBatchNormOnOutput">Whether the output is batch-normalized as well.</param>
    /// <param name="seed">The seed of the starting weights; null for random ones.</param>
    public MLPProjector(int inputDim, int hiddenDim = 2048, int outputDim = 128, bool useBatchNormOnOutput = false, int? seed = null)
        : this(inputDim, new ProjectionHeadOptions
        {
            HiddenDimension = hiddenDim,
            OutputDimension = outputDim,
            OutputNormalization = useBatchNormOnOutput ? ProjectionHeadNormalization.BatchNorm : ProjectionHeadNormalization.None,
            Seed = seed,
        })
    {
    }

    /// <summary>Creates a head with the given structure.</summary>
    /// <param name="inputDim">The width of the encoder's output.</param>
    /// <param name="options">The structure of the head; the values are copied.</param>
    public MLPProjector(int inputDim, ProjectionHeadOptions options)
    {
        Guard.Positive(inputDim);
        Guard.NotNull(options);
        options.Validate();

        InputDimension = inputDim;
        _options = options.Clone();
        var random = _options.Seed is { } seed ? RandomHelper.CreateSeededRandom(seed) : RandomHelper.Shared;
        _layers = new HeadLayer<T>[_options.Layers];
        for (int i = 0; i < _layers.Length; i++)
        {
            bool last = i == _layers.Length - 1;
            _layers[i] = new HeadLayer<T>(
                i == 0 ? inputDim : _options.HiddenDimension,
                last ? _options.OutputDimension : _options.HiddenDimension,
                last ? _options.OutputBias : _options.HiddenBias,
                last ? _options.OutputNormalization : _options.HiddenNormalization,
                last ? null : _options.Activation,
                _options, random);
        }
    }

    private MLPProjector(MLPProjector<T> source)
    {
        InputDimension = source.InputDimension;
        _options = source._options.Clone();
        _layers = source._layers.Select(layer => layer.Clone()).ToArray();
        _isTraining = source._isTraining;
    }

    /// <summary>Gets a copy of the settings the head was built with.</summary>
    public ProjectionHeadOptions GetOptions() => _options.Clone();

    /// <inheritdoc />
    public Tensor<T> Project(Tensor<T> input)
    {
        Guard.NotNull(input);
        var output = input;
        foreach (var layer in _layers) output = layer.Forward(output, _isTraining);
        return output;
    }

    /// <inheritdoc />
    public IReadOnlyList<Tensor<T>> GetTrainableTensors() => _layers.SelectMany(layer => layer.Trainable).ToList();

    /// <inheritdoc />
    public IReadOnlyList<Tensor<T>> GetBuffers() => _layers.SelectMany(layer => layer.Buffers).ToList();

    /// <inheritdoc />
    public Vector<T> GetParameters() => ProjectorParameterTransfer<T>.Flatten(GetTrainableTensors());

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters) => ProjectorParameterTransfer<T>.Unflatten(parameters, GetTrainableTensors());

    /// <inheritdoc />
    public void SetTrainingMode(bool isTraining) => _isTraining = isTraining;

    /// <inheritdoc />
    public IProjectorHead<T> Clone() => new MLPProjector<T>(this);
}

/// <summary>One linear layer of a head with its normalization and activation. The tensors are written in place and
/// never replaced, because an optimizer keeps its state by tensor.</summary>
internal sealed class HeadLayer<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static IEngine Engine => AiDotNetEngine.Current;

    private readonly Tensor<T> _weight;
    private readonly Tensor<T>? _bias;
    private readonly ProjectionHeadNormalization _normalization;
    private readonly ProjectionHeadActivation? _activation;
    private readonly Tensor<T>? _scale;
    private readonly Tensor<T>? _offset;
    private readonly Tensor<T>? _runningMean;
    private readonly Tensor<T>? _runningVariance;
    private readonly double _epsilon;
    private readonly double _momentum;

    internal HeadLayer(int inputs, int outputs, bool bias, ProjectionHeadNormalization normalization,
        ProjectionHeadActivation? activation, ProjectionHeadOptions options, Random random)
    {
        _weight = StartingWeights(new[] { inputs, outputs }, inputs, options.Initialization, random);
        if (bias)
            _bias = options.Initialization == ProjectionHeadInitialization.UniformByInputs
                ? StartingWeights(new[] { outputs }, inputs, options.Initialization, random)
                : new Tensor<T>(new[] { outputs });
        _normalization = normalization;
        _activation = activation;
        _epsilon = options.BatchNormEpsilon;
        _momentum = options.BatchNormMomentum;
        if (normalization == ProjectionHeadNormalization.None) return;
        _scale = Ones(outputs);
        _offset = new Tensor<T>(new[] { outputs });
        _runningMean = new Tensor<T>(new[] { outputs });
        _runningVariance = Ones(outputs);
    }

    private HeadLayer(HeadLayer<T> source)
    {
        _weight = source._weight.Clone();
        _bias = source._bias?.Clone();
        _normalization = source._normalization;
        _activation = source._activation;
        _epsilon = source._epsilon;
        _momentum = source._momentum;
        _scale = source._scale?.Clone();
        _offset = source._offset?.Clone();
        _runningMean = source._runningMean?.Clone();
        _runningVariance = source._runningVariance?.Clone();
    }

    internal HeadLayer<T> Clone() => new(this);

    internal IEnumerable<Tensor<T>> Trainable
    {
        get
        {
            yield return _weight;
            if (_bias is not null) yield return _bias;
            bool learnsScale = _normalization is ProjectionHeadNormalization.BatchNorm or ProjectionHeadNormalization.BatchNormWithoutOffset;
            if (_scale is not null && learnsScale) yield return _scale;
            if (_offset is not null && _normalization == ProjectionHeadNormalization.BatchNorm) yield return _offset;
        }
    }

    internal IEnumerable<Tensor<T>> Buffers
    {
        get
        {
            if (_runningMean is not null) yield return _runningMean;
            if (_runningVariance is not null) yield return _runningVariance;
        }
    }

    internal Tensor<T> Forward(Tensor<T> input, bool isTraining)
    {
        var output = Engine.TensorMatMul(input, _weight);
        if (_bias is not null) output = Engine.TensorAdd(output, Engine.Reshape(_bias, new[] { 1, _bias.Length }));
        if (_scale is not null && _offset is not null && _runningMean is not null && _runningVariance is not null)
            output = Normalize(output, _scale, _offset, _runningMean, _runningVariance, isTraining);
        return _activation switch
        {
            ProjectionHeadActivation.ReLU => Engine.ReLU(output),
            ProjectionHeadActivation.GELU => ActivationHelper.ExactGelu(output, Engine),
            _ => output,
        };
    }

    private Tensor<T> Normalize(Tensor<T> input, Tensor<T> scale, Tensor<T> offset, Tensor<T> mean, Tensor<T> variance, bool isTraining)
    {
        int batch = input.Shape[0], width = input.Shape[1];
        if (!isTraining)
        {
            var deviation = Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(_epsilon)));
            var normalized = Engine.TensorDivide(
                Engine.TensorSubtract(input, Engine.Reshape(mean, new[] { 1, width })), Engine.Reshape(deviation, new[] { 1, width }));
            return Engine.TensorAdd(
                Engine.TensorMultiply(Engine.Reshape(scale, new[] { 1, width }), normalized), Engine.Reshape(offset, new[] { 1, width }));
        }

        var synchronized = AiDotNet.DistributedTraining.SyncBatchNormFunction<T>.TryNormalize(Engine, input, scale, offset, _epsilon);
        if (batch < 2 && synchronized is null)
            throw new ArgumentException("Batch normalization in training needs at least two samples in a batch.", nameof(input));

        Tensor<T> output, batchMean, batchVariance;
        double count = batch;
        if (synchronized is { } all) (output, batchMean, batchVariance, count) = all;
        else output = Engine.BatchNorm(input, scale, offset, _epsilon, out batchMean, out batchVariance);

        // A forward that only traces a compiled plan is not a step.
        if (AiDotNet.Training.CompiledStepRandom<T>.InNonStepForward) return output;
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var keep = NumOps.FromDouble(1 - _momentum);
        AiDotNet.Tensors.Engines.RunningStatistics.UpdateInPlace(Engine, mean, batchMean, keep, NumOps.FromDouble(_momentum));
        AiDotNet.Tensors.Engines.RunningStatistics.UpdateInPlace(
            Engine, variance, batchVariance, keep, NumOps.FromDouble(_momentum * count / (count - 1.0)));
        return output;
    }

    private static Tensor<T> Ones(int length) => Tensor<T>.CreateDefault(new[] { length }, NumOps.One);

    /// <summary>The starting weights a head's initialization describes.</summary>
    internal static Tensor<T> StartingWeights(int[] shape, int inputs, ProjectionHeadInitialization initialization, Random random)
    {
        double byInputs = 1.0 / Math.Sqrt(inputs);
        Func<double> draw = initialization switch
        {
            ProjectionHeadInitialization.UniformByInputs => () => (2 * random.NextDouble() - 1) * byInputs,
            ProjectionHeadInitialization.TruncatedNormalByInputs => () => Truncated(random) * byInputs,
            ProjectionHeadInitialization.SmallNormal => () => random.NextGaussian() * 0.01,
            ProjectionHeadInitialization.TruncatedNormal => () => random.NextGaussian() * 0.02,
            ProjectionHeadInitialization.HeNormal => () => random.NextGaussian() * Math.Sqrt(2.0) * byInputs,
            _ => throw new ArgumentOutOfRangeException(nameof(initialization), initialization, "Unknown initialization."),
        };

        var weights = new Tensor<T>(shape);
        var values = weights.AsWritableSpan();
        for (int i = 0; i < values.Length; i++) values[i] = NumOps.FromDouble(draw());
        return weights;
    }

    private static double Truncated(Random random)
    {
        double value;
        do value = random.NextGaussian();
        while (Math.Abs(value) > 2);
        return value;
    }
}

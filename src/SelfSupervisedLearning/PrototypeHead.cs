using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// The head of DINO and iBOT: a multilayer perceptron, a normalization to unit length and a last layer whose weights are normalized
/// per output, so that every output is the similarity with one learned prototype.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Think of the outputs as many nameless classes. Student and teacher learn to put two views of one image
/// into the same classes.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Emerging Properties in Self-Supervised Vision Transformers", "https://arxiv.org/abs/2104.14294", Year = 2021, Authors = "Mathilde Caron, Hugo Touvron, Ishan Misra, Hervé Jégou, Julien Mairal, Piotr Bojanowski, Armand Joulin")]
public class PrototypeHead<T> : IProjectorHead<T>, AiDotNet.Models.Parameters.IParameterChunkSource<T>, AiDotNet.Models.Parameters.IParameterLayoutSource
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static IEngine Engine => AiDotNetEngine.Current;

    private readonly IProjectorHead<T> _body;
    private readonly Tensor<T> _prototypes;
    private readonly Tensor<T>? _gain;
    private readonly Tensor<T>? _patchPrototypes;
    private readonly Tensor<T>? _patchGain;

    /// <summary>Creates the head.</summary>
    /// <param name="inputDimension">Width of the encoder's output.</param>
    /// <param name="outputDimension">Number of prototypes.</param>
    /// <param name="hiddenDimension">Width of the hidden layers.</param>
    /// <param name="bottleneckDimension">Width of the unit-length vector before the last layer.</param>
    /// <param name="layers">Linear layers before the last one, the bottleneck included.</param>
    /// <param name="useBatchNorm">Whether the hidden layers use batch normalization, as with convolutional encoders.</param>
    /// <param name="learnGain">Whether the length of the last layer's weights is learned too. It helps large models and can make
    /// small ones unstable.</param>
    /// <param name="patchOutputDimension">Number of prototypes of a separate last layer for patches (iBOT); null for one layer for
    /// both.</param>
    /// <param name="seed">Seed of the starting weights; null for random ones.</param>
    public PrototypeHead(int inputDimension, int outputDimension = 65536, int hiddenDimension = 2048, int bottleneckDimension = 256,
        int layers = 3, bool useBatchNorm = false, bool learnGain = false, int? patchOutputDimension = null, int? seed = null)
    {
        Guard.Positive(outputDimension);
        if (patchOutputDimension is { } patches) Guard.Positive(patches);
        _body = new MLPProjector<T>(inputDimension, new ProjectionHeadOptions
        {
            Layers = layers,
            HiddenDimension = hiddenDimension,
            OutputDimension = bottleneckDimension,
            HiddenBias = true,
            OutputBias = true,
            HiddenNormalization = useBatchNorm ? ProjectionHeadNormalization.BatchNorm : ProjectionHeadNormalization.None,
            OutputNormalization = ProjectionHeadNormalization.None,
            Activation = ProjectionHeadActivation.GELU,
            Initialization = ProjectionHeadInitialization.TruncatedNormal,
            Seed = seed,
        });
        var random = seed is { } given ? RandomHelper.CreateSeededRandom(SelfSupervisedLearningMethodBase<T>.Mix(given, 1)) : RandomHelper.Shared;
        _prototypes = Weights(bottleneckDimension, outputDimension, random);
        if (learnGain) _gain = Tensor<T>.CreateDefault(new[] { 1, outputDimension }, NumOps.One);
        if (patchOutputDimension is not { } count) return;
        _patchPrototypes = Weights(bottleneckDimension, count, random);
        if (learnGain) _patchGain = Tensor<T>.CreateDefault(new[] { 1, count }, NumOps.One);
    }

    private PrototypeHead(PrototypeHead<T> source, bool sharePrototypes)
    {
        _body = source._body.Clone();
        _prototypes = source._prototypes.Clone();
        _gain = source._gain?.Clone();
        if (sharePrototypes) return;
        _patchPrototypes = source._patchPrototypes?.Clone();
        _patchGain = source._patchGain?.Clone();
    }

    private static Tensor<T> Weights(int inputs, int outputs, Random random)
        => HeadLayer<T>.StartingWeights(new[] { inputs, outputs }, inputs, ProjectionHeadInitialization.UniformByInputs, random);

    /// <inheritdoc />
    public int InputDimension => _body.InputDimension;

    /// <inheritdoc />
    public int OutputDimension => _prototypes.Shape[1];

    /// <summary>Gets the number of prototypes for patches.</summary>
    public int PatchOutputDimension => (_patchPrototypes ?? _prototypes).Shape[1];

    /// <inheritdoc />
    public int? HiddenDimension => _body.HiddenDimension;

    /// <inheritdoc />
    public long ParameterCount => GetTrainableTensors().Sum(tensor => (long)tensor.Length);

    /// <summary>The last layers, which DINO keeps still during the first epoch.</summary>
    internal IEnumerable<Tensor<T>> LastLayer
        => new[] { _prototypes, _gain, _patchPrototypes, _patchGain }.OfType<Tensor<T>>();

    /// <inheritdoc />
    public Tensor<T> Project(Tensor<T> input) => Similarities(Bottleneck(input), _prototypes, _gain);

    /// <summary>Projects the class tokens and the patches together, so that batch normalization sees both.</summary>
    /// <param name="classTokens">Class tokens, <c>[samples, width]</c>.</param>
    /// <param name="patches">Patches, <c>[patches of all samples, width]</c>.</param>
    internal (Tensor<T> Classes, Tensor<T> Patches) Project(Tensor<T> classTokens, Tensor<T> patches)
    {
        int first = classTokens.Shape[0], second = patches.Shape[0];
        var joined = Bottleneck(Engine.TensorConcatenate(new[] { classTokens, patches }, 0));
        int width = joined.Shape[1];
        return (Similarities(Engine.TensorSlice(joined, new[] { 0, 0 }, new[] { first, width }), _prototypes, _gain),
            Similarities(Engine.TensorSlice(joined, new[] { first, 0 }, new[] { second, width }),
                _patchPrototypes ?? _prototypes, _patchPrototypes is null ? _gain : _patchGain));
    }

    private Tensor<T> Bottleneck(Tensor<T> input) => Unit(_body.Project(input), 1);

    private static Tensor<T> Similarities(Tensor<T> input, Tensor<T> prototypes, Tensor<T>? gain)
    {
        var weights = Unit(prototypes, 0);
        return Engine.TensorMatMul(input, gain is null ? weights : Engine.TensorMultiply(weights, gain));
    }

    private static Tensor<T> Unit(Tensor<T> matrix, int axis)
    {
        var squared = Engine.ReduceSum(Engine.TensorMultiply(matrix, matrix), new[] { axis }, keepDims: true);
        return Engine.TensorDivide(matrix, Engine.TensorSqrt(Engine.TensorAddScalar(squared, Losses.ObjectiveOps.Epsilon<T>(1e-24))));
    }

    /// <inheritdoc />
    /// <remarks>The tensors for patches come last.</remarks>
    public IReadOnlyList<Tensor<T>> GetTrainableTensors() => _body.GetTrainableTensors().Concat(LastLayer).ToList();

    /// <inheritdoc />
    public IReadOnlyList<Tensor<T>> GetBuffers() => _body.GetBuffers();

    /// <inheritdoc />
    public Vector<T> GetParameters() => ProjectorParameterTransfer<T>.Flatten(GetTrainableTensors());

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters) => ProjectorParameterTransfer<T>.Unflatten(parameters, GetTrainableTensors());

    /// <inheritdoc />
    public void SetTrainingMode(bool isTraining) => _body.SetTrainingMode(isTraining);

    /// <inheritdoc />
    public IProjectorHead<T> Clone() => new PrototypeHead<T>(this, sharePrototypes: false);

    /// <summary>Copies the head without its separate last layer for patches.</summary>
    internal PrototypeHead<T> CloneWithSharedPrototypes() => new(this, sharePrototypes: true);

    IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> AiDotNet.Models.Parameters.IParameterChunkSource<T>.GetParameterStateChunks()
        => ProjectorParameterTransfer<T>.StateChunks(this);

    IReadOnlyList<AiDotNet.Models.Parameters.ParameterSlotDescriptor> AiDotNet.Models.Parameters.IParameterLayoutSource.GetParameterLayout()
        => ProjectorParameterTransfer<T>.Layout(this);
}

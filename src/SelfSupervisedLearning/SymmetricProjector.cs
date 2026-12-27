using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// Symmetric Projector Head for BYOL and SimSiam-style methods.
/// </summary>
/// <typeparam name="T">The numeric type used for computations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The symmetric projector is used in BYOL and SimSiam.
/// It consists of a projector MLP followed by a predictor MLP. The predictor
/// creates asymmetry between online and target branches, which is key to avoiding collapse.</para>
///
/// <para><b>Architecture:</b></para>
/// <list type="bullet">
/// <item><b>Projector:</b> Linear -> BN -> ReLU -> Linear -> BN</item>
/// <item><b>Predictor:</b> Linear -> BN -> ReLU -> Linear</item>
/// </list>
///
/// <para><b>Key insight:</b> The predictor is only applied to the online branch,
/// creating asymmetry. The target branch only uses the projector.</para>
///
/// <para><b>Gradients:</b> every operation is an engine op on tensor parameters, so a training step records the
/// projector and predictor on the gradient tape. The earlier implementation kept its weights in plain arrays and
/// computed with hand-written loops, so no gradient could reach it, or the encoder behind it, through the tape.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Bootstrap Your Own Latent - A New Approach to Self-Supervised Learning", "https://arxiv.org/abs/2006.07733", Year = 2020, Authors = "Jean-Bastien Grill, Florian Strub, Florent Altché, Corentin Tallec, Pierre Richemond, Elena Buchatskaya, Carl Doersch, Bernardo Avila Pires, Zhaohan Guo, Mohammad Gheshlaghi Azar, Bilal Piot, Koray Kavukcuoglu, Rémi Munos, Michal Valko")]
public class SymmetricProjector<T> : IProjectorHead<T>, AiDotNet.Models.Parameters.IParameterChunkSource<T>, AiDotNet.Models.Parameters.IParameterLayoutSource
{
    IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> AiDotNet.Models.Parameters.IParameterChunkSource<T>.GetParameterStateChunks()
        => ProjectorParameterTransfer<T>.StateChunks(this);

    IReadOnlyList<AiDotNet.Models.Parameters.ParameterSlotDescriptor> AiDotNet.Models.Parameters.IParameterLayoutSource.GetParameterLayout()
        => ProjectorParameterTransfer<T>.Layout(this);

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static IEngine Engine => AiDotNetEngine.Current;
    private const double BatchNormEpsilon = 1e-5;
    // torch.nn.BatchNorm1d's default momentum for the running statistics.
    private const double BatchNormMomentum = 0.1;

    private readonly int _inputDim;
    private readonly int _hiddenDim;
    private readonly int _projectionDim;
    private readonly int _predictorHiddenDim;
    private readonly bool _hasPredictor;

    // Projector parameters. Weights are [in, out], row-major, the layout GetParameters has always used.
    private readonly Tensor<T> _projWeight1;
    private readonly Tensor<T> _projBias1;
    private readonly Tensor<T> _projBn1Gamma;
    private readonly Tensor<T> _projBn1Beta;

    // The second hidden layer of a three-layer projector (optional).
    private readonly Tensor<T>? _projMiddleWeight;
    private readonly Tensor<T>? _projMiddleBias;
    private readonly Tensor<T>? _projMiddleBnGamma;
    private readonly Tensor<T>? _projMiddleBnBeta;
    private readonly Tensor<T>? _projMiddleBnMean;
    private readonly Tensor<T>? _projMiddleBnVar;

    private readonly Tensor<T> _projWeight2;
    private readonly Tensor<T> _projBias2;
    private readonly Tensor<T> _projBn2Gamma;
    private readonly Tensor<T> _projBn2Beta;
    private readonly ProjectionNormalization _outputNormalization;

    // Predictor parameters (optional)
    private readonly Tensor<T>? _predWeight1;
    private readonly Tensor<T>? _predBias1;
    private readonly Tensor<T>? _predBn1Gamma;
    private readonly Tensor<T>? _predBn1Beta;
    private readonly Tensor<T>? _predWeight2;
    private readonly Tensor<T>? _predBias2;

    // Running statistics of each BatchNorm (buffers, not parameters): updated in training mode, used in evaluation
    // mode, as torch.nn.BatchNorm1d does.
    private readonly Tensor<T> _projBn1Mean;
    private readonly Tensor<T> _projBn1Var;
    private readonly Tensor<T> _projBn2Mean;
    private readonly Tensor<T> _projBn2Var;
    private readonly Tensor<T>? _predBn1Mean;
    private readonly Tensor<T>? _predBn1Var;

    private Tensor<T> PredWeight1 => _predWeight1 ?? throw new InvalidOperationException("Predictor weight1 not initialized. Ensure _hasPredictor is true.");
    private Tensor<T> PredBias1 => _predBias1 ?? throw new InvalidOperationException("Predictor bias1 not initialized.");
    private Tensor<T> PredBn1Gamma => _predBn1Gamma ?? throw new InvalidOperationException("Predictor BN1 gamma not initialized.");
    private Tensor<T> PredBn1Beta => _predBn1Beta ?? throw new InvalidOperationException("Predictor BN1 beta not initialized.");
    private Tensor<T> PredWeight2 => _predWeight2 ?? throw new InvalidOperationException("Predictor weight2 not initialized.");
    private Tensor<T> PredBias2 => _predBias2 ?? throw new InvalidOperationException("Predictor bias2 not initialized.");

    /// <inheritdoc />
    public int InputDimension => _inputDim;

    /// <inheritdoc />
    public int OutputDimension => _projectionDim;

    /// <inheritdoc />
    public int? HiddenDimension => _hiddenDim;

    /// <inheritdoc />
    /// <remarks>
    /// Sums the lengths of the same tensors <see cref="GetParameters"/> concatenates, so the two cannot disagree.
    /// </remarks>
    public long ParameterCount
    {
        get
        {
            long total = 0;
            foreach (var block in GetTrainableTensors()) total += block.Length;
            return total;
        }
    }

    private bool _isTraining = true;

    /// <summary>
    /// Gets whether this projector has a predictor head.
    /// </summary>
    public bool HasPredictor => _hasPredictor;

    /// <summary>
    /// Initializes a new instance of the SymmetricProjector class.
    /// </summary>
    /// <param name="inputDim">Input dimension from encoder.</param>
    /// <param name="hiddenDim">Hidden dimension of the projector (default: 4096).</param>
    /// <param name="projectionDim">Output dimension (default: 256).</param>
    /// <param name="predictorHiddenDim">Hidden dimension of predictor (default: 4096). Set to 0 to disable predictor.</param>
    /// <param name="seed">Random seed for initialization.</param>
    public SymmetricProjector(
        int inputDim,
        int hiddenDim = 4096,
        int projectionDim = 256,
        int predictorHiddenDim = 4096,
        int? seed = null)
        : this(inputDim, hiddenDim, projectionDim, predictorHiddenDim, seed, hiddenLayers: 1, ProjectionNormalization.Learned)
    {
    }

    /// <summary>What happens to the projector's last linear layer.</summary>
    internal enum ProjectionNormalization
    {
        /// <summary>Nothing: the projector ends with the linear layer.</summary>
        None,

        /// <summary>Batch normalization without a learned scale and shift.</summary>
        Fixed,

        /// <summary>Batch normalization with a learned scale and shift.</summary>
        Learned,
    }

    /// <summary>
    /// Creates the projector of a paper's recipe, whose depth (one or two hidden layers) and last layer differ per method.
    /// </summary>
    internal SymmetricProjector(
        int inputDim,
        int hiddenDim,
        int projectionDim,
        int predictorHiddenDim,
        int? seed,
        int hiddenLayers,
        ProjectionNormalization outputNormalization)
    {
        if (hiddenLayers is < 1 or > 2)
            throw new ArgumentOutOfRangeException(nameof(hiddenLayers), hiddenLayers, "The projector has one or two hidden layers.");

        _outputNormalization = outputNormalization;
        _inputDim = inputDim;
        _hiddenDim = hiddenDim;
        _projectionDim = projectionDim;
        _predictorHiddenDim = predictorHiddenDim;
        _hasPredictor = predictorHiddenDim > 0;

        var rng = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.Shared;

        // Same draw order as before, so a seeded projector starts from the same values.
        _projWeight1 = InitializeWeight(inputDim, hiddenDim, rng);
        _projBias1 = new Tensor<T>(new[] { hiddenDim });
        _projBn1Gamma = InitializeOnes(hiddenDim);
        _projBn1Beta = new Tensor<T>(new[] { hiddenDim });
        if (hiddenLayers == 2)
        {
            _projMiddleWeight = InitializeWeight(hiddenDim, hiddenDim, rng);
            _projMiddleBias = new Tensor<T>(new[] { hiddenDim });
            _projMiddleBnGamma = InitializeOnes(hiddenDim);
            _projMiddleBnBeta = new Tensor<T>(new[] { hiddenDim });
            _projMiddleBnMean = new Tensor<T>(new[] { hiddenDim });
            _projMiddleBnVar = InitializeOnes(hiddenDim);
        }

        _projWeight2 = InitializeWeight(hiddenDim, projectionDim, rng);
        _projBias2 = new Tensor<T>(new[] { projectionDim });
        _projBn2Gamma = InitializeOnes(projectionDim);
        _projBn2Beta = new Tensor<T>(new[] { projectionDim });
        _projBn1Mean = new Tensor<T>(new[] { hiddenDim });
        _projBn1Var = InitializeOnes(hiddenDim);
        _projBn2Mean = new Tensor<T>(new[] { projectionDim });
        _projBn2Var = InitializeOnes(projectionDim);

        if (_hasPredictor)
        {
            _predWeight1 = InitializeWeight(projectionDim, predictorHiddenDim, rng);
            _predBias1 = new Tensor<T>(new[] { predictorHiddenDim });
            _predBn1Gamma = InitializeOnes(predictorHiddenDim);
            _predBn1Beta = new Tensor<T>(new[] { predictorHiddenDim });
            _predWeight2 = InitializeWeight(predictorHiddenDim, projectionDim, rng);
            _predBias2 = new Tensor<T>(new[] { projectionDim });
            _predBn1Mean = new Tensor<T>(new[] { predictorHiddenDim });
            _predBn1Var = InitializeOnes(predictorHiddenDim);
        }
    }

    /// <inheritdoc />
    public Tensor<T> Project(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));

        // Projector: Linear -> BN -> ReLU (-> Linear -> BN -> ReLU) -> Linear (-> BN)
        var h = Engine.ReLU(BatchNorm(Linear(input, _projWeight1, _projBias1), _projBn1Gamma, _projBn1Beta, _projBn1Mean, _projBn1Var));
        if (_projMiddleWeight is { } weight && _projMiddleBias is { } bias
            && _projMiddleBnGamma is { } gamma && _projMiddleBnBeta is { } beta
            && _projMiddleBnMean is { } mean && _projMiddleBnVar is { } variance)
        {
            h = Engine.ReLU(BatchNorm(Linear(h, weight, bias), gamma, beta, mean, variance));
        }

        var z = Linear(h, _projWeight2, _projBias2);
        return _outputNormalization == ProjectionNormalization.None
            ? z
            : BatchNorm(z, _projBn2Gamma, _projBn2Beta, _projBn2Mean, _projBn2Var);
    }

    /// <summary>
    /// Applies the predictor head to a projection (for the online branch only); a projector without one returns the
    /// projection.
    /// </summary>
    /// <param name="projection">Output from the projector.</param>
    public Tensor<T> Predict(Tensor<T> projection)
    {
        if (projection is null) throw new ArgumentNullException(nameof(projection));
        if (!_hasPredictor || _predBn1Mean is null || _predBn1Var is null)
            return projection;

        // Predictor: Linear -> BN -> ReLU -> Linear
        var h = Engine.ReLU(BatchNorm(Linear(projection, PredWeight1, PredBias1), PredBn1Gamma, PredBn1Beta, _predBn1Mean, _predBn1Var));
        return Linear(h, PredWeight2, PredBias2);
    }

    /// <summary>
    /// Applies the predictor head. The branch index is ignored: the predictor holds no per-branch state, so every
    /// branch computes the same function.
    /// </summary>
    /// <param name="projection">Output from the projector.</param>
    /// <param name="branchIndex">0, 1 or -1; ignored.</param>
    [Obsolete("The predictor computes the same function for every branch; call Predict(projection).")]
    public Tensor<T> Predict(Tensor<T> projection, int branchIndex)
    {
        if (branchIndex < -1 || branchIndex > 1)
            throw new ArgumentOutOfRangeException(nameof(branchIndex), "Branch index must be -1, 0, or 1.");
        return Predict(projection);
    }

    /// <summary>
    /// Projects and predicts in one call (convenience method).
    /// </summary>
    public Tensor<T> ProjectAndPredict(Tensor<T> input) => Predict(Project(input));

    /// <inheritdoc />
    public Vector<T> GetParameters()
    {
        // Bulk copy of each trainable tensor, in GetTrainableTensors order
        var blocks = GetTrainableTensors();
        var all = new Vector<T>(blocks.Sum(block => block.Length));
        int offset = 0;
        foreach (var block in blocks)
        {
            block.Contiguous().AsSpan().CopyTo(all.AsWritableSpan().Slice(offset, block.Length));
            offset += block.Length;
        }
        return all;
    }

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        int expected = ParameterCountHelper.ToFlatVectorSize(ParameterCount);
        if (parameters.Length != expected)
        {
            throw new ArgumentException(
                $"Parameter vector length {parameters.Length} does not match expected {expected}.",
                nameof(parameters));
        }

        // Written into the existing tensors, so an optimizer keyed by tensor reference keeps its state.
        int offset = 0;
        foreach (var block in GetTrainableTensors())
        {
            parameters.AsSpan().Slice(offset, block.Length).CopyTo(block.AsWritableSpan());
            offset += block.Length;
        }
    }

    /// <inheritdoc />
    public IReadOnlyList<Tensor<T>> GetTrainableTensors()
    {
        var tensors = new List<Tensor<T>>
        {
            _projWeight1, _projBias1, _projBn1Gamma, _projBn1Beta,
        };
        if (_projMiddleWeight is { } weight && _projMiddleBias is { } bias
            && _projMiddleBnGamma is { } gamma && _projMiddleBnBeta is { } beta)
        {
            tensors.AddRange(new[] { weight, bias, gamma, beta });
        }

        tensors.Add(_projWeight2);
        tensors.Add(_projBias2);
        if (_outputNormalization == ProjectionNormalization.Learned)
        {
            tensors.Add(_projBn2Gamma);
            tensors.Add(_projBn2Beta);
        }

        if (_hasPredictor)
        {
            tensors.Add(PredWeight1);
            tensors.Add(PredBias1);
            tensors.Add(PredBn1Gamma);
            tensors.Add(PredBn1Beta);
            tensors.Add(PredWeight2);
            tensors.Add(PredBias2);
        }

        return tensors;
    }

    /// <inheritdoc />
    /// <exception cref="NotSupportedException">Always: the gradient tape differentiates this head.</exception>
    public Vector<T> GetParameterGradients() => throw new NotSupportedException(
        "SymmetricProjector keeps no gradients: record Project and Predict on a GradientTape and differentiate GetTrainableTensors().");

    /// <inheritdoc />
    /// <remarks>This head keeps no gradients, so there is nothing to clear.</remarks>
    public void ClearGradients()
    {
    }

    /// <inheritdoc />
    /// <remarks>Training mode normalizes with each batch's statistics and updates the running ones; evaluation mode
    /// normalizes with the running statistics.</remarks>
    public void SetTrainingMode(bool isTraining)
    {
        _isTraining = isTraining;
    }

    /// <inheritdoc />
    /// <remarks>The head keeps no per-call state; Reset leaves the weights and running statistics as they are.</remarks>
    public void Reset()
    {
    }

    private static Tensor<T> InitializeWeight(int fanIn, int fanOut, Random rng)
    {
        var weights = new Tensor<T>(new[] { fanIn, fanOut });
        var scale = Math.Sqrt(2.0 / fanIn); // He initialization

        for (int i = 0; i < weights.Length; i++)
        {
            weights[i] = NumOps.FromDouble((rng.NextDouble() * 2 - 1) * scale);
        }

        return weights;
    }

    private static Tensor<T> InitializeOnes(int size)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Engine.TensorAddScalar(new Tensor<T>(new[] { size }), NumOps.One);
    }

    // input [batch, in] @ weight [in, out] + bias [out].
    private static Tensor<T> Linear(Tensor<T> input, Tensor<T> weight, Tensor<T> bias)
    {
        var output = Engine.TensorMatMul(input, weight);
        return Engine.TensorAdd(output, Engine.Reshape(bias, new[] { 1, bias.Length }));
    }

    // torch.nn.BatchNorm1d: in training, the batch's statistics normalize and update the running ones (the variance
    // unbiased, as PyTorch keeps it); in evaluation, the running statistics normalize.
    private Tensor<T> BatchNorm(Tensor<T> input, Tensor<T> gamma, Tensor<T> beta, Tensor<T> runningMean, Tensor<T> runningVar)
    {
        int batch = input.Shape[0], dim = input.Shape[1];
        if (_isTraining)
        {
            Tensor<T> output;
            Tensor<T> mean;
            Tensor<T> variance;
            if (AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive && batch > 1)
            {
                mean = Engine.ReduceMean(input, new[] { 0 }, keepDims: false);
                var centered = Engine.TensorSubtract(input, Engine.TensorBroadcastTo(Engine.Reshape(mean, new[] { 1, dim }), new[] { batch, dim }));
                variance = Engine.ReduceMean(Engine.TensorMultiply(centered, centered), new[] { 0 }, keepDims: false);
                var std = Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(BatchNormEpsilon)));
                var normalized = Engine.TensorDivide(centered, Engine.TensorBroadcastTo(Engine.Reshape(std, new[] { 1, dim }), new[] { batch, dim }));
                output = Engine.TensorAdd(
                    Engine.TensorMultiply(normalized, Engine.TensorBroadcastTo(Engine.Reshape(gamma, new[] { 1, dim }), new[] { batch, dim })),
                    Engine.TensorBroadcastTo(Engine.Reshape(beta, new[] { 1, dim }), new[] { batch, dim }));
            }
            else
            {
                output = Engine.BatchNorm(input, gamma, beta, BatchNormEpsilon, out mean, out variance);
            }

            double unbias = batch > 1 ? batch / (batch - 1.0) : 1.0;
            if (!AiDotNet.Training.CompiledStepRandom<T>.InNonStepForward)
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                var keep = NumOps.FromDouble(1 - BatchNormMomentum);
                AiDotNet.Tensors.Engines.RunningStatistics.UpdateInPlace(
                    Engine, runningMean, mean, keep, NumOps.FromDouble(BatchNormMomentum));
                AiDotNet.Tensors.Engines.RunningStatistics.UpdateInPlace(
                    Engine, runningVar, variance, keep, NumOps.FromDouble(BatchNormMomentum * unbias));
            }
            return output;
        }

        // y = x * scale + shift, scale = gamma / sqrt(var + eps), shift = beta - mean * scale.
        // scale and shift are detached, as master built them as fresh tensors; the input path still records.
        Tensor<T> scale;
        Tensor<T> shift;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            scale = Engine.TensorDivide(gamma,
                    Engine.TensorSqrt(Engine.TensorAddScalar(runningVar, NumOps.FromDouble(BatchNormEpsilon))))
                .Reshape(1, dim);
            shift = Engine.TensorSubtract(beta.Reshape(1, dim),
                Engine.TensorMultiply(runningMean.Reshape(1, dim), scale));
        }
        var shape = new[] { batch, dim };
        return Engine.TensorAdd(Engine.TensorMultiply(input, Engine.TensorBroadcastTo(scale, shape)), Engine.TensorBroadcastTo(shift, shape));
    }
}
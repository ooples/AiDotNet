// File-level, deliberately: two Tensors namespaces in the project's global usings also define a
// TensorLayout, so [TensorLayout(...)] only binds when this import shadows them from a nearer scope.
using AiDotNet.Attributes;
using AiDotNet.Extensions;
using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.UncertaintyQuantification.Interfaces;

namespace AiDotNet.UncertaintyQuantification.Layers;

/// <summary>
/// Implements a Bayesian dense (fully-connected) layer using variational inference.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A Bayesian Dense Layer is similar to a regular dense layer, but instead
/// of having fixed weights, it learns probability distributions over weights.
///
/// This is based on the "Bayes by Backprop" algorithm which uses variational inference to
/// approximate the true posterior distribution of weights.
///
/// The layer maintains two sets of parameters for each weight:
/// - Mean (μ): The average value of the weight
/// - Standard deviation (σ): How much the weight varies
///
/// During forward passes, weights are sampled from these distributions, allowing the network
/// to express uncertainty in its predictions.
/// </para>
/// </remarks>
// A fully-connected layer that happens to sample its weights: the shape rule is DenseLayer's, and it is
// read off ForwardTraced rather than assumed. The guard checks only the LAST dimension - "expects
// last-dimension feature size {_inputSize}" - and the tail reconstructs the output as the input's shape
// with `outputShape[^1] = _outputSize`. Every leading axis is carried through untouched, at any rank.
//
// Rank 1 and rank 4 are declared because this layer ACCEPTS them, not because they are typical. The
// rank-4 axes are named [Batch, Channels, Height, Features] rather than with placeholders because that
// is exactly the convolution hand-off, and naming it makes the consequence legible: fed a feature map,
// this layer maps WIDTH as its feature axis - almost never what an author meant, and worth being able
// to see rather than discovering from a size mismatch two layers later.
[TensorLayout(TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input,
    Note = "Per-position projection: the leading axes are carried through untouched.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class BayesianDenseLayer<T> : LayerBase<T>, IBayesianLayer<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Hand-written rather than generated, for the same reason <c>DenseLayer</c> writes its own: the last
    /// axis takes a size the CONFIGURATION fixes, and an attribute cannot carry a constructor argument.
    /// <c>ForwardTraced</c> ends by copying every leading dimension and overwriting only the last -
    /// <c>outputShape[^1] = _outputSize</c> - with the rank-1 and rank-2 special cases reshaping to
    /// <c>[_outputSize]</c> and returning <c>[batch, _outputSize]</c> respectively. Same rule, three
    /// spellings.
    /// </para>
    /// <para>
    /// Sampling the posterior does not touch the shape: the sampled weights are added to
    /// <c>_weightMean</c>, which is <c>[_outputSize, _inputSize]</c> whether or not a sample is drawn.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (_outputSize <= 0 || inputRank < 1) return null;

        var features = new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputSize));
        OutputAxisContract Pass(TensorAxis axis) => new(axis, AxisRelation.Same(axis));

        // Enumerated rather than generated, because every leading axis needs a DISTINCT role: a relation
        // refers to its input BY ROLE, so two anonymous placeholders in one layout could not be told
        // apart and the whole naming would be refused. Ranks beyond four decline honestly.
        return inputRank switch
        {
            1 => new[] { features },
            2 => new[] { Pass(TensorAxis.Batch), features },
            3 => new[] { Pass(TensorAxis.Batch), Pass(TensorAxis.Time), features },
            4 => new[]
            {
                Pass(TensorAxis.Batch), Pass(TensorAxis.Channels), Pass(TensorAxis.Height), features,
            },
            _ => null,
        };
    }

    // Seeded from RandomSeed (the constructor's randomSeed, else the model's construction scope); re-seeded when a
    // model wires a seed later, so equal seeds reproduce both the initial means and the sampled weights.
    private Random _rng;
    private readonly object _rngLock = new();
    private bool _constructed;
    private bool _initializedWithoutSeed;
    private long _unseededInitFingerprint;
    private readonly int _inputSize;
    private readonly int _outputSize;
    private readonly T _priorSigma;

    // Posterior parameters are tensors, not detached Matrix/Vector copies. The
    // tape keys gradients by tensor reference identity, so Forward must use the
    // same instances exposed by GetTrainableParameters. Fields are mutable
    // because the contiguous ParameterBuffer rebinds them to buffer-backed
    // views through SetTrainableParameters.
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _weightMean = Tensor<T>.Empty();
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _weightLogVar = Tensor<T>.Empty();
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _biasMean = Tensor<T>.Empty();
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _biasLogVar = Tensor<T>.Empty();

    // SampleWeights stores epsilon, rather than a detached sampled parameter.
    // Forward applies the reparameterization with Engine operations so both μ
    // and log σ² remain connected to the active gradient tape.
    [Scratch]
    private Tensor<T>? _sampledWeightEpsilon;
    [Scratch]
    private Tensor<T>? _sampledBiasEpsilon;
    [Scratch]
    private bool _samplePending;
    // The complexity cost of the latest training forward, per example, until the network takes it.
    [Scratch]
    [KeepsActivation("Handed to the training objective after the forward by the network's auxiliary tape loss.")]
    private Tensor<T>? _pendingComplexityCost;
    // The example count of the forward that produced _pendingComplexityCost.
    [Scratch]
    private int _pendingComplexityExamples;

    /// <summary>
    /// Gets a value indicating whether this layer supports training mode.
    /// </summary>
    public override bool SupportsTraining => true;

    /// <summary>
    /// Initializes a new instance of the BayesianDenseLayer class.
    /// </summary>
    /// <param name="inputSize">The number of input features.</param>
    /// <param name="outputSize">The number of output features.</param>
    /// <param name="priorSigma">The standard deviation of the prior distribution (default: 1.0).</param>
    /// <param name="randomSeed">Optional random seed for reproducible sampling.</param>
    /// <remarks>
    /// <b>For Beginners:</b> The prior sigma controls how spread out the initial weight distributions are.
    /// A larger value means more initial uncertainty, a smaller value means the model starts more confident.
    /// </remarks>
    public BayesianDenseLayer(int inputSize, int outputSize, double priorSigma = 1.0, int? randomSeed = null)
        : this(inputSize, outputSize, scalarActivation: new ReLUActivation<T>(), priorSigma: priorSigma, randomSeed: randomSeed)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="BayesianDenseLayer{T}"/> class with a custom activation.
    /// </summary>
    /// <param name="inputSize">The number of input features.</param>
    /// <param name="outputSize">The number of output features.</param>
    /// <param name="scalarActivation">The activation function to apply.</param>
    /// <param name="priorSigma">The standard deviation of the prior distribution (default: 1.0).</param>
    /// <param name="randomSeed">Optional random seed for reproducible sampling.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This overload lets you choose what activation the layer uses, while still keeping
    /// Bayesian uncertainty for the weights.
    /// </para>
    /// </remarks>
    public BayesianDenseLayer(int inputSize, int outputSize, IActivationFunction<T>? scalarActivation, double priorSigma = 1.0, int? randomSeed = null)
        : base([inputSize], [outputSize], scalarActivation ?? new IdentityActivation<T>())
    {
        if (inputSize <= 0) throw new ArgumentOutOfRangeException(nameof(inputSize));
        if (outputSize <= 0) throw new ArgumentOutOfRangeException(nameof(outputSize));
        if (double.IsNaN(priorSigma) || double.IsInfinity(priorSigma) || priorSigma <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(priorSigma), "priorSigma must be finite and positive.");

        _inputSize = inputSize;
        _outputSize = outputSize;
        _priorSigma = NumOps.FromDouble(priorSigma);
        // An explicit seed wins over the one the base constructor drew from the model's construction scope. Reading
        // only the argument left every layer a model built unseeded: a seeded BayesianNeuralNetwork drew different
        // initial means and sampled weights on every run.
        if (randomSeed.HasValue)
            RandomSeed = randomSeed.Value;
        _rng = RandomSeed is int seed
            ? RandomHelper.CreateSeededRandom(seed)
            : RandomHelper.CreateSecureRandom();

        // Initialize weight and bias parameters
        InitializeParameters();
        if (!RandomSeed.HasValue || RandomSeedCameFromConstructionScope)
        {
            _initializedWithoutSeed = true;
            _unseededInitFingerprint = ComputeParameterFingerprint(new[] { _weightMean });
        }

        _constructed = true;
    }

    /// <inheritdoc />
    /// <remarks>
    /// A layer built into an explicit architecture layer list is constructed before the network opens its seed
    /// scope, so the seed arrives later, when the network wires layer seeds. The sampling stream restarts from it,
    /// and if the means are still exactly what construction drew they are redrawn from it too, in place, so a bound
    /// parameter buffer keeps its views. Means that were trained, loaded or set since are left alone.
    /// </remarks>
    protected override void OnRandomSeedAssigned()
    {
        // The base constructor assigns the scope seed before this constructor has run; it seeds _rng itself.
        if (!_constructed || RandomSeed is not int seed)
            return;
        lock (_rngLock)
        {
            _rng = RandomHelper.CreateSeededRandom(seed);
        }

        if (!_initializedWithoutSeed)
            return;
        _initializedWithoutSeed = false;
        if (ComputeParameterFingerprint(new[] { _weightMean }) != _unseededInitFingerprint)
            return;
        FillWeightMeans();
    }

    private void InitializeParameters()
    {
        // Initialize weight means with Xavier initialization
        _weightMean = new Tensor<T>([_outputSize, _inputSize]);
        FillWeightMeans();

        // Initialize weight log variances to small values (start relatively confident)
        var initialLogVar = NumOps.FromDouble(-5.0); // exp(-5) ≈ 0.0067
        _weightLogVar = Tensor<T>.CreateDefault([_outputSize, _inputSize], initialLogVar);

        // Initialize bias parameters
        _biasMean = new Tensor<T>([_outputSize]);
        _biasLogVar = Tensor<T>.CreateDefault([_outputSize], initialLogVar);
    }

    /// <inheritdoc/>

    /// <inheritdoc/>

    private static void ValidateShapeMatch(Tensor<T> incoming, Tensor<T> existing, string parameterName)
    {
        if (incoming.Rank != existing.Rank || incoming.Length != existing.Length)
            throw new ArgumentException(
                $"Shape mismatch for {parameterName}: incoming [{string.Join(",", incoming.Shape)}], " +
                $"expected [{string.Join(",", existing.Shape)}].");

        for (int dimension = 0; dimension < incoming.Rank; dimension++)
        {
            if (incoming.Shape[dimension] != existing.Shape[dimension])
                throw new ArgumentException(
                    $"Shape mismatch for {parameterName}: incoming [{string.Join(",", incoming.Shape)}], " +
                    $"expected [{string.Join(",", existing.Shape)}].");
        }
    }

    /// <summary>
    /// Samples weights from the learned distributions.
    /// </summary>
    public void SampleWeights()
    {
        FillSampleEpsilon();
        _samplePending = true;
    }

    /// <summary>
    /// Draws the next forward's weights from <paramref name="generator"/> instead of the layer's own stream, so a
    /// caller can repeat a set of posterior samples exactly without moving the stream training draws from.
    /// </summary>
    internal void SampleWeights(Random generator)
    {
        FillSampleEpsilon(generator);
        _samplePending = true;
    }

    /// <summary>
    /// When true the layer is a point estimate: every forward, training included, uses the posterior means and the
    /// variances receive no gradient. A partially Bayesian network sets it on the layers it keeps deterministic.
    /// </summary>
    internal bool UsePosteriorMeanOnly { get; set; }

    /// <summary>Fills the weight and bias noise with standard normal draws seeded from <paramref name="generator"/>.</summary>
    private void FillSampleEpsilon(Random generator)
    {
        _sampledWeightEpsilon ??= new Tensor<T>([_outputSize, _inputSize]);
        _sampledBiasEpsilon ??= new Tensor<T>([_outputSize]);
        Engine.TensorRandnLike(_sampledWeightEpsilon, generator.Next()).AsSpan().CopyTo(_sampledWeightEpsilon.AsWritableSpan());
        Engine.TensorRandnLike(_sampledBiasEpsilon, generator.Next()).AsSpan().CopyTo(_sampledBiasEpsilon.AsWritableSpan());
        Engine.InvalidatePersistentTensor(_sampledWeightEpsilon);
        Engine.InvalidatePersistentTensor(_sampledBiasEpsilon);
    }

    private void FillSampleEpsilon()
    {
        _sampledWeightEpsilon ??= new Tensor<T>([_outputSize, _inputSize]);
        // Bounded staging: the draws go into the tensors in order, at most one conversion chunk at a time.
        ConversionsHelper.FillFromSamples(_sampledWeightEpsilon.AsWritableSpan().Slice(0, _outputSize * _inputSize), () => NextGaussian());

        _sampledBiasEpsilon ??= new Tensor<T>([_outputSize]);
        ConversionsHelper.FillFromSamples(_sampledBiasEpsilon.AsWritableSpan().Slice(0, _outputSize), () => NextGaussian());

        // A compiled tape retains these epsilon tensors by reference. Notify
        // persistent-device backends after in-place refresh so replay observes
        // the new posterior sample without rebuilding the fused optimizer plan.
        Engine.InvalidatePersistentTensor(_sampledWeightEpsilon);
        Engine.InvalidatePersistentTensor(_sampledBiasEpsilon);
    }

    /// <summary>
    /// Refreshes the posterior sample captured by a compiled training tape.
    /// </summary>
    internal void RefreshCompiledTrainingSample()
    {
        if (!IsTrainingMode || UsePosteriorMeanOnly)
            return;

        // Route through CompiledStepRandom.StepSample so replay-agreement checks
        // capture this step's draw and replay it in the eager verification pass
        // instead of advancing _rng an extra step.
        AiDotNet.Training.CompiledStepRandom<T>.StepSample(FillSampleEpsilon,
            () => new[] { _sampledWeightEpsilon, _sampledBiasEpsilon },
            () =>
            {
                if (_sampledWeightEpsilon is not null) Engine.InvalidatePersistentTensor(_sampledWeightEpsilon);
                if (_sampledBiasEpsilon is not null) Engine.InvalidatePersistentTensor(_sampledBiasEpsilon);
            });
        _samplePending = false;
    }

    /// <summary>
    /// Computes the KL divergence between the weight distribution and the prior.
    /// </summary>
    /// <returns>The KL divergence value.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This measures how different the learned weight distributions are
    /// from a simple Gaussian prior. This is added to the loss during training to regularize
    /// the network and prevent overfitting.
    /// </remarks>
    public T GetKLDivergence()
    {
        // KL(q||p) = 0.5 * (variance/prior_var + mean²/prior_var - 1 - log(variance/prior_var)), summed over
        // every weight and bias. The ratios are formed before exponentiating / squaring
        // (exp(logvar - log prior_var), (mean / prior_sigma)^2) so narrow T does not overflow.
        return NumOps.Add(GaussianKL(_weightMean, _weightLogVar), GaussianKL(_biasMean, _biasLogVar));
    }

    /// <summary>
    /// The same KL divergence as <see cref="GetKLDivergence"/>, built from engine operations on the parameters so a
    /// training step can back-propagate through it (the complexity cost of Blundell et al. 2015, eq. 2).
    /// </summary>
    /// <summary>
    /// Takes the complexity cost of the latest training forward, per example: divided by
    /// <paramref name="logicalExamples"/> when the forward is one micro-batch of a larger logical batch, otherwise by
    /// the forward's own example count. Null when no training forward is pending.
    /// </summary>
    /// <remarks>
    /// The divisor enters the graph as a one-element tensor, not a scalar constant, and is registered with the compiled
    /// step: a plan is cached by the shapes of its micro-batch, so a later logical batch of another size (micro-batches
    /// [2, 2] and then [2, 2, 2, 2]) replays the same plan, and a constant would keep dividing by the traced batch's
    /// count. Every replay re-reads <paramref name="logicalExamples"/> and refills the tensor in place.
    /// </remarks>
    internal Tensor<T>? TakeComplexityCost(Func<int?> logicalExamples)
    {
        var cost = _pendingComplexityCost;
        _pendingComplexityCost = null;
        if (cost is null) return null;
        int forwardExamples = _pendingComplexityExamples;
        void FillPerExampleScale(Tensor<T> scale)
        {
            int examples = logicalExamples() is int n and > 0 ? n : forwardExamples;
            scale.AsWritableSpan()[0] = NumOps.FromDouble(1.0 / Math.Max(1, examples));
        }

        var perExample = new Tensor<T>(new[] { 1 });
        FillPerExampleScale(perExample);
        AiDotNet.Training.CompiledStepRandom<T>.RecordDerived(perExample, FillPerExampleScale);
        return Engine.TensorMultiply(cost, Engine.Reshape(perExample, cost._shape));
    }

    /// <summary>Drops a complexity cost no objective took (a failed step, or a forward outside a step).</summary>
    internal void ClearComplexityCost() => _pendingComplexityCost = null;

    internal Tensor<T> ComplexityCost()
        => Engine.TensorAdd(GaussianKLTensor(_weightMean, _weightLogVar), GaussianKLTensor(_biasMean, _biasLogVar));

    private Tensor<T> GaussianKLTensor(Tensor<T> mean, Tensor<T> logVar)
    {
        var logPriorVar = NumOps.Log(NumOps.Multiply(_priorSigma, _priorSigma));
        var logRatio = Engine.TensorSubtractScalar(logVar, logPriorVar);
        var varianceRatio = Engine.TensorExp(logRatio);
        var meanRatioSquared = Engine.TensorSquare(Engine.TensorDivideScalar(mean, _priorSigma));
        var terms = Engine.TensorSubtract(
            Engine.TensorSubtractScalar(Engine.TensorAdd(varianceRatio, meanRatioSquared), NumOps.One), logRatio);
        var flat = Engine.Reshape(terms, new[] { terms.Length });
        return Engine.TensorMultiplyScalar(Engine.ReduceSum(flat, new[] { 0 }, keepDims: true), NumOps.FromDouble(0.5));
    }

    private T GaussianKL(Tensor<T> mean, Tensor<T> logVar)
    {
        var logPriorVar = NumOps.Log(NumOps.Multiply(_priorSigma, _priorSigma));
        var logRatio = Engine.TensorSubtractScalar(logVar, logPriorVar);
        var varianceRatio = Engine.TensorExp(logRatio);
        var meanRatioSquared = Engine.TensorSquare(Engine.TensorDivideScalar(mean, _priorSigma));
        var terms = Engine.TensorSubtract(
            Engine.TensorSubtractScalar(Engine.TensorAdd(varianceRatio, meanRatioSquared), NumOps.One), logRatio);
        return NumOps.Multiply(NumOps.FromDouble(0.5), Engine.TensorSum(terms));
    }

    /// <summary>
    /// Performs the forward pass using sampled weights.
    /// </summary>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank == 0)
            throw new ArgumentException("BayesianDenseLayer expects an input with at least one dimension.", nameof(input));

        int featureSize = input.Rank == 1 ? input.Length : input.Shape[input.Rank - 1];
        if (featureSize != _inputSize)
            throw new ArgumentException(
                $"BayesianDenseLayer expects last-dimension feature size {_inputSize}, got {featureSize} " +
                $"for input shape [{string.Join(",", input.Shape)}].",
                nameof(input));

        // Ordinary inference uses posterior means. Explicit SampleWeights calls
        // (PredictWithUncertainty) are consumed once. Training draws a fresh
        // reparameterized sample for every eager forward; compiled replay
        // refreshes the same captured tensor references between steps.
        bool useSample = !UsePosteriorMeanOnly && (IsTrainingMode || _samplePending);
        if (useSample && IsTrainingMode && !_samplePending)
        {
            // A forward that is not a training step (shape resolution before a compiled trace, a closure objective's
            // warm-up) must not consume the generator, or every later step samples what the eager tape samples one
            // step later. It reuses the current sample (zeros before the first).
            if (AiDotNet.Training.CompiledStepRandom<T>.InNonStepForward)
            {
                _sampledWeightEpsilon ??= new Tensor<T>([_outputSize, _inputSize]);
                _sampledBiasEpsilon ??= new Tensor<T>([_outputSize]);
            }
            else
            {
                // A replay of a captured step (a closure objective's retrace, CAVIA's replay of a support step after
                // the query step resampled) gets that step's sample back rather than whatever the tensors hold now.
                AiDotNet.Training.CompiledStepRandom<T>.StepSample(FillSampleEpsilon,
                    () => new[] { _sampledWeightEpsilon, _sampledBiasEpsilon },
                    () =>
                    {
                        if (_sampledWeightEpsilon is not null) Engine.InvalidatePersistentTensor(_sampledWeightEpsilon);
                        if (_sampledBiasEpsilon is not null) Engine.InvalidatePersistentTensor(_sampledBiasEpsilon);
                    });
            }
        }
        if (useSample && (_sampledWeightEpsilon is null || _sampledBiasEpsilon is null))
            throw new InvalidOperationException("Bayesian posterior sample was not initialized.");

        Tensor<T> effectiveWeights = _weightMean;
        Tensor<T> effectiveBias = _biasMean;
        if (useSample)
        {
            var weightStd = Engine.TensorSqrt(Engine.TensorExp(_weightLogVar));
            effectiveWeights = Engine.TensorAdd(
                _weightMean,
                Engine.TensorMultiply(weightStd, (_sampledWeightEpsilon ?? throw new InvalidOperationException("_sampledWeightEpsilon is null where it is required."))));

            var biasStd = Engine.TensorSqrt(Engine.TensorExp(_biasLogVar));
            effectiveBias = Engine.TensorAdd(
                _biasMean,
                Engine.TensorMultiply(biasStd, (_sampledBiasEpsilon ?? throw new InvalidOperationException("_sampledBiasEpsilon is null where it is required."))));
        }

        _samplePending = false;

        int batchSize;
        Tensor<T> flatInput;
        if (input.Rank == 1)
        {
            batchSize = 1;
            flatInput = Engine.Reshape(input, [1, _inputSize]);
        }
        else if (input.Rank == 2)
        {
            batchSize = input.Shape[0];
            flatInput = input;
        }
        else
        {
            batchSize = 1;
            for (int dimension = 0; dimension < input.Rank - 1; dimension++)
                batchSize *= input.Shape[dimension];
            flatInput = Engine.Reshape(input, [batchSize, _inputSize]);
        }

        // Retain the historical [output,input] parameter layout used by
        // GetParameters/SetParameters, transposing through the Engine so the
        // operation remains connected to the tape.
        // The complexity cost belongs to the forward being trained on, whichever path ran it (the plain, fused-readout
        // or checkpointed forward), so the layer produces it here for the network to take once.
        if (useSample && IsTrainingMode && !AiDotNet.Training.CompiledStepRandom<T>.InNonStepForward)
        {
            _pendingComplexityCost = ComplexityCost();
            // Examples are counted on the leading axis, as an accumulated step counts its micro-batches.
            _pendingComplexityExamples = input.Rank > 1 ? input.Shape[0] : 1;
        }

        var weightTranspose = Engine.TensorTranspose(effectiveWeights);
        var preActivation = Engine.TensorMatMul(flatInput, weightTranspose);
        preActivation = Engine.TensorAdd(
            preActivation,
            Engine.Reshape(effectiveBias, [1, _outputSize]));
        var activated = ApplyActivation(preActivation);

        if (input.Rank == 1) return Engine.Reshape(activated, [_outputSize]);
        if (input.Rank == 2) return activated;

        var outputShape = new int[input.Rank];
        for (int dimension = 0; dimension < input.Rank - 1; dimension++)
            outputShape[dimension] = input.Shape[dimension];
        outputShape[^1] = _outputSize;
        return Engine.Reshape(activated, outputShape);
    }

    /// <inheritdoc/>
    public void AddKLDivergenceGradients(T klScale)
    {
        var priorVar = NumOps.Multiply(_priorSigma, _priorSigma);
        var logPriorVar = NumOps.Log(priorVar);
        var meanScale = NumOps.Divide(klScale, priorVar);
        var logVarScale = NumOps.Multiply(klScale, NumOps.FromDouble(0.5));
        var gradients = GetParameterGradients();
        if (gradients.Length != ParameterCount)
            throw new InvalidOperationException(
                $"BayesianDenseLayer gradient buffer length {gradients.Length} does not match ParameterCount {ParameterCount}.");

        // dKL/dmean = mean / prior_var; dKL/dlogvar = 0.5 * (variance / prior_var - 1).
        // The buffer holds [weightMean, weightLogVar, biasMean, biasLogVar], flattened in that order.
        int weightCount = _outputSize * _inputSize;
        var delta = Engine.TensorConcatenate(new[]
        {
            Engine.Reshape(Engine.TensorMultiplyScalar(_weightMean, meanScale), [weightCount]),
            Engine.Reshape(LogVarGradient(_weightLogVar, logPriorVar, logVarScale), [weightCount]),
            Engine.TensorMultiplyScalar(_biasMean, meanScale),
            LogVarGradient(_biasLogVar, logPriorVar, logVarScale),
        }, 0);

        var updated = Engine.TensorAdd(Tensor<T>.FromVector(gradients), delta);
        updated.AsSpan().CopyTo(gradients.AsWritableSpan());
    }

    private Tensor<T> LogVarGradient(Tensor<T> logVar, T logPriorVar, T scale)
    {
        var varianceRatio = Engine.TensorExp(Engine.TensorSubtractScalar(logVar, logPriorVar));
        return Engine.TensorMultiplyScalar(Engine.TensorSubtractScalar(varianceRatio, NumOps.One), scale);
    }

    /// <summary>
    /// Updates parameters using the accumulated gradients.
    /// </summary>
    public override void UpdateParameters(T learningRate)
    {
        if (ParameterGradients is null) return;
        if (ParameterGradients.Length != ParameterCount)
            throw new InvalidOperationException(
                $"BayesianDenseLayer gradient buffer length {ParameterGradients.Length} " +
                $"does not match ParameterCount {ParameterCount}.");

        int gradientIndex = 0;
        foreach (var parameter in GetTrainableParameters())
        {
            // In place, so the tape keeps keying the same parameter tensors.
            var gradient = Engine.Reshape(
                Tensor<T>.FromVector(ParameterGradients.GetSubVector(gradientIndex, parameter.Length)), parameter._shape);
            Engine.TensorSubtractInPlace(parameter, Engine.TensorMultiplyScalar(gradient, learningRate));
            gradientIndex += parameter.Length;
        }
    }

    /// <inheritdoc/>
    public override void UpdateParameters(Vector<T> parameters)
    {
        SetParameters(parameters);
        _sampledWeightEpsilon = null;
        _sampledBiasEpsilon = null;
        _samplePending = false;
    }

    /// <summary>
    /// Resets the internal state of the layer.
    /// </summary>
    public override void ResetState()
    {
        _sampledWeightEpsilon = null;
        _sampledBiasEpsilon = null;
        _samplePending = false;
        _pendingComplexityCost = null;
        ClearGradients();
    }

    // Xavier initialization of the weight means, written into the existing tensor.
    private void FillWeightMeans()
    {
        var scale = Math.Sqrt(2.0 / (_inputSize + _outputSize));
        ConversionsHelper.FillFromSamples(_weightMean.AsWritableSpan().Slice(0, _outputSize * _inputSize), () => NextGaussian(0, scale));
        // The deferred re-seed path refills an existing parameter in place: tell persistent-device backends.
        Engine.InvalidatePersistentTensor(_weightMean);
    }

    private double NextGaussian(double mean = 0.0, double stdDev = 1.0)
    {
        lock (_rngLock)
        {
            return _rng.NextGaussian(mean, stdDev);
        }
    }

    /// <inheritdoc/>
    public override void ClearGradients()
    {
        base.ClearGradients();
    }

    /// <inheritdoc/>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var invariant = System.Globalization.CultureInfo.InvariantCulture;
        metadata["InputSize"] = _inputSize.ToString(invariant);
        metadata["OutputSize"] = _outputSize.ToString(invariant);
        metadata["PriorSigma"] = NumOps.ToDouble(_priorSigma).ToString("R", invariant);
        return metadata;
    }
}

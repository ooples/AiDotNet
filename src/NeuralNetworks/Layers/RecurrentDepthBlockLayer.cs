using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// A recurrent-depth block: a shared transformer core looped <c>r</c> times over a latent state, with the
/// input embedding re-injected at every iteration (Huginn-style latent reasoning).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Implements the recurrent block of Geiping et al., "Scaling up Test-Time Compute with Latent Reasoning:
/// A Recurrent Depth Approach" (arXiv:2502.05171). With <c>e</c> the output of the prelude (this layer's
/// input):
/// </para>
/// <code>
/// s_0 ~ N(0, σ² I)                     (truncated normal, σ² = 2/5 in the paper)
/// s_i = R(e, s_{i-1}),  i = 1..r       R(e, s) = Core( A([s ‖ e]) ),  A: R^{2h} → R^h
/// output = s_r                          (the coda C is whatever follows this layer)
/// </code>
/// <para>
/// The core is <c>coreLayerCount</c> pre-norm transformer blocks (<see cref="PreLNTransformerBlock{T}"/> with
/// <see cref="MultiHeadAttentionLayer{T}"/> and a gated SiLU feed-forward), followed by an RMSNorm of the
/// state; the adapter <c>A</c> is a bias-free linear map of the concatenation, which the paper found works
/// best at scale. Causal attention is on by default so the block can sit in a decoder.
/// </para>
/// <para>
/// <b>Training.</b> Each training forward draws the iteration count from the paper's log-normal Poisson
/// schedule, <c>τ ~ N(log(r̄) − σ²/2, σ)</c> with <c>σ = 1/2</c>, <c>r = Poisson(e^τ) + 1</c>, where
/// <c>r̄ + 1 = meanIterations</c>; draws are capped at <c>4 · meanIterations</c> to bound the cost of one step.
/// Only the last <c>backpropIterations</c> iterations are differentiated (truncated backpropagation, the
/// paper's <c>k</c>); earlier iterations run without recording on the gradient tape. The initial state is
/// fresh noise for every training forward. Set <c>sampleIterationsDuringTraining</c> to <c>false</c> to
/// train with exactly <c>meanIterations</c> iterations.
/// </para>
/// <para>
/// <b>Inference.</b> The block runs <c>meanIterations</c> iterations. The paper also starts inference from
/// a random state; here that state is drawn from a fixed seed (the layer's <see cref="LayerBase{T}.RandomSeed"/>
/// when set), so repeated predictions on the same input are identical.
/// </para>
/// <para><b>For Beginners:</b> Instead of stacking many different layers, this block reuses the same few
/// layers over and over, refining a "thought" vector each time while looking back at the input. Running it
/// for more iterations spends more compute on harder inputs without adding parameters.</para>
/// <example>
/// <code>
/// var block = new RecurrentDepthBlockLayer&lt;float&gt;(modelDimension: 64, headCount: 4, feedForwardDimension: 128,
///     meanIterations: 8, backpropIterations: 4);
/// var embedded = Tensor&lt;float&gt;.CreateRandom(2, 16, 64);
/// var latent = block.Forward(embedded); // [2, 16, 64]
/// </code>
/// </example>
/// </remarks>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, HasTrainingMode = true, Cost = ComputeCost.High,
    TestInputShape = "1, 3, 8", TestConstructorArgs = "8, 2, 16, 2, 1, 2")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class RecurrentDepthBlockLayer<T> : LayerBase<T>, IShapeContract
{
    // The paper's log-normal Poisson schedule width.
    private const double ScheduleSigma = 0.5;
    // Fixed seed of the inference-time initial state when no layer seed is set.
    private const int InferenceStateSeed = 0x5EED;

    private readonly int _modelDimension;
    private readonly int _headCount;
    private readonly int _feedForwardDimension;
    private readonly int _meanIterations;
    private readonly int _coreLayerCount;
    private readonly int _backpropIterations;
    private readonly double _initialStateStandardDeviation;
    private readonly bool _sampleIterationsDuringTraining;
    private readonly bool _causal;

    private readonly BiasFreeLinearLayer<T> _adapter;
    private readonly List<PreLNTransformerBlock<T>> _core;
    private readonly RMSNormalizationLayer<T> _stateNorm;

    private ulong _drawCounter;

    /// <summary>The iteration count used by the most recent forward (for tests and diagnostics).</summary>
    internal int LastIterationCount { get; private set; }

    /// <summary>How many of the most recent forward's iterations were recorded on the tape.</summary>
    internal int LastDifferentiatedIterationCount { get; private set; }

    /// <summary>Test hook: the initial state of the most recent forward.</summary>
    internal Tensor<T>? LastInitialState { get; private set; }

    /// <inheritdoc />
    public override bool SupportsTraining => true;


    /// <inheritdoc />
    /// <remarks>
    /// The iteration count and the initial-state noise change from step to step, and the early iterations
    /// are deliberately excluded from the tape; a plan traced once and replayed would freeze all three.
    /// </remarks>
    internal override string? CompiledTrainingGraphBreakReason =>
        "RecurrentDepthBlockLayer samples its iteration count and initial state per step and truncates backpropagation.";

    /// <inheritdoc />
    internal override long? StochasticDrawCounter
    {
        get => unchecked((long)_drawCounter);
        set => _drawCounter = unchecked((ulong)(value ?? 0L));
    }

    /// <summary>
    /// Creates a recurrent-depth block.
    /// </summary>
    /// <param name="modelDimension">Hidden width <c>h</c>; must be divisible by <paramref name="headCount"/>.</param>
    /// <param name="headCount">Attention heads in each core block.</param>
    /// <param name="feedForwardDimension">Inner width of each core block's gated SiLU feed-forward.</param>
    /// <param name="meanIterations">Iterations at inference and the mean of the training schedule (<c>r̄ + 1</c>).</param>
    /// <param name="coreLayerCount">Transformer blocks in the shared core (paper: 4).</param>
    /// <param name="backpropIterations">Trailing iterations differentiated during training (paper: k = 8).</param>
    /// <param name="initialStateStandardDeviation">σ of the initial state (paper: sqrt(2/5)); truncated at 3σ.</param>
    /// <param name="sampleIterationsDuringTraining">Draw the training iteration count from the log-normal Poisson schedule.</param>
    /// <param name="causal">Apply a causal mask in the core's attention.</param>
    public RecurrentDepthBlockLayer(
        [LayerState] int modelDimension,
        [LayerState] int headCount,
        [LayerState] int feedForwardDimension,
        [LayerState] int meanIterations = 4,
        [LayerState] int coreLayerCount = 2,
        [LayerState] int backpropIterations = 4,
        [LayerState] double initialStateStandardDeviation = 0.63245553203367588,
        [LayerState] bool sampleIterationsDuringTraining = true,
        [LayerState] bool causal = true)
        : base(new[] { -1, modelDimension }, new[] { -1, modelDimension })
    {
        if (modelDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(modelDimension), modelDimension, "modelDimension must be positive.");
        if (headCount <= 0 || modelDimension % headCount != 0)
            throw new ArgumentOutOfRangeException(nameof(headCount), headCount, "headCount must be positive and divide modelDimension.");
        if (feedForwardDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(feedForwardDimension), feedForwardDimension, "feedForwardDimension must be positive.");
        if (meanIterations <= 0)
            throw new ArgumentOutOfRangeException(nameof(meanIterations), meanIterations, "meanIterations must be positive.");
        if (coreLayerCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(coreLayerCount), coreLayerCount, "coreLayerCount must be positive.");
        if (backpropIterations <= 0)
            throw new ArgumentOutOfRangeException(nameof(backpropIterations), backpropIterations, "backpropIterations must be positive.");
        if (!(initialStateStandardDeviation >= 0.0) || double.IsInfinity(initialStateStandardDeviation))
            throw new ArgumentOutOfRangeException(nameof(initialStateStandardDeviation), initialStateStandardDeviation, "The standard deviation must be finite and non-negative.");

        _modelDimension = modelDimension;
        _headCount = headCount;
        _feedForwardDimension = feedForwardDimension;
        _meanIterations = meanIterations;
        _coreLayerCount = coreLayerCount;
        _backpropIterations = backpropIterations;
        _initialStateStandardDeviation = initialStateStandardDeviation;
        _sampleIterationsDuringTraining = sampleIterationsDuringTraining;
        _causal = causal;

        _adapter = new BiasFreeLinearLayer<T>(2 * modelDimension, modelDimension);
        RegisterSubLayer(_adapter);

        _core = new List<PreLNTransformerBlock<T>>(coreLayerCount);
        int headDimension = modelDimension / headCount;
        for (int i = 0; i < coreLayerCount; i++)
        {
            var attention = new MultiHeadAttentionLayer<T>(headCount, headDimension) { UseCausalMask = causal };
            var block = new PreLNTransformerBlock<T>(
                modelDimension, feedForwardDimension, attention, new SiLUActivation<T>(), gated: true);
            _core.Add(block);
            RegisterSubLayer(block);
        }

        _stateNorm = new RMSNormalizationLayer<T>(modelDimension);
        RegisterSubLayer(_stateNorm);
    }

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank switch
    {
        2 => new[]
        {
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features)),
        },
        3 => new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features)),
        },
        _ => null,
    };

    /// <inheritdoc />
    protected internal override ShapeRelationKind OutputShapeRelation => ShapeRelationKind.FeatureOnly;

    /// <inheritdoc />
    /// <remarks>
    /// The sequence axis stays dynamic: no parameter is sized by it, so the declared shape stays
    /// <c>[-1, modelDimension]</c> whatever length arrived first (the same contract as
    /// <see cref="PreLNTransformerBlock{T}"/>).
    /// </remarks>
    protected override void OnFirstForward(Tensor<T> input) =>
        ResolveShapes(new[] { -1, _modelDimension }, new[] { -1, _modelDimension });

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int rank = input.Shape.Length;
        if ((rank != 2 && rank != 3) || input.Shape[rank - 1] != _modelDimension)
            throw new ArgumentException(
                $"RecurrentDepthBlockLayer expects [B, T, {_modelDimension}] or [T, {_modelDimension}], got " +
                $"[{string.Join(",", input.Shape.ToArray())}].",
                nameof(input));

        EnsureInitializedFromInput(input);
        var embedded = rank == 3 ? input : Engine.Reshape(input, new[] { 1, input.Shape[0], _modelDimension });

        bool training = IsTrainingMode;
        Random rng;
        if (training)
        {
            ulong counter = _drawCounter++;
            int? seed = StochasticDrawSeed(counter);
            rng = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSeededRandom(Random.Next());
        }
        else
        {
            rng = RandomHelper.CreateSeededRandom(RandomSeed ?? InferenceStateSeed);
        }

        int iterations = training && _sampleIterationsDuringTraining ? SampleIterationCount(rng) : _meanIterations;
        int differentiated = training ? Math.Min(_backpropIterations, iterations) : iterations;
        LastIterationCount = iterations;
        LastDifferentiatedIterationCount = differentiated;

        // Inference shares one per-position initial-state stream across samples, so a prediction does not depend on
        // the sample's position in the batch or on how PredictInBatches chunks the input.
        var state = training ? CreateInitialState(embedded.Shape.ToArray(), rng) : CreateInferenceInitialState(embedded);
        LastInitialState = state;

        int detached = iterations - differentiated;
        if (detached > 0)
        {
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                for (int i = 0; i < detached; i++)
                    state = Step(embedded, state);
            }

            state = Engine.StopGradient(state);
        }

        for (int i = 0; i < differentiated; i++)
            state = Step(embedded, state);

        return rank == 3 ? state : Engine.Reshape(state, new[] { input.Shape[0], _modelDimension });
    }

    // s_i = Norm(Core(A([s_{i-1} ‖ e]))).
    private Tensor<T> Step(Tensor<T> embedded, Tensor<T> state)
    {
        var joined = Engine.TensorConcatenate(new[] { state, embedded }, 2);
        var x = _adapter.Forward(joined);
        foreach (var block in _core)
            x = block.Forward(x);
        return _stateNorm.Forward(x);
    }

    private Tensor<T> CreateInitialState(int[] shape, Random rng)
    {
        var state = new Tensor<T>(shape);
        double sigma = _initialStateStandardDeviation;
        if (sigma == 0.0) return state;
        var values = new double[state.Length];
        FillTruncatedNormal(values, 0, values.Length, sigma, rng);
        new Tensor<double>(values, shape).Cast<T>().AsSpan().CopyTo(state.AsWritableSpan());
        return state;
    }

    // Inference initial state [B, T, d]: one deterministic stream drawn position by position (position t's d values,
    // then t + 1's) from the layer's inference seed and shared by every sample. A sample's state therefore does not
    // depend on its position in the batch, on the batch size or on how PredictInBatches chunks the input, a shorter
    // sequence sees a prefix of a longer one's state, and the forward stays smooth in the input values.
    private Tensor<T> CreateInferenceInitialState(Tensor<T> embedded)
    {
        var shape = embedded.Shape.ToArray();
        var state = new Tensor<T>(shape);
        double sigma = _initialStateStandardDeviation;
        if (sigma == 0.0) return state;
        int batch = Math.Max(1, shape[0]);
        int perSample = embedded.Length / batch;
        var values = new double[embedded.Length];
        FillTruncatedNormal(values, 0, perSample, sigma, RandomHelper.CreateSeededRandom(RandomSeed ?? InferenceStateSeed));
        for (int b = 1; b < batch; b++) Array.Copy(values, 0, values, b * perSample, perSample);
        new Tensor<double>(values, shape).Cast<T>().AsSpan().CopyTo(state.AsWritableSpan());
        return state;
    }

    // Truncated (|z| <= 3) standard normal draws scaled by sigma into values[offset .. offset + count).
    private static void FillTruncatedNormal(double[] values, int offset, int count, double sigma, Random rng)
    {
        for (int i = offset; i < offset + count; i++)
        {
            double z;
            do
            {
                double u1 = 1.0 - rng.NextDouble();
                double u2 = rng.NextDouble();
                z = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
            }
            while (Math.Abs(z) > 3.0);
            values[i] = z * sigma;
        }
    }

    // r = Poisson(exp(τ)) + 1, τ ~ N(log(r̄) − σ²/2, σ), r̄ = meanIterations − 1; capped at 4·meanIterations.
    private int SampleIterationCount(Random rng)
    {
        int meanRecurrence = _meanIterations - 1;
        if (meanRecurrence <= 0) return 1;

        double u1 = 1.0 - rng.NextDouble();
        double u2 = rng.NextDouble();
        double normal = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        double tau = Math.Log(meanRecurrence) - 0.5 * ScheduleSigma * ScheduleSigma + ScheduleSigma * normal;
        double lambda = Math.Exp(tau);
        int cap = 4 * _meanIterations;

        // Knuth's product method, in log space so large λ cannot underflow.
        int k = 0;
        double logProduct = 0.0;
        while (k < cap)
        {
            logProduct += Math.Log(1.0 - rng.NextDouble());
            if (logProduct < -lambda) break;
            k++;
        }

        return Math.Min(k + 1, cap);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in GetSubLayers())
            layer.ResetState();
        LastInitialState = null;
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var ci = System.Globalization.CultureInfo.InvariantCulture;
        metadata["ModelDimension"] = _modelDimension.ToString(ci);
        metadata["HeadCount"] = _headCount.ToString(ci);
        metadata["FeedForwardDimension"] = _feedForwardDimension.ToString(ci);
        metadata["MeanIterations"] = _meanIterations.ToString(ci);
        metadata["CoreLayerCount"] = _coreLayerCount.ToString(ci);
        metadata["BackpropIterations"] = _backpropIterations.ToString(ci);
        metadata["InitialStateStandardDeviation"] = _initialStateStandardDeviation.ToString("R", ci);
        metadata["SampleIterationsDuringTraining"] = _sampleIterationsDuringTraining.ToString(ci);
        metadata["Causal"] = _causal.ToString(ci);
        return metadata;
    }
}

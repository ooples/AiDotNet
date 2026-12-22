using System.Collections.Concurrent;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements the scalable Muon (MomentUm Orthogonalized by Newton-Schulz) optimizer with RMS-consistent
/// scaling and decoupled weight decay for 2D matrix parameters, paired with bias-corrected AdamW updates
/// for 1D vectors and non-orthogonalized embedding/readout parameters.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (for example, <see cref="float"/> or <see cref="double"/>).</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// For 2D matrix parameters <c>W in R^{m x n}</c> with <c>min(m, n) &gt;= 2</c> and
/// <c>max(m, n) &lt;= MaxOrthogonalizedVocabDim</c>, Muon maintains momentum <c>M_t = mu * M_{t-1} + G_t</c>,
/// forms the Nesterov lookahead <c>U_t = G_t + mu * M_t</c> (when enabled), normalizes <c>X_0 = U_t / (||U_t||_F + eps)</c>
/// (transposing when <c>m &gt; n</c> so the Gram product <c>X_k X_k^T</c> uses the smaller dimension), runs <c>K</c>
/// quintic Newton-Schulz iterations <c>X_{k+1} = a X_k + b (X_k X_k^T) X_k + c (X_k X_k^T)^2 X_k</c>, and updates
/// <c>W &lt;- (1 - lr * wd) W - lr * (0.2 * sqrt(max(m, n))) * X_K</c>.
/// </para>
/// <para>
/// Parameters that are 1D (biases, LayerNorm/RMSNorm gains), belong to an embedding layer or the network's output head,
/// or exceed <see cref="MuonOptimizerOptions{T, TInput, TOutput}.MaxOrthogonalizedVocabDim"/> are updated via internal bias-corrected AdamW moments <c>(m_1, m_2)</c> at the same learning rate and decoupled weight decay.
/// </para>
/// <para><b>References:</b></para>
/// <list type="bullet">
/// <item><description>Jingyuan Liu et al., "Muon is Scalable for LLM Training", arXiv:2502.16982 (2025).</description></item>
/// <item><description>Keller Jordan et al., "Muon: An optimizer for hidden layers in neural networks" (2024).</description></item>
/// </list>
/// <example>
/// <code>
/// var optimizer = new MuonOptimizer&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;(
///     model: null,
///     options: new MuonOptimizerOptions&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;
///     {
///         InitialLearningRate = 1e-3,
///         Momentum = 0.95,
///         WeightDecay = 0.01
///     });
/// </code>
/// </example>
/// <para><b>Distributed training:</b> under ZeRO-1, ZeRO-2 and FSDP each parameter is stepped whole by the one rank
/// that owns it, and only that rank keeps its state, so the optimizer state stays sharded. The update needs the whole
/// gradient of the parameter, so under ZeRO-2 and FSDP every rank gathers the full reduced gradient: with this
/// optimizer those strategies do not save gradient memory, as they do with element-wise optimizers such as Adam.</para>
/// </remarks>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public class MuonOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>
{
    private MuonOptimizerOptions<T, TInput, TOutput> _options;

    // Tape-path per-parameter state
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeMuonMomentum = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeAdamFirstMoment = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeAdamSecondMoment = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private int _tapeStep;

    // Flat-vector / matrix standalone API state
    private Vector<T> _flatM1 = Vector<T>.Empty();
    private Vector<T> _flatM2 = Vector<T>.Empty();
    private Vector<T>? _lastFlatAppliedDelta;
    private int _flatStep;
    private Tensor<T>? _matrixMomentum;

    /// <summary>
    /// Initializes a new instance of the <see cref="MuonOptimizer{T, TInput, TOutput}"/> class.
    /// </summary>
    /// <param name="model">The model to optimize, or <c>null</c> when bound later by <c>AiModelBuilder</c>.</param>
    /// <param name="options">Muon configuration options.</param>
    public MuonOptimizer(
        IFullModel<T, TInput, TOutput>? model = null,
        MuonOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, ValidateAndReturn(options ?? new MuonOptimizerOptions<T, TInput, TOutput>()))
    {
        _options = (MuonOptimizerOptions<T, TInput, TOutput>)Options;
        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Creates a standalone <see cref="MuonOptimizer{T, TInput, TOutput}"/> for function minimization.
    /// </summary>
    /// <param name="options">Optional Muon configuration options.</param>
    public static MuonOptimizer<T, TInput, TOutput> CreateForFunction(
        MuonOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(null, options);

    private static MuonOptimizerOptions<T, TInput, TOutput> ValidateAndReturn(
        MuonOptimizerOptions<T, TInput, TOutput> options)
    {
        if (options is null)
            throw new ArgumentNullException(nameof(options));
        options.Validate();
        return options;
    }

    /// <inheritdoc />
    protected override bool SupportsModelOwnStep => true;

    /// <inheritdoc />
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions() => _options;

    /// <inheritdoc />
    protected override void UpdateOptions(OptimizationAlgorithmOptions<T, TInput, TOutput> options)
    {
        if (options is not MuonOptimizerOptions<T, TInput, TOutput> muonOptions)
            throw new ArgumentException("Invalid options type. Expected MuonOptimizerOptions.", nameof(options));

        muonOptions.Validate();
        _options = muonOptions;
        InitializeAdaptiveParameters();
    }

    /// <inheritdoc />
    public override OptimizationResult<T, TInput, TOutput> Optimize(OptimizationInputData<T, TInput, TOutput> inputData)
    {
        ValidationHelper<T>.ValidateInputData(inputData);

        var currentSolution = InitializeWorkingSolution(inputData.XTrain);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();

        ResetOptimizerBuffers();
        InitializeAdaptiveParameters();

        var previousStepData = PrepareAndEvaluateSolution(currentSolution, inputData);

        for (int epoch = 0; epoch < _options.MaxIterations; epoch++)
        {
            NotifyEpochStart(epoch);
            var batcher = CreateBatcher(inputData, _options.BatchSize, epoch);

            foreach (var (xBatch, yBatch, _) in batcher.GetBatches())
            {
                if (TryModelOwnStep(currentSolution, xBatch, yBatch))
                {
                    OnBatchEnd();
                    continue;
                }

                var gradient = CalculateGradient(currentSolution, xBatch, yBatch);
                currentSolution = UpdateSolution(currentSolution, gradient);
                OnBatchEnd();
            }

            var currentStepData = EvaluateSolution(currentSolution, inputData);
            UpdateBestSolution(currentStepData, ref bestStepData);
            UpdateAdaptiveParameters(currentStepData, previousStepData);
            // NotifyEpochStart(epoch + 1) advances a per-epoch schedule; calling OnEpochEnd here too would advance it twice.

            if (UpdateIterationHistoryAndCheckEarlyStopping(epoch, bestStepData))
            {
                break;
            }

            if (FitnessChangeBelow(previousStepData.FitnessScore, currentStepData.FitnessScore, _options.Tolerance))
            {
                break;
            }

            previousStepData = currentStepData;
        }

        return CreateOptimizationResult(bestStepData, inputData);
    }

    /// <inheritdoc />
    protected override IFullModel<T, TInput, TOutput> UpdateSolution(
        IFullModel<T, TInput, TOutput> currentSolution,
        Vector<T> gradient)
    {
        if (currentSolution is INeuralNetwork<T>)
        {
            return base.UpdateSolution(currentSolution, gradient);
        }

        var parameterized = InterfaceGuard.Parameterizable(currentSolution);
        var updated = UpdateParameters(parameterized.GetParameters(), gradient);
        return parameterized.WithParameters(updated);
    }

    /// <inheritdoc />
    /// <remarks>No 8-bit streaming optimizer implements the orthogonalized update, so streaming always runs this one.</remarks>
    internal override bool RequiresNativeStreamingStep => true;

    /// <inheritdoc />
    /// <remarks>The orthogonalization takes the whole matrix.</remarks>
    internal override bool StepsWholeParameters => true;

    /// <summary>
    /// Whether a parameter of this shape takes the orthogonalized step: rank 2 or higher (higher ranks, such as
    /// convolution kernels, are flattened to <c>[shape[0], prod(rest)]</c>), both matrix sides at least 2, and the larger
    /// side no more than <see cref="MuonOptimizerOptions{T, TInput, TOutput}.MaxOrthogonalizedVocabDim"/>.
    /// </summary>
    internal bool ShouldOrthogonalizeShape(ReadOnlySpan<int> shape)
    {
        if (shape.Length < 2)
            return false;
        int m = shape[0];
        long n = 1;
        for (int i = 1; i < shape.Length; i++) n *= shape[i];
        return m >= 2 && n >= 2 && Math.Max(m, n) <= _options.MaxOrthogonalizedVocabDim;
    }

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        // Anomaly guard (as AdamW): skip the whole step before any moment, counter or parameter changes when a
        // gradient holds NaN/Inf, so one bad batch cannot permanently poison the Muon momentum or AdamW moments.
        bool anomalous = TryGetClippedAheadGradNormSq(out double preNormSq)
            ? double.IsNaN(preNormSq) || (double.IsInfinity(preNormSq) && (typeof(T) == typeof(float) || HasAnomalousTapeGradients(context)))
            : HasAnomalousTapeGradients(context);
        if (anomalous)
        {
            ReportRetainedOutputUpdateRejected();
            return;
        }

        _tapeStep++;

        bool gpuResident = typeof(T) == typeof(float)
            && AiDotNetEngine.Current is DirectGpuTensorEngine;
        var gpuEngine = gpuResident ? AiDotNetEngine.Current as DirectGpuTensorEngine : null;
        var gpuBackend = gpuEngine?.GetBackend();

        double lr = GetCurrentLearningRate();
        double wd = _options.WeightDecay;
        bool hasWd = wd > 0.0;

        // Embedding tables and the output head take the AdamW step (Jordan et al.; Liu et al. section 2): their rows
        // are looked up or read out one at a time, which the whole-matrix orthogonalization does not suit.
        var adamOnly = GetEmbeddingAndOutputHeadParameters();

        using var gpuOp = gpuEngine?.EnterGpuOp();

        foreach (var param in context.Parameters)
        {
            if (param.Length == 0)
                continue;

            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            if ((adamOnly is null || !adamOnly.Contains(param)) && ShouldOrthogonalizeShape(param.Shape))
            {
                var mom = _tapeMuonMomentum.GetOrAdd(param, p => CreateOptimizerStateTensor(p._shape, gpuResident));
                using var scope = TensorScope.Begin();
                var g = grad._shape.SequenceEqual(param._shape) ? grad : Engine.Reshape(grad, param._shape);
                ApplyMuonMatrixUpdateInPlace(param, g, mom, lr, wd, hasWd);
            }
            else
            {
                var m1 = _tapeAdamFirstMoment.GetOrAdd(param, p => CreateOptimizerStateTensor(p._shape, gpuResident));
                var m2 = _tapeAdamSecondMoment.GetOrAdd(param, p => CreateOptimizerStateTensor(p._shape, gpuResident));
                if (gpuEngine is not null
                    && gpuBackend is not null
                    && param is Tensor<float> pf
                    && grad is Tensor<float> gfRaw
                    && m1 is Tensor<float> mf
                    && m2 is Tensor<float> vf)
                {
                    var gf = grad._shape.SequenceEqual(param._shape)
                        ? gfRaw
                        : (Tensor<float>)(object)Engine.Reshape(grad, param._shape);
                    if (TryExecuteGpuAdamOrAdamWStep(
                        gpuEngine, gpuBackend, param, pf, gf, mf, vf,
                        (float)lr, (float)_options.AuxiliaryBeta1, (float)_options.AuxiliaryBeta2,
                        (float)_options.Epsilon, (float)wd, _tapeStep, decoupledWeightDecay: true))
                    {
                        continue;
                    }
                }

                using var scope = TensorScope.Begin();
                var g = grad._shape.SequenceEqual(param._shape) ? grad : Engine.Reshape(grad, param._shape);
                ApplyAuxiliaryAdamWUpdateInPlace(param, g, m1, m2, _tapeStep, lr, wd, hasWd);
            }
        }
    }

    private void ApplyMuonMatrixUpdateInPlace(
        Tensor<T> param,
        Tensor<T> grad,
        Tensor<T> momentumState,
        double lr,
        double wd,
        bool hasWd)
    {
        var engine = Engine;
        int m = param.Shape[0];
        int n = param.Length / m;

        T mu = NumOps.FromDouble(_options.Momentum);

        // M_t = mu * M_{t-1} + G_t
        var updatedMomentum = engine.TensorAdd(engine.TensorMultiplyScalar(momentumState, mu), grad);
        engine.TensorCopy(updatedMomentum, momentumState);

        // Optional Nesterov lookahead: U_t = G_t + mu * M_t
        Tensor<T> u = _options.UseNesterov
            ? engine.TensorAdd(grad, engine.TensorMultiplyScalar(momentumState, mu))
            : momentumState;

        var u2D = u.Rank == 2 ? u : engine.Reshape(u, [m, n]);
        var ortho = OrthogonalizeNewtonSchulz(
            engine, u2D, _options.NewtonSchulzSteps,
            _options.NewtonSchulzA, _options.NewtonSchulzB, _options.NewtonSchulzC, _options.Epsilon);
        if (param.Rank != 2)
        {
            ortho = engine.Reshape(ortho, param._shape);
        }

        // Moonlight RMS-consistent scale: 0.2 * sqrt(max(m, n))
        double rmsScale = _options.RmsScaleFactor * Math.Sqrt(Math.Max(m, n));
        if (hasWd)
        {
            var decayDelta = engine.TensorMultiplyScalar(param, NumOps.FromDouble(lr * wd));
            engine.TensorSubtractInPlace(param, decayDelta);
        }

        var stepDelta = engine.TensorMultiplyScalar(ortho, NumOps.FromDouble(lr * rmsScale));
        engine.TensorSubtractInPlace(param, stepDelta);
    }

    /// <summary>
    /// Approximates the orthogonal polar factor <c>U V^T</c> of a matrix <c>G = U S V^T</c> with quintic Newton-Schulz
    /// iterations <c>X &lt;- a X + b (X X^T) X + c (X X^T)^2 X</c> from <c>X_0 = G / (||G||_F + eps)</c>, working on the
    /// wide orientation so the Gram matrix uses the smaller side.
    /// </summary>
    internal static Tensor<T> OrthogonalizeNewtonSchulz(
        IEngine engine, Tensor<T> g, int steps, double a, double b, double c, double epsilon)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int m = g.Shape[0];
        int n = g.Shape[1];

        // Compute Frobenius norm on-device without a host TensorSum synchronization per matrix.
        var sumSq = ComputeOnDeviceSumOfSquares(engine, g);
        var denom = engine.TensorAddScalar(engine.TensorSqrt(sumSq), numOps.FromDouble(epsilon));
        var x = engine.TensorDivide(g, denom);

        bool transposed = m > n;
        if (transposed)
        {
            x = engine.TensorTranspose(x);
        }

        T ta = numOps.FromDouble(a);
        T tb = numOps.FromDouble(b);
        T tc = numOps.FromDouble(c);
        for (int k = 0; k < steps; k++)
        {
            var gram = engine.TensorMatMul(x, engine.TensorTranspose(x));
            var gramSq = engine.TensorMatMul(gram, gram);
            var poly = engine.TensorAdd(engine.TensorMultiplyScalar(gram, tb), engine.TensorMultiplyScalar(gramSq, tc));
            x = engine.TensorAdd(engine.TensorMultiplyScalar(x, ta), engine.TensorMatMul(poly, x));
        }

        return transposed ? engine.TensorTranspose(x) : x;
    }

    private void ApplyAuxiliaryAdamWUpdateInPlace(
        Tensor<T> param,
        Tensor<T> grad,
        Tensor<T> m1,
        Tensor<T> m2,
        int step,
        double lr,
        double wd,
        bool hasWd)
    {
        var engine = Engine;
        double beta1 = _options.AuxiliaryBeta1;
        double beta2 = _options.AuxiliaryBeta2;

        var newM1 = engine.TensorAddScaled(
            m1, grad, NumOps.FromDouble(beta1), NumOps.FromDouble(1.0 - beta1));
        engine.TensorCopy(newM1, m1);

        var gradSq = engine.TensorMultiply(grad, grad);
        var newM2 = engine.TensorAddScaled(
            m2, gradSq, NumOps.FromDouble(beta2), NumOps.FromDouble(1.0 - beta2));
        engine.TensorCopy(newM2, m2);

        double biasCorr1 = Math.Max(1e-12, 1.0 - Math.Pow(beta1, step));
        double biasCorr2 = Math.Max(1e-12, 1.0 - Math.Pow(beta2, step));

        var m1Hat = engine.TensorDivideScalar(newM1, NumOps.FromDouble(biasCorr1));
        var m2Hat = engine.TensorDivideScalar(newM2, NumOps.FromDouble(biasCorr2));
        var denom = engine.TensorAddScalar(engine.TensorSqrt(m2Hat), NumOps.FromDouble(_options.Epsilon));
        var adamStep = engine.TensorDivide(m1Hat, denom);

        if (hasWd)
        {
            engine.TensorSubtractInPlace(param, engine.TensorMultiplyScalar(param, NumOps.FromDouble(lr * wd)));
        }

        engine.TensorSubtractInPlace(param, engine.TensorMultiplyScalar(adamStep, NumOps.FromDouble(lr)));
    }

    /// <inheritdoc />
    public override Matrix<T> UpdateParameters(Matrix<T> parameters, Matrix<T> gradient)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (gradient is null) throw new ArgumentNullException(nameof(gradient));
        if (parameters.Rows != gradient.Rows || parameters.Columns != gradient.Columns)
        {
            throw new ArgumentException(
                $"Parameter matrix shape ({parameters.Rows}x{parameters.Columns}) must match gradient matrix shape ({gradient.Rows}x{gradient.Columns}).",
                nameof(gradient));
        }

        int m = parameters.Rows;
        int n = parameters.Columns;
        var paramTensor = Tensor<T>.FromMatrix(parameters);
        var gradTensor = Tensor<T>.FromMatrix(gradient);

        if (ShouldOrthogonalizeShape(paramTensor.Shape))
        {
            if (_matrixMomentum is null || _matrixMomentum.Shape.Length != 2
                || _matrixMomentum.Shape[0] != m || _matrixMomentum.Shape[1] != n)
            {
                _matrixMomentum = new Tensor<T>([m, n]);
            }

            double lr = GetCurrentLearningRate();
            double wd = _options.WeightDecay;
            ApplyMuonMatrixUpdateInPlace(paramTensor, gradTensor, _matrixMomentum, lr, wd, wd > 0.0);
            return paramTensor.ToMatrix();
        }

        var updatedFlat = UpdateParameters(parameters.ToVector(), gradient.ToVector());
        return updatedFlat.Reshape(m, n);
    }

    /// <inheritdoc />
    public override Vector<T> UpdateParameters(Vector<T> parameters, Vector<T> gradient)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (gradient is null) throw new ArgumentNullException(nameof(gradient));
        if (parameters.Length != gradient.Length)
        {
            throw new ArgumentException(
                $"Parameter vector length ({parameters.Length}) must match gradient vector length ({gradient.Length}).",
                nameof(gradient));
        }

        if (_flatM1.Length != parameters.Length)
        {
            _flatM1 = new Vector<T>(parameters.Length);
            _flatM2 = new Vector<T>(parameters.Length);
            _flatStep = 0;
        }

        _flatStep++;
        double lr = GetCurrentLearningRate();
        double wd = _options.WeightDecay;

        var pTensor = parameters.Clone().AsTensor();
        var gTensor = gradient.AsTensor();
        ApplyAuxiliaryAdamWUpdateInPlace(pTensor, gTensor, _flatM1.AsTensor(), _flatM2.AsTensor(), _flatStep, lr, wd, wd > 0.0);

        var updatedVec = pTensor.AsVector();
        _lastFlatAppliedDelta = (Vector<T>)Engine.Subtract(parameters, updatedVec);
        return updatedVec;
    }

    /// <inheritdoc />
    public override Vector<T> ReverseUpdate(Vector<T> updatedParameters, Vector<T> appliedGradients)
    {
        if (updatedParameters is null) throw new ArgumentNullException(nameof(updatedParameters));
        if (appliedGradients is null) throw new ArgumentNullException(nameof(appliedGradients));
        if (updatedParameters.Length != appliedGradients.Length)
        {
            throw new ArgumentException(
                $"Updated parameters length ({updatedParameters.Length}) must match applied gradients length ({appliedGradients.Length}).",
                nameof(appliedGradients));
        }

        if (_lastFlatAppliedDelta is null || _lastFlatAppliedDelta.Length != updatedParameters.Length)
        {
            throw new InvalidOperationException(
                "Muon optimizer flat-vector state is not initialized. ReverseUpdate must be called immediately after UpdateParameters(Vector, Vector).");
        }

        return (Vector<T>)Engine.Add(updatedParameters, _lastFlatAppliedDelta);
    }

    /// <inheritdoc />
    public override void Reset()
    {
        base.Reset();
        ResetOptimizerBuffers();
    }

    private void ResetOptimizerBuffers()
    {
        _tapeMuonMomentum.Clear();
        _tapeAdamFirstMoment.Clear();
        _tapeAdamSecondMoment.Clear();
        _tapeStep = 0;
        _flatM1 = Vector<T>.Empty();
        _flatM2 = Vector<T>.Empty();
        _lastFlatAppliedDelta = null;
        _flatStep = 0;
        _matrixMomentum = null;
    }

    /// <inheritdoc />
    protected override string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        var baseKey = base.GenerateGradientCacheKey(model, X, y);
        return $"{baseKey}_Muon_{_options.InitialLearningRate}_{_options.Momentum}_{_options.NewtonSchulzSteps}";
    }
}

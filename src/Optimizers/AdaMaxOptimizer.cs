using AiDotNet.Tensors.Engines.DirectGpu;
using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Represents an AdaMax optimizer, an extension of Adam that uses the infinity norm.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// AdaMax is an adaptive learning rate optimization algorithm that extends the Adam optimizer.
/// It uses the infinity norm to update parameters, which can make it more robust in certain scenarios.
/// </para>
/// <para><b>For Beginners:</b> AdaMax is like a smart learning assistant that adjusts its learning speed
/// for each piece of information it's trying to learn. It's particularly good at handling different
/// scales of information without getting confused.
/// 
/// Key features:
/// - Adapts the learning rate for each parameter
/// - Uses the maximum (infinity norm) of past gradients, which can be more stable
/// - Good for problems where the gradients can be sparse or have different scales
/// </para>
/// </remarks>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class AdaMaxOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <summary>
    /// Describes this AdaMax instance for the fused-compiled training kernel
    /// (Tensors <c>OptimizerType.AdaMax</c>). AdaMax has no decoupled weight
    /// decay, so WeightDecay is 0. Declines (falls back to eager) when an
    /// adaptive LR or an unmappable scheduler is configured. Verified
    /// fused-vs-eager parity in FusedOptimizerParityTests.
    /// </summary>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        if (_options.UseAdaptiveLearningRate) return false;
        if (!TryGetFusedLrSchedule(out var schedule)) return false;
        config = new Fused.FusedOptimizerConfig(
            Tensors.Engines.Compilation.OptimizerType.AdaMax,
            GetCurrentLearningRate(),
            _options.Beta1, _options.Beta2, _options.Epsilon,
            0f, schedule);
        return true;
    }

    /// <summary>
    /// The configuration options specific to the AdaMax optimizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This field stores the configuration parameters that control the behavior of the AdaMax algorithm,
    /// such as learning rate, beta values, and convergence criteria.
    /// </para>
    /// <para><b>For Beginners:</b> This is like the instruction manual for our learning assistant.
    /// It contains all the settings that determine how the optimizer behaves, such as how fast it learns
    /// and how it balances new information with what it already knows.
    /// </para>
    /// </remarks>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private AdaMaxOptimizerOptions<T, TInput, TOutput> _options => (AdaMaxOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// Initializes a new instance of the AdaMaxOptimizer class.
    /// </summary>
    /// <param name="model">The model to optimize.</param>
    /// <param name="options">The options for configuring the AdaMax optimizer.</param>
    /// <remarks>
    /// <para>
    /// This constructor sets up the AdaMax optimizer with the specified options and components.
    /// If no options are provided, it uses default AdaMaxOptimizerOptions.
    /// </para>
    /// <para><b>For Beginners:</b> This is like setting up your smart learning assistant with specific instructions.
    ///
    /// You can customize:
    /// - How fast it learns (learning rate)
    /// - How it remembers past information (beta parameters)
    /// - How long it should try to learn (max iterations)
    /// - And many other aspects of its learning process
    ///
    /// If you don't provide custom settings, it will use default settings that work well in many situations.
    /// </para>
    /// </remarks>
    public AdaMaxOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        AdaMaxOptimizerOptions<T, TInput, TOutput>? options = null,
        IEngine? engine = null)
        : base(model, options ?? new())
    {
        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Creates an AdaMax optimizer for minimizing a plain function, with no model attached.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Use this with <see cref="GradientBasedOptimizerBase{T, TInput, TOutput}.Minimize(Vector{T}, Func{Vector{T}, ValueTuple{T, Vector{T}}}, int, T)"/>
    /// when you want to minimize a mathematical function directly rather than train a model.
    /// <see cref="Optimize"/> requires a model and is not available on an instance created
    /// this way.
    /// </para>
    /// <para><b>For Beginners:</b> The constructor above asks for a model because it is set up
    /// to tune that model against training data. If all you have is a formula you want to make
    /// as small as possible, there is no model to hand over — use this factory instead.
    /// </para>
    /// </remarks>
    /// <param name="options">The optimizer-specific options. If null, defaults are used.</param>
    public static AdaMaxOptimizer<T, TInput, TOutput> CreateForFunction(
        AdaMaxOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(options);

    /// <summary>
    /// Backs <see cref="CreateForFunction"/>: the same setup with no model.
    /// </summary>
    private AdaMaxOptimizer(AdaMaxOptimizerOptions<T, TInput, TOutput>? options)
        : base(null, options ?? new())
    {
        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Initializes the adaptive parameters for the AdaMax optimizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method sets up the initial state of the optimizer, including the learning rate and time step.
    /// </para>
    /// <para><b>For Beginners:</b> This is like resetting your learning assistant to its starting point.
    /// 
    /// It does two main things:
    /// 1. Sets the initial learning speed (learning rate) based on the options you provided
    /// 2. Resets the time step to 0, which is like starting a new learning session
    /// 
    /// This method is called when you first create the optimizer and can be called again if you want to restart the learning process.
    /// </para>
    /// </remarks>
    protected override void InitializeAdaptiveParameters()
    {
        base.InitializeAdaptiveParameters();
        // Learning rate is now set by base class from options.InitialLearningRate
    }

    /// <inheritdoc/>
    protected override bool SupportsModelOwnStep => true;

    /// <summary>
    /// Performs the optimization process using the AdaMax algorithm.
    /// </summary>
    /// <param name="inputData">The input data for optimization, including training data and targets.</param>
    /// <returns>The result of the optimization process, including the best solution found.</returns>
    /// <remarks>
    /// <para>
    /// This method implements the core optimization loop of the AdaMax algorithm. It iteratively improves
    /// the solution by calculating gradients, updating parameters, and evaluating the current solution.
    /// </para>
    /// <para><b>For Beginners:</b> This method is like a smart learning process that tries to find the best answer.
    /// 
    /// Here's what it does:
    /// 1. Starts with a random guess (solution)
    /// 2. Repeatedly tries to improve the guess:
    ///    - Calculates how to change the guess to make it better (gradient)
    ///    - Updates the guess based on this information
    ///    - Checks if the new guess is the best one so far
    /// 3. Stops when it has tried a certain number of times or when the improvement becomes very small
    /// 
    /// It's like playing a game where you're trying to find a hidden treasure, and after each step,
    /// you get a hint about which direction to go next.
    /// </para>
    /// <para><b>DataLoader Integration:</b> This method uses the DataLoader API for efficient batch processing.
    /// It creates a batcher using <see cref="GradientBasedOptimizerBase{T,TInput,TOutput}.CreateBatcher"/>
    /// and notifies the sampler of epoch starts using
    /// <see cref="GradientBasedOptimizerBase{T,TInput,TOutput}.NotifyEpochStart"/>.
    /// </para>
    /// </remarks>
    public override OptimizationResult<T, TInput, TOutput> Optimize(OptimizationInputData<T, TInput, TOutput> inputData)
    {
        ValidationHelper<T>.ValidateInputData(inputData);

        var currentSolution = InitializeWorkingSolution(inputData.XTrain);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();
        var previousStepData = new OptimizationStepData<T, TInput, TOutput>();

        // Reset the NN tape-side accumulators + bias-correction step count.
        // They use parameter-tensor-keyed dictionaries (_tapeM/_tapeU) and a
        // separate _tapeStep counter that PERSIST across Optimize calls
        // on the same optimizer instance. Without this clear, a second
        // Optimize call on the same optimizer would carry the prior run's
        // first/inf moments AND a pre-advanced bias-correction counter,
        // biasing every per-parameter step from iteration 1.
        _tapeM.Clear();
        _tapeU.Clear();
        _tapeStep = 0;
        InitializeAdaptiveParameters();

        for (int epoch = 0; epoch < _options.MaxIterations; epoch++)
        {
            NotifyEpochStart(epoch);
            var batcher = CreateBatcher(inputData, _options.BatchSize, epoch);

            foreach (var (xBatch, yBatch, batchIndices) in batcher.GetBatches())
            {
                if (TryModelOwnStep(currentSolution, xBatch, yBatch)) continue;   // the network's own step; see GradientBasedOptimizerBase
                var gradient = CalculateGradient(currentSolution, xBatch, yBatch);
                var newSolution = UpdateSolution(currentSolution, gradient);
                currentSolution = newSolution;
            }

            var currentStepData = EvaluateSolution(currentSolution, inputData);
            UpdateBestSolution(currentStepData, ref bestStepData);

            UpdateAdaptiveParameters(currentStepData, previousStepData);

            if (UpdateIterationHistoryAndCheckEarlyStopping(epoch, bestStepData))
            {
                return CreateOptimizationResult(bestStepData, inputData);
            }

            if (IsConvergedAgainstPreviousEpoch(epoch, currentStepData, previousStepData, _options.Tolerance))
            {
                // H6 convergence fix (PR #1364): compare CURRENT vs PREVIOUS
                // epoch (not bestStepData — UpdateBestSolution copies
                // currentStepData into bestStepData on epoch 0, so |best -
                // current| = 0 < tolerance would falsely converge). Skip
                // check on epoch 0 where previousStepData is the pre-training
                // baseline. Helper is on GradientBasedOptimizerBase.
                return CreateOptimizationResult(bestStepData, inputData);
            }

            previousStepData = currentStepData;
        }

        return CreateOptimizationResult(bestStepData, inputData);
    }

    /// <summary>
    /// Updates the current solution using the AdaMax update rule.
    /// </summary>
    /// <param name="currentSolution">The current solution being optimized.</param>
    /// <param name="gradient">The calculated gradient for the current solution.</param>
    /// <returns>A new solution with updated parameters.</returns>
    /// <remarks>
    /// <para>
    /// This method applies the AdaMax update rule to adjust the parameters of the current solution.
    /// It uses moment estimates and the infinity norm to adapt the learning rate for each parameter.
    /// </para>
    /// <para><b>For Beginners:</b> This method fine-tunes our current guess to make it better.
    /// 
    /// Imagine you're adjusting the volume and bass on a stereo:
    /// - The current solution is like the current settings
    /// - The gradient tells us how to adjust each knob
    /// - We don't just follow the gradient directly; we use some clever math (AdaMax rules) to decide
    ///   how much to turn each knob
    /// - This clever math helps us avoid overreacting to any single piece of information
    /// 
    /// The result is a new, slightly improved set of stereo settings (or in our case, a better solution).
    /// </para>
    /// </remarks>
    protected override IFullModel<T, TInput, TOutput> UpdateSolution(IFullModel<T, TInput, TOutput> currentSolution, Vector<T> gradient)
    {
        // #1413 CONSOLIDATION: NN solutions go through base.UpdateSolution
        // which synthesizes a TapeStepContext and delegates to Step
        // (one source of truth, matches PyTorch/TF/JAX). Other solutions
        // (regression, clustering, classical models) step on their joined parameters.
        if (currentSolution is AiDotNet.Interfaces.INeuralNetwork<T>)
        {
            return base.UpdateSolution(currentSolution, gradient);
        }

        return StepJoinedSolution(currentSolution, gradient);
    }

    // Per-parameter AdaMax state for tape-based training
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeM = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeU = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private int _tapeStep;

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        _tapeStep++;

        T beta1 = NumOps.FromDouble(_options.Beta1);
        T oneMinusBeta1 = NumOps.FromDouble(1 - _options.Beta1);
        T beta2 = NumOps.FromDouble(_options.Beta2);
        T alpha = NumOps.Divide(CurrentLearningRate, NumOps.FromDouble(1 - Math.Pow(_options.Beta1, _tapeStep)));
        T epsilon = NumOps.FromDouble(1e-8);

        // GPU-resident step; CPU fallback per-param when not GPU-resident.
        bool gpuAdam = typeof(T) == typeof(float)
            && AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine;

        double learningRateValue = NumOps.ToDouble(CurrentLearningRate);
        // One whole-parameter-list GPU step for every eligible parameter; the loop below skips the ones it
        // updated and runs every other parameter (and all of them, when the list step declines) as before.
        var gpuListUpdated = gpuAdam
            ? GpuListOptimizerStep<T>.TryApply(context, Engine, "TryAdamaxStepMultiTensor", 2,
                p => new[]
                {
                    GpuListOptimizerStep<T>.GetOrAddState(_tapeM, p, q => CreateOptimizerStateTensor(q._shape, gpuAdam)),
                    GpuListOptimizerStep<T>.GetOrAddState(_tapeU, p, q => CreateOptimizerStateTensor(q._shape, gpuAdam))
                },
                (float)learningRateValue, (float)_options.Beta1, (float)_options.Beta2, 1e-8f, 0f, _tapeStep)
            : null;
        foreach (var param in context.Parameters)
        {
            if (gpuListUpdated is not null && gpuListUpdated.Contains(param)) continue;
            // True sparse scatter Adamax: per-row update of m + u + param.
            // Existing momentum can still move rows absent from this step; retain the full update in that case.
            if (!_tapeM.ContainsKey(param) && SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param))
            {
                if (!_tapeM.TryGetValue(param, out var mSp)) { mSp = new Tensor<T>(param._shape); _tapeM[param] = mSp; }
                if (!_tapeU.TryGetValue(param, out var uSp)) { uSp = new Tensor<T>(param._shape); _tapeU[param] = uSp; }
                double bc1 = 1.0 - Math.Pow(_options.Beta1, _tapeStep);
                if (SparseEmbeddingOptimizerHelpers.TryApplyAdamaxSparse(
                        param, mSp, uSp,
                        learningRateValue,
                        _options.Beta1, _options.Beta2, bc1, eps: 1e-8, weightDecay: 0.0))
                {
                    continue;
                }
            }

            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            if (!_tapeM.TryGetValue(param, out var m)) { m = CreateOptimizerStateTensor(param._shape, gpuAdam); _tapeM[param] = m; }
            if (!_tapeU.TryGetValue(param, out var u)) { u = CreateOptimizerStateTensor(param._shape, gpuAdam); _tapeU[param] = u; }

            if (gpuAdam && param.Length == grad.Length
                && AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryAdamaxStep((Tensor<float>)(object)param, (Tensor<float>)(object)grad, (Tensor<float>)(object)m, (Tensor<float>)(object)u,
                    (float)learningRateValue, (float)_options.Beta1, (float)_options.Beta2, 1e-8f, 0f, _tapeStep))
                continue;

            if (TryFusedHostAdamaxStep(param, grad, m, u,
                learningRateValue / (1.0 - Math.Pow(_options.Beta1, _tapeStep)),
                _options.Beta1, _options.Beta2, 1e-8))
                continue;

            // m = beta1 * m + (1 - beta1) * grad
            Engine.TensorCopy(Engine.TensorAdd(Engine.TensorMultiplyScalar(m, beta1), Engine.TensorMultiplyScalar(grad, oneMinusBeta1)), m);

            // u = max(beta2 * u, |grad|)
            Engine.TensorCopy(Engine.TensorMax(Engine.TensorMultiplyScalar(u, beta2), Engine.TensorAbs(grad)), u);

            // param -= alpha * m / (u + epsilon)
            var denom = Engine.TensorAddScalar(u, epsilon);
            var update = Engine.TensorDivide(Engine.TensorMultiplyScalar(m, alpha), denom);
            Engine.TensorSubtractInPlace(param, update);
        }
    }

    /// <summary>
    /// Updates the adaptive parameters of the optimizer based on the current and previous optimization steps.
    /// </summary>
    /// <param name="currentStepData">Data from the current optimization step.</param>
    /// <param name="previousStepData">Data from the previous optimization step.</param>
    /// <remarks>
    /// <para>
    /// This method adjusts the learning rate based on the performance of the current solution compared to the previous one.
    /// If adaptive learning rate is enabled, it increases or decreases the learning rate accordingly.
    /// </para>
    /// <para><b>For Beginners:</b> This method adjusts how big steps we take in our learning process.
    /// 
    /// It's like learning to ride a bike:
    /// - If you're doing better (not falling as much), you might try to pedal a bit faster (increase learning rate)
    /// - If you're struggling more, you might slow down a bit (decrease learning rate)
    /// - There's a limit to how fast or slow you can go (min and max learning rates)
    /// 
    /// This helps the optimizer to learn efficiently: not too slow, but also not so fast that it becomes unstable.
    /// </para>
    /// </remarks>
    protected override void UpdateAdaptiveParameters(OptimizationStepData<T, TInput, TOutput> currentStepData, OptimizationStepData<T, TInput, TOutput> previousStepData)
    {
        base.UpdateAdaptiveParameters(currentStepData, previousStepData);

        if (_options.UseAdaptiveLearningRate)
        {
            if (NumOps.GreaterThan(currentStepData.FitnessScore, previousStepData.FitnessScore))
            {
                CurrentLearningRate = NumOps.Multiply(CurrentLearningRate, NumOps.FromDouble(_options.LearningRateIncreaseFactor));
            }
            else
            {
                CurrentLearningRate = NumOps.Multiply(CurrentLearningRate, NumOps.FromDouble(_options.LearningRateDecreaseFactor));
            }

            CurrentLearningRate = MathHelper.Clamp(CurrentLearningRate,
                NumOps.FromDouble(_options.MinLearningRate),
                NumOps.FromDouble(_options.MaxLearningRate));
        }
    }


    /// <summary>
    /// Gets the current options of the AdaMax optimizer.
    /// </summary>
    /// <returns>The current AdaMaxOptimizerOptions.</returns>
    /// <remarks>
    /// <para>
    /// This method returns the current configuration options of the AdaMax optimizer.
    /// </para>
    /// <para><b>For Beginners:</b> This method lets you see the current settings of your learning assistant.
    /// 
    /// It's like checking the current settings on your study robot:
    /// - You can see how fast it's set to work (learning rate)
    /// - How much it remembers from past lessons (beta parameters)
    /// - How long it's supposed to study for (max iterations)
    /// 
    /// This is useful if you want to know exactly how your optimizer is currently configured.
    /// </para>
    /// </remarks>
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _options;
    }

    /// <summary>
    /// Generates a unique key for caching gradients specific to the AdaMax optimizer.
    /// </summary>
    /// <param name="model">The current model being optimized.</param>
    /// <param name="X">The input data matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <returns>A string that uniquely identifies the gradient for the given model, data, and optimizer state.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a unique identifier for caching gradients. It extends the base gradient cache key
    /// with AdaMax-specific parameters to ensure that cached gradients are only reused when all relevant
    /// conditions are identical.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a special label for storing and retrieving
    /// calculated gradients.
    /// 
    /// Imagine you're solving a math problem:
    /// - The "base key" is like writing down the problem you're solving
    /// - Adding "AdaMax" tells us we're using this specific method to solve it
    /// - Including Beta1, Beta2, and t (time step) is like noting which specific tools and at what stage we're using them
    /// 
    /// This helps us quickly find the right answer if we've solved a very similar problem before,
    /// saving time and effort.
    /// </para>
    /// </remarks>
    protected override string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        var baseKey = base.GenerateGradientCacheKey(model, X, y);
        return $"{baseKey}_AdaMax_{_options.Beta1}_{_options.Beta2}";
    }

    #region GPU Training Support

    #endregion

    /// <summary>
    /// Zero-allocation, single-pass SIMD host AdaMax update for contiguous <see cref="float"/> and <see cref="double"/> tensors.
    /// </summary>
    private bool TryFusedHostAdamaxStep(
        Tensor<T> param, Tensor<T> grad, Tensor<T> m, Tensor<T> u,
        double alpha, double beta1, double beta2, double epsilon)
    {
        if (Engine.SupportsGpu || param.Length != grad.Length || param.Length != m.Length || param.Length != u.Length
            || !param.IsContiguous || !grad.IsContiguous || !m.IsContiguous || !u.IsContiguous)
            return false;

        int length = param.Length;
        if (length == 0)
            return true;

        if (typeof(T) == typeof(float))
        {
            var pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var mA = ((Tensor<float>)(object)m).GetCpuBackingForContiguousWrite(out int mO);
            var uA = ((Tensor<float>)(object)u).GetCpuBackingForContiguousWrite(out int uO);
            var gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(mA, mO, length)
                || !CoversHostRange(uA, uO, length) || !CoversHostRange(gA, gO, length))
                return false;

            float a = (float)alpha;
            float b1 = (float)beta1;
            float omb1 = (float)(1.0 - beta1);
            float b2 = (float)beta2;
            float eps = (float)epsilon;

            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<float>.Count)
            {
                int vecLen = System.Numerics.Vector<float>.Count;
                int limit = length - vecLen;
                var vAlpha = new System.Numerics.Vector<float>(a);
                var vB1 = new System.Numerics.Vector<float>(b1);
                var vOmb1 = new System.Numerics.Vector<float>(omb1);
                var vB2 = new System.Numerics.Vector<float>(b2);
                var vEps = new System.Numerics.Vector<float>(eps);

                for (; i <= limit; i += vecLen)
                {
                    var vp = new System.Numerics.Vector<float>(pA, pO + i);
                    var vg = new System.Numerics.Vector<float>(gA, gO + i);
                    var vm = new System.Numerics.Vector<float>(mA, mO + i);
                    var vu = new System.Numerics.Vector<float>(uA, uO + i);

                    vm = vB1 * vm + vOmb1 * vg;
                    vu = System.Numerics.Vector.Max(vB2 * vu, System.Numerics.Vector.Abs(vg));
                    vm.CopyTo(mA, mO + i);
                    vu.CopyTo(uA, uO + i);

                    (vp - (vAlpha * vm) / (vu + vEps)).CopyTo(pA, pO + i);
                }
            }
            for (; i < length; i++)
            {
                float g = gA[gO + i];
                float mi = b1 * mA[mO + i] + omb1 * g;
                float ui = Math.Max(b2 * uA[uO + i], Math.Abs(g));
                mA[mO + i] = mi;
                uA[uO + i] = ui;

                pA[pO + i] -= (a * mi) / (ui + eps);
            }
        }
        else if (typeof(T) == typeof(double))
        {
            var pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var mA = ((Tensor<double>)(object)m).GetCpuBackingForContiguousWrite(out int mO);
            var uA = ((Tensor<double>)(object)u).GetCpuBackingForContiguousWrite(out int uO);
            var gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(mA, mO, length)
                || !CoversHostRange(uA, uO, length) || !CoversHostRange(gA, gO, length))
                return false;

            double omb1 = 1.0 - beta1;

            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<double>.Count)
            {
                int vecLen = System.Numerics.Vector<double>.Count;
                int limit = length - vecLen;
                var vAlpha = new System.Numerics.Vector<double>(alpha);
                var vB1 = new System.Numerics.Vector<double>(beta1);
                var vOmb1 = new System.Numerics.Vector<double>(omb1);
                var vB2 = new System.Numerics.Vector<double>(beta2);
                var vEps = new System.Numerics.Vector<double>(epsilon);

                for (; i <= limit; i += vecLen)
                {
                    var vp = new System.Numerics.Vector<double>(pA, pO + i);
                    var vg = new System.Numerics.Vector<double>(gA, gO + i);
                    var vm = new System.Numerics.Vector<double>(mA, mO + i);
                    var vu = new System.Numerics.Vector<double>(uA, uO + i);

                    vm = vB1 * vm + vOmb1 * vg;
                    vu = System.Numerics.Vector.Max(vB2 * vu, System.Numerics.Vector.Abs(vg));
                    vm.CopyTo(mA, mO + i);
                    vu.CopyTo(uA, uO + i);

                    (vp - (vAlpha * vm) / (vu + vEps)).CopyTo(pA, pO + i);
                }
            }
            for (; i < length; i++)
            {
                double g = gA[gO + i];
                double mi = beta1 * mA[mO + i] + omb1 * g;
                double ui = Math.Max(beta2 * uA[uO + i], Math.Abs(g));
                mA[mO + i] = mi;
                uA[uO + i] = ui;

                pA[pO + i] -= (alpha * mi) / (ui + epsilon);
            }
        }
        else
        {
            return false;
        }

        param.IncrementVersion();
        m.IncrementVersion();
        u.IncrementVersion();
        return true;
    }
}

using AiDotNet.Tensors.Engines.DirectGpu;
using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements the Momentum optimization algorithm for gradient-based optimization.
/// </summary>
/// <remarks>
/// <para>
/// The Momentum optimizer is an extension of gradient descent that helps accelerate the optimization process
/// in relevant directions and dampens oscillations. It does this by adding a fraction of the update vector
/// of the past time step to the current update vector.
/// </para>
/// <para><b>For Beginners:</b>
/// Imagine you're rolling a ball down a hill to find the lowest point. The Momentum optimizer is like giving
/// that ball some "memory" of its previous movements. This helps it move faster in consistent directions and
/// resist getting stuck in small bumps or divots along the way.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class MomentumOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// Maps onto the fused <c>SGDMomentum</c> kernel, which carries the momentum coefficient in
    /// <c>Beta1</c> — see <c>CompiledTrainingPlan</c>'s SGDMomentum case, which calls
    /// <c>SgdMomentumUpdateSimd(param, grad, velocity, len, lr, b1, nesterov: false)</c>, or its
    /// learning-rate-in-velocity variant when
    /// <see cref="MomentumOptimizerOptions{T, TInput, TOutput}.VelocityIncludesLearningRate"/> is set.
    /// </para>
    /// <para>
    /// Returns false when this instance adapts its learning rate OR its momentum during training. The
    /// fused plan bakes both values in when the plan is built, so an adapting instance would silently
    /// train at whatever the values happened to be at build time — the eager tape is correct for it.
    /// </para>
    /// </remarks>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        if (_options.UseAdaptiveLearningRate) return false;
        if (_options.UseAdaptiveMomentum) return false;
        if (!TryGetFusedLrSchedule(out var schedule)) return false;
        // The kernel has both velocity forms. The plan runs the one the eager step runs, whether or not the rate changes:
        // a velocity handed from one path to the other must mean the same thing in both.
        config = new Fused.FusedOptimizerConfig(
            Tensors.Engines.Compilation.OptimizerType.SGDMomentum,
            GetCurrentLearningRate(),
            Convert.ToDouble(CurrentMomentum),   // Beta1 carries the momentum coefficient
            0f, 0f, 0f, schedule)
        {
            Extras = _options.VelocityIncludesLearningRate
                ? new Tensors.Engines.Compilation.FusedOptimizerExtras { VelocityIncludesLearningRate = true }
                : null,
        };
        return true;
    }

    /// <summary>
    /// The configuration options specific to the Momentum optimizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This field stores the configuration parameters that control the behavior of the Momentum algorithm,
    /// such as initial momentum value, learning rate, and adaptive parameter settings.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like the instruction manual for your ball-rolling experiment. It contains all the settings
    /// that determine how the ball behaves - how fast it starts rolling (learning rate), how much it remembers
    /// its previous direction (momentum), and whether these properties change automatically during the experiment.
    /// </para>
    /// </remarks>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private MomentumOptimizerOptions<T, TInput, TOutput> _options => (MomentumOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// Initializes a new instance of the MomentumOptimizer class.
    /// </summary>
    /// <param name="model">The model to optimize.</param>
    /// <param name="options">The options for configuring the Momentum optimizer.</param>
    /// <remarks>
    /// <para>
    /// This constructor sets up the optimizer with the provided options and dependencies. If no options are provided,
    /// it uses default settings.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like setting up your ball-rolling experiment. You're deciding on the properties of the ball
    /// (like its size and bounciness) and the hill (like its steepness and texture).
    /// </para>
    /// </remarks>
    public MomentumOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        MomentumOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, options ?? new())
    {
        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Creates a momentum optimizer for minimizing a plain function, with no model attached.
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
    public static MomentumOptimizer<T, TInput, TOutput> CreateForFunction(
        MomentumOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(options);

    /// <summary>
    /// Backs <see cref="CreateForFunction"/>: the same setup with no model.
    /// </summary>
    private MomentumOptimizer(MomentumOptimizerOptions<T, TInput, TOutput>? options)
        : base(null, options ?? new())
    {
        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Initializes adaptive parameters for the optimization process.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method sets up the initial learning rate and momentum for the optimization process based on the options provided.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like setting the initial speed of your ball (learning rate) and how much it remembers its previous
    /// movements (momentum) before you start rolling it down the hill.
    /// </para>
    /// </remarks>
    protected override void InitializeAdaptiveParameters()
    {
        base.InitializeAdaptiveParameters();
        ResetLearningRateToSchedule();
        CurrentMomentum = NumOps.FromDouble(_options.InitialMomentum);
    }

    /// <inheritdoc/>
    protected override bool SupportsModelOwnStep => true;

    /// <summary>
    /// Performs the optimization process using the Momentum algorithm.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method implements the main optimization loop. It iterates through the data, calculating gradients,
    /// updating the velocity (momentum), and adjusting the model parameters accordingly.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is the actual process of rolling the ball down the hill. In each step, you're calculating which way
    /// the ball should roll (gradient), how fast it's moving (velocity), and where it ends up (new solution).
    /// You keep doing this until the ball finds the lowest point or you've rolled it enough times.
    /// </para>
    /// <para><b>DataLoader Integration:</b>
    /// This optimizer now uses the DataLoader batching infrastructure which supports:
    /// - Custom samplers (weighted, stratified, curriculum, importance, active learning)
    /// - Reproducible shuffling via RandomSeed
    /// - Option to drop incomplete final batches
    /// Set these options via GradientBasedOptimizerOptions.DataSampler, ShuffleData, DropLastBatch, and RandomSeed.
    /// </para>
    /// </remarks>
    /// <param name="inputData">The input data for the optimization process.</param>
    /// <returns>The result of the optimization process.</returns>
    public override OptimizationResult<T, TInput, TOutput> Optimize(OptimizationInputData<T, TInput, TOutput> inputData)
    {
        ValidationHelper<T>.ValidateInputData(inputData);

        // Initialize with random solution
        var currentSolution = InitializeWorkingSolution(inputData.XTrain);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();
        var previousStepData = PrepareAndEvaluateSolution(currentSolution, inputData);

        // Clear the tape-side velocity so a reused optimizer instance starts a new
        // run with fresh momentum instead of bleeding the previous run's.
        _tapeMomentum.Clear();
        InitializeAdaptiveParameters();

        for (int epoch = 0; epoch < _options.MaxIterations; epoch++)
        {
            // Notify sampler of new epoch (for curriculum/self-paced learning)
            NotifyEpochStart(epoch);

            // Create batcher for the current epoch using DataLoader infrastructure
            var batcher = CreateBatcher(inputData, _options.BatchSize, epoch);

            foreach (var (xBatch, yBatch, batchIndices) in batcher.GetBatches())
            {
                // Calculate gradient on the batch
                if (TryModelOwnStep(currentSolution, xBatch, yBatch)) continue;   // the network's own step; see GradientBasedOptimizerBase
                var gradient = CalculateGradient(currentSolution, xBatch, yBatch);

                currentSolution = UpdateSolution(currentSolution, gradient);
            }

            // Evaluate after processing all batches in the epoch
            var currentStepData = EvaluateSolution(currentSolution, inputData);
            UpdateBestSolution(currentStepData, ref bestStepData);
            UpdateAdaptiveParameters(currentStepData, previousStepData);

            // Check early stopping criteria
            if (UpdateIterationHistoryAndCheckEarlyStopping(epoch, bestStepData))
            {
                return CreateOptimizationResult(bestStepData, inputData);
            }

            // H6 convergence fix (PR #1364): compare CURRENT vs PREVIOUS epoch
            // (not bestStepData — UpdateBestSolution would falsely report
            // converged on epoch 0 because best == current after the copy)
            // AND skip the check on epoch 0 where previousStepData is the
            // pre-training baseline. Lifted to GradientBasedOptimizerBase
            // helper so every gradient optimizer satisfies the same contract.
            if (IsConvergedAgainstPreviousEpoch(epoch, currentStepData, previousStepData, _options.Tolerance))
            {
                return CreateOptimizationResult(bestStepData, inputData);
            }

            previousStepData = currentStepData;
        }

        return CreateOptimizationResult(bestStepData, inputData);
    }

    /// <summary>
    /// Takes one momentum step from the current solution.
    /// </summary>
    /// <param name="currentSolution">The current model solution.</param>
    /// <param name="velocity">The loss gradient. The step accumulates it into the velocity itself.</param>
    /// <returns>The solution after the step.</returns>
    protected override IFullModel<T, TInput, TOutput> UpdateSolution(IFullModel<T, TInput, TOutput> currentSolution, Vector<T> velocity)
    {
        // #1413 CONSOLIDATION: NN solutions go through base.UpdateSolution
        // which synthesizes a TapeStepContext and delegates to Step
        // (one source of truth, matches PyTorch/TF/JAX). Other solutions
        // (regression, clustering, classical models) step on their joined parameters.
        if (currentSolution is AiDotNet.Interfaces.INeuralNetwork<T>)
        {
            return base.UpdateSolution(currentSolution, velocity);
        }

        return StepJoinedSolution(currentSolution, velocity);
    }


    // Per-parameter velocity for tape-based training. Named _tapeVelocity up to 0.236.1, when it always carried the
    // learning rate; see RateScaledVelocityOfEarlierVersions.
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeMomentum = new(TensorReferenceComparer<Tensor<T>>.Instance);

    /// <inheritdoc />
    private protected override (string SavedAs, string Field)? RateScaledVelocityOfEarlierVersions
        => ("_tapeVelocity", nameof(_tapeMomentum));

    /// <inheritdoc />
    private protected override bool VelocityCarriesLearningRate => _options.VelocityIncludesLearningRate;

    /// <inheritdoc />
    protected override void ValidateRestoredOptions(OptimizationAlgorithmOptions<T, TInput, TOutput> options)
    {
        base.ValidateRestoredOptions(options);
        if (options is MomentumOptimizerOptions<T, TInput, TOutput> restored) restored.KeepVelocityFormOf(_options);
    }

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        bool gpuAdam = typeof(T) == typeof(float)
            && AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine;
        double learningRate = NumOps.ToDouble(CurrentLearningRate);
        double momentum = NumOps.ToDouble(CurrentMomentum);
        bool rateInVelocity = _options.VelocityIncludesLearningRate;

        foreach (var param in context.Parameters)
        {
            // Sparse scatter of the touched rows. Without momentum there is no velocity, so both forms are plain SGD;
            // with momentum every row moves and the dense path below runs.
            if (!gpuAdam && momentum == 0.0 && SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param))
            {
                if (SparseEmbeddingOptimizerHelpers.TryApplySgdSparse(
                        param, velocity: null, learningRate, momentum: 0.0, weightDecay: 0.0))
                {
                    continue;
                }
            }

            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            if (!_tapeMomentum.TryGetValue(param, out var vel)) { vel = CreateOptimizerStateTensor(param._shape, gpuAdam); _tapeMomentum[param] = vel; }

            // Host fast path: velocity and parameter updated in one exact pass over the arrays (see TryFusedHostStep).
            if (TryFusedHostStep(param, grad, vel))
                continue;

            // velocity = momentum * velocity + grad; param -= lr * velocity (the classic form scales grad by lr instead)
            var added = rateInVelocity ? Engine.TensorMultiplyScalar(grad, CurrentLearningRate) : grad;
            var velNew = Engine.TensorAdd(Engine.TensorMultiplyScalar(vel, CurrentMomentum), added);
            Engine.TensorCopy(velNew, vel);
            Engine.TensorSubtractInPlace(param, rateInVelocity ? vel : Engine.TensorMultiplyScalar(vel, CurrentLearningRate));
        }
    }

    /// <summary>
    /// One momentum step on a host parameter in a single pass: velocity = momentum * velocity + grad, then
    /// parameter -= lr * velocity (the classic form scales grad instead), both in place, chunked across the pool.
    /// </summary>
    /// <remarks>
    /// The tensor-op path builds momentum * velocity, the sum and lr * velocity as new tensors and copies the sum back:
    /// three parameter-sized allocations per parameter per step, 680 MB over five FasterRCNN steps in an allocation
    /// trace. Same arithmetic, element for element. False (nothing done) for a GPU engine, an element type other than
    /// float or double, or a layout without zero-copy host arrays.
    /// </remarks>
    private bool TryFusedHostStep(Tensor<T> param, Tensor<T> grad, Tensor<T> velocity)
    {
        if (Engine.SupportsGpu || param.Length != grad.Length || param.Length != velocity.Length
            || !param.IsContiguous || !grad.IsContiguous || !velocity.IsContiguous)
            return false;

        if (typeof(T) == typeof(float))
        {
            var p = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var v = ((Tensor<float>)(object)velocity).GetCpuBackingForContiguousWrite(out int vO);
            var g = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(p, pO, param.Length) || !CoversHostRange(v, vO, param.Length)
                || !CoversHostRange(g, gO, param.Length)) return false;
            float momentum = (float)NumOps.ToDouble(CurrentMomentum), lr = (float)NumOps.ToDouble(CurrentLearningRate);
            HostMomentumStep(p, pO, g, gO, v, vO, param.Length, momentum, lr, _options.VelocityIncludesLearningRate);
        }
        else if (typeof(T) == typeof(double))
        {
            var p = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var v = ((Tensor<double>)(object)velocity).GetCpuBackingForContiguousWrite(out int vO);
            var g = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(p, pO, param.Length) || !CoversHostRange(v, vO, param.Length)
                || !CoversHostRange(g, gO, param.Length)) return false;
            HostMomentumStep(p, pO, g, gO, v, vO, param.Length, NumOps.ToDouble(CurrentMomentum),
                NumOps.ToDouble(CurrentLearningRate), _options.VelocityIncludesLearningRate);
        }
        else
        {
            return false;
        }

        param.IncrementVersion();
        velocity.IncrementVersion();
        return true;
    }

    // Elements per parallel chunk of the host momentum step: bandwidth-bound, so chunks large enough to stream.
    private const int HostMomentumChunk = 64 * 1024;

    private static void HostMomentumStep<TNum>(TNum[] param, int pOffset, TNum[] grad, int gOffset, TNum[] velocity,
        int vOffset, int length, TNum momentum, TNum lr, bool rateInVelocity)
        where TNum : struct
    {
        int chunks = (length + HostMomentumChunk - 1) / HostMomentumChunk;
        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, chunks, length, chunk =>
        {
            int start = chunk * HostMomentumChunk, end = Math.Min(length, start + HostMomentumChunk);
            var p = param.AsSpan(pOffset + start, end - start);
            var g = grad.AsSpan(gOffset + start, end - start);
            var v = velocity.AsSpan(vOffset + start, end - start);
            var vMomentum = new System.Numerics.Vector<TNum>(momentum);
            var vLr = new System.Numerics.Vector<TNum>(lr);
            int width = System.Numerics.Vector<TNum>.Count, i = 0;
            var pv = System.Runtime.InteropServices.MemoryMarshal.Cast<TNum, System.Numerics.Vector<TNum>>(p);
            var gv = System.Runtime.InteropServices.MemoryMarshal.Cast<TNum, System.Numerics.Vector<TNum>>(g);
            var vv = System.Runtime.InteropServices.MemoryMarshal.Cast<TNum, System.Numerics.Vector<TNum>>(v);
            if (rateInVelocity)
            {
                for (int k = 0; k < vv.Length; k++)
                {
                    vv[k] = (vMomentum * vv[k]) + (vLr * gv[k]);
                    pv[k] -= vv[k];
                }
            }
            else
            {
                for (int k = 0; k < vv.Length; k++)
                {
                    vv[k] = (vMomentum * vv[k]) + gv[k];
                    pv[k] -= vLr * vv[k];
                }
            }

            i = vv.Length * width;
            for (; i < v.Length; i++)
            {
                // Same expression on the scalar tail, through Vector<TNum> of one lane width's worth of math.
                var tailV = new System.Numerics.Vector<TNum>(v[i]);
                var tailG = new System.Numerics.Vector<TNum>(g[i]);
                var tailP = new System.Numerics.Vector<TNum>(p[i]);
                tailV = (vMomentum * tailV) + (rateInVelocity ? vLr * tailG : tailG);
                v[i] = tailV[0];
                p[i] = (tailP - (rateInVelocity ? tailV : vLr * tailV))[0];
            }
        }, deterministicSafe: true);
    }

    /// <summary>
    /// Resets the legacy vector, and per-parameter tape velocity state.
    /// </summary>
    /// <remarks>
    /// The base reset restores shared optimizer state, but momentum history belongs to this optimizer.
    /// Retaining either store makes the first step of a restarted training run depend on the previous run.
    /// </remarks>
    public override void Reset()
    {
        base.Reset();
        _tapeMomentum.Clear();
        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Updates the adaptive parameters of the optimizer based on the current and previous optimization steps.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method adjusts the learning rate and momentum based on the performance of the current step compared to the previous step.
    /// If improvement is seen, the learning rate and momentum may be increased, otherwise they may be decreased.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like adjusting how you roll the ball based on how well you're doing. If you're getting closer to the bottom of the hill,
    /// you might roll the ball a bit faster or give it more momentum. If you're not improving, you might slow down or reduce the momentum
    /// to be more careful.
    /// </para>
    /// </remarks>
    /// <param name="currentStepData">Data from the current optimization step.</param>
    /// <param name="previousStepData">Data from the previous optimization step.</param>
    protected override void UpdateAdaptiveParameters(OptimizationStepData<T, TInput, TOutput> currentStepData, OptimizationStepData<T, TInput, TOutput> previousStepData)
    {
        base.UpdateAdaptiveParameters(currentStepData, previousStepData);

        if (_options.UseAdaptiveLearningRate)
        {
            if (FitnessCalculator.IsBetterFitness(currentStepData.FitnessScore, previousStepData.FitnessScore))
            {
                CurrentLearningRate = NumOps.Multiply(CurrentLearningRate, NumOps.FromDouble(_options.LearningRateIncreaseFactor));
            }
            else
            {
                CurrentLearningRate = NumOps.Multiply(CurrentLearningRate, NumOps.FromDouble(_options.LearningRateDecreaseFactor));
            }

            CurrentLearningRate = MathHelper.Max(NumOps.FromDouble(_options.MinLearningRate),
                MathHelper.Min(NumOps.FromDouble(_options.MaxLearningRate), CurrentLearningRate));
        }

        if (_options.UseAdaptiveMomentum)
        {
            if (FitnessCalculator.IsBetterFitness(currentStepData.FitnessScore, previousStepData.FitnessScore))
            {
                CurrentMomentum = NumOps.Multiply(CurrentMomentum, NumOps.FromDouble(_options.MomentumIncreaseFactor));
            }
            else
            {
                CurrentMomentum = NumOps.Multiply(CurrentMomentum, NumOps.FromDouble(_options.MomentumDecreaseFactor));
            }

            CurrentMomentum = MathHelper.Max(NumOps.FromDouble(_options.MinMomentum),
                MathHelper.Min(NumOps.FromDouble(_options.MaxMomentum), CurrentMomentum));
        }
    }


    /// <summary>
    /// Gets the current optimization algorithm options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method returns the current options used by the Momentum optimizer.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like checking your current ball-rolling rules. It lets you see all the settings and strategies 
    /// you're currently using in your experiment.
    /// </para>
    /// </remarks>
    /// <returns>The current MomentumOptimizerOptions object.</returns>
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _options;
    }

    /// <summary>
    /// Generates a unique key for caching gradients based on the model and input data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method creates a unique identifier for caching gradients. It combines the base gradient cache key
    /// with specific parameters of the Momentum algorithm.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// Imagine you're leaving markers along your ball-rolling path. This method creates a unique label for each marker,
    /// combining information about the hill (the model and data) with specifics about how you're rolling the ball
    /// (initial momentum and learning rate). This helps you quickly recognize and use information from similar
    /// situations you've encountered before.
    /// </para>
    /// </remarks>
    /// <param name="model">The symbolic model being optimized.</param>
    /// <param name="X">The input data matrix.</param>
    /// <param name="y">The target output vector.</param>
    /// <returns>A string representing the unique gradient cache key.</returns>
    protected override string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        var baseKey = base.GenerateGradientCacheKey(model, X, y);
        return $"{baseKey}_Momentum_{_options.InitialMomentum}_{_options.InitialLearningRate}";
    }

    #region GPU Optimizer Support

    /// <summary>
    /// Gets whether this optimizer supports GPU-accelerated parameter updates.
    /// </summary>
    public override bool SupportsGpuUpdate => true;

    #endregion
}

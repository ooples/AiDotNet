using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using AiDotNet.Engines;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.PhysicsInformed.Interfaces;
using AiDotNet.PhysicsInformed.PINNs;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Validation;

namespace AiDotNet.PhysicsInformed;

/// <summary>
/// Provides GPU-accelerated training for Physics-Informed Neural Networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// For Beginners:
/// This trainer runs a PINN's training loop and records its history. Every tensor operation runs on the
/// process-wide engine (<c>AiDotNetEngine.Current</c>), so training is GPU-accelerated exactly when a GPU engine is
/// installed; <see cref="IsUsingGpu"/> says whether that is the case.
///
/// Usage:
/// ```csharp
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1);
/// var myPinn = new PhysicsInformedNeuralNetwork&lt;double&gt;(
///     architecture,
///     new HeatEquation&lt;double&gt;(),
///     Array.Empty&lt;IBoundaryCondition&lt;double&gt;&gt;());
///
/// var trainer = new GpuPINNTrainer&lt;double&gt;(myPinn);
/// var history = trainer.Train(dataInputs, dataOutputs, epochs: 10000, learningRate: 0.001);
/// ```
///
/// Without a GPU engine the same training runs on the CPU engine.
/// </remarks>
public class GpuPINNTrainer<T>
{
    private readonly PhysicsInformedNeuralNetwork<T> _pinn;
    private readonly INumericOperations<T> _numOps;
    private bool _gpuInitialized;
    private bool _useGpu;
    private GpuPINNTrainingOptions _options;

    /// <summary>
    /// Gets the underlying PINN being trained.
    /// </summary>
    public PhysicsInformedNeuralNetwork<T> Network => _pinn;

    /// <summary>
    /// Gets whether training runs on the GPU: GPU use is enabled, initialized and not released, and the process-wide
    /// engine is a GPU engine now (the engine can change after initialization).
    /// </summary>
    public bool IsUsingGpu => _useGpu && _gpuInitialized && IsGpuSupported(AiDotNetEngine.Current);

    /// <summary>
    /// Gets the current training options.
    /// </summary>
    public GpuPINNTrainingOptions Options => _options;

    /// <summary>
    /// Initializes a new instance of the GPU PINN trainer.
    /// </summary>
    /// <param name="pinn">The Physics-Informed Neural Network to train.</param>
    /// <param name="options">Optional GPU training options.</param>
    public GpuPINNTrainer(
        PhysicsInformedNeuralNetwork<T> pinn,
        GpuPINNTrainingOptions? options = null)
    {
        Guard.NotNull(pinn);
        _pinn = pinn;
        _options = options ?? new GpuPINNTrainingOptions();
        _numOps = MathHelper.GetNumericOperations<T>();
        _gpuInitialized = false;
        _useGpu = false;

        if (_options.EnableGpu)
        {
            TryInitializeGpu();
        }
    }

    /// <summary>
    /// Attempts to initialize GPU resources.
    /// </summary>
    /// <returns>True if GPU initialization was successful.</returns>
    public bool TryInitializeGpu()
    {
        if (_gpuInitialized)
        {
            return _useGpu;
        }

        try
        {
            // Check if engine supports GPU
            var engine = AiDotNetEngine.Current;
            bool gpuSupported = IsGpuSupported(engine);

            if (gpuSupported)
            {
                _useGpu = true;
                _gpuInitialized = true;

                if (_options.VerboseLogging)
                {
                    Trace.TraceInformation("[GpuPINNTrainer] GPU acceleration enabled.");
                }

                return true;
            }
            else
            {
                _useGpu = false;
                _gpuInitialized = true;

                if (_options.VerboseLogging)
                {
                    Trace.TraceInformation("[GpuPINNTrainer] GPU not available, using CPU.");
                }

                return false;
            }
        }
        catch (Exception ex)
        {
            _useGpu = false;
            _gpuInitialized = true;

            if (_options.VerboseLogging)
            {
                System.Diagnostics.Trace.TraceWarning($"[GpuPINNTrainer] GPU initialization failed: {ex}");
            }

            return false;
        }
    }

    /// <summary>
    /// Trains the PINN on the process-wide engine.
    /// </summary>
    /// <param name="dataInputs">Initial/boundary data inputs (required: the MSE_u term).</param>
    /// <param name="dataOutputs">Initial/boundary data outputs (required).</param>
    /// <param name="epochs">Number of training epochs: one optimizer step of the PINN each.</param>
    /// <param name="learningRate">
    /// The learning rate of every step of this run, applied to the PINN's optimizer before each epoch; <c>null</c>
    /// (the default) keeps the optimizer's own rate and schedule.
    /// </param>
    /// <returns>Training history with the loss of every epoch.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="dataInputs"/> or <paramref name="dataOutputs"/> is null.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="learningRate"/> is not a positive, finite number.</exception>
    /// <exception cref="NotSupportedException">
    /// A learning rate is given but the PINN's optimizer does not derive from
    /// <c>GradientBasedOptimizerBase</c>, so its rate cannot be set.
    /// </exception>
    public GpuTrainingHistory<T> Train(
        Tensor<T>? dataInputs = null,
        Tensor<T>? dataOutputs = null,
        int epochs = 10000,
        double? learningRate = null)
    {
        // MSE_u of Raissi et al. (2019) runs over the initial and boundary data. Without data this trained on
        // 64 zero inputs with zero targets, which pinned u(0) = 0 whatever the problem.
        var trainInputs = dataInputs
            ?? throw new ArgumentNullException(nameof(dataInputs), "PINN training needs initial/boundary data inputs.");
        var trainOutputs = dataOutputs
            ?? throw new ArgumentNullException(nameof(dataOutputs), "PINN training needs initial/boundary data outputs.");

        GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>? rateTarget = null;
        if (learningRate is double rate)
        {
            if (double.IsNaN(rate) || double.IsInfinity(rate) || rate <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(learningRate), rate, "The learning rate must be positive and finite.");
            }

            // The optimizer the PINN's next step uses: an optimizer configured on the network (for example by the
            // builder) takes precedence over the PINN's own _optimizer, exactly as in the training step.
            var optimizer = _pinn.ActiveStepOptimizer;
            rateTarget = optimizer as GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>
                ?? throw new NotSupportedException(
                    $"The PINN's optimizer ({optimizer?.GetType().Name ?? "none"}) does not expose a settable learning rate; " +
                    "configure the rate on the optimizer and call Train without one.");
        }

        // EnableGpu = false trains on the CPU engine for the whole call, whatever engine the process has installed;
        // the prior engine is restored afterwards.
        using var engineScope = _options.EnableGpu ? null : CpuEngineScope.Enter();
        bool onGpu = IsGpuSupported(AiDotNetEngine.Current);

        var history = new GpuTrainingHistory<T>();
        var stopwatch = new Stopwatch();

        if (_options.VerboseLogging)
        {
            Trace.TraceInformation($"[GpuPINNTrainer] Starting training: {epochs} epochs, GPU={onGpu}, " +
                              $"learning rate={(learningRate.HasValue ? learningRate.Value.ToString("G6") : "optimizer default")}");
        }

        // Peak growth of the managed heap, sampled after every epoch while training runs.
        long initialMemory = GC.GetTotalMemory(false);
        long peakMemory = initialMemory;

        stopwatch.Start();

        try
        {
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                // The scope keeps other scopes from swapping the engine, but code outside any scope can still assign
                // AiDotNetEngine.Current; fail rather than silently train a CPU-only run on another engine.
                if (engineScope is not null && AiDotNetEngine.Current.GetType() != typeof(CpuEngine))
                {
                    throw new InvalidOperationException(
                        "EnableGpu is false, but the process-wide engine was replaced during training; " +
                        "training stopped so it does not run off the CPU engine.");
                }

                // Set before every step: the optimizer may otherwise restore its own schedule's rate.
                if (rateTarget is not null && learningRate is double stepRate)
                {
                    rateTarget.SetScheduledLearningRate(stepRate);
                }

                _pinn.Train(trainInputs, trainOutputs);
                T loss = _pinn.GetLastLoss();
                history.AddEpoch(loss);

                long currentMemory = GC.GetTotalMemory(false);
                if (currentMemory > peakMemory)
                {
                    peakMemory = currentMemory;
                }

                if (_options.VerboseLogging)
                {
                    Trace.TraceInformation($"[GpuPINNTrainer] Epoch {epoch + 1}/{epochs}: loss = {_numOps.ToDouble(loss):G6}");
                }
            }

            // Record timing statistics
            if (epochs > 0)
            {
                history.KernelTimings["TotalEpochs"] = epochs;
                history.KernelTimings["AverageEpochMs"] = stopwatch.ElapsedMilliseconds / epochs;
            }

            history.UseGpuAcceleration = onGpu;
            history.PeakManagedMemoryBytes = peakMemory - initialMemory;
        }
        finally
        {
            stopwatch.Stop();
            history.TotalTrainingTimeMs = stopwatch.ElapsedMilliseconds;
        }

        if (_options.VerboseLogging)
        {
            Trace.TraceInformation($"[GpuPINNTrainer] Training complete in {history.TotalTrainingTimeMs}ms, peak managed memory growth: {history.PeakManagedMemoryBytes / 1024}KB");
        }

        return history;
    }

    /// <summary>
    /// Performs a forward pass and computes loss (does not update weights).
    /// </summary>
    /// <param name="batchInputs">Batch of input points.</param>
    /// <param name="batchTargets">Optional target values. If provided, computes MSE loss against outputs.</param>
    /// <returns>Loss value for this evaluation step.</returns>
    /// <exception cref="ArgumentNullException">Thrown when batchInputs is null.</exception>
    /// <exception cref="ArgumentException">Thrown when batchTargets shape doesn't match outputs.</exception>
    /// <remarks>
    /// <para>
    /// <b>Note:</b> This method only evaluates loss - it does not perform backpropagation
    /// or weight updates. Use the Train method for full training with gradient updates.
    /// </para>
    /// </remarks>
    public T EvaluateLoss(Tensor<T> batchInputs, Tensor<T>? batchTargets = null)
    {
        if (batchInputs is null)
        {
            throw new ArgumentNullException(nameof(batchInputs));
        }

        // Forward pass
        var outputs = _pinn.Predict(batchInputs);

        // Compute loss using physics-informed loss
        T loss;
        if (batchTargets is not null)
        {
            // Validate tensor dimensions before accessing shape
            if (outputs.Shape.Length < 2)
            {
                throw new ArgumentException(
                    $"Output tensor must have at least 2 dimensions, but got {outputs.Shape.Length}.",
                    nameof(outputs));
            }
            if (batchTargets.Shape.Length < 2)
            {
                throw new ArgumentException(
                    $"Target tensor must have at least 2 dimensions, but got {batchTargets.Shape.Length}.",
                    nameof(batchTargets));
            }

            // Validate shapes match
            if (outputs.Shape[0] != batchTargets.Shape[0] || outputs.Shape[1] != batchTargets.Shape[1])
            {
                throw new ArgumentException(
                    $"Shape mismatch: outputs {outputs.Shape[0]}x{outputs.Shape[1]} vs targets {batchTargets.Shape[0]}x{batchTargets.Shape[1]}",
                    nameof(batchTargets));
            }

            // MSE against the targets (physics loss computed separately)
            if (outputs.Length == 0)
            {
                loss = _numOps.Zero;
            }
            else
            {
                var engine = AiDotNetEngine.Current;
                var diff = engine.TensorSubtract(outputs, batchTargets);
                var axes = Enumerable.Range(0, diff.Rank).ToArray();
                loss = engine.ReduceMean(engine.TensorMultiply(diff, diff), axes, keepDims: false).AsSpan()[0];
            }
        }
        else
        {
            // Use the network's last loss
            loss = _pinn.GetLastLoss();
        }

        return loss;
    }

    /// <summary>
    /// Updates training options.
    /// </summary>
    /// <param name="options">New options to apply.</param>
    public void UpdateOptions(GpuPINNTrainingOptions options)
    {
        Guard.NotNull(options);
        _options = options;

        if (_options.EnableGpu && !_gpuInitialized)
        {
            TryInitializeGpu();
        }
        else if (!_options.EnableGpu)
        {
            _useGpu = false;
        }
    }

    /// <summary>
    /// Releases GPU resources.
    /// </summary>
    public void ReleaseGpuResources()
    {
        _useGpu = false;
        _gpuInitialized = false;
    }

    /// <summary>
    /// Gets GPU memory usage statistics.
    /// </summary>
    /// <returns>Memory usage info or null if GPU not in use.</returns>
    /// <remarks>
    /// <para>
    /// <b>Limitations:</b> DirectGpu backends do not provide a standard API to query current memory usage.
    /// The returned <see cref="PINNGpuMemoryInfo.TotalMemoryBytes"/> reflects the total GPU memory,
    /// but <see cref="PINNGpuMemoryInfo.UsedMemoryBytes"/> and <see cref="PINNGpuMemoryInfo.AvailableMemoryBytes"/>
    /// cannot be accurately tracked through the DirectGpu backend.
    /// </para>
    /// <para>
    /// For accurate memory profiling, use external tools like NVIDIA's nvidia-smi,
    /// CUDA's nvml library, or Visual Studio's GPU profiler.
    /// </para>
    /// </remarks>
    public PINNGpuMemoryInfo? GetGpuMemoryInfo()
    {
        if (!IsUsingGpu)
        {
            return null;
        }

        // DirectGpu backends do not expose a public API for querying current memory usage.
        // We can only report that GPU is in use; for detailed memory stats,
        // users should use external profiling tools (nvidia-smi, nvml, etc.)
        // Return a minimal info struct indicating GPU is active but memory stats unavailable.
        return new PINNGpuMemoryInfo
        {
            TotalMemoryBytes = -1, // -1 indicates "unknown" - DirectGpu does not expose this via IEngine
            UsedMemoryBytes = -1,  // -1 indicates "not available"
            AvailableMemoryBytes = -1
        };
    }

    private static bool IsGpuSupported(IEngine engine)
    {
        // Use the engine's SupportsGpu property which properly checks
        // if the underlying accelerator is a GPU (not CPU)
        if (engine is null)
        {
            return false;
        }

        return engine.SupportsGpu;
    }
}

/// <summary>
/// Training history with GPU-specific metrics.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This class tracks training progress including timing and memory metrics.
/// These metrics help diagnose training issues and optimize performance.
/// </para>
/// </remarks>
public class GpuTrainingHistory<T> : TrainingHistory<T>
{
    /// <summary>
    /// Gets or sets whether GPU acceleration was used during training.
    /// </summary>
    public bool UseGpuAcceleration { get; set; }

    /// <summary>
    /// Gets or sets the total training time in milliseconds.
    /// </summary>
    public long TotalTrainingTimeMs { get; set; }

    /// <summary>
    /// Gets or sets the average time per epoch in milliseconds.
    /// </summary>
    public double AverageEpochTimeMs => Losses.Count > 0 ? (double)TotalTrainingTimeMs / Losses.Count : 0;

    /// <summary>
    /// Gets or sets the peak managed (heap) memory growth during training in bytes.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Important:</b> This measures .NET managed memory growth (via GC.GetTotalMemory),
    /// NOT GPU device memory. Managed memory includes tensor allocations on the CPU heap
    /// but does not reflect actual GPU memory usage.
    /// </para>
    /// <para>
    /// For GPU-specific memory profiling, use external tools:
    /// <list type="bullet">
    /// <item><description>NVIDIA: nvidia-smi, nvml library</description></item>
    /// <item><description>AMD: rocm-smi</description></item>
    /// <item><description>General: Visual Studio GPU profiler</description></item>
    /// </list>
    /// </para>
    /// </remarks>
    public long PeakManagedMemoryBytes { get; set; }

    /// <summary>
    /// Gets or sets training timing statistics.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Contains timing metrics such as:
    /// <list type="bullet">
    /// <item><description>"TotalEpochs" - Number of epochs trained</description></item>
    /// <item><description>"AverageEpochMs" - Average time per epoch in milliseconds</description></item>
    /// </list>
    /// </para>
    /// </remarks>
    public Dictionary<string, long> KernelTimings { get; set; } = new Dictionary<string, long>();
}

/// <summary>
/// GPU memory usage information for PINN training.
/// </summary>
/// <remarks>
/// <para>
/// <b>Note:</b> A value of -1 for any property indicates that the information
/// is not available through the current GPU backend.
/// </para>
/// <para>
/// For accurate memory profiling, use external tools such as:
/// - NVIDIA: nvidia-smi, nvml library
/// - AMD: rocm-smi
/// - General: Visual Studio GPU profiler
/// </para>
/// </remarks>
public class PINNGpuMemoryInfo
{
    /// <summary>
    /// Gets or sets the total GPU memory in bytes.
    /// A value of -1 indicates this information is not available.
    /// </summary>
    public long TotalMemoryBytes { get; set; }

    /// <summary>
    /// Gets or sets the used GPU memory in bytes.
    /// A value of -1 indicates this information is not available.
    /// </summary>
    public long UsedMemoryBytes { get; set; }

    /// <summary>
    /// Gets or sets the available GPU memory in bytes.
    /// A value of -1 indicates this information is not available.
    /// </summary>
    public long AvailableMemoryBytes { get; set; }

    /// <summary>
    /// Gets the usage percentage, or -1 if memory information is not available.
    /// </summary>
    public double UsagePercentage =>
        TotalMemoryBytes > 0 && UsedMemoryBytes >= 0
            ? (double)UsedMemoryBytes / TotalMemoryBytes * 100
            : -1;

    /// <summary>
    /// Gets whether memory information is available.
    /// </summary>
    public bool IsMemoryInfoAvailable => TotalMemoryBytes >= 0;
}

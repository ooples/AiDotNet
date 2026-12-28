using AiDotNet.Diagnostics;

namespace AiDotNet.Models.Results;

/// <summary>
/// Diagnostics surface on <see cref="AiModelResult{T, TInput, TOutput}"/> — exposes the
/// acceleration environment snapshot captured at build time when the builder opts in via
/// <c>ReportAccelerationStatus()</c>.
/// </summary>
public partial class AiModelResult<T, TInput, TOutput>
{
    /// <summary>
    /// Snapshot of the SIMD, GPU, and native-BLAS acceleration state captured when this
    /// model was built. <c>null</c> if the builder did not call <c>ReportAccelerationStatus</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Useful for production observability, CI assertions, and diagnosing why a model is
    /// slower than expected on a given host. Fields include CPU SIMD level
    /// (<see cref="AccelerationSnapshot.BestSimdSet"/>), GPU backends detected
    /// (<see cref="AccelerationSnapshot.HasCuda"/>, etc.), and GPU library availability
    /// (<see cref="AccelerationSnapshot.HasClBlast"/>, etc.).
    /// </para>
    /// </remarks>
    public AccelerationSnapshot? AccelerationSnapshot { get; internal set; }

    /// <summary>
    /// Per-tensor-op performance profile captured when the builder opted in via
    /// <c>EnableTensorsOpProfiling()</c>. Null otherwise. Complements the
    /// higher-level <c>ProfilingReport</c> (from <c>ConfigureProfiling</c>) by
    /// surfacing Tensors-package kernel timings, not just AiDotNet workflow timings.
    /// </summary>
    /// <remarks>
    /// <para>
    /// PyTorch-parity equivalent: low-level <c>torch.profiler.profile</c> CUDA/CPU op
    /// breakdown. Operations are sorted by total time descending; use
    /// <see cref="TensorsOperationProfile.FormatSummary"/> for a one-line-per-op table.
    /// </para>
    /// </remarks>
    public TensorsOperationProfile? TensorsOperationProfile { get; internal set; }

    /// <summary>
    /// Reverse-attribution loss, weight-entropy, and mantissa-precision / ULP-underflow diagnostic
    /// report captured during training or evaluation when diagnostics are enabled on the builder.
    /// Null otherwise.
    /// </summary>
    public LossAttributionReport? LossAttributionReport { get; internal set; }

    /// <summary>
    /// Why training steps of this build ran eagerly instead of on a compiled plan, each reason once, separated by
    /// semicolons. <c>null</c> if every step ran compiled, or if the build trained no neural network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Eager steps give the same kind of result but are usually slower. If you turned compilation off yourself, the text
    /// says that eager training was chosen instead of naming a fallback.
    /// </para>
    /// </remarks>
    public string? EagerTrainingReason { get; internal set; }

    /// <summary>
    /// How many training steps of this build ran eagerly instead of on a compiled plan. See <see cref="EagerTrainingReason"/>.
    /// </summary>
    public int EagerTrainingStepCount { get; internal set; }

    /// <summary>
    /// The training epoch, counted from 1, whose model this result holds, or null when the build ran no epochs.
    /// </summary>
    /// <remarks>
    /// The epoch with the best validation score, or the last one when there was no score or
    /// <see cref="AiDotNet.Models.Options.OptimizationAlgorithmOptions{T, TInput, TOutput}.RestoreBestModel"/> is off;
    /// <see cref="TrainingNotices"/> then says why.
    /// <para>
    /// A forecaster is trained twice, unless something in the build rules the second fit out, such as augmentation,
    /// adapters, distillation or pruning; <see cref="TrainingNotices"/> then says so. The first fit learns from the training rows; its scores are the ones of this result,
    /// and this is its best epoch. The model in this result is then trained from scratch on all rows, for that many
    /// epochs, because the latest rows say the most about what comes next. When something stops the second fit, the model of
    /// the first is returned.
    /// </para>
    /// </remarks>
    [Newtonsoft.Json.JsonProperty]
    public int? ReturnedEpoch { get; internal set; }

    /// <summary>
    /// What the build decided about training that the caller may want to change, such as training for a general default
    /// number of epochs, and what the model itself reports about its training. Saved with the result. Empty when there is nothing to report.
    /// </summary>
    [Newtonsoft.Json.JsonProperty(
        TypeNameHandling = Newtonsoft.Json.TypeNameHandling.None,
        ObjectCreationHandling = Newtonsoft.Json.ObjectCreationHandling.Replace)]
    public IReadOnlyList<string> TrainingNotices { get; internal set; } = Array.Empty<string>();

    /// <summary>
    /// Post-quantization retention attribution and residual spectral diagnostic report captured
    /// when quantization runs with
    /// <see cref="Deployment.Optimization.Quantization.QuantizationConfiguration.EnableRetentionDiagnostics"/>
    /// enabled. Null otherwise.
    /// </summary>
    public QuantizationRetentionReport? QuantizationRetentionReport { get; internal set; }

    /// <summary>
    /// Quantized dequant-GEMV roofline benchmark results captured when quantization runs with
    /// <see cref="Deployment.Optimization.Quantization.QuantizationConfiguration.EnableRooflineBenchmark"/>
    /// enabled. Null otherwise.
    /// </summary>
    public IReadOnlyList<RooflineBenchmarkResult>? QuantizationRooflineReport { get; internal set; }
}

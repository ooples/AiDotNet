using System;
using System.Collections.Concurrent;
using System.Linq.Expressions;
using System.Reflection;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation;

/// <summary>
/// Zero-reflection runtime bridge between knowledge distillation strategies and optional fused
/// <see cref="IEngine"/> distillation primitives, with a 100% device-resident pure-<see cref="Tensor{T}"/>
/// <c>GraphMode</c>-compilable fallback when compiled against an <c>AiDotNet.Tensors</c> package that
/// predates those methods.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal static class DistillationTensorEngineBridge<T>
{
    internal delegate Tensor<T> DistillationKlCeDelegate(
        IEngine engine,
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        double temperature,
        double alpha);

    internal delegate Tensor<T> SparseTopKTailLossDelegate(
        IEngine engine,
        Tensor<T> studentLogits,
        Tensor<T> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        double temperature,
        double alpha);

    internal delegate Tensor<T> DistillationKlCeComponentsDelegate(
        IEngine engine,
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        double temperature,
        double alpha,
        Tensor<T>? componentAccumulator);

    internal delegate Tensor<T> SparseTopKTailLossComponentsDelegate(
        IEngine engine,
        Tensor<T> studentLogits,
        Tensor<T> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        double temperature,
        double alpha,
        Tensor<T>? componentAccumulator);

    internal delegate ValueTuple<Tensor<T>, Tensor<int>> TemperatureSoftmaxTopKDelegate(
        IEngine engine,
        Tensor<T> logits,
        double temperature,
        int k);

    internal delegate bool CopyFloatToInt32OnDeviceDelegate(
        DirectGpuTensorEngine engine,
        Tensor<T> source,
        Tensor<int> destination);
    private sealed class CustomEngineBindings
    {
        public static readonly CustomEngineBindings Empty = new();
        public DistillationKlCeDelegate? KlCe { get; set; }
        public SparseTopKTailLossDelegate? SparseTopK { get; set; }
        public TemperatureSoftmaxTopKDelegate? TempSoftmaxTopK { get; set; }
    }

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static readonly bool NeedsFloatWidening = typeof(T) != typeof(float) && typeof(T) != typeof(double);

    private static readonly DistillationKlCeDelegate? s_interfaceKlCe;
    private static readonly SparseTopKTailLossDelegate? s_interfaceSparseTopK;
    private static readonly TemperatureSoftmaxTopKDelegate? s_interfaceTempSoftmaxTopK;
    // The engine overloads that also report the loss components from the fused kernel (AiDotNet.Tensors with
    // DistillationLossComponents); absent on older packages, where the components are composed from engine ops.
    private static readonly DistillationKlCeComponentsDelegate? s_interfaceKlCeComponents;
    private static readonly SparseTopKTailLossComponentsDelegate? s_interfaceSparseTopKComponents;
    private static readonly CopyFloatToInt32OnDeviceDelegate? s_gpuFloatToInt32Copy;
    private static readonly Type s_cpuEngineType = typeof(CpuEngine);
    private static readonly Type s_gpuEngineType = typeof(DirectGpuTensorEngine);
    private static readonly ConcurrentDictionary<Type, CustomEngineBindings> s_customBindings = new();

    static DistillationTensorEngineBridge()
    {
        s_interfaceKlCe = TryBindDelegate<DistillationKlCeDelegate>(
            typeof(IEngine),
            "TensorDistillationKlCrossEntropy",
            parameterCount: 6);

        s_interfaceSparseTopK = TryBindDelegate<SparseTopKTailLossDelegate>(
            typeof(IEngine),
            "TensorSparseTopKTailDistillationLoss",
            parameterCount: 7);

        s_interfaceTempSoftmaxTopK = TryBindDelegate<TemperatureSoftmaxTopKDelegate>(
            typeof(IEngine),
            "TensorTemperatureSoftmaxTopK",
            parameterCount: 3);

        s_interfaceKlCeComponents = TryBindDelegate<DistillationKlCeComponentsDelegate>(
            typeof(IEngine),
            "TensorDistillationKlCrossEntropy",
            parameterCount: 7);

        s_interfaceSparseTopKComponents = TryBindDelegate<SparseTopKTailLossComponentsDelegate>(
            typeof(IEngine),
            "TensorSparseTopKTailDistillationLoss",
            parameterCount: 8);

        s_gpuFloatToInt32Copy = TryBindDelegate<CopyFloatToInt32OnDeviceDelegate>(
            typeof(DirectGpuTensorEngine),
            "TryCopyFloatIndicesToInt32OnDevice",
            parameterCount: 2,
            includeNonPublic: true);
    }

    /// <summary>Whether the engine computes the loss components inside its fused distillation kernels.</summary>
    internal static bool HasFusedLossComponents => s_interfaceKlCeComponents is not null && s_interfaceSparseTopKComponents is not null;

    internal static bool HasEngineKlCrossEntropy => s_interfaceKlCe is not null;
    internal static bool HasEngineSparseTopKTail => s_interfaceSparseTopK is not null;
    internal static bool HasEngineTemperatureSoftmaxTopK => s_interfaceTempSoftmaxTopK is not null;

    internal static bool TryCopyFloatIndicesToInt32OnDevice(
        IEngine engine,
        Tensor<T> source,
        Tensor<int> destination)
    {
        if (s_gpuFloatToInt32Copy is not null && engine is DirectGpuTensorEngine gpuEngine)
        {
            return s_gpuFloatToInt32Copy(gpuEngine, source, destination);
        }

        return false;
    }
    /// <summary>
    /// Computes response-based distillation loss (<c>T^2 * KL(teacher || student)</c>, blended with hard cross-entropy
    /// when targets are supplied and <paramref name="alpha"/> &gt; 0) directly over device-resident tensors.
    /// </summary>
    public static Tensor<T> DistillationKlCrossEntropy(
        IEngine engine,
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T>? trueTargets = null,
        Tensor<int>? trueTargetIndices = null,
        double temperature = 1.0,
        double alpha = 0.0,
        Tensor<T>? componentAccumulator = null)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (studentLogits is null) throw new ArgumentNullException(nameof(studentLogits));
        if (teacherLogits is null) throw new ArgumentNullException(nameof(teacherLogits));
        ValidateHyperparameters(temperature, alpha);
        ValidateMatchingLogitShapes(studentLogits, teacherLogits, out int rows, out int cols);
        ValidateComponentAccumulator(componentAccumulator);

        bool hasDenseOrFloatTargets = trueTargets is not null && trueTargets.Length > 0;
        bool hasIntIndices = trueTargetIndices is not null && trueTargetIndices.Length > 0;
        bool hasLabels = hasDenseOrFloatTargets || hasIntIndices;
        double effectiveAlpha = hasLabels ? alpha : 0.0;
        if (effectiveAlpha > 0.0)
            ValidateLabelLayout(trueTargets, trueTargetIndices, rows, cols);

        var klCe = ResolveCustomBindings(engine).KlCe ?? s_interfaceKlCe;
        if (klCe is not null)
        {
            var stu2D = ReshapeTo2D(engine, studentLogits, rows, cols);
            var tea2D = ReshapeTo2D(engine, teacherLogits, rows, cols);
            ResolveForwardedLabels(
                engine, effectiveAlpha > 0.0 ? trueTargets : null, effectiveAlpha > 0.0 ? trueTargetIndices : null,
                rows, cols, out var forwardedTargets, out var forwardedIndices);
            if (componentAccumulator is not null && s_interfaceKlCeComponents is { } klCeComponents)
                return klCeComponents(engine, stu2D, tea2D, forwardedTargets, forwardedIndices, temperature, effectiveAlpha, componentAccumulator);
            var fusedLoss = klCe(engine, stu2D, tea2D, forwardedTargets, forwardedIndices, temperature, effectiveAlpha);
            if (componentAccumulator is not null)
            {
                AccumulateFullComponentsComposed(
                    engine, stu2D, tea2D, fusedLoss, rows, cols, temperature, effectiveAlpha,
                    labeled: effectiveAlpha > 0.0 && (forwardedTargets is not null || forwardedIndices is not null),
                    componentAccumulator);
            }
            return fusedLoss;
        }

        var loss = DistillationKlCrossEntropyFallback(
            engine,
            studentLogits,
            teacherLogits,
            effectiveAlpha > 0.0 ? trueTargets : null,
            effectiveAlpha > 0.0 ? trueTargetIndices : null,
            rows,
            cols,
            temperature,
            effectiveAlpha,
            hasLabels);
        if (componentAccumulator is not null)
        {
            AccumulateFullComponentsComposed(
                engine, ReshapeTo2D(engine, studentLogits, rows, cols), ReshapeTo2D(engine, teacherLogits, rows, cols),
                loss, rows, cols, temperature, effectiveAlpha, labeled: effectiveAlpha > 0.0, componentAccumulator);
        }
        return loss;
    }

    /// <summary>
    /// Computes sparse Top-K + exact <c>(K + 1)</c>-th tail-bucket KL distillation loss directly over device-resident tensors.
    /// </summary>
    public static Tensor<T> SparseTopKTailDistillationLoss(
        IEngine engine,
        Tensor<T> studentLogits,
        Tensor<T> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<T>? trueTargets = null,
        Tensor<int>? trueTargetIndices = null,
        double temperature = 1.0,
        double alpha = 0.0,
        Tensor<int>? precomputedFlatTopIndices = null,
        Tensor<T>? componentAccumulator = null)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (studentLogits is null) throw new ArgumentNullException(nameof(studentLogits));
        if (teacherTopProbs is null) throw new ArgumentNullException(nameof(teacherTopProbs));
        if (teacherTopIndices is null) throw new ArgumentNullException(nameof(teacherTopIndices));
        ValidateHyperparameters(temperature, alpha);

        int cols = studentLogits.Rank <= 1
            ? Math.Max(1, studentLogits.Length)
            : Math.Max(1, studentLogits.Shape[studentLogits.Rank - 1]);
        int rows = Math.Max(1, studentLogits.Length / cols);
        int k = teacherTopProbs.Rank <= 1
            ? teacherTopProbs.Length / rows
            : teacherTopProbs.Shape[teacherTopProbs.Rank - 1];

        if (k <= 0 || k > cols || teacherTopProbs.Length != rows * k || teacherTopIndices.Length != rows * k
            || (teacherTopIndices.Rank >= 2 && teacherTopIndices.Shape[teacherTopIndices.Rank - 1] != k))
        {
            throw new ArgumentException(
                $"Sparse Top-K targets shape [{string.Join(", ", teacherTopProbs.Shape.ToArray())}] / indices " +
                $"[{string.Join(", ", teacherTopIndices.Shape.ToArray())}] must match [{rows}, k] with k in [1, {cols}].",
                nameof(teacherTopProbs));
        }

        ValidateComponentAccumulator(componentAccumulator);
        bool hasDenseOrFloatTargets = trueTargets is not null && trueTargets.Length > 0;
        bool hasIntIndices = trueTargetIndices is not null && trueTargetIndices.Length > 0;
        bool hasLabels = hasDenseOrFloatTargets || hasIntIndices;
        double effectiveAlpha = hasLabels ? alpha : 0.0;
        if (effectiveAlpha > 0.0)
            ValidateLabelLayout(trueTargets, trueTargetIndices, rows, cols);

        var sparseFn = ResolveCustomBindings(engine).SparseTopK ?? s_interfaceSparseTopK;
        if (sparseFn is not null)
        {
            var stu2D = ReshapeTo2D(engine, studentLogits, rows, cols);
            var probs2D = ReshapeTo2D(engine, teacherTopProbs, rows, k);
            var idx2D = teacherTopIndices.Rank == 2 && teacherTopIndices.Shape[0] == rows && teacherTopIndices.Shape[1] == k
                ? teacherTopIndices
                : teacherTopIndices.Reshape(new[] { rows, k });
            ResolveForwardedLabels(
                engine, effectiveAlpha > 0.0 ? trueTargets : null, effectiveAlpha > 0.0 ? trueTargetIndices : null,
                rows, cols, out var forwardedTargets, out var forwardedIndices);
            if (componentAccumulator is not null && s_interfaceSparseTopKComponents is { } sparseComponents)
            {
                return sparseComponents(
                    engine, stu2D, probs2D, idx2D, forwardedTargets, forwardedIndices, temperature, effectiveAlpha,
                    componentAccumulator);
            }
            var fusedLoss = sparseFn(
                engine,
                stu2D,
                probs2D,
                idx2D,
                forwardedTargets,
                forwardedIndices,
                temperature,
                effectiveAlpha);
            if (componentAccumulator is not null)
            {
                AccumulateSparseComponentsComposed(
                    engine, stu2D, probs2D, idx2D, fusedLoss, rows, cols, k, temperature, effectiveAlpha,
                    labeled: effectiveAlpha > 0.0 && (forwardedTargets is not null || forwardedIndices is not null),
                    componentAccumulator);
            }
            return fusedLoss;
        }

        var sparseLoss = SparseTopKTailDistillationLossFallback(
            engine,
            studentLogits,
            teacherTopProbs,
            teacherTopIndices,
            effectiveAlpha > 0.0 ? trueTargets : null,
            effectiveAlpha > 0.0 ? trueTargetIndices : null,
            precomputedFlatTopIndices,
            rows,
            cols,
            k,
            temperature,
            effectiveAlpha,
            hasLabels);
        if (componentAccumulator is not null)
        {
            var idxRows = teacherTopIndices.Rank == 2 && teacherTopIndices.Shape[0] == rows && teacherTopIndices.Shape[1] == k
                ? teacherTopIndices
                : teacherTopIndices.Reshape(new[] { rows, k });
            AccumulateSparseComponentsComposed(
                engine, ReshapeTo2D(engine, studentLogits, rows, cols), ReshapeTo2D(engine, teacherTopProbs, rows, k), idxRows,
                sparseLoss, rows, cols, k, temperature, effectiveAlpha, labeled: effectiveAlpha > 0.0, componentAccumulator);
        }
        return sparseLoss;
    }

    /// <summary>
    /// Extracts un-renormalized full-vocabulary teacher Top-<paramref name="k"/> probabilities and class indices
    /// at <paramref name="temperature"/> directly on the active engine.
    /// </summary>
    public static (Tensor<T> TopProbs, Tensor<int> TopIndices) TemperatureSoftmaxTopK(
        IEngine engine,
        Tensor<T> logits,
        double temperature,
        int k)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (logits is null) throw new ArgumentNullException(nameof(logits));
        if (temperature <= 0.0 || double.IsNaN(temperature) || double.IsInfinity(temperature))
            throw new ArgumentOutOfRangeException(nameof(temperature), temperature, "Temperature must be finite and positive.");
        if (k <= 0)
            throw new ArgumentOutOfRangeException(nameof(k), k, "Top-K width k must be positive.");

        int cols = logits.Rank <= 1 ? logits.Length : logits.Shape[logits.Rank - 1];
        if (cols <= 0 || logits.Length == 0)
            throw new ArgumentException("Teacher logits must be non-empty.", nameof(logits));
        int effectiveK = Math.Min(k, cols);

        var topKFn = ResolveCustomBindings(engine).TempSoftmaxTopK ?? s_interfaceTempSoftmaxTopK;
        if (topKFn is not null)
        {
            if (logits.Rank == 1)
            {
                var (probs2D, idx2D) = topKFn(engine, engine.Reshape(logits, new[] { 1, cols }), temperature, effectiveK);
                return (engine.Reshape(probs2D, new[] { effectiveK }), idx2D.Reshape(new[] { effectiveK }));
            }
            return topKFn(engine, logits, temperature, effectiveK);
        }

        return TemperatureSoftmaxTopKFallback(engine, logits, temperature, effectiveK);
    }

    internal static Tensor<T> CreateScalarLossWithStudentGradient(
        IEngine engine,
        string opName,
        T scalarLoss,
        Tensor<T> studentInput,
        Tensor<T> studentUnitGradient,
        Tensor<T>? teacherInput = null,
        Tensor<T>? teacherUnitGradient = null)
    {
        if (teacherInput is not null && teacherUnitGradient is not null && ReferenceEquals(teacherInput, studentInput))
        {
            // Self-distillation: one tensor plays both roles and receives both gradients.
            using (new NoGradScope<T>())
                studentUnitGradient = engine.TensorAdd(studentUnitGradient, teacherUnitGradient);
            teacherInput = null;
        }

        var loss = new Tensor<T>(Array.Empty<int>(), new Vector<T>(new[] { scalarLoss }));
        if ((studentInput.IsGpuResident || studentInput.HasPendingGpuData)
            && engine is DirectGpuTensorEngine)
        {
            loss.Gpu();
            if (!studentUnitGradient.IsGpuResident && !studentUnitGradient.HasPendingGpuData)
            {
                studentUnitGradient.Gpu();
            }
            if (teacherUnitGradient is not null && !teacherUnitGradient.IsGpuResident && !teacherUnitGradient.HasPendingGpuData)
            {
                teacherUnitGradient.Gpu();
            }
        }

        if (!NoGradScope<T>.IsSuppressed && DifferentiableOps.IsRecording<T>())
        {
            if (teacherInput is not null && teacherUnitGradient is not null)
            {
                // A trainable teacher input (its probabilities on the tape) receives its own gradient beside the student's.
                DifferentiableOps.RecordBinary(
                    opName,
                    loss,
                    studentInput,
                    teacherInput,
                    (gradOutput, inputs, _, _, eng, grads) =>
                    {
                        T upstream = gradOutput.Length > 0 ? gradOutput.GetFlat(0) : NumOps.One;
                        DifferentiableOps.AccumulateGrad(grads, inputs[0], eng.TensorMultiplyScalar(studentUnitGradient, upstream), eng);
                        DifferentiableOps.AccumulateGrad(grads, inputs[1], eng.TensorMultiplyScalar(teacherUnitGradient, upstream), eng);
                    });
            }
            else
            {
                DifferentiableOps.RecordUnary(
                    opName,
                    loss,
                    studentInput,
                    (gradOutput, inputs, _, _, eng, grads) =>
                    {
                        T upstream = gradOutput.Length > 0 ? gradOutput.GetFlat(0) : NumOps.One;
                        var scaled = eng.TensorMultiplyScalar(studentUnitGradient, upstream);
                        DifferentiableOps.AccumulateGrad(grads, inputs[0], scaled, eng);
                    });
            }
        }

        return loss;
    }

    /// <summary>
    /// Computes the detached teacher temperature-scaled entropy <c>T^2 * H(softmax(teacher / T))</c> averaged over rows,
    /// used when callers report soft cross-entropy rather than KL divergence while sharing the fused KL primitive.
    /// </summary>
    internal static Tensor<T> ComputeDetachedTeacherScaledEntropy(
        IEngine engine,
        Tensor<T> teacherLogits,
        double temperature)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (teacherLogits is null) throw new ArgumentNullException(nameof(teacherLogits));
        if (temperature <= 0.0 || double.IsNaN(temperature) || double.IsInfinity(temperature))
            throw new ArgumentOutOfRangeException(nameof(temperature), temperature, "Temperature must be finite and positive.");

        using var _ = new NoGradScope<T>();
        if (NeedsFloatWidening)
        {
            return DistillationTensorEngineBridge<float>
                .ComputeDetachedTeacherScaledEntropy(engine, teacherLogits.Cast<float>(), temperature)
                .Cast<T>();
        }

        int cols = teacherLogits.Rank <= 1 ? teacherLogits.Length : teacherLogits.Shape[teacherLogits.Rank - 1];
        if (cols <= 0 || teacherLogits.Length == 0)
            throw new ArgumentException("Teacher logits must be non-empty.", nameof(teacherLogits));
        int rows = teacherLogits.Length / cols;

        var teacher2D = ReshapeTo2D(engine, teacherLogits, rows, cols);
        var scaledTeacher = temperature == 1.0
            ? teacher2D
            : engine.TensorMultiplyScalar(teacher2D, NumOps.FromDouble(1.0 / temperature));
        var lsmTeacher = engine.TensorLogSoftmax(scaledTeacher, 1);
        var qTeacher = engine.TensorExp(lsmTeacher);
        var zero2D = new Tensor<T>(new[] { rows, cols });
        var safeLsmTeacher = engine.TensorWhere(engine.TensorGreaterThan(qTeacher, zero2D), lsmTeacher, zero2D);
        var negEntSum = engine.ReduceSum(engine.TensorMultiply(qTeacher, safeLsmTeacher), new[] { 0, 1 }, keepDims: false);
        return AsScalar(
            engine,
            engine.TensorMultiplyScalar(negEntSum, NumOps.FromDouble(-(temperature * temperature) / rows)));
    }

    internal static Tensor<T> DistillationKlCrossEntropyFallback(
        IEngine engine,
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        int rows,
        int cols,
        double temperature,
        double effectiveAlpha,
        bool hasLabels)
    {
        if (NeedsFloatWidening)
        {
            if (AiDotNet.Tensors.Engines.Compilation.GraphMode.Current is { } scope)
            {
                scope.BindEngineIfUnset(engine);
                var capturedInputs = new[] { studentLogits, teacherLogits };
                return scope.RecordVariadic(
                    AiDotNet.Tensors.Engines.Compilation.LazyNodeType.Custom,
                    "DistillationKlCrossEntropyWide",
                    capturedInputs,
                    Array.Empty<int>(),
                    (_, output) =>
                    {
                        var wl = DistillationTensorEngineBridge<float>.DistillationKlCrossEntropyFallback(
                            engine,
                            capturedInputs[0].Cast<float>(),
                            capturedInputs[1].Cast<float>(),
                            trueTargets is null ? null : trueTargets.Cast<float>(),
                            trueTargetIndices,
                            rows,
                            cols,
                            temperature,
                            effectiveAlpha,
                            hasLabels);
                        output.AsWritableSpan()[0] = NumOps.FromDouble(wl.Length > 0 ? wl.GetFlat(0) : 0f);
                    },
                    (gradOutput, inputs, _, _, eng, grads) =>
                    {
                        var sF = inputs[0].Cast<float>();
                        var tF = inputs[1].Cast<float>();
                        System.Collections.Generic.IReadOnlyDictionary<Tensor<float>, Tensor<float>> wg;
                        using (var ft = new GradientTape<float>())
                        {
                            var wl = DistillationTensorEngineBridge<float>.DistillationKlCrossEntropyFallback(
                                eng,
                                sF,
                                tF,
                                trueTargets is null ? null : trueTargets.Cast<float>(),
                                trueTargetIndices,
                                rows,
                                cols,
                                temperature,
                                effectiveAlpha,
                                hasLabels);
                            wg = ft.ComputeGradients(wl, new[] { sF, tF });
                        }
                        T upstream = gradOutput.Length > 0 ? gradOutput.GetFlat(0) : NumOps.One;
                        if (wg.TryGetValue(sF, out var sg))
                        {
                            var scaled = eng.TensorMultiplyScalar(sg.Cast<T>(), upstream);
                            DifferentiableOps.AccumulateGrad(grads, inputs[0], scaled, eng);
                        }
                        if (wg.TryGetValue(tF, out var qg))
                        {
                            var scaledQ = eng.TensorMultiplyScalar(qg.Cast<T>().Reshape(inputs[1].Shape.ToArray()), upstream);
                            DifferentiableOps.AccumulateGrad(grads, inputs[1], scaledQ, eng);
                        }
                    });
            }

            if (!NoGradScope<T>.IsSuppressed && DifferentiableOps.IsRecording<T>())
            {
                var stuFloat = studentLogits.Cast<float>();
                var teacherFloat = teacherLogits.Cast<float>();
                Tensor<float> recordedWideLoss;
                System.Collections.Generic.IReadOnlyDictionary<Tensor<float>, Tensor<float>> wideGrads;
                using (var floatTape = new GradientTape<float>())
                {
                    recordedWideLoss = DistillationTensorEngineBridge<float>.DistillationKlCrossEntropyFallback(
                        engine,
                        stuFloat,
                        teacherFloat,
                        trueTargets is null ? null : trueTargets.Cast<float>(),
                        trueTargetIndices,
                        rows,
                        cols,
                        temperature,
                        effectiveAlpha,
                        hasLabels);
                    wideGrads = floatTape.ComputeGradients(recordedWideLoss, new[] { stuFloat, teacherFloat });
                }

                T scalarLoss = NumOps.FromDouble(recordedWideLoss.Length > 0 ? recordedWideLoss.GetFlat(0) : 0f);
                if (wideGrads.TryGetValue(stuFloat, out var stuGradFloat))
                {
                    return CreateScalarLossWithStudentGradient(
                        engine,
                        "DistillationKlCrossEntropyWide",
                        scalarLoss,
                        studentLogits,
                        stuGradFloat.Cast<T>(),
                        teacherLogits,
                        wideGrads.TryGetValue(teacherFloat, out var teacherGradFloat)
                            ? teacherGradFloat.Cast<T>().Reshape(teacherLogits.Shape.ToArray())
                            : null);
                }
                return new Tensor<T>(Array.Empty<int>(), new Vector<T>(new[] { scalarLoss }));
            }

            var wideLoss = DistillationTensorEngineBridge<float>.DistillationKlCrossEntropyFallback(
                engine,
                studentLogits.Cast<float>(),
                teacherLogits.Cast<float>(),
                trueTargets is null ? null : trueTargets.Cast<float>(),
                trueTargetIndices,
                rows,
                cols,
                temperature,
                effectiveAlpha,
                hasLabels);
            return wideLoss.Cast<T>();
        }

        var student2D = ReshapeTo2D(engine, studentLogits, rows, cols);
        var teacher2D = ReshapeTo2D(engine, teacherLogits, rows, cols);

        bool needSoft = !hasLabels || effectiveAlpha < 1.0;
        bool needHard = hasLabels && effectiveAlpha > 0.0;

        Tensor<T>? softLoss = null;
        if (needSoft)
        {
            // The teacher side stays on the tape, as in the fused engine op: a trainable teacher's logits receive
            // dKL/dz_t. Constant teacher logits (a frozen teacher) have nothing upstream for those entries to reach.
            var scaledTeacher = temperature == 1.0
                ? teacher2D
                : engine.TensorMultiplyScalar(teacher2D, NumOps.FromDouble(1.0 / temperature));
            var lsmTeacher = engine.TensorLogSoftmax(scaledTeacher, 1);
            var qTeacher = engine.TensorExp(lsmTeacher);
            var zero2D = new Tensor<T>(new[] { rows, cols });
            var safeLsmTeacher = engine.TensorWhere(engine.TensorGreaterThan(qTeacher, zero2D), lsmTeacher, zero2D);
            var negEntSum = engine.ReduceSum(engine.TensorMultiply(qTeacher, safeLsmTeacher), new[] { 0, 1 }, keepDims: false);
            var teacherNegEntScaled = AsScalar(
                engine,
                engine.TensorMultiplyScalar(negEntSum, NumOps.FromDouble((temperature * temperature) / rows)));

            var scaledStudent = temperature == 1.0
                ? student2D
                : engine.TensorMultiplyScalar(student2D, NumOps.FromDouble(1.0 / temperature));
            var lsmStudent = engine.TensorLogSoftmax(scaledStudent, 1);
            var softCrossProd = engine.TensorMultiply(qTeacher, lsmStudent);
            var softCrossSum = engine.ReduceSum(softCrossProd, new[] { 0, 1 }, keepDims: false);
            var softCrossScaled = AsScalar(
                engine,
                engine.TensorMultiplyScalar(softCrossSum, NumOps.FromDouble(-(temperature * temperature) / rows)));
            softLoss = engine.TensorAdd(softCrossScaled, teacherNegEntScaled);
        }

        if (!needHard)
        {
            return softLoss ?? new Tensor<T>(Array.Empty<int>());
        }

        Tensor<T> hardLoss = ComputeHardCrossEntropyFallback(engine, student2D, trueTargets, trueTargetIndices, rows, cols);
        if (!needSoft || softLoss is null)
        {
            return effectiveAlpha == 1.0
                ? hardLoss
                : engine.TensorMultiplyScalar(hardLoss, NumOps.FromDouble(effectiveAlpha));
        }

        var weightedHard = engine.TensorMultiplyScalar(hardLoss, NumOps.FromDouble(effectiveAlpha));
        var weightedSoft = engine.TensorMultiplyScalar(softLoss, NumOps.FromDouble(1.0 - effectiveAlpha));
        return engine.TensorAdd(weightedHard, weightedSoft);
    }

    internal static Tensor<T> SparseTopKTailDistillationLossFallback(
        IEngine engine,
        Tensor<T> studentLogits,
        Tensor<T> teacherTopProbs,
        Tensor<int> teacherTopIndices,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        Tensor<int>? precomputedFlatTopIndices,
        int rows,
        int cols,
        int k,
        double temperature,
        double effectiveAlpha,
        bool hasLabels)
    {
        if (NeedsFloatWidening)
        {
            if (AiDotNet.Tensors.Engines.Compilation.GraphMode.Current is { } scope)
            {
                scope.BindEngineIfUnset(engine);
                var capturedInputs = new[] { studentLogits, teacherTopProbs };
                return scope.RecordVariadic(
                    AiDotNet.Tensors.Engines.Compilation.LazyNodeType.Custom,
                    "SparseTopKTailDistillationLossWide",
                    capturedInputs,
                    Array.Empty<int>(),
                    (_, output) =>
                    {
                        var wl = DistillationTensorEngineBridge<float>.SparseTopKTailDistillationLossFallback(
                            engine,
                            capturedInputs[0].Cast<float>(),
                            capturedInputs[1].Cast<float>(),
                            teacherTopIndices,
                            trueTargets is null ? null : trueTargets.Cast<float>(),
                            trueTargetIndices,
                            precomputedFlatTopIndices,
                            rows,
                            cols,
                            k,
                            temperature,
                            effectiveAlpha,
                            hasLabels);
                        output.AsWritableSpan()[0] = NumOps.FromDouble(wl.Length > 0 ? wl.GetFlat(0) : 0f);
                    },
                    (gradOutput, inputs, _, _, eng, grads) =>
                    {
                        var sF = inputs[0].Cast<float>();
                        var qF = inputs[1].Cast<float>();
                        System.Collections.Generic.IReadOnlyDictionary<Tensor<float>, Tensor<float>> wg;
                        using (var ft = new GradientTape<float>())
                        {
                            var wl = DistillationTensorEngineBridge<float>.SparseTopKTailDistillationLossFallback(
                                eng,
                                sF,
                                qF,
                                teacherTopIndices,
                                trueTargets is null ? null : trueTargets.Cast<float>(),
                                trueTargetIndices,
                                precomputedFlatTopIndices,
                                rows,
                                cols,
                                k,
                                temperature,
                                effectiveAlpha,
                                hasLabels);
                            wg = ft.ComputeGradients(wl, new[] { sF, qF });
                        }
                        T upstream = gradOutput.Length > 0 ? gradOutput.GetFlat(0) : NumOps.One;
                        if (wg.TryGetValue(sF, out var sg))
                        {
                            var scaled = eng.TensorMultiplyScalar(sg.Cast<T>(), upstream);
                            DifferentiableOps.AccumulateGrad(grads, inputs[0], scaled, eng);
                        }
                        if (wg.TryGetValue(qF, out var tg))
                        {
                            var scaledT = eng.TensorMultiplyScalar(tg.Cast<T>().Reshape(inputs[1].Shape.ToArray()), upstream);
                            DifferentiableOps.AccumulateGrad(grads, inputs[1], scaledT, eng);
                        }
                    });
            }

            if (!NoGradScope<T>.IsSuppressed && DifferentiableOps.IsRecording<T>())
            {
                var stuFloat = studentLogits.Cast<float>();
                var probsFloat = teacherTopProbs.Cast<float>();
                Tensor<float> recordedWideLoss;
                System.Collections.Generic.IReadOnlyDictionary<Tensor<float>, Tensor<float>> wideGrads;
                using (var floatTape = new GradientTape<float>())
                {
                    recordedWideLoss = DistillationTensorEngineBridge<float>.SparseTopKTailDistillationLossFallback(
                        engine,
                        stuFloat,
                        probsFloat,
                        teacherTopIndices,
                        trueTargets is null ? null : trueTargets.Cast<float>(),
                        trueTargetIndices,
                        precomputedFlatTopIndices,
                        rows,
                        cols,
                        k,
                        temperature,
                        effectiveAlpha,
                        hasLabels);
                    wideGrads = floatTape.ComputeGradients(recordedWideLoss, new[] { stuFloat, probsFloat });
                }

                T scalarLoss = NumOps.FromDouble(recordedWideLoss.Length > 0 ? recordedWideLoss.GetFlat(0) : 0f);
                if (wideGrads.TryGetValue(stuFloat, out var stuGradFloat))
                {
                    return CreateScalarLossWithStudentGradient(
                        engine,
                        "SparseTopKTailDistillationLossWide",
                        scalarLoss,
                        studentLogits,
                        stuGradFloat.Cast<T>(),
                        teacherTopProbs,
                        wideGrads.TryGetValue(probsFloat, out var probsGradFloat)
                            ? probsGradFloat.Cast<T>().Reshape(teacherTopProbs.Shape.ToArray())
                            : null);
                }
                return new Tensor<T>(Array.Empty<int>(), new Vector<T>(new[] { scalarLoss }));
            }

            var wideLoss = DistillationTensorEngineBridge<float>.SparseTopKTailDistillationLossFallback(
                engine,
                studentLogits.Cast<float>(),
                teacherTopProbs.Cast<float>(),
                teacherTopIndices,
                trueTargets is null ? null : trueTargets.Cast<float>(),
                trueTargetIndices,
                precomputedFlatTopIndices,
                rows,
                cols,
                k,
                temperature,
                effectiveAlpha,
                hasLabels);
            return wideLoss.Cast<T>();
        }

        var student2D = ReshapeTo2D(engine, studentLogits, rows, cols);
        var qTop2D = ReshapeTo2D(engine, teacherTopProbs, rows, k);
        var topIdx2D = teacherTopIndices.Rank == 2 && teacherTopIndices.Shape[0] == rows && teacherTopIndices.Shape[1] == k
            ? teacherTopIndices
            : teacherTopIndices.Reshape(new[] { rows, k });

        bool needSoft = !hasLabels || effectiveAlpha < 1.0;
        bool needHard = hasLabels && effectiveAlpha > 0.0;

        Tensor<T>? softLoss = null;
        if (needSoft)
        {
            var scaledStudent = temperature == 1.0
                ? student2D
                : engine.TensorMultiplyScalar(student2D, NumOps.FromDouble(1.0 / temperature));
            var lsm = engine.TensorLogSoftmax(scaledStudent, 1);

            Tensor<int> flatIdx;
            if (precomputedFlatTopIndices is not null && precomputedFlatTopIndices.Length == rows * k)
            {
                flatIdx = precomputedFlatTopIndices;
            }
            else
            {
                using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
                {
                    flatIdx = BuildFlatTopIndices(engine, topIdx2D, rows, cols, k);
                }
            }

            var stuTopLog = engine.Reshape(
                engine.TensorGather(engine.Reshape(lsm, new[] { rows * cols }), flatIdx, 0),
                new[] { rows, k });

            // q log q stays on the tape so a trainable teacher receives its d/dq = log q + 1 (0 where q = 0: the
            // where-safe log has a zero-gradient branch there). A constant q has no path back to anything trainable.
            var zeroTop = new Tensor<T>(new[] { rows, k });
            var oneTop = Tensor<T>.CreateDefault(new[] { rows, k }, NumOps.One);
            var qTopSafe = engine.TensorWhere(engine.TensorGreaterThan(qTop2D, zeroTop), qTop2D, oneTop);
            var teacherTopNegEntSum = engine.ReduceSum(
                engine.TensorMultiply(qTop2D, engine.TensorLog(qTopSafe)),
                new[] { 0, 1 },
                keepDims: false);

            var topCrossSum = engine.ReduceSum(
                engine.TensorMultiply(qTop2D, stuTopLog),
                new[] { 0, 1 },
                keepDims: false);
            var totalKlSum = engine.TensorSubtract(
                AsScalar(engine, teacherTopNegEntSum),
                AsScalar(engine, topCrossSum));

            if (k < cols)
            {
                // The teacher tail mass 1 - sum(q) and its q log q term differentiate w.r.t. q as well. The clamp at 0
                // selects the constant branch when the tail is empty, so the tail contributes no gradient there.
                var mTeacher = engine.ReduceSum(qTop2D, new[] { 1 }, keepDims: true);
                var zeroRow = new Tensor<T>(new[] { rows, 1 });
                var oneRow = Tensor<T>.CreateDefault(new[] { rows, 1 }, NumOps.One);
                var rawTail = engine.TensorAddScalar(engine.TensorNegate(mTeacher), NumOps.One);
                var tailPositive = engine.TensorGreaterThan(rawTail, zeroRow);
                var qTail = engine.TensorWhere(tailPositive, rawTail, zeroRow);
                var qTailSafe = engine.TensorWhere(tailPositive, qTail, oneRow);
                var teacherTailNegEntSum = engine.ReduceSum(
                    engine.TensorMultiply(qTail, engine.TensorLog(qTailSafe)),
                    new[] { 0, 1 },
                    keepDims: false);

                Tensor<T> tailMask;
                Tensor<T> maxTailLog;
                using (new NoGradScope<T>())
                {
                    var onesFull = Tensor<T>.CreateDefault(new[] { rows, cols }, NumOps.One);
                    var zerosK = new Tensor<T>(new[] { rows, k });
                    tailMask = engine.TensorScatter(onesFull, topIdx2D, zerosK, 1);

                    var minLsm = engine.TensorNegate(engine.ReduceMax(engine.TensorNegate(lsm), new[] { 1 }, keepDims: true));
                    var belowMinK = engine.TensorBroadcastTo(
                        engine.TensorAddScalar(minLsm, NumOps.FromDouble(-1.0)),
                        new[] { rows, k });
                    var lsmForMax = engine.TensorScatter(lsm, topIdx2D, belowMinK, 1);
                    var rawMaxTailLog = engine.ReduceMax(lsmForMax, new[] { 1 }, keepDims: true);
                    double minFiniteTailShift = typeof(T) == typeof(float) ? -1e38 : -1e300;
                    maxTailLog = engine.TensorMax(
                        rawMaxTailLog,
                        Tensor<T>.CreateDefault(new[] { rows, 1 }, NumOps.FromDouble(minFiniteTailShift)));
                }

                // Shift by detached maxTailLog and zero Top-K slots BEFORE exp so selected entries never overflow float32.
                var shifted = engine.TensorSubtract(lsm, engine.TensorBroadcastTo(maxTailLog, new[] { rows, cols }));
                var shiftedTail = engine.TensorMultiply(shifted, tailMask);
                var tailExp = engine.TensorMultiply(engine.TensorExp(shiftedTail), tailMask);
                var sumTailExp = engine.ReduceSum(tailExp, new[] { 1 }, keepDims: true);
                var logTailStu = engine.TensorAdd(maxTailLog, engine.TensorLog(sumTailExp));

                var tailCrossSum = engine.ReduceSum(
                    engine.TensorMultiply(qTail, logTailStu),
                    new[] { 0, 1 },
                    keepDims: false);
                var tailKlSum = engine.TensorSubtract(
                    AsScalar(engine, teacherTailNegEntSum),
                    AsScalar(engine, tailCrossSum));
                totalKlSum = engine.TensorAdd(totalKlSum, tailKlSum);
            }

            softLoss = engine.TensorMultiplyScalar(totalKlSum, NumOps.FromDouble((temperature * temperature) / rows));
        }

        if (!needHard)
        {
            return softLoss ?? new Tensor<T>(Array.Empty<int>());
        }

        Tensor<T> hardLoss = ComputeHardCrossEntropyFallback(engine, student2D, trueTargets, trueTargetIndices, rows, cols);
        if (!needSoft || softLoss is null)
        {
            return effectiveAlpha == 1.0
                ? hardLoss
                : engine.TensorMultiplyScalar(hardLoss, NumOps.FromDouble(effectiveAlpha));
        }

        var weightedHard = engine.TensorMultiplyScalar(hardLoss, NumOps.FromDouble(effectiveAlpha));
        var weightedSoft = engine.TensorMultiplyScalar(softLoss, NumOps.FromDouble(1.0 - effectiveAlpha));
        return engine.TensorAdd(weightedHard, weightedSoft);
    }

    internal static (Tensor<T> TopProbs, Tensor<int> TopIndices) TemperatureSoftmaxTopKFallback(
        IEngine engine,
        Tensor<T> logits,
        double temperature,
        int effectiveK)
    {
        // On a recording tape the probabilities differentiate w.r.t. the logits, as the engine op's do; callers that
        // want constant targets (the sparse loss with a frozen teacher) extract them under their own no-grad scope.
        bool recording = !NoGradScope<T>.IsSuppressed && DifferentiableOps.IsRecording<T>();
        if (NeedsFloatWidening)
        {
            (Tensor<float> probsFloat, Tensor<int> idxInt) wide;
            using (new NoGradScope<T>())
            {
                wide = DistillationTensorEngineBridge<float>.TemperatureSoftmaxTopKFallback(
                    engine,
                    logits.Cast<float>(),
                    temperature,
                    effectiveK);
            }
            var probsT = wide.probsFloat.Cast<T>();
            if (recording)
            {
                DifferentiableOps.RecordUnary(
                    "TemperatureSoftmaxTopKWide",
                    probsT,
                    logits,
                    (gradOutput, inputs, _, _, eng, grads) =>
                    {
                        var lF = inputs[0].Cast<float>();
                        var gF = gradOutput.Cast<float>();
                        System.Collections.Generic.IReadOnlyDictionary<Tensor<float>, Tensor<float>> wg;
                        using (var ft = new GradientTape<float>())
                        {
                            var (pF, _) = DistillationTensorEngineBridge<float>.TemperatureSoftmaxTopKFallback(
                                eng, lF, temperature, effectiveK);
                            var weighted = eng.ReduceSum(
                                eng.TensorMultiply(pF, gF.Reshape(pF.Shape.ToArray())),
                                System.Linq.Enumerable.ToArray(System.Linq.Enumerable.Range(0, pF.Rank)),
                                keepDims: false);
                            wg = ft.ComputeGradients(weighted, new[] { lF });
                        }
                        if (wg.TryGetValue(lF, out var lg))
                        {
                            DifferentiableOps.AccumulateGrad(
                                grads, inputs[0], lg.Cast<T>().Reshape(inputs[0].Shape.ToArray()), eng);
                        }
                    });
            }
            return (probsT, wide.idxInt);
        }

        // The temporary-tensor scope would release intermediates the tape's backward still reads.
        using var tempScope = !recording && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive ? TensorScope.Begin() : null;
        int axis = logits.Rank - 1;
        var scaled = temperature == 1.0
            ? logits
            : engine.TensorMultiplyScalar(logits, NumOps.FromDouble(1.0 / temperature));
        var probs = engine.TensorSoftmax(scaled, axis);
        if (logits.Rank == 1)
        {
            var probs2D = engine.Reshape(probs, new[] { 1, probs.Length });
            var topVals2D = engine.TensorTopK(probs2D, effectiveK, 1, out var topIdx2D);
            var out1DProbs = engine.Reshape(topVals2D, new[] { effectiveK });
            var out1DIdx = topIdx2D.Reshape(new[] { effectiveK });
            if (tempScope is not null)
            {
                tempScope.Keep(out1DProbs);
                tempScope.Keep(out1DIdx);
            }
            return (out1DProbs, out1DIdx);
        }

        var topProbs = engine.TensorTopK(probs.IsContiguous ? probs : probs.Contiguous(), effectiveK, axis, out var topIndices);
        if (tempScope is not null)
        {
            tempScope.Keep(topProbs);
            tempScope.Keep(topIndices);
        }
        return (topProbs, topIndices);
    }

    internal static Tensor<int> BuildFlatTopIndices(IEngine engine, Tensor<int> topIndices2D, int rows, int cols, int k)
    {
        var rowOffsets = engine.TensorBroadcastTo(
            engine.Reshape(engine.TensorArange<int>(0, rows * cols, cols), new[] { rows, 1 }),
            new[] { rows, k });
        return engine.Reshape(engine.TensorAdd(rowOffsets, topIndices2D), new[] { rows * k });
    }

    /// <summary>
    /// Mean hard-label cross-entropy of <paramref name="student2D"/> (temperature 1) against dense targets or one class
    /// index per row, after the same label-layout validation the fused distillation losses apply.
    /// </summary>
    internal static Tensor<T> HardLabelCrossEntropy(
        IEngine engine,
        Tensor<T> student2D,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        int rows,
        int cols)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (student2D is null) throw new ArgumentNullException(nameof(student2D));
        ValidateLabelLayout(trueTargets, trueTargetIndices, rows, cols);
        return ComputeHardCrossEntropyFallback(engine, student2D, trueTargets, trueTargetIndices, rows, cols);
    }

    private static Tensor<T> ComputeHardCrossEntropyFallback(
        IEngine engine,
        Tensor<T> student2D,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        int rows,
        int cols)
    {
        var lsmHard = engine.TensorLogSoftmax(student2D, 1);

        if (trueTargetIndices is not null && trueTargetIndices.Length == rows)
        {
            Tensor<T> classIndicesFromInt;
            using (new NoGradScope<T>())
            {
                var flatInt = trueTargetIndices.Rank == 1
                    ? trueTargetIndices
                    : trueTargetIndices.Reshape(new[] { rows });
                classIndicesFromInt = flatInt.Cast<T>();
            }
            var pickedInt = engine.TensorGatherClassValues(lsmHard, classIndicesFromInt);
            var pickedIntSum = engine.ReduceSum(pickedInt, new[] { 0 }, keepDims: false);
            return AsScalar(engine, engine.TensorMultiplyScalar(pickedIntSum, NumOps.FromDouble(-1.0 / rows)));
        }

        if (trueTargets is not null && trueTargets.Length == rows * cols)
        {
            var targets2D = ReshapeTo2D(engine, trueTargets, rows, cols);
            // A class with zero target weight contributes nothing even where its log-probability is outside the type's
            // range (-Infinity for float logits of +-MaxValue); masking first keeps 0 * -Infinity from producing NaN.
            var zeros = Tensor<T>.CreateDefault(new[] { rows, cols }, NumOps.Zero);
            var maskedLsm = engine.TensorWhere(engine.TensorEquals(targets2D, zeros), zeros, lsmHard);
            var hardProd = engine.TensorMultiply(targets2D, maskedLsm);
            var hardSum = engine.ReduceSum(hardProd, new[] { 0, 1 }, keepDims: false);
            return AsScalar(engine, engine.TensorMultiplyScalar(hardSum, NumOps.FromDouble(-1.0 / rows)));
        }

        if (trueTargets is not null && cols > 1 && trueTargets.Length == rows)
        {
            var classIndicesAsT = trueTargets.Rank == 1 ? trueTargets : engine.Reshape(trueTargets, new[] { rows });
            var picked = engine.TensorGatherClassValues(lsmHard, classIndicesAsT);
            var pickedSum = engine.ReduceSum(picked, new[] { 0 }, keepDims: false);
            return AsScalar(engine, engine.TensorMultiplyScalar(pickedSum, NumOps.FromDouble(-1.0 / rows)));
        }

        throw new ArgumentException(
            $"Distillation hard targets must have shape [{rows}, {cols}] (dense/one-hot) or length {rows} (class indices).");
    }

    // Supplied hard labels are dense [rows, cols] targets or one class index per row (as int indices, or as T values);
    // any other layout is rejected here, before a kernel is chosen, so the fused and fallback paths agree.
    private static void ValidateLabelLayout(Tensor<T>? trueTargets, Tensor<int>? trueTargetIndices, int rows, int cols)
    {
        if (trueTargetIndices is not null && trueTargetIndices.Length > 0)
        {
            if (trueTargetIndices.Length != rows)
            {
                throw new ArgumentException(
                    $"{trueTargetIndices.Length} hard-label indices do not give one class index for each of {rows} rows.",
                    nameof(trueTargetIndices));
            }

            return;
        }

        if (trueTargets is not null && trueTargets.Length > 0
            && trueTargets.Length != rows * cols && !(cols > 1 && trueTargets.Length == rows))
        {
            throw new ArgumentException(
                $"Hard labels of {trueTargets.Length} values match neither {rows}x{cols} dense targets nor {rows} class indices.",
                nameof(trueTargets));
        }
    }

    // The label arguments a fused kernel receives. Class indices carried as T become int indices eagerly; inside a
    // compiled-plan capture the host cast would not be replayed, so they become one-hot dense targets built from engine
    // ops the plan records instead, keeping the supervision on every replay.
    private static void ResolveForwardedLabels(
        IEngine engine,
        Tensor<T>? trueTargets,
        Tensor<int>? trueTargetIndices,
        int rows,
        int cols,
        out Tensor<T>? forwardedTargets,
        out Tensor<int>? forwardedIndices)
    {
        forwardedTargets = null;
        forwardedIndices = null;
        if (trueTargetIndices is not null && trueTargetIndices.Length == rows)
        {
            forwardedIndices = trueTargetIndices.Rank == 1 ? trueTargetIndices : trueTargetIndices.Reshape(new[] { rows });
        }
        else if (trueTargets is not null && trueTargets.Length == rows * cols)
        {
            forwardedTargets = ReshapeTo2D(engine, trueTargets, rows, cols);
        }
        else if (trueTargets is not null && cols > 1 && trueTargets.Length == rows)
        {
            using (new NoGradScope<T>())
            {
                if (AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive)
                {
                    var shape = new[] { rows, cols };
                    var ids = engine.TensorBroadcastTo(engine.Reshape(trueTargets, new[] { rows, 1 }), shape);
                    var classes = engine.TensorBroadcastTo(
                        engine.Reshape(engine.TensorArange<T>(0.0, cols, 1.0), new[] { 1, cols }), shape);
                    forwardedTargets = engine.TensorEquals(ids, classes);
                }
                else
                {
                    forwardedIndices = engine.Reshape(trueTargets, new[] { rows }).Cast<int>();
                }
            }
        }
    }

    private static void ValidateComponentAccumulator(Tensor<T>? componentAccumulator)
    {
        if (componentAccumulator is not null
            && (componentAccumulator.Rank != 1 || componentAccumulator.Length != DistillationComponentSlots.Count))
        {
            throw new ArgumentException(
                $"The distillation component accumulator must be a rank-1 tensor of length {DistillationComponentSlots.Count}.",
                nameof(componentAccumulator));
        }
    }

    // The loss blends (1 - alpha) * soft + alpha * hard, so with the soft sum known the hard sum follows from the loss
    // itself: hardSum = (rows * loss - (1 - alpha) * softSum) / alpha.
    private static Tensor<T> HardSumFromBlend(IEngine engine, Tensor<T> loss, Tensor<T> softSum, int rows, double alpha)
        => engine.TensorMultiplyScalar(
            engine.TensorSubtract(
                engine.TensorMultiplyScalar(engine.Reshape(loss, new[] { 1 }), NumOps.FromDouble(rows)),
                engine.TensorMultiplyScalar(softSum, NumOps.FromDouble(1.0 - alpha))),
            NumOps.FromDouble(1.0 / alpha));

    // Components composed from engine ops for an engine without the fused component overload. Every op stays on the
    // engine (device-resident on a GPU engine, recorded under GraphMode), so no host read happens per step either.
    private static void AccumulateFullComponentsComposed(
        IEngine engine,
        Tensor<T> stu2D,
        Tensor<T> tea2D,
        Tensor<T> loss,
        int rows,
        int cols,
        double temperature,
        double alpha,
        bool labeled,
        Tensor<T> accumulator)
    {
        using var noGrad = new NoGradScope<T>();
        var softLoss = labeled ? DistillationKlCrossEntropy(engine, stu2D, tea2D, null, null, temperature, 0.0) : loss;
        var softSum = engine.TensorMultiplyScalar(engine.Reshape(softLoss, new[] { 1 }), NumOps.FromDouble(rows));
        var hardSum = labeled ? HardSumFromBlend(engine, loss, softSum, rows, alpha) : null;

        var teacherLogProbs = engine.TensorLogSoftmax(engine.TensorMultiplyScalar(tea2D, NumOps.FromDouble(1.0 / temperature)), 1);
        var entropy = engine.TensorNegate(engine.ReduceSum(
            engine.TensorMultiply(engine.TensorExp(teacherLogProbs), teacherLogProbs), new[] { 0, 1 }, keepDims: false));

        var shape = new[] { rows, cols };
        var studentAtMax = engine.TensorEquals(stu2D, engine.TensorBroadcastTo(engine.ReduceMax(stu2D, new[] { 1 }, keepDims: true), shape));
        var teacherAtMax = engine.TensorEquals(tea2D, engine.TensorBroadcastTo(engine.ReduceMax(tea2D, new[] { 1 }, keepDims: true), shape));
        var agreeRows = engine.ReduceMax(engine.TensorMultiply(studentAtMax, teacherAtMax), new[] { 1 }, keepDims: false);
        var agreement = engine.ReduceSum(engine.Reshape(agreeRows, new[] { rows }), new[] { 0 }, keepDims: false);

        AddComposedComponents(engine, softSum, hardSum, entropy, agreement, rows, accumulator);
    }

    private static void AccumulateSparseComponentsComposed(
        IEngine engine,
        Tensor<T> stu2D,
        Tensor<T> probs2D,
        Tensor<int> idx2D,
        Tensor<T> loss,
        int rows,
        int cols,
        int k,
        double temperature,
        double alpha,
        bool labeled,
        Tensor<T> accumulator)
    {
        using var noGrad = new NoGradScope<T>();
        var softLoss = labeled
            ? SparseTopKTailDistillationLoss(engine, stu2D, probs2D, idx2D, null, null, temperature, 0.0)
            : loss;
        var softSum = engine.TensorMultiplyScalar(engine.Reshape(softLoss, new[] { 1 }), NumOps.FromDouble(rows));
        var hardSum = labeled ? HardSumFromBlend(engine, loss, softSum, rows, alpha) : null;

        // Entropy of the (K + 1)-outcome teacher distribution: the top-K probabilities plus the remaining tail mass.
        var zeroTop = Tensor<T>.CreateDefault(new[] { rows, k }, NumOps.Zero);
        var oneTop = Tensor<T>.CreateDefault(new[] { rows, k }, NumOps.One);
        var safeTop = engine.TensorWhere(engine.TensorGreaterThan(probs2D, zeroTop), probs2D, oneTop);
        var entropy = engine.TensorNegate(engine.ReduceSum(
            engine.TensorMultiply(probs2D, engine.TensorLog(safeTop)), new[] { 0, 1 }, keepDims: false));
        if (k < cols)
        {
            var zeroRow = Tensor<T>.CreateDefault(new[] { rows, 1 }, NumOps.Zero);
            var oneRow = Tensor<T>.CreateDefault(new[] { rows, 1 }, NumOps.One);
            var tail = engine.TensorMax(
                engine.TensorAddScalar(engine.TensorNegate(engine.ReduceSum(probs2D, new[] { 1 }, keepDims: true)), NumOps.One),
                zeroRow);
            var safeTail = engine.TensorWhere(engine.TensorGreaterThan(tail, zeroRow), tail, oneRow);
            entropy = engine.TensorSubtract(entropy, engine.ReduceSum(
                engine.TensorMultiply(tail, engine.TensorLog(safeTail)), new[] { 0, 1 }, keepDims: false));
        }

        // Teacher top-1 = the first top-K column with the row's largest probability; the student agrees when its logit
        // at that class equals its row maximum.
        var bestColumn = engine.Reshape(engine.TensorArgMax(probs2D, 1), new[] { rows });
        var topRowBase = engine.TensorArange<int>(0.0, (double)rows * k, k);
        var bestClass = engine.TensorGather(engine.Reshape(idx2D, new[] { rows * k }), engine.TensorAdd(topRowBase, bestColumn), 0);
        var studentRowBase = engine.TensorArange<int>(0.0, (double)rows * cols, cols);
        var studentAtBest = engine.TensorGather(engine.Reshape(stu2D, new[] { rows * cols }), engine.TensorAdd(studentRowBase, bestClass), 0);
        var studentMax = engine.Reshape(engine.ReduceMax(stu2D, new[] { 1 }, keepDims: false), new[] { rows });
        var agreement = engine.ReduceSum(engine.TensorEquals(studentAtBest, studentMax), new[] { 0 }, keepDims: false);

        AddComposedComponents(engine, softSum, hardSum, entropy, agreement, rows, accumulator);
    }

    private static void AddComposedComponents(
        IEngine engine,
        Tensor<T> softSum,
        Tensor<T>? hardSum,
        Tensor<T> entropy,
        Tensor<T> agreement,
        int rows,
        Tensor<T> accumulator)
    {
        var one = new[] { 1 };
        var parts = new[]
        {
            engine.Reshape(softSum, one),
            hardSum is null ? new Tensor<T>(new[] { NumOps.Zero }, one) : engine.Reshape(hardSum, one),
            engine.Reshape(entropy, one),
            engine.Reshape(agreement, one),
            new Tensor<T>(new[] { NumOps.FromDouble(rows) }, one),
            new Tensor<T>(new[] { hardSum is null ? NumOps.Zero : NumOps.FromDouble(rows) }, one),
        };
        engine.TensorAddInPlace(accumulator, engine.TensorConcatenate(parts, 0));
    }

    private static Tensor<T> ReshapeTo2D(IEngine engine, Tensor<T> tensor, int rows, int cols)
        => tensor.Rank == 2 && tensor.Shape[0] == rows && tensor.Shape[1] == cols
            ? tensor
            : engine.Reshape(tensor, new[] { rows, cols });

    private static Tensor<T> AsScalar(IEngine engine, Tensor<T> scalarOrOneElement)
        => scalarOrOneElement.Rank == 0
            ? scalarOrOneElement
            : engine.Reshape(scalarOrOneElement, Array.Empty<int>());

    private static void ValidateHyperparameters(double temperature, double alpha)
    {
        if (temperature <= 0.0 || double.IsNaN(temperature) || double.IsInfinity(temperature))
            throw new ArgumentOutOfRangeException(nameof(temperature), temperature, "Temperature must be finite and positive.");
        if (alpha < 0.0 || alpha > 1.0 || double.IsNaN(alpha))
            throw new ArgumentOutOfRangeException(nameof(alpha), alpha, "Alpha must be in [0, 1].");
    }

    private static void ValidateMatchingLogitShapes(Tensor<T> student, Tensor<T> teacher, out int rows, out int cols)
    {
        if (student.Length == 0 || teacher.Length == 0)
            throw new ArgumentException("Student and teacher logit tensors must be non-empty.");
        if (student.Length != teacher.Length)
        {
            throw new ArgumentException(
                $"Student logits length ({student.Length}) must match teacher logits length ({teacher.Length}).");
        }

        cols = student.Rank <= 1 ? student.Length : student.Shape[student.Rank - 1];
        int teacherCols = teacher.Rank <= 1 ? teacher.Length : teacher.Shape[teacher.Rank - 1];
        if (cols <= 0 || cols != teacherCols)
        {
            throw new ArgumentException(
                $"Student output classes ({cols}) must match teacher output classes ({teacherCols}).");
        }
        rows = student.Length / cols;
    }

    private static CustomEngineBindings ResolveCustomBindings(IEngine engine)
    {
        var type = engine.GetType();
        if (ReferenceEquals(type, s_cpuEngineType) || ReferenceEquals(type, s_gpuEngineType))
            return CustomEngineBindings.Empty;

        return s_customBindings.GetOrAdd(type, static concreteType => new CustomEngineBindings
        {
            KlCe = TryBindInstanceAsOpenEngineDelegate<DistillationKlCeDelegate>(
                concreteType,
                "TensorDistillationKlCrossEntropy",
                parameterCount: 6),
            SparseTopK = TryBindInstanceAsOpenEngineDelegate<SparseTopKTailLossDelegate>(
                concreteType,
                "TensorSparseTopKTailDistillationLoss",
                parameterCount: 7),
            TempSoftmaxTopK = TryBindInstanceAsOpenEngineDelegate<TemperatureSoftmaxTopKDelegate>(
                concreteType,
                "TensorTemperatureSoftmaxTopK",
                parameterCount: 3),
        });
    }

    private static TDelegate? TryBindDelegate<TDelegate>(
        Type targetType,
        string methodName,
        int parameterCount,
        bool includeNonPublic = false)
        where TDelegate : class, Delegate
    {
        Exception? lastFailure = null;
        bool sawCandidate = false;
        var flags = BindingFlags.Public | BindingFlags.Instance | (includeNonPublic ? BindingFlags.NonPublic : BindingFlags.Default);
        foreach (var candidate in BindingCandidates(targetType.GetMethods(flags), methodName, parameterCount))
        {
            sawCandidate = true;
            try
            {
                var closed = candidate.MakeGenericMethod(typeof(T));
                if (!targetType.IsInterface
                    && Delegate.CreateDelegate(typeof(TDelegate), closed, throwOnBindFailure: false) is TDelegate openDel)
                {
                    return openDel;
                }

                if (CompileMethodCallDelegate<TDelegate>(targetType, closed) is { } compiled)
                    return compiled;
            }
            catch (Exception ex) when (IsExpectedBindFailure(ex))
            {
                // An overload of the same name and arity whose signature does not fit: try the next one.
                lastFailure = ex;
            }
        }

        ReportBindFailure(targetType, methodName, sawCandidate, lastFailure);
        return null;
    }

    // Same-name generic overloads with one type parameter and the expected arity: the only shapes a kernel can have.
    private static IEnumerable<MethodInfo> BindingCandidates(MethodInfo[] methods, string methodName, int parameterCount)
    {
        for (int i = 0; i < methods.Length; i++)
        {
            var candidate = methods[i];
            if (string.Equals(candidate.Name, methodName, StringComparison.Ordinal)
                && candidate.IsGenericMethodDefinition
                && candidate.GetGenericArguments().Length == 1
                && candidate.GetParameters().Length == parameterCount)
            {
                yield return candidate;
            }
        }
    }

    // The failures reflection raises for a signature that does not fit (generic constraints, parameter types, an
    // incompatible Tensors assembly); anything else is a real fault and propagates.
    private static bool IsExpectedBindFailure(Exception ex)
        => ex is ArgumentException or InvalidOperationException or NotSupportedException or TypeLoadException
            or MissingMethodException or MemberAccessException;

    // Bindings are resolved once per type, so this reports each unusable kernel once.
    private static void ReportBindFailure(Type targetType, string methodName, bool sawCandidate, Exception? lastFailure)
    {
        if (!sawCandidate)
            return; // No such kernel on this engine: the composed path is the expected route.
        System.Diagnostics.Trace.TraceWarning(
            $"AiDotNet distillation: {targetType.FullName}.{methodName} has no overload compatible with this build"
            + (lastFailure is null ? string.Empty : $" ({lastFailure.GetType().Name}: {lastFailure.Message})")
            + "; using the composed engine-op path instead.");
    }

    private static TDelegate? CompileMethodCallDelegate<TDelegate>(Type instanceType, MethodInfo closedMethod)
        where TDelegate : class, Delegate
    {
        var invoke = typeof(TDelegate).GetMethod("Invoke");
        if (invoke is null) return null;
        var delParams = invoke.GetParameters();
        var methodParams = closedMethod.GetParameters();
        if (delParams.Length != methodParams.Length + 1) return null;

        var exprParams = new ParameterExpression[delParams.Length];
        for (int i = 0; i < delParams.Length; i++)
        {
            exprParams[i] = Expression.Parameter(delParams[i].ParameterType, delParams[i].Name ?? $"p{i}");
        }

        Expression instanceExpr = exprParams[0].Type == instanceType
            ? exprParams[0]
            : Expression.Convert(exprParams[0], instanceType);

        var callArgs = new Expression[methodParams.Length];
        for (int i = 0; i < methodParams.Length; i++)
        {
            if (exprParams[i + 1].Type != methodParams[i].ParameterType)
                return null;
            callArgs[i] = exprParams[i + 1];
        }

        var callExpr = Expression.Call(instanceExpr, closedMethod, callArgs);
        if (callExpr.Type != invoke.ReturnType)
            return null;

        return Expression.Lambda<TDelegate>(callExpr, exprParams).Compile();
    }

    private static TDelegate? TryBindInstanceAsOpenEngineDelegate<TDelegate>(Type concreteType, string methodName, int parameterCount)
        where TDelegate : class, Delegate
    {
        // Kernels declared on the concrete type win; inherited ones (a custom base engine's) are searched when none of
        // those bind, so adding an unrelated public method to a subclass does not hide its base class's kernel.
        Exception? lastFailure = null;
        bool sawCandidate = false;
        var declared = concreteType.GetMethods(BindingFlags.DeclaredOnly | BindingFlags.Public | BindingFlags.Instance);
        var all = concreteType.GetMethods(BindingFlags.Public | BindingFlags.Instance);
        foreach (var methods in new[] { declared, all })
        {
            foreach (var candidate in BindingCandidates(methods, methodName, parameterCount))
            {
                sawCandidate = true;
                try
                {
                    var closed = candidate.MakeGenericMethod(typeof(T));
                    if (typeof(TDelegate) == typeof(DistillationKlCeDelegate))
                        return (TDelegate)(object)CreateTypedKlCeWrapper(concreteType, closed);
                    if (typeof(TDelegate) == typeof(SparseTopKTailLossDelegate))
                        return (TDelegate)(object)CreateTypedSparseTopKWrapper(concreteType, closed);
                    if (typeof(TDelegate) == typeof(TemperatureSoftmaxTopKDelegate))
                        return (TDelegate)(object)CreateTypedTempTopKWrapper(concreteType, closed);
                }
                catch (Exception ex) when (IsExpectedBindFailure(ex) || ex is TargetInvocationException { InnerException: { } inner } && IsExpectedBindFailure(inner))
                {
                    lastFailure = ex;
                }
            }
        }

        ReportBindFailure(concreteType, methodName, sawCandidate, lastFailure);
        return null;
    }

    private static DistillationKlCeDelegate CreateTypedKlCeWrapper(Type concreteType, MethodInfo closed)
    {
        var method = typeof(DistillationTensorEngineBridge<T>)
            .GetMethod(nameof(CreateTypedKlCeWrapperCore), BindingFlags.NonPublic | BindingFlags.Static);
        if (method is null)
            throw new InvalidOperationException("Missing CreateTypedKlCeWrapperCore.");
        var generic = method.MakeGenericMethod(concreteType);
        return generic.Invoke(null, new object[] { closed }) as DistillationKlCeDelegate
            ?? throw new InvalidOperationException("Failed to create typed DistillationKlCeDelegate.");
    }

    private static DistillationKlCeDelegate CreateTypedKlCeWrapperCore<TEngine>(MethodInfo closed)
        where TEngine : class, IEngine
    {
        var open = (Func<TEngine, Tensor<T>, Tensor<T>, Tensor<T>?, Tensor<int>?, double, double, Tensor<T>>)
            Delegate.CreateDelegate(
                typeof(Func<TEngine, Tensor<T>, Tensor<T>, Tensor<T>?, Tensor<int>?, double, double, Tensor<T>>),
                closed);
        return (eng, s, t, tt, ti, temp, a) => open((TEngine)eng, s, t, tt, ti, temp, a);
    }

    private static SparseTopKTailLossDelegate CreateTypedSparseTopKWrapper(Type concreteType, MethodInfo closed)
    {
        var method = typeof(DistillationTensorEngineBridge<T>)
            .GetMethod(nameof(CreateTypedSparseTopKWrapperCore), BindingFlags.NonPublic | BindingFlags.Static);
        if (method is null)
            throw new InvalidOperationException("Missing CreateTypedSparseTopKWrapperCore.");
        var generic = method.MakeGenericMethod(concreteType);
        return generic.Invoke(null, new object[] { closed }) as SparseTopKTailLossDelegate
            ?? throw new InvalidOperationException("Failed to create typed SparseTopKTailLossDelegate.");
    }

    private static SparseTopKTailLossDelegate CreateTypedSparseTopKWrapperCore<TEngine>(MethodInfo closed)
        where TEngine : class, IEngine
    {
        var open = (Func<TEngine, Tensor<T>, Tensor<T>, Tensor<int>, Tensor<T>?, Tensor<int>?, double, double, Tensor<T>>)
            Delegate.CreateDelegate(
                typeof(Func<TEngine, Tensor<T>, Tensor<T>, Tensor<int>, Tensor<T>?, Tensor<int>?, double, double, Tensor<T>>),
                closed);
        return (eng, s, tp, ti, tt, tti, temp, a) => open((TEngine)eng, s, tp, ti, tt, tti, temp, a);
    }

    private static TemperatureSoftmaxTopKDelegate CreateTypedTempTopKWrapper(Type concreteType, MethodInfo closed)
    {
        var method = typeof(DistillationTensorEngineBridge<T>)
            .GetMethod(nameof(CreateTypedTempTopKWrapperCore), BindingFlags.NonPublic | BindingFlags.Static);
        if (method is null)
            throw new InvalidOperationException("Missing CreateTypedTempTopKWrapperCore.");
        var generic = method.MakeGenericMethod(concreteType);
        return generic.Invoke(null, new object[] { closed }) as TemperatureSoftmaxTopKDelegate
            ?? throw new InvalidOperationException("Failed to create typed TemperatureSoftmaxTopKDelegate.");
    }

    private static TemperatureSoftmaxTopKDelegate CreateTypedTempTopKWrapperCore<TEngine>(MethodInfo closed)
        where TEngine : class, IEngine
    {
        var open = (Func<TEngine, Tensor<T>, double, int, ValueTuple<Tensor<T>, Tensor<int>>>)
            Delegate.CreateDelegate(
                typeof(Func<TEngine, Tensor<T>, double, int, ValueTuple<Tensor<T>, Tensor<int>>>),
                closed);
        return (eng, logits, temp, k) => open((TEngine)eng, logits, temp, k);
    }
}

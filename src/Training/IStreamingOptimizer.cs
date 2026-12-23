using System;
using System.Collections.Generic;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Training;

/// <summary>
/// Optimizer-in-backward contract for the memory-bounded streaming training path.
/// </summary>
internal interface IStreamingOptimizer<T>
{
    void BeginStep();
    void Apply(Tensor<T> param, Tensor<T> grad);
    void ApplyBatch(IReadOnlyList<Tensor<T>> parameters, IReadOnlyList<Tensor<T>> gradients);

    /// <summary>
    /// Called once after every parameter's gradient has been handed to <see cref="Apply"/> for
    /// the current step. Staged exact-clipping and full-gradient optimizers perform their global
    /// clip and parameter update here; immediate per-segment modes no-op.
    /// </summary>
    void EndStep();
}

/// <summary>
/// Optional contract implemented by streaming optimizers and <c>GradientBasedOptimizerBase</c>
/// adapters that support single-backward staged exact global-norm clipping in <see cref="IStreamingOptimizer{T}.EndStep"/>.
/// </summary>
internal interface IStagedClippingStreamingOptimizer<T> : IStreamingOptimizer<T>
{
    void ConfigureStagedClipping(
        StreamingGradientClipMode? clipMode,
        double maxGradNorm,
        double optimizerClipNorm = 0.0,
        PerGradientClip optimizerClipValue = default,
        HashSet<Tensor<T>>? clipSet = null,
        Func<Tensor<T>, Tensor<T>, Tensor<T>>? postClipRegularizer = null,
        T? stepLoss = default);

    /// <summary>
    /// Supplies the canonical full-model parameter order for the upcoming streaming step so native
    /// optimizer state and checkpoints index moments by full-model parameter position even across
    /// per-segment subset callbacks.
    /// </summary>
    void RegisterStepParameterOrder(IReadOnlyList<Tensor<T>>? modelParameters);

    /// <summary>
    /// Releases any staged gradients and per-step state without updating model parameters when a
    /// backward pass fails before <see cref="IStreamingOptimizer{T}.EndStep"/> or during disposal.
    /// </summary>
    void AbortStep();
}

/// <summary>
/// Overflow-safe LAPACK <c>dnrm2</c>-style scaled sum-of-squares representation
/// (<c>norm = Scale * sqrt(SumSqScaled)</c>) that distinguishes finite gradients whose raw square
/// overflows <see cref="double"/> (e.g. <c>[1e200]</c>) from true <c>NaN</c> or <c>Infinity</c>
/// gradient elements.
/// </summary>
internal struct ScaledNormAccumulator
{
    private static readonly CpuEngine s_cpuEngine = new();

    public double Scale;
    public double SumSqScaled;
    public bool HasNaN;
    public bool HasInf;

    public bool IsNonFinite => HasNaN || HasInf;

    public double Norm => HasNaN
        ? double.NaN
        : HasInf
            ? double.PositiveInfinity
            : Scale * Math.Sqrt(SumSqScaled);

    public double NormSquaredOrPosInf
    {
        get
        {
            if (HasNaN) return double.NaN;
            if (HasInf) return double.PositiveInfinity;
            if (Scale <= 0.0 || SumSqScaled <= 0.0) return 0.0;
            return (Scale * Scale) * SumSqScaled;
        }
    }

    public bool HasOverflowingFiniteSquare =>
        !IsNonFinite && Scale > 0.0 && SumSqScaled > 0.0 && double.IsInfinity((Scale * Scale) * SumSqScaled);

    public void IncludeFiniteNorm(double tensorScale, double tensorSumSqScaled)
    {
        if (IsNonFinite || tensorScale <= 0.0 || tensorSumSqScaled <= 0.0)
        {
            return;
        }

        if (Scale <= 0.0)
        {
            Scale = tensorScale;
            SumSqScaled = tensorSumSqScaled;
        }
        else if (tensorScale > Scale)
        {
            double ratio = Scale / tensorScale;
            SumSqScaled = SumSqScaled * (ratio * ratio) + tensorSumSqScaled;
            Scale = tensorScale;
        }
        else
        {
            double ratio = tensorScale / Scale;
            SumSqScaled += tensorSumSqScaled * (ratio * ratio);
        }
    }

    public void IncludeElement(double value)
    {
        if (double.IsNaN(value))
        {
            HasNaN = true;
            return;
        }

        if (double.IsInfinity(value))
        {
            HasInf = true;
            return;
        }

        if (IsNonFinite)
        {
            return;
        }

        double abs = Math.Abs(value);
        if (abs <= 0.0)
        {
            return;
        }

        if (abs > Scale)
        {
            double ratio = Scale / abs;
            SumSqScaled = SumSqScaled * (ratio * ratio) + 1.0;
            Scale = abs;
        }
        else
        {
            double ratio = abs / Scale;
            SumSqScaled += ratio * ratio;
        }
    }

    public void IncludeTensor<T>(Tensor<T> grad, INumericOperations<T> ops)
    {
        if (grad is null || grad.Length == 0 || HasNaN)
        {
            return;
        }

        if (!grad.HasPendingGpuData
            && Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>.TrySumOfSquaresHostSimd(grad, out double simdSq)
            && !double.IsNaN(simdSq)
            && !double.IsInfinity(simdSq))
        {
            IncludeFiniteNorm(1.0, simdSq);
            return;
        }

        IEngine eng = grad.HasPendingGpuData ? AiDotNetEngine.Current : s_cpuEngine;
        double sq = ops.ToDouble(eng.TensorSumOfSquares(grad));
        if (double.IsNaN(sq))
        {
            HasNaN = true;
            return;
        }

        if (!double.IsInfinity(sq))
        {
            IncludeFiniteNorm(1.0, sq);
            return;
        }

        using var scope = TensorScope.Begin();
        double maxAbs = ops.ToDouble(eng.TensorMaxValue(eng.TensorAbs(grad)));
        if (double.IsNaN(maxAbs))
        {
            HasNaN = true;
            return;
        }

        if (double.IsInfinity(maxAbs))
        {
            HasInf = true;
            return;
        }

        if (maxAbs <= 0.0)
        {
            return;
        }

        var unit = eng.TensorDivideScalar(grad, ops.FromDouble(maxAbs));
        double unitSq = ops.ToDouble(eng.TensorSumOfSquares(unit));
        if (double.IsNaN(unitSq))
        {
            HasNaN = true;
            return;
        }

        if (double.IsInfinity(unitSq))
        {
            HasInf = true;
            return;
        }

        IncludeFiniteNorm(maxAbs, unitSq);
    }

    /// <summary>
    /// Computes <c>maxNorm / (norm + 1e-6)</c> directly from <c>(Scale, SumSqScaled)</c> without
    /// squaring <see cref="Scale"/> or overflowing <c>Scale * sqrt(SumSqScaled)</c>.
    /// </summary>
    public bool TryComputeClipScale(double maxNorm, out double clipScale)
    {
        clipScale = 1.0;
        if (IsNonFinite || maxNorm <= 0.0 || Scale <= 0.0 || SumSqScaled <= 0.0)
        {
            return false;
        }

        double root = Math.Sqrt(SumSqScaled);
        double thresholdScaled = maxNorm / Scale;
        if (root <= thresholdScaled)
        {
            return false;
        }

        clipScale = thresholdScaled / (root + (1e-6 / Scale));
        return clipScale < 1.0;
    }

    public ScaledNormAccumulator ScaledBy(double factor)
    {
        if (IsNonFinite || Scale <= 0.0 || SumSqScaled <= 0.0)
        {
            return this;
        }

        double absFactor = Math.Abs(factor);
        if (absFactor <= 0.0)
        {
            return default;
        }

        if (absFactor >= 1.0 || Scale <= double.MaxValue)
        {
            double newScale = Scale * absFactor;
            if (newScale > 0.0 && !double.IsInfinity(newScale))
            {
                return new ScaledNormAccumulator
                {
                    Scale = newScale,
                    SumSqScaled = SumSqScaled,
                };
            }
        }

        return new ScaledNormAccumulator
        {
            Scale = 1.0,
            SumSqScaled = (Scale * absFactor) * (Scale * absFactor) * SumSqScaled,
        };
    }

    public static ScaledNormAccumulator Combine(ScaledNormAccumulator first, ScaledNormAccumulator second)
    {
        var combined = new ScaledNormAccumulator
        {
            HasNaN = first.HasNaN || second.HasNaN,
            HasInf = first.HasInf || second.HasInf,
        };
        if (combined.IsNonFinite)
        {
            return combined;
        }

        combined.IncludeFiniteNorm(first.Scale, first.SumSqScaled);
        combined.IncludeFiniteNorm(second.Scale, second.SumSqScaled);
        return combined;
    }
}

/// <summary>
/// Shared compact <c>O(P)</c> gradient staging and exact current-step global L2 norm clipper used
/// uniformly by <c>GradientBasedOptimizerBase</c>'s streaming adapter, <see cref="FullPrecisionStreamingOptimizer{T}"/>,
/// and <see cref="BlockQuantizedStreamingOptimizer{T}"/>.
/// </summary>
internal sealed class StreamingStagedGradientBuffer<T> : IDisposable
{
    private readonly INumericOperations<T> _ops = MathHelper.GetNumericOperations<T>();
    private readonly List<Tensor<T>> _parameters = new();
    private readonly List<Tensor<T>> _gradients = new();
    private readonly Dictionary<Tensor<T>, int> _indexByParam = new(TensorReferenceComparer<Tensor<T>>.Instance);

    public StreamingGradientClipMode? ClipMode { get; private set; }
    public double MaxGradNorm { get; private set; }
    public double OptimizerClipNorm { get; private set; }
    public PerGradientClip OptimizerClipValue { get; private set; }
    public HashSet<Tensor<T>>? ClipSet { get; private set; }
    public Func<Tensor<T>, Tensor<T>, Tensor<T>>? PostClipRegularizer { get; private set; }
    public T StepLoss { get; set; }

    public bool IsStagedActive =>
        ClipMode is StreamingGradientClipMode.ExactStagedGlobalNorm
            or StreamingGradientClipMode.ExactHostStagedGlobalNorm;

    public int Count => _parameters.Count;

    private static readonly CpuEngine s_cpuEngine = new();

    public StreamingStagedGradientBuffer()
    {
        StepLoss = _ops.Zero;
    }

    public void Configure(
        StreamingGradientClipMode? clipMode,
        double maxGradNorm,
        double optimizerClipNorm,
        PerGradientClip optimizerClipValue,
        HashSet<Tensor<T>>? clipSet,
        Func<Tensor<T>, Tensor<T>, Tensor<T>>? postClipRegularizer,
        T? stepLoss)
    {
        ClipMode = clipMode;
        MaxGradNorm = maxGradNorm > 0.0 && !double.IsNaN(maxGradNorm) && !double.IsInfinity(maxGradNorm) ? maxGradNorm : 0.0;
        OptimizerClipNorm = optimizerClipNorm > 0.0 && !double.IsNaN(optimizerClipNorm) && !double.IsInfinity(optimizerClipNorm) ? optimizerClipNorm : 0.0;
        OptimizerClipValue = optimizerClipValue;
        ClipSet = clipSet;
        PostClipRegularizer = postClipRegularizer;
        StepLoss = stepLoss ?? _ops.Zero;
    }

    public void ClearConfiguration()
    {
        ClipMode = null;
        MaxGradNorm = 0.0;
        OptimizerClipNorm = 0.0;
        OptimizerClipValue = default;
        ClipSet = null;
        PostClipRegularizer = null;
        StepLoss = _ops.Zero;
    }

    public void ResetStep()
    {
        for (int i = 0; i < _gradients.Count; i++)
        {
            (_gradients[i] as IDisposable)?.Dispose();
        }
        _parameters.Clear();
        _gradients.Clear();
        _indexByParam.Clear();
    }

    public void AbortStep()
    {
        ResetStep();
        ClearConfiguration();
    }

    public void Stage(Tensor<T> param, Tensor<T> grad)
    {
        if (param is null) throw new ArgumentNullException(nameof(param));
        if (grad is null) throw new ArgumentNullException(nameof(grad));
        if (grad.Length != param.Length)
            throw new ArgumentException($"Gradient length ({grad.Length}) must match parameter length ({param.Length}).", nameof(grad));
        if (param.Length == 0) return;

        bool hostStage = ClipMode == StreamingGradientClipMode.ExactHostStagedGlobalNorm;
        using var suspendScope = TensorScope.Suspend();
        using var suspendArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var noGrad = new NoGradScope<T>();

        if (_indexByParam.TryGetValue(param, out int existingIdx))
        {
            var existing = _gradients[existingIdx];
            if (hostStage || (!existing.HasPendingGpuData && !grad.HasPendingGpuData))
            {
                Tensor<T> hostGrad;
                if (grad.HasPendingGpuData)
                {
                    var contiguous = grad.IsContiguous ? grad : grad.Contiguous();
                    hostGrad = new Tensor<T>((int[])existing._shape.Clone());
                    contiguous.AsSpan().Slice(0, hostGrad.Length).CopyTo(hostGrad.AsWritableSpan());
                }
                else
                {
                    hostGrad = grad.IsContiguous ? grad : grad.Contiguous();
                    if (!SameShape(hostGrad._shape, existing._shape))
                    {
                        hostGrad = s_cpuEngine.Reshape(hostGrad, existing._shape);
                    }
                }
                s_cpuEngine.TensorAddInPlace(existing, hostGrad);
            }
            else
            {
                var eng = AiDotNetEngine.Current;
                var aligned = !SameShape(grad._shape, existing._shape)
                    ? eng.Reshape(grad, existing._shape)
                    : grad;
                eng.TensorAddInPlace(existing, aligned);
            }
            return;
        }

        Tensor<T> staged;
        if (hostStage || !grad.HasPendingGpuData)
        {
            var contiguous = grad.IsContiguous ? grad : grad.Contiguous();
            staged = new Tensor<T>((int[])param._shape.Clone());
            contiguous.AsSpan().Slice(0, staged.Length).CopyTo(staged.AsWritableSpan());
        }
        else
        {
            var engine = AiDotNetEngine.Current;
            var reshaped = !SameShape(grad._shape, param._shape)
                ? engine.Reshape(grad, param._shape)
                : grad;
            staged = new Tensor<T>((int[])param._shape.Clone());
            engine.TensorCopy(reshaped, staged);
            TensorScope.Detach(staged);
        }

        _indexByParam[param] = _parameters.Count;
        _parameters.Add(param);
        _gradients.Add(staged);
    }

    public void StageBatch(IReadOnlyList<Tensor<T>> parameters, IReadOnlyList<Tensor<T>> gradients)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (gradients is null) throw new ArgumentNullException(nameof(gradients));
        int count = parameters.Count;
        if (gradients.Count != count)
            throw new ArgumentException("Parameters and gradients must have identical counts.", nameof(gradients));
        for (int i = 0; i < count; i++)
        {
            Stage(parameters[i], gradients[i]);
        }
    }

    /// <summary>
    /// Computes exact current-step global L2 norm across all staged parameters, clips all staged
    /// gradients in place BEFORE any parameter mutation, applies value-clipping and post-clip
    /// regularization if configured, and returns the staged lists for the optimizer step.
    /// </summary>
    public (IReadOnlyList<Tensor<T>> Parameters, IReadOnlyList<Tensor<T>> Gradients, double? PreClipNormSq, double? PostClipNormSq)
        ClipInPlaceAndMaterialize(bool monitorPreClipNorm = false)
    {
        int count = _parameters.Count;
        bool needClipNorm = MaxGradNorm > 0.0 || OptimizerClipNorm > 0.0;
        if (count == 0)
        {
            double? emptyNorm = needClipNorm || monitorPreClipNorm ? 0.0 : null;
            double? emptyPostNorm = needClipNorm ? 0.0 : null;
            return (_parameters, _gradients, emptyNorm, emptyPostNorm);
        }

        using var suspendScope = TensorScope.Suspend();
        using var suspendArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var noGrad = new NoGradScope<T>();

        ScaledNormAccumulator inSetAcc = default;
        ScaledNormAccumulator outsideAcc = default;
        bool measuredAnyNorm = needClipNorm || monitorPreClipNorm;
        bool omittedUpdatedParameterFromNorm = false;

        if (measuredAnyNorm)
        {
            for (int i = 0; i < count; i++)
            {
                var p = _parameters[i];
                var g = _gradients[i];
                bool inClipSet = ClipSet is null || ClipSet.Contains(p);
                if (!inClipSet && OptimizerClipNorm <= 0.0 && !monitorPreClipNorm)
                {
                    omittedUpdatedParameterFromNorm = true;
                    continue;
                }

                if (inClipSet)
                {
                    inSetAcc.IncludeTensor(g, _ops);
                }
                else
                {
                    outsideAcc.IncludeTensor(g, _ops);
                }
            }
        }

        var combinedPreClipAcc = ScaledNormAccumulator.Combine(inSetAcc, outsideAcc);
        // Outside gradients take part in a clip decision only through the optimizer's own bound. Measuring them for
        // monitoring must not change that decision: a non-finite outside gradient is reported, never acted on here.
        bool nonFinite = inSetAcc.IsNonFinite || (OptimizerClipNorm > 0.0 && outsideAcc.IsNonFinite);

        double networkScale = 1.0;
        bool networkClips = false;
        if (!nonFinite && MaxGradNorm > 0.0 && inSetAcc.TryComputeClipScale(MaxGradNorm, out double computedNetScale))
        {
            networkClips = true;
            networkScale = computedNetScale;
        }

        double optimizerScale = 1.0;
        bool optimizerClips = false;
        if (!nonFinite && !outsideAcc.IsNonFinite && OptimizerClipNorm > 0.0)
        {
            var afterNetInSet = networkClips ? inSetAcc.ScaledBy(networkScale) : inSetAcc;
            var afterNetTotal = ScaledNormAccumulator.Combine(afterNetInSet, outsideAcc);
            if (afterNetTotal.TryComputeClipScale(OptimizerClipNorm, out double computedOptScale))
            {
                optimizerClips = true;
                optimizerScale = computedOptScale;
            }
        }

        bool appliedEveryScaleExactly = true;
        if (networkClips || optimizerClips)
        {
            double inSetScale = networkScale * optimizerScale;
            for (int i = 0; i < count; i++)
            {
                var p = _parameters[i];
                var g = _gradients[i];
                bool inClipSet = ClipSet is null || ClipSet.Contains(p);
                double factor = inClipSet ? inSetScale : optimizerScale;
                if (Math.Abs(factor - 1.0) > 0.0)
                {
                    appliedEveryScaleExactly &= ScaleInPlace(g, factor);
                }
            }
        }

        if (OptimizerClipValue.IsActive)
        {
            for (int i = 0; i < count; i++)
            {
                if (OptimizerClipValue.IsNormPerTensor) OptimizerClipValue.Apply(_gradients[i]);
                else ClampInPlace(_gradients[i], OptimizerClipValue.Limit);
            }
        }

        bool ranPostClipRegularizer = false;
        if (PostClipRegularizer is { } regFn)
        {
            ranPostClipRegularizer = true;
            for (int i = 0; i < count; i++)
            {
                var p = _parameters[i];
                var g = _gradients[i];
                var updated = regFn(p, g);
                if (!ReferenceEquals(updated, g))
                {
                    (g as IDisposable)?.Dispose();
                    if (!updated.HasPendingGpuData)
                    {
                        var owned = new Tensor<T>((int[])p._shape.Clone());
                        (updated.IsContiguous ? updated : updated.Contiguous()).AsSpan().Slice(0, owned.Length).CopyTo(owned.AsWritableSpan());
                        _gradients[i] = owned;
                    }
                    else
                    {
                        TensorScope.Detach(updated);
                        _gradients[i] = updated;
                    }
                }
            }
        }

        double? preClipNormSq = measuredAnyNorm && !omittedUpdatedParameterFromNorm
            ? combinedPreClipAcc.NormSquaredOrPosInf
            : null;

        double? postClipNormSq = null;
        // The post-clip norm describes what the optimizer receives, so it is published only when every coefficient was
        // applied in the precision the estimate assumes.
        if (!ranPostClipRegularizer && !OptimizerClipValue.IsActive && needClipNorm && !omittedUpdatedParameterFromNorm
            && appliedEveryScaleExactly)
        {
            if (combinedPreClipAcc.IsNonFinite)
            {
                postClipNormSq = combinedPreClipAcc.NormSquaredOrPosInf;
            }
            else
            {
                double inSetScale = networkScale * optimizerScale;
                var postInSet = inSetAcc.ScaledBy(inSetScale);
                var postOutside = outsideAcc.ScaledBy(optimizerScale);
                var postTotal = ScaledNormAccumulator.Combine(postInSet, postOutside);
                postClipNormSq = postTotal.NormSquaredOrPosInf;
            }
        }

        return (_parameters, _gradients, preClipNormSq, postClipNormSq);
    }

    public Dictionary<Tensor<T>, Tensor<T>> BuildGradientDictionary()
    {
        var dict = new Dictionary<Tensor<T>, Tensor<T>>(_parameters.Count, TensorReferenceComparer<Tensor<T>>.Instance);
        for (int i = 0; i < _parameters.Count; i++)
        {
            dict[_parameters[i]] = _gradients[i];
        }
        return dict;
    }

    /// <summary>Scales <paramref name="grad"/> in place. Returns false when the coefficient could only be applied rounded
    /// to <typeparamref name="T"/> with a material error (for example a float coefficient that underflows to zero), so
    /// the caller does not publish a norm for a scale it did not apply.</summary>
    private bool ScaleInPlace(Tensor<T> grad, double scale)
    {
        // Host float and double multiply in double precision, so tiny coefficients are applied exactly.
        if (!grad.HasPendingGpuData
            && AiDotNet.Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>.TryScaleHostSimd(grad, scale))
        {
            return true;
        }

        T rounded = _ops.FromDouble(scale);
        IEngine eng = grad.HasPendingGpuData ? AiDotNetEngine.Current : s_cpuEngine;
        eng.TensorMultiplyScalarInPlace(grad, rounded);
        double applied = _ops.ToDouble(rounded);
        return Math.Abs(applied - scale) <= 1e-6 * Math.Abs(scale);
    }

    private void ClampInPlace(Tensor<T> grad, double maxValue)
    {
        T upper = _ops.FromDouble(maxValue);
        T lower = _ops.FromDouble(-maxValue);
        if (grad.HasPendingGpuData)
        {
            using var scope = TensorScope.Begin();
            var clamped = AiDotNetEngine.Current.TensorClamp(grad, lower, upper);
            AiDotNetEngine.Current.TensorCopy(clamped, grad);
            return;
        }

        s_cpuEngine.TensorClampInPlace(grad, lower, upper);
    }

    private static bool SameShape(int[] a, int[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++)
        {
            if (a[i] != b[i]) return false;
        }
        return true;
    }

    public void Dispose() => AbortStep();
}

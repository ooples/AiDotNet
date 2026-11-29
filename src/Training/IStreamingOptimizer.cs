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
        double optimizerClipValue = 0.0,
        HashSet<Tensor<T>>? clipSet = null,
        Func<Tensor<T>, Tensor<T>, Tensor<T>>? postClipRegularizer = null,
        T? stepLoss = default);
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
    public double OptimizerClipValue { get; private set; }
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
        double optimizerClipValue,
        HashSet<Tensor<T>>? clipSet,
        Func<Tensor<T>, Tensor<T>, Tensor<T>>? postClipRegularizer,
        T? stepLoss)
    {
        ClipMode = clipMode;
        MaxGradNorm = maxGradNorm > 0.0 && !double.IsNaN(maxGradNorm) && !double.IsInfinity(maxGradNorm) ? maxGradNorm : 0.0;
        OptimizerClipNorm = optimizerClipNorm > 0.0 && !double.IsNaN(optimizerClipNorm) && !double.IsInfinity(optimizerClipNorm) ? optimizerClipNorm : 0.0;
        OptimizerClipValue = optimizerClipValue > 0.0 && !double.IsNaN(optimizerClipValue) && !double.IsInfinity(optimizerClipValue) ? optimizerClipValue : 0.0;
        ClipSet = clipSet;
        PostClipRegularizer = postClipRegularizer;
        StepLoss = stepLoss ?? _ops.Zero;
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

    public void Stage(Tensor<T> param, Tensor<T> grad)
    {
        if (param is null) throw new ArgumentNullException(nameof(param));
        if (grad is null) throw new ArgumentNullException(nameof(grad));
        if (param.Length == 0 || grad.Length == 0) return;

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
                }
                s_cpuEngine.TensorAddInPlace(existing, hostGrad);
            }
            else
            {
                AiDotNetEngine.Current.TensorAddInPlace(existing, grad);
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
            var reshaped = grad.Length == param.Length && !SameShape(grad._shape, param._shape)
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
    public (IReadOnlyList<Tensor<T>> Parameters, IReadOnlyList<Tensor<T>> Gradients, double PreClipNormSq, double? PostClipNormSq)
        ClipInPlaceAndMaterialize()
    {
        int count = _parameters.Count;
        if (count == 0)
        {
            return (_parameters, _gradients, 0.0, 0.0);
        }

        using var suspendScope = TensorScope.Suspend();
        using var suspendArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var noGrad = new NoGradScope<T>();

        double totalNormSq = 0.0;
        double outsideNormSq = 0.0;
        bool needClipNorm = MaxGradNorm > 0.0 || OptimizerClipNorm > 0.0;

        if (needClipNorm)
        {
            for (int i = 0; i < count; i++)
            {
                var p = _parameters[i];
                var g = _gradients[i];
                bool inClipSet = ClipSet is null || ClipSet.Contains(p);
                if (!inClipSet && OptimizerClipNorm <= 0.0) continue;

                double sq = ComputeNormSquaredExact(g);
                if (inClipSet) totalNormSq += sq;
                else outsideNormSq += sq;
            }
        }

        double preClipGlobalNormSq = totalNormSq + outsideNormSq;
        bool nonFinite = double.IsNaN(preClipGlobalNormSq) || double.IsInfinity(preClipGlobalNormSq);

        double networkScale = 1.0;
        bool networkClips = false;
        if (!nonFinite && MaxGradNorm > 0.0 && totalNormSq > 0.0)
        {
            double totalNorm = Math.Sqrt(totalNormSq);
            if (totalNorm > MaxGradNorm)
            {
                networkClips = true;
                networkScale = MaxGradNorm / (totalNorm + 1e-6);
            }
        }

        double optimizerScale = 1.0;
        bool optimizerClips = false;
        if (!nonFinite && OptimizerClipNorm > 0.0)
        {
            double afterNetSq = (networkClips ? networkScale * networkScale * totalNormSq : totalNormSq) + outsideNormSq;
            double afterNetNorm = Math.Sqrt(afterNetSq);
            if (afterNetNorm > OptimizerClipNorm)
            {
                optimizerClips = true;
                optimizerScale = OptimizerClipNorm / (afterNetNorm + 1e-6);
            }
        }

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
                    ScaleInPlace(g, factor);
                }
            }
        }

        if (OptimizerClipValue > 0.0)
        {
            for (int i = 0; i < count; i++)
            {
                ClampInPlace(_gradients[i], OptimizerClipValue);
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

        double? postClipNormSq = null;
        if (!ranPostClipRegularizer && OptimizerClipValue <= 0.0 && needClipNorm)
        {
            if (nonFinite)
            {
                postClipNormSq = preClipGlobalNormSq;
            }
            else
            {
                double inSetScale = networkScale * optimizerScale;
                postClipNormSq = totalNormSq * inSetScale * inSetScale + outsideNormSq * optimizerScale * optimizerScale;
            }
        }

        return (_parameters, _gradients, preClipGlobalNormSq, postClipNormSq);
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

    private double ComputeNormSquaredExact(Tensor<T> grad)
    {
        if (!grad.HasPendingGpuData
            && Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>.TrySumOfSquaresHostSimd(grad, out double simdSq))
        {
            return simdSq;
        }

        IEngine eng = grad.HasPendingGpuData ? AiDotNetEngine.Current : s_cpuEngine;
        double sq = _ops.ToDouble(eng.TensorSumOfSquares(grad));
        if (!double.IsNaN(sq) && !double.IsInfinity(sq))
        {
            return sq;
        }

        using var scope = TensorScope.Begin();
        double maxAbs = _ops.ToDouble(eng.TensorMaxValue(eng.TensorAbs(grad)));
        if (maxAbs == 0.0 || double.IsNaN(maxAbs) || double.IsInfinity(maxAbs))
        {
            return sq;
        }

        var unit = eng.TensorDivideScalar(grad, _ops.FromDouble(maxAbs));
        return _ops.ToDouble(eng.TensorSumOfSquares(unit)) * maxAbs * maxAbs;
    }

    private void ScaleInPlace(Tensor<T> grad, double scale)
    {
        IEngine eng = grad.HasPendingGpuData ? AiDotNetEngine.Current : s_cpuEngine;
        eng.TensorMultiplyScalarInPlace(grad, _ops.FromDouble(scale));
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

    public void Dispose() => ResetStep();
}

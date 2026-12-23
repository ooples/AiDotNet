using System;
using System.Collections.Generic;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Training;

/// <summary>
/// #1662 lever #1: shared per-parameter FULL-PRECISION state machinery for the streaming
/// optimizer-in-backward path. Mirrors <see cref="BlockQuantizedStreamingOptimizer{T}"/>'s
/// contract (per-tensor state and update count keyed by reference, per-element update)
/// but stores moments as plain <c>double[]</c> with NO 8-bit block quantization and NO update
/// clamping — so the per-parameter fused update is bit-identical to the classic whole-vector
/// optimizer step. This is what lets single-pass fused optimizer-in-backward be the DEFAULT for
/// models that fit in memory (a pure memory + cache-locality win over collect-then-step) without
/// any accuracy drift, rather than only the OOM-survival path the 8-bit variants serve.
///
/// <para>Adam-family updates are element-wise independent given the parameter's step <c>t</c>, so
/// applying the update per parameter tensor (in topological backward order) with per-element
/// full-precision moments and one <c>t</c> per logical step produces exactly the same result as the
/// classic optimizer applying it over the concatenated parameter vector.</para>
/// </summary>
internal abstract class FullPrecisionStreamingOptimizer<T>
    : IStagedClippingStreamingOptimizer<T>, IStreamingOptimizerLearningRate, IStreamingParameterGroups<T>, IDisposable
{
    private readonly Dictionary<Tensor<T>, double[][]> _moments =
        new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly INumericOperations<T> _ops = MathHelper.GetNumericOperations<T>();
    private readonly int _momentCount;
    private readonly string _optimizerName;
    private StreamingStagedGradientBuffer<T>? _stagedBuffer;
    private bool _flushingStagedEndStep;

    private readonly StreamingParameterSteps<T> _parameterSteps = new();

    /// <summary>
    /// The number of updates the parameter being updated has taken, this one included. Bias correction uses it, as
    /// torch.optim does: a step that brought a parameter no gradient does not count for that parameter.
    /// </summary>
    protected int Step { get; private set; }

    private double _learningRate;
    private readonly StreamingParameterGroups<T> _groups = new();

    /// <summary>The learning rate of the parameter being updated.</summary>
    protected double LearningRate => _learningRate * _groups.RateFactor;

    /// <summary>The weight decay of the parameter being updated: 0 when it is exempt.</summary>
    protected double ParameterWeightDecay(double weightDecay) => _groups.Decays ? weightDecay : 0.0;

    public void SetParameterGroups(Dictionary<Tensor<T>, double>? rateFactors, HashSet<Tensor<T>>? decayExempt)
        => _groups.Set(rateFactors, decayExempt);

    protected FullPrecisionStreamingOptimizer(string optimizerName, double learningRate, int momentCount)
    {
        _optimizerName = optimizerName;
        _learningRate = learningRate;
        _momentCount = momentCount;
    }

    public void SetLearningRate(double learningRate)
    {
        if (learningRate > 0.0 && !double.IsNaN(learningRate) && !double.IsInfinity(learningRate))
            _learningRate = learningRate;
    }

    public void ConfigureStagedClipping(
        StreamingGradientClipMode? clipMode,
        double maxGradNorm,
        double optimizerClipNorm = 0.0,
        PerGradientClip optimizerClipValue = default,
        HashSet<Tensor<T>>? clipSet = null,
        Func<Tensor<T>, Tensor<T>, Tensor<T>>? postClipRegularizer = null,
        T? stepLoss = default)
    {
        if (clipMode is StreamingGradientClipMode.ExactStagedGlobalNorm
            or StreamingGradientClipMode.ExactHostStagedGlobalNorm)
        {
            _stagedBuffer ??= new StreamingStagedGradientBuffer<T>();
            _stagedBuffer.Configure(clipMode, maxGradNorm, optimizerClipNorm, optimizerClipValue, clipSet, postClipRegularizer, stepLoss);
        }
        else if (_stagedBuffer is not null)
        {
            _stagedBuffer.ResetStep();
            _stagedBuffer.Configure(null, 0.0, 0.0, 0.0, null, null, stepLoss);
        }
    }

    /// <summary>Stages the gradient for <see cref="EndStep"/> when staging is active; otherwise the update runs now, and
    /// <see cref="Step"/> becomes this parameter's update number.</summary>
    protected bool TryStageIfActive(Tensor<T> param, Tensor<T> grad)
    {
        if (!_flushingStagedEndStep && _stagedBuffer is { IsStagedActive: true } staged)
        {
            staged.Stage(param, grad);
            return true;
        }
        Step = _parameterSteps.UpdateNumber(param);
        _groups.Enter(param);
        return false;
    }

    private IReadOnlyList<Tensor<T>>? _stepParameters;

    public void BeginStep()
    {
        _parameterSteps.BeginStep();
        _stagedBuffer?.ResetStep();
        if (_stepParameters is not null)
        {
            AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheGeneration.NoteMutatedMany(_stepParameters);
        }
        else
        {
            AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheGeneration.Advance();
        }
    }

    public void RegisterStepParameterOrder(IReadOnlyList<Tensor<T>>? modelParameters)
    {
        _stepParameters = modelParameters;
    }

    public void AbortStep()
    {
        _flushingStagedEndStep = false;
        _stagedBuffer?.AbortStep();
    }

    public virtual void EndStep()
    {
        if (_stagedBuffer is not { IsStagedActive: true } staged)
            return;

        if (staged.Count == 0)
        {
            staged.AbortStep();
            return;
        }

        _flushingStagedEndStep = true;
        try
        {
            var (parameters, gradients, _, _) = staged.ClipInPlaceAndMaterialize();
            ApplyBatch(parameters, gradients);
            if (AiDotNetEngine.Current is DirectGpuTensorEngine sg)
            {
                for (int i = 0; i < parameters.Count; i++)
                {
                    var p = parameters[i];
                    if (!p.HasPendingGpuData && !sg.IsDeviceAuthoritative(p))
                        sg.InvalidateResidentWeightBuffer(p);
                }
            }
        }
        finally
        {
            _flushingStagedEndStep = false;
            staged.AbortStep();
        }
    }

    public virtual void Dispose() => AbortStep();

    public virtual void ApplyBatch(IReadOnlyList<Tensor<T>> parameters, IReadOnlyList<Tensor<T>> gradients)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (gradients is null) throw new ArgumentNullException(nameof(gradients));
        int count = parameters.Count;
        if (gradients.Count != count)
            throw new ArgumentException("Parameters and gradients must have identical counts.", nameof(gradients));
        if (count == 0) return;

        if (!_flushingStagedEndStep && _stagedBuffer is { IsStagedActive: true } staged)
        {
            staged.StageBatch(parameters, gradients);
            return;
        }

        // Each call takes one Step, learning rate and weight decay, so a batch whose parameters differ in them is split.
        _parameterSteps.ForEachUpdateNumber(parameters, gradients, (step, groupParameters, groupGradients) =>
        {
            Step = step;
            _groups.ForEachGroup(groupParameters, groupGradients, (sameRate, sameRateGradients) =>
            {
                if (TryApplyBatchOnGpu(sameRate, sameRateGradients)) return;
                for (int i = 0; i < sameRate.Count; i++) Apply(sameRate[i], sameRateGradients[i]);
            });
        });
    }

    /// <summary>
    /// Base-class hook for batched GPU multi-tensor execution across a streaming segment's parameters.
    /// Returns <c>true</c> when every parameter in the batch has been updated (including any per-parameter fallbacks),
    /// or <c>false</c> to run the base per-parameter <see cref="Apply"/> loop.
    /// </summary>
    protected virtual bool TryApplyBatchOnGpu(
        IReadOnlyList<Tensor<T>> parameters,
        IReadOnlyList<Tensor<T>> gradients) => false;

    public virtual void Apply(Tensor<T> param, Tensor<T> grad)
    {
        if (param is null) throw new ArgumentNullException(nameof(param));
        if (grad is null) throw new ArgumentNullException(nameof(grad));
        int length = param.Length;
        if (length == 0)
            throw new ArgumentException(
                $"{_optimizerName}.Apply: param is empty (length == 0); a zero-length parameter should never be registered as a training source.",
                nameof(param));
        if (grad.Length != length)
            throw new ArgumentException(
                $"{_optimizerName}.Apply: gradient length {grad.Length} does not match param length {length}.",
                nameof(grad));

        if (TryStageIfActive(param, grad)) return;

        if (!_moments.TryGetValue(param, out var moments) || moments[0].Length != length)
        {
            moments = new double[_momentCount][];
            for (int m = 0; m < _momentCount; m++) moments[m] = new double[length];
            _moments[param] = moments;
        }

        Span<double> cur = stackalloc double[_momentCount];
        Span<double> next = stackalloc double[_momentCount];

        if (!param.IsContiguous)
        {
            // A strided view: convert it whole, update, and write it back through CopyFromArray (which bumps Version).
            var allValues = ConversionsHelper.ToDoubles<T>(param.ToArray());
            var allGradients = ConversionsHelper.ToDoubles<T>(ContiguousValues(grad));
            UpdateRange(allValues, allGradients, moments, 0, cur, next);
            param.CopyFromArray(ConversionsHelper.FromDoubles<T>(allValues));
            return;
        }

        // Contiguous parameter: convert, update and write back one bounded chunk at a time straight from and into
        // its storage, so no full-parameter temporaries are allocated; Version is bumped once at the end.
        var gradientSource = ContiguousValues(grad);
        var target = param.AsWritableSpan();
        int chunk = Math.Min(ApplyChunkLength, length);
        var values = new double[chunk];
        var gradients = new double[chunk];
        for (int start = 0; start < length; start += chunk)
        {
            int count = Math.Min(chunk, length - start);
            var valueSlice = values.AsSpan(0, count);
            var gradientSlice = gradients.AsSpan(0, count);
            ConversionsHelper.ToDoubles<T>(target.Slice(start, count), valueSlice);
            ConversionsHelper.ToDoubles<T>(gradientSource.Slice(start, count), gradientSlice);
            UpdateRange(valueSlice, gradientSlice, moments, start, cur, next);
            ConversionsHelper.FromDoubles<T>(valueSlice, target.Slice(start, count));
        }

        param.IncrementVersion();
    }

    // Elements per conversion chunk in Apply (a bounded scratch size).
    private const int ApplyChunkLength = 4096;

    // Updates values[k] (element offset + k) in place in double, reading and writing that element's moments.
    private void UpdateRange(Span<double> values, ReadOnlySpan<double> gradients, double[][] moments, int offset,
        Span<double> cur, Span<double> next)
    {
        for (int k = 0; k < values.Length; k++)
        {
            int i = offset + k;
            for (int m = 0; m < _momentCount; m++) cur[m] = moments[m][i];
            double updated = UpdateElement(values[k], gradients[k], cur, next, i);
            for (int m = 0; m < _momentCount; m++) moments[m][i] = next[m];
            values[k] = updated;
        }
    }

    // A tensor's logical values: its own storage when contiguous (no copy), otherwise one materialized copy.
    private static ReadOnlySpan<T> ContiguousValues(Tensor<T> tensor)
        => tensor.TryGetContiguousSpan(out var span) ? span : tensor.ToArray();

    /// <summary>Per-element update rule. Reads the current moments, writes the next moments,
    /// and returns the new parameter value. Implementations MUST match the classic optimizer's
    /// formula exactly (no update clamping) to preserve bit-identicality.</summary>
    protected abstract double UpdateElement(
        double parameter, double gradient, ReadOnlySpan<double> moments, Span<double> nextMoments, int index);

    /// <summary>Decoupled (AdamW-style) weight decay; no-op when weightDecay == 0.</summary>
    protected double ApplyDecoupledWeightDecay(double parameter, double weightDecay)
        => weightDecay == 0.0 ? parameter : parameter - LearningRate * weightDecay * parameter;

    protected void SetHostMoments(Tensor<T> param, double[][] moments)
    {
        if (param is null) throw new ArgumentNullException(nameof(param));
        if (moments is null) throw new ArgumentNullException(nameof(moments));
        _moments[param] = moments;
    }

    protected bool TryTakeHostMoments(Tensor<T> param, out double[][]? moments)
    {
        if (_moments.TryGetValue(param, out moments))
        {
            _moments.Remove(param);
            return true;
        }
        return false;
    }
}

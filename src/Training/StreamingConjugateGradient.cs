using System;
using System.Collections.Generic;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Training;

/// <summary>
/// Memory-bounded streaming nonlinear Conjugate Gradient — a Hessian-free, second-order-like entry
/// in the streaming optimizer family.
/// </summary>
/// <remarks>
/// <para>
/// Like streaming L-BFGS, CG is a full-gradient method: the search direction depends on the WHOLE
/// gradient plus the previous direction, so it can't update per-parameter-as-gradient-arrives. It
/// buffers the per-parameter gradients into a flat vector during <see cref="Apply"/> and performs
/// the direction computation + parameter update once per step in <see cref="EndStep"/>.
/// </para>
/// <para>
/// Direction: Polak–Ribière+ with automatic restart — <c>d_k = -g_k + β_k · d_{k-1}</c>,
/// <c>β_k = max(0, g_k·(g_k - g_{k-1}) / (g_{k-1}·g_{k-1}))</c>. Clamping β at 0 restarts the search
/// along steepest descent whenever conjugacy degrades, which keeps the iteration stable without a
/// line search. The first step is plain steepest descent.
/// </para>
/// <para>
/// <b>The memory win:</b> CG's only persistent state is the previous gradient and previous
/// direction — O(n) each. Both are stored 8-bit block-quantized via <see cref="QuantizedVector"/>
/// (~4× smaller than fp32) and dequantized on demand into reused O(n) scratch, so the method's
/// transient footprint stays O(n).
/// </para>
/// </remarks>
internal sealed class StreamingConjugateGradient<T> : IStagedClippingStreamingOptimizer<T>, IStreamingOptimizerLearningRate, IDisposable
{
    private readonly INumericOperations<T> _ops = MathHelper.GetNumericOperations<T>();
    private readonly int _blockSize;
    private double _learningRate;
    private StreamingStagedGradientBuffer<T>? _stagedBuffer;
    private bool _flushingStagedEndStep;

    // Stable per-step layout of the parameter tensors + their slices in the flat gradient buffer.
    private readonly List<(Tensor<T> Param, int Offset, int Length)> _layout = new();
    private readonly StreamingFlatLayout<T> _flatLayout = new();
    private double[] _gradFlat = Array.Empty<double>();
    private int _writeOffset;

    // 8-bit block-quantized O(n) state (the memory win): previous gradient + previous direction.
    private QuantizedVector? _prevGrad;
    private QuantizedVector? _prevDir;

    // Reused O(n) scratch so dequantization stays O(n) transient.
    private double[] _dir = Array.Empty<double>();
    private double[] _tmpG = Array.Empty<double>();
    private double[] _tmpD = Array.Empty<double>();

    public StreamingConjugateGradient(double learningRate, int blockSize = 2048)
    {
        _learningRate = learningRate;
        _blockSize = Math.Max(1, blockSize);
    }

    public void SetLearningRate(double learningRate)
    {
        if (learningRate > 0 && !double.IsNaN(learningRate) && !double.IsInfinity(learningRate))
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

    public void RegisterStepParameterOrder(IReadOnlyList<Tensor<T>>? modelParameters)
        => _flatLayout.Register(modelParameters);

    public void BeginStep()
    {
        _layout.Clear();
        _writeOffset = 0;
        _stagedBuffer?.ResetStep();
    }

    public void AbortStep()
    {
        _flushingStagedEndStep = false;
        _layout.Clear();
        _writeOffset = 0;
        _stagedBuffer?.AbortStep();
    }

    public void Dispose() => AbortStep();

    public void ApplyBatch(IReadOnlyList<Tensor<T>> parameters, IReadOnlyList<Tensor<T>> gradients)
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

        for (int i = 0; i < count; i++)
            Apply(parameters[i], gradients[i]);
    }

    public void Apply(Tensor<T> param, Tensor<T> grad)
    {
        if (param is null) throw new ArgumentNullException(nameof(param));
        if (grad is null) throw new ArgumentNullException(nameof(grad));
        int len = param.Length;
        if (grad.Length != len)
            throw new ArgumentException($"StreamingConjugateGradient.Apply: gradient length {grad.Length} does not match param length {len}.", nameof(grad));
        if (len == 0) return;

        if (!_flushingStagedEndStep && _stagedBuffer is { IsStagedActive: true } staged)
        {
            staged.Stage(param, grad);
            return;
        }

        EnsureFlatCapacity(_writeOffset + len);
        _layout.Add((param, _writeOffset, len));
        ConversionsHelper.ToDoubles<T>(grad.ToArray(), _gradFlat.AsSpan(_writeOffset, len));
        _writeOffset += len;
    }

    public void EndStep()
    {
        if (_stagedBuffer is { IsStagedActive: true } staged)
        {
            _flushingStagedEndStep = true;
            try
            {
                if (staged.Count > 0)
                {
                    var (parameters, gradients, _, _) = staged.ClipInPlaceAndMaterialize();
                    ApplyBatch(parameters, gradients);
                }
            }
            catch
            {
                // A partial flush must not survive into a later EndStep as if it were a whole gradient.
                _writeOffset = 0;
                _layout.Clear();
                throw;
            }
            finally
            {
                _flushingStagedEndStep = false;
                staged.AbortStep();
            }
        }

        int n = _writeOffset;
        if (n == 0)
        {
            _layout.Clear();
            return;
        }

        try
        {
            EnsureScratch(n);

            // Pack the gradient in registered parameter order, and reuse history only for the identical layout.
            _flatLayout.Canonicalize(_layout, n, _gradFlat);
            if (!_flatLayout.HistoryMatches(_layout))
            {
                _prevGrad = null;
                _prevDir = null;
            }

            if (_prevGrad is null || _prevDir is null)
            {
                // First step: steepest descent.
                for (int i = 0; i < n; i++) _dir[i] = -_gradFlat[i];
            }
            else
            {
                _prevGrad.Dequantize(_tmpG, n); // g_{k-1}
                _prevDir.Dequantize(_tmpD, n);  // d_{k-1}
                double denom = Dot(_tmpG, _tmpG, n);
                double num = 0.0;
                for (int i = 0; i < n; i++) num += _gradFlat[i] * (_gradFlat[i] - _tmpG[i]);
                double beta = denom > 1e-30 ? num / denom : 0.0;
                if (beta < 0.0 || double.IsNaN(beta) || double.IsInfinity(beta)) beta = 0.0; // PR+ restart
                for (int i = 0; i < n; i++) _dir[i] = -_gradFlat[i] + beta * _tmpD[i];
            }

            // x <- x + lr * d, written back to the live tensors (guarded against non-finite steps).
            Scatter(_dir);

            if (AiDotNetEngine.Current is DirectGpuTensorEngine sg)
            {
                for (int i = 0; i < _layout.Count; i++)
                {
                    var p = _layout[i].Param;
                    if (!p.HasPendingGpuData && !sg.IsDeviceAuthoritative(p))
                        sg.InvalidateResidentWeightBuffer(p);
                }
            }

            // Roll history forward, 8-bit quantized.
            _prevGrad = QuantizedVector.Quantize(_gradFlat, n, _blockSize);
            _prevDir = QuantizedVector.Quantize(_dir, n, _blockSize);
            _flatLayout.CommitHistoryLayout(_layout);
        }
        finally
        {
            _writeOffset = 0;
            _layout.Clear();
        }
    }

    private void Scatter(double[] dir)
    {
        foreach (var (param, offset, length) in _layout)
        {
            // Each parameter is converted once, stepped in double and written back in one copy. Elements whose step
            // or result is not finite keep their exact original value.
            var original = param.ToArray();
            var values = ConversionsHelper.ToDoubles<T>(original);
            var kept = new bool[length];
            for (int i = 0; i < length; i++)
            {
                double step = _learningRate * dir[offset + i];
                double next = values[i] + step;
                if (double.IsNaN(step) || double.IsInfinity(step) || double.IsNaN(next) || double.IsInfinity(next))
                {
                    kept[i] = true;
                    continue;
                }

                values[i] = next;
            }

            var updated = ConversionsHelper.FromDoubles<T>(values);
            for (int i = 0; i < length; i++)
            {
                if (kept[i]) updated[i] = original[i];
            }

            param.CopyFromArray(updated);
        }
    }

    private static double Dot(double[] a, double[] b, int n)
    {
        double s = 0.0;
        for (int i = 0; i < n; i++) s += a[i] * b[i];
        return s;
    }

    private void EnsureFlatCapacity(int needed)
    {
        if (_gradFlat.Length < needed)
        {
            int cap = Math.Max(needed, _gradFlat.Length == 0 ? needed : _gradFlat.Length * 2);
            Array.Resize(ref _gradFlat, cap);
        }
    }

    private void EnsureScratch(int n)
    {
        if (_dir.Length < n)
        {
            _dir = new double[n];
            _tmpG = new double[n];
            _tmpD = new double[n];
        }
    }
}

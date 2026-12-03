using AiDotNet.Deployment.Optimization.Quantization.Strategies;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.Deployment.Optimization.Quantization.Training;

/// <summary>
/// Quantization-Aware Training (QAT) hook that applies fake quantization during training.
/// Simulates quantization effects in the forward pass while allowing gradients to flow through.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> QAT trains the model with quantization simulation so it learns
/// to be robust to low-precision inference. This hook inserts "fake quantization" operations
/// that quantize and immediately dequantize values, simulating the precision loss.</para>
///
/// <para><b>How It Works:</b></para>
/// <list type="number">
/// <item><description>Forward pass: Apply fake quantization (quantize then dequantize)</description></item>
/// <item><description>Backward pass: Use Straight-Through Estimator (STE) - pass gradients unchanged</description></item>
/// <item><description>The model learns to produce outputs that are robust to quantization</description></item>
/// </list>
///
/// <para><b>Key Components:</b></para>
/// <list type="bullet">
/// <item><description><b>Fake Quantization:</b> Quantize then immediately dequantize to simulate precision loss</description></item>
/// <item><description><b>Straight-Through Estimator:</b> Pass gradients through the non-differentiable round() operation</description></item>
/// <item><description><b>Learnable scale:</b> Optionally learn optimal quantization scales during training</description></item>
/// </list>
///
/// <para><b>Method-specific behaviour</b> (selected by <see cref="QuantizationConfiguration.QATMethod"/>):</para>
/// <list type="bullet">
/// <item><description><b>QuEST:</b> weights are rotated block-wise with an orthonormal Hadamard transform, clipped at
/// the Gaussian-MSE-optimal multiple of their RMS for the bit width, quantized, and rotated back.
/// <see cref="StraightThroughEstimator"/> then applies the trust estimator: in the rotated space, gradients of elements
/// whose quantization error exceeds <c>QATTrustClipFactor</c> half-steps are masked (Panferov et al., 2025,
/// arXiv:2502.05003).</description></item>
/// <item><description><b>PVTuning:</b> each layer keeps integer codes and a scale. Every
/// <c>PVTuningScaleStepInterval</c> calls the codes are re-assigned from the current weights (V-step) and the scale is
/// refit in closed form for those codes (P-step); in between, the frozen codes and scale are used while the continuous
/// weights keep training through the straight-through estimator (Malinovskii et al., NeurIPS 2024,
/// arXiv:2405.14852).</description></item>
/// </list>
/// <para><b>Reference:</b> Jacob et al., "Quantization and Training of Neural Networks for
/// Efficient Integer-Arithmetic-Only Inference" (2018)</para>
/// </remarks>
/// <typeparam name="T">The numeric type used in the model</typeparam>
public class QATTrainingHook<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly QuantizationConfiguration _config;
    private readonly Dictionary<string, QuantizationState> _layerStates = new();
    private readonly Dictionary<string, PvTuningLayerState> _pvTuningStates = new();
    private static readonly Dictionary<int, double> GaussianOptimalClipCache = new();
    private static readonly object GaussianOptimalClipLock = new();
    private int _currentEpoch;
    private bool _quantizationEnabled;

    /// <summary>
    /// Gets whether quantization is currently enabled.
    /// </summary>
    public bool IsQuantizationEnabled => _quantizationEnabled;

    /// <summary>
    /// Gets the current epoch number.
    /// </summary>
    public int CurrentEpoch => _currentEpoch;

    /// <summary>
    /// Initializes a new instance of the QATTrainingHook.
    /// </summary>
    /// <param name="config">Quantization configuration</param>
    public QATTrainingHook(QuantizationConfiguration config)
    {
        Guard.NotNull(config);
        _config = config;
        _quantizationEnabled = config.QATWarmupEpochs == 0;
    }

    /// <summary>
    /// Called at the start of each training epoch to manage warmup and quantization state.
    /// </summary>
    /// <param name="epoch">Current epoch number (0-indexed)</param>
    public void OnEpochStart(int epoch)
    {
        _currentEpoch = epoch;

        // Enable quantization after warmup epochs
        if (!_quantizationEnabled && epoch >= _config.QATWarmupEpochs)
        {
            _quantizationEnabled = true;
        }
    }

    /// <summary>
    /// Applies fake quantization to weights during the forward pass.
    /// </summary>
    /// <param name="weights">Original weights</param>
    /// <param name="layerName">Name of the layer for tracking state</param>
    /// <returns>Fake-quantized weights (quantized then dequantized)</returns>
    public Vector<T> ApplyFakeQuantization(Vector<T> weights, string layerName)
    {
        if (!_quantizationEnabled)
        {
            return weights; // During warmup, return original weights
        }

        if (_config.QATMethod == QATMethod.QuEST)
        {
            return QuestFakeQuantize(weights, layerName);
        }

        if (_config.QATMethod == QATMethod.PVTuning)
        {
            return PvTuningFakeQuantize(weights, layerName);
        }

        // Get or create state for this layer
        if (!_layerStates.TryGetValue(layerName, out var state))
        {
            state = InitializeLayerState(weights, layerName);
            _layerStates[layerName] = state;
        }

        return FakeQuantize(weights, state);
    }

    /// <summary>
    /// Applies fake quantization to activations during the forward pass.
    /// </summary>
    /// <param name="activations">Original activations</param>
    /// <param name="layerName">Name of the layer</param>
    /// <returns>Fake-quantized activations</returns>
    public Vector<T> ApplyFakeQuantizationToActivations(Vector<T> activations, string layerName)
    {
        if (!_quantizationEnabled || !_config.QuantizeActivations)
        {
            return activations;
        }

        string activationKey = $"{layerName}_activation";
        if (!_layerStates.TryGetValue(activationKey, out var state))
        {
            // Use ActivationBitWidth for activations, not EffectiveBitWidth
            state = InitializeLayerState(activations, activationKey, _config.ActivationBitWidth);
            _layerStates[activationKey] = state;
        }

        // Update activation statistics (running min/max for calibration)
        UpdateActivationStatistics(activations, state);

        return FakeQuantize(activations, state);
    }

    /// <summary>
    /// Applies the Straight-Through Estimator for gradient computation.
    /// The gradient passes through the quantization operation unchanged.
    /// </summary>
    /// <param name="gradOutput">Gradient from the next layer</param>
    /// <param name="quantizedWeights">The fake-quantized weights from forward pass</param>
    /// <param name="originalWeights">Original weights before quantization</param>
    /// <returns>Gradient to pass to previous layer</returns>
    public Vector<T> StraightThroughEstimator(Vector<T> gradOutput, Vector<T> quantizedWeights, Vector<T> originalWeights)
    {
        if (_config.QATMethod == QATMethod.QuEST && _quantizationEnabled
            && gradOutput.Length == originalWeights.Length && quantizedWeights.Length == originalWeights.Length)
        {
            return QuestTrustGradient(gradOutput, originalWeights);
        }

        // STE: Pass gradient through unchanged
        // This is the key insight - the rounding operation is non-differentiable,
        // but we pretend it's the identity function for gradients
        return gradOutput;
    }

    /// <summary>
    /// Updates quantization scales based on observed statistics (for learnable scales).
    /// </summary>
    /// <param name="layerName">Layer name</param>
    /// <param name="learningRate">Learning rate for scale updates</param>
    public void UpdateScales(string layerName, double learningRate = 0.001)
    {
        if (!_layerStates.TryGetValue(layerName, out var state))
        {
            return;
        }

        // LSQ-style scale update: scale gradient = sum(grad * round_error * sign)
        // For simplicity, we use exponential moving average of observed ranges
        double observedRange = state.MaxValue - state.MinValue;
        double targetRange = state.QuantMax - state.QuantMin;

        if (observedRange > 0 && targetRange > 0)
        {
            double optimalScale = observedRange / targetRange;
            state.Scale = state.Scale * (1 - learningRate) + optimalScale * learningRate;
            state.Scale = Math.Max(state.Scale, _config.MinScaleFactor);
        }
    }

    /// <summary>
    /// Gets the current quantization state for a layer.
    /// </summary>
    public QuantizationState? GetLayerState(string layerName)
    {
        return _layerStates.TryGetValue(layerName, out var state) ? state : null;
    }

    /// <summary>
    /// Resets the quantization state for all layers.
    /// </summary>
    public void Reset()
    {
        _layerStates.Clear();
        _pvTuningStates.Clear();
        _currentEpoch = 0;
        _quantizationEnabled = _config.QATWarmupEpochs == 0;
    }

    /// <summary>
    /// Initializes quantization state for a layer.
    /// </summary>
    /// <param name="weights">Weight or activation values to analyze</param>
    /// <param name="layerName">Layer name for identification</param>
    /// <param name="bitWidthOverride">Optional bit width override (for activations using ActivationBitWidth)</param>
    private QuantizationState InitializeLayerState(Vector<T> weights, string layerName, int? bitWidthOverride = null)
    {
        int bitWidth = bitWidthOverride ?? _config.EffectiveBitWidth;

        // Compute initial scale from weights
        double minVal = double.MaxValue;
        double maxVal = double.MinValue;

        for (int i = 0; i < weights.Length; i++)
        {
            double val = Convert.ToDouble(weights[i]);
            minVal = Math.Min(minVal, val);
            maxVal = Math.Max(maxVal, val);
        }

        double scale;
        int zeroPoint;
        double qMin, qMax;

        if (_config.UseSymmetricQuantization)
        {
            double absMax = Math.Max(Math.Abs(minVal), Math.Abs(maxVal));
            qMin = -(1 << (bitWidth - 1));
            qMax = (1 << (bitWidth - 1)) - 1;
            scale = absMax / qMax;
            zeroPoint = 0;
        }
        else
        {
            qMin = 0;
            qMax = (1 << bitWidth) - 1;
            scale = (maxVal - minVal) / qMax;
            scale = Math.Max(scale, _config.MinScaleFactor);
            zeroPoint = (int)Math.Round(-minVal / scale);
        }

        if (_config.UseSymmetricQuantization)
        {
            scale = Math.Max(scale, _config.MinScaleFactor);
        }

        return new QuantizationState
        {
            LayerName = layerName,
            Scale = scale,
            ZeroPoint = zeroPoint,
            BitWidth = bitWidth,
            MinValue = minVal,
            MaxValue = maxVal,
            QuantMin = qMin,
            QuantMax = qMax,
            IsSymmetric = _config.UseSymmetricQuantization,
            SamplesObserved = 1
        };
    }

    /// <summary>
    /// Updates activation statistics using exponential moving average.
    /// </summary>
    private void UpdateActivationStatistics(Vector<T> activations, QuantizationState state)
    {
        double minVal = double.MaxValue;
        double maxVal = double.MinValue;

        for (int i = 0; i < activations.Length; i++)
        {
            double val = Convert.ToDouble(activations[i]);
            minVal = Math.Min(minVal, val);
            maxVal = Math.Max(maxVal, val);
        }

        // Exponential moving average for stability
        double momentum = 0.1;
        state.MinValue = state.MinValue * (1 - momentum) + minVal * momentum;
        state.MaxValue = state.MaxValue * (1 - momentum) + maxVal * momentum;
        state.SamplesObserved++;

        // Update scale based on observed range
        double range = state.MaxValue - state.MinValue;
        double quantRange = state.QuantMax - state.QuantMin;

        if (range > 0 && quantRange > 0)
        {
            state.Scale = range / quantRange;
            state.Scale = Math.Max(state.Scale, _config.MinScaleFactor);

            if (!state.IsSymmetric)
            {
                state.ZeroPoint = (int)Math.Round(-state.MinValue / state.Scale);
            }
        }
    }

    /// <summary>
    /// Hadamard block size used by QuEST for a vector of the given length.
    /// </summary>
    private int QuestBlockSize(int length)
    {
        int group = TransformQuantizationHelper.NextPowerOfTwo(Math.Max(2, _config.GroupSize));
        // Cap before rounding: rounding a length above 2^30 up to a power of two overflows int.
        return Math.Max(2, length >= group ? group : Math.Min(group, TransformQuantizationHelper.NextPowerOfTwo(Math.Max(2, length))));
    }

    /// <summary>
    /// Rotates a vector (zero-padded to a multiple of <paramref name="blockSize"/>) with the orthonormal block Hadamard
    /// transform.
    /// </summary>
    private static double[] RotateBlocks(Vector<T> values, int blockSize)
    {
        var padded = TransformQuantizationHelper.ToPaddedRows(values, blockSize, out _);
        TransformQuantizationHelper.OrthonormalHadamardBlocks(padded, blockSize);
        return padded;
    }

    /// <summary>
    /// QuEST quantization step for a rotated vector: Delta = alpha*(b) * RMS / qMax, where alpha*(b) is the
    /// Gaussian-MSE-optimal clip multiplier for b bits. The rotation is orthonormal, so the RMS equals the RMS of the
    /// original values.
    /// </summary>
    private double QuestStep(double[] rotated, int originalLength, out double qMax)
    {
        int bits = Math.Max(2, _config.EffectiveBitWidth);
        qMax = TransformQuantizationHelper.SymmetricQMax(bits);
        double sumSq = 0;
        for (int i = 0; i < rotated.Length; i++) sumSq += rotated[i] * rotated[i];
        double rms = Math.Sqrt(sumSq / Math.Max(1, originalLength));
        double step = GaussianOptimalClip(bits) * rms / qMax;
        return Math.Max(step, _config.MinScaleFactor);
    }

    /// <summary>QuEST forward: Hadamard rotate, Gaussian-optimal clip + round, rotate back.</summary>
    private Vector<T> QuestFakeQuantize(Vector<T> weights, string layerName)
    {
        int n = weights.Length;
        int block = QuestBlockSize(n);
        var rotated = RotateBlocks(weights, block);
        double step = QuestStep(rotated, n, out double qMax);

        for (int i = 0; i < rotated.Length; i++)
        {
            double q = MathHelper.Clamp(Math.Round(rotated[i] / step), -qMax, qMax);
            rotated[i] = q * step;
        }

        TransformQuantizationHelper.OrthonormalHadamardBlocks(rotated, block);

        _layerStates[layerName] = new QuantizationState
        {
            LayerName = layerName,
            Scale = step,
            ZeroPoint = 0,
            BitWidth = Math.Max(2, _config.EffectiveBitWidth),
            MinValue = -qMax * step,
            MaxValue = qMax * step,
            QuantMin = -qMax,
            QuantMax = qMax,
            IsSymmetric = true,
            SamplesObserved = 1
        };

        return TransformQuantizationHelper.FromPadded<T>(rotated, n);
    }

    /// <summary>
    /// QuEST trust gradient estimator: in the Hadamard-rotated space, keep the gradient of an element only when its
    /// quantization error is at most <c>QATTrustClipFactor</c> * Delta / 2, then rotate the masked gradient back.
    /// </summary>
    private Vector<T> QuestTrustGradient(Vector<T> gradOutput, Vector<T> originalWeights)
    {
        int n = originalWeights.Length;
        int block = QuestBlockSize(n);
        var rotatedOriginal = RotateBlocks(originalWeights, block);
        var rotatedGrad = RotateBlocks(gradOutput, block);
        double step = QuestStep(rotatedOriginal, n, out double qMax);
        double bound = _config.QATTrustClipFactor * step / 2.0;
        double tolerance = 1e-9 * Math.Max(bound, step);

        for (int i = 0; i < rotatedGrad.Length; i++)
        {
            // Recompute the forward codes from the padded rotated coefficients (as QuestFakeQuantize does): rotating
            // the truncated fake-quantized output would not reproduce them when n is not a multiple of the block.
            double forwardCode = MathHelper.Clamp(Math.Round(rotatedOriginal[i] / step), -qMax, qMax) * step;
            if (Math.Abs(forwardCode - rotatedOriginal[i]) > bound + tolerance)
            {
                rotatedGrad[i] = 0;
            }
        }

        TransformQuantizationHelper.OrthonormalHadamardBlocks(rotatedGrad, block);
        return TransformQuantizationHelper.FromPadded<T>(rotatedGrad, n);
    }

    /// <summary>
    /// Clip multiplier alpha (in units of the standard deviation) minimizing E[(X - Q(X))^2] for X ~ N(0, 1) under a
    /// symmetric uniform quantizer with levels -qMax..qMax and step alpha / qMax. Found by golden-section search on a
    /// numerically integrated MSE and cached per bit width.
    /// </summary>
    internal static double GaussianOptimalClip(int bits)
    {
        bits = Math.Max(2, Math.Min(bits, 16));
        lock (GaussianOptimalClipLock)
        {
            if (GaussianOptimalClipCache.TryGetValue(bits, out var cached))
            {
                return cached;
            }
        }

        double qMax = TransformQuantizationHelper.SymmetricQMax(bits);
        double lo = 0.25, hi = 12.0;
        double phi = (Math.Sqrt(5.0) - 1.0) / 2.0;
        double c = hi - phi * (hi - lo), d = lo + phi * (hi - lo);
        double fc = GaussianQuantizationMse(c, qMax), fd = GaussianQuantizationMse(d, qMax);
        for (int iter = 0; iter < 60; iter++)
        {
            if (fc < fd)
            {
                hi = d; d = c; fd = fc;
                c = hi - phi * (hi - lo);
                fc = GaussianQuantizationMse(c, qMax);
            }
            else
            {
                lo = c; c = d; fc = fd;
                d = lo + phi * (hi - lo);
                fd = GaussianQuantizationMse(d, qMax);
            }
        }

        double alpha = (lo + hi) / 2.0;
        lock (GaussianOptimalClipLock)
        {
            GaussianOptimalClipCache[bits] = alpha;
        }
        return alpha;
    }

    /// <summary>Numerically integrated E[(X - Q(X))^2] for X ~ N(0, 1), clip alpha, levels -qMax..qMax.</summary>
    internal static double GaussianQuantizationMse(double alpha, double qMax)
    {
        const int points = 40001;
        const double range = 10.0;
        double step = alpha / qMax;
        double dx = 2 * range / (points - 1);
        double total = 0;
        for (int i = 0; i < points; i++)
        {
            double x = -range + i * dx;
            double q = Math.Max(-qMax, Math.Min(qMax, Math.Round(x / step))) * step;
            double weight = (i == 0 || i == points - 1) ? 0.5 : 1.0;
            total += weight * Math.Exp(-0.5 * x * x) * (x - q) * (x - q);
        }
        return total * dx / Math.Sqrt(2 * Math.PI);
    }

    /// <summary>
    /// PV-Tuning forward: every <c>PVTuningScaleStepInterval</c> calls run a V-step (re-assign integer codes from the
    /// current weights) followed by a P-step (closed-form least-squares scale for those codes); in between, the frozen
    /// codes and scale are returned.
    /// </summary>
    private Vector<T> PvTuningFakeQuantize(Vector<T> weights, string layerName)
    {
        int n = weights.Length;
        int bits = Math.Max(2, _config.EffectiveBitWidth);
        double qMax = TransformQuantizationHelper.SymmetricQMax(bits);
        int interval = Math.Max(1, _config.PVTuningScaleStepInterval);
        var w = TransformQuantizationHelper.ToDoubles(weights);

        if (!_pvTuningStates.TryGetValue(layerName, out var pv) || pv.Codes.Length != n)
        {
            double maxAbs = 0;
            for (int i = 0; i < n; i++) maxAbs = Math.Max(maxAbs, Math.Abs(w[i]));
            pv = new PvTuningLayerState(n, Math.Max(maxAbs / qMax, _config.MinScaleFactor));
            _pvTuningStates[layerName] = pv;
        }

        if (pv.Step % interval == 0)
        {
            // V-step: discrete codes for the current continuous weights and scale.
            for (int i = 0; i < n; i++)
            {
                pv.Codes[i] = (int)MathHelper.Clamp(Math.Round(w[i] / pv.Scale), -qMax, qMax);
            }

            // P-step: least-squares scale for fixed codes, s = <w, q> / <q, q>.
            double wq = 0, qq = 0;
            for (int i = 0; i < n; i++)
            {
                wq += w[i] * pv.Codes[i];
                qq += (double)pv.Codes[i] * pv.Codes[i];
            }
            if (qq > 0 && wq > 0)
            {
                pv.Scale = Math.Max(wq / qq, _config.MinScaleFactor);
            }
            pv.Updates++;
        }

        pv.Step++;

        _layerStates[layerName] = new QuantizationState
        {
            LayerName = layerName,
            Scale = pv.Scale,
            ZeroPoint = 0,
            BitWidth = bits,
            MinValue = -qMax * pv.Scale,
            MaxValue = qMax * pv.Scale,
            QuantMin = -qMax,
            QuantMax = qMax,
            IsSymmetric = true,
            SamplesObserved = pv.Updates
        };

        var result = new double[n];
        for (int i = 0; i < n; i++)
        {
            result[i] = pv.Codes[i] * pv.Scale;
        }
        return TransformQuantizationHelper.FromPadded<T>(result, n);
    }

    /// <summary>Per-layer PV-Tuning state: frozen integer codes, scale and step counters.</summary>
    private sealed class PvTuningLayerState
    {
        internal PvTuningLayerState(int length, double scale)
        {
            Codes = new int[length];
            Scale = scale;
        }

        internal int[] Codes { get; }

        internal double Scale { get; set; }

        internal long Step { get; set; }

        internal long Updates { get; set; }
    }

    /// <summary>
    /// Applies fake quantization to a vector.
    /// </summary>
    private Vector<T> FakeQuantize(Vector<T> input, QuantizationState state)
    {
        int n = input.Length;
        var result = new T[n];

        double scale = state.Scale;
        int zeroPoint = state.ZeroPoint;
        double qMin = state.QuantMin;
        double qMax = state.QuantMax;

        for (int i = 0; i < n; i++)
        {
            double val = Convert.ToDouble(input[i]);

            // Quantize: q = clamp(round(x / scale) + zero_point, qMin, qMax)
            double quantized = Math.Round(val / scale) + zeroPoint;
            quantized = MathHelper.Clamp(quantized, qMin, qMax);

            // Dequantize: x' = (q - zero_point) * scale
            double dequantized = (quantized - zeroPoint) * scale;

            result[i] = NumOps.FromDouble(dequantized);
        }

        return new Vector<T>(result);
    }
}

/// <summary>
/// Stores quantization state for a layer during QAT.
/// </summary>
public class QuantizationState
{
    /// <summary>
    /// Name of the layer.
    /// </summary>
    public string LayerName { get; set; } = string.Empty;

    /// <summary>
    /// Quantization scale factor.
    /// </summary>
    public double Scale { get; set; } = 1.0;

    /// <summary>
    /// Zero point for asymmetric quantization.
    /// </summary>
    public int ZeroPoint { get; set; }

    /// <summary>
    /// Bit width for quantization.
    /// </summary>
    public int BitWidth { get; set; } = 8;

    /// <summary>
    /// Observed minimum value.
    /// </summary>
    public double MinValue { get; set; }

    /// <summary>
    /// Observed maximum value.
    /// </summary>
    public double MaxValue { get; set; }

    /// <summary>
    /// Minimum quantized value (e.g., -128 for INT8 symmetric).
    /// </summary>
    public double QuantMin { get; set; }

    /// <summary>
    /// Maximum quantized value (e.g., 127 for INT8 symmetric).
    /// </summary>
    public double QuantMax { get; set; }

    /// <summary>
    /// Whether using symmetric quantization.
    /// </summary>
    public bool IsSymmetric { get; set; }

    /// <summary>
    /// Number of samples observed for statistics.
    /// </summary>
    public long SamplesObserved { get; set; }
}

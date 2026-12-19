using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Deployment.Optimization.Quantization.Strategies;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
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
    private readonly QuantizationConfiguration _config;
    private readonly Dictionary<string, QuantizationState> _layerStates = new();
    private readonly Dictionary<string, PvTuningLayerState> _pvTuningStates = new();
    private readonly Dictionary<string, TwoStageSteLayerState> _twoStageStates = new();

    // Widths set for a layer by the caller (the builder conditions each layer at its allocated width), consulted
    // before the configuration's name-based CustomLayerParams.
    private readonly Dictionary<string, int> _layerBitWidths = new();

    // The layer of the most recent weight forward pass, so the backward pass, which is not told the layer, uses that
    // layer's width and cached scale rather than recomputing them from the global width.
    private string? _lastWeightLayer;
    private static readonly Dictionary<int, double> GaussianOptimalClipCache = new();
    private static readonly object GaussianOptimalClipLock = new();
    private int _currentEpoch;
    private bool _quantizationEnabled;
    private int _currentStage = 1;
    private double _annealingAlpha = 1.0;

    /// <summary>
    /// Gets whether quantization is currently enabled.
    /// </summary>
    public bool IsQuantizationEnabled => _quantizationEnabled;

    /// <summary>
    /// Gets the current epoch number.
    /// </summary>
    public int CurrentEpoch => _currentEpoch;

    /// <summary>
    /// Gets the current soft-to-hard QAT annealing hardness factor in <c>[0, 1]</c>, where <c>0</c> is full
    /// precision and <c>1</c> is hard fake quantization.
    /// </summary>
    internal double AnnealingAlpha => _annealingAlpha;

    /// <summary>
    /// Sets the soft-to-hard QAT annealing hardness factor <c>alpha in [0, 1]</c>.
    /// </summary>
    /// <param name="alpha">Hardness factor: <c>0</c> for full precision, <c>1</c> for hard fake quantization.</param>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when <paramref name="alpha"/> is outside <c>[0, 1]</c> or non-finite.</exception>
    internal void SetAnnealingAlpha(double alpha)
    {
        if (double.IsNaN(alpha) || double.IsInfinity(alpha) || alpha < 0.0 || alpha > 1.0)
        {
            throw new ArgumentOutOfRangeException(nameof(alpha), alpha, "Annealing alpha must be finite and within [0, 1].");
        }
        _annealingAlpha = alpha;
    }

    /// <summary>
    /// Advances the soft-to-hard QAT annealing hardness <c>alpha: 0 -&gt; 1</c> according to step progress.
    /// </summary>
    /// <param name="currentStep">Current optimization step (0-indexed).</param>
    /// <param name="totalSteps">Total annealing steps.</param>
    /// <param name="useCosineSchedule">Use cosine schedule when <c>true</c>, or linear schedule when <c>false</c>.</param>
    /// <returns>The updated annealing hardness <c>alpha</c>.</returns>
    internal double UpdateAnnealingProgress(int currentStep, int totalSteps, bool useCosineSchedule = true)
    {
        _annealingAlpha = QatCodeEntropyRegularizer.ComputeAnnealingAlpha(currentStep, totalSteps, useCosineSchedule);
        return _annealingAlpha;
    }

    /// <summary>
    /// Gets the active stage when <see cref="QuantizationConfiguration.EnableTwoStageScaleInvariantSte"/> is enabled:
    /// <c>1</c> for scale-invariant multiplicative scale adaptation with frozen codes, or
    /// <c>2</c> for zero-state trust-region STE discrete-code co-adaptation.
    /// </summary>
    internal int CurrentStage => _currentStage;

    /// <summary>
    /// Sets the active stage (1 or 2) for 2-stage scale-invariant multiplicative QAT + trust-region STE.
    /// </summary>
    /// <param name="stage">Stage 1 (multiplicative scales) or Stage 2 (trust-region STE).</param>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when <paramref name="stage"/> is not 1 or 2.</exception>
    internal void SetStage(int stage)
    {
        if (stage != 1 && stage != 2)
        {
            throw new ArgumentOutOfRangeException(nameof(stage), stage, "Stage must be 1 (multiplicative scales) or 2 (trust-region STE).");
        }
        _currentStage = stage;
    }

    /// <summary>
    /// Sets the bit width this hook quantizes <paramref name="layerName"/> at, ahead of the configuration's
    /// name-based <see cref="QuantizationConfiguration.CustomLayerParams"/>.
    /// </summary>
    internal void SetLayerBitWidth(string layerName, int bitWidth)
    {
        Guard.NotNull(layerName);
        if (bitWidth < 2 || bitWidth > 16)
        {
            throw new ArgumentOutOfRangeException(nameof(bitWidth), bitWidth, "A quantized layer takes 2 to 16 bits.");
        }

        _layerBitWidths[layerName] = bitWidth;
    }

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

        _lastWeightLayer = layerName;
        if (_config.EnableTwoStageScaleInvariantSte)
        {
            return TwoStageSteFakeQuantize(weights, layerName);
        }

        if (_config.QATMethod == QATMethod.QuEST)
        {
            return QuestFakeQuantize(weights, layerName);
        }

        if (_config.QATMethod == QATMethod.PVTuning)
        {
            return PvTuningFakeQuantize(weights, layerName);
        }

        return FakeQuantize(weights, GetOrCreateWeightState(weights, layerName));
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
        => StraightThroughEstimator(gradOutput, quantizedWeights, originalWeights, _lastWeightLayer);

    /// <summary>
    /// The straight-through gradient for <paramref name="layerName"/>'s weights: its width and, in Stage 2, the scale
    /// its forward pass used.
    /// </summary>
    /// <param name="gradOutput">Gradient with respect to the fake-quantized weights.</param>
    /// <param name="quantizedWeights">The fake-quantized weights of the forward pass.</param>
    /// <param name="originalWeights">The full-precision shadow weights.</param>
    /// <param name="layerName">The layer whose state the forward pass used.</param>
    /// <param name="clampAware">
    /// When <c>true</c>, gradients of weights outside the representable range are attenuated by <c>(1 - alpha)</c>.
    /// Only a step that also adapts the range or projects the shadow weights back into it may ask for this
    /// (<see cref="ApplyClampAwareLsqSteStep"/>): otherwise a weight that drifts past the range receives no gradient
    /// and can never return.
    /// </param>
    internal Vector<T> StraightThroughEstimator(
        Vector<T> gradOutput, Vector<T> quantizedWeights, Vector<T> originalWeights, string? layerName,
        bool clampAware = false)
    {
        if (_config.EnableTwoStageScaleInvariantSte && _quantizationEnabled
            && gradOutput.Length == originalWeights.Length)
        {
            if (_currentStage == 1)
            {
                return TransformQuantizationHelper.FromPadded<T>(new double[gradOutput.Length], gradOutput.Length);
            }

            // Stage 2: trust-region bounded STE gradient, the bound a fraction of the scale the forward pass used
            // (its width, its learned scale changes and its asymmetric range included).
            var grad = TransformQuantizationHelper.ToDoubles(gradOutput);
            int n = grad.Length;
            double scale;
            if (layerName is not null && _twoStageStates.TryGetValue(layerName, out var forward) && forward.Codes.Length == n)
            {
                scale = forward.Scale;
            }
            else
            {
                var orig = TransformQuantizationHelper.ToDoubles(originalWeights);
                double maxAbs = 0.0;
                for (int i = 0; i < n; i++) maxAbs = Math.Max(maxAbs, Math.Abs(orig[i]));
                scale = maxAbs / TransformQuantizationHelper.SymmetricQMax(ResolveLayerBitWidth(layerName));
            }

            double bound = _config.SteTrustRegionRadius * Math.Max(scale, _config.MinScaleFactor);
            var clipped = new double[n];
            for (int i = 0; i < n; i++)
            {
                clipped[i] = MathHelper.Clamp(grad[i], -bound, bound);
            }
            return TransformQuantizationHelper.FromPadded<T>(clipped, n);
        }

        if (_config.QATMethod == QATMethod.QuEST && _quantizationEnabled
            && gradOutput.Length == originalWeights.Length && quantizedWeights.Length == originalWeights.Length)
        {
            return QuestTrustGradient(gradOutput, originalWeights, ResolveLayerBitWidth(layerName));
        }

        // Clamp-aware LSQ+ STE: pass gradients unchanged inside the representable quantization interval
        // [wMin, wMax] and attenuate clamped out-of-range elements by (1 - alpha) (zero when alpha == 1).
        if (clampAware && _quantizationEnabled && _annealingAlpha > 0.0
            && gradOutput.Length == originalWeights.Length
            && layerName is not null
            && _layerStates.TryGetValue(layerName, out var state)
            && state.Scale > 0.0)
        {
            double wMin = (state.QuantMin - state.ZeroPoint) * state.Scale;
            double wMax = (state.QuantMax - state.ZeroPoint) * state.Scale;
            double tol = 1e-12 * Math.Max(state.Scale, 1.0);
            int n = gradOutput.Length;
            var orig = TransformQuantizationHelper.ToDoubles(originalWeights);
            bool anyClamped = false;

            for (int i = 0; i < n; i++)
            {
                if (orig[i] < wMin - tol || orig[i] > wMax + tol)
                {
                    anyClamped = true;
                    break;
                }
            }

            if (!anyClamped)
            {
                return gradOutput;
            }

            var grad = TransformQuantizationHelper.ToDoubles(gradOutput);
            double clampedFactor = 1.0 - _annealingAlpha;
            var masked = new double[n];
            for (int i = 0; i < n; i++)
            {
                masked[i] = (orig[i] < wMin - tol || orig[i] > wMax + tol)
                    ? grad[i] * clampedFactor
                    : grad[i];
            }

            return TransformQuantizationHelper.FromPadded<T>(masked, n);
        }

        // Standard STE: the gradient passes through unchanged (also when quantization is disabled, alpha == 0, or no
        // layer state is tracked yet).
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
    /// Updates the Stage 1 scale-invariant log-scale multiplier (<c>scale = initScale * exp(logMult)</c>) for a layer
    /// while keeping discrete codes frozen.
    /// </summary>
    /// <param name="layerName">Layer name.</param>
    /// <param name="gradOutput">Gradient of the loss with respect to dequantized weights.</param>
    /// <param name="learningRate">Learning rate for the log-scale multiplier.</param>
    internal void UpdateScaleMultiplier(string layerName, Vector<T> gradOutput, double learningRate = 0.01)
    {
        Guard.NotNull(gradOutput);
        if (!_twoStageStates.TryGetValue(layerName, out var state) || state.Codes.Length == 0)
        {
            return;
        }

        var grad = TransformQuantizationHelper.ToDoubles(gradOutput);
        int n = Math.Min(grad.Length, state.Codes.Length);
        if (n == 0)
        {
            return;
        }

        double gradLogMult = 0.0;
        for (int i = 0; i < n; i++)
        {
            double deq = (state.Codes[i] - state.ZeroPoint) * state.Scale;
            gradLogMult += grad[i] * deq;
        }

        gradLogMult = MathHelper.Clamp(gradLogMult / n, -1.0, 1.0);
        state.LogScaleMultiplier = MathHelper.Clamp(state.LogScaleMultiplier - learningRate * gradLogMult, -4.0, 4.0);
        state.Scale = MathHelper.Clamp(
            state.InitialScale * Math.Exp(state.LogScaleMultiplier),
            _config.MinScaleFactor,
            _config.MaxScaleFactor);

        if (_layerStates.TryGetValue(layerName, out var layerState))
        {
            layerState.Scale = state.Scale;
            layerState.LogScaleMultiplier = state.LogScaleMultiplier;
        }
    }

    /// <summary>
    /// Applies a Stage 2 zero-state trust-region STE update directly to latent weights without extra optimizer state.
    /// </summary>
    /// <param name="latentWeights">Current latent weights.</param>
    /// <param name="gradOutput">Gradient with respect to dequantized weights.</param>
    /// <param name="layerName">Layer name.</param>
    /// <param name="learningRate">Step size.</param>
    /// <returns>Updated latent weights bounded by the local trust region.</returns>
    internal Vector<T> ApplyTrustRegionSteStep(
        Vector<T> latentWeights,
        Vector<T> gradOutput,
        string layerName,
        double learningRate = 0.01)
    {
        Guard.NotNull(latentWeights);
        Guard.NotNull(gradOutput);

        int n = latentWeights.Length;
        if (n == 0)
        {
            return latentWeights;
        }

        if (AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return ApplyTrustRegionSteStepDirectCpu(latentWeights, gradOutput, layerName, learningRate);
        }

        var w = TransformQuantizationHelper.ToDoubles(latentWeights);
        var grad = TransformQuantizationHelper.ToDoubles(gradOutput);
        double scale;
        if (_twoStageStates.TryGetValue(layerName, out var state))
        {
            scale = state.Scale;
        }
        else
        {
            double maxAbs = 0.0;
            for (int i = 0; i < n; i++) maxAbs = Math.Max(maxAbs, Math.Abs(w[i]));
            scale = maxAbs / TransformQuantizationHelper.SymmetricQMax(ResolveLayerBitWidth(layerName));
        }

        // The bound stays proportional to the scale: the scale is floored first, then scaled by the radius.
        double trustBound = _config.SteTrustRegionRadius * Math.Max(scale, _config.MinScaleFactor);
        var updated = new double[n];
        for (int i = 0; i < n; i++)
        {
            double g = i < grad.Length ? grad[i] : 0.0;
            double delta = MathHelper.Clamp(-learningRate * g, -trustBound, trustBound);
            updated[i] = w[i] + delta;
        }

        return TransformQuantizationHelper.FromPadded<T>(updated, n);
    }

    /// <summary>
    /// Updates quantization scale (and asymmetric offset) using the exact clamp-aware LSQ+ analytical gradient
    /// with Esser et al. gradient scaling <c>1 / sqrt(N * qMax)</c> and soft-to-hard annealing factor <c>alpha</c>.
    /// </summary>
    /// <param name="gradOutput">Gradient of the loss with respect to the fake-quantized weights.</param>
    /// <param name="originalWeights">Full-precision shadow weights before quantization.</param>
    /// <param name="layerName">Layer name.</param>
    /// <param name="learningRate">Learning rate for scale (and offset) updates.</param>
    internal void UpdateScalesLsqPlus(
        Vector<T> gradOutput,
        Vector<T> originalWeights,
        string layerName,
        double learningRate = 0.01)
    {
        Guard.NotNull(gradOutput);
        Guard.NotNull(originalWeights);

        if (!_layerStates.TryGetValue(layerName, out var state))
        {
            return;
        }

        int n = Math.Min(gradOutput.Length, originalWeights.Length);
        if (n == 0 || state.Scale <= 0.0 || _annealingAlpha <= 0.0)
        {
            return;
        }

        double scale = state.Scale;
        int zp = state.ZeroPoint;
        double qMin = state.QuantMin;
        double qMax = state.QuantMax;
        double qScaleDenom = Math.Max(1.0, Math.Max(Math.Abs(qMin), Math.Abs(qMax)));
        double gradScale = 1.0 / Math.Sqrt(n * qScaleDenom);

        var orig = TransformQuantizationHelper.ToDoubles(originalWeights);
        var grad = TransformQuantizationHelper.ToDoubles(gradOutput);
        double gradS = 0.0;
        double gradOffset = 0.0;

        for (int i = 0; i < n; i++)
        {
            double w = orig[i];
            double g = grad[i];
            double u = w / scale + zp;

            double dwHatDs;
            if (u < qMin)
            {
                dwHatDs = qMin - zp;
                if (!state.IsSymmetric)
                {
                    gradOffset += g;
                }
            }
            else if (u > qMax)
            {
                dwHatDs = qMax - zp;
                if (!state.IsSymmetric)
                {
                    gradOffset += g;
                }
            }
            else
            {
                dwHatDs = Math.Round(u) - u;
            }

            gradS += g * dwHatDs;
        }

        double stepScale = _annealingAlpha * gradScale;
        double newScale = MathHelper.Clamp(
            scale - learningRate * stepScale * gradS,
            _config.MinScaleFactor,
            _config.MaxScaleFactor);
        state.Scale = newScale;

        if (!state.IsSymmetric)
        {
            // The continuous offset follows the convention zeroPoint = round(-offset / scale) that the forward pass
            // uses. A state whose offset does not reproduce its zero point (first use, or a zero point set elsewhere)
            // starts the offset from that zero point rather than from 0.
            if ((int)MathHelper.Clamp(Math.Round(-state.Offset / scale), qMin, qMax) != zp)
            {
                state.Offset = -zp * scale;
            }

            double newOffset = state.Offset - learningRate * stepScale * gradOffset;
            double maxOffset = (qMax - qMin) * newScale;
            state.Offset = MathHelper.Clamp(newOffset, -maxOffset, maxOffset);
            int newZp = (int)MathHelper.Clamp(Math.Round(-state.Offset / newScale), qMin, qMax);
            state.ZeroPoint = newZp;
        }

        state.MinValue = (qMin - state.ZeroPoint) * state.Scale;
        state.MaxValue = (qMax - state.ZeroPoint) * state.Scale;
    }

    /// <summary>
    /// Projects full-precision shadow weights onto the layer's representable quantization box
    /// <c>[(qMin - zeroPoint) * scale - margin, (qMax - zeroPoint) * scale + margin]</c> to eliminate
    /// unbounded shadow-weight drift.
    /// </summary>
    /// <param name="shadowWeights">Shadow weights to project.</param>
    /// <param name="layerName">Layer name.</param>
    /// <param name="marginSteps">Optional non-negative margin in quantization steps (default: 0.0).</param>
    /// <returns>Projected shadow weights guaranteed to lie within the representable quantization range.</returns>
    internal Vector<T> ProjectShadowWeights(Vector<T> shadowWeights, string layerName, double marginSteps = 0.0)
    {
        Guard.NotNull(shadowWeights);
        if (double.IsNaN(marginSteps) || double.IsInfinity(marginSteps) || marginSteps < 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(marginSteps), marginSteps, "Margin steps must be non-negative and finite.");
        }

        if (!_layerStates.TryGetValue(layerName, out var state) || state.Scale <= 0.0)
        {
            return shadowWeights;
        }

        double margin = marginSteps * state.Scale;
        double wMin = (state.QuantMin - state.ZeroPoint) * state.Scale - margin;
        double wMax = (state.QuantMax - state.ZeroPoint) * state.Scale + margin;
        int n = shadowWeights.Length;
        var wArr = TransformQuantizationHelper.ToDoubles(shadowWeights);
        var projected = new double[n];

        for (int i = 0; i < n; i++)
        {
            projected[i] = MathHelper.Clamp(wArr[i], wMin, wMax);
        }

        return TransformQuantizationHelper.FromPadded<T>(projected, n);
    }

    /// <summary>
    /// Computes the differentiable discrete code-entropy regularization loss and weight gradient for a layer.
    /// </summary>
    internal (double Loss, double EntropyBits, double MaxEntropyBits, Vector<T> Gradient) ComputeCodeEntropyRegularization(
        Vector<T> weights,
        string layerName,
        double temperature = 0.5)
    {
        Guard.NotNull(weights);

        var state = GetOrCreateWeightState(weights, layerName);

        var w = TransformQuantizationHelper.ToDoubles(weights);
        var res = QatCodeEntropyRegularizer.ComputeLossAndGradient(
            w, state.Scale, state.ZeroPoint, state.QuantMin, state.QuantMax, temperature);
        return (res.Loss, res.EntropyBits, res.MaxEntropyBits, TransformQuantizationHelper.FromPadded<T>(res.Gradient, weights.Length));
    }

    /// <summary>
    /// Computes the hard discrete Shannon entropy (in bits) of the quantized integer codes for a layer.
    /// </summary>
    internal double ComputeDiscreteCodeEntropyBits(Vector<T> weights, string layerName)
    {
        Guard.NotNull(weights);
        var state = GetOrCreateWeightState(weights, layerName);

        var w = TransformQuantizationHelper.ToDoubles(weights);
        return QatCodeEntropyRegularizer.ComputeDiscreteEntropyBits(
            w, state.Scale, state.ZeroPoint, state.QuantMin, state.QuantMax);
    }

    /// <summary>
    /// Executes one complete clamp-aware LSQ+ STE optimization step with optional differentiable discrete
    /// code-entropy regularization and per-step shadow weight projection.
    /// </summary>
    internal Vector<T> ApplyClampAwareLsqSteStep(
        Vector<T> shadowWeights,
        Vector<T> gradOutput,
        string layerName,
        double weightLearningRate = 0.01,
        double scaleLearningRate = 0.001,
        double entropyWeight = 0.0,
        double entropyTemperature = 0.5,
        bool projectShadowWeights = true)
    {
        Guard.NotNull(shadowWeights);
        Guard.NotNull(gradOutput);

        if (shadowWeights.Length == 0)
        {
            return shadowWeights;
        }

        var state = GetOrCreateWeightState(shadowWeights, layerName);

        var quantized = FakeQuantize(shadowWeights, state);
        var weightGrad = StraightThroughEstimator(gradOutput, quantized, shadowWeights, layerName, clampAware: true);

        Vector<T>? entropyGrad = null;
        if (entropyWeight > 0.0)
        {
            var (_, _, _, eGrad) = ComputeCodeEntropyRegularization(shadowWeights, layerName, entropyTemperature);
            entropyGrad = eGrad;
        }

        if (scaleLearningRate > 0.0)
        {
            UpdateScalesLsqPlus(gradOutput, shadowWeights, layerName, scaleLearningRate);
        }

        int n = shadowWeights.Length;
        var wArr = TransformQuantizationHelper.ToDoubles(shadowWeights);
        var gArr = TransformQuantizationHelper.ToDoubles(weightGrad);
        double[]? eArr = entropyGrad is not null ? TransformQuantizationHelper.ToDoubles(entropyGrad) : null;
        var updated = new double[n];
        for (int i = 0; i < n; i++)
        {
            double g = i < gArr.Length ? gArr[i] : 0.0;
            if (eArr is not null && i < eArr.Length)
            {
                g += entropyWeight * eArr[i];
            }
            updated[i] = wArr[i] - weightLearningRate * g;
        }

        var updatedVector = TransformQuantizationHelper.FromPadded<T>(updated, n);

        // Projection belongs to quantized training: in the full-precision phase (warmup or alpha == 0) the forward pass
        // uses the shadow weights themselves, so nothing bounds them to the quantization range.
        bool project = projectShadowWeights && _quantizationEnabled && _annealingAlpha > 0.0;
        return project ? ProjectShadowWeights(updatedVector, layerName) : updatedVector;
    }

    /// <summary>
    /// Resets the quantization state for all layers.
    /// </summary>
    public void Reset()
    {
        _layerStates.Clear();
        _pvTuningStates.Clear();
        _twoStageStates.Clear();
        _lastWeightLayer = null;
        _currentEpoch = 0;
        _currentStage = 1;
        _annealingAlpha = 1.0;
        _quantizationEnabled = _config.QATWarmupEpochs == 0;
    }

    /// <summary>
    /// Writes every piece of training state the hook carries between steps (epoch, enabled flag, stage, annealing
    /// factor, per-layer widths, cached ranges and learned scales, PV-tuning and two-stage codes), so a resumed run
    /// continues the same quantized steps. Dictionaries are written in enumeration order and read back in that order.
    /// </summary>
    internal void WriteCheckpointState(BinaryWriter writer)
    {
        writer.Write(_currentEpoch);
        writer.Write(_quantizationEnabled);
        writer.Write(_currentStage);
        writer.Write(_annealingAlpha);
        WriteOptionalString(writer, _lastWeightLayer);
        WriteIntMap(writer, _layerBitWidths);

        writer.Write(_layerStates.Count);
        foreach (var entry in _layerStates)
        {
            writer.Write(entry.Key);
            var s = entry.Value;
            writer.Write(s.LayerName);
            writer.Write(s.InitialScale);
            writer.Write(s.LogScaleMultiplier);
            writer.Write(s.Scale);
            writer.Write(s.ZeroPoint);
            writer.Write(s.Offset);
            writer.Write(s.BitWidth);
            writer.Write(s.MinValue);
            writer.Write(s.MaxValue);
            writer.Write(s.QuantMin);
            writer.Write(s.QuantMax);
            writer.Write(s.IsSymmetric);
            writer.Write(s.SamplesObserved);
            writer.Write(s.StepCount);
            writer.Write(s.RequantizeCount);
        }

        writer.Write(_pvTuningStates.Count);
        foreach (var entry in _pvTuningStates)
        {
            writer.Write(entry.Key);
            WriteInts(writer, entry.Value.Codes);
            writer.Write(entry.Value.Scale);
            writer.Write(entry.Value.Step);
            writer.Write(entry.Value.Updates);
        }

        writer.Write(_twoStageStates.Count);
        foreach (var entry in _twoStageStates)
        {
            writer.Write(entry.Key);
            var s = entry.Value;
            WriteInts(writer, s.Codes);
            writer.Write(s.InitialScale);
            writer.Write(s.ZeroPoint);
            writer.Write(s.LogScaleMultiplier);
            writer.Write(s.Scale);
            writer.Write(s.Step);
            writer.Write(s.RequantizeCount);
        }
    }

    /// <summary>Replaces the hook's training state with the state <see cref="WriteCheckpointState"/> wrote.</summary>
    internal void ReadCheckpointState(BinaryReader reader)
    {
        _currentEpoch = reader.ReadInt32();
        _quantizationEnabled = reader.ReadBoolean();
        int stage = reader.ReadInt32();
        double alpha = reader.ReadDouble();
        SetStage(stage);
        SetAnnealingAlpha(alpha);
        _lastWeightLayer = ReadOptionalString(reader);
        ReadIntMap(reader, _layerBitWidths);

        _layerStates.Clear();
        int layerCount = ReadCount(reader);
        for (int i = 0; i < layerCount; i++)
        {
            string key = reader.ReadString();
            _layerStates[key] = new QuantizationState
            {
                LayerName = reader.ReadString(),
                InitialScale = reader.ReadDouble(),
                LogScaleMultiplier = reader.ReadDouble(),
                Scale = reader.ReadDouble(),
                ZeroPoint = reader.ReadInt32(),
                Offset = reader.ReadDouble(),
                BitWidth = reader.ReadInt32(),
                MinValue = reader.ReadDouble(),
                MaxValue = reader.ReadDouble(),
                QuantMin = reader.ReadDouble(),
                QuantMax = reader.ReadDouble(),
                IsSymmetric = reader.ReadBoolean(),
                SamplesObserved = reader.ReadInt64(),
                StepCount = reader.ReadInt64(),
                RequantizeCount = reader.ReadInt64(),
            };
        }

        _pvTuningStates.Clear();
        int pvCount = ReadCount(reader);
        for (int i = 0; i < pvCount; i++)
        {
            string key = reader.ReadString();
            int[] codes = ReadInts(reader);
            var state = new PvTuningLayerState(codes.Length, reader.ReadDouble())
            {
                Step = reader.ReadInt64(),
                Updates = reader.ReadInt64(),
            };
            Array.Copy(codes, state.Codes, codes.Length);
            _pvTuningStates[key] = state;
        }

        _twoStageStates.Clear();
        int twoStageCount = ReadCount(reader);
        for (int i = 0; i < twoStageCount; i++)
        {
            string key = reader.ReadString();
            int[] codes = ReadInts(reader);
            double initialScale = reader.ReadDouble();
            int zeroPoint = reader.ReadInt32();
            var state = new TwoStageSteLayerState(codes.Length, initialScale, zeroPoint)
            {
                LogScaleMultiplier = reader.ReadDouble(),
                Scale = reader.ReadDouble(),
                Step = reader.ReadInt64(),
                RequantizeCount = reader.ReadInt64(),
            };
            Array.Copy(codes, state.Codes, codes.Length);
            _twoStageStates[key] = state;
        }
    }

    internal static void WriteOptionalString(BinaryWriter writer, string? value)
    {
        writer.Write(value is not null);
        if (value is not null) writer.Write(value);
    }

    internal static string? ReadOptionalString(BinaryReader reader)
        => reader.ReadBoolean() ? reader.ReadString() : null;

    internal static void WriteIntMap(BinaryWriter writer, Dictionary<string, int> map)
    {
        writer.Write(map.Count);
        foreach (var entry in map)
        {
            writer.Write(entry.Key);
            writer.Write(entry.Value);
        }
    }

    internal static void ReadIntMap(BinaryReader reader, Dictionary<string, int> map)
    {
        map.Clear();
        int count = ReadCount(reader);
        for (int i = 0; i < count; i++)
        {
            string key = reader.ReadString();
            map[key] = reader.ReadInt32();
        }
    }

    internal static void WriteInts(BinaryWriter writer, int[] values)
    {
        writer.Write(values.Length);
        foreach (int v in values) writer.Write(v);
    }

    internal static int[] ReadInts(BinaryReader reader)
    {
        var values = new int[ReadCount(reader)];
        for (int i = 0; i < values.Length; i++) values[i] = reader.ReadInt32();
        return values;
    }

    internal static void WriteDoubles(BinaryWriter writer, double[] values)
    {
        writer.Write(values.Length);
        foreach (double v in values) writer.Write(v);
    }

    internal static double[] ReadDoubles(BinaryReader reader)
    {
        var values = new double[ReadCount(reader)];
        for (int i = 0; i < values.Length; i++) values[i] = reader.ReadDouble();
        return values;
    }

    internal static int ReadCount(BinaryReader reader)
    {
        int count = reader.ReadInt32();
        long remaining = reader.BaseStream.Length - reader.BaseStream.Position;
        if (count < 0 || count > remaining)
        {
            throw new InvalidDataException($"The QAT checkpoint state is corrupt: a count of {count} with {remaining} bytes left.");
        }

        return count;
    }

    /// <summary>
    /// The weight quantization state of <paramref name="layerName"/>, created from <paramref name="weights"/> when the
    /// layer has none, and refit when its state was built for a width other than the one the layer resolves to now.
    /// </summary>
    private QuantizationState GetOrCreateWeightState(Vector<T> weights, string layerName)
    {
        if (!_layerStates.TryGetValue(layerName, out var state) || state.BitWidth != ResolveLayerBitWidth(layerName))
        {
            state = InitializeLayerState(weights, layerName);
            _layerStates[layerName] = state;
        }

        return state;
    }

    /// <summary>
    /// Initializes quantization state for a layer.
    /// </summary>
    /// <param name="weights">Weight or activation values to analyze</param>
    /// <param name="layerName">Layer name for identification</param>
    /// <param name="bitWidthOverride">Optional bit width override (for activations using ActivationBitWidth)</param>
    private QuantizationState InitializeLayerState(Vector<T> weights, string layerName, int? bitWidthOverride = null)
    {
        int bitWidth = bitWidthOverride ?? ResolveLayerBitWidth(layerName);

        // Compute initial scale from weights
        double minVal = double.MaxValue;
        double maxVal = double.MinValue;

        if (weights.Length > 0
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            ComputeMinMaxDirectCpu(weights.AsSpan(), out minVal, out maxVal);
        }
        else
        {
            foreach (double val in ConversionsHelper.ToDoubles<T>(weights.AsSpan()))
            {
                minVal = Math.Min(minVal, val);
                maxVal = Math.Max(maxVal, val);
            }
        }

        double qMin, qMax;
        if (_config.UseSymmetricQuantization)
        {
            qMin = -(1 << (bitWidth - 1));
            qMax = (1 << (bitWidth - 1)) - 1;
        }
        else
        {
            qMin = 0;
            qMax = (1 << bitWidth) - 1;
        }

        var (scale, zeroPoint) = ComputeScaleAndZeroPoint(minVal, maxVal, qMin, qMax, _config.UseSymmetricQuantization);

        return new QuantizationState
        {
            LayerName = layerName,
            Scale = scale,
            ZeroPoint = zeroPoint,
            Offset = -zeroPoint * scale,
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

        foreach (double val in ConversionsHelper.ToDoubles<T>(activations.AsSpan()))
        {
            minVal = Math.Min(minVal, val);
            maxVal = Math.Max(maxVal, val);
        }

        // Exponential moving average for stability
        double momentum = 0.1;
        state.MinValue = state.MinValue * (1 - momentum) + minVal * momentum;
        state.MaxValue = state.MaxValue * (1 - momentum) + maxVal * momentum;
        state.SamplesObserved++;

        // Update scale and zero point from the observed range, with the same observer math as the
        // initial state: symmetric uses max(|min|, |max|) / qMax, asymmetric extends the range to hold 0.
        if (state.QuantMax - state.QuantMin > 0)
        {
            var (scale, zeroPoint) = ComputeScaleAndZeroPoint(
                state.MinValue, state.MaxValue, state.QuantMin, state.QuantMax, state.IsSymmetric);
            state.Scale = scale;
            state.ZeroPoint = zeroPoint;
        }
    }

    /// <summary>
    /// MinMax-observer scale and zero point (matching <c>torch.ao.quantization.MinMaxObserver</c>):
    /// symmetric uses <c>max(|min|, |max|) / qMax</c> with zero point 0; asymmetric first extends
    /// [min, max] to contain 0 (so 0.0 is exactly representable, needed for padding and ReLU zeros),
    /// uses <c>(max - min) / (qMax - qMin)</c> and clamps the zero point to [qMin, qMax].
    /// </summary>
    private (double Scale, int ZeroPoint) ComputeScaleAndZeroPoint(double minVal, double maxVal, double qMin, double qMax, bool symmetric)
    {
        if (symmetric)
        {
            double absMax = Math.Max(Math.Abs(minVal), Math.Abs(maxVal));
            return (Math.Max(absMax / qMax, _config.MinScaleFactor), 0);
        }

        double low = Math.Min(minVal, 0.0);
        double high = Math.Max(maxVal, 0.0);
        double scale = Math.Max((high - low) / (qMax - qMin), _config.MinScaleFactor);
        int zeroPoint = (int)MathHelper.Clamp(qMin - Math.Round(low / scale, MidpointRounding.ToEven), qMin, qMax);
        return (scale, zeroPoint);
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
    private double QuestStep(double[] rotated, int originalLength, int bits, out double qMax)
    {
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
        int bits = ResolveLayerBitWidth(layerName);
        double step = QuestStep(rotated, n, bits, out double qMax);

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
            BitWidth = bits,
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
    private Vector<T> QuestTrustGradient(Vector<T> gradOutput, Vector<T> originalWeights, int bits)
    {
        int n = originalWeights.Length;
        int block = QuestBlockSize(n);
        var rotatedOriginal = RotateBlocks(originalWeights, block);
        var rotatedGrad = RotateBlocks(gradOutput, block);
        double step = QuestStep(rotatedOriginal, n, bits, out double qMax);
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
        int bits = ResolveLayerBitWidth(layerName);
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
    /// 2-stage scale-invariant multiplicative E2E (Stage 1) + zero-state trust-region STE (Stage 2) forward pass.
    /// </summary>
    private Vector<T> TwoStageSteFakeQuantize(Vector<T> weights, string layerName)
    {
        int n = weights.Length;
        if (n == 0)
        {
            return weights;
        }

        int bits = ResolveLayerBitWidth(layerName);
        double qMin = _config.UseSymmetricQuantization ? -(1 << (bits - 1)) : 0;
        double qMax = _config.UseSymmetricQuantization ? (1 << (bits - 1)) - 1 : (1 << bits) - 1;
        var w = TransformQuantizationHelper.ToDoubles(weights);

        if (!_twoStageStates.TryGetValue(layerName, out var state) || state.Codes.Length != n)
        {
            double minVal = double.MaxValue;
            double maxVal = double.MinValue;
            double maxAbs = 0.0;
            for (int i = 0; i < n; i++)
            {
                minVal = Math.Min(minVal, w[i]);
                maxVal = Math.Max(maxVal, w[i]);
                maxAbs = Math.Max(maxAbs, Math.Abs(w[i]));
            }

            double initScale;
            int zp;
            if (_config.UseSymmetricQuantization)
            {
                initScale = MathHelper.Clamp(maxAbs / qMax, _config.MinScaleFactor, _config.MaxScaleFactor);
                zp = 0;
            }
            else
            {
                // The range always holds zero: a constant [1, 1] would otherwise get a zero-width range, the minimum
                // scale and a zero point of 0, and come back as qMax * 1e-6.
                double low = Math.Min(minVal, 0.0);
                double high = Math.Max(maxVal, 0.0);
                initScale = MathHelper.Clamp((high - low) / Math.Max(1.0, qMax), _config.MinScaleFactor, _config.MaxScaleFactor);
                zp = (int)MathHelper.Clamp(Math.Round(-low / initScale), qMin, qMax);
            }

            state = new TwoStageSteLayerState(n, initScale, zp);
            for (int i = 0; i < n; i++)
            {
                state.Codes[i] = (int)MathHelper.Clamp(Math.Round(w[i] / initScale) + zp, qMin, qMax);
            }
            _twoStageStates[layerName] = state;
        }

        if (_currentStage == 1)
        {
            state.Scale = MathHelper.Clamp(
                state.InitialScale * Math.Exp(state.LogScaleMultiplier),
                _config.MinScaleFactor,
                _config.MaxScaleFactor);
        }
        else
        {
            int interval = Math.Max(1, _config.SteRequantizeInterval);
            if (state.Step % interval == 0)
            {
                double wq = 0.0;
                double qq = 0.0;
                for (int i = 0; i < n; i++)
                {
                    int q = (int)MathHelper.Clamp(Math.Round(w[i] / state.Scale) + state.ZeroPoint, qMin, qMax);
                    state.Codes[i] = q;
                    double centered = q - state.ZeroPoint;
                    wq += w[i] * centered;
                    qq += centered * centered;
                }

                if (qq > 0.0 && wq > 0.0)
                {
                    double refitScale = MathHelper.Clamp(wq / qq, _config.MinScaleFactor, _config.MaxScaleFactor);
                    double initScale = Math.Max(state.InitialScale, _config.MinScaleFactor);
                    state.LogScaleMultiplier = MathHelper.Clamp(Math.Log(refitScale / initScale), -4.0, 4.0);
                    state.Scale = MathHelper.Clamp(
                        initScale * Math.Exp(state.LogScaleMultiplier),
                        _config.MinScaleFactor,
                        _config.MaxScaleFactor);
                }

                state.RequantizeCount++;
            }

            state.Step++;
        }

        _layerStates[layerName] = new QuantizationState
        {
            LayerName = layerName,
            InitialScale = state.InitialScale,
            LogScaleMultiplier = state.LogScaleMultiplier,
            Scale = state.Scale,
            ZeroPoint = state.ZeroPoint,
            BitWidth = bits,
            MinValue = (qMin - state.ZeroPoint) * state.Scale,
            MaxValue = (qMax - state.ZeroPoint) * state.Scale,
            QuantMin = qMin,
            QuantMax = qMax,
            IsSymmetric = _config.UseSymmetricQuantization,
            SamplesObserved = Math.Max(1, state.RequantizeCount),
            StepCount = state.Step,
            RequantizeCount = state.RequantizeCount
        };

        var result = new double[n];
        for (int i = 0; i < n; i++)
        {
            result[i] = (state.Codes[i] - state.ZeroPoint) * state.Scale;
        }
        return TransformQuantizationHelper.FromPadded<T>(result, n);
    }

    private int ResolveLayerBitWidth(string? layerName)
    {
        if (layerName is null)
        {
            return Math.Max(2, Math.Min(16, _config.EffectiveBitWidth));
        }

        if (_layerBitWidths.TryGetValue(layerName, out int set))
        {
            return set;
        }

        if (_config.CustomLayerParams.TryGetValue(layerName, out var layerParams) &&
            layerParams.BitWidth.HasValue &&
            layerParams.BitWidth.Value >= 2)
        {
            return Math.Min(16, layerParams.BitWidth.Value);
        }

        return Math.Max(2, Math.Min(16, _config.EffectiveBitWidth));
    }

    private sealed class TwoStageSteLayerState
    {
        internal TwoStageSteLayerState(int length, double initialScale, int zeroPoint)
        {
            Codes = new int[length];
            InitialScale = initialScale;
            Scale = initialScale;
            ZeroPoint = zeroPoint;
        }

        internal int[] Codes { get; }
        internal double InitialScale { get; }
        internal double LogScaleMultiplier { get; set; }
        internal double Scale { get; set; }
        internal int ZeroPoint { get; }
        internal long Step { get; set; }
        internal long RequantizeCount { get; set; }
    }

    /// <summary>
    /// Applies fake quantization to a vector, blending with full precision when soft-to-hard annealing
    /// (<c>AnnealingAlpha &lt; 1</c>) is active.
    /// </summary>
    private Vector<T> FakeQuantize(Vector<T> input, QuantizationState state)
    {
        double alpha = _annealingAlpha;
        if (alpha <= 0.0)
        {
            return input;
        }

        int n = input.Length;
        double scale = state.Scale;
        int zeroPoint = state.ZeroPoint;
        double qMin = state.QuantMin;
        double qMax = state.QuantMax;
        double oneMinusAlpha = 1.0 - alpha;

        if (n > 0
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var direct = new T[input.Length];
            FakeQuantizeDirectCpu(input.AsSpan(), direct, scale, zeroPoint, qMin, qMax, alpha);
            return new Vector<T>(direct);
        }

        var result = new double[n];
        var source = ConversionsHelper.ToDoubles<T>(input.AsSpan());

        for (int i = 0; i < n; i++)
        {
            double val = source[i];

            // Quantize: q = clamp(round(x / scale) + zero_point, qMin, qMax)
            double quantized = Math.Round(val / scale) + zeroPoint;
            quantized = MathHelper.Clamp(quantized, qMin, qMax);

            // Dequantize: x' = (q - zero_point) * scale
            double dequantized = (quantized - zeroPoint) * scale;

            double output = alpha < 1.0 ? oneMinusAlpha * val + alpha * dequantized : dequantized;
            result[i] = output;
        }

        return new Vector<T>(ConversionsHelper.FromDoubles<T>(result));
    }

    private Vector<T> ApplyTrustRegionSteStepDirectCpu(Vector<T> latentWeights, Vector<T> gradOutput, string layerName, double learningRate)
    {
        int n = latentWeights.Length;
        var wSpan = latentWeights.AsSpan();
        var gSpan = gradOutput.AsSpan();
        int gLen = gSpan.Length;
        bool isDouble = typeof(T) == typeof(double);

        double scale;
        if (_twoStageStates.TryGetValue(layerName, out var state))
        {
            scale = state.Scale;
        }
        else
        {
            ComputeMinMaxDirectCpu(wSpan, out double minV, out double maxV);
            double maxAbs = Math.Max(Math.Abs(minV), Math.Abs(maxV));
            scale = maxAbs / TransformQuantizationHelper.SymmetricQMax(ResolveLayerBitWidth(layerName));
        }

        double trustBound = _config.SteTrustRegionRadius * Math.Max(scale, _config.MinScaleFactor);
        var updated = new T[n];
        if (isDouble)
        {
            ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wSpan));
            ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gSpan));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(updated.AsSpan()));
            for (int i = 0; i < n; i++)
            {
                double g = i < gLen ? Unsafe.Add(ref gRef, i) : 0.0;
                double delta = -learningRate * g;
                if (delta < -trustBound) delta = -trustBound;
                else if (delta > trustBound) delta = trustBound;
                Unsafe.Add(ref dRef, i) = Unsafe.Add(ref wRef, i) + delta;
            }
        }
        else
        {
            ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wSpan));
            ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gSpan));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(updated.AsSpan()));
            for (int i = 0; i < n; i++)
            {
                double g = i < gLen ? Unsafe.Add(ref gRef, i) : 0.0;
                double delta = -learningRate * g;
                if (delta < -trustBound) delta = -trustBound;
                else if (delta > trustBound) delta = trustBound;
                Unsafe.Add(ref dRef, i) = (float)(Unsafe.Add(ref wRef, i) + delta);
            }
        }

        return new Vector<T>(updated);
    }

    private static void ComputeMinMaxDirectCpu(ReadOnlySpan<T> span, out double min, out double max)
    {
        int len = span.Length;
        if (typeof(T) == typeof(double))
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            double lo = src;
            double hi = src;
            for (int i = 1; i < len; i++)
            {
                double v = Unsafe.Add(ref src, i);
                if (v < lo) lo = v;
                else if (v > hi) hi = v;
            }

            min = lo;
            max = hi;
        }
        else
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            float lo = src;
            float hi = src;
            for (int i = 1; i < len; i++)
            {
                float v = Unsafe.Add(ref src, i);
                if (v < lo) lo = v;
                else if (v > hi) hi = v;
            }

            min = lo;
            max = hi;
        }
    }

    private static void FakeQuantizeDirectCpu(ReadOnlySpan<T> srcSpan, T[] dstArr, double scale, int zeroPoint, double qMin, double qMax, double alpha)
    {
        int n = srcSpan.Length;
        // Soft-to-hard annealing: below full hardness the output blends the input with its dequantized value.
        bool blend = alpha < 1.0;
        double oneMinusAlpha = 1.0 - alpha;
        if (typeof(T) == typeof(double))
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstArr.AsSpan()));
            for (int i = 0; i < n; i++)
            {
                double val = Unsafe.Add(ref src, i);
                double q = Math.Round(val / scale) + zeroPoint;
                if (q < qMin) q = qMin;
                else if (q > qMax) q = qMax;
                double dq = (q - zeroPoint) * scale;
                Unsafe.Add(ref dst, i) = blend ? oneMinusAlpha * val + alpha * dq : dq;
            }
        }
        else
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstArr.AsSpan()));
            for (int i = 0; i < n; i++)
            {
                double val = Unsafe.Add(ref src, i);
                double q = Math.Round(val / scale) + zeroPoint;
                if (q < qMin) q = qMin;
                else if (q > qMax) q = qMax;
                double dq = (q - zeroPoint) * scale;
                Unsafe.Add(ref dst, i) = (float)(blend ? oneMinusAlpha * val + alpha * dq : dq);
            }
        }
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
    /// Initial quantization scale factor captured before multiplicative log-scale adaptation.
    /// </summary>
    internal double InitialScale { get; set; } = 1.0;

    /// <summary>
    /// Multiplicative log-scale parameter (<c>Scale = InitialScale * exp(LogScaleMultiplier)</c>).
    /// </summary>
    internal double LogScaleMultiplier { get; set; }

    /// <summary>
    /// Quantization scale factor.
    /// </summary>
    public double Scale { get; set; } = 1.0;

    /// <summary>
    /// Zero point for asymmetric quantization.
    /// </summary>
    public int ZeroPoint { get; set; }

    /// <summary>
    /// Continuous LSQ+ asymmetric offset parameter (updated alongside <see cref="ZeroPoint"/>).
    /// </summary>
    internal double Offset { get; set; }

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

    /// <summary>
    /// Number of Stage 2 forward steps observed for this layer.
    /// </summary>
    internal long StepCount { get; set; }

    /// <summary>
    /// Number of discrete code re-quantizations performed for this layer.
    /// </summary>
    internal long RequantizeCount { get; set; }
}

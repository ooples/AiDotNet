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
/// EfficientQAT optimizer providing memory-efficient Quantization-Aware Training for large models.
/// Uses block-wise quantization and efficient gradient computation to reduce memory footprint.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Standard QAT uses a lot of memory because it keeps full-precision
/// copies of all weights. EfficientQAT is smarter about memory, letting you train bigger models
/// on the same hardware.</para>
///
/// <para><b>Key Innovations:</b></para>
/// <list type="bullet">
/// <item><description><b>Block-wise quantization:</b> Process weights in blocks to reduce memory</description></item>
/// <item><description><b>Shared scales:</b> Groups of weights share quantization parameters</description></item>
/// <item><description><b>Progressive quantization:</b> Gradually decrease bit width during training</description></item>
/// <item><description><b>Gradient checkpointing:</b> Recompute activations instead of storing them</description></item>
/// </list>
///
/// <para><b>Memory Savings:</b> 2-4x less memory than standard QAT</para>
///
/// <para><b>Reference:</b> "Efficient Quantization-Aware Training for Large Language Models" (ACL 2025)</para>
/// </remarks>
/// <typeparam name="T">The numeric type used in the model</typeparam>
public class EfficientQATOptimizer<T>
{
    private readonly QuantizationConfiguration _config;
    private readonly QATTrainingHook<T> _qatHook;
    private readonly Dictionary<string, BlockQuantizationState> _blockStates = new();

    // Widths set for a layer by the caller (the builder conditions each layer at its allocated width), consulted
    // before the configuration's name-based CustomLayerParams.
    private readonly Dictionary<string, int> _layerBitWidths = new();
    private int _currentEpoch;
    private readonly int _totalEpochs;
    private double _currentBitWidth;
    private int _currentQatStage = 1;

    // Progress of the progressive width schedule in [0, 1]: 0 trains each layer at twice its width (capped at 16 bits),
    // 1 at its width.
    private double _progressiveProgress;

    /// <summary>
    /// Gets the QAT training hook for applying fake quantization.
    /// </summary>
    public QATTrainingHook<T> QATHook => _qatHook;

    /// <summary>
    /// Gets the current effective bit width (may change with progressive quantization).
    /// </summary>
    public double CurrentBitWidth => _currentBitWidth;

    /// <summary>
    /// Gets the current soft-to-hard QAT annealing hardness factor in <c>[0, 1]</c>, where <c>0</c> is full
    /// precision and <c>1</c> is hard fake quantization.
    /// </summary>
    /// <remarks>Read from <see cref="QATHook"/>, so the hook's <see cref="QATTrainingHook{T}.Reset"/> applies here too.</remarks>
    internal double AnnealingAlpha => _qatHook.AnnealingAlpha;

    /// <summary>
    /// Sets the soft-to-hard QAT annealing hardness factor <c>alpha in [0, 1]</c> on this optimizer and its <see cref="QATHook"/>.
    /// </summary>
    internal void SetAnnealingAlpha(double alpha)
    {
        _qatHook.SetAnnealingAlpha(alpha);
    }

    /// <summary>
    /// Advances the soft-to-hard QAT annealing hardness <c>alpha: 0 -&gt; 1</c> according to step progress.
    /// </summary>
    internal double UpdateAnnealingProgress(int currentStep, int totalSteps, bool useCosineSchedule = true)
    {
        return _qatHook.UpdateAnnealingProgress(currentStep, totalSteps, useCosineSchedule);
    }

    /// <summary>
    /// Gets the active stage for 2-stage scale-invariant multiplicative QAT + zero-state trust-region STE:
    /// <c>1</c> for Stage 1 (multiplicative log-scale updates with frozen discrete codes) or
    /// <c>2</c> for Stage 2 (zero-state trust-region STE discrete-code co-adaptation).
    /// </summary>
    internal int CurrentQatStage => _currentQatStage;

    /// <summary>
    /// Sets the active stage (1 or 2) for 2-stage scale-invariant multiplicative QAT + trust-region STE.
    /// </summary>
    /// <param name="stage">The stage to activate: <c>1</c> (multiplicative scales) or <c>2</c> (trust-region STE).</param>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when <paramref name="stage"/> is not 1 or 2.</exception>
    internal void SetQatStage(int stage)
    {
        if (stage != 1 && stage != 2)
        {
            throw new ArgumentOutOfRangeException(nameof(stage), stage, "QAT stage must be 1 (multiplicative scales) or 2 (trust-region STE).");
        }

        _currentQatStage = stage;
        _qatHook.SetStage(stage);
    }

    /// <summary>
    /// Sets the bit width <paramref name="layerName"/> is quantized at, here and in <see cref="QATHook"/>, ahead of
    /// the configuration's name-based <see cref="QuantizationConfiguration.CustomLayerParams"/>.
    /// </summary>
    internal void SetLayerBitWidth(string layerName, int bitWidth)
    {
        _qatHook.SetLayerBitWidth(layerName, bitWidth);
        _layerBitWidths[layerName] = bitWidth;
    }

    /// <summary>
    /// Gets the block quantization state for a layer, or <c>null</c> if the layer has not been initialized yet.
    /// </summary>
    /// <param name="layerName">Name of the layer.</param>
    /// <returns>The layer's <see cref="BlockQuantizationState"/> if present; otherwise <c>null</c>.</returns>
    internal BlockQuantizationState? GetBlockState(string layerName)
    {
        return _blockStates.TryGetValue(layerName, out var state) ? state : null;
    }

    /// <summary>
    /// Writes the optimizer's training state (epoch, progressive width, stage, per-layer widths, block scales,
    /// log-scale multipliers, zero points and frozen codes) followed by its hook's state.
    /// </summary>
    internal void WriteCheckpointState(BinaryWriter writer)
    {
        writer.Write(_currentEpoch);
        writer.Write(_currentBitWidth);
        writer.Write(_currentQatStage);
        writer.Write(_progressiveProgress);
        QATTrainingHook<T>.WriteIntMap(writer, _layerBitWidths);

        writer.Write(_blockStates.Count);
        foreach (var entry in _blockStates)
        {
            writer.Write(entry.Key);
            var s = entry.Value;
            writer.Write(s.LayerName);
            QATTrainingHook<T>.WriteDoubles(writer, s.InitialBlockScales);
            QATTrainingHook<T>.WriteDoubles(writer, s.BlockScales);
            QATTrainingHook<T>.WriteDoubles(writer, s.LogScaleMultipliers);
            QATTrainingHook<T>.WriteInts(writer, s.BlockZeroPoints);
            QATTrainingHook<T>.WriteInts(writer, s.FrozenCodes);
            writer.Write(s.BlockSize);
            writer.Write(s.BitWidth);
            writer.Write(s.StepCount);
            writer.Write(s.RequantizeCount);
        }

        _qatHook.WriteCheckpointState(writer);
    }

    /// <summary>Replaces the optimizer's training state with the state <see cref="WriteCheckpointState"/> wrote.</summary>
    internal void ReadCheckpointState(BinaryReader reader)
    {
        _currentEpoch = reader.ReadInt32();
        _currentBitWidth = reader.ReadDouble();
        int stage = reader.ReadInt32();
        _progressiveProgress = reader.ReadDouble();
        QATTrainingHook<T>.ReadIntMap(reader, _layerBitWidths);

        _blockStates.Clear();
        int count = QATTrainingHook<T>.ReadCount(reader);
        for (int i = 0; i < count; i++)
        {
            string key = reader.ReadString();
            _blockStates[key] = new BlockQuantizationState
            {
                LayerName = reader.ReadString(),
                InitialBlockScales = QATTrainingHook<T>.ReadDoubles(reader),
                BlockScales = QATTrainingHook<T>.ReadDoubles(reader),
                LogScaleMultipliers = QATTrainingHook<T>.ReadDoubles(reader),
                BlockZeroPoints = QATTrainingHook<T>.ReadInts(reader),
                FrozenCodes = QATTrainingHook<T>.ReadInts(reader),
                BlockSize = reader.ReadInt32(),
                BitWidth = reader.ReadInt32(),
                StepCount = reader.ReadInt32(),
                RequantizeCount = reader.ReadInt32(),
            };
        }

        _qatHook.ReadCheckpointState(reader);
        // After the hook: SetQatStage keeps the hook's stage in step with the optimizer's.
        SetQatStage(stage);
    }

    /// <summary>
    /// Computes quantization parameters (scale and zero-point) for a given value range.
    /// </summary>
    /// <param name="maxAbs">Maximum absolute value in the range.</param>
    /// <param name="minVal">Minimum value in the range.</param>
    /// <param name="maxVal">Maximum value in the range.</param>
    /// <param name="bitWidth">Effective bit width for quantization.</param>
    /// <param name="minScaleFactor">Minimum allowed scale factor.</param>
    /// <param name="symmetric">Whether to use symmetric quantization.</param>
    /// <returns>A tuple of (scale, zeroPoint).</returns>
    private static (double scale, int zeroPoint) ComputeQuantizationParameters(
        double maxAbs, double minVal, double maxVal, int bitWidth, double minScaleFactor, bool symmetric)
    {
        double qMax = symmetric ? (1 << (bitWidth - 1)) - 1 : (1 << bitWidth) - 1;
        double scale;
        int zeroPoint;

        if (symmetric)
        {
            scale = maxAbs / qMax;
            zeroPoint = 0;
        }
        else
        {
            // The range always holds zero: a constant block [1, 1] would otherwise get a zero-width range, the minimum
            // scale and a zero point of 0, and come back as qMax * 1e-6.
            double low = Math.Min(minVal, 0.0);
            double high = Math.Max(maxVal, 0.0);
            scale = (high - low) / ((1 << bitWidth) - 1);
            scale = Math.Max(scale, minScaleFactor);
            zeroPoint = (int)MathHelper.Clamp(Math.Round(-low / scale), 0, qMax);
        }

        // Ensure minimum scale factor
        scale = Math.Max(scale, minScaleFactor);
        return (scale, zeroPoint);
    }

    /// <summary>
    /// Initializes a new instance of the EfficientQATOptimizer.
    /// </summary>
    /// <param name="config">Quantization configuration</param>
    /// <param name="totalEpochs">Total number of training epochs</param>
    public EfficientQATOptimizer(QuantizationConfiguration config, int totalEpochs = 10)
    {
        Guard.NotNull(config);
        _config = config;
        _totalEpochs = totalEpochs;
        _currentBitWidth = Math.Min(32, _config.EffectiveBitWidth * 2); // Start at higher precision
        _qatHook = new QATTrainingHook<T>(config);
    }

    /// <summary>
    /// Called at the start of each epoch to manage progressive quantization.
    /// </summary>
    /// <param name="epoch">Current epoch number (0-indexed)</param>
    public void OnEpochStart(int epoch)
    {
        _currentEpoch = epoch;
        _qatHook.OnEpochStart(epoch);

        // Progressive quantization: gradually reduce bit width
        if (_config.QATMethod == QATMethod.EfficientQAT)
        {
            UpdateProgressiveQuantization();
        }
    }

    /// <summary>
    /// Applies block-wise fake quantization to weights with memory efficiency.
    /// </summary>
    /// <param name="weights">Original weights</param>
    /// <param name="layerName">Name of the layer</param>
    /// <returns>Block-quantized weights</returns>
    public Vector<T> ApplyBlockWiseQuantization(Vector<T> weights, string layerName)
    {
        if (_config.EnableTwoStageScaleInvariantSte)
        {
            return ApplyTwoStageBlockQuantization(weights, layerName);
        }

        int n = weights.Length;
        if (n == 0)
        {
            return weights;
        }

        // The layer's own state, refit when it was built for another layout or width (the progressive schedule and
        // per-layer widths change the width a layer trains at).
        var blockState = GetOrCreateBlockState(weights, layerName);
        int blockSize = blockState.BlockSize;
        int numBlocks = blockState.BlockScales.Length;

        double alpha = AnnealingAlpha;
        if (alpha <= 0.0)
        {
            return weights;
        }

        int effectiveBitWidth = blockState.BitWidth;
        double oneMinusAlpha = 1.0 - alpha;

        double qMin = _config.UseSymmetricQuantization ? -(1 << (effectiveBitWidth - 1)) : 0;
        double qMax = _config.UseSymmetricQuantization ? (1 << (effectiveBitWidth - 1)) - 1 : (1 << effectiveBitWidth) - 1;

        if (n > 0
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var direct = new T[weights.Length];
            ApplyBlockWiseQuantizationDirectCpu(weights.AsSpan(), direct, blockState.BlockScales, blockState.BlockZeroPoints, blockSize, numBlocks, qMin, qMax, alpha);
            return new Vector<T>(direct);
        }

        var result = new double[n];
        var source = ConversionsHelper.ToDoubles<T>(weights.AsSpan());

        // Process each block independently
        for (int b = 0; b < numBlocks; b++)
        {
            int start = b * blockSize;
            int end = Math.Min(start + blockSize, n);

            // Get block scale
            double scale = blockState.BlockScales[b];
            int zeroPoint = blockState.BlockZeroPoints[b];

            // Quantize block
            for (int i = start; i < end; i++)
            {
                double val = source[i];

                // Fake quantize
                double quantized = Math.Round(val / scale) + zeroPoint;
                quantized = MathHelper.Clamp(quantized, qMin, qMax);
                double dequantized = (quantized - zeroPoint) * scale;

                double output = alpha < 1.0 ? oneMinusAlpha * val + alpha * dequantized : dequantized;
                result[i] = output;
            }
        }

        return new Vector<T>(ConversionsHelper.FromDoubles<T>(result));
    }

    /// <summary>
    /// Computes gradients with block-wise quantization awareness.
    /// Uses gradient checkpointing to reduce memory.
    /// </summary>
    /// <param name="gradOutput">Gradient from next layer</param>
    /// <param name="weights">Current weights</param>
    /// <param name="layerName">Layer name</param>
    /// <returns>Weight gradients with quantization awareness</returns>
    public Vector<T> ComputeQuantizationAwareGradient(Vector<T> gradOutput, Vector<T> weights, string layerName)
    {
        if (_config.EnableTwoStageScaleInvariantSte)
        {
            return ComputeTwoStageSteGradient(gradOutput, weights, layerName);
        }

        int n = weights.Length;

        // For EfficientQAT, we use Straight-Through Estimator but with gradient scaling
        // to account for the block-wise quantization
        if (!TryGetCompatibleBlockState(layerName, n, out var blockState))
        {
            // No state, return gradient unchanged
            return gradOutput;
        }

        var result = new double[n];
        var gradients = ConversionsHelper.ToDoubles<T>(gradOutput.AsSpan());
        int blockSize = blockState.BlockSize;
        int numBlocks = blockState.BlockScales.Length;

        if (n > 0
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var direct = new T[weights.Length];
            ComputeGradDirectCpu(gradOutput.AsSpan(), direct, blockState.BlockScales, blockSize, numBlocks, n);
            return new Vector<T>(direct);
        }

        for (int b = 0; b < numBlocks; b++)
        {
            int start = b * blockSize;
            int end = Math.Min(start + blockSize, n);

            double scale = blockState.BlockScales[b];

            for (int i = start; i < end; i++)
            {
                if (i < gradOutput.Length)
                {
                    double grad = gradients[i];

                    // Scale gradient by block scale for proper learning
                    // This helps the optimizer account for quantization effects
                    result[i] = grad * scale;
                }
            }
        }

        return new Vector<T>(ConversionsHelper.FromDoubles<T>(result));
    }

    /// <summary>
    /// Updates block scales based on observed weight distributions.
    /// </summary>
    /// <param name="weights">Current weights</param>
    /// <param name="layerName">Layer name</param>
    /// <param name="learningRate">Learning rate for scale updates</param>
    public void UpdateBlockScales(Vector<T> weights, string layerName, double learningRate = 0.01)
    {
        int n = weights.Length;
        if (!TryGetCompatibleBlockState(layerName, n, out var blockState))
        {
            return;
        }

        int blockSize = blockState.BlockSize;
        int numBlocks = blockState.BlockScales.Length;
        int effectiveBitWidth = blockState.BitWidth;

        var source = ConversionsHelper.ToDoubles<T>(weights.AsSpan());
        double qMax = _config.UseSymmetricQuantization ?
            (1 << (effectiveBitWidth - 1)) - 1 :
            (1 << effectiveBitWidth) - 1;

        if (n > 0
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            UpdateBlockScalesDirectCpu(weights.AsSpan(), blockState.BlockScales, blockSize, numBlocks, qMax, _config.MinScaleFactor, learningRate);
            return;
        }

        for (int b = 0; b < numBlocks; b++)
        {
            int start = b * blockSize;
            int end = Math.Min(start + blockSize, n);

            // Compute block statistics
            double maxAbs = 0;
            for (int i = start; i < end; i++)
            {
                maxAbs = Math.Max(maxAbs, Math.Abs(source[i]));
            }

            // Optimal scale for this block
            double optimalScale = maxAbs / qMax;
            optimalScale = Math.Max(optimalScale, _config.MinScaleFactor);

            // Update with momentum
            blockState.BlockScales[b] = blockState.BlockScales[b] * (1 - learningRate) +
                                         optimalScale * learningRate;
        }
    }

    private static void ApplyBlockWiseQuantizationDirectCpu(
        ReadOnlySpan<T> srcSpan, T[] dstArr, double[] scales, int[] zeroPoints, int blockSize, int numBlocks, double qMin, double qMax, double alpha)
    {
        int n = srcSpan.Length;
        // Soft-to-hard annealing: below full hardness the output blends the weight with its dequantized value.
        bool blend = alpha < 1.0;
        double oneMinusAlpha = 1.0 - alpha;
        bool isDouble = typeof(T) == typeof(double);
        for (int b = 0; b < numBlocks; b++)
        {
            int start = b * blockSize;
            int end = Math.Min(start + blockSize, n);
            double scale = scales[b];
            int zp = zeroPoints[b];
            if (isDouble)
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstArr.AsSpan()));
                for (int i = start; i < end; i++)
                {
                    double val = Unsafe.Add(ref src, i);
                    double q = Math.Round(val / scale) + zp;
                    if (q < qMin) q = qMin;
                    else if (q > qMax) q = qMax;
                    double dq = (q - zp) * scale;
                    Unsafe.Add(ref dst, i) = blend ? oneMinusAlpha * val + alpha * dq : dq;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstArr.AsSpan()));
                for (int i = start; i < end; i++)
                {
                    double val = Unsafe.Add(ref src, i);
                    double q = Math.Round(val / scale) + zp;
                    if (q < qMin) q = qMin;
                    else if (q > qMax) q = qMax;
                    double dq = (q - zp) * scale;
                    Unsafe.Add(ref dst, i) = (float)(blend ? oneMinusAlpha * val + alpha * dq : dq);
                }
            }
        }
    }

    private static void ComputeGradDirectCpu(
        ReadOnlySpan<T> gradSpan, T[] dstArr, double[] scales, int blockSize, int numBlocks, int n)
    {
        int gLen = gradSpan.Length;
        int limitN = Math.Min(n, gLen);
        bool isDouble = typeof(T) == typeof(double);
        for (int b = 0; b < numBlocks; b++)
        {
            int start = b * blockSize;
            if (start >= limitN) break;
            int end = Math.Min(start + blockSize, limitN);
            double scale = scales[b];
            if (isDouble)
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gradSpan));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstArr.AsSpan()));
                for (int i = start; i < end; i++) Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) * scale;
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gradSpan));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstArr.AsSpan()));
                for (int i = start; i < end; i++) Unsafe.Add(ref dst, i) = (float)(Unsafe.Add(ref src, i) * scale);
            }
        }
    }

    private static void UpdateBlockScalesDirectCpu(
        ReadOnlySpan<T> srcSpan, double[] scales, int blockSize, int numBlocks, double qMax, double minScale, double learningRate)
    {
        int n = srcSpan.Length;
        bool isDouble = typeof(T) == typeof(double);
        double keep = 1.0 - learningRate;
        for (int b = 0; b < numBlocks; b++)
        {
            int start = b * blockSize;
            int end = Math.Min(start + blockSize, n);
            double maxAbs = 0.0;
            if (isDouble)
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                for (int i = start; i < end; i++)
                {
                    double a = Math.Abs(Unsafe.Add(ref src, i));
                    if (a > maxAbs) maxAbs = a;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                for (int i = start; i < end; i++)
                {
                    double a = Math.Abs((double)Unsafe.Add(ref src, i));
                    if (a > maxAbs) maxAbs = a;
                }
            }

            double optimalScale = maxAbs / qMax;
            if (optimalScale < minScale) optimalScale = minScale;
            scales[b] = scales[b] * keep + optimalScale * learningRate;
        }
    }

    /// <summary>
    /// Updates Stage 1 scale-invariant log-scale multipliers (<c>scale = initScale * exp(logMult)</c>) using
    /// the exact chain-rule gradient <c>dL/d(logMult_b) = mean_i(gradOutput[i] * w_q[i])</c> while keeping discrete
    /// codes frozen.
    /// </summary>
    /// <param name="gradOutput">Gradient of the loss with respect to the dequantized weights.</param>
    /// <param name="layerName">Name of the layer.</param>
    /// <param name="learningRate">Learning rate applied to the log-scale multipliers.</param>
    internal void UpdateLogScaleMultipliers(Vector<T> gradOutput, string layerName, double learningRate = 0.01)
    {
        Guard.NotNull(gradOutput);
        if (!_blockStates.TryGetValue(layerName, out var blockState) ||
            blockState.InitialBlockScales.Length == 0 ||
            blockState.LogScaleMultipliers.Length == 0 ||
            blockState.FrozenCodes.Length == 0 ||
            blockState.FrozenCodes.Length != gradOutput.Length)
        {
            return;
        }

        var grad = TransformQuantizationHelper.ToDoubles(gradOutput);
        int n = Math.Min(grad.Length, blockState.FrozenCodes.Length);
        int blockSize = Math.Max(1, blockState.BlockSize);
        int numBlocks = blockState.BlockScales.Length;

        for (int b = 0; b < numBlocks; b++)
        {
            int start = b * blockSize;
            int end = Math.Min(start + blockSize, n);
            if (start >= end) continue;

            double scale = blockState.BlockScales[b];
            int zp = blockState.BlockZeroPoints[b];
            double gradLogMult = 0.0;
            for (int i = start; i < end; i++)
            {
                double dequantized = (blockState.FrozenCodes[i] - zp) * scale;
                gradLogMult += grad[i] * dequantized;
            }

            gradLogMult /= (end - start);
            gradLogMult = MathHelper.Clamp(gradLogMult, -1.0, 1.0);

            double updatedLogMult = MathHelper.Clamp(
                blockState.LogScaleMultipliers[b] - learningRate * gradLogMult,
                -4.0,
                4.0);
            blockState.LogScaleMultipliers[b] = updatedLogMult;
            blockState.BlockScales[b] = MathHelper.Clamp(
                blockState.InitialBlockScales[b] * Math.Exp(updatedLogMult),
                _config.MinScaleFactor,
                _config.MaxScaleFactor);
        }
    }

    /// <summary>
    /// Applies a Stage 2 zero-state trust-region Straight-Through Estimator (STE) update directly to latent weights
    /// without allocating per-weight optimizer moment buffers.
    /// </summary>
    /// <param name="latentWeights">Current full-precision latent weights.</param>
    /// <param name="gradOutput">Gradient of the loss with respect to the dequantized weights.</param>
    /// <param name="layerName">Name of the layer.</param>
    /// <param name="learningRate">Step size for the latent weight update.</param>
    /// <returns>Updated latent weights bounded within the local trust region.</returns>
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

        if (!_blockStates.TryGetValue(layerName, out var blockState) || blockState.FrozenCodes.Length != n
            || !IsCompatible(blockState, n, ResolveLayerBitWidth(layerName)))
        {
            int blockSizeInit = Math.Max(1, _config.GroupSize);
            int numBlocksInit = (n + blockSizeInit - 1) / blockSizeInit;
            blockState = InitializeTwoStageBlockState(TransformQuantizationHelper.ToDoubles(latentWeights), layerName, numBlocksInit, ResolveLayerBitWidth(layerName));
            _blockStates[layerName] = blockState;
        }

        var w = TransformQuantizationHelper.ToDoubles(latentWeights);
        var grad = TransformQuantizationHelper.ToDoubles(gradOutput);
        var updated = new double[n];
        int blockSize = Math.Max(1, blockState.BlockSize);
        int numBlocks = blockState.BlockScales.Length;
        double radius = _config.SteTrustRegionRadius;

        for (int b = 0; b < numBlocks; b++)
        {
            int start = b * blockSize;
            int end = Math.Min(start + blockSize, n);
            // Proportional to the local scale: the scale is floored first, then scaled by the radius.
            double trustBound = radius * Math.Max(blockState.BlockScales[b], _config.MinScaleFactor);

            for (int i = start; i < end; i++)
            {
                double g = i < grad.Length ? grad[i] : 0.0;
                double delta = MathHelper.Clamp(-learningRate * g, -trustBound, trustBound);
                updated[i] = w[i] + delta;
            }
        }

        return TransformQuantizationHelper.FromPadded<T>(updated, n);
    }

    /// <summary>
    /// Computes the block-wise clamp-aware LSQ+ STE gradient, passing gradients unchanged inside each block's
    /// representable quantization box <c>[wMin_b, wMax_b]</c> and attenuating clamped elements by <c>(1 - alpha)</c>.
    /// </summary>
    internal Vector<T> ComputeClampAwareBlockGradient(Vector<T> gradOutput, Vector<T> weights, string layerName)
    {
        Guard.NotNull(gradOutput);
        Guard.NotNull(weights);

        double alpha = AnnealingAlpha;
        if (alpha <= 0.0 || gradOutput.Length != weights.Length
            || !TryGetCompatibleBlockState(layerName, weights.Length, out var blockState))
        {
            return gradOutput;
        }

        int n = weights.Length;
        int blockSize = blockState.BlockSize;
        int numBlocks = blockState.BlockScales.Length;
        int effectiveBitWidth = blockState.BitWidth;
        double qMin = _config.UseSymmetricQuantization ? -(1 << (effectiveBitWidth - 1)) : 0;
        double qMax = _config.UseSymmetricQuantization ? (1 << (effectiveBitWidth - 1)) - 1 : (1 << effectiveBitWidth) - 1;
        double clampedFactor = 1.0 - alpha;

        var wArr = TransformQuantizationHelper.ToDoubles(weights);
        var gArr = TransformQuantizationHelper.ToDoubles(gradOutput);
        var result = new double[n];
        for (int b = 0; b < numBlocks; b++)
        {
            int start = b * blockSize;
            int end = Math.Min(start + blockSize, n);
            if (start >= end) continue;

            double scale = blockState.BlockScales[b];
            int zp = blockState.BlockZeroPoints[b];
            double wMin = (qMin - zp) * scale;
            double wMax = (qMax - zp) * scale;
            double tol = 1e-12 * Math.Max(scale, 1.0);

            for (int i = start; i < end; i++)
            {
                result[i] = (wArr[i] < wMin - tol || wArr[i] > wMax + tol)
                    ? gArr[i] * clampedFactor
                    : gArr[i];
            }
        }

        return TransformQuantizationHelper.FromPadded<T>(result, n);
    }

    /// <summary>
    /// Updates per-block quantization scales using the exact clamp-aware LSQ+ analytical gradient
    /// with per-block Esser et al. gradient scaling <c>1 / sqrt(N_b * qMax)</c> and annealing hardness <c>alpha</c>.
    /// </summary>
    internal void UpdateBlockScalesLsqPlus(
        Vector<T> gradOutput,
        Vector<T> originalWeights,
        string layerName,
        double learningRate = 0.01)
    {
        Guard.NotNull(gradOutput);
        Guard.NotNull(originalWeights);

        double alpha = AnnealingAlpha;
        if (alpha <= 0.0 || gradOutput.Length != originalWeights.Length
            || !TryGetCompatibleBlockState(layerName, originalWeights.Length, out var blockState))
        {
            return;
        }

        int n = originalWeights.Length;
        int blockSize = blockState.BlockSize;
        int numBlocks = blockState.BlockScales.Length;
        int effectiveBitWidth = blockState.BitWidth;
        double qMin = _config.UseSymmetricQuantization ? -(1 << (effectiveBitWidth - 1)) : 0;
        double qMax = _config.UseSymmetricQuantization ? (1 << (effectiveBitWidth - 1)) - 1 : (1 << effectiveBitWidth) - 1;
        double qScaleDenom = Math.Max(1.0, Math.Max(Math.Abs(qMin), Math.Abs(qMax)));

        var wArr = TransformQuantizationHelper.ToDoubles(originalWeights);
        var gArr = TransformQuantizationHelper.ToDoubles(gradOutput);

        for (int b = 0; b < numBlocks; b++)
        {
            int start = b * blockSize;
            int end = Math.Min(start + blockSize, n);
            int count = end - start;
            if (count <= 0) continue;

            double scale = blockState.BlockScales[b];
            if (scale <= 0.0) continue;

            int zp = blockState.BlockZeroPoints[b];
            double gradScale = 1.0 / Math.Sqrt(count * qScaleDenom);
            double gradS = 0.0;

            for (int i = start; i < end; i++)
            {
                double w = wArr[i];
                double g = gArr[i];
                double u = w / scale + zp;

                double dwHatDs;
                if (u < qMin)
                {
                    dwHatDs = qMin - zp;
                }
                else if (u > qMax)
                {
                    dwHatDs = qMax - zp;
                }
                else
                {
                    dwHatDs = Math.Round(u) - u;
                }

                gradS += g * dwHatDs;
            }

            blockState.BlockScales[b] = MathHelper.Clamp(
                scale - learningRate * alpha * gradScale * gradS,
                _config.MinScaleFactor,
                _config.MaxScaleFactor);
        }
    }

    /// <summary>
    /// Projects full-precision shadow weights onto each block's representable quantization box
    /// <c>[(qMin - zp_b) * s_b - margin, (qMax - zp_b) * s_b + margin]</c>.
    /// </summary>
    internal Vector<T> ProjectBlockShadowWeights(Vector<T> shadowWeights, string layerName, double marginSteps = 0.0)
    {
        Guard.NotNull(shadowWeights);
        if (double.IsNaN(marginSteps) || double.IsInfinity(marginSteps) || marginSteps < 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(marginSteps), marginSteps, "Margin steps must be non-negative and finite.");
        }

        int n = shadowWeights.Length;
        if (!TryGetCompatibleBlockState(layerName, n, out var blockState))
        {
            return shadowWeights;
        }

        int blockSize = blockState.BlockSize;
        int numBlocks = blockState.BlockScales.Length;
        int effectiveBitWidth = blockState.BitWidth;
        double qMin = _config.UseSymmetricQuantization ? -(1 << (effectiveBitWidth - 1)) : 0;
        double qMax = _config.UseSymmetricQuantization ? (1 << (effectiveBitWidth - 1)) - 1 : (1 << effectiveBitWidth) - 1;

        var wArr = TransformQuantizationHelper.ToDoubles(shadowWeights);
        var projected = new double[n];
        for (int b = 0; b < numBlocks; b++)
        {
            int start = b * blockSize;
            int end = Math.Min(start + blockSize, n);
            if (start >= end) continue;

            double scale = blockState.BlockScales[b];
            int zp = blockState.BlockZeroPoints[b];
            double margin = marginSteps * scale;
            double wMin = (qMin - zp) * scale - margin;
            double wMax = (qMax - zp) * scale + margin;

            for (int i = start; i < end; i++)
            {
                projected[i] = MathHelper.Clamp(wArr[i], wMin, wMax);
            }
        }

        return TransformQuantizationHelper.FromPadded<T>(projected, n);
    }

    /// <summary>
    /// Computes the block-averaged differentiable discrete code-entropy regularization loss and per-weight gradient.
    /// </summary>
    internal (double Loss, double EntropyBits, double MaxEntropyBits, Vector<T> Gradient) ComputeBlockCodeEntropyRegularization(
        Vector<T> weights,
        string layerName,
        double temperature = 0.5)
    {
        Guard.NotNull(weights);
        int n = weights.Length;
        if (n == 0)
        {
            // Nothing to regularize, and no layout to remember for this layer.
            return (0.0, 0.0, 0.0, weights);
        }

        var blockState = GetOrCreateBlockState(weights, layerName);
        int effectiveBitWidth = blockState.BitWidth;
        double qMin = _config.UseSymmetricQuantization ? -(1 << (effectiveBitWidth - 1)) : 0;
        double qMax = _config.UseSymmetricQuantization ? (1 << (effectiveBitWidth - 1)) - 1 : (1 << effectiveBitWidth) - 1;

        var allWeights = TransformQuantizationHelper.ToDoubles(weights);
        var fullGrad = new double[n];
        double totalLoss = 0.0;
        double totalEntropy = 0.0;
        double maxEntropy = 0.0;
        int activeBlocks = 0;
        int blockSize = blockState.BlockSize;

        for (int b = 0; b < blockState.BlockScales.Length; b++)
        {
            int start = b * blockSize;
            int end = Math.Min(start + blockSize, n);
            int count = end - start;
            if (count <= 0) continue;

            var blockWeights = new double[count];
            Array.Copy(allWeights, start, blockWeights, 0, count);

            var res = QatCodeEntropyRegularizer.ComputeLossAndGradient(
                blockWeights, blockState.BlockScales[b], blockState.BlockZeroPoints[b], qMin, qMax, temperature);
            totalLoss += res.Loss;
            totalEntropy += res.EntropyBits;
            maxEntropy = res.MaxEntropyBits;
            activeBlocks++;

            for (int i = 0; i < count; i++)
            {
                fullGrad[start + i] = res.Gradient[i];
            }
        }

        if (activeBlocks > 0)
        {
            double invBlocks = 1.0 / activeBlocks;
            totalLoss *= invBlocks;
            totalEntropy *= invBlocks;
            for (int i = 0; i < n; i++)
            {
                fullGrad[i] *= invBlocks;
            }
        }

        return (totalLoss, totalEntropy, maxEntropy, TransformQuantizationHelper.FromPadded<T>(fullGrad, n));
    }

    /// <summary>
    /// Executes one complete block-wise clamp-aware LSQ+ STE step with optional differentiable code-entropy
    /// regularization and per-step block shadow weight projection.
    /// </summary>
    internal Vector<T> ApplyClampAwareLsqBlockStep(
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

        int n = shadowWeights.Length;
        if (n == 0)
        {
            return shadowWeights;
        }

        GetOrCreateBlockState(shadowWeights, layerName);

        var weightGrad = ComputeClampAwareBlockGradient(gradOutput, shadowWeights, layerName);

        Vector<T>? entropyGrad = null;
        if (entropyWeight > 0.0)
        {
            var (_, _, _, eGrad) = ComputeBlockCodeEntropyRegularization(shadowWeights, layerName, entropyTemperature);
            entropyGrad = eGrad;
        }

        if (scaleLearningRate > 0.0)
        {
            UpdateBlockScalesLsqPlus(gradOutput, shadowWeights, layerName, scaleLearningRate);
        }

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

        // Projection belongs to quantized training: at alpha == 0 the forward pass uses the shadow weights themselves,
        // so nothing bounds them to the quantization range.
        bool project = projectShadowWeights && AnnealingAlpha > 0.0;
        return project ? ProjectBlockShadowWeights(updatedVector, layerName) : updatedVector;
    }

    /// <summary>
    /// Gets memory usage estimate for current configuration.
    /// </summary>
    /// <param name="parameterCount">Total number of parameters</param>
    /// <returns>Estimated memory in bytes</returns>
    public long EstimateMemoryUsage(long parameterCount)
    {
        int blockSize = _config.GroupSize;
        long numBlocks = (parameterCount + blockSize - 1) / blockSize;

        // Memory for block scales and zero points
        long scaleMemory = numBlocks * sizeof(double);
        long zpMemory = numBlocks * sizeof(int);

        // Memory for quantized weights (in bits)
        long weightMemory = (parameterCount * (long)_currentBitWidth + 7) / 8;

        // Overhead for state tracking
        long overhead = numBlocks * 32; // Approximate per-block overhead

        return scaleMemory + zpMemory + weightMemory + overhead;
    }

    /// <summary>
    /// Updates progressive quantization schedule.
    /// </summary>
    private void UpdateProgressiveQuantization()
    {
        if (_currentEpoch < _config.QATWarmupEpochs)
        {
            // During warmup, use full precision
            _currentBitWidth = 32;
            _progressiveProgress = 0.0;
            return;
        }

        // Linear schedule from high precision to target bit width
        int qatEpochs = _totalEpochs - _config.QATWarmupEpochs;
        int currentQatEpoch = _currentEpoch - _config.QATWarmupEpochs;

        if (qatEpochs <= 0)
        {
            _currentBitWidth = _config.EffectiveBitWidth;
            _progressiveProgress = 1.0;
            return;
        }

        double startBitWidth = Math.Min(16, _config.EffectiveBitWidth * 2);
        double endBitWidth = _config.EffectiveBitWidth;

        double progress = (double)currentQatEpoch / qatEpochs;
        progress = Math.Min(1.0, Math.Max(0.0, progress));
        _progressiveProgress = progress;

        // Smooth transition
        _currentBitWidth = startBitWidth + (endBitWidth - startBitWidth) * progress;
        _currentBitWidth = Math.Max(_config.EffectiveBitWidth, _currentBitWidth);
    }

    /// <summary>
    /// Initializes block quantization state for a layer.
    /// </summary>
    private BlockQuantizationState InitializeBlockState(Vector<T> weights, string layerName, int numBlocks, int effectiveBitWidth)
    {
        int n = weights.Length;
        int blockSize = Math.Max(1, _config.GroupSize);
        var values = TransformQuantizationHelper.ToDoubles(weights);

        var blockScales = new double[numBlocks];
        var blockZeroPoints = new int[numBlocks];

        for (int b = 0; b < numBlocks; b++)
        {
            int start = b * blockSize;
            int end = Math.Min(start + blockSize, n);

            double maxAbs = 0;
            double minVal = double.MaxValue;
            double maxVal = double.MinValue;

            for (int i = start; i < end; i++)
            {
                double val = values[i];
                maxAbs = Math.Max(maxAbs, Math.Abs(val));
                minVal = Math.Min(minVal, val);
                maxVal = Math.Max(maxVal, val);
            }

            var (scale, zeroPoint) = ComputeQuantizationParameters(
                maxAbs, minVal, maxVal, effectiveBitWidth,
                _config.MinScaleFactor, _config.UseSymmetricQuantization);
            blockScales[b] = scale;
            blockZeroPoints[b] = zeroPoint;
        }

        return new BlockQuantizationState
        {
            LayerName = layerName,
            BlockScales = blockScales,
            BlockZeroPoints = blockZeroPoints,
            BlockSize = blockSize,
            BitWidth = effectiveBitWidth
        };
    }

    /// <summary>
    /// The width <paramref name="layerName"/> trains at now: its own width (a width set for it, its
    /// <see cref="QuantizationConfiguration.CustomLayerParams"/> entry, or the configured width) and, outside the
    /// two-stage method, the progressive schedule that starts at twice that width (capped at 16 bits) and narrows to it.
    /// </summary>
    private int ResolveTrainingBitWidth(string layerName)
    {
        int target = ResolveLayerBitWidth(layerName);
        if (_config.EnableTwoStageScaleInvariantSte)
        {
            return target;
        }

        double start = Math.Min(16, target * 2);
        double width = start + (target - start) * _progressiveProgress;
        return Math.Max(2, Math.Min(16, (int)Math.Round(Math.Max(target, width))));
    }

    /// <summary>
    /// Whether <paramref name="state"/> describes a vector of <paramref name="length"/> weights quantized at
    /// <paramref name="bitWidth"/> with the configured block size (and, for the two-stage method, holds a frozen code
    /// for every weight).
    /// </summary>
    private bool IsCompatible(BlockQuantizationState state, int length, int bitWidth)
    {
        int blockSize = Math.Max(1, _config.GroupSize);
        if (length <= 0 || state.BlockSize != blockSize || state.BitWidth != bitWidth
            || state.BlockScales.Length != (length + blockSize - 1) / blockSize
            || state.BlockZeroPoints.Length != state.BlockScales.Length)
        {
            return false;
        }

        return !_config.EnableTwoStageScaleInvariantSte
            || (state.FrozenCodes.Length == length && state.InitialBlockScales.Length == state.BlockScales.Length);
    }

    /// <summary>
    /// The layer's block state when it covers a vector of <paramref name="length"/> weights at the layer's current
    /// width; <c>false</c> when the layer has none or it was built for another layout or width.
    /// </summary>
    private bool TryGetCompatibleBlockState(string layerName, int length, out BlockQuantizationState state)
    {
        if (_blockStates.TryGetValue(layerName, out var existing) && IsCompatible(existing, length, ResolveTrainingBitWidth(layerName)))
        {
            state = existing;
            return true;
        }

        state = null!;
        return false;
    }

    /// <summary>
    /// The layer's block state for <paramref name="weights"/>, kept (with its learned scales) while it matches the
    /// vector's layout and the layer's current width, and rebuilt from <paramref name="weights"/> otherwise.
    /// </summary>
    private BlockQuantizationState GetOrCreateBlockState(Vector<T> weights, string layerName)
    {
        int n = weights.Length;
        if (TryGetCompatibleBlockState(layerName, n, out var state))
        {
            return state;
        }

        int bitWidth = ResolveTrainingBitWidth(layerName);
        int blockSize = Math.Max(1, _config.GroupSize);
        int numBlocks = (n + blockSize - 1) / blockSize;
        state = _config.EnableTwoStageScaleInvariantSte
            ? InitializeTwoStageBlockState(TransformQuantizationHelper.ToDoubles(weights), layerName, numBlocks, bitWidth)
            : InitializeBlockState(weights, layerName, numBlocks, bitWidth);
        _blockStates[layerName] = state;
        return state;
    }

    private int ResolveLayerBitWidth(string layerName)
    {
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

    private Vector<T> ApplyTwoStageBlockQuantization(Vector<T> weights, string layerName)
    {
        int n = weights.Length;
        if (n == 0)
        {
            return weights;
        }

        var blockState = GetOrCreateBlockState(weights, layerName);
        int blockSize = blockState.BlockSize;
        int numBlocks = blockState.BlockScales.Length;
        int bitWidth = blockState.BitWidth;
        var w = TransformQuantizationHelper.ToDoubles(weights);

        double qMin = _config.UseSymmetricQuantization ? -(1 << (bitWidth - 1)) : 0;
        double qMax = _config.UseSymmetricQuantization ? (1 << (bitWidth - 1)) - 1 : (1 << bitWidth) - 1;

        if (_currentQatStage == 1)
        {
            // Stage 1: scale-invariant multiplicative scaling with frozen discrete codes.
            // At step 0, LogScaleMultipliers[b] == 0 so BlockScales[b] == InitialBlockScales[b] (exact identity).
            for (int b = 0; b < numBlocks; b++)
            {
                blockState.BlockScales[b] = MathHelper.Clamp(
                    blockState.InitialBlockScales[b] * Math.Exp(blockState.LogScaleMultipliers[b]),
                    _config.MinScaleFactor,
                    _config.MaxScaleFactor);
            }
        }
        else
        {
            // Stage 2: periodic discrete code re-quantization every SteRequantizeInterval steps.
            int interval = Math.Max(1, _config.SteRequantizeInterval);
            if (blockState.StepCount % interval == 0)
            {
                for (int b = 0; b < numBlocks; b++)
                {
                    int start = b * blockSize;
                    int end = Math.Min(start + blockSize, n);
                    double scale = blockState.BlockScales[b];
                    int zp = blockState.BlockZeroPoints[b];

                    double wq = 0.0;
                    double qq = 0.0;
                    for (int i = start; i < end; i++)
                    {
                        int q = (int)MathHelper.Clamp(Math.Round(w[i] / scale) + zp, qMin, qMax);
                        blockState.FrozenCodes[i] = q;
                        double centered = q - zp;
                        wq += w[i] * centered;
                        qq += centered * centered;
                    }

                    if (qq > 0.0 && wq > 0.0)
                    {
                        double refitScale = MathHelper.Clamp(wq / qq, _config.MinScaleFactor, _config.MaxScaleFactor);
                        double initScale = Math.Max(blockState.InitialBlockScales[b], _config.MinScaleFactor);
                        double logMult = MathHelper.Clamp(Math.Log(refitScale / initScale), -4.0, 4.0);
                        blockState.LogScaleMultipliers[b] = logMult;
                        blockState.BlockScales[b] = MathHelper.Clamp(
                            initScale * Math.Exp(logMult),
                            _config.MinScaleFactor,
                            _config.MaxScaleFactor);
                    }
                }

                blockState.RequantizeCount++;
            }

            blockState.StepCount++;
        }

        var result = new double[n];
        for (int b = 0; b < numBlocks; b++)
        {
            int start = b * blockSize;
            int end = Math.Min(start + blockSize, n);
            double scale = blockState.BlockScales[b];
            int zp = blockState.BlockZeroPoints[b];
            for (int i = start; i < end; i++)
            {
                result[i] = (blockState.FrozenCodes[i] - zp) * scale;
            }
        }

        return TransformQuantizationHelper.FromPadded<T>(result, n);
    }

    private BlockQuantizationState InitializeTwoStageBlockState(double[] weights, string layerName, int numBlocks, int bitWidth)
    {
        int n = weights.Length;
        int blockSize = Math.Max(1, _config.GroupSize);
        var initialScales = new double[numBlocks];
        var blockScales = new double[numBlocks];
        var logMultipliers = new double[numBlocks];
        var blockZeroPoints = new int[numBlocks];
        var frozenCodes = new int[n];

        double qMin = _config.UseSymmetricQuantization ? -(1 << (bitWidth - 1)) : 0;
        double qMax = _config.UseSymmetricQuantization ? (1 << (bitWidth - 1)) - 1 : (1 << bitWidth) - 1;

        for (int b = 0; b < numBlocks; b++)
        {
            int start = b * blockSize;
            int end = Math.Min(start + blockSize, n);

            double maxAbs = 0.0;
            double minVal = double.MaxValue;
            double maxVal = double.MinValue;
            for (int i = start; i < end; i++)
            {
                double v = weights[i];
                maxAbs = Math.Max(maxAbs, Math.Abs(v));
                minVal = Math.Min(minVal, v);
                maxVal = Math.Max(maxVal, v);
            }

            var (scale, zeroPoint) = ComputeQuantizationParameters(
                maxAbs, minVal, maxVal, bitWidth,
                _config.MinScaleFactor, _config.UseSymmetricQuantization);

            scale = MathHelper.Clamp(scale, _config.MinScaleFactor, _config.MaxScaleFactor);
            initialScales[b] = scale;
            blockScales[b] = scale;
            logMultipliers[b] = 0.0;
            blockZeroPoints[b] = zeroPoint;

            for (int i = start; i < end; i++)
            {
                frozenCodes[i] = (int)MathHelper.Clamp(Math.Round(weights[i] / scale) + zeroPoint, qMin, qMax);
            }
        }

        return new BlockQuantizationState
        {
            LayerName = layerName,
            InitialBlockScales = initialScales,
            BlockScales = blockScales,
            LogScaleMultipliers = logMultipliers,
            BlockZeroPoints = blockZeroPoints,
            FrozenCodes = frozenCodes,
            BlockSize = blockSize,
            BitWidth = bitWidth,
            StepCount = 0,
            RequantizeCount = 0
        };
    }

    private Vector<T> ComputeTwoStageSteGradient(Vector<T> gradOutput, Vector<T> weights, string layerName)
    {
        int n = weights.Length;
        if (_currentQatStage == 1)
        {
            // Stage 1 freezes discrete codes; only log-scale multipliers are trained.
            return TransformQuantizationHelper.FromPadded<T>(new double[n], n);
        }

        if (gradOutput.Length != n || !TryGetCompatibleBlockState(layerName, n, out var blockState))
        {
            return gradOutput;
        }

        var grad = TransformQuantizationHelper.ToDoubles(gradOutput);
        var result = new double[n];
        int blockSize = blockState.BlockSize;
        int numBlocks = blockState.BlockScales.Length;
        double radius = _config.SteTrustRegionRadius;

        for (int b = 0; b < numBlocks; b++)
        {
            int start = b * blockSize;
            int end = Math.Min(start + blockSize, n);
            // Proportional to the local scale: the scale is floored first, then scaled by the radius.
            double trustBound = radius * Math.Max(blockState.BlockScales[b], _config.MinScaleFactor);

            for (int i = start; i < end; i++)
            {
                double g = i < grad.Length ? grad[i] : 0.0;
                result[i] = MathHelper.Clamp(g, -trustBound, trustBound);
            }
        }

        return TransformQuantizationHelper.FromPadded<T>(result, n);
    }
}

/// <summary>
/// Stores block-wise quantization state for efficient QAT.
/// </summary>
public class BlockQuantizationState
{
    /// <summary>
    /// Name of the layer.
    /// </summary>
    public string LayerName { get; set; } = string.Empty;

    /// <summary>
    /// Initial scale factors captured at initialization for scale-invariant multiplicative parameterization.
    /// </summary>
    internal double[] InitialBlockScales { get; set; } = Array.Empty<double>();

    /// <summary>
    /// Scale factors for each block.
    /// </summary>
    public double[] BlockScales { get; set; } = Array.Empty<double>();

    /// <summary>
    /// Multiplicative log-scale parameters (<c>BlockScales[b] = InitialBlockScales[b] * exp(LogScaleMultipliers[b])</c>).
    /// Initialized to zero so step 0 is an exact identity.
    /// </summary>
    internal double[] LogScaleMultipliers { get; set; } = Array.Empty<double>();

    /// <summary>
    /// Zero points for each block.
    /// </summary>
    public int[] BlockZeroPoints { get; set; } = Array.Empty<int>();

    /// <summary>
    /// Discrete integer codes kept frozen during Stage 1 and periodically refreshed during Stage 2.
    /// </summary>
    internal int[] FrozenCodes { get; set; } = Array.Empty<int>();

    /// <summary>
    /// Size of each block.
    /// </summary>
    public int BlockSize { get; set; }

    /// <summary>
    /// Bit width the block scales and zero points were fit for.
    /// </summary>
    internal int BitWidth { get; set; }

    /// <summary>
    /// Number of Stage 2 forward steps elapsed for this layer.
    /// </summary>
    internal int StepCount { get; set; }

    /// <summary>
    /// Number of discrete code re-quantizations performed during Stage 2 for this layer.
    /// </summary>
    internal int RequantizeCount { get; set; }
}

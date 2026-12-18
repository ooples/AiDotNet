using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Deployment.Optimization.Quantization.Calibration;

/// <summary>
/// Holds activation statistics collected during calibration forward passes.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> When quantizing a model, we need to know the typical range of values
/// that flow through each layer during inference. This class stores those statistics, such as the
/// minimum, maximum, mean, and standard deviation of activations.</para>
///
/// <para><b>Why This Matters:</b></para>
/// <list type="bullet">
/// <item><description>AWQ needs activation magnitudes to identify important weights</description></item>
/// <item><description>SmoothQuant needs activation ranges to balance quantization difficulty</description></item>
/// <item><description>GPTQ uses activation statistics to minimize reconstruction error</description></item>
/// </list>
///
/// <para><b>Usage:</b> These statistics are collected by running calibration data through the model
/// and observing the intermediate activations at each layer.</para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations</typeparam>
public class ActivationStatistics<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Per-layer activation statistics. Key is layer name, value is statistics for that layer.
    /// </summary>
    public Dictionary<string, LayerActivationStats<T>> LayerStats { get; } = new();

    /// <summary>
    /// Per-layer activation statistics indexed by <see cref="LayerInfo{T}.Index"/>.
    /// Used internally for per-layer full-Hessian GPTQ calibration where multiple layers can share a name.
    /// </summary>
    internal Dictionary<int, LayerActivationStats<T>> LayerStatsByIndex { get; } = new();

    /// <summary>
    /// Global (flattened) activation magnitudes across all layers, normalized to [0,1].
    /// Used by AWQ for importance scoring.
    /// </summary>
    public double[]? GlobalActivationMagnitudes { get; set; }

    /// <summary>
    /// Global maximum absolute activation values per parameter position.
    /// Used by SmoothQuant for smoothing factor computation.
    /// </summary>
    public double[]? GlobalMaxAbsActivations { get; set; }

    /// <summary>
    /// Number of calibration samples processed.
    /// </summary>
    public int SampleCount { get; set; }

    /// <summary>
    /// Whether the statistics were collected from actual forward passes (true)
    /// or estimated from parameter magnitudes (false).
    /// </summary>
    public bool IsFromRealForwardPasses { get; set; }

    /// <summary>
    /// Warnings generated during calibration (e.g., high failure rate).
    /// </summary>
    public List<string> CalibrationWarnings { get; } = new();
}

/// <summary>
/// Activation statistics for a single layer.
/// </summary>
/// <typeparam name="T">The numeric type for calculations</typeparam>
public class LayerActivationStats<T>
{
    /// <summary>
    /// Layer name or identifier.
    /// </summary>
    public string LayerName { get; set; } = string.Empty;

    /// <summary>
    /// Minimum activation value observed.
    /// </summary>
    public double MinValue { get; set; } = double.MaxValue;

    /// <summary>
    /// Maximum activation value observed.
    /// </summary>
    public double MaxValue { get; set; } = double.MinValue;

    /// <summary>
    /// Maximum absolute activation value observed.
    /// </summary>
    public double MaxAbsValue { get; set; }

    /// <summary>
    /// Running mean of activation values.
    /// </summary>
    public double Mean { get; set; }

    /// <summary>
    /// Running variance of activation values (for standard deviation).
    /// </summary>
    public double Variance { get; set; }

    /// <summary>
    /// Per-channel maximum absolute values (for per-channel quantization).
    /// </summary>
    public double[]? PerChannelMaxAbs { get; set; }

    /// <summary>
    /// Number of samples accumulated.
    /// </summary>
    public int SampleCount { get; set; }

    /// <summary>
    /// Updates statistics with a new batch of activations.
    /// </summary>
    /// <param name="activations">Tensor of activations from forward pass</param>
    public void Update(Tensor<T> activations)
    {
        if (AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            UpdateDirectCpu(activations.Data.Span, activations._shape);
            return;
        }

        var values = ConversionsHelper.ToDoubles<T>(activations.Data.Span);
        int n = values.Length;

        for (int i = 0; i < n; i++)
        {
            double val = values[i];
            double absVal = Math.Abs(val);

            MinValue = Math.Min(MinValue, val);
            MaxValue = Math.Max(MaxValue, val);
            MaxAbsValue = Math.Max(MaxAbsValue, absVal);

            // Welford's online algorithm for mean/variance
            SampleCount++;
            double delta = val - Mean;
            Mean += delta / SampleCount;
            double delta2 = val - Mean;
            Variance += delta * delta2;
        }

        // Update per-channel max abs (assume last dimension is channels)
        UpdatePerChannelStats(activations);
    }

    /// <summary>
    /// Updates per-channel maximum absolute values.
    /// </summary>
    private void UpdatePerChannelStats(Tensor<T> activations)
    {
        var shape = activations._shape;
        if (shape.Length < 2) return;

        int numChannels = shape[^1]; // Last dimension is typically channels
        var values = ConversionsHelper.ToDoubles<T>(activations.Data.Span);

        if (PerChannelMaxAbs == null || PerChannelMaxAbs.Length != numChannels)
        {
            PerChannelMaxAbs = new double[numChannels];
        }

        for (int i = 0; i < values.Length; i++)
        {
            int channel = i % numChannels;
            double absVal = Math.Abs(values[i]);
            PerChannelMaxAbs[channel] = Math.Max(PerChannelMaxAbs[channel], absVal);
        }
    }

    /// <summary>
    /// Maximum input feature width for which a full <c>inF x inF</c> input Gram matrix is accumulated.
    /// Layers wider than this fall back safely to diagonal Hessian approximation to bound calibration memory.
    /// </summary>
    internal const int MaxFullHessianFeatures = 4096;

    /// <summary>
    /// Layer index in <see cref="ILayeredModel{T}.GetAllLayerInfo"/>, or -1 if unindexed.
    /// </summary>
    internal int LayerIndex { get; set; } = -1;

    /// <summary>
    /// Running upper-triangular sum of <c>X^T X</c> over observed layer inputs, stored row-major as <c>[inF, inF]</c>.
    /// </summary>
    internal double[]? InputHessianSum { get; private set; }

    /// <summary>
    /// Input feature dimension of <see cref="InputHessianSum"/>.
    /// </summary>
    internal int InputFeatureCount { get; private set; }

    /// <summary>
    /// Total number of input rows (samples * sequence positions) accumulated into <see cref="InputHessianSum"/>.
    /// </summary>
    internal long InputRowCount { get; private set; }

    /// <summary>
    /// Streams a batch of layer inputs into the running Gram matrix <c>sum(X^T X)</c> without caching activations.
    /// </summary>
    internal void AccumulateInputGram(Tensor<T> layerInput)
    {
        if (layerInput is null) return;

        var shape = layerInput._shape;
        if (shape.Length == 0) return;

        int inF = shape[shape.Length - 1];
        if (inF <= 0 || inF > MaxFullHessianFeatures) return;

        var doubleTensor = layerInput as Tensor<double> ?? layerInput.Cast<double>();
        var dataSpan = doubleTensor.Data.Span;
        if (dataSpan.Length == 0 || dataSpan.Length % inF != 0) return;

        int rows = dataSpan.Length / inF;
        if (InputHessianSum is null)
        {
            InputHessianSum = new double[inF * inF];
            InputFeatureCount = inF;
        }
        else if (InputFeatureCount != inF)
        {
            return;
        }

        double[] hessianSum = InputHessianSum;

        for (int r = 0; r < rows; r++)
        {
            int rowBase = r * inF;
            for (int i = 0; i < inF; i++)
            {
                double xi = dataSpan[rowBase + i];
                if (xi == 0.0) continue;

                int hRow = i * inF;
                for (int j = i; j < inF; j++)
                {
                    hessianSum[hRow + j] += xi * dataSpan[rowBase + j];
                }
            }
        }

        InputRowCount += rows;
    }

    /// <summary>
    /// Materializes the symmetric normalized GPTQ Hessian <c>H = (2 / N) * sum(X^T X)</c>, or <c>null</c> if none was accumulated.
    /// </summary>
    internal double[]? BuildNormalizedInputHessian()
    {
        if (InputHessianSum is null || InputRowCount <= 0 || InputFeatureCount <= 0)
        {
            return null;
        }

        int inF = InputFeatureCount;
        var hessian = new double[inF * inF];
        double scale = 2.0 / InputRowCount;
        double[] sum = InputHessianSum;

        for (int i = 0; i < inF; i++)
        {
            int rowBase = i * inF;
            hessian[rowBase + i] = sum[rowBase + i] * scale;
            for (int j = i + 1; j < inF; j++)
            {
                double val = sum[rowBase + j] * scale;
                hessian[rowBase + j] = val;
                hessian[j * inF + i] = val;
            }
        }

        // A non-finite Hessian (an input whose Gram sum overflowed, or a NaN or infinite activation) cannot be
        // factored; returning none keeps the layer on the diagonal fallback instead of exhausting the Cholesky retries.
        for (int i = 0; i < hessian.Length; i++)
        {
            if (double.IsNaN(hessian[i]) || double.IsInfinity(hessian[i]))
            {
                return null;
            }
        }

        return hessian;
    }

    /// <summary>
    /// Gets the standard deviation of activations.
    /// </summary>
    public double StandardDeviation => SampleCount > 1 ? Math.Sqrt(Variance / (SampleCount - 1)) : 0;

    private void UpdateDirectCpu(ReadOnlySpan<T> dataSpan, int[] shape)
    {
        int n = dataSpan.Length;
        double min = MinValue;
        double max = MaxValue;
        double maxAbs = MaxAbsValue;
        int count = SampleCount;
        double mean = Mean;
        double variance = Variance;

        double[]? perCh = null;
        int numChannels = 0;
        if (shape.Length >= 2)
        {
            numChannels = shape[shape.Length - 1];
            if (PerChannelMaxAbs is null || PerChannelMaxAbs.Length != numChannels)
            {
                PerChannelMaxAbs = new double[numChannels];
            }

            perCh = PerChannelMaxAbs;
        }

        if (typeof(T) == typeof(double))
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
            for (int i = 0; i < n; i++)
            {
                double val = Unsafe.Add(ref src, i);
                double absVal = Math.Abs(val);
                if (val < min) min = val;
                if (val > max) max = val;
                if (absVal > maxAbs) maxAbs = absVal;

                count++;
                double delta = val - mean;
                mean += delta / count;
                variance += delta * (val - mean);
            }

            if (perCh is not null && numChannels > 0)
            {
                ref double chRef = ref MemoryMarshal.GetReference(perCh.AsSpan());
                int rows = n / numChannels;
                for (int r = 0; r < rows; r++)
                {
                    int baseOff = r * numChannels;
                    for (int c = 0; c < numChannels; c++)
                    {
                        double absVal = Math.Abs(Unsafe.Add(ref src, baseOff + c));
                        if (absVal > Unsafe.Add(ref chRef, c)) Unsafe.Add(ref chRef, c) = absVal;
                    }
                }
            }
        }
        else
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
            for (int i = 0; i < n; i++)
            {
                double val = Unsafe.Add(ref src, i);
                double absVal = Math.Abs(val);
                if (val < min) min = val;
                if (val > max) max = val;
                if (absVal > maxAbs) maxAbs = absVal;

                count++;
                double delta = val - mean;
                mean += delta / count;
                variance += delta * (val - mean);
            }

            if (perCh is not null && numChannels > 0)
            {
                ref double chRef = ref MemoryMarshal.GetReference(perCh.AsSpan());
                int rows = n / numChannels;
                for (int r = 0; r < rows; r++)
                {
                    int baseOff = r * numChannels;
                    for (int c = 0; c < numChannels; c++)
                    {
                        double absVal = Math.Abs((double)Unsafe.Add(ref src, baseOff + c));
                        if (absVal > Unsafe.Add(ref chRef, c)) Unsafe.Add(ref chRef, c) = absVal;
                    }
                }
            }
        }

        MinValue = min;
        MaxValue = max;
        MaxAbsValue = maxAbs;
        SampleCount = count;
        Mean = mean;
        Variance = variance;
    }
}

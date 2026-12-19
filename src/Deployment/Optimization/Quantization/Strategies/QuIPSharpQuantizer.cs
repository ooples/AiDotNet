using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Deployment.Optimization.Quantization.Strategies;

/// <summary>
/// QuIP# (Quantization with Incoherence Processing Sharp) quantizer for extreme 2-bit quantization.
/// Uses Hadamard transforms for incoherence and lattice-based codebooks for optimal quantization.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> QuIP# achieves incredibly aggressive 2-bit quantization
/// (just 4 possible values per weight!) while maintaining reasonable accuracy. It uses
/// mathematical transformations to spread information more evenly before quantization.</para>
///
/// <para><b>How It Works:</b></para>
/// <list type="number">
/// <item><description>Apply Hadamard transform to create incoherence (spread outliers)</description></item>
/// <item><description>Use E8 lattice codebook for optimal 2-bit quantization</description></item>
/// <item><description>Apply inverse Hadamard transform during inference</description></item>
/// </list>
///
/// <para><b>Key Features:</b></para>
/// <list type="bullet">
/// <item><description>16x compression ratio (2-bit vs 32-bit)</description></item>
/// <item><description>Hadamard transforms are multiplication-free (just +/- operations)</description></item>
/// <item><description>Lattice codebooks provide optimal quantization grids</description></item>
/// <item><description>Group-wise quantization with small group sizes (8-16)</description></item>
/// </list>
///
/// <para><b>Reference:</b> Tseng et al., "QuIP#: Even Better LLM Quantization with Hadamard
/// Incoherence and Lattice Codebooks" (2024)</para>
/// </remarks>
/// <typeparam name="T">The numeric type used in the model</typeparam>
/// <typeparam name="TInput">The input type for the model</typeparam>
/// <typeparam name="TOutput">The output type for the model</typeparam>
public class QuIPSharpQuantizer<T, TInput, TOutput> : IQuantizer<T, TInput, TOutput>
{
    private readonly QuantizationConfiguration _config;
    private readonly Dictionary<string, double> _scaleFactors = new();
    private readonly int _groupSize;

    // Pre-computed Hadamard matrices for common sizes
    private static readonly Dictionary<int, double[,]> HadamardCache = new();

    // E8 lattice codebook values for 2-bit quantization (4 levels)
    private static readonly double[] LatticeCodebook2Bit = { -1.0, -0.333, 0.333, 1.0 };

    /// <inheritdoc/>
    public QuantizationMode Mode => _config.Mode;

    /// <inheritdoc/>
    public int BitWidth => 2; // QuIP# is specifically designed for 2-bit

    /// <inheritdoc />
    public QuantizationConfiguration Configuration => _config;

    /// <summary>
    /// Gets whether the quantizer has been calibrated.
    /// </summary>
    public bool IsCalibrated { get; private set; }

    /// <summary>
    /// Initializes a new instance of the QuIPSharpQuantizer.
    /// </summary>
    /// <param name="config">Quantization configuration</param>
    /// <param name="groupSize">Group size for vector quantization (default: 8)</param>
    public QuIPSharpQuantizer(QuantizationConfiguration? config = null, int groupSize = 8)
    {
        _config = config ?? new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int8,
            Strategy = QuantizationStrategy.QuIPSharp,
            TargetBitWidth = 2,
            Granularity = QuantizationGranularity.PerGroup,
            GroupSize = groupSize,
            UseSymmetricQuantization = true
        };

        if (_config.Strategy != QuantizationStrategy.QuIPSharp)
        {
            _config.Strategy = QuantizationStrategy.QuIPSharp;
        }

        _groupSize = Math.Max(4, groupSize);
    }

    /// <inheritdoc/>
    public IFullModel<T, TInput, TOutput> Quantize(IFullModel<T, TInput, TOutput> model, QuantizationConfiguration config)
    {
        if (model == null) throw new ArgumentNullException(nameof(model));

        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();
        var quantizedParams = QuantizeWithQuIPSharp(parameters);

        return InterfaceGuard.Parameterizable(model).WithParameters(quantizedParams);
    }

    /// <inheritdoc/>
    public void Calibrate(IFullModel<T, TInput, TOutput> model, IEnumerable<TInput> calibrationData)
    {
        if (model == null) throw new ArgumentNullException(nameof(model));
        if (calibrationData == null) throw new ArgumentNullException(nameof(calibrationData));

        var dataList = calibrationData.ToList();
        if (dataList.Count == 0)
        {
            throw new ArgumentException("Calibration data cannot be empty", nameof(calibrationData));
        }

        // Compute scale factors from model parameters
        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();
        ComputeScaleFactors(parameters);

        IsCalibrated = true;
    }

    /// <inheritdoc/>
    public double GetScaleFactor(string layerName)
    {
        return _scaleFactors.TryGetValue(layerName, out var scale) ? scale :
               _scaleFactors.TryGetValue("global", out var globalScale) ? globalScale : 1.0;
    }

    /// <inheritdoc/>
    public int GetZeroPoint(string layerName)
    {
        return 0; // QuIP# uses symmetric quantization
    }

    /// <summary>
    /// Applies QuIP# quantization to parameters.
    /// </summary>
    private Vector<T> QuantizeWithQuIPSharp(Vector<T> parameters)
    {
        int n = parameters.Length;

        if (n > 0
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var directResult = new T[n];
            QuantizeWithQuIPSharpDirectCpu(parameters.AsSpan(), directResult);
            return new Vector<T>(directResult);
        }

        var result = new double[n];
        var sourceValues = ConversionsHelper.ToDoubles<T>(parameters.AsSpan());

        // Process in groups
        int numGroups = (n + _groupSize - 1) / _groupSize;

        for (int g = 0; g < numGroups; g++)
        {
            int start = g * _groupSize;
            int end = Math.Min(start + _groupSize, n);
            int groupLen = end - start;

            // Extract group
            var group = new double[groupLen];
            for (int i = 0; i < groupLen; i++)
            {
                group[i] = sourceValues[start + i];
            }

            // Step 1: Apply Hadamard transform for incoherence
            var hadamardSize = NextPowerOfTwo(groupLen);
            var paddedGroup = new double[hadamardSize];
            Array.Copy(group, paddedGroup, groupLen);
            var transformed = ApplyHadamard(paddedGroup);

            // Step 2: Compute scale for this group
            double maxAbs = 0;
            for (int i = 0; i < hadamardSize; i++)
            {
                maxAbs = Math.Max(maxAbs, Math.Abs(transformed[i]));
            }
            double scale = maxAbs > 0 ? maxAbs : 1.0;
            _scaleFactors[$"group_{g}"] = scale;

            // Step 3: Quantize using lattice codebook (2-bit = 4 levels)
            var quantized = new double[hadamardSize];
            for (int i = 0; i < hadamardSize; i++)
            {
                double normalized = transformed[i] / scale;
                quantized[i] = FindNearestCodebookValue(normalized) * scale;
            }

            // Step 4: Apply inverse Hadamard transform
            var dequantized = ApplyHadamard(quantized); // Hadamard is self-inverse (up to scaling)
            for (int i = 0; i < hadamardSize; i++)
            {
                dequantized[i] /= hadamardSize; // Normalize
            }

            // Store results
            for (int i = 0; i < groupLen; i++)
            {
                result[start + i] = dequantized[i];
            }
        }

        // One bulk conversion: the same value per element as NumOps.FromDouble.
        return new Vector<T>(ConversionsHelper.FromDoubles<T>(result));
    }

    /// <summary>
    /// Finds the nearest codebook value for 2-bit quantization.
    /// </summary>
    private double FindNearestCodebookValue(double value)
    {
        double bestValue = LatticeCodebook2Bit[0];
        double bestDistance = Math.Abs(value - bestValue);

        for (int i = 1; i < LatticeCodebook2Bit.Length; i++)
        {
            double distance = Math.Abs(value - LatticeCodebook2Bit[i]);
            if (distance < bestDistance)
            {
                bestDistance = distance;
                bestValue = LatticeCodebook2Bit[i];
            }
        }

        return bestValue;
    }

    /// <summary>
    /// Applies the Walsh-Hadamard transform (multiplication-free).
    /// </summary>
    private static double[] ApplyHadamard(double[] input)
    {
        var output = (double[])input.Clone();
        TransformQuantizationHelper.FastWalshHadamard(output, 0, output.Length);
        return output;
    }

    /// <summary>
    /// Computes scale factors from parameters.
    /// </summary>
    private void ComputeScaleFactors(Vector<T> parameters)
    {
        var sourceValues = ConversionsHelper.ToDoubles<T>(parameters.AsSpan());
        double maxAbs = 0;
        for (int i = 0; i < parameters.Length; i++)
        {
            maxAbs = Math.Max(maxAbs, Math.Abs(sourceValues[i]));
        }

        _scaleFactors["global"] = maxAbs > 0 ? maxAbs : 1.0;
    }

    /// <summary>
    /// Returns the next power of two greater than or equal to n.
    /// </summary>
    private static int NextPowerOfTwo(int n) => TransformQuantizationHelper.NextPowerOfTwo(n);

    private void QuantizeWithQuIPSharpDirectCpu(ReadOnlySpan<T> srcSpan, T[] dstArr)
    {
        int n = srcSpan.Length;
        int numGroups = (n + _groupSize - 1) / _groupSize;
        // Size the scratch from the largest actual group: a configured group size larger than the input would
        // otherwise round to an oversized (or, past 2^30, negative) rental the fallback never needs.
        int maxHadamard = NextPowerOfTwo(Math.Min(_groupSize, n));
        bool isDouble = typeof(T) == typeof(double);
        var pool = ArrayPool<double>.Shared;
        double[] buf = pool.Rent(maxHadamard);
        try
        {
            ref double bufRef = ref MemoryMarshal.GetReference(buf.AsSpan());
            for (int g = 0; g < numGroups; g++)
            {
                int start = g * _groupSize;
                int groupLen = Math.Min(_groupSize, n - start);
                int hadamardSize = NextPowerOfTwo(groupLen);

                if (isDouble)
                {
                    ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                    for (int i = 0; i < groupLen; i++) Unsafe.Add(ref bufRef, i) = Unsafe.Add(ref srcRef, start + i);
                }
                else
                {
                    ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                    for (int i = 0; i < groupLen; i++) Unsafe.Add(ref bufRef, i) = Unsafe.Add(ref srcRef, start + i);
                }

                for (int i = groupLen; i < hadamardSize; i++) Unsafe.Add(ref bufRef, i) = 0.0;

                TransformQuantizationHelper.FastWalshHadamard(buf, 0, hadamardSize);

                double maxAbs = 0.0;
                for (int i = 0; i < hadamardSize; i++)
                {
                    // Math.Max propagates NaN lanes (from nonfinite inputs) exactly like the fallback scale scan.
                    maxAbs = Math.Max(maxAbs, Math.Abs(Unsafe.Add(ref bufRef, i)));
                }

                double scale = maxAbs > 0.0 ? maxAbs : 1.0;
                _scaleFactors[$"group_{g}"] = scale;

                for (int i = 0; i < hadamardSize; i++)
                {
                    // The shared distance scan keeps the fallback's exact rounded midpoints and its NaN handling.
                    double normalized = Unsafe.Add(ref bufRef, i) / scale;
                    Unsafe.Add(ref bufRef, i) = FindNearestCodebookValue(normalized) * scale;
                }

                TransformQuantizationHelper.FastWalshHadamard(buf, 0, hadamardSize);

                double invH = 1.0 / hadamardSize;
                if (isDouble)
                {
                    ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstArr.AsSpan()));
                    for (int i = 0; i < groupLen; i++) Unsafe.Add(ref dstRef, start + i) = Unsafe.Add(ref bufRef, i) * invH;
                }
                else
                {
                    ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstArr.AsSpan()));
                    for (int i = 0; i < groupLen; i++) Unsafe.Add(ref dstRef, start + i) = (float)(Unsafe.Add(ref bufRef, i) * invH);
                }
            }
        }
        finally
        {
            pool.Return(buf);
        }
    }
}

using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Helpers;
using AiDotNet.Deployment.Optimization.Quantization.Calibration;

namespace AiDotNet.Deployment.Optimization.Quantization.Strategies;

/// <summary>
/// GPTQ (Generative Pre-trained Transformer Quantization) - state-of-the-art weight quantization
/// using second-order Hessian information to minimize reconstruction error.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> GPTQ is like a smart packing algorithm that knows which items
/// are most important. It uses advanced math (Hessian matrix) to figure out which weights
/// matter most and handles those more carefully during compression.</para>
///
/// <para><b>How It Works:</b></para>
/// <list type="number">
/// <item><description>Compute Hessian matrix (2 * X^T * X) from calibration data</description></item>
/// <item><description>Process weights column by column (or in activation order if ActOrder=true)</description></item>
/// <item><description>For each column: quantize, compute error, update remaining columns to compensate</description></item>
/// </list>
///
/// <para><b>Implementation:</b> the shared block coder applies the paper's lazy batch updates (blocks of 128 columns,
/// one matrix product per block for the remaining columns) and the Cholesky reformulation (upper Cholesky factor of
/// H^-1 after damping by <c>GPTQDampingFactor</c> times the mean Hessian diagonal). Group scales are computed from the
/// error-updated weights when a group's first column is reached and are rounded to fp16 precision. The calibration
/// statistics collected for a whole model are per-parameter magnitudes, not per-layer input matrices, so this class
/// uses a diagonal Hessian built from them (which orders columns for act-order and groups but propagates no error
/// between columns).</para>
///
/// <para><b>Key Features:</b></para>
/// <list type="bullet">
/// <item><description>Achieves near-lossless 4-bit quantization</description></item>
/// <item><description>Uses Cholesky decomposition for efficient Hessian inversion</description></item>
/// <item><description>ActOrder optimization processes important columns first</description></item>
/// <item><description>Group-wise quantization for better accuracy</description></item>
/// </list>
///
/// <para><b>Reference:</b> Frantar et al., "GPTQ: Accurate Post-Training Quantization for
/// Generative Pre-trained Transformers", arXiv:2210.17323 (2022)</para>
/// </remarks>
/// <typeparam name="T">The numeric type used in the model</typeparam>
/// <typeparam name="TInput">The input type for the model</typeparam>
/// <typeparam name="TOutput">The output type for the model</typeparam>
public class GPTQQuantizer<T, TInput, TOutput> : IQuantizer<T, TInput, TOutput>
{

    private readonly QuantizationConfiguration _config;
    private readonly Dictionary<string, HessianInfo> _hessianCache = new();
    private readonly Dictionary<string, double> _scaleFactors = new();
    private readonly Dictionary<string, int> _zeroPoints = new();
    private ActivationStatistics<T>? _activationStats;
    private bool _isCalibrated;

    /// <inheritdoc/>
    public QuantizationMode Mode => _config.Mode;

    /// <inheritdoc/>
    public int BitWidth => _config.EffectiveBitWidth;

    /// <inheritdoc />
    public QuantizationConfiguration Configuration => _config;

    /// <summary>
    /// Gets whether the quantizer has been calibrated.
    /// </summary>
    public bool IsCalibrated => _isCalibrated;

    /// <summary>
    /// Gets whether calibration used real forward passes through the model.
    /// </summary>
    public bool UsedRealForwardPasses => _activationStats?.IsFromRealForwardPasses ?? false;

    /// <summary>
    /// Initializes a new instance of the GPTQQuantizer.
    /// </summary>
    /// <param name="config">Quantization configuration</param>
    public GPTQQuantizer(QuantizationConfiguration? config = null)
    {
        _config = config ?? QuantizationConfiguration.ForGPTQ();

        if (_config.Strategy != QuantizationStrategy.GPTQ)
        {
            _config.Strategy = QuantizationStrategy.GPTQ;
        }
    }

    /// <inheritdoc/>
    public IFullModel<T, TInput, TOutput> Quantize(IFullModel<T, TInput, TOutput> model, QuantizationConfiguration config)
    {
        if (model == null) throw new ArgumentNullException(nameof(model));

        if (!_isCalibrated && config.CalibrationMethod != CalibrationMethod.None)
        {
            throw new InvalidOperationException(
                "GPTQ requires calibration data to compute Hessian. Call Calibrate() first.");
        }

        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();
        var quantizedParams = QuantizeWithGPTQ(parameters, config);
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

        // Use CalibrationHelper to collect activation statistics via real forward passes
        var calibrationHelper = new CalibrationHelper<T, TInput, TOutput>(_config);
        _activationStats = calibrationHelper.CollectActivationStatistics(model, dataList);

        // Compute Hessian from activation statistics
        if (_activationStats.GlobalMaxAbsActivations != null &&
            _activationStats.GlobalMaxAbsActivations.Length > 0)
        {
            ComputeHessianFromActivationStats();
        }
        else
        {
            // Fallback: compute from parameters directly
            ComputeHessianFromParameters(InterfaceGuard.Parameterizable(model).GetParameters());
        }

        _isCalibrated = true;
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
        return _zeroPoints.TryGetValue(layerName, out var zp) ? zp :
               _zeroPoints.TryGetValue("global", out var globalZp) ? globalZp : 0;
    }

    /// <summary>
    /// Quantizes parameters using the GPTQ algorithm with Hessian-based error compensation.
    /// </summary>
    /// <remarks>
    /// The flat parameter vector is treated as one row of columns with a diagonal Hessian (see the class remarks);
    /// groups of <see cref="QuantizationConfiguration.GroupSize"/> columns share a scale and zero point.
    /// </remarks>
    private Vector<T> QuantizeWithGPTQ(Vector<T> parameters, QuantizationConfiguration config)
    {
        int n = parameters.Length;
        if (n == 0) return parameters;

        var weights = TransformQuantizationHelper.ToDoubles(parameters);
        var options = new GptqCoderOptions
        {
            Bits = config.EffectiveBitWidth,
            GroupSize = config.Granularity == QuantizationGranularity.PerGroup ? config.GroupSize : 0,
            Symmetric = config.UseSymmetricQuantization,
            ActOrder = config.GPTQActOrder,
            DampPercent = config.GPTQDampingFactor,
            BlockSize = GptqBlockCoder.DefaultBlockSize,
            // The diagonal statistic is not tied to a real input column, so it must not zero weights.
            ZeroDeadColumns = false
        };

        var codes = GptqBlockCoder.Quantize(weights, 1, n, null, BuildDiagonalHessian(n), options);

        _scaleFactors.Clear();
        _zeroPoints.Clear();
        for (int g = 0; g < codes.GroupCount; g++)
        {
            _scaleFactors[$"group_{g}"] = codes.Scales[g];
            _zeroPoints[$"group_{g}"] = (int)codes.Zeros[g];
        }

        _scaleFactors["global"] = codes.Scales.Average();
        _zeroPoints["global"] = 0;

        return TransformQuantizationHelper.FromPadded<T>(codes.Dequantized, n);
    }

    /// <summary>
    /// Diagonal Hessian of length <paramref name="n"/> from the calibration cache. Entries without a statistic get the
    /// mean of the available ones (or 1 when none are available).
    /// </summary>
    private double[] BuildDiagonalHessian(int n)
    {
        var diag = new double[n];
        double[]? cached = _hessianCache.TryGetValue("global", out var info) ? info.Diagonal : null;
        int available = cached is null ? 0 : Math.Min(cached.Length, n);
        double fill = 1.0;
        if (cached is not null && available > 0)
        {
            Array.Copy(cached, diag, available);
            double mean = 0;
            for (int i = 0; i < available; i++) mean += cached[i];
            mean /= available;
            if (mean > 0) fill = mean;
        }

        for (int i = available; i < n; i++) diag[i] = fill;
        return diag;
    }

    /// <summary>
    /// Computes Hessian approximation from activation statistics collected via forward passes.
    /// </summary>
    private void ComputeHessianFromActivationStats()
    {
        if (_activationStats?.GlobalMaxAbsActivations == null) return;

        var activations = _activationStats.GlobalMaxAbsActivations;
        int n = activations.Length;

        // Diagonal of H = 2 * X^T * X approximated with max absolute activations; damping is added by the coder.
        var hessianDiag = new double[n];
        for (int i = 0; i < n; i++)
        {
            hessianDiag[i] = 2.0 * activations[i] * activations[i];
        }

        _hessianCache["global"] = new HessianInfo
        {
            Diagonal = hessianDiag,
            Size = n
        };
    }

    /// <summary>
    /// Computes Hessian approximation directly from parameters (fallback).
    /// </summary>
    private void ComputeHessianFromParameters(Vector<T> parameters)
    {
        var values = TransformQuantizationHelper.ToDoubles(parameters);
        var hessianDiag = new double[values.Length];

        // Simple approximation: use squared magnitudes
        for (int i = 0; i < values.Length; i++)
        {
            hessianDiag[i] = 2.0 * values[i] * values[i];
        }

        _hessianCache["global"] = new HessianInfo
        {
            Diagonal = hessianDiag,
            Size = values.Length
        };
    }

    /// <summary>
    /// Stores Hessian information for a layer.
    /// </summary>
    private class HessianInfo
    {
        public double[]? Diagonal { get; set; }
        public int Size { get; set; }
    }
}

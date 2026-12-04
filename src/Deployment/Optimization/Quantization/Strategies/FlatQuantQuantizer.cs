using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.Deployment.Optimization.Quantization.Strategies;

/// <summary>
/// FlatQuant quantizer - learns a Kronecker-decomposed affine transform P = diag(c) (P1 kron P2) with per-channel
/// scaling and per-channel clipping that flattens the weight distribution before quantization.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Quantization works best when the values being rounded are "flat": no single value is
/// much larger than the others. FlatQuant learns a transform that makes the weights flat, quantizes them, and maps
/// them back with the exact inverse. Storing the transform as the Kronecker product of two small matrices keeps it
/// cheap: a block of 64 weights needs two 8 x 8 factors instead of one 64 x 64 matrix.</para>
///
/// <para><b>How It Works:</b></para>
/// <list type="number">
/// <item><description>The flattened parameters are split into rows of a block size n = n1 * n2 (a power of
/// two).</description></item>
/// <item><description>P1 (n1 x n1), P2 (n2 x n2) and the per-channel scale c are initialized so that P is the
/// orthonormal Hadamard matrix and then refined by backtracking gradient descent on a flatness surrogate of the
/// expected round-to-nearest error (the surrogate accounts for the inverse transform, so it cannot be reduced by
/// simply shrinking P).</description></item>
/// <item><description>Each row of W P is quantized symmetrically with a per-row (per-channel) clip ratio searched on
/// a small grid, then mapped back with P^-1 = (P1^-1 kron P2^-1) diag(1/c).</description></item>
/// <item><description>The identity, the initialization and snapshots along the optimization trajectory are compared
/// by measured weight reconstruction error or, with calibration data, by the mean squared error between the
/// full-precision and quantized model outputs.</description></item>
/// </list>
///
/// <para><b>Reference:</b> Sun et al., "FlatQuant: Flatness Matters for LLM Quantization"
/// (ICML 2025, arXiv:2410.09426)</para>
/// </remarks>
/// <typeparam name="T">The numeric type used in the model</typeparam>
/// <typeparam name="TInput">The input type for the model</typeparam>
/// <typeparam name="TOutput">The output type for the model</typeparam>
public class FlatQuantQuantizer<T, TInput, TOutput> : IQuantizer<T, TInput, TOutput>
{
    private const double MaxInverseMagnitude = 1e6;

    private readonly QuantizationConfiguration _config;
    private readonly LearnedTransformQuantizerCore<T, TInput, TOutput> _core;
    private readonly int _numIterations;

    /// <summary>
    /// Gets whether the quantizer has been calibrated.
    /// </summary>
    public bool IsCalibrated { get; private set; }

    /// <summary>
    /// Gets any warnings generated during calibration.
    /// </summary>
    public IReadOnlyList<string> CalibrationWarnings => _core.Warnings;

    /// <inheritdoc/>
    public QuantizationMode Mode => _config.Mode;

    /// <inheritdoc/>
    public int BitWidth => _config.EffectiveBitWidth;

    /// <inheritdoc />
    public QuantizationConfiguration Configuration => _config;

    /// <summary>
    /// Initializes a new instance of the FlatQuantQuantizer.
    /// </summary>
    /// <param name="config">Quantization configuration (Strategy must be FlatQuant)</param>
    /// <param name="numIterations">Number of optimization iterations for learning the Kronecker factors</param>
    /// <param name="blockSize">Transform block size n = n1 * n2 (rounded up to a power of two, at least 4)</param>
    public FlatQuantQuantizer(
        QuantizationConfiguration? config = null,
        int numIterations = 30,
        int blockSize = 64)
    {
        _config = config ?? new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int8,
            Strategy = QuantizationStrategy.FlatQuant,
            Granularity = QuantizationGranularity.PerChannel,
            TargetBitWidth = 4,
            UseSymmetricQuantization = true
        };

        if (_config.Strategy != QuantizationStrategy.FlatQuant)
        {
            throw new ArgumentException(
                $"FlatQuantQuantizer requires Strategy to be FlatQuant, but got {_config.Strategy}",
                nameof(config));
        }

        _numIterations = Math.Max(1, numIterations);
        // FlatQuant calibrates against full-precision outputs with mean squared error (topK = 0).
        _core = new LearnedTransformQuantizerCore<T, TInput, TOutput>(blockSize, LearnCandidates, () => 0);
    }

    /// <summary>The transform selected by the last calibration or quantization.</summary>
    internal BlockTransform? SelectedTransform => _core.SelectedTransform;

    /// <inheritdoc/>
    public IFullModel<T, TInput, TOutput> Quantize(IFullModel<T, TInput, TOutput> model, QuantizationConfiguration config)
    {
        if (config == null) throw new ArgumentNullException(nameof(config));
        return _core.Quantize(model, config.EffectiveBitWidth);
    }

    /// <inheritdoc/>
    public void Calibrate(IFullModel<T, TInput, TOutput> model, IEnumerable<TInput> calibrationData)
    {
        IsCalibrated = _core.Calibrate(model, calibrationData, _config.EffectiveBitWidth);
    }

    /// <inheritdoc/>
    public double GetScaleFactor(string layerName)
    {
        if (_core.ScaleFactors.TryGetValue(layerName, out var scale)) return scale;
        return _core.ScaleFactors.TryGetValue("global", out var global) ? global : 1.0;
    }

    /// <inheritdoc/>
    public int GetZeroPoint(string layerName) => 0; // symmetric

    /// <summary>Quantizes a flat parameter vector (fake quantization: quantize then dequantize).</summary>
    internal Vector<T> QuantizeParameters(Vector<T> parameters, int bits) => _core.QuantizeParameters(parameters, bits);

    /// <summary>Kronecker product A kron B of row-major square matrices (n1 x n1 and n2 x n2).</summary>
    internal static double[] Kronecker(double[] a, int n1, double[] b, int n2)
    {
        int n = n1 * n2;
        var result = new double[n * n];
        for (int i = 0; i < n1; i++)
            for (int j = 0; j < n1; j++)
            {
                double aij = a[i * n1 + j];
                for (int x = 0; x < n2; x++)
                    for (int y = 0; y < n2; y++)
                        result[(i * n2 + x) * n + j * n2 + y] = aij * b[x * n2 + y];
            }
        return result;
    }

    private IReadOnlyList<BlockTransform> LearnCandidates(double[] rows, int rowCount, int n, int bits)
    {
        int log2 = 0;
        while ((1 << log2) < n) log2++;
        int n1 = 1 << (log2 / 2);
        int n2 = n / n1;

        var initial = new FlatState(
            TransformQuantizationHelper.OrthonormalHadamardMatrix(n1), n1,
            TransformQuantizationHelper.OrthonormalHadamardMatrix(n2), n2,
            new double[n]);

        return LearnedTransformQuantizerCore<T, TInput, TOutput>.Descend(
            rows, rowCount, n, initial, _numIterations, Evaluate, Step, snapshotEvery: Math.Max(1, _numIterations / 3));
    }

    private static BlockTransform? Evaluate(FlatState state)
    {
        var inv1 = TransformQuantizationHelper.Invert(state.P1, state.N1);
        var inv2 = TransformQuantizationHelper.Invert(state.P2, state.N2);
        if (inv1 is null || inv2 is null) return null;

        var k = Kronecker(state.P1, state.N1, state.P2, state.N2);
        var kInv = Kronecker(inv1, state.N1, inv2, state.N2);
        int n = state.N1 * state.N2;
        var scale = new double[n];
        for (int i = 0; i < n; i++)
        {
            scale[i] = Math.Exp(state.LogScale[i]);
            if (double.IsNaN(scale[i]) || double.IsInfinity(scale[i]) || scale[i] <= 0) return null;
        }

        var forward = new double[n * n];
        var inverse = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                forward[i * n + j] = scale[i] * k[i * n + j];
                // P^-1 = K^-1 diag(1/c)
                double inv = kInv[i * n + j] / scale[j];
                if (double.IsNaN(inv) || Math.Abs(inv) > MaxInverseMagnitude) return null;
                inverse[i * n + j] = inv;
            }
        }
        return new BlockTransform(forward, inverse, n);
    }

    private static FlatState Step(FlatState state, BlockTransform current, double[] gradP, double eta)
    {
        int n1 = state.N1, n2 = state.N2, n = n1 * n2;
        var k = Kronecker(state.P1, n1, state.P2, n2);

        // P = diag(c) K  =>  dS/dK = diag(c) dS/dP,  dS/dlog(c_i) = c_i * sum_j dS/dP_ij K_ij
        var gK = new double[n * n];
        var logScale = (double[])state.LogScale.Clone();
        for (int i = 0; i < n; i++)
        {
            double c = Math.Exp(state.LogScale[i]);
            double gc = 0;
            for (int j = 0; j < n; j++)
            {
                gK[i * n + j] = c * gradP[i * n + j];
                gc += gradP[i * n + j] * k[i * n + j];
            }
            logScale[i] -= eta * c * gc;
        }

        // K[(a,x),(b,y)] = P1[a,b] P2[x,y]  =>  dS/dP1[a,b] = sum_xy gK[(a,x),(b,y)] P2[x,y], and symmetrically for P2.
        var p1 = (double[])state.P1.Clone();
        var p2 = (double[])state.P2.Clone();
        for (int a = 0; a < n1; a++)
        {
            for (int b = 0; b < n1; b++)
            {
                double g = 0;
                for (int x = 0; x < n2; x++)
                    for (int y = 0; y < n2; y++)
                        g += gK[(a * n2 + x) * n + b * n2 + y] * state.P2[x * n2 + y];
                p1[a * n1 + b] -= eta * g;
            }
        }
        for (int x = 0; x < n2; x++)
        {
            for (int y = 0; y < n2; y++)
            {
                double g = 0;
                for (int a = 0; a < n1; a++)
                    for (int b = 0; b < n1; b++)
                        g += gK[(a * n2 + x) * n + b * n2 + y] * state.P1[a * n1 + b];
                p2[x * n2 + y] -= eta * g;
            }
        }

        return new FlatState(p1, n1, p2, n2, logScale);
    }

    private sealed class FlatState
    {
        internal FlatState(double[] p1, int n1, double[] p2, int n2, double[] logScale)
        {
            P1 = p1;
            N1 = n1;
            P2 = p2;
            N2 = n2;
            LogScale = logScale;
        }

        /// <summary>Left Kronecker factor, row-major n1 x n1.</summary>
        internal double[] P1 { get; }

        internal int N1 { get; }

        /// <summary>Right Kronecker factor, row-major n2 x n2.</summary>
        internal double[] P2 { get; }

        internal int N2 { get; }

        internal double[] LogScale { get; }
    }
}

using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.Deployment.Optimization.Quantization.Strategies;

/// <summary>
/// OSTQuant quantizer - learns an orthogonal rotation together with per-channel scaling so that weights use the
/// quantization grid more fully, and calibrates the result with a KL-Top loss on the model's outputs.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Like <see cref="SpinQuantQuantizer{T, TInput, TOutput}"/>, OSTQuant rotates the
/// weights before rounding them so that a few very large values do not force a coarse grid onto everything else.
/// OSTQuant additionally learns a per-channel scale, so the transform is "rotate and stretch" rather than only
/// "rotate". After quantizing, the inverse transform maps the weights back.</para>
///
/// <para><b>How It Works:</b></para>
/// <list type="number">
/// <item><description>The flattened parameters are split into rows of a block size (a power of two).</description></item>
/// <item><description>A transform P = diag(s) R is learned, starting from an orthonormal Hadamard rotation R. R is
/// updated with a Cayley retraction (so it stays orthogonal) and s with multiplicative updates, by gradient descent on
/// a flatness surrogate of the expected round-to-nearest error.</description></item>
/// <item><description>Each row of W P is quantized symmetrically with a per-row clip ratio chosen from a small grid
/// to minimize that row's reconstruction error, then mapped back with P^-1.</description></item>
/// <item><description>When calibration data is available, the identity, the initialization and snapshots along the
/// optimization trajectory are compared by the KL-Top loss: the KL divergence between the full-precision model's and
/// the quantized model's softmax over the full-precision model's top-k logits
/// (k = <c>QuantizationConfiguration.QATTopKLogitCount</c>). Single-output models fall back to mean squared error.</description></item>
/// </list>
///
/// <para><b>Reference:</b> Hu et al., "OSTQuant: Refining Large Language Model Quantization with Orthogonal and
/// Scaling Transformations for Better Distribution Fitting" (ICLR 2025, arXiv:2501.13987)</para>
/// </remarks>
/// <typeparam name="T">The numeric type used in the model</typeparam>
/// <typeparam name="TInput">The input type for the model</typeparam>
/// <typeparam name="TOutput">The output type for the model</typeparam>
public class OSTQuantQuantizer<T, TInput, TOutput> : IQuantizer<T, TInput, TOutput>
{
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
    /// Initializes a new instance of the OSTQuantQuantizer.
    /// </summary>
    /// <param name="config">Quantization configuration (Strategy must be OSTQuant)</param>
    /// <param name="numIterations">Number of optimization iterations for learning the rotation and scaling</param>
    /// <param name="blockSize">Transform block size (rounded up to a power of two, at least 4)</param>
    public OSTQuantQuantizer(
        QuantizationConfiguration? config = null,
        int numIterations = 30,
        int blockSize = 64)
    {
        _config = config ?? new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int8,
            Strategy = QuantizationStrategy.OSTQuant,
            Granularity = QuantizationGranularity.PerGroup,
            GroupSize = 128,
            TargetBitWidth = 4,
            UseSymmetricQuantization = true
        };

        if (_config.Strategy != QuantizationStrategy.OSTQuant)
        {
            throw new ArgumentException(
                $"OSTQuantQuantizer requires Strategy to be OSTQuant, but got {_config.Strategy}",
                nameof(config));
        }

        _numIterations = Math.Max(1, numIterations);
        _core = new LearnedTransformQuantizerCore<T, TInput, TOutput>(
            blockSize, LearnCandidates, () => _config.QATTopKLogitCount);
    }

    /// <summary>
    /// The orthogonal factor R (row-major, block size x block size) of the most recently learned transform, for
    /// diagnostics and tests.
    /// </summary>
    internal double[]? LastLearnedRotation { get; private set; }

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

    private IReadOnlyList<BlockTransform> LearnCandidates(double[] rows, int rowCount, int n, int bits)
    {
        var initial = new OstState(TransformQuantizationHelper.OrthonormalHadamardMatrix(n), new double[n]);
        OstState last = initial;
        var snapshots = LearnedTransformQuantizerCore<T, TInput, TOutput>.Descend(
            rows, rowCount, n, initial, _numIterations,
            state => { last = state; return Evaluate(state); },
            Step, snapshotEvery: Math.Max(1, _numIterations / 3));

        // The last evaluated state may be a rejected proposal; the accepted rotation is recovered from the final
        // snapshot instead: its forward transform is diag(s) R and the rows of R have unit norm.
        if (snapshots.Count > 0)
        {
            var p = snapshots[snapshots.Count - 1].ForwardFlat;
            var r = new double[n * n];
            for (int i = 0; i < n; i++)
            {
                double norm = 0;
                for (int j = 0; j < n; j++) norm += p[i * n + j] * p[i * n + j];
                norm = Math.Sqrt(norm);
                for (int j = 0; j < n; j++) r[i * n + j] = norm > 0 ? p[i * n + j] / norm : (i == j ? 1.0 : 0.0);
            }
            LastLearnedRotation = r;
        }
        else
        {
            LastLearnedRotation = last.Rotation;
        }

        return snapshots;
    }

    private static BlockTransform? Evaluate(OstState state)
    {
        int n = state.LogScale.Length;
        var forward = new double[n * n];
        var inverse = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            double s = Math.Exp(state.LogScale[i]);
            if (double.IsNaN(s) || double.IsInfinity(s) || s <= 0) return null;
            for (int j = 0; j < n; j++)
            {
                double rij = state.Rotation[i * n + j];
                forward[i * n + j] = s * rij;
                // P^-1 = R^T diag(1/s)
                inverse[j * n + i] = rij / s;
            }
        }
        return new BlockTransform(forward, inverse, n);
    }

    private static OstState Step(OstState state, BlockTransform current, double[] gradP, double eta)
    {
        int n = state.LogScale.Length;
        var r = state.Rotation;

        // P = diag(s) R  =>  dS/dR = diag(s) dS/dP,  dS/dlog(s_i) = s_i * sum_j dS/dP_ij R_ij
        var gR = new double[n * n];
        var logScale = (double[])state.LogScale.Clone();
        for (int i = 0; i < n; i++)
        {
            double s = Math.Exp(state.LogScale[i]);
            double gs = 0;
            for (int j = 0; j < n; j++)
            {
                gR[i * n + j] = s * gradP[i * n + j];
                gs += gradP[i * n + j] * r[i * n + j];
            }
            logScale[i] -= eta * s * gs;
        }

        // Riemannian step with a Cayley retraction: Omega = (eta / 2)(G R^T - R G^T) is skew-symmetric and
        // R' = Cayley(Omega) R stays orthogonal.
        var gRt = TransformQuantizationHelper.MatMul(gR, n, n, TransformQuantizationHelper.Transpose(r, n), n);
        var omega = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                omega[i * n + j] = 0.5 * eta * (gRt[i * n + j] - gRt[j * n + i]);
            }
        }

        var cayley = TransformQuantizationHelper.Cayley(omega, n);
        var rotation = cayley is null ? r : TransformQuantizationHelper.MatMul(cayley, n, n, r, n);
        return new OstState(rotation, logScale);
    }

    private sealed class OstState
    {
        internal OstState(double[] rotation, double[] logScale)
        {
            Rotation = rotation;
            LogScale = logScale;
        }

        /// <summary>Orthogonal factor R, row-major.</summary>
        internal double[] Rotation { get; }

        internal double[] LogScale { get; }
    }
}

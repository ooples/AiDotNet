using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Helpers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Deployment.Optimization.Quantization.Strategies;

/// <summary>
/// SpinQuant quantizer - uses learned rotation matrices to reduce outliers before quantization.
/// Applies orthogonal transformations to weight matrices to minimize quantization error.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> SpinQuant "rotates" the data in a mathematical sense to spread
/// out outliers more evenly. This makes quantization more accurate because extreme values
/// cause the most problems during compression.</para>
///
/// <para><b>How It Works:</b></para>
/// <list type="number">
/// <item><description>Analyze weight distribution to identify outliers</description></item>
/// <item><description>Learn rotation matrices (Cayley parameterization) to minimize outliers</description></item>
/// <item><description>Apply rotation: W' = R * W * R^T (orthogonal transformation)</description></item>
/// <item><description>Quantize the rotated weights (outliers are now spread out)</description></item>
/// <item><description>Store R for inference (apply inverse rotation to recover original space)</description></item>
/// </list>
///
/// <para><b>Key Features:</b></para>
/// <list type="bullet">
/// <item><description>Learned rotations via gradient descent on Cayley-parameterized matrices</description></item>
/// <item><description>Orthogonal transformations preserve weight magnitudes</description></item>
/// <item><description>Particularly effective for models with significant outliers</description></item>
/// <item><description>Can be combined with other quantization methods (GPTQ, AWQ)</description></item>
/// </list>
///
/// <para><b>Reference:</b> Liu et al., "SpinQuant: LLM quantization with learned rotations" (ICLR 2025)</para>
/// </remarks>
/// <typeparam name="T">The numeric type used in the model</typeparam>
/// <typeparam name="TInput">The input type for the model</typeparam>
/// <typeparam name="TOutput">The output type for the model</typeparam>
public class SpinQuantQuantizer<T, TInput, TOutput> : IQuantizer<T, TInput, TOutput>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static IEngine Engine => AiDotNetEngine.Current;

    private readonly QuantizationConfiguration _config;
    private readonly Dictionary<string, T> _scaleFactors = new();
    private readonly Dictionary<string, int> _zeroPoints = new();
    private readonly Dictionary<string, Matrix<T>> _rotationMatrices = new();
    private readonly List<string> _calibrationWarnings = new();

    /// <summary>
    /// Gets whether the quantizer has been calibrated.
    /// </summary>
    public bool IsCalibrated { get; private set; }

    /// <summary>
    /// Gets any warnings generated during calibration.
    /// </summary>
    public IReadOnlyList<string> CalibrationWarnings => _calibrationWarnings;

    // SpinQuant hyperparameters
    private readonly int _numIterations;
    private readonly T _learningRate;
    private readonly int _blockSize;

    /// <inheritdoc/>
    public QuantizationMode Mode => _config.Mode;

    /// <inheritdoc/>
    public int BitWidth => _config.EffectiveBitWidth;

    /// <inheritdoc />
    public QuantizationConfiguration Configuration => _config;

    /// <summary>
    /// Initializes a new instance of the SpinQuantQuantizer.
    /// </summary>
    /// <param name="config">Quantization configuration</param>
    /// <param name="numIterations">Number of optimization iterations for learning rotations</param>
    /// <param name="learningRate">Learning rate for rotation optimization</param>
    /// <param name="blockSize">Block size for block-diagonal rotations (0 for full rotation)</param>
    public SpinQuantQuantizer(
        QuantizationConfiguration? config = null,
        int numIterations = 100,
        double learningRate = 0.01,
        int blockSize = 0)
    {
        _config = config ?? new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int8,
            Strategy = QuantizationStrategy.SpinQuant,
            Granularity = QuantizationGranularity.PerGroup,
            GroupSize = 128,
            UseSymmetricQuantization = true
        };

        if (_config.Strategy != QuantizationStrategy.SpinQuant)
        {
            throw new ArgumentException(
                $"SpinQuantQuantizer requires Strategy to be SpinQuant, but got {_config.Strategy}",
                nameof(config));
        }

        _numIterations = Math.Max(1, numIterations);
        _learningRate = NumOps.FromDouble(Math.Max(0.001, learningRate));
        _blockSize = Math.Max(0, blockSize);
    }

    /// <inheritdoc/>
    public IFullModel<T, TInput, TOutput> Quantize(IFullModel<T, TInput, TOutput> model, QuantizationConfiguration config)
    {
        if (model == null) throw new ArgumentNullException(nameof(model));

        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();

        // Learn optimal rotation matrix using the provided config
        var rotation = LearnRotationMatrix(parameters, config);
        _rotationMatrices["global"] = rotation;

        // Apply rotation to weights: W' = R * W
        var rotatedParams = ApplyRotation(parameters, rotation);

        // Quantize the rotated weights
        var quantizedRotated = QuantizeSymmetric(rotatedParams, config);

        // Apply inverse rotation to recover original space: W_final = R^T * Q(W')
        // For orthogonal rotation matrices, R^-1 = R^T (transpose)
        var rotationTranspose = rotation.Transpose();
        var quantizedOriginalSpace = ApplyRotation(quantizedRotated, rotationTranspose);

        return InterfaceGuard.Parameterizable(model).WithParameters(quantizedOriginalSpace);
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

        // Run calibration samples through model to gather activation statistics
        // SpinQuant uses these to inform the rotation matrix learning
        T activationScale = NumOps.One;
        int sampleCount = 0;
        foreach (var sample in dataList.Take(Math.Min(100, dataList.Count)))
        {
            try
            {
                var output = model.Predict(sample);
                // Collect output magnitude for activation-aware scaling
                if (output is Vector<T> vec)
                {
                    T absVal = MaxAbs(vec);
                    if (NumOps.Compare(absVal, activationScale) > 0)
                    {
                        activationScale = absVal;
                    }
                }
                sampleCount++;
            }
            catch (Exception ex)
            {
                // Track calibration failures for diagnostics
                _calibrationWarnings.Add($"Calibration sample failed: {ex.Message}");
            }
        }

        // Store activation scale for use in quantization
        if (sampleCount > 0)
        {
            _scaleFactors["activation"] = activationScale;
        }

        // Compute scale factors from model parameters
        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();
        ComputeScaleFactors(parameters, _config);

        IsCalibrated = true;
    }

    /// <inheritdoc/>
    public double GetScaleFactor(string layerName)
    {
        if (_scaleFactors.TryGetValue(layerName, out var scale))
            return NumOps.ToDouble(scale);
        if (_scaleFactors.TryGetValue("global", out var globalScale))
            return NumOps.ToDouble(globalScale);
        return 1.0;
    }

    /// <inheritdoc/>
    public int GetZeroPoint(string layerName)
    {
        return 0; // SpinQuant uses symmetric quantization
    }

    /// <summary>
    /// Learns optimal rotation matrix to minimize quantization error.
    /// Uses Cayley parameterization for gradient-based optimization on orthogonal matrices.
    /// </summary>
    private Matrix<T> LearnRotationMatrix(Vector<T> weights, QuantizationConfiguration config)
    {
        int n = weights.Length;
        int rotationSize = _blockSize > 0 ? Math.Min(_blockSize, n) : Math.Min(n, 256);

        // Initialize rotation as identity
        var rotation = Matrix<T>.CreateIdentity(rotationSize);

        // Cayley parameterization: R = (I - A)(I + A)^(-1), where A is skew-symmetric
        var cayleyParam = new Matrix<T>(rotationSize, rotationSize);

        // The gradient threshold goes through T, so the double comparison matches the comparison in T.
        double gradientThreshold = NumOps.ToDouble(NumOps.FromDouble(1e-10));
        T zero = NumOps.Zero;

        for (int iter = 0; iter < _numIterations; iter++)
        {
            var gradient = ComputeRotationGradient(weights, rotation, rotationSize, config);

            // A[i, j] -= lr * G[i, j] above the diagonal where |G[i, j]| reaches the threshold, as one engine
            // scale and subtract; the other entries keep their value.
            var stepped = Engine.MatrixSubtract(cayleyParam, Engine.MatrixMultiplyScalar(gradient, _learningRate)).AsSpan();
            var gradientValues = ConversionsHelper.ToDoubles<T>(gradient.AsSpan());
            var current = cayleyParam.AsSpan();
            var upper = new T[rotationSize * rotationSize];
            for (int i = 0; i < rotationSize; i++)
            {
                for (int j = i + 1; j < rotationSize; j++)
                {
                    int k = i * rotationSize + j;
                    upper[k] = Math.Abs(gradientValues[k]) >= gradientThreshold ? stepped[k] : current[k];
                }
            }

            // Skew-symmetric: zero diagonal, A[j, i] = −A[i, j].
            var upperMatrix = FromRowMajor(upper, rotationSize);
            var negated = Engine.MatrixMultiplyScalar(upperMatrix, NumOps.Negate(NumOps.One)).AsSpan();
            var skew = new T[rotationSize * rotationSize];
            for (int i = 0; i < rotationSize; i++)
            {
                skew[i * rotationSize + i] = zero;
                for (int j = i + 1; j < rotationSize; j++)
                {
                    skew[i * rotationSize + j] = upper[i * rotationSize + j];
                    skew[j * rotationSize + i] = negated[i * rotationSize + j];
                }
            }

            cayleyParam = FromRowMajor(skew, rotationSize);

            // Convert Cayley parameters to rotation matrix
            rotation = CayleyToRotation(cayleyParam);
        }

        return rotation;
    }

    private Matrix<T> ComputeRotationGradient(Vector<T> weights, Matrix<T> currentRotation, int size, QuantizationConfiguration config)
    {
        if (size > 0 && weights.Length > 0 && CanUseDirectCpu())
        {
            return ComputeRotationGradientDirectCpu(weights, currentRotation, size, config);
        }

        // Work on the first block of weights that the rotation covers.
        int blockCount = Math.Min(size, weights.Length);
        var weightBlock = new Vector<T>(weights.AsSpan().Slice(0, blockCount).ToArray());

        T qMax = NumOps.FromDouble((1L << (config.EffectiveBitWidth - 1)) - 1);

        // Central finite differences on every rotation entry: eps = max(1e-5, |R[i, j]|·1e-6).
        var rotationValues = currentRotation.AsSpan();
        var rotationVector = new Vector<T>(rotationValues.ToArray());
        var magnitudes = ConversionsHelper.ToDoubles<T>(rotationValues);
        var epsValues = new double[magnitudes.Length];
        for (int k = 0; k < epsValues.Length; k++) epsValues[k] = Math.Max(1e-5, Math.Abs(magnitudes[k]) * 1e-6);
        var eps = new Vector<T>(ConversionsHelper.FromDoubles<T>(epsValues));
        var plus = Engine.Add(rotationVector, eps).AsSpan();
        var minus = Engine.Subtract(rotationVector, eps).AsSpan();

        // The error only reads the leading n x n block of the rotation (n = block length <= size). Build that block
        // once and perturb/restore its entries in place; an entry outside it cannot change the error, so its two
        // evaluations are equal and its gradient is zero.
        int n = weightBlock.Length;
        var working = new Matrix<T>(n, n);
        var cells = working.AsWritableSpan();
        for (int r = 0; r < n; r++)
        {
            rotationValues.Slice(r * size, n).CopyTo(cells.Slice(r * n, n));
        }

        T baseError = ComputeQuantizationError(weightBlock, working, qMax);
        var errorPlus = new T[rotationValues.Length];
        var errorMinus = new T[rotationValues.Length];
        for (int k = 0; k < rotationValues.Length; k++)
        {
            int row = k / size, column = k % size;
            if (row >= n || column >= n)
            {
                errorPlus[k] = baseError;
                errorMinus[k] = baseError;
                continue;
            }

            // The writable span is taken again for every write: taking it marks the matrix's host data dirty, so an
            // engine that cached a device copy of the working matrix re-uploads it before the next evaluation.
            int cell = row * n + column;
            T original = cells[cell];
            working.AsWritableSpan()[cell] = plus[k];
            errorPlus[k] = ComputeQuantizationError(weightBlock, working, qMax);
            working.AsWritableSpan()[cell] = minus[k];
            errorMinus[k] = ComputeQuantizationError(weightBlock, working, qMax);
            working.AsWritableSpan()[cell] = original;
        }

        // gradient = (error+ − error−) / (2·eps)
        var difference = Engine.Subtract(new Vector<T>(errorPlus), new Vector<T>(errorMinus));
        var gradient = Engine.Divide(difference, Engine.Multiply(eps, NumOps.FromDouble(2.0)));
        return FromRowMajor(gradient.AsSpan().ToArray(), size);
    }

    // rotation is the n x n block that multiplies the n weights (rotated = R·w).
    private T ComputeQuantizationError(Vector<T> weights, Matrix<T> rotation, T qMax)
    {
        var rotated = Engine.MatrixVectorMultiply(rotation, weights);
        T scale = SymmetricScale(MaxAbs(rotated), qMax);

        // Symmetric round-trip and the squared error, summed by the engine.
        var quantized = Engine.Clamp(Engine.Round(Engine.Divide(rotated, scale)), NumOps.Negate(qMax), qMax);
        var error = Engine.Subtract(rotated, Engine.Multiply(quantized, scale));
        return Engine.DotProduct(error, error);
    }

    /// <summary>
    /// Converts Cayley parameter (skew-symmetric matrix) to rotation matrix.
    /// R = (I + A)^-1 * (I - A) where A is skew-symmetric
    /// </summary>
    private Matrix<T> CayleyToRotation(Matrix<T> cayleyParam)
    {
        var rotation = TransformQuantizationHelper.CayleyToRotation(cayleyParam);
        if (rotation is null)
        {
            // Matrix is singular - add warning and return identity as fallback
            _calibrationWarnings.Add("Warning: Singular matrix detected during Cayley transform, falling back to identity rotation.");
            return Matrix<T>.CreateIdentity(cayleyParam.Rows);
        }

        return rotation;
    }

    /// <summary>
    /// Applies rotation matrix to weight vector.
    /// </summary>
    private Vector<T> ApplyRotation(Vector<T> weights, Matrix<T> rotation)
    {
        int n = weights.Length;
        int size = rotation.Rows;
        var result = new T[n];
        var source = weights.AsSpan();
        var rotationValues = rotation.AsSpan();
        if (n > 0 && size > 0 && CanUseDirectCpu())
        {
            ApplyRotationDirectCpu(source, rotationValues, result, size, rotation.Columns);
            return new Vector<T>(result);
        }

        // Rotate each block of `size` weights by the leading blockLen × blockLen part of the rotation.
        for (int blockStart = 0; blockStart < n; blockStart += size)
        {
            int blockEnd = Math.Min(blockStart + size, n);
            int blockLen = blockEnd - blockStart;
            var weightBlock = new Vector<T>(source.Slice(blockStart, blockLen).ToArray());

            for (int i = 0; i < blockLen; i++)
            {
                var rotRow = new Vector<T>(rotationValues.Slice(i * rotation.Columns, blockLen).ToArray());
                result[blockStart + i] = Engine.DotProduct(rotRow, weightBlock);
            }
        }

        return new Vector<T>(result);
    }

    private void ComputeScaleFactors(Vector<T> parameters, QuantizationConfiguration config)
    {
        T maxAbs = MaxAbs(parameters);

        T qMax = NumOps.FromDouble((1L << (config.EffectiveBitWidth - 1)) - 1);
        _scaleFactors["global"] = NumOps.Compare(maxAbs, NumOps.Zero) > 0
            ? NumOps.Divide(maxAbs, qMax)
            : NumOps.One;
    }

    private Vector<T> QuantizeSymmetric(Vector<T> parameters, QuantizationConfiguration config)
    {
        T qMax = NumOps.FromDouble((1L << (config.EffectiveBitWidth - 1)) - 1);
        T qMin = NumOps.Negate(qMax);

        T scale = SymmetricScale(MaxAbs(parameters), qMax);

        _scaleFactors["global"] = scale;

        if (parameters.Length > 0 && CanUseDirectCpu())
        {
            var direct = new T[parameters.Length];
            QuantizeSymmetricDirectCpu(parameters.AsSpan(), direct, scale, qMax);
            return new Vector<T>(direct);
        }

        // clamp(round(x / scale), −qMax, qMax) · scale for every element.
        var quantized = Engine.Clamp(Engine.Round(Engine.Divide(parameters, scale)), qMin, qMax);
        return Engine.Multiply(quantized, scale);
    }

    // maxAbs / qMax, or one when that is not positive: an all-zero input, or a subnormal maxAbs whose quotient
    // underflows to zero. Dividing by a zero scale would throw on the engine path; with one, tiny values round to zero.
    private static T SymmetricScale(T maxAbs, T qMax)
    {
        T scale = NumOps.Compare(maxAbs, NumOps.Zero) > 0 ? NumOps.Divide(maxAbs, qMax) : NumOps.Zero;
        return NumOps.Compare(scale, NumOps.Zero) > 0 ? scale : NumOps.One;
    }

    // The largest |x|: located in double (order-preserving), then taken in T. Zero for an empty or all-zero vector.
    private static T MaxAbs(Vector<T> values)
    {
        var source = values.AsSpan();
        var magnitudes = ConversionsHelper.ToDoubles<T>(source);
        int best = -1;
        double bestAbs = 0.0;
        for (int i = 0; i < magnitudes.Length; i++)
        {
            double a = Math.Abs(magnitudes[i]);
            if (a > bestAbs)
            {
                bestAbs = a;
                best = i;
            }
        }

        return best < 0 ? NumOps.Zero : NumOps.Abs(source[best]);
    }

    // The direct paths below run master's exact algorithm on raw double/float spans: same block handling, the same
    // SymmetricScale guard (maxAbs / qMax, else one) and Math.Round (to even) as Engine.Round. They are taken only on
    // the plain CPU engine, outside graph capture and gradient recording; everything else takes the engine path.
    private static bool CanUseDirectCpu()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
           && !GraphMode.IsActive
           && GradientTape<T>.Current is null
           && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    private static double[] ToDoubleArray(ReadOnlySpan<T> span) => ConversionsHelper.ToDoubles<T>(span);

    // SymmetricScale in double: maxAbs / qMax when positive, else one.
    private static double SymmetricScaleDouble(double maxAbs, double qMax)
    {
        double scale = maxAbs > 0 ? maxAbs / qMax : 0.0;
        return scale > 0 ? scale : 1.0;
    }

    // Squared symmetric round-trip error of rotated, as ComputeQuantizationError computes it.
    private static double QuantizationErrorDouble(double[] rotated, double qMax)
    {
        double maxAbs = 0;
        for (int i = 0; i < rotated.Length; i++) maxAbs = Math.Max(maxAbs, Math.Abs(rotated[i]));
        double scale = SymmetricScaleDouble(maxAbs, qMax);
        double total = 0;
        for (int i = 0; i < rotated.Length; i++)
        {
            double q = Math.Min(Math.Max(Math.Round(rotated[i] / scale), -qMax), qMax);
            double e = rotated[i] - q * scale;
            total += e * e;
        }

        return total;
    }

    // ComputeRotationGradient: central differences over the leading n x n block (n = min(size, |w|)), eps =
    // max(1e-5, |R[i, j]|·1e-6); entries outside the block get zero. Perturbing R[row, col] changes only rotated[row],
    // so each evaluation recomputes that one row instead of the whole product.
    private static Matrix<T> ComputeRotationGradientDirectCpu(Vector<T> weights, Matrix<T> currentRotation, int size, QuantizationConfiguration config)
    {
        int n = Math.Min(size, weights.Length);
        double qMax = (1L << (config.EffectiveBitWidth - 1)) - 1;
        var w = ToDoubleArray(weights.AsSpan().Slice(0, n));
        var r = ToDoubleArray(currentRotation.AsSpan());

        var rotated = new double[n];
        for (int row = 0; row < n; row++)
        {
            double sum = 0;
            for (int c = 0; c < n; c++) sum += r[row * size + c] * w[c];
            rotated[row] = sum;
        }

        var gradient = new double[size * size];
        for (int row = 0; row < n; row++)
        {
            double original = rotated[row];
            for (int col = 0; col < n; col++)
            {
                int k = row * size + col;
                double eps = Math.Max(1e-5, Math.Abs(r[k]) * 1e-6);
                double saved = r[k];

                r[k] = saved + eps;
                rotated[row] = RowDot(r, w, row * size, n);
                double plus = QuantizationErrorDouble(rotated, qMax);

                r[k] = saved - eps;
                rotated[row] = RowDot(r, w, row * size, n);
                double minus = QuantizationErrorDouble(rotated, qMax);

                r[k] = saved;
                gradient[k] = (plus - minus) / (eps * 2.0);
            }

            rotated[row] = original;
        }

        return FromRowMajor(ConversionsHelper.FromDoubles<T>(gradient), size);
    }

    private static double RowDot(double[] r, double[] w, int offset, int n)
    {
        double sum = 0;
        for (int c = 0; c < n; c++) sum += r[offset + c] * w[c];
        return sum;
    }

    // ApplyRotation: each block of `size` weights times the leading blockLen x blockLen part of the rotation.
    private static void ApplyRotationDirectCpu(ReadOnlySpan<T> weights, ReadOnlySpan<T> rotation, T[] result, int size, int columns)
    {
        int n = weights.Length;
        var w = ToDoubleArray(weights);
        var r = ToDoubleArray(rotation);
        var output = new double[n];
        for (int blockStart = 0; blockStart < n; blockStart += size)
        {
            int blockLen = Math.Min(blockStart + size, n) - blockStart;
            for (int i = 0; i < blockLen; i++)
            {
                double sum = 0;
                for (int c = 0; c < blockLen; c++) sum += r[i * columns + c] * w[blockStart + c];
                output[blockStart + i] = sum;
            }
        }

        ConversionsHelper.FromDoubles<T>(output, result);
    }

    // QuantizeSymmetric with the already-guarded scale: clamp(round(x / scale), -qMax, qMax) * scale. float divides
    // and multiplies in float, as the engine does for float vectors; the rounding is Math.Round in double either way.
    private static void QuantizeSymmetricDirectCpu(ReadOnlySpan<T> source, T[] destination, T scale, T qMax)
    {
        int n = source.Length;
        if (typeof(T) == typeof(float))
        {
            float s = Unsafe.As<T, float>(ref scale), q = Unsafe.As<T, float>(ref qMax);
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(source));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(destination.AsSpan()));
            for (int i = 0; i < n; i++)
            {
                float rounded = (float)Math.Round((double)(Unsafe.Add(ref src, i) / s));
                float clamped = rounded < -q ? -q : rounded > q ? q : rounded;
                Unsafe.Add(ref dst, i) = clamped * s;
            }
        }
        else
        {
            double s = Unsafe.As<T, double>(ref scale), q = Unsafe.As<T, double>(ref qMax);
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(source));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(destination.AsSpan()));
            for (int i = 0; i < n; i++)
            {
                double rounded = Math.Round(Unsafe.Add(ref src, i) / s);
                double clamped = rounded < -q ? -q : rounded > q ? q : rounded;
                Unsafe.Add(ref dst, i) = clamped * s;
            }
        }
    }

    private static Matrix<T> FromRowMajor(T[] values, int size)
    {
        var matrix = new Matrix<T>(size, size);
        values.AsSpan().CopyTo(matrix.AsWritableSpan());
        return matrix;
    }
}

using AiDotNet.Interfaces;

namespace AiDotNet.LoRA.Adapters;

/// <summary>
/// LoftQ (LoRA-Fine-Tuning-Quantized) adapter that combines quantization and LoRA with improved initialization.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// LoftQ improves upon QLoRA by using an alternating optimization strategy during initialization
/// to find better LoRA adapter parameters for quantized models. Instead of simply quantizing
/// a pre-trained model and adding LoRA on top, LoftQ alternates between:
/// 1. Optimizing the quantization of the base weights
/// 2. Optimizing the LoRA adapter matrices to compensate for quantization error
/// </para>
/// <para>
/// <b>Key Features:</b>
/// - Alternating optimization between quantization and LoRA initialization
/// - Better initialization than naive quantization + LoRA
/// - Supports both 4-bit INT4 and NF4 quantization
/// - Reduces the gap between quantized and full-precision fine-tuning
/// - Compatible with all QLoRA features (double quantization, block-wise quantization)
/// </para>
/// <para>
/// <b>How LoftQ Differs from QLoRA:</b>
/// QLoRA:
/// 1. Quantize pre-trained weights
/// 2. Initialize LoRA randomly
/// 3. Fine-tune LoRA only
///
/// LoftQ:
/// 1. Start with pre-trained weights
/// 2. Alternate K times:
///    a. Fix LoRA, optimize quantization
///    b. Fix quantization, optimize LoRA (via SVD to minimize error)
/// 3. Fine-tune LoRA only
///
/// This alternating initialization creates better starting LoRA parameters that compensate
/// for quantization error from the beginning, leading to better final performance.
/// </para>
/// <para>
/// <b>Alternating Optimization Process:</b>
/// For K iterations (typically 3-5):
/// - Quantization step: Quantize W to get Q, keeping A and B fixed
/// - LoRA step: Update A and B to minimize ||W - (Q + AB)||, keeping Q fixed
///
/// This ensures the LoRA adapter specifically compensates for quantization error,
/// rather than learning generic adaptations.
/// </para>
/// <para>
/// <b>Memory Efficiency:</b>
/// Same as QLoRA - base weights in 4-bit, LoRA in full precision:
/// - 75% memory reduction on base weights
/// - Only LoRA parameters trainable (typically 0.1-1% of model size)
/// - Additional one-time cost during initialization for alternating optimization
/// </para>
/// <para>
/// <b>For Beginners:</b> LoftQ is an improved version of QLoRA that starts with better settings.
///
/// Think of it like this:
/// - QLoRA: Compress your model, then add random corrections, then train
/// - LoftQ: Compress your model, figure out what corrections are needed upfront, then train
///
/// The key insight: If we're going to compress the weights anyway, let's make sure our
/// correction layer (LoRA) is specifically designed to fix compression errors!
///
/// The process:
/// 1. Start with your pre-trained model
/// 2. Repeatedly:
///    - Try different compressions
///    - Adjust LoRA to compensate for compression error
///    - Pick the best combination
/// 3. Now train LoRA (which already knows how to fix compression issues)
///
/// Benefits:
/// - Better starting point for training
/// - Converges faster during fine-tuning
/// - Better final accuracy than QLoRA with same memory usage
/// - Still only trains LoRA (same efficiency as QLoRA)
///
/// Trade-offs:
/// - Longer initialization time (worth it for better results)
/// - Same runtime memory and speed as QLoRA
/// - More complex implementation
/// </para>
/// <para>
/// <b>Research Background:</b>
/// LoftQ was introduced in "LoftQ: LoRA-Fine-Tuning-Aware Quantization" (Li et al., 2023).
/// It addresses a key limitation of QLoRA: random LoRA initialization doesn't account for
/// the specific quantization errors introduced. By using alternating optimization, LoftQ
/// creates LoRA parameters that are "aware" of the quantization, leading to better downstream
/// fine-tuning performance with no additional runtime cost.
/// </para>
/// <para>
/// <b>When to Use LoftQ vs QLoRA:</b>
/// - Use LoftQ when: Training accuracy is critical, willing to spend extra time on initialization
/// - Use QLoRA when: Fast experimentation needed, initialization time is critical
/// - Both have identical runtime memory and speed characteristics
/// </para>
/// </remarks>
public partial class LoftQAdapter<T> : LoRAAdapterBase<T>
{
    /// <summary>
    /// Specifies the type of 4-bit quantization to use for base layer weights.
    /// </summary>
    /// <remarks>
    /// Same quantization types as QLoRA. The alternating optimization works with both.
    /// </remarks>
    public enum QuantizationType
    {
        /// <summary>
        /// 4-bit integer quantization with uniform spacing (-8 to 7).
        /// </summary>
        INT4,

        /// <summary>
        /// 4-bit Normal Float quantization optimized for normally distributed weights.
        /// </summary>
        /// <remarks>
        /// Recommended for most neural network weights. NF4 with LoftQ initialization
        /// provides the best accuracy-memory trade-off.
        /// </remarks>
        NF4
    }

    /// <summary>
    /// The type of quantization used for base layer weights.
    /// </summary>
    private readonly QuantizationType _quantizationType;

    /// <summary>
    /// Whether to use double quantization for quantization constants.
    /// </summary>
    private readonly bool _useDoubleQuantization;

    /// <summary>
    /// The block size for quantization.
    /// </summary>
    private readonly int _quantizationBlockSize;

    /// <summary>
    /// Number of alternating optimization iterations during initialization.
    /// </summary>
    /// <remarks>
    /// Typical values: 3-5 iterations. More iterations improve initialization quality
    /// but increase initialization time. Empirically, 3-5 iterations provide good
    /// balance between quality and speed.
    /// </remarks>
    private readonly int _numAlternatingIterations;

    /// <summary>
    /// Quantized base layer weights stored as 4-bit values.
    /// </summary>
    private byte[]? _quantizedWeights;

    /// <summary>
    /// Scale factors for dequantization (one per quantization block).
    /// </summary>
    private T[]? _quantizationScales;

    /// <summary>
    /// Zero points for asymmetric quantization (one per quantization block).
    /// </summary>
    private T[]? _quantizationZeroPoints;

    /// <summary>
    /// Cached dequantized weights for forward pass.
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    [AiDotNet.Attributes.KeepsActivation("Cached dequantized base layer weights reused across forward passes")]
    private Matrix<T>? _dequantizedWeights;

    /// <summary>
    /// NF4 quantization lookup table (16 values optimized for normal distribution).
    /// </summary>
    private static readonly double[] _nf4Table = new double[]
    {
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0
    };

    /// <summary>
    /// Gets the quantization type used for base layer weights.
    /// </summary>
    public QuantizationType Quantization => _quantizationType;

    /// <summary>
    /// Gets whether double quantization is enabled.
    /// </summary>
    public bool UsesDoubleQuantization => _useDoubleQuantization;

    /// <summary>
    /// Gets the quantization block size.
    /// </summary>
    public int BlockSize => _quantizationBlockSize;

    /// <summary>
    /// Gets the number of alternating optimization iterations used during initialization.
    /// </summary>
    public int AlternatingIterations => _numAlternatingIterations;

    /// <summary>
    /// Initializes a new LoftQ adapter with alternating optimization for improved initialization.
    /// </summary>
    /// <param name="baseLayer">The Dense or FullyConnected layer to adapt with LoftQ.</param>
    /// <param name="rank">The rank of the LoRA decomposition.</param>
    /// <param name="alpha">The LoRA scaling factor (defaults to rank if negative).</param>
    /// <param name="numAlternatingIterations">Number of alternating optimization iterations for initialization (default: 5).</param>
    /// <param name="quantizationType">The type of 4-bit quantization to use (default: NF4).</param>
    /// <param name="useDoubleQuantization">Whether to use double quantization for constants (default: true).</param>
    /// <param name="quantizationBlockSize">The block size for quantization (default: 64).</param>
    /// <param name="freezeBaseLayer">Whether to freeze the base layer's parameters during training (default: true).</param>
    /// <exception cref="ArgumentNullException">Thrown when baseLayer is null.</exception>
    /// <exception cref="ArgumentException">Thrown when the base layer doesn't have 1D input/output shapes or when parameters are invalid.</exception>
    /// <remarks>
    /// <para>
    /// This constructor performs LoftQ initialization using alternating optimization:
    /// 1. Extracts base layer weights
    /// 2. For K iterations:
    ///    a. Quantize current weights
    ///    b. Compute quantization error
    ///    c. Update LoRA to minimize error (via SVD)
    ///    d. Update weights = quantized + LoRA
    /// 3. Store final quantized weights and LoRA parameters
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Creating a LoftQ adapter takes longer than QLoRA because
    /// we're doing smart initialization. Here's what happens:
    ///
    /// Parameters:
    /// - baseLayer: Your existing layer to compress and adapt
    /// - rank: LoRA adapter size (lower = more efficient)
    /// - alpha: LoRA strength
    /// - numAlternatingIterations: How many times to optimize initialization (3-5 is good)
    /// - quantizationType: NF4 recommended for best results
    /// - Other parameters: Same as QLoRA
    ///
    /// Initialization process (this happens once):
    /// 1. Look at your original weights
    /// 2. Try compressing them
    /// 3. See what errors compression creates
    /// 4. Adjust LoRA to fix those errors
    /// 5. Repeat steps 2-4 several times to find the best combination
    /// 6. Save the optimized compression and LoRA
    ///
    /// This extra work during initialization pays off with better training results!
    /// </para>
    /// </remarks>
    public LoftQAdapter(
        ILayer<T> baseLayer,
        int rank,
        double alpha = -1,
        int numAlternatingIterations = 5,
        QuantizationType quantizationType = QuantizationType.NF4,
        bool useDoubleQuantization = true,
        int quantizationBlockSize = 64,
        bool freezeBaseLayer = true)
        : base(baseLayer, rank, alpha, freezeBaseLayer)
    {
        // Validate base layer
        if (baseLayer.GetInputShape().Length != 1 || baseLayer.GetOutputShape().Length != 1)
        {
            throw new ArgumentException("LoftQAdapter only supports layers with 1D input/output shapes (Dense/FullyConnected layers)", nameof(baseLayer));
        }

        if (quantizationBlockSize <= 0)
        {
            throw new ArgumentException("Quantization block size must be positive", nameof(quantizationBlockSize));
        }

        if (numAlternatingIterations < 1)
        {
            throw new ArgumentException("Number of alternating iterations must be at least 1", nameof(numAlternatingIterations));
        }

        _quantizationType = quantizationType;
        _useDoubleQuantization = useDoubleQuantization;
        _quantizationBlockSize = quantizationBlockSize;
        _numAlternatingIterations = numAlternatingIterations;

        // Perform LoftQ initialization with alternating optimization
        PerformLoftQInitialization();
    }

    /// <summary>
    /// Performs LoftQ initialization using alternating optimization between quantization and LoRA.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is the core LoftQ algorithm:
    /// 1. Extract base layer weights W
    /// 2. For K iterations:
    ///    a. Quantize what the low-rank term does not cover: Q = Quantize(W - L), with L = 0 at first
    ///    b. Compute residual: R = W - Q
    ///    c. Decompose residual via SVD: R ≈ U * S * V^T
    ///    d. Set the LoRA factors so their scaled product is the top-rank part of R: L = U_r S_r V_r^T
    ///    (Algorithm 1 of Li et al., 2023: Q_t = q_N(W - A_{t-1} B_{t-1}^T), A_t B_t^T = SVD_r(W - Q_t))
    /// 3. Store final Q as quantized weights, final A and B as LoRA parameters
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This is where the "smart initialization" happens.
    ///
    /// The algorithm:
    /// - Start with your original weights W
    /// - Repeat several times:
    ///   1. Compress what LoRA does not already cover (W - LoRA, just W the first time) to get Q
    ///   2. Calculate error: R = W - Q (what we lost in compression)
    ///   3. Use math (SVD) to find the best LoRA matrices that approximate R
    ///   4. Go back to step 1 with the new LoRA correction
    ///
    /// Why alternate?
    /// - Each iteration, LoRA learns to fix compression errors better
    /// - Each iteration, compression is done knowing LoRA will help
    /// - They work together to find the best combination
    ///
    /// Result: LoRA starts already knowing how to compensate for compression!
    /// </para>
    /// </remarks>
    private void PerformLoftQInitialization()
    {
        // Get base layer parameters
        Vector<T> baseParams = _baseLayer.GetParameters();
        int inputSize = GetInputShape()[0];
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];

        // Extract weights as [outputSize, inputSize], whatever order the base layer stores them in
        // (DenseLayer input-major, FullyConnectedLayer output-major)
        Matrix<T> weights = ReadOutputMajorBaseWeights(baseParams, outputSize, inputSize);

        // The part of W the quantizer has to represent: W - L, with no low-rank term yet
        Matrix<T> currentWeights = weights.Clone();

        // Alternating optimization loop
        for (int iter = 0; iter < _numAlternatingIterations; iter++)
        {
            // Step 1: Quantize the part of W the low-rank term does not cover: Q = q(W - L)
            QuantizeWeights(currentWeights);

            // Step 2: Dequantize to get Q
            Matrix<T> quantizedWeights = DequantizeWeights();

            // Step 3: Compute residual R = W - Q
            Matrix<T> residual = Engine.MatrixSubtract(weights, quantizedWeights);


            // Step 4: Decompose residual via SVD and update LoRA matrices
            UpdateLoRAFromResidual(residual);

            // Step 5: The next quantization target is W - L (for next iteration)
            // MergeWeights() is [inputSize, outputSize]; its transpose lines up with W.
            Matrix<T> loraWeights = _loraLayer.MergeWeights();
            currentWeights = Engine.MatrixSubtract(weights, Engine.MatrixTranspose(loraWeights));
        }

        // Final quantization (already done in last iteration)
        // LoRA parameters are also set from last iteration

        // Apply double quantization if enabled
        if (_useDoubleQuantization)
        {
            DoubleQuantizeScales();
        }

        // Update parameter vector
    }

    /// <summary>
    /// Updates LoRA matrices A and B to minimize the residual via SVD decomposition.
    /// </summary>
    /// <param name="residual">The residual matrix to decompose (W - Q).</param>
    /// <remarks>
    /// <para>
    /// Uses SVD to decompose the residual and extract low-rank approximation:
    /// - Compute SVD: R = U * S * V^T
    /// - Take rank-r approximation: R_approx = U[:, :r] * S[:r, :r] * V^T[:r, :]
    /// - Set LoRA matrices: B = U[:, :r] * sqrt(S[:r, :r]), A = sqrt(S[:r, :r]) * V^T[:r, :]
    /// - This ensures BA ≈ R with minimal error in Frobenius norm
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This uses a mathematical technique called SVD to find the best
    /// LoRA matrices that approximate the compression error.
    ///
    /// Think of it like:
    /// - You have a big error matrix (difference between original and compressed)
    /// - SVD finds the "most important patterns" in that error
    /// - We keep only the top 'rank' patterns (low-rank approximation)
    /// - Split these patterns into two smaller matrices A and B
    /// - When multiplied, A * B ≈ error, but using much fewer parameters!
    ///
    /// This is mathematically optimal - no other rank-r approximation can do better.
    /// </para>
    /// </remarks>
    private void UpdateLoRAFromResidual(Matrix<T> residual)
    {
        int outputSize = residual.Rows;
        int inputSize = residual.Columns;
        int rank = _loraLayer.Rank;

        // Compute SVD of the residual: R = U * S * V^T ([outputSize, inputSize]).
        var svd = new AiDotNet.DecompositionMethods.MatrixDecomposition.SvdDecomposition<T>(residual);

        // The LoRA layer applies input * A * B * scaling with A: [inputSize, rank] and
        // B: [rank, outputSize], i.e. the weight (A * B * scaling)^T. Matching R with the top-r
        // components needs A * B * scaling = V_r * S_r * U_r^T, so with d = sqrt(S_r / scaling):
        //   A = V_r * diag(d),  B = diag(d) * U_r^T
        T scaling = _loraLayer.Scaling;
        Tensor<T> sqrtScaled = Engine.TensorSqrt(Engine.TensorDivideScalar(
            Tensor<T>.FromVector(svd.S.GetSubVector(0, rank)), scaling));
        Tensor<T> matrixA = Engine.TensorMultiply(
            Tensor<T>.FromMatrix(Engine.MatrixTranspose(svd.Vt.GetSubMatrix(0, 0, rank, inputSize))),
            Engine.Reshape(sqrtScaled, [1, rank]));
        Tensor<T> matrixB = Engine.TensorMultiply(
            Tensor<T>.FromMatrix(Engine.MatrixTranspose(svd.U.GetSubMatrix(0, 0, outputSize, rank))),
            Engine.Reshape(sqrtScaled, [rank, 1]));

        // Parameter layout: [A row-major, B row-major, unchanged tail parameters]
        Vector<T> currentParams = _loraLayer.GetParameters();
        int factorCount = inputSize * rank + rank * outputSize;
        Vector<T> loraParams = currentParams.Length > factorCount
            ? Vector<T>.Concatenate(
                matrixA.ToVector(), matrixB.ToVector(),
                currentParams.GetSubVector(factorCount, currentParams.Length - factorCount))
            : Vector<T>.Concatenate(matrixA.ToVector(), matrixB.ToVector());

        // Update LoRA layer with new parameters
        _loraLayer.SetParameters(loraParams);
    }

    /// <summary>
    /// Quantizes a weight matrix to 4-bit precision.
    /// </summary>
    /// <param name="weights">The weight matrix to quantize.</param>
    private void QuantizeWeights(Matrix<T> weights)
    {
        int outputSize = weights.Rows;
        int inputSize = weights.Columns;
        int weightCount = outputSize * inputSize;

        // Flatten weights for quantization
        double[] flatWeights = Tensor<T>.FromMatrix(weights).Cast<double>().ToArray();

        // Quantize in blocks
        int numBlocks = (weightCount + _quantizationBlockSize - 1) / _quantizationBlockSize;
        _quantizedWeights = new byte[(weightCount + 1) / 2]; // 2 values per byte
        double[] scalesDouble = new double[numBlocks];
        double[] zeroPointsDouble = new double[numBlocks];

        for (int blockIdx = 0; blockIdx < numBlocks; blockIdx++)
        {
            int blockStart = blockIdx * _quantizationBlockSize;
            int blockEnd = Math.Min(blockStart + _quantizationBlockSize, weightCount);

            // Find min/max for this block
            double minVal = flatWeights[blockStart];
            double maxVal = flatWeights[blockStart];
            for (int i = blockStart + 1; i < blockEnd; i++)
            {
                if (flatWeights[i] < minVal)
                    minVal = flatWeights[i];
                if (flatWeights[i] > maxVal)
                    maxVal = flatWeights[i];
            }

            // Compute scale and zero point
            double range = maxVal - minVal;

            // Guard against zero range (constant weights in block)
            // When minVal == maxVal, all values are identical, so we use a sentinel scale
            double scale = Math.Abs(range) < 1e-8 ? 1.0 : range / 15.0;
            double zeroPoint = minVal;

            scalesDouble[blockIdx] = scale;
            zeroPointsDouble[blockIdx] = zeroPoint;

            // Quantize values in this block
            for (int i = blockStart; i < blockEnd; i++)
            {
                byte quantizedValue = QuantizeValueDouble(flatWeights[i], scale, zeroPoint);

                // Pack two 4-bit values per byte
                int byteIdx = i / 2;
                if (i % 2 == 0)
                {
                    _quantizedWeights[byteIdx] = (byte)(quantizedValue & 0x0F);
                }
                else
                {
                    _quantizedWeights[byteIdx] |= (byte)((quantizedValue & 0x0F) << 4);
                }
            }
        }

        _quantizationScales = new Tensor<double>(scalesDouble, [numBlocks]).Cast<T>().ToArray();
        _quantizationZeroPoints = new Tensor<double>(zeroPointsDouble, [numBlocks]).Cast<T>().ToArray();
    }

    private byte QuantizeValueDouble(double value, double scale, double zeroPoint)
    {
        if (_quantizationType == QuantizationType.NF4)
        {
            double range = scale * 15.0;
            double normalizedValue = (value - zeroPoint) / range;
            normalizedValue = Math.Max(-1.0, Math.Min(1.0, normalizedValue));

            int closestIdx = 0;
            double minDistance = Math.Abs(normalizedValue - _nf4Table[0]);
            for (int i = 1; i < _nf4Table.Length; i++)
            {
                double distance = Math.Abs(normalizedValue - _nf4Table[i]);
                if (distance < minDistance)
                {
                    minDistance = distance;
                    closestIdx = i;
                }
            }

            return (byte)closestIdx;
        }
        else
        {
            if (Math.Abs(scale) < 1e-8)
            {
                return 7;
            }

            double scaledValue = (value - zeroPoint) / scale;
            int quantized = (int)Math.Round(scaledValue);
            quantized = Math.Max(0, Math.Min(15, quantized));
            return (byte)quantized;
        }
    }

    /// <summary>
    /// Quantizes a single value to 4-bit.
    /// </summary>
    private byte QuantizeValue(T value, T scale, T zeroPoint)
    {
        if (_quantizationType == QuantizationType.NF4)
        {
            return QuantizeNF4(value, scale, zeroPoint);
        }
        else
        {
            return QuantizeINT4(value, scale, zeroPoint);
        }
    }

    /// <summary>
    /// Quantizes a value using 4-bit integer quantization.
    /// </summary>
    private byte QuantizeINT4(T value, T scale, T zeroPoint)
    {
        // Guard against zero or near-zero scale to avoid division by zero
        double scaleDouble = Convert.ToDouble(scale);
        if (Math.Abs(scaleDouble) < 1e-8)
        {
            // If range is zero, all values in block are same - map to middle of quantization range
            return 7;
        }

        T normalized = NumOps.Divide(NumOps.Subtract(value, zeroPoint), scale);
        double scaledValue = Convert.ToDouble(normalized);
        int quantized = (int)Math.Round(scaledValue);
        quantized = Math.Max(0, Math.Min(15, quantized));
        return (byte)quantized;
    }

    /// <summary>
    /// Quantizes a value using 4-bit Normal Float quantization.
    /// </summary>
    private byte QuantizeNF4(T value, T scale, T zeroPoint)
    {
        T range = NumOps.Multiply(scale, NumOps.FromDouble(15.0));
        T normalized = NumOps.Divide(NumOps.Subtract(value, zeroPoint), range);
        double normalizedValue = Convert.ToDouble(normalized);
        normalizedValue = Math.Max(-1.0, Math.Min(1.0, normalizedValue));

        // Find closest NF4 table entry
        int closestIdx = 0;
        double minDistance = Math.Abs(normalizedValue - _nf4Table[0]);
        for (int i = 1; i < _nf4Table.Length; i++)
        {
            double distance = Math.Abs(normalizedValue - _nf4Table[i]);
            if (distance < minDistance)
            {
                minDistance = distance;
                closestIdx = i;
            }
        }

        return (byte)closestIdx;
    }

    /// <summary>
    /// Dequantizes the stored 4-bit weights back to full precision.
    /// </summary>
    private Matrix<T> DequantizeWeights()
    {
        if (_quantizedWeights == null || _quantizationScales == null || _quantizationZeroPoints == null)
        {
            throw new InvalidOperationException("Weights have not been quantized");
        }

        int inputSize = GetInputShape()[0];
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];
        int weightCount = inputSize * outputSize;

        T[] dequantized = new T[weightCount];

        for (int i = 0; i < weightCount; i++)
        {
            int blockIdx = i / _quantizationBlockSize;
            T scale = _quantizationScales[blockIdx];
            T zeroPoint = _quantizationZeroPoints[blockIdx];

            // Unpack 4-bit value
            int byteIdx = i / 2;
            byte quantizedValue;
            if (i % 2 == 0)
            {
                quantizedValue = (byte)(_quantizedWeights[byteIdx] & 0x0F);
            }
            else
            {
                quantizedValue = (byte)((_quantizedWeights[byteIdx] >> 4) & 0x0F);
            }

            dequantized[i] = DequantizeValue(quantizedValue, scale, zeroPoint);
        }

        // Convert to matrix [outputSize, inputSize]
        return new Tensor<T>(dequantized, [outputSize, inputSize]).ToMatrix();
    }

    /// <summary>
    /// Dequantizes a single 4-bit value.
    /// </summary>
    private T DequantizeValue(byte quantizedValue, T scale, T zeroPoint)
    {
        if (_quantizationType == QuantizationType.NF4)
        {
            return DequantizeNF4(quantizedValue, scale, zeroPoint);
        }
        else
        {
            return DequantizeINT4(quantizedValue, scale, zeroPoint);
        }
    }

    /// <summary>
    /// Dequantizes a 4-bit integer value.
    /// </summary>
    private T DequantizeINT4(byte quantizedValue, T scale, T zeroPoint)
    {
        T normalized = NumOps.FromDouble(quantizedValue);
        T scaled = NumOps.Multiply(normalized, scale);
        return NumOps.Add(scaled, zeroPoint);
    }

    /// <summary>
    /// Dequantizes a 4-bit Normal Float value.
    /// </summary>
    private T DequantizeNF4(byte quantizedValue, T scale, T zeroPoint)
    {
        double normalizedValue = _nf4Table[quantizedValue];
        T range = NumOps.Multiply(scale, NumOps.FromDouble(15.0));
        T scaled = NumOps.Multiply(NumOps.FromDouble(normalizedValue), range);
        return NumOps.Add(scaled, zeroPoint);
    }

    /// <summary>
    /// Applies double quantization to scale factors.
    /// </summary>
    private void DoubleQuantizeScales()
    {
        // Simplified implementation - in production, would quantize scales to 8-bit
        // For this implementation, we keep scales in full precision
    }

    /// <summary>
    /// Performs the forward pass through quantized base layer and LoRA.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Combined output from quantized base and LoRA layers.</returns>
    /// <remarks>
    /// <para>
    /// Forward pass:
    /// 1. Dequantize base weights (cached)
    /// 2. Compute base output with dequantized weights
    /// 3. Compute LoRA output
    /// 4. Return sum
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This works exactly like QLoRA's forward pass:
    /// - Decompress the base weights
    /// - Run input through decompressed base
    /// - Run input through LoRA adapter
    /// - Add results together
    ///
    /// The difference from QLoRA is invisible here - it's all in the initialization!
    /// LoftQ's better LoRA parameters lead to better combined results.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // Dequantize weights if not cached
        if (_dequantizedWeights == null)
        {
            _dequantizedWeights = DequantizeWeights();
        }

        // Compute base layer output with dequantized weights
        int batchSize = input.Shape[0];
        int inputSize = input.Shape.Length > 1 ? input.Shape[1] : input.Length;
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];

        // Compute: input * weights^T
        Tensor<T> baseOutputMatrix = Engine.TensorMatMul(
            Engine.Reshape(input, [batchSize, inputSize]),
            Tensor<T>.FromMatrix(Engine.MatrixTranspose(_dequantizedWeights)));

        // Add biases, broadcast over the batch (a base layer built without a bias has none)
        Vector<T> baseParams = _baseLayer.GetParameters();
        int weightCount = inputSize * outputSize;
        Tensor<T>? biasRows = BaseBiasRows(baseParams, weightCount, outputSize, batchSize);
        Tensor<T> baseOutput = biasRows is null ? baseOutputMatrix : Engine.TensorAdd(baseOutputMatrix, biasRows);

        // Forward through LoRA layer
        Tensor<T> loraOutput = _loraLayer.Forward(input);

        // Sum outputs
        Tensor<T> result = Engine.TensorAdd(baseOutput, loraOutput);

        return result;
    }

    /// <summary>
    /// Merges LoRA adaptation into base layer and returns merged layer.
    /// </summary>
    /// <returns>New DenseLayer with merged and optionally quantized weights.</returns>
    /// <remarks>
    /// <para>
    /// Merging process:
    /// 1. Dequantize base weights
    /// 2. Get LoRA weight contribution
    /// 3. Merge: W_merged = W_base + W_lora
    /// 4. Create new layer with merged weights
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> After training, you can "bake in" the LoRA improvements:
    /// - Decompress the base weights
    /// - Add the LoRA corrections
    /// - Create a single layer with all improvements
    /// - Optionally compress again for deployment
    ///
    /// This gives you a single efficient layer with all the benefits of LoftQ training!
    /// </para>
    /// </remarks>
    public override ILayer<T> MergeToOriginalLayer()
    {
        // Support both DenseLayer and FullyConnectedLayer
        DenseLayer<T>? denseBase = _baseLayer as DenseLayer<T>;
        FullyConnectedLayer<T>? fcBase = _baseLayer as FullyConnectedLayer<T>;

        if (denseBase == null && fcBase == null)
        {
            throw new InvalidOperationException("LoftQAdapter only supports DenseLayer or FullyConnectedLayer");
        }

        // Dequantize base weights
        Matrix<T> dequantizedBaseWeights = DequantizeWeights();

        // Get LoRA weights
        Matrix<T> loraWeights = _loraLayer.MergeWeights();

        // Merge
        int inputSize = GetInputShape()[0];
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];

        // Merge weights. dequantizedBaseWeights is [outputSize, inputSize] and MergeWeights() is
        // [inputSize, outputSize], so the LoRA delta is transposed. The sum is written back in the base
        // layer's own weight order (DenseLayer input-major, FullyConnectedLayer output-major); biases
        // are copied unchanged.
        Vector<T> baseParams = _baseLayer.GetParameters();
        Matrix<T> mergedWeights = Engine.MatrixAdd(dequantizedBaseWeights, Engine.MatrixTranspose(loraWeights));
        Vector<T> mergedParams = ReplaceBaseWeightsWithOutputMajor(baseParams, mergedWeights);

        // Use helper method to clone base layer and preserve activation function
        return CreateMergedLayerWithClone(mergedParams);
    }

    /// <summary>
    /// Resets the internal state of the adapter.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Clears cached data and resets both layers.
    /// Useful when starting a new batch or task.
    /// </para>
    /// </remarks>
    public override void ResetState()
    {
        base.ResetState();
        _dequantizedWeights = null;
    }
}

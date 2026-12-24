using AiDotNet.Interfaces;

namespace AiDotNet.LoRA.Adapters;

/// <summary>
/// QLoRA (Quantized LoRA) adapter for parameter-efficient fine-tuning with 4-bit quantized base weights.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// The wrapped layer's weights are rounded to 4-bit values and frozen, and full-precision LoRA matrices learn on top of them.
/// So the matrices also learn to make up for the rounding.
/// </para>
/// <para>
/// The rounded weights are still stored at full precision. This adapter shows what 4-bit weights do to a model's accuracy, but it
/// doesn't save memory yet.
/// </para>
/// <para>
/// <b>Quantization Types:</b>
/// - INT4: Uniform 4-bit integer quantization
/// - NF4 (4-bit Normal Float): levels that follow a normal distribution, as trained weights roughly do
/// </para>
/// <para>
/// To use it for a whole model, give <c>AiModelBuilder.ConfigureLoRA</c> a <see cref="DefaultLoRAConfiguration{T}"/> with a
/// <see cref="QLoRAAdapter{T}"/>. Dense layers get this adapter, other layers stay as they are.
/// </para>
/// <para>
/// <b>For Beginners:</b> Rounding a weight to 4 bits is like painting with 16 colours instead of millions. The small trainable
/// matrices correct what the rounding spoils and teach the model your task.
/// </para>
/// <para>
/// <b>Research Background:</b>
/// QLoRA was introduced in "QLoRA: Efficient Finetuning of Quantized LLMs" (Dettmers et al., 2023).
/// It enables fine-tuning of 65B parameter models on a single 48GB GPU by combining:
/// 1. 4-bit NormalFloat (NF4) quantization optimized for normally distributed weights
/// 2. Double quantization to reduce memory footprint of quantization constants
/// 3. Paged optimizers to handle memory spikes during gradient checkpointing
/// </para>
/// </remarks>
public partial class QLoRAAdapter<T> : LoRAAdapterBase<T>
{
    /// <summary>
    /// Specifies the type of 4-bit quantization to use for base layer weights.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This determines how we compress numbers from full precision to 4-bit.
    /// Think of it like choosing between different image compression algorithms - each has trade-offs.
    /// </para>
    /// </remarks>
    public enum QuantizationType
    {
        /// <summary>
        /// 4-bit integer quantization with uniform spacing (-8 to 7).
        /// </summary>
        /// <remarks>
        /// Simple linear quantization mapping 16 values uniformly across the range.
        /// Fast and straightforward, but not optimal for normally distributed weights.
        /// </remarks>
        INT4,

        /// <summary>
        /// 4-bit Normal Float quantization optimized for normally distributed weights.
        /// </summary>
        /// <remarks>
        /// Uses information-theoretically optimal quantization levels for normal distributions.
        /// Provides better accuracy for typical neural network weights at the same bit width.
        /// This is the recommended and default quantization type for QLoRA.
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
    /// <remarks>
    /// Double quantization quantizes the quantization constants themselves (e.g., scale factors)
    /// to save additional memory. This provides ~3-5% extra memory savings with negligible quality impact.
    /// </remarks>
    private readonly bool _useDoubleQuantization;

    /// <summary>
    /// The block size for quantization (number of values sharing the same quantization parameters).
    /// </summary>
    /// <remarks>
    /// Smaller blocks provide finer-grained quantization (better accuracy, more memory for constants).
    /// Larger blocks use less memory for constants but may lose precision.
    /// Default: 64 (good balance between accuracy and memory).
    /// </remarks>
    private readonly int _quantizationBlockSize;

    /// <summary>
    /// Quantized base layer weights stored as 4-bit values.
    /// </summary>
    /// <remarks>
    /// Stored as packed bytes where each byte contains two 4-bit values.
    /// Shape matches the base layer's weight matrix.
    /// </remarks>
    private byte[]? _quantizedWeights;

    /// <summary>
    /// Scale factors for dequantization (one per quantization block).
    /// </summary>
    /// <remarks>
    /// These scaling factors are used to map 4-bit quantized values back to full precision.
    /// For double quantization, these are themselves quantized to save memory: the full-precision
    /// array is released and <see cref="_quantizedScaleCodes"/> holds 8-bit codes instead.
    /// </remarks>
    private T[]? _quantizationScales;

    /// <summary>
    /// 8-bit codes of the block scales when double quantization is on (null otherwise). A block's scale
    /// is <c>_scaleCodeOffset + code * _scaleCodeStep</c>.
    /// </summary>
    private byte[]? _quantizedScaleCodes;

    /// <summary>Smallest block scale: the offset of the 8-bit scale codes.</summary>
    private T _scaleCodeOffset = MathHelper.GetNumericOperations<T>().Zero;

    /// <summary>Step between consecutive 8-bit scale codes.</summary>
    private T _scaleCodeStep = MathHelper.GetNumericOperations<T>().Zero;

    /// <summary>
    /// Zero points for asymmetric quantization (one per quantization block).
    /// </summary>
    /// <remarks>
    /// Used for asymmetric quantization where the quantization range doesn't center on zero.
    /// Optional - set to null for symmetric quantization.
    /// </remarks>
    private T[]? _quantizationZeroPoints;

    /// <summary>
    /// NF4 quantization lookup table (16 values optimized for normal distribution).
    /// </summary>
    /// <remarks>
    /// These values are derived from optimal quantization for a standard normal distribution.
    /// They are NOT evenly spaced - more values near zero where probability mass is concentrated.
    /// </remarks>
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
    /// Initializes a new QLoRA adapter wrapping an existing Dense or FullyConnected layer.
    /// </summary>
    /// <param name="baseLayer">The Dense or FullyConnected layer to adapt with QLoRA.</param>
    /// <param name="rank">The rank of the LoRA decomposition.</param>
    /// <param name="alpha">The LoRA scaling factor (defaults to rank if negative).</param>
    /// <param name="quantizationType">The type of 4-bit quantization to use (default: NF4).</param>
    /// <param name="useDoubleQuantization">Whether to use double quantization for constants (default: true).</param>
    /// <param name="quantizationBlockSize">The block size for quantization (default: 64).</param>
    /// <param name="freezeBaseLayer">Whether to freeze the base layer's parameters during training (default: true, recommended for QLoRA).</param>
    /// <exception cref="ArgumentNullException">Thrown when baseLayer is null.</exception>
    /// <exception cref="ArgumentException">Thrown when the base layer doesn't have 1D input/output shapes or when block size is invalid.</exception>
    /// <remarks>
    /// <para>
    /// The constructor quantizes the base layer's weights immediately to save memory.
    /// LoRA matrices are initialized normally and remain in full precision.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This creates a QLoRA adapter that wraps your existing layer.
    ///
    /// Parameters explained:
    /// - baseLayer: The layer you want to compress and adapt (e.g., a Dense layer)
    /// - rank: How many parameters for the LoRA adapter (lower = more efficient)
    /// - alpha: How strong the LoRA corrections are
    /// - quantizationType: NF4 (recommended) or INT4 (simpler but less accurate)
    /// - useDoubleQuantization: true (recommended) saves extra 3-5% memory
    /// - quantizationBlockSize: 64 (recommended) balances accuracy and memory
    /// - freezeBaseLayer: true (recommended) - only train the LoRA adapter, not the base weights
    ///
    /// After construction, the base layer's weights are immediately compressed to 4-bit,
    /// freeing up 75% of the memory they were using!
    /// </para>
    /// </remarks>
    public QLoRAAdapter(
        ILayer<T> baseLayer,
        int rank,
        double alpha = -1,
        QuantizationType quantizationType = QuantizationType.NF4,
        bool useDoubleQuantization = true,
        int quantizationBlockSize = 64,
        bool freezeBaseLayer = true)
        : base(baseLayer, rank, alpha, freezeBaseLayer)
    {
        // Validate base layer has single-dimensional input/output (specific to Dense layers)
        if (baseLayer.GetInputShape().Length != 1 || baseLayer.GetOutputShape().Length != 1)
        {
            throw new ArgumentException("QLoRAAdapter only supports layers with 1D input/output shapes (Dense/FullyConnected layers)", nameof(baseLayer));
        }

        if (quantizationBlockSize <= 0)
        {
            throw new ArgumentException("Quantization block size must be positive", nameof(quantizationBlockSize));
        }

        _quantizationType = quantizationType;
        _useDoubleQuantization = useDoubleQuantization;
        _quantizationBlockSize = quantizationBlockSize;

        // Quantize base layer weights immediately to save memory
        QuantizeBaseLayerWeights();
    }

    /// <summary>
    /// Quantizes the base layer's weights to 4-bit precision.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method extracts the weight matrix from the base layer and quantizes it
    /// using the specified quantization type. The quantized weights and quantization
    /// parameters (scales, zero points) are stored for later dequantization.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This is where the magic happens - we compress the weights
    /// from full precision (2 bytes per value) to 4-bit (0.5 bytes per value).
    ///
    /// The process:
    /// 1. Get the full-precision weights from the base layer
    /// 2. Split them into blocks (e.g., 64 values per block)
    /// 3. For each block, find the best way to map values to 4-bit
    /// 4. Store the compressed values and the mapping parameters
    /// </para>
    /// </remarks>
    private void QuantizeBaseLayerWeights()
    {
        // Get base layer parameters
        Vector<T> baseParams = _baseLayer.GetParameters();

        // Parameters are stored as [weights..., biases...]. DenseLayer keeps its weights input-major and
        // FullyConnectedLayer output-major; the quantized copy is always output-major
        // ([outputSize, inputSize] row-major), the layout DequantizeWeights and the forward pass read.
        int inputSize = GetInputShape()[0];
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];
        int weightCount = inputSize * outputSize;

        // Extract weights (skip biases)
        T[] weights = ReadOutputMajorBaseWeights(baseParams, outputSize, inputSize).ToRowVector().ToArray();

        // Quantize weights in blocks
        int numBlocks = (weightCount + _quantizationBlockSize - 1) / _quantizationBlockSize;
        _quantizedWeights = new byte[(weightCount + 1) / 2]; // 2 values per byte
        _quantizationScales = new T[numBlocks];
        _quantizedScaleCodes = null;
        _quantizationZeroPoints = new T[numBlocks];

        T zero = NumOps.Zero;
        for (int blockIdx = 0; blockIdx < numBlocks; blockIdx++)
        {
            int blockStart = blockIdx * _quantizationBlockSize;
            int blockEnd = Math.Min(blockStart + _quantizationBlockSize, weightCount);
            int blockLength = blockEnd - blockStart;

            // Find min/max for this block
            T minVal = weights[blockStart];
            T maxVal = weights[blockStart];
            for (int i = blockStart + 1; i < blockEnd; i++)
            {
                if (NumOps.LessThan(weights[i], minVal))
                    minVal = weights[i];
                if (NumOps.GreaterThan(weights[i], maxVal))
                    maxVal = weights[i];
            }

            // INT4 spreads 16 even steps from the smallest to the largest weight. NF4's levels lie between -1 and 1 and are
            // multiplied by the largest absolute weight. A block of equal weights gets a tiny range instead of zero.
            bool normalFloat = _quantizationType == QuantizationType.NF4;
            double low = Convert.ToDouble(minVal), high = Convert.ToDouble(maxVal);
            double range = Math.Max(normalFloat ? Math.Max(Math.Abs(low), Math.Abs(high)) : high - low, 1e-12);
            T scale = NumOps.FromDouble(range / 15.0);
            T zeroPoint = normalFloat ? zero : minVal;

            _quantizationScales[blockIdx] = scale;
            _quantizationZeroPoints[blockIdx] = zeroPoint;

            // Quantize values in this block
            for (int i = blockStart; i < blockEnd; i++)
            {
                byte quantizedValue = QuantizeValue(weights[i], scale, zeroPoint);

                // Pack two 4-bit values per byte
                int byteIdx = i / 2;
                if (i % 2 == 0)
                {
                    // Lower 4 bits
                    _quantizedWeights[byteIdx] = (byte)(quantizedValue & 0x0F);
                }
                else
                {
                    // Upper 4 bits
                    _quantizedWeights[byteIdx] |= (byte)((quantizedValue & 0x0F) << 4);
                }
            }
        }

        // If using double quantization, quantize the scales themselves
        if (_useDoubleQuantization)
        {
            DoubleQuantizeScales();
        }

        // The layer computes with the rounded weights, so its activation, its bias, sequences, saving and copying work as in
        // any other LoRA adapter. The codes are not needed after that.
        _baseLayer.SetParameters(ReplaceBaseWeightsWithOutputMajor(baseParams, DequantizeWeights()));
        (_quantizedWeights, _quantizationScales, _quantizedScaleCodes, _quantizationZeroPoints) = (null, null, null, null);
    }

    /// <summary>
    /// Quantizes a single value to 4-bit using the specified scale and zero point.
    /// </summary>
    /// <param name="value">The value to quantize.</param>
    /// <param name="scale">The quantization scale factor.</param>
    /// <param name="zeroPoint">The quantization zero point.</param>
    /// <returns>A 4-bit quantized value (0-15).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This converts one full-precision number into a 4-bit value.
    /// It's like mapping a continuous color spectrum to just 16 colors - you lose some
    /// precision but save a lot of space.
    /// </para>
    /// </remarks>
    private byte QuantizeValue(T value, T scale, T zeroPoint)
    {
        if (_quantizationType == QuantizationType.NF4)
        {
            return QuantizeNF4(value, scale, zeroPoint);
        }
        else // INT4
        {
            return QuantizeINT4(value, scale, zeroPoint);
        }
    }

    /// <summary>
    /// Quantizes a value using 4-bit integer quantization.
    /// </summary>
    /// <param name="value">The value to quantize.</param>
    /// <param name="scale">The quantization scale factor.</param>
    /// <param name="zeroPoint">The quantization zero point.</param>
    /// <returns>A 4-bit quantized value (0-15).</returns>
    private byte QuantizeINT4(T value, T scale, T zeroPoint)
    {
        // Normalize to range [0, 1]
        T normalized = NumOps.Divide(NumOps.Subtract(value, zeroPoint), scale);

        // Scale to [0, 15] and round
        double scaledValue = Convert.ToDouble(normalized);
        int quantized = (int)Math.Round(scaledValue);

        // Clamp to [0, 15]
        quantized = Math.Max(0, Math.Min(15, quantized));

        return (byte)quantized;
    }

    /// <summary>
    /// Quantizes a value using 4-bit Normal Float quantization.
    /// </summary>
    /// <param name="value">The value to quantize.</param>
    /// <param name="scale">The quantization scale factor (used to normalize range).</param>
    /// <param name="zeroPoint">The quantization zero point (used to center range).</param>
    /// <returns>A 4-bit quantized value (0-15).</returns>
    /// <remarks>
    /// NF4 uses a lookup table optimized for normally distributed weights.
    /// The table values are not evenly spaced - more bins near zero where most weights are.
    /// </remarks>
    private byte QuantizeNF4(T value, T scale, T zeroPoint)
    {
        // Normalize to approximately [-1, 1] range
        T range = NumOps.Multiply(scale, NumOps.FromDouble(15.0));
        T normalized = NumOps.Divide(NumOps.Subtract(value, zeroPoint), range);
        double normalizedValue = Convert.ToDouble(normalized);

        // Clamp to [-1, 1]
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
    /// Applies double quantization to the scale factors to save additional memory.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Double quantization quantizes the quantization scale factors themselves to reduce
    /// memory overhead. This provides 3-5% additional memory savings with negligible impact
    /// on accuracy.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This is like compressing the compression parameters themselves.
    /// It's a clever trick to squeeze out every bit of memory savings!
    /// </para>
    /// </remarks>
    private void DoubleQuantizeScales()
    {
        if (_quantizationScales == null || _quantizationScales.Length == 0)
        {
            return;
        }

        // Find min/max scale
        Tensor<T> scales = new Tensor<T>(_quantizationScales, [_quantizationScales.Length]);
        T minScale = Engine.TensorMinValue(scales);
        T maxScale = Engine.TensorMaxValue(scales);

        // Compute meta-scale and meta-zero-point
        T scaleRange = NumOps.Subtract(maxScale, minScale);
        T metaScale = NumOps.Divide(scaleRange, NumOps.FromDouble(255.0)); // Use 8-bit for scales
        T metaZeroPoint = minScale;

        // Quantize the scales to 8-bit codes (not 4-bit: scale precision matters more), keep only the
        // codes and the two meta values, and release the full-precision scales. Equal scales give a
        // zero step and every code is 0.
        Tensor<T> codes = NumOps.GreaterThan(metaScale, NumOps.Zero)
            ? Engine.TensorClamp(
                Engine.TensorRound(Engine.TensorDivideScalar(Engine.TensorSubtractScalar(scales, metaZeroPoint), metaScale)),
                NumOps.Zero, NumOps.FromDouble(255.0))
            : new Tensor<T>([_quantizationScales.Length]);
        _quantizedScaleCodes = Array.ConvertAll(codes.Cast<int>().ToArray(), code => (byte)code);
        _scaleCodeOffset = metaZeroPoint;
        _scaleCodeStep = metaScale;
        _quantizationScales = null;
    }

    /// <summary>
    /// The block scales used for dequantization: the stored scales, or the decoded 8-bit scale codes
    /// (offset + code * step) when double quantization released them.
    /// </summary>
    private T[]? ResolveQuantizationScales()
    {
        if (_quantizedScaleCodes is null)
        {
            return _quantizationScales;
        }

        Tensor<T> codes = new Tensor<int>(Array.ConvertAll(_quantizedScaleCodes, code => (int)code), [_quantizedScaleCodes.Length]).Cast<T>();
        return Engine.TensorAddScalar(Engine.TensorMultiplyScalar(codes, _scaleCodeStep), _scaleCodeOffset).ToArray();
    }

    /// <summary>
    /// Dequantizes the stored 4-bit weights back to full precision.
    /// </summary>
    /// <returns>The dequantized weight matrix.</returns>
    /// <remarks>
    /// <para>
    /// This method unpacks the 4-bit quantized values and maps them back to full precision
    /// using the stored scale factors and zero points.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This is the reverse of quantization - we take the compressed
    /// 4-bit values and expand them back to full precision so we can use them in calculations.
    /// It's like decompressing a JPEG image before displaying it.
    /// </para>
    /// </remarks>
    private Matrix<T> DequantizeWeights()
    {
        T[]? scales = ResolveQuantizationScales();
        if (_quantizedWeights == null || scales == null || _quantizationZeroPoints == null)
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
            T scale = scales[blockIdx];
            T zeroPoint = _quantizationZeroPoints[blockIdx];

            // Unpack 4-bit value
            int byteIdx = i / 2;
            byte quantizedValue;
            if (i % 2 == 0)
            {
                // Lower 4 bits
                quantizedValue = (byte)(_quantizedWeights[byteIdx] & 0x0F);
            }
            else
            {
                // Upper 4 bits
                quantizedValue = (byte)((_quantizedWeights[byteIdx] >> 4) & 0x0F);
            }

            // Dequantize
            dequantized[i] = DequantizeValue(quantizedValue, scale, zeroPoint);
        }

        // Convert to matrix [outputSize, inputSize]: QuantizeBaseLayerWeights stored the weights output-major
        Matrix<T> weightMatrix = new Matrix<T>(outputSize, inputSize);
        for (int i = 0; i < weightCount; i++)
        {
            int row = i / inputSize;
            int col = i % inputSize;
            weightMatrix[row, col] = dequantized[i];
        }

        return weightMatrix;
    }

    /// <summary>
    /// Dequantizes a single 4-bit value back to full precision.
    /// </summary>
    /// <param name="quantizedValue">The 4-bit quantized value (0-15).</param>
    /// <param name="scale">The quantization scale factor.</param>
    /// <param name="zeroPoint">The quantization zero point.</param>
    /// <returns>The dequantized value in full precision.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This converts one 4-bit number back to full precision.
    /// It's the reverse of quantization - we map the 16 possible 4-bit values back
    /// to their approximate original values.
    /// </para>
    /// </remarks>
    private T DequantizeValue(byte quantizedValue, T scale, T zeroPoint)
    {
        if (_quantizationType == QuantizationType.NF4)
        {
            return DequantizeNF4(quantizedValue, scale, zeroPoint);
        }
        else // INT4
        {
            return DequantizeINT4(quantizedValue, scale, zeroPoint);
        }
    }

    /// <summary>
    /// Dequantizes a 4-bit integer value back to full precision.
    /// </summary>
    /// <param name="quantizedValue">The 4-bit quantized value (0-15).</param>
    /// <param name="scale">The quantization scale factor.</param>
    /// <param name="zeroPoint">The quantization zero point.</param>
    /// <returns>The dequantized value in full precision.</returns>
    private T DequantizeINT4(byte quantizedValue, T scale, T zeroPoint)
    {
        // Map [0, 15] back to original range
        T normalized = NumOps.FromDouble(quantizedValue);
        T scaled = NumOps.Multiply(normalized, scale);
        return NumOps.Add(scaled, zeroPoint);
    }

    /// <summary>
    /// Dequantizes a 4-bit Normal Float value back to full precision.
    /// </summary>
    /// <param name="quantizedValue">The 4-bit quantized value (0-15).</param>
    /// <param name="scale">The quantization scale factor.</param>
    /// <param name="zeroPoint">The quantization zero point.</param>
    /// <returns>The dequantized value in full precision.</returns>
    private T DequantizeNF4(byte quantizedValue, T scale, T zeroPoint)
    {
        // Look up value in NF4 table
        double normalizedValue = _nf4Table[quantizedValue];

        // Scale back to original range
        T range = NumOps.Multiply(scale, NumOps.FromDouble(15.0));
        T scaled = NumOps.Multiply(NumOps.FromDouble(normalizedValue), range);
        return NumOps.Add(scaled, zeroPoint);
    }

    /// <summary>
    /// Merges the LoRA adaptation into the base layer and returns a quantized merged layer.
    /// </summary>
    /// <returns>A new DenseLayer with LoRA weights merged and quantized.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the base layer type is not DenseLayer or FullyConnectedLayer.</exception>
    /// <remarks>
    /// <para>
    /// This method:
    /// 1. Dequantizes the base weights
    /// 2. Computes the LoRA weight contribution
    /// 3. Merges them together
    /// 4. Creates a new layer with merged weights
    /// 5. Optionally re-quantizes for deployment
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This "bakes in" your LoRA training into a single compressed layer.
    /// After training, you can:
    /// 1. Decompress the base weights
    /// 2. Add the LoRA corrections
    /// 3. Create a new layer with the improved weights
    /// 4. Optionally compress it again for deployment
    ///
    /// The result is a single layer that includes all the improvements from training,
    /// ready to use in production!
    /// </para>
    /// </remarks>
    public override ILayer<T> MergeToOriginalLayer()
    {
        // Support both DenseLayer and FullyConnectedLayer
        DenseLayer<T>? denseBase = _baseLayer as DenseLayer<T>;
        FullyConnectedLayer<T>? fcBase = _baseLayer as FullyConnectedLayer<T>;

        if (denseBase == null && fcBase == null)
        {
            throw new InvalidOperationException("QLoRAAdapter only supports DenseLayer or FullyConnectedLayer base layers");
        }

        // Get the LoRA weight contribution
        Matrix<T> loraWeights = _loraLayer.MergeWeights();

        // Merge: W_merged = W_base + W_lora
        int inputSize = GetInputShape()[0];
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];

        // Merge weights
        // loraWeights from MergeWeights() is [inputSize, outputSize], so its transpose lines up.
        // The sum is written back in the base layer's own weight order (DenseLayer input-major,
        // FullyConnectedLayer output-major); biases are copied unchanged (LoRA doesn't modify biases).
        Vector<T> baseParams = _baseLayer.GetParameters();
        Matrix<T> mergedWeights = Engine.MatrixAdd(ReadOutputMajorBaseWeights(baseParams, outputSize, inputSize), Engine.MatrixTranspose(loraWeights));
        Vector<T> mergedParams = ReplaceBaseWeightsWithOutputMajor(baseParams, mergedWeights);

        // Use helper method to clone base layer and preserve activation function
        return CreateMergedLayerWithClone(mergedParams);
    }
}

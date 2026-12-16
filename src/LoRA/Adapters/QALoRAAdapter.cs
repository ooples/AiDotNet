using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.LoRA.Adapters;

/// <summary>
/// Quantization-Aware LoRA (QA-LoRA) adapter that combines parameter-efficient fine-tuning with group-wise quantization awareness.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// QA-LoRA extends standard LoRA by being aware of quantization during training. This allows the adapter
/// to learn compensations for quantization errors, resulting in better final accuracy compared to
/// post-training quantization approaches. The key innovation is simulating quantization during the
/// forward pass so that gradients account for quantization effects.
/// </para>
/// <para><b>For Beginners:</b> QA-LoRA solves a critical problem when deploying models to resource-constrained devices.
///
/// The Problem:
/// - Modern neural networks use high-precision numbers (32-bit floats)
/// - Mobile/edge devices need lower precision (4-bit or 8-bit integers) for speed and memory
/// - Converting after training (post-training quantization) often loses accuracy
///
/// QA-LoRA's Solution:
/// - Simulates low-precision during training (quantization-aware training)
/// - Learns to compensate for quantization errors
/// - Uses LoRA for parameter efficiency (only trains the adaptation, not full model)
/// - Applies group-wise quantization (groups of weights share scaling factors)
///
/// Key Concepts:
///
/// 1. Quantization: Converting high-precision numbers to low-precision
///    Example: 32-bit float 0.7234 → 4-bit integer 11 (range 0-15)
///
/// 2. Group-wise Quantization: Instead of one scale for all weights, weights are divided into groups,
///    each with its own scale. This preserves more information.
///    Example: 64 weights → 4 groups of 16 weights each, each group has its own scale
///
/// 3. Quantization-Aware Training: During training, simulate quantization in forward pass:
///    - Convert weights to low-precision (quantize)
///    - Immediately convert back to high-precision (dequantize)
///    - Use these "quantized" values for computation
///    - Gradients learn to compensate for the quantization noise
///
/// 4. Straight-Through Estimator (STE): During backward pass, treat quantization as identity
///    - Forward: y = quantize(x)
///    - Backward: ∂y/∂x ≈ 1 (gradient flows through unchanged)
///    - This allows gradients to update the full-precision weights
///
/// Parameters:
/// - QuantizationBits: How many bits to use (4-bit, 8-bit, etc.)
/// - GroupSize: How many weights per quantization group (e.g., 64, 128)
/// - Smaller GroupSize = more scales = better accuracy but more overhead
/// - Larger GroupSize = fewer scales = more efficient but less accurate
///
/// Example Workflow:
/// 1. Training: Forward pass uses simulated 4-bit quantization
/// 2. Gradients: Backward pass learns to work around quantization errors
/// 3. Deployment: Actually quantize the merged weights to 4-bit for inference
/// 4. Result: Much better accuracy than quantizing after training
///
/// Research Context:
/// - QLoRA (May 2023): Introduced efficient 4-bit quantization for LoRA
/// - QA-LoRA: Extends this with quantization-aware training for better results
/// - Typical improvement: 1-3% accuracy gain over post-training quantization
///
/// Use Cases:
/// - Deploying large language models on mobile devices
/// - Edge AI applications with strict memory constraints
/// - Reducing model size while maintaining accuracy
/// - Fine-tuning for deployment on specific hardware (TPUs, specialized accelerators)
/// </para>
/// </remarks>
public partial class QALoRAAdapter<T> : LoRAAdapterBase<T>
{
    /// <summary>
    /// Number of bits to use for quantization (e.g., 4, 8).
    /// </summary>
    private int _quantizationBits;

    /// <summary>
    /// Number of weights per quantization group.
    /// </summary>
    /// <remarks>
    /// Smaller groups preserve more information but require more scaling factors.
    /// Typical values: 64, 128, 256.
    /// </remarks>
    private int _groupSize;

    /// <summary>
    /// Whether quantization simulation is currently enabled.
    /// </summary>
    /// <remarks>
    /// Can be disabled during initial warmup or final evaluation.
    /// </remarks>
    private bool _quantizationEnabled;

    /// <summary>
    /// Gets or sets the number of bits used for quantization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Common values:
    /// - 4 bits: Extremely memory-efficient, requires careful tuning
    /// - 8 bits: Good balance of efficiency and accuracy
    /// - 16 bits: Close to full precision, minimal savings
    /// </para>
    /// <para><b>For Beginners:</b> This controls how much compression you apply.
    /// - 4-bit: 8x compression (32-bit → 4-bit), more aggressive
    /// - 8-bit: 4x compression (32-bit → 8-bit), safer choice
    /// Lower bits = smaller model but harder to maintain accuracy.
    /// </para>
    /// </remarks>
    public int QuantizationBits
    {
        get => _quantizationBits;
        set
        {
            if (value < 1 || value > 16)
            {
                throw new ArgumentException("Quantization bits must be between 1 and 16", nameof(value));
            }
            _quantizationBits = value;
        }
    }

    /// <summary>
    /// Gets or sets the group size for group-wise quantization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Group-wise quantization divides weights into groups, each with independent scaling factors.
    /// This preserves more dynamic range than using a single scale for all weights.
    /// </para>
    /// <para><b>For Beginners:</b> Imagine you have 1024 weights to quantize:
    /// - GroupSize = 1024: One scale for all weights (simple but loses information)
    /// - GroupSize = 128: Eight scales (1024/128 = 8 groups, better accuracy)
    /// - GroupSize = 64: Sixteen scales (1024/64 = 16 groups, even better but more overhead)
    ///
    /// Smaller groups mean each group's weights are more similar, so a single scale per group
    /// is more accurate. But you need to store more scales.
    /// </para>
    /// </remarks>
    public int GroupSize
    {
        get => _groupSize;
        set
        {
            if (value < 1)
            {
                throw new ArgumentException("Group size must be positive", nameof(value));
            }
            _groupSize = value;
        }
    }

    /// <summary>
    /// Gets or sets whether quantization simulation is enabled during forward/backward passes.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Disabling quantization can be useful for:
    /// - Initial warmup phases
    /// - Evaluating full-precision performance
    /// - Debugging training issues
    /// </para>
    /// <para><b>For Beginners:</b> This is like a toggle switch:
    /// - Enabled: Simulate low-precision during training (quantization-aware)
    /// - Disabled: Use full-precision (standard LoRA training)
    /// You might start with it disabled for stability, then enable it partway through training.
    /// </para>
    /// </remarks>
    public bool QuantizationEnabled
    {
        get => _quantizationEnabled;
        set => _quantizationEnabled = value;
    }

    /// <summary>
    /// Initializes a new QA-LoRA adapter with quantization awareness.
    /// </summary>
    /// <param name="baseLayer">The layer to adapt with QA-LoRA.</param>
    /// <param name="rank">The rank of the LoRA decomposition.</param>
    /// <param name="quantizationBits">Number of bits for quantization (e.g., 4, 8).</param>
    /// <param name="groupSize">Number of weights per quantization group.</param>
    /// <param name="alpha">The LoRA scaling factor (defaults to rank if negative).</param>
    /// <param name="freezeBaseLayer">Whether to freeze the base layer's parameters during training.</param>
    /// <exception cref="ArgumentNullException">Thrown when baseLayer is null.</exception>
    /// <exception cref="ArgumentException">Thrown when quantizationBits or groupSize are invalid.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a QA-LoRA adapter that will train with quantization awareness.
    ///
    /// Parameters:
    /// - baseLayer: The layer you want to efficiently fine-tune
    /// - rank: How much compression for LoRA (lower = fewer parameters)
    /// - quantizationBits: Target precision for deployment (4 or 8 typically)
    /// - groupSize: Granularity of quantization (64-128 recommended)
    /// - alpha: How strong the LoRA effect is
    /// - freezeBaseLayer: Whether to lock the original weights (usually true)
    ///
    /// Example: QALoRAAdapter(myLayer, rank=8, quantizationBits=4, groupSize=64)
    /// - Uses 8-rank LoRA for parameter efficiency
    /// - Simulates 4-bit quantization during training
    /// - Groups of 64 weights share scaling factors
    /// </para>
    /// </remarks>
    public QALoRAAdapter(
        ILayer<T> baseLayer,
        int rank,
        int quantizationBits,
        int groupSize,
        double alpha = -1,
        bool freezeBaseLayer = true)
        : base(baseLayer, rank, alpha, freezeBaseLayer)
    {
        if (quantizationBits < 1 || quantizationBits > 16)
        {
            throw new ArgumentException("Quantization bits must be between 1 and 16", nameof(quantizationBits));
        }

        if (groupSize < 1)
        {
            throw new ArgumentException("Group size must be positive", nameof(groupSize));
        }

        _quantizationBits = quantizationBits;
        _groupSize = groupSize;
        _quantizationEnabled = true; // Enabled by default
    }

    /// <summary>
    /// Performs the QA-LoRA forward pass (Xu et al. 2023).
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns><c>x Q(W) + b + scaling * x A_g B</c>.</returns>
    /// <remarks>
    /// <para>
    /// 1. The base weights are group-quantized (asymmetric min-max, <see cref="QuantizationBits"/> bits, one
    ///    scale and zero point per output unit and per group of <see cref="GroupSize"/> consecutive input
    ///    features), so fine-tuning sees the weights it will be deployed with. The quantization error enters
    ///    as a constant correction <c>x (Q(W) - W)</c> on top of the base layer's output.
    /// 2. The LoRA branch acts on group-pooled inputs: every row of A is replaced by the mean of its group's
    ///    rows, so <c>scaling * A_g B</c> is constant within each quantization group.
    /// </para>
    /// <para>
    /// Because the LoRA update is constant inside each group, it folds exactly into the group zero points:
    /// <see cref="MergeToOriginalLayer"/> returns <c>Q(W) + scaling * A_g B</c>, which computes the same function
    /// as this forward pass and keeps the quantized group structure.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int inputSize = input.Shape.Length > 1 ? input.Shape[input.Shape.Length - 1] : input.Length;
        int rows = inputSize > 0 ? input.Length / inputSize : 0;
        Tensor<T> input2D = Engine.Reshape(input, new[] { rows, inputSize });

        var factors = _loraLayer.GetTrainableParameters();
        var loraOutput = _loraLayer.ForwardWithFactors(input2D, GroupPooledA(factors[0]), factors[1]);

        // A dense base computes activation(x W + b). The quantization correction and the LoRA update both change
        // W, so they belong inside the activation: activation(x Q(W) + b + scaling x A_g B), the function of the
        // merged layer. Added after the activation they would disagree with it for any non-linear activation.
        if (_baseLayer is DenseLayer<T> or FullyConnectedLayer<T>)
        {
            var baseLayer = (LayerBase<T>)_baseLayer;
            var parameters = baseLayer.GetTrainableParameters();
            var weights = InputMajorBaseWeights();
            Tensor<T> preActivation = Engine.TensorMatMul(input2D, weights);
            if (_quantizationEnabled)
            {
                preActivation = Engine.TensorAdd(preActivation, Engine.TensorMatMul(input2D, QuantizationCorrection(weights)));
            }

            if (parameters.Count > 1)
            {
                var bias = parameters[1];
                preActivation = Engine.TensorAdd(preActivation, Engine.Reshape(bias, new[] { 1, bias.Length }));
            }

            preActivation = Engine.TensorAdd(preActivation, loraOutput);
            Tensor<T> activated = baseLayer.VectorActivation is not null
                ? ActivationHelper.ApplyActivation(baseLayer.VectorActivation, preActivation, Engine)
                : ActivationHelper.ApplyActivation(baseLayer.ScalarActivation, preActivation, Engine);
            var outputShape = input.Shape.ToArray();
            outputShape[outputShape.Length - 1] = activated.Shape[1];
            return Engine.Reshape(activated, outputShape);
        }

        Tensor<T> baseOutput = _baseLayer.Forward(input);
        if (_quantizationEnabled)
        {
            var correctionOutput = Engine.TensorMatMul(input2D, QuantizationCorrection(InputMajorBaseWeights()));
            baseOutput = Engine.TensorAdd(baseOutput, Engine.Reshape(correctionOutput, baseOutput.Shape.ToArray()));
        }

        return Engine.TensorAdd(baseOutput, Engine.Reshape(loraOutput, baseOutput.Shape.ToArray()));
    }

    /// <summary>
    /// The constant (no-gradient) correction <c>Q(W) - W</c> from the full-precision to the quantized base weights:
    /// added to <c>x W</c> it gives <c>x Q(W)</c> in value with the straight-through gradient of <c>x W</c>.
    /// </summary>
    private Tensor<T> QuantizationCorrection(Tensor<T> inputMajorWeights)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Engine.TensorSubtract(QuantizeBaseWeights(inputMajorWeights), inputMajorWeights);
    }

    /// <summary>
    /// The effective A whose rows are the means of A's rows over each group of <see cref="GroupSize"/>
    /// consecutive input features (equivalently, A acting on group-pooled inputs). Differentiable in A. Each
    /// group is reduced and its mean repeated over the group's rows, so the cost is linear in A's size; a final
    /// partial group averages over its actual length.
    /// </summary>
    private Tensor<T> GroupPooledA(Tensor<T> a)
    {
        int inputSize = a.Shape[0];
        int rank = a.Shape[1];
        int groupSize = Math.Min(_groupSize, Math.Max(1, inputSize));
        if (groupSize <= 1)
            return a;

        int fullGroups = inputSize / groupSize;
        int remainder = inputSize - fullGroups * groupSize;
        var parts = new List<Tensor<T>>(2);
        if (fullGroups > 0)
        {
            var full = Engine.TensorNarrow(a, 0, 0, fullGroups * groupSize);
            var means = Engine.ReduceMean(Engine.Reshape(full, new[] { fullGroups, groupSize, rank }), new[] { 1 }, false);
            parts.Add(Engine.TensorRepeatInterleave(means, groupSize, 0));
        }

        if (remainder > 0)
        {
            var tail = Engine.TensorNarrow(a, 0, fullGroups * groupSize, remainder);
            var mean = Engine.ReduceMean(tail, new[] { 0 }, true);
            parts.Add(Engine.TensorRepeatInterleave(mean, remainder, 0));
        }

        return parts.Count == 1 ? parts[0] : Engine.TensorConcatenate(parts.ToArray(), 0);
    }

    /// <summary>The base layer's weight tensor in input-major [input, output] orientation.</summary>
    private Tensor<T> InputMajorBaseWeights()
    {
        var source = (LayerBase<T>)_baseLayer;
        var weights = source.GetTrainableParameters()[0];
        return _baseLayer is FullyConnectedLayer<T> ? Engine.TensorTranspose(weights) : weights;
    }

    /// <summary>
    /// Group-wise asymmetric min-max fake quantization of input-major weights [input, output]: one scale and
    /// zero point per output unit and per group of <see cref="GroupSize"/> consecutive input rows. Runs entirely
    /// through engine ops, so device-resident weights never leave the device.
    /// </summary>
    private Tensor<T> QuantizeBaseWeights(Tensor<T> inputMajorWeights)
    {
        int inputSize = inputMajorWeights.Shape[0];
        int outputSize = inputMajorWeights.Shape[1];
        int groupSize = Math.Max(1, Math.Min(_groupSize, inputSize));
        int groups = (inputSize + groupSize - 1) / groupSize;
        int padded = groups * groupSize;

        // Pad a partial last group by repeating its last row: that changes neither its min nor its max.
        var source = inputMajorWeights;
        if (padded != inputSize)
        {
            var last = Engine.TensorNarrow(inputMajorWeights, 0, inputSize - 1, 1);
            var parts = new Tensor<T>[1 + padded - inputSize];
            parts[0] = inputMajorWeights;
            for (int i = 1; i < parts.Length; i++) parts[i] = last;
            source = Engine.TensorConcatenate(parts, 0);
        }

        var grouped = Engine.Reshape(source, new[] { groups, groupSize, outputSize });
        var max = Engine.ReduceMax(grouped, new[] { 1 }, keepDims: true);
        var min = Engine.TensorNegate(Engine.ReduceMax(Engine.TensorNegate(grouped), new[] { 1 }, keepDims: true));
        double qMax = Math.Pow(2, _quantizationBits) - 1;
        var range = Engine.TensorSubtract(max, min);
        // A constant group (range 0) is represented exactly by its zero-point offset: scale 1 gives code 0 -> min.
        var scale = Engine.TensorWhere(Engine.TensorEquals(range, NumOps.Zero),
            Tensor<T>.CreateDefault(range.Shape.ToArray(), NumOps.One),
            Engine.TensorMultiplyScalar(range, NumOps.FromDouble(1.0 / qMax)));
        var codes = Engine.TensorClamp(
            Engine.TensorRound(Engine.TensorDivide(Engine.TensorSubtract(grouped, min), scale)),
            NumOps.Zero, NumOps.FromDouble(qMax));
        var dequantized = Engine.Reshape(Engine.TensorAdd(Engine.TensorMultiply(codes, scale), min), new[] { padded, outputSize });
        return padded == inputSize ? dequantized : Engine.TensorNarrow(dequantized, 0, 0, inputSize);
    }

    /// <summary>Quantizes the canonical factor stream in groups, preserving groups across tensor boundaries.</summary>
    private Tensor<T>[] QuantizeFactors(IReadOnlyList<Tensor<T>> factors)
    {
        var flat = Engine.TensorConcatenate(factors.Select(t => Engine.Reshape(t, new[] { t.Length })).ToArray(), 0);
        int count = flat.Length;
        int groups = (count + _groupSize - 1) / _groupSize;
        int paddedCount = checked(groups * _groupSize);
        if (paddedCount != count)
            flat = Engine.TensorConcatenate(new[] { flat, new Tensor<T>(new[] { paddedCount - count }) }, 0);
        var grouped = Engine.Reshape(flat, new[] { groups, _groupSize });
        var maxAbs = Engine.ReduceMax(Engine.TensorAbs(grouped), new[] { 1 }, keepDims: true);
        maxAbs = Engine.TensorWhere(Engine.TensorEquals(maxAbs, NumOps.Zero),
            Tensor<T>.CreateDefault(maxAbs.Shape.ToArray(), NumOps.FromDouble(1e-8)), maxAbs);
        double maxValue = Math.Pow(2, _quantizationBits - 1) - 1;
        double minValue = -Math.Pow(2, _quantizationBits - 1);
        // The advertised one-bit signed format has levels {-1, 0}; its scale divisor must be nonzero.
        var scale = Engine.TensorMultiplyScalar(maxAbs, NumOps.FromDouble(1 / Math.Max(1, maxValue)));
        var quantized = Engine.TensorMultiply(Engine.TensorClamp(
            Engine.TensorRound(Engine.TensorDivide(grouped, scale)), NumOps.FromDouble(minValue), NumOps.FromDouble(maxValue)), scale);
        var packed = Engine.Reshape(quantized, new[] { paddedCount });
        var result = new Tensor<T>[factors.Count];
        int offset = 0;
        for (int i = 0; i < factors.Count; i++)
        {
            result[i] = Engine.Reshape(Engine.TensorNarrow(packed, 0, offset, factors[i].Length), factors[i].Shape.ToArray());
            offset += factors[i].Length;
        }
        return result;
    }

    /// <summary>
    /// Merges the LoRA adaptation into the base layer and returns a quantized merged layer.
    /// </summary>
    /// <returns>A new layer with LoRA weights merged and quantized into the base layer's weights.</returns>
    /// <remarks>
    /// <para>
    /// The merging process for QA-LoRA:
    /// 1. Group-quantize the base weights exactly as the forward pass does
    /// 2. Add the group-constant LoRA update (scaling * A_g B), which only shifts each group's zero point
    /// 3. Return a new layer with the merged weights; it computes the same function as the adapter
    /// </para>
    /// <para><b>For Beginners:</b> This is the final step - creating the deployment model!
    ///
    /// Training vs. Deployment:
    /// - During training: Simulate quantization, keep full-precision weights
    /// - After training: Actually quantize and merge for deployment
    ///
    /// What this method does:
    /// 1. Quantize: base_weights → quantized_weights (the values the forward pass used)
    /// 2. Merge: quantized_weights + lora_update (constant per group, so still N-bit codes with shifted zero points)
    /// 3. Create new layer: DenseLayer with the merged weights
    ///
    /// Result: A layer that's actually using N-bit precision (smaller, faster)
    /// instead of just simulating it!
    ///
    /// Note: This example quantizes to the parameter vector. For true deployment,
    /// you'd use a specialized quantized layer class that stores integer weights
    /// and performs integer arithmetic. This is a simplified version for demonstration.
    /// </para>
    /// </remarks>
    public override ILayer<T> MergeToOriginalLayer()
    {
        // Currently only supports DenseLayer or FullyConnectedLayer base layers
        DenseLayer<T>? denseBase = _baseLayer as DenseLayer<T>;
        FullyConnectedLayer<T>? fcBase = _baseLayer as FullyConnectedLayer<T>;

        if (denseBase == null && fcBase == null)
        {
            throw new InvalidOperationException("QALoRAAdapter currently only supports DenseLayer or FullyConnectedLayer base layers");
        }

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var factors = _loraLayer.GetTrainableParameters();
        // Group-constant LoRA update (pooled A), so it folds exactly into the group zero points.
        var delta = Engine.TensorMultiplyScalar(
            Engine.TensorMatMul(GroupPooledA(factors[0]), factors[1]), _loraLayer.Scaling);
        var baseWeights = InputMajorBaseWeights();
        var mergedInputMajor = Engine.TensorAdd(
            _quantizationEnabled ? QuantizeBaseWeights(baseWeights) : baseWeights, delta);
        // Dense uses [input, output]; FullyConnected uses [output, input].
        var mergedWeights = fcBase is not null ? Engine.TensorTranspose(mergedInputMajor) : mergedInputMajor;
        var source = (LayerBase<T>)_baseLayer;
        var merged = source.Clone();
        AiDotNet.Training.TensorCheckpoint<T>.CopyValues(mergedWeights, merged.GetTrainableParameters()[0]);
        return merged;
    }

    /// <summary>
    /// Gets statistics about quantization for the current LoRA parameters.
    /// </summary>
    /// <returns>A tuple containing (average error, max error, number of groups).</returns>
    /// <remarks>
    /// <para>
    /// This method helps you understand the quantization quality:
    /// - Average error: Mean absolute difference between full-precision and quantized values
    /// - Max error: Worst-case difference in any parameter
    /// - Number of groups: How many quantization groups are used
    /// </para>
    /// <para><b>For Beginners:</b> Use this to check how much information is lost to quantization.
    ///
    /// Example output:
    /// - Average error: 0.002 (most parameters within 0.002 of original)
    /// - Max error: 0.015 (worst case is 0.015 away from original)
    /// - Number of groups: 16 (using 16 different scales)
    ///
    /// Lower errors mean better quantization. If errors are too high:
    /// - Decrease group size (more scales, more accurate)
    /// - Increase quantization bits (more precision)
    /// - Adjust learning rate (help network adapt better)
    /// </para>
    /// </remarks>
    public (double averageError, double maxError, int numGroups) GetQuantizationStats()
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var factors = _loraLayer.GetTrainableParameters();
        var quantized = QuantizeFactors(factors);
        var errors = Engine.TensorConcatenate(factors.Select((factor, i) => Engine.Reshape(
            Engine.TensorAbs(Engine.TensorSubtract(factor, quantized[i])), new[] { factor.Length })).ToArray(), 0);
        double sum = Convert.ToDouble(Engine.ReduceSum(errors, null)[0]);
        double max = Convert.ToDouble(Engine.ReduceMax(errors, new[] { 0 }, false)[0]);
        return (sum / errors.Length, max, (errors.Length + _groupSize - 1) / _groupSize);
    }
}

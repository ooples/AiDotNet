using System.Runtime.CompilerServices;
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using SimdVec = System.Numerics.Vector<float>;

namespace AiDotNet.NeuralNetworks.Layers.SSM;

/// <summary>
/// Implements the minGRU layer from "Were RNNs All We Needed?" (Feng et al., 2024).
/// </summary>
/// <remarks>
/// <para>
/// minGRU is a minimal variant of the Gated Recurrent Unit that removes the hidden-state dependency
/// from the gate computation. This seemingly small change has a profound consequence: the recurrence
/// becomes a <b>linear recurrence</b> in log-space, enabling efficient parallel training via prefix
/// sum (parallel scan) algorithms that run in O(log n) sequential steps instead of O(n).
/// </para>
/// <para>
/// The standard GRU equations:
/// <code>
///   z_t = sigma(W_z * x_t + U_z * h_{t-1} + b_z)          -- gate depends on BOTH input AND hidden state
///   r_t = sigma(W_r * x_t + U_r * h_{t-1} + b_r)          -- reset gate (also depends on hidden state)
///   h_tilde = tanh(W_h * x_t + U_h * (r_t . h_{t-1}) + b_h)
///   h_t = (1 - z_t) . h_{t-1} + z_t . h_tilde
/// </code>
/// The minGRU simplification:
/// <code>
///   z_t = sigma(W_z * x_t + b_z)                            -- gate depends ONLY on input
///   h_tilde_t = W_h * x_t + b_h                             -- candidate depends ONLY on input
///   h_t = (1 - z_t) . h_{t-1} + z_t . h_tilde_t            -- simple gated interpolation
/// </code>
/// </para>
/// <para>
/// <b>Why this enables parallel training:</b> Because z_t and h_tilde_t depend only on x_t (not h_{t-1}),
/// they can be precomputed for all timesteps in parallel. The recurrence h_t = (1-z_t)*h_{t-1} + z_t*h_tilde_t
/// is then a linear first-order recurrence of the form h_t = a_t*h_{t-1} + b_t where a_t = (1-z_t) and
/// b_t = z_t*h_tilde_t are known constants. Linear recurrences can be solved with parallel prefix sum
/// (also called parallel scan) in O(log n) parallel time, compared to O(n) for sequential RNNs.
/// </para>
/// <para>
/// In log-space, the recurrence becomes numerically stable:
/// <code>
///   log(h_t) = log((1-z_t) * h_{t-1} + z_t * h_tilde_t)
/// </code>
/// which can be computed via the log-sum-exp trick in a parallel scan.
/// </para>
/// <para>
/// This implementation uses the sequential recurrence for correctness and clarity. For production
/// training on GPU, the parallel scan formulation would be used for O(log n) wall-clock time.
/// </para>
/// <para><b>For Beginners:</b> minGRU is a stripped-down version of the GRU that is much simpler yet
/// surprisingly powerful.
///
/// Imagine you are writing notes while listening to a lecture:
/// - At each moment, you decide how much of your old notes to keep vs. how much new content to write down.
/// - In a standard GRU, your decision depends on both the new content AND everything you have written so far.
///   This creates a chain of dependencies: step 1 must finish before step 2 can start.
/// - In minGRU, your decision depends ONLY on the new content. You can look at every slide in the lecture
///   in parallel, decide what is important, and then combine everything in one fast sweep.
///
/// This is like the difference between:
/// - Reading a book one page at a time, deciding what to remember based on what you read so far (slow, sequential)
/// - Skimming all pages at once, marking important parts, then combining them in a single organized pass (fast, parallel)
///
/// Despite being simpler, minGRU matches standard GRU and LSTM performance on most benchmarks,
/// showing that the hidden-state dependency in the gate was often unnecessary.
/// </para>
/// <para>
/// <b>Reference:</b> Feng et al., "Were RNNs All We Needed?", 2024.
/// https://arxiv.org/abs/2410.01201
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.StateSpaceModel)]
[LayerCategory(LayerCategory.Recurrent)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, IsStateful = true, Cost = ComputeCost.High, TestInputShape = "4, 256", TestConstructorArgs = "4")]
// Shape-preserving. Relations discovered by probing; roles read from the forward - this folder's
// convention is seqLen = Shape[rank-2], modelDim = Shape[rank-1], so rank 2 is [Time, Features].
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class MinGRULayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _modelDimension;
    private readonly int _expandedDimension;
    private readonly int _expansionFactor;

    // Input projection: [modelDim, expandedDim] - projects input to expanded space
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _inputProjectionWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _inputProjectionBias;

    // Gate projection: z_t = sigma(W_z * x_t + b_z), [expandedDim, expandedDim]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _gateWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _gateBias;

    // Candidate projection: h_tilde_t = W_h * x_t + b_h, [expandedDim, expandedDim]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _candidateWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _candidateBias;

    // Output projection: [expandedDim, modelDim] - projects back to model dimension
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _outputProjectionWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _outputProjectionBias;

    // Cached values for backward pass
    private int[]? _originalInputShape;

    // Gradients
    [Scratch]
    private Tensor<T>? _inputProjectionWeightsGradient;
    [Scratch]
    private Tensor<T>? _inputProjectionBiasGradient;
    [Scratch]
    private Tensor<T>? _gateWeightsGradient;
    [Scratch]
    private Tensor<T>? _gateBiasGradient;
    [Scratch]
    private Tensor<T>? _candidateWeightsGradient;
    [Scratch]
    private Tensor<T>? _candidateBiasGradient;
    [Scratch]
    private Tensor<T>? _outputProjectionWeightsGradient;
    [Scratch]
    private Tensor<T>? _outputProjectionBiasGradient;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>
    /// Gets the model dimension (input/output width).
    /// </summary>
    public int ModelDimension => _modelDimension;

    /// <summary>
    /// Gets the expanded internal dimension used for the recurrence.
    /// </summary>
    public int ExpandedDimension => _expandedDimension;

    /// <summary>
    /// Gets the expansion factor applied to the model dimension for the internal recurrence.
    /// </summary>
    public int ExpansionFactor => _expansionFactor;

    /// <summary>Construction state: the 'sequenceLength' the layer was built with.</summary>
    private readonly int _sequenceLength;

    /// <summary>
    /// Creates a new minGRU layer.
    /// </summary>
    /// <param name="sequenceLength">
    /// Maximum sequence length that this layer will process.
    /// </param>
    /// <param name="modelDimension">
    /// Model dimension (d_model), the width of the input and output tensors. Default: 256.
    /// <para><b>For Beginners:</b> This is how many features each position in the sequence has.
    /// Larger values let the model represent more information but use more memory.</para>
    /// </param>
    /// <param name="expansionFactor">
    /// Factor by which the internal recurrence dimension exceeds the model dimension. Default: 1.
    /// <para><b>For Beginners:</b> Setting this to 2 would double the internal width, giving the
    /// recurrence more capacity to remember information, at the cost of more parameters.</para>
    /// </param>
    /// <param name="activationFunction">
    /// Optional activation function applied to the final output. Defaults to identity (no activation).
    /// </param>
    /// <exception cref="ArgumentException">Thrown when parameters are invalid.</exception>
    public MinGRULayer(
        int sequenceLength,
        int modelDimension = 256,
        int expansionFactor = 1,
        IActivationFunction<T>? activationFunction = null,
        IInitializationStrategy<T>? initializationStrategy = null)
        : base(
            [sequenceLength, modelDimension],
            [sequenceLength, modelDimension],
            activationFunction ?? new IdentityActivation<T>())
    {
        _sequenceLength = sequenceLength;
        InitializationStrategy = initializationStrategy ?? InitializationStrategies<T>.Eager;

        if (sequenceLength <= 0)
            throw new ArgumentException($"Sequence length ({sequenceLength}) must be positive.", nameof(sequenceLength));
        if (modelDimension <= 0)
            throw new ArgumentException($"Model dimension ({modelDimension}) must be positive.", nameof(modelDimension));
        if (expansionFactor <= 0)
            throw new ArgumentException($"Expansion factor ({expansionFactor}) must be positive.", nameof(expansionFactor));

        _modelDimension = modelDimension;
        _expansionFactor = expansionFactor;
        _expandedDimension = modelDimension * expansionFactor;

        // Input projection: map from modelDim to expandedDim
        _inputProjectionWeights = new Tensor<T>([modelDimension, _expandedDimension]);
        _inputProjectionBias = new Tensor<T>([_expandedDimension]);

        // Gate projection: z_t = sigma(W_z * proj_t + b_z)
        _gateWeights = new Tensor<T>([_expandedDimension, _expandedDimension]);
        _gateBias = new Tensor<T>([_expandedDimension]);

        // Candidate projection: h_tilde_t = W_h * proj_t + b_h
        _candidateWeights = new Tensor<T>([_expandedDimension, _expandedDimension]);
        _candidateBias = new Tensor<T>([_expandedDimension]);

        // Output projection: map from expandedDim back to modelDim
        _outputProjectionWeights = new Tensor<T>([_expandedDimension, modelDimension]);
        _outputProjectionBias = new Tensor<T>([modelDimension]);

        InitializeParameters();
    }

    private void InitializeParameters()
    {
        InitializeTensor2D(_inputProjectionWeights);
        _inputProjectionBias.Fill(NumOps.Zero);

        InitializeTensor2D(_gateWeights);
        // Initialize gate bias slightly positive so sigmoid starts near 0.5-0.6,
        // encouraging the model to incorporate new information early in training.
        _gateBias.Fill(NumOps.FromDouble(0.5));

        InitializeTensor2D(_candidateWeights);
        _candidateBias.Fill(NumOps.Zero);

        InitializeTensor2D(_outputProjectionWeights);
        _outputProjectionBias.Fill(NumOps.Zero);
    }

    /// <summary>
    /// Xavier/Glorot uniform initialization for 2D weight tensors.
    /// </summary>
    private void InitializeTensor2D(Tensor<T> tensor)
    {
        InitializeLayerWeights(tensor, tensor.Shape[0], tensor.Shape[1]);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        _originalInputShape = input._shape;

        int rank = input.Shape.Length;
        int seqLen = rank >= 2 ? input.Shape[rank - 2] : 1;
        int modelDim = input.Shape[rank - 1];

        int batchSize = 1;
        for (int d = 0; d < rank - 2; d++)
            batchSize *= input.Shape[d];
        if (rank < 3) batchSize = 1;

        var input3D = rank == 2
            ? Engine.Reshape(input, new[] { 1, seqLen, modelDim })
            : Engine.Reshape(input, new[] { batchSize, seqLen, modelDim });

        // Step 1: Input projection from modelDim to expandedDim
        var inputFlat = Engine.Reshape(input3D, new[] { batchSize * seqLen, _modelDimension });
        var projected = Engine.TensorMatMul(inputFlat, _inputProjectionWeights);
        var projBias = Engine.Reshape(_inputProjectionBias, new[] { 1, _expandedDimension });
        projected = Engine.TensorAdd(projected, projBias);

        // Step 2: Gate computation: z_t = sigma(W_z * projected_t + b_z)
        var gatePreAct = Engine.TensorMatMul(projected, _gateWeights);
        var gateBias2D = Engine.Reshape(_gateBias, new[] { 1, _expandedDimension });
        gatePreAct = Engine.TensorAdd(gatePreAct, gateBias2D);
        var gatePreAct3D = Engine.Reshape(gatePreAct, new[] { batchSize, seqLen, _expandedDimension });
        var gate = Engine.Sigmoid(gatePreAct3D);

        // Step 3: Candidate computation: h_tilde_t = W_h * projected_t + b_h
        var candidate = Engine.TensorMatMul(projected, _candidateWeights);
        var candBias2D = Engine.Reshape(_candidateBias, new[] { 1, _expandedDimension });
        candidate = Engine.TensorAdd(candidate, candBias2D);
        var candidate3D = Engine.Reshape(candidate, new[] { batchSize, seqLen, _expandedDimension });

        // Step 4: Sequential recurrence: h_t = (1 - z_t) * h_{t-1} + z_t * h_tilde_t
        var recurrenceOutput = MinGRURecurrenceForward(gate, candidate3D, batchSize, seqLen);

        // Step 5: Output projection from expandedDim back to modelDim
        var recFlat = Engine.Reshape(recurrenceOutput, new[] { batchSize * seqLen, _expandedDimension });
        var outputFlat = Engine.TensorMatMul(recFlat, _outputProjectionWeights);
        var outBias = Engine.Reshape(_outputProjectionBias, new[] { 1, _modelDimension });
        outputFlat = Engine.TensorAdd(outputFlat, outBias);
        var output3D = Engine.Reshape(outputFlat, new[] { batchSize, seqLen, _modelDimension });

        var result = ApplyActivation(output3D);

        if (rank == 2)
            return Engine.Reshape(result, new[] { seqLen, _modelDimension });

        var outputShape = new int[rank];
        for (int i = 0; i < rank - 2; i++)
            outputShape[i] = input.Shape[i];
        outputShape[rank - 2] = seqLen;
        outputShape[rank - 1] = _modelDimension;
        return Engine.Reshape(result, outputShape);
    }

    /// <summary>
    /// Computes the minGRU recurrence: h_t = (1 - z_t) * h_{t-1} + z_t * h_tilde_t.
    /// </summary>
    /// <remarks>
    /// This is the sequential formulation. Because z_t and h_tilde_t are precomputed (no hidden-state
    /// dependency), this recurrence is a linear first-order system h_t = a_t * h_{t-1} + b_t where
    /// a_t = (1 - z_t) and b_t = z_t * h_tilde_t. On GPU, this would be replaced by a parallel scan
    /// for O(log n) wall-clock time.
    /// </remarks>
    private Tensor<T> MinGRURecurrenceForward(
        Tensor<T> gate, Tensor<T> candidate,
        int batchSize, int seqLen)
    {
        if (!IsTrainingMode
            && Engine.GetType() == typeof(AiDotNet.Tensors.Engines.CpuEngine)
            && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            && AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>.Current is null
            && typeof(T) == typeof(float))
        {
            return MinGRURecurrenceForwardFloatFast(gate, candidate, batchSize, seqLen);
        }

        // Tape-aware fused scan: h[t] = (1 - z[t]) * h[t-1] + z[t] * h_tilde[t].
        // A scalar GLA head evaluates c[t] = f[t] * c[t-1] + i[t] * candidate[t] in one op.
        var oneMinusGate = Engine.ScalarMinusTensor(NumOps.One, gate);
        return Engine.GlaScanForward(CreateOnesLike(candidate), candidate, gate, oneMinusGate, _expandedDimension);
    }

    private Tensor<T> MinGRURecurrenceForwardFloatFast(
        Tensor<T> gate, Tensor<T> candidate,
        int batchSize, int seqLen)
    {
        int dim = _expandedDimension;
        var output = new Tensor<T>(new[] { batchSize, seqLen, dim });
        var zSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref gate).Contiguous().Data.Span;
        var cSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref candidate).Contiguous().Data.Span;
        var oSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref output).Data.Span;

        int strideB = seqLen * dim;
#if NETCOREAPP3_0_OR_GREATER || NETSTANDARD2_1_OR_GREATER
        int vecLen = SimdVec.Count;
        var vOne = SimdVec.One;
#endif

        for (int b = 0; b < batchSize; b++)
        {
            int bBase = b * strideB;

            // t = 0: h_0 = z_0 * h_tilde_0 (since h_{-1} = 0)
            int d = 0;
#if NETCOREAPP3_0_OR_GREATER || NETSTANDARD2_1_OR_GREATER
            for (; d <= dim - vecLen; d += vecLen)
            {
                var vz = new SimdVec(zSpan.Slice(bBase + d, vecLen));
                var vc = new SimdVec(cSpan.Slice(bBase + d, vecLen));
                (vz * vc).CopyTo(oSpan.Slice(bBase + d, vecLen));
            }
#endif
            for (; d < dim; d++)
            {
                oSpan[bBase + d] = zSpan[bBase + d] * cSpan[bBase + d];
            }

            // t = 1..seqLen-1: h_t = (1 - z_t) * h_{t-1} + z_t * h_tilde_t
            for (int t = 1; t < seqLen; t++)
            {
                int cur = bBase + t * dim;
                int prev = cur - dim;
                d = 0;
#if NETCOREAPP3_0_OR_GREATER || NETSTANDARD2_1_OR_GREATER
                for (; d <= dim - vecLen; d += vecLen)
                {
                    var vz = new SimdVec(zSpan.Slice(cur + d, vecLen));
                    var vc = new SimdVec(cSpan.Slice(cur + d, vecLen));
                    var vh = new SimdVec(oSpan.Slice(prev + d, vecLen));
                    ((vOne - vz) * vh + vz * vc).CopyTo(oSpan.Slice(cur + d, vecLen));
                }
#endif
                for (; d < dim; d++)
                {
                    float z = zSpan[cur + d];
                    oSpan[cur + d] = (1f - z) * oSpan[prev + d] + z * cSpan[cur + d];
                }
            }
        }

        return output;
    }

    private Tensor<T> CreateOnesLike(Tensor<T> template)
    {
        var ones = new Tensor<T>(template._shape);
        ones.Fill(NumOps.One);
        return ones;
    }

    #region Parameter Management

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        if (_inputProjectionWeightsGradient == null)
            throw new InvalidOperationException("Backward pass must be called before updating parameters.");

        T negLR = NumOps.Negate(learningRate);
        Engine.TensorAddInPlace(_inputProjectionWeights,
            Engine.TensorMultiplyScalar(_inputProjectionWeightsGradient, negLR));
        Engine.TensorAddInPlace(_inputProjectionBias,
            Engine.TensorMultiplyScalar((_inputProjectionBiasGradient ?? throw new InvalidOperationException("_inputProjectionBiasGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_gateWeights,
            Engine.TensorMultiplyScalar((_gateWeightsGradient ?? throw new InvalidOperationException("_gateWeightsGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_gateBias,
            Engine.TensorMultiplyScalar((_gateBiasGradient ?? throw new InvalidOperationException("_gateBiasGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_candidateWeights,
            Engine.TensorMultiplyScalar((_candidateWeightsGradient ?? throw new InvalidOperationException("_candidateWeightsGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_candidateBias,
            Engine.TensorMultiplyScalar((_candidateBiasGradient ?? throw new InvalidOperationException("_candidateBiasGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_outputProjectionWeights,
            Engine.TensorMultiplyScalar((_outputProjectionWeightsGradient ?? throw new InvalidOperationException("_outputProjectionWeightsGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_outputProjectionBias,
            Engine.TensorMultiplyScalar((_outputProjectionBiasGradient ?? throw new InvalidOperationException("_outputProjectionBiasGradient is null where it is required.")), negLR));

        // Register trainable parameters for tape-based autodiff
        RegisterTrainableParameter(_inputProjectionWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_inputProjectionBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_gateWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_gateBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_candidateWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_candidateBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_outputProjectionWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_outputProjectionBias, PersistentTensorRole.Biases);

    }

    private Tensor<T>[] GetAllTensors() =>
    [
        _inputProjectionWeights, _inputProjectionBias,
        _gateWeights, _gateBias,
        _candidateWeights, _candidateBias,
        _outputProjectionWeights, _outputProjectionBias
    ];

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        _inputProjectionWeightsGradient = null; _inputProjectionBiasGradient = null;
        _gateWeightsGradient = null; _gateBiasGradient = null;
        _candidateWeightsGradient = null; _candidateBiasGradient = null;
        _outputProjectionWeightsGradient = null; _outputProjectionBiasGradient = null;
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _originalInputShape = null;
        _inputProjectionWeightsGradient = null;
        _inputProjectionBiasGradient = null;
        _gateWeightsGradient = null;
        _gateBiasGradient = null;
        _candidateWeightsGradient = null;
        _candidateBiasGradient = null;
        _outputProjectionWeightsGradient = null;
        _outputProjectionBiasGradient = null;
    }

    #endregion

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["ModelDimension"] = _modelDimension.ToString();
        metadata["ExpandedDimension"] = _expandedDimension.ToString();
        metadata["ExpansionFactor"] = _expansionFactor.ToString();
        return metadata;
    }

    /// <summary>
    /// Gets the output projection weights for external inspection.
    /// </summary>
    public Tensor<T> GetOutputProjectionWeights() => _outputProjectionWeights;

    /// <summary>
    /// Gets the gate weights for external inspection.
    /// </summary>
    public Tensor<T> GetGateWeights() => _gateWeights;
}

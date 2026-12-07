using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Manifold-Constrained Hyper-Connections (mHC): wraps a block <c>F</c> in <c>N</c> parallel residual streams that
/// are carried in the activation (<c>[..., N, featureSize]</c>) and mixed through a learnable, non-expansive,
/// approximately doubly stochastic <c>N × N</c> matrix produced by differentiable Sinkhorn-Knopp normalization.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// For streams <c>S ∈ ℝ^{N × C}</c> (per token) the layer computes
/// <c>S' = H_res S + h_postᵀ F(h_pre S)</c>: <c>h_pre = softmax(readLogits)</c> reads one input for the block from the
/// streams, <c>h_post = sigmoid(writeLogits)</c> writes the block output back into every stream, and <c>H_res</c>
/// mixes the streams. Hyper-connections with an unconstrained <c>H_res</c> lose the identity-mapping property that
/// keeps deep stacks stable; mHC keeps <c>H_res</c> on (or within a documented distance of) the Birkhoff polytope.
/// </para>
/// <para>
/// <b>The projection and its bound.</b> The mixing logits are clamped to <c>±2</c>, exponentiated, and normalized by
/// <see cref="SinkhornIterations"/> rounds of row-then-column normalization (default 20). The result is then divided
/// by <c>max(1, largest row sum)</c>. That final step makes every row sum and every column sum at most 1, so
/// <c>‖H_res‖₂ ≤ √(‖H_res‖₁ ‖H_res‖_∞) ≤ 1</c> holds exactly, for every logit value and every iteration budget: the
/// streams can never be amplified by the mixing. What the budget controls is how close the matrix is to doubly
/// stochastic: at the default budget and the <c>±2</c> clamp, every row and column sum lies in <c>[0.99, 1]</c> for
/// every logit value and <c>N ≤ 8</c> (an adversarial search over the clamp box finds no sum below 0.991; the worst
/// cases pin logits at opposite ends of the clamp with repeated rows). A larger budget tightens this further. All steps are ordinary
/// differentiable tensor ops with a fixed trip count, so the projection traces and compiles like any other layer.
/// </para>
/// <para>
/// <b>Using it.</b> The streams live in the activation, so the layer holds no state between calls and a prediction
/// never sees another prediction's values. Widen the residual stream once with
/// <see cref="HyperConnectionExpandLayer{T}"/>, stack any number of mHC layers (each wrapping its own block), and
/// merge the streams with <see cref="HyperConnectionCollapseLayer{T}"/>. The wrapped block receives
/// <c>[..., featureSize]</c> and must return the same shape.
/// </para>
/// <para><b>For Beginners:</b> A normal residual connection keeps one running copy of the hidden state and adds each
/// block's output to it. This layer keeps <c>N</c> copies (by default 4) side by side. Each block reads a learned
/// blend of the copies, and its output is written back into all of them, while a balanced mixing matrix lets the copies
/// exchange information. The matrix is constrained so it can only average, never amplify, which keeps very deep
/// networks stable.</para>
/// <example>
/// <code>
/// var block = new DenseLayer&lt;float&gt;(64);
/// var layers = new List&lt;ILayer&lt;float&gt;&gt;
/// {
///     new HyperConnectionExpandLayer&lt;float&gt;(numStreams: 4),                                // [2, 8, 64] -> [2, 8, 4, 64]
///     new ManifoldHyperConnectionLayer&lt;float&gt;(block, featureSize: 64, numStreams: 4),    // [2, 8, 4, 64]
///     new HyperConnectionCollapseLayer&lt;float&gt;(numStreams: 4),                              // -> [2, 8, 64]
/// };
/// </code>
/// </example>
/// </remarks>
[LayerCategory(LayerCategory.Residual)]
[LayerTask(LayerTask.FeatureFusion)]
[LayerProperty(IsTrainable = true, HasTrainingMode = false, ChangesShape = false,
    TestInputShape = "2, 4, 16",
    TestConstructorArgs = "new AiDotNet.NeuralNetworks.Layers.DenseLayer<double>(16, (AiDotNet.Interfaces.IActivationFunction<double>)new AiDotNet.ActivationFunctions.IdentityActivation<double>()), 16")]
[ElementWiseShape(Note = "Mixes the stream axis and adds the block output back; the shape is unchanged.")]
[AutoParameters]
public partial class ManifoldHyperConnectionLayer<T> : LayerBase<T>
{
    /// <summary>The mixing logits are clamped to ±this before the projection; the documented bound assumes it.</summary>
    internal const double MixingLogitBound = 2.0;

    private readonly ILayer<T> _block;
    private readonly int _featureSize;
    private readonly int _numStreams;
    private readonly int _sinkhornIterations;

    [TrainableParameter(Role = PersistentTensorRole.Weights, Order = 0)]
    private Tensor<T> _residualMixingLogits;

    [TrainableParameter(Role = PersistentTensorRole.Weights, Order = 1)]
    private Tensor<T> _readWeightsLogits;

    [TrainableParameter(Role = PersistentTensorRole.Weights, Order = 2)]
    private Tensor<T> _writeGatesLogits;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>Gets the block applied to the blended streams.</summary>
    public ILayer<T> Block => _block;

    /// <summary>Gets the feature width of each stream.</summary>
    public int FeatureSize => _featureSize;

    /// <summary>Gets the number of parallel residual streams.</summary>
    public int NumStreams => _numStreams;

    /// <summary>Gets the number of row-then-column Sinkhorn-Knopp normalization rounds.</summary>
    public int SinkhornIterations => _sinkhornIterations;

    /// <summary>
    /// A block is only fully resolved once the wrapped block is, so the lazy shape walk resolves the block too.
    /// </summary>
    public override bool IsShapeResolved =>
        base.IsShapeResolved && (_block is not LayerBase<T> blockBase || blockBase.IsShapeResolved);

    /// <summary>
    /// Initializes a new instance of the <see cref="ManifoldHyperConnectionLayer{T}"/> class.
    /// </summary>
    /// <param name="block">The block <c>F</c>; it receives <c>[..., featureSize]</c> and must return the same shape.</param>
    /// <param name="featureSize">The feature width of each stream (the last input dimension).</param>
    /// <param name="numStreams">The number of parallel residual streams (the second-to-last input dimension; at least 2; default 4).</param>
    /// <param name="sinkhornIterations">The number of row-then-column normalization rounds (at least 1; default 20).</param>
    public ManifoldHyperConnectionLayer(
        [LayerState] ILayer<T> block,
        [LayerState] int featureSize,
        [LayerState] int numStreams = 4,
        [LayerState] int sinkhornIterations = 20)
        : base(new[] { -1, numStreams, featureSize }, new[] { -1, numStreams, featureSize })
    {
        _block = block ?? throw new ArgumentNullException(nameof(block));
        if (featureSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(featureSize), featureSize, "featureSize must be positive.");
        if (numStreams < 2)
            throw new ArgumentOutOfRangeException(nameof(numStreams), numStreams, "numStreams must be at least 2.");
        if (sinkhornIterations < 1)
            throw new ArgumentOutOfRangeException(nameof(sinkhornIterations), sinkhornIterations, "sinkhornIterations must be at least 1.");

        _featureSize = featureSize;
        _numStreams = numStreams;
        _sinkhornIterations = sinkhornIterations;

        // Near-identity mixing, a uniform read, and a write that favours stream 0: at initialization the layer is
        // close to the plain residual x + F(x) on every stream.
        _residualMixingLogits = new Tensor<T>(new[] { numStreams, numStreams });
        var resSpan = _residualMixingLogits.AsWritableSpan();
        T diagVal = NumOps.FromDouble(MixingLogitBound);
        T offDiagVal = NumOps.FromDouble(-0.5);
        for (int r = 0; r < numStreams; r++)
        {
            for (int c = 0; c < numStreams; c++)
            {
                resSpan[r * numStreams + c] = r == c ? diagVal : offDiagVal;
            }
        }

        _readWeightsLogits = new Tensor<T>(new[] { numStreams });
        _writeGatesLogits = new Tensor<T>(new[] { numStreams });
        var postSpan = _writeGatesLogits.AsWritableSpan();
        T posVal = NumOps.FromDouble(0.5);
        for (int k = 0; k < numStreams; k++)
        {
            postSpan[k] = k == 0 ? posVal : offDiagVal;
        }

        RegisterTrainableParameter(_residualMixingLogits, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_readWeightsLogits, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_writeGatesLogits, PersistentTensorRole.Weights);
        RegisterSubLayer(block);
    }

    /// <inheritdoc />
    protected override void OnFirstForward(Tensor<T> input)
    {
        var shape = input.Shape.ToArray();
        ResolveShapes(shape, shape);

        // The block sees the streams' blend: the input shape without the stream axis.
        if (IsResolvingShapesOnly && _block is LayerBase<T> blockBase && !blockBase.IsShapeResolved && shape.Length >= 2)
        {
            var blockShape = new int[shape.Length - 1];
            Array.Copy(shape, blockShape, shape.Length - 2);
            blockShape[blockShape.Length - 1] = shape[shape.Length - 1];
            blockBase.ResolveShapesOnly(blockShape);
        }
    }

    /// <summary>
    /// Projects the mixing logits to the non-expansive, approximately doubly stochastic matrix <c>H_res</c>.
    /// </summary>
    /// <returns>The <c>[N, N]</c> mixing matrix; every row and column sum is at most 1.</returns>
    internal Tensor<T> ProjectMixingMatrix()
    {
        var clamped = Engine.TensorClamp(_residualMixingLogits,
            NumOps.FromDouble(-MixingLogitBound), NumOps.FromDouble(MixingLogitBound));
        var p = Engine.TensorExp(clamped);
        for (int it = 0; it < _sinkhornIterations; it++)
        {
            p = Engine.TensorDivide(p, Engine.ReduceSum(p, new[] { 1 }, keepDims: true));
            p = Engine.TensorDivide(p, Engine.ReduceSum(p, new[] { 0 }, keepDims: true));
        }

        // Columns now sum to 1; dividing by max(1, largest row sum) brings every row to at most 1 without lifting a
        // column above 1, which bounds the spectral norm by 1 exactly. A row sum cannot exceed N (the total mass).
        var largestRow = Engine.ReduceMax(Engine.ReduceSum(p, new[] { 1 }, keepDims: true), new[] { 0, 1 }, keepDims: true);
        var scale = Engine.TensorClamp(largestRow, NumOps.One, NumOps.FromDouble(_numStreams));
        return Engine.TensorDivide(p, scale);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));
        int rank = input.Rank;
        if (rank < 2 || input.Shape[rank - 1] != _featureSize || input.Shape[rank - 2] != _numStreams)
            throw new ArgumentException(
                $"Expected streams shaped [..., {_numStreams}, {_featureSize}]; got [{string.Join(", ", input.Shape.ToArray())}]. " +
                "Widen the residual stream with HyperConnectionExpandLayer first.",
                nameof(input));

        EnsureInitializedFromInput(input);
        var inputShape = input.Shape.ToArray();
        int n = _numStreams;
        int f = _featureSize;
        int lead = input.Length / (n * f);
        var streams = Engine.Reshape(input, new[] { lead, n, f });

        // Read: a softmax-weighted blend of the streams is the block's input, shaped like the input minus the stream axis.
        var read = Engine.Reshape(Engine.TensorSoftmax(_readWeightsLogits, 0), new[] { 1, n, 1 });
        var blended = Engine.ReduceSum(Engine.TensorMultiply(streams, read), new[] { 1 }, keepDims: false);
        var blockShape = new int[rank - 1];
        Array.Copy(inputShape, blockShape, rank - 2);
        blockShape[rank - 2] = f;
        var blockOut = _block.Forward(Engine.Reshape(blended, blockShape));
        if (blockOut.Length != lead * f)
            throw new InvalidOperationException(
                $"The wrapped block must preserve its input shape [{string.Join(", ", blockShape)}]; it returned " +
                $"[{string.Join(", ", blockOut.Shape.ToArray())}].");

        // Mix: H_res applied along the stream axis, out[b, i, :] = Σ_j H[i, j] S[b, j, :].
        var mixing = Engine.Reshape(ProjectMixingMatrix(), new[] { 1, n, n, 1 });
        var mixed = Engine.ReduceSum(
            Engine.TensorMultiply(mixing, Engine.Reshape(streams, new[] { lead, 1, n, f })), new[] { 2 }, keepDims: false);

        // Write: the block output goes back into every stream with its own gate.
        var write = Engine.Reshape(Engine.TensorSigmoid(_writeGatesLogits), new[] { 1, n, 1 });
        var written = Engine.TensorMultiply(write, Engine.Reshape(blockOut, new[] { lead, 1, f }));

        return Engine.Reshape(Engine.TensorAdd(mixed, written), inputShape);
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        _block.UpdateParameters(learningRate);
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        _block.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        _block.ClearGradients();
    }

    /// <summary>
    /// The layer carries its streams in the activation and keeps nothing between calls; only the block may.
    /// </summary>
    public override void ResetState()
    {
        _block.ResetState();
    }

    /// <summary>
    /// Persists the wrapped block's type and shapes so a saved model rebuilds the same block.
    /// </summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["InnerLayerTypeName"] = _block.GetType().Name;
        metadata["InnerLayerInputShape"] = string.Join(",", _block.GetInputShape());
        metadata["InnerLayerOutputShape"] = string.Join(",", _block.GetOutputShape());
        if (_block is LayerBase<T> blockBase)
        {
            foreach (var kv in blockBase.GetMetadata())
            {
                metadata["Inner__" + kv.Key] = kv.Value;
            }
        }

        return metadata;
    }
}

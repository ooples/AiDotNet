using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Manifold-Constrained Hyper-Connections (mHC): expands the residual pathway into <c>N</c> parallel streams
/// mixed through a learnable <c>N × N</c> doubly stochastic matrix on the Birkhoff polytope via differentiable
/// Sinkhorn-Knopp iterations.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Hyper-Connections diversify residual connectivity across multiple parallel streams, but unconstrained mixing
/// matrices violate the identity-mapping property required for stable deep gradient flow. Manifold-Constrained
/// Hyper-Connections (mHC) project the learnable residual mixing logits onto the Birkhoff polytope of doubly
/// stochastic matrices (<c>H_res ≥ 0</c>, all row and column sums equal to <c>1</c>, spectral norm <c>||H_res||_2 ≤ 1</c>)
/// using <c>sinkhornIterations</c> differentiable Sinkhorn-Knopp normalizations. This preserves norm-bounded
/// identity signal propagation while adding only <c>N^2 + 2N</c> trainable parameters per layer.
/// </para>
/// <para><b>For Beginners:</b> Instead of passing a single hidden vector from layer to layer, this layer maintains
/// <c>N</c> parallel residual lanes (by default 4) and blends them with a balanced probability matrix so gradients
/// never explode or vanish across deep stacks.</para>
/// <example>
/// <code>
/// var mhc = new ManifoldHyperConnectionLayer&lt;float&gt;(featureSize: 64, numStreams: 4);
/// var x = Tensor&lt;float&gt;.CreateRandom(2, 8, 64);
/// var y = mhc.Forward(x); // [2, 8, 64]
/// </code>
/// </example>
/// </remarks>
[LayerCategory(LayerCategory.Residual)]
[LayerTask(LayerTask.FeatureFusion)]
[LayerProperty(IsTrainable = true, HasTrainingMode = false, ChangesShape = false,
    TestInputShape = "2, 8, 16", TestConstructorArgs = "16")]
[ElementWiseShape]
[AutoParameters]
public partial class ManifoldHyperConnectionLayer<T> : LayerBase<T>
{
    private readonly int _featureSize;
    private readonly int _numStreams;
    private readonly int _sinkhornIterations;
    private Tensor<T>[]? _streams;

    [TrainableParameter(Role = PersistentTensorRole.Weights, Order = 0)]
    private Tensor<T> _residualMixingLogits;

    [TrainableParameter(Role = PersistentTensorRole.Weights, Order = 1)]
    private Tensor<T> _readWeightsLogits;

    [TrainableParameter(Role = PersistentTensorRole.Weights, Order = 2)]
    private Tensor<T> _writeGatesLogits;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>Gets the number of parallel residual streams.</summary>
    public int NumStreams => _numStreams;

    /// <summary>Gets the number of differentiable Sinkhorn-Knopp projection iterations.</summary>
    public int SinkhornIterations => _sinkhornIterations;

    /// <summary>
    /// Initializes a new instance of the <see cref="ManifoldHyperConnectionLayer{T}"/> class.
    /// </summary>
    /// <param name="featureSize">The feature width of the residual stream.</param>
    /// <param name="numStreams">The number of parallel residual streams (at least 2; default 4).</param>
    /// <param name="sinkhornIterations">The number of Sinkhorn-Knopp normalization steps (at least 1; default 4).</param>
    public ManifoldHyperConnectionLayer(
        [LayerState] int featureSize,
        [LayerState] int numStreams = 4,
        [LayerState] int sinkhornIterations = 4)
        : base(new[] { -1, featureSize }, new[] { -1, featureSize })
    {
        if (featureSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(featureSize), featureSize, "featureSize must be positive.");
        if (numStreams < 2)
            throw new ArgumentOutOfRangeException(nameof(numStreams), numStreams, "numStreams must be at least 2.");
        if (sinkhornIterations < 1)
            throw new ArgumentOutOfRangeException(nameof(sinkhornIterations), sinkhornIterations, "sinkhornIterations must be at least 1.");

        _featureSize = featureSize;
        _numStreams = numStreams;
        _sinkhornIterations = sinkhornIterations;

        _residualMixingLogits = new Tensor<T>(new[] { numStreams, numStreams });
        var resSpan = _residualMixingLogits.AsWritableSpan();
        T diagVal = NumOps.FromDouble(2.5);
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
        var preSpan = _readWeightsLogits.AsWritableSpan();
        var postSpan = _writeGatesLogits.AsWritableSpan();
        T zeroVal = NumOps.Zero;
        T posVal = NumOps.FromDouble(0.5);
        for (int k = 0; k < numStreams; k++)
        {
            preSpan[k] = zeroVal;
            postSpan[k] = k == 0 ? posVal : offDiagVal;
        }

        RegisterTrainableParameter(_residualMixingLogits, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_readWeightsLogits, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_writeGatesLogits, PersistentTensorRole.Weights);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        if (_streams is null || _streams.Length != _numStreams || _streams[0].Length != input.Length)
        {
            _streams = new Tensor<T>[_numStreams];
            for (int k = 0; k < _numStreams; k++)
            {
                _streams[k] = input;
            }
        }

        // Project mixing logits onto the Birkhoff polytope (doubly stochastic matrix) via Sinkhorn-Knopp.
        var clamped = Engine.TensorClamp(_residualMixingLogits, NumOps.FromDouble(-6.0), NumOps.FromDouble(6.0));
        var pMat = Engine.TensorExp(clamped);
        var eps = NumOps.FromDouble(1e-6);
        for (int it = 0; it < _sinkhornIterations; it++)
        {
            var rowSum = Engine.TensorAddScalar(Engine.ReduceSum(pMat, new[] { 1 }, keepDims: true), eps);
            pMat = Engine.TensorDivide(pMat, rowSum);
            var colSum = Engine.TensorAddScalar(Engine.ReduceSum(pMat, new[] { 0 }, keepDims: true), eps);
            pMat = Engine.TensorDivide(pMat, colSum);
        }

        var preW = Engine.TensorSoftmax(_readWeightsLogits, 0);
        var postW = Engine.TensorSigmoid(_writeGatesLogits);
        var writeScale = NumOps.FromDouble(1.0 / _numStreams);

        var nextStreams = new Tensor<T>[_numStreams];
        var detachedStreams = new Tensor<T>[_numStreams];
        for (int i = 0; i < _numStreams; i++)
        {
            Tensor<T>? acc = null;
            for (int j = 0; j < _numStreams; j++)
            {
                var pij = Engine.Reshape(Engine.TensorSlice(pMat, new[] { i, j }, new[] { 1, 1 }), new[] { 1 });
                var term = Engine.TensorMultiply(pij, _streams[j]);
                acc = acc is null ? term : Engine.TensorAdd(acc, term);
            }

            var wi = Engine.TensorSlice(postW, new[] { i }, new[] { 1 });
            var inject = Engine.TensorMultiplyScalar(Engine.TensorMultiply(wi, input), writeScale);
            nextStreams[i] = Engine.TensorAdd(acc ?? input, inject);

            // Detach persistent stream snapshots across sequential local-credit tape scopes.
            using (TensorScope.Suspend())
            {
                var snap = new Tensor<T>(nextStreams[i].Shape.ToArray());
                nextStreams[i].Contiguous().AsSpan().CopyTo(snap.AsWritableSpan());
                detachedStreams[i] = TensorScope.Detach(snap);
            }
        }

        _streams = detachedStreams;

        Tensor<T>? readout = null;
        for (int k = 0; k < _numStreams; k++)
        {
            var rk = Engine.TensorSlice(preW, new[] { k }, new[] { 1 });
            var term = Engine.TensorMultiply(rk, nextStreams[k]);
            readout = readout is null ? term : Engine.TensorAdd(readout, term);
        }

        return readout ?? input;
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _streams = null;
    }
}

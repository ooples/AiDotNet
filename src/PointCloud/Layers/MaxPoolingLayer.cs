// File-level, deliberately: two Tensors namespaces in the project's global usings also define a
// TensorLayout, so [TensorLayout(...)] only binds when this import shadows them from a nearer scope.
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.PointCloud.Layers;

/// <summary>
/// Implements global max pooling for point clouds to extract global features.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <b>For Beginners:</b> Max pooling takes the maximum value across all points for each feature channel.
///
/// How it works:
/// - Input: N points, each with C features [N, C]
/// - Operation: For each feature channel, find the maximum value across all N points
/// - Output: A single vector of C features [1, C]
///
/// Why it's useful:
/// - Creates a global representation of the entire point cloud
/// - Achieves permutation invariance (order of points doesn't matter)
/// - Reduces dimensionality from many points to one feature vector
///
/// Example:
/// - Input: 1024 points with 64 features each = [1024, 64]
/// - Max pooling across points
/// - Output: 1 global feature vector with 64 features = [1, 64]
///
/// This is a key component in PointNet for making the network invariant to point order.
/// </remarks>
// One cloud as [numPoints, numFeatures] or a batch of them as [clouds, numPoints, numFeatures]. The maximum is taken over
// the points of each cloud, so what is left is one row of features per cloud: [1, numFeatures] or [clouds, numFeatures].
// The point axis is Length, as in TNetLayer, the sibling that feeds this layer - Length rather than Time because a point
// cloud's ordering carries no meaning (that permutation invariance is the whole point of pooling here).
[TensorLayout(TensorAxis.Batch, TensorAxis.Length, TensorAxis.Features, Direction = TensorLayoutDirection.Input, BatchOptional = true,
    Note = "Point clouds as [clouds, numPoints, numFeatures], or one cloud as [numPoints, numFeatures].")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output,
    Note = "One global feature vector per cloud; a single cloud gives one row.")]
public partial class MaxPoolingLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Straight off <c>ForwardTraced</c>, which reduces the point axis away. A single cloud keeps one row, the
    /// <c>[1, numFeatures]</c> output shape the constructor also declares via <c>base([0, numFeatures], [1, numFeatures])</c>.
    /// The 1 is structural, not a configured size, which is why it is the one literal in this contract.
    /// </para>
    /// <para>
    /// THE FEATURE AXIS IS <c>Same</c>, NOT <c>Fixed(_numFeatures)</c>. <c>ReduceMax</c> touches only
    /// the points and hands back whatever width arrived; nothing in the forward pass ever compares
    /// the input's width against <c>_numFeatures</c>, which is used solely to declare the base
    /// shapes. Declaring the field would state a constraint the layer does not enforce and would be
    /// wrong for any caller that pools a differently-sized cloud.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank is not (2 or 3)) return null;

        return new[]
        {
            new OutputAxisContract(TensorAxis.Batch, inputRank == 2 ? AxisRelation.Fixed(1) : AxisRelation.Same(TensorAxis.Batch)),
            _leadingChannelsDropped == 0
                ? new OutputAxisContract(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features))
                : new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_numFeatures)),
        };
    }

    private readonly int _numFeatures;
    private int _numPoints;

    /// <summary>
    /// Initializes a new instance of the MaxPoolingLayer class.
    /// </summary>
    /// <param name="numFeatures">Number of feature channels to pool.</param>
    /// <remarks>
    /// <b>For Beginners:</b> Creates a max pooling layer for point cloud global feature extraction.
    ///
    /// The number of features determines the output size:
    /// - If input is [N, 64], output will be [1, 64]
    /// - If input is [N, 128], output will be [1, 128]
    /// - If input is [B, N, 128], a batch of B clouds, output will be [B, 128]
    ///
    /// This layer has no trainable parameters - it's a fixed operation that
    /// selects the maximum value for each feature across all points.
    /// </remarks>
    public MaxPoolingLayer(int numFeatures)
        : this(numFeatures, 0)
    {
    }

    /// <summary>
    /// Creates a global max pooling layer that first drops the leading <paramref name="leadingChannelsDropped"/>
    /// channels of every point - the centroid xyz a PointNet++ set-abstraction level carries in front of its
    /// features - and pools the <paramref name="numFeatures"/> channels after them.
    /// </summary>
    /// <param name="numFeatures">Number of feature channels to pool (the output width).</param>
    /// <param name="leadingChannelsDropped">Channels at the start of each input row that are not pooled.</param>
    /// <remarks>
    /// <b>For Beginners:</b> PointNet++ passes every level's point positions along with its features. The positions
    /// must not reach the classifier (it would then depend on where the cloud sits in space), so this layer removes
    /// them before taking the per-feature maximum. Doing it inside the layer keeps the whole classifier one plain
    /// chain of layers, which is what training features such as gradient checkpointing walk.
    /// </remarks>
    public MaxPoolingLayer(int numFeatures, int leadingChannelsDropped)
        : base([0, leadingChannelsDropped + numFeatures], [1, numFeatures])
    {
        if (leadingChannelsDropped < 0)
            throw new ArgumentOutOfRangeException(nameof(leadingChannelsDropped), leadingChannelsDropped,
                "The number of dropped leading channels cannot be negative.");
        _numFeatures = numFeatures;
        _leadingChannelsDropped = leadingChannelsDropped;
        Parameters = Vector<T>.Empty(); // No trainable parameters
    }

    private readonly int _leadingChannelsDropped;

    /// <summary>The leading input channels this layer drops before pooling (0 for a plain global max pool).</summary>
    internal int LeadingChannelsDropped => _leadingChannelsDropped;

    /// <summary>The number of channels pooled, which is the output width.</summary>
    internal int PooledFeatures => _numFeatures;

    /// <summary>Records the dropped leading channels, which the input/output shapes alone cannot express.</summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["PC_LeadingChannelsDropped"] =
            _leadingChannelsDropped.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        bool isBatch = input.Rank == 3;
        int pointAxis = isBatch ? 1 : 0;
        _numPoints = input.Shape[pointAxis];
        if (_leadingChannelsDropped > 0)
        {
            int kept = input.Shape[pointAxis + 1] - _leadingChannelsDropped;
            input = isBatch
                ? Engine.TensorSlice(input, [0, 0, _leadingChannelsDropped], [input.Shape[0], _numPoints, kept])
                : Engine.TensorSlice(input, [0, _leadingChannelsDropped], [_numPoints, kept]);
        }

        // Select the discrete winning point per feature (the first of equal maxima, as ReduceMax's index does), then
        // express the exact selected value as detached-mask * input followed by a tape-tracked sum. This preserves
        // max-pooling forward semantics and avoids the package ReduceMax backward's incorrect routing for the
        // point-cloud reduction shapes exercised by DGCNN finite differences. The mask is built from engine ops, so a
        // compiled training step traces it; reading ReduceMax's indices on the host read a traced value.
        var maxima = Engine.ReduceMax(input, [pointAxis], true, out _);
        var hits = Engine.TensorEquals(input, Engine.TensorBroadcastTo(maxima, input._shape));
        var maxMask = Engine.StopGradient(Engine.TensorMultiply(hits, Engine.TensorEquals(Engine.TensorCumSum(hits, pointAxis), NumOps.One)));

        var pooledOutput = Engine.ReduceSum(
            Engine.TensorMultiply(input, maxMask), [pointAxis], keepDims: !isBatch);

        return pooledOutput;
    }

    /// <inheritdoc />
    public override void ClearGradients()
    {
        // No gradients to clear
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _numPoints = 0;
    }

    /// <inheritdoc />
    public override bool SupportsTraining => false; // No parameters to update; still participates in backprop
}

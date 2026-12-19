using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Helpers;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Implements mesh pooling via edge collapse for MeshCNN-style networks.
/// </summary>
/// <remarks>
/// <para>
/// MeshPoolLayer reduces the number of edges in a mesh by MeshCNN edge collapse (Hanocka et al. 2019, sec. 4.2).
/// Edges are collapsed in ascending order of the squared L2 norm of their features. Collapsing edge <c>e</c>
/// merges its two vertices, and each of its two faces <c>(e, a, b)</c> becomes a single edge whose features
/// are the average of <c>a</c>, <c>b</c> and <c>e</c> (the reference <c>MeshUnion</c> average). Collapses that
/// would create a non-manifold result are skipped exactly as in the reference implementation.
/// </para>
/// <para><b>For Beginners:</b> Just like pooling shrinks an image by combining pixels,
/// mesh pooling shrinks a mesh by combining edges. Edges whose features are weakest (smallest norm)
/// are collapsed first, and the features of the edges that get merged are averaged.
///
/// The process:
/// 1. Rank all edges by the squared norm of their features (smallest first)
/// 2. Collapse edges in that order, merging the neighboring edges of each collapsed edge
/// 3. Stop when the target edge count is reached
/// 4. Average the features of every merged group and rebuild the adjacency of the remaining edges
/// </para>
/// <para>
/// Reference: "MeshCNN: A Network with an Edge" by Hanocka et al., SIGGRAPH 2019
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.Graph)]
[LayerCategory(LayerCategory.Pooling)]
[LayerTask(LayerTask.GraphProcessing)]
[LayerTask(LayerTask.DownSampling)]
[LayerProperty(ApiShape = LayerApiShape.GraphWithSetup, IsTrainable = false, ChangesShape = true, TestInputShape = "4, 4", TestConstructorArgs = "4, 3, 4", TestSetupCode = "var e = new int[4, 4]; for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) e[i, j] = (i + j + 1) % 4; ((AiDotNet.NeuralNetworks.Layers.MeshPoolLayer<double>)layer).SetEdgeAdjacency(e);")]
// Rank 2 ONLY: ForwardTraced opens with `if (input.Rank != 2 || input.Shape[1] != InputChannels) throw`,
// quoting the expected shape as [numEdges, InputChannels]. The leading axis is Other because it counts
// MESH EDGES - an unordered set indexed by an adjacency table - the same call PointConvolutionLayer makes
// for its point axis.
[TensorLayout(TensorAxis.Other, TensorAxis.Channels, Direction = TensorLayoutDirection.Input,
    Note = "Leading axis is the mesh edge count; edges are an unordered set, so it takes no sequence role.")]
[TensorLayout(TensorAxis.Other, TensorAxis.Channels, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class MeshPoolLayer<T> : LayerBase<T>, IShapeContract
{
    /// <summary>
    /// Returns the parameter roles for per-role optimizer configuration. The layer has no trainable
    /// parameters (edge collapse averages features), so the map is empty; kept for callers of the
    /// previously generated query.
    /// </summary>
    public virtual Dictionary<string, string> GetParameterRoles() => new Dictionary<string, string>();

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// The channel axis is a real claim and the edge axis deliberately is not.
    /// </para>
    /// <para>
    /// Channels: <c>Same</c>. This layer MERGES edges, it does not project them - each output row is the
    /// channel-wise mean of the input rows collapsed into it, so the width that goes in is the width that
    /// comes out.
    /// </para>
    /// <para>
    /// Edges: <c>Unknown</c>, and that is the accurate answer rather than a cautious one. The count is
    /// <c>Math.Min(TargetEdges, numEdges)</c> - it SATURATES. <c>Fixed(TargetEdges)</c> would be wrong for
    /// any mesh smaller than the target (the layer keeps all of its edges and returns <c>numEdges</c>),
    /// and no relation in the vocabulary saturates: <c>Window</c>, <c>Scaled</c> and <c>Product</c> are
    /// all monotonically unbounded in the input. Declaring it unknown stops inference at a named boundary
    /// instead of fabricating a formula that is right only for large meshes.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 2 || TargetEdges <= 0) return null;

        return new[]
        {
            new OutputAxisContract(
                TensorAxis.Other,
                AxisRelation.Unknown(
                    $"Edge count is min({TargetEdges}, numEdges) - it saturates at the target, and no "
                    + "relation in the vocabulary saturates.")),
            new OutputAxisContract(TensorAxis.Channels, AxisRelation.Same(TensorAxis.Channels)),
        };
    }

    #region Properties

    /// <summary>
    /// Gets the target number of edges after pooling.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This determines how much the mesh is simplified. For example, pooling from
    /// 750 edges to 450 edges removes about 40% of the edges.
    /// </para>
    /// </remarks>
    public int TargetEdges { get; private set; }

    /// <summary>
    /// Gets the number of input feature channels per edge.
    /// </summary>
    public int InputChannels { get; private set; }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["TargetEdges"] = TargetEdges.ToString();
        metadata["NumNeighbors"] = _numNeighbors.ToString();
        return metadata;
    }

    /// <summary>
    /// Gets a value indicating whether this layer supports training.
    /// </summary>
    /// <value>Always <c>true</c>: the layer has no parameters but passes gradients to the layers before it.</value>
    public override bool SupportsTraining => true;

    /// <summary>
    /// Gets or sets the edge indices that remain after pooling.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is set during the forward pass and can be used to track which edges
    /// were preserved through pooling.
    /// </para>
    /// </remarks>
    public int[]? RemainingEdgeIndices { get; private set; }

    /// <summary>
    /// Gets or sets the updated edge adjacency after pooling.
    /// </summary>
    /// <remarks>
    /// <para>
    /// After pooling, the edge adjacency must be updated to reflect the new
    /// connectivity of the reduced mesh.
    /// </para>
    /// </remarks>
    public int[,]? UpdatedAdjacency { get; private set; }

    #endregion

    #region Private Fields

    /// <summary>
    /// Cached edge adjacency from the last forward pass.
    /// </summary>
    private int[,]? _lastEdgeAdjacency;

    /// <summary>
    /// Number of neighboring edges per edge (always 4: MeshCNN's one-ring of a triangle-mesh edge).
    /// </summary>
    private readonly int _numNeighbors;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance of the <see cref="MeshPoolLayer{T}"/> class.
    /// </summary>
    /// <param name="inputChannels">Number of input feature channels per edge.</param>
    /// <param name="targetEdges">Target number of edges after pooling.</param>
    /// <param name="numNeighbors">Number of neighboring edges per edge. Must be 4 (MeshCNN's one-ring).</param>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when parameters are invalid.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a mesh pooling layer that reduces mesh complexity.</para>
    /// <para>
    /// Example: If your mesh has 750 edges and you want to reduce it to 450 edges,
    /// set targetEdges=450. The layer collapses the edges with the smallest feature norm until 450 remain.
    /// </para>
    /// </remarks>
    public MeshPoolLayer(
        int inputChannels,
        int targetEdges,
        int numNeighbors = 4)
        : base([inputChannels], [inputChannels], (IActivationFunction<T>)new IdentityActivation<T>())
    {
        if (inputChannels <= 0)
            throw new ArgumentOutOfRangeException(nameof(inputChannels), "Input channels must be positive.");
        if (targetEdges <= 0)
            throw new ArgumentOutOfRangeException(nameof(targetEdges), "Target edges must be positive.");
        if (numNeighbors != 4)
            throw new ArgumentOutOfRangeException(nameof(numNeighbors),
                "MeshCNN edge collapse works on the 4-edge one-ring (a, b, c, d) of a triangle-mesh edge; numNeighbors must be 4.");

        InputChannels = inputChannels;
        TargetEdges = targetEdges;
        _numNeighbors = numNeighbors;
    }

    #endregion

    #region Forward Pass

    /// <summary>
    /// Performs the forward pass of mesh pooling.
    /// </summary>
    /// <param name="input">Edge features tensor of shape [numEdges, InputChannels].</param>
    /// <returns>Pooled edge features of shape [min(TargetEdges, numEdges), InputChannels].</returns>
    /// <exception cref="ArgumentException">Thrown when input has invalid shape.</exception>
    /// <exception cref="InvalidOperationException">Thrown when edge adjacency is not set.</exception>
    /// <remarks>
    /// <para>
    /// The collapse plan (which edges merge into which) is integer bookkeeping computed from the feature norms.
    /// The pooled features themselves are an average of gathered input rows built from engine ops on the
    /// gradient tape, so every layer before the pool receives a gradient (the reference
    /// <c>MeshUnion.rebuild_features_average</c> is likewise a differentiable matmul with the group matrix).
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 2 || input.Shape[1] != InputChannels)
        {
            throw new ArgumentException(
                $"MeshPoolLayer expects input shape [numEdges, {InputChannels}], got [{string.Join(", ", input._shape)}].",
                nameof(input));
        }

        if (_lastEdgeAdjacency == null)
        {
            throw new InvalidOperationException(
                "Edge adjacency must be set via SetEdgeAdjacency before calling Forward.");
        }

        int numEdges = input.Shape[0];
        if (_lastEdgeAdjacency.GetLength(0) < numEdges)
        {
            throw new ArgumentException(
                $"Edge adjacency has {_lastEdgeAdjacency.GetLength(0)} rows but the input has {numEdges} edges.",
                nameof(input));
        }

        int numToKeep = Math.Min(TargetEdges, numEdges);
        if (numEdges <= TargetEdges)
        {
            // Nothing to collapse: the mesh already has at most TargetEdges edges.
            RemainingEdgeIndices = Enumerable.Range(0, numEdges).ToArray();
            var same = new int[numEdges, _numNeighbors];
            Array.Copy(_lastEdgeAdjacency, same, numEdges * _numNeighbors);
            UpdatedAdjacency = same;
            return input;
        }

        // MeshCNN's priority queue: edges in ascending order of squared feature norm (ties by edge id).
        // Ranking only - it is not part of the differentiable output.
        int[] queue;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var squaredNorms = Engine.ReduceSum(Engine.TensorMultiply(input, input), [1], keepDims: false);
            queue = SortEdgesByImportance(squaredNorms, numEdges);
        }

        var collapse = new MeshEdgeCollapse(_lastEdgeAdjacency, numEdges, numToKeep);
        collapse.Run(queue);

        RemainingEdgeIndices = collapse.RemainingEdges;
        UpdatedAdjacency = collapse.NewAdjacency;
        return AverageGroups(input, collapse.Groups, numToKeep);
    }

    /// <summary>
    /// Builds the pooled features: row r is the mean of the input rows in group r (zero for padding rows).
    /// </summary>
    /// <remarks>
    /// The members of all groups are gathered as one packed list and summed into their output rows with a
    /// scatter-add, so the work is proportional to the total membership rather than rows times the largest
    /// group (a boundary fan with one group of n + 1 edges beside n singletons needed (n + 1)^2 padded slots).
    /// Both ops are on the gradient tape; the per-row counts are constants.
    /// </remarks>
    private Tensor<T> AverageGroups(Tensor<T> input, IReadOnlyList<int[]> groups, int numRows)
    {
        int total = 0;
        for (int r = 0; r < numRows && r < groups.Count; r++) total += groups[r].Length;

        if (total == 0)
        {
            return new Tensor<T>([numRows, InputChannels]);
        }

        var members = new int[total];
        var rowOfMember = new int[total];
        var denominator = new double[numRows];
        int k = 0;
        for (int r = 0; r < numRows; r++)
        {
            int[] group = r < groups.Count ? groups[r] : Array.Empty<int>();
            for (int i = 0; i < group.Length; i++)
            {
                members[k] = group[i];
                rowOfMember[k] = r;
                k++;
            }

            // Empty groups (padding rows) divide a zero sum by one.
            denominator[r] = Math.Max(1, group.Length);
        }

        var gathered = Engine.TensorGather(input, new Tensor<int>(members, [total]), 0);                 // [M, C]
        var sums = Engine.ScatterAdd(gathered, new Tensor<int>(rowOfMember, [total]), 0, numRows);      // [R, C]
        var counts = new Tensor<double>(denominator, [numRows, 1]).Cast<T>();
        return Engine.TensorDivide(sums, Engine.TensorTile(counts, [1, InputChannels]));
    }

    /// <summary>
    /// Sets the edge adjacency information for the current mesh.
    /// </summary>
    /// <param name="edgeAdjacency">
    /// A 2D array of shape [numEdges, 4] in MeshCNN's <c>gemm_edges</c> order: for edge <c>e</c>,
    /// <c>(a, b)</c> are the other two edges of its first face in cyclic order after <c>e</c>, and
    /// <c>(c, d)</c> the other two edges of its second face; -1 marks a missing (boundary) neighbor.
    /// </param>
    /// <exception cref="ArgumentNullException">Thrown when edgeAdjacency is null.</exception>
    /// <exception cref="ArgumentException">Thrown when edgeAdjacency does not have 4 columns.</exception>
    public void SetEdgeAdjacency(int[,] edgeAdjacency)
    {
        if (edgeAdjacency == null)
            throw new ArgumentNullException(nameof(edgeAdjacency));
        if (edgeAdjacency.GetLength(1) != _numNeighbors)
            throw new ArgumentException(
                $"Edge adjacency must have {_numNeighbors} neighbors per edge, got {edgeAdjacency.GetLength(1)}.",
                nameof(edgeAdjacency));

        _lastEdgeAdjacency = edgeAdjacency;
    }

    /// <summary>
    /// Orders edge indices by ascending score, ties by edge index (the pop order of MeshCNN's heap of
    /// <c>[squared_norm, edge_id]</c> pairs).
    /// </summary>
    private int[] SortEdgesByImportance(Tensor<T> importanceScores, int numEdges)
    {
        // Stable O(N log N) ordering without allocating pairwise N-by-N rank grids.
        var values = importanceScores.Reshape(new[] { numEdges }).ToArray();
        return Enumerable.Range(0, numEdges).OrderBy(i => values[i], Comparer<T>.Create(NumOps.Compare)).ToArray();
    }

    #endregion

    #region State Management

    /// <summary>
    /// Resets the cached state from forward/backward passes.
    /// </summary>
    public override void ResetState()
    {
        RemainingEdgeIndices = null;
        UpdatedAdjacency = null;
    }

    #endregion

    /// <summary>
    /// MeshCNN's edge-collapse bookkeeping (<c>MeshPool.__pool_main</c> of Hanocka et al.'s reference code):
    /// collapses edges in queue order, merges each collapsed edge's two faces into two edges, and records which
    /// original edges were merged into each surviving edge.
    /// </summary>
    private sealed class MeshEdgeCollapse
    {
        private readonly int[,] _gemm;
        private readonly int[,] _sides;
        private readonly int[,] _edgeVertices;
        private readonly List<int>[] _vertexEdges;
        private readonly bool[] _mask;
        private readonly bool[] _inert;
        private readonly HashSet<int>[] _groups;
        private readonly int _numEdges;
        private readonly int _target;
        private int _edgesCount;

        public MeshEdgeCollapse(int[,] adjacency, int numEdges, int target)
        {
            _numEdges = numEdges;
            _target = target;
            _edgesCount = numEdges;
            _gemm = new int[numEdges, 4];
            for (int e = 0; e < numEdges; e++)
            {
                for (int p = 0; p < 4; p++)
                {
                    int nb = adjacency[e, p];
                    _gemm[e, p] = nb >= 0 && nb < numEdges ? nb : -1;
                }
            }

            // sides[e, p] = position of e in the one-ring of its p-th neighbor (MeshCNN's `sides`).
            _sides = new int[numEdges, 4];
            for (int e = 0; e < numEdges; e++)
            {
                for (int p = 0; p < 4; p++)
                {
                    _sides[e, p] = -1;
                    int nb = _gemm[e, p];
                    if (nb < 0) continue;
                    for (int q = 0; q < 4; q++)
                    {
                        if (_gemm[nb, q] == e)
                        {
                            _sides[e, p] = q;
                            break;
                        }
                    }
                }
            }

            // A row with no neighbor at all is not part of any face: it is a padding row emitted by an earlier
            // pool (the reference tracks those through mesh.edges_count and never queues them). Such inert rows
            // are not live edges: they do not count toward the edge count and are never collapsed, so padding
            // cannot trigger extra collapses of real edges. Finish re-emits them only into rows that would
            // otherwise be padding.
            _mask = new bool[numEdges];
            _inert = new bool[numEdges];
            _groups = new HashSet<int>[numEdges];
            for (int e = 0; e < numEdges; e++)
            {
                bool inert = true;
                for (int p = 0; p < 4 && inert; p++) inert = _gemm[e, p] < 0;
                _inert[e] = inert;
                _mask[e] = !inert;
                if (inert) _edgesCount--;
                _groups[e] = new HashSet<int> { e };
            }

            (_edgeVertices, _vertexEdges) = RecoverVertices();
            RemainingEdges = Array.Empty<int>();
            NewAdjacency = new int[0, 4];
            Groups = Array.Empty<int[]>();
        }

        public int[] RemainingEdges { get; private set; }

        public int[,] NewAdjacency { get; private set; }

        public IReadOnlyList<int[]> Groups { get; private set; }

        /// <summary>
        /// Recovers the vertex of each edge end from the one-ring. In MeshCNN's gemm order, for a consistently
        /// oriented mesh, neighbors 0 and 3 share one end of the edge and neighbors 1 and 2 the other, so the
        /// vertices are the classes of edge ends joined through those shared corners.
        /// </summary>
        private (int[,] EdgeVertices, List<int>[] VertexEdges) RecoverVertices()
        {
            var parent = new int[2 * _numEdges];
            for (int i = 0; i < parent.Length; i++) parent[i] = i;

            int Find(int x)
            {
                while (parent[x] != x)
                {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }

                return x;
            }

            for (int e = 0; e < _numEdges; e++)
            {
                for (int p = 0; p < 4; p++)
                {
                    int nb = _gemm[e, p];
                    int q = _sides[e, p];
                    if (nb < 0 || q < 0) continue;
                    int a = Find(2 * e + EndOf(p));
                    int b = Find(2 * nb + EndOf(q));
                    if (a != b) parent[a] = b;
                }
            }

            var ids = new Dictionary<int, int>();
            var edgeVertices = new int[_numEdges, 2];
            for (int e = 0; e < _numEdges; e++)
            {
                for (int s = 0; s < 2; s++)
                {
                    int root = Find(2 * e + s);
                    if (!ids.TryGetValue(root, out int id))
                    {
                        id = ids.Count;
                        ids[root] = id;
                    }

                    edgeVertices[e, s] = id;
                }
            }

            var vertexEdges = new List<int>[ids.Count];
            for (int v = 0; v < vertexEdges.Length; v++) vertexEdges[v] = new List<int>();
            for (int e = 0; e < _numEdges; e++)
            {
                vertexEdges[edgeVertices[e, 0]].Add(e);
                if (edgeVertices[e, 1] != edgeVertices[e, 0]) vertexEdges[edgeVertices[e, 1]].Add(e);
            }

            return (edgeVertices, vertexEdges);
        }

        private static int EndOf(int position) => position == 0 || position == 3 ? 0 : 1;

        public void Run(int[] queue)
        {
            foreach (int edgeId in queue)
            {
                if (_edgesCount <= _target) break;
                if (_mask[edgeId]) PoolEdge(edgeId);
            }

            // A mesh with boundaries or a non-manifold one-ring can run out of collapsible edges before reaching
            // the target (the reference implementation requires closed manifold meshes and fails there). Absorb
            // the remaining lowest-norm edges into an adjacent surviving edge so the output keeps the target size.
            // Absorbing an edge deletes every face that contains it: the other edges of those faces lose that face
            // as a whole (both entries of the pair become -1, the boundary encoding), so no half face survives.
            int surviving = 0;
            for (int e = 0; e < _numEdges; e++) if (_mask[e]) surviving++;
            foreach (int edgeId in queue)
            {
                if (surviving <= _target) break;
                if (!_mask[edgeId]) continue;
                if (AbsorbEdge(edgeId)) surviving--;
            }

            // Absorption only removes faces, so an edge skipped for lack of a recipient never gains one later:
            // one pass decides. Dropping such an edge would silently discard its whole collapse group.
            if (surviving > _target)
            {
                throw new InvalidOperationException(
                    $"MeshPoolLayer cannot pool this mesh to {_target} edges: {surviving} edges remain and the " +
                    "rest have no adjacent surviving edge to merge into. Use a larger target edge count or a " +
                    "mesh whose edges stay connected.");
            }

            Finish();
        }

        /// <summary>
        /// Merges <paramref name="edgeId"/>'s group into an adjacent surviving edge and deletes its faces.
        /// Returns false, changing nothing, when no adjacent edge survives to receive the group.
        /// </summary>
        private bool AbsorbEdge(int edgeId)
        {
            // Prefer a neighbor that keeps a face after the deletion (it shares only one face with edgeId).
            int into = -1;
            int fallback = -1;
            for (int p = 0; p < 4 && into < 0; p++)
            {
                int nb = _gemm[edgeId, p];
                if (nb < 0 || nb == edgeId || !_mask[nb]) continue;
                if (fallback < 0) fallback = nb;
                int shared = 0;
                for (int q = 0; q < 4; q += 2)
                {
                    if (_gemm[nb, q] == edgeId || _gemm[nb, q + 1] == edgeId) shared++;
                }

                if (shared < 2) into = nb;
            }

            if (into < 0) into = fallback;
            if (into < 0) return false;

            // The dead edge's group is never read again (only surviving groups reach Finish), so its storage is
            // transferred: the smaller set is merged into the larger, which the recipient keeps. Copying the
            // growing group into each next recipient was quadratic along a fan of absorptions.
            var recipient = _groups[into];
            var absorbed = _groups[edgeId];
            if (absorbed.Count > recipient.Count)
            {
                absorbed.UnionWith(recipient);
                _groups[into] = absorbed;
            }
            else
            {
                recipient.UnionWith(absorbed);
            }

            _groups[edgeId] = new HashSet<int>();
            _mask[edgeId] = false;
            for (int p = 0; p < 4; p++)
            {
                int nb = _gemm[edgeId, p];
                if (nb < 0) continue;
                for (int q = 0; q < 4; q++)
                {
                    if (_gemm[nb, q] == edgeId) ClearFace(nb, q - (q % 2));
                }
            }

            return true;
        }

        /// <summary>Removes the face stored at positions (pair, pair + 1) of <paramref name="edgeId"/>.</summary>
        private void ClearFace(int edgeId, int pair)
        {
            for (int k = pair; k < pair + 2; k++)
            {
                _gemm[edgeId, k] = -1;
                _sides[edgeId, k] = -1;
            }
        }

        private void Finish()
        {
            var newIndex = new int[_numEdges];
            var remaining = new List<int>();
            for (int e = 0; e < _numEdges; e++)
            {
                newIndex[e] = -1;
                if (_mask[e]) remaining.Add(e);
            }

            // Inert rows (padding from an earlier pool) fill slots that would otherwise be padding.
            for (int e = 0; e < _numEdges && remaining.Count < _target; e++)
            {
                if (_inert[e]) remaining.Add(e);
            }

            for (int r = 0; r < remaining.Count && r < _target; r++) newIndex[remaining[r]] = r;

            // The reference pads with zero rows when collapses overshoot the target (each collapse removes 3 edges).
            var remainingEdges = new int[_target];
            var adjacency = new int[_target, 4];
            var groups = new int[_target][];
            for (int r = 0; r < _target; r++)
            {
                if (r < remaining.Count)
                {
                    int e = remaining[r];
                    remainingEdges[r] = e;
                    var group = _groups[e];
                    var members = new int[group.Count];
                    group.CopyTo(members);
                    Array.Sort(members);
                    groups[r] = members;
                    for (int p = 0; p < 4; p += 2)
                    {
                        // A face is a pair of neighbors; if either one is gone the face is gone (-1, -1).
                        int nb0 = _gemm[e, p] >= 0 ? newIndex[_gemm[e, p]] : -1;
                        int nb1 = _gemm[e, p + 1] >= 0 ? newIndex[_gemm[e, p + 1]] : -1;
                        bool complete = nb0 >= 0 && nb1 >= 0;
                        adjacency[r, p] = complete ? nb0 : -1;
                        adjacency[r, p + 1] = complete ? nb1 : -1;
                    }
                }
                else
                {
                    remainingEdges[r] = -1;
                    groups[r] = Array.Empty<int>();
                    for (int p = 0; p < 4; p++) adjacency[r, p] = -1;
                }
            }

            RemainingEdges = remainingEdges;
            NewAdjacency = adjacency;
            Groups = groups;
        }

        private void PoolEdge(int edgeId)
        {
            if (HasBoundaries(edgeId) || !IsLocallyConsistent(edgeId))
            {
                return;
            }

            if (CleanSide(edgeId, 0) && CleanSide(edgeId, 2) && IsOneRingValid(edgeId))
            {
                PoolSide(edgeId, 0);
                PoolSide(edgeId, 2);
                MergeVertices(edgeId);
                _mask[edgeId] = false;
                _edgesCount--;
            }
        }

        private bool HasBoundaries(int edgeId)
        {
            for (int p = 0; p < 4; p++)
            {
                int nb = _gemm[edgeId, p];
                if (nb < 0) return true;
                for (int q = 0; q < 4; q++)
                {
                    if (_gemm[nb, q] < 0) return true;
                }
            }

            return false;
        }

        /// <summary>
        /// Guards against adjacency tables that are not a valid MeshCNN one-ring (asymmetric neighbor lists,
        /// repeated or removed neighbors). Always true on a manifold triangle mesh, so it never changes the
        /// reference result there.
        /// </summary>
        private bool IsLocallyConsistent(int edgeId)
        {
            if (!IsSymmetric(edgeId)) return false;
            for (int p = 0; p < 4; p++)
            {
                int nb = _gemm[edgeId, p];
                if (nb == edgeId || !_mask[nb] || !IsSymmetric(nb)) return false;
                for (int q = p + 1; q < 4; q++)
                {
                    if (_gemm[edgeId, q] == nb) return false;
                }
            }

            return true;
        }

        private bool IsSymmetric(int edgeId)
        {
            for (int p = 0; p < 4; p++)
            {
                int nb = _gemm[edgeId, p];
                int q = _sides[edgeId, p];
                if (nb < 0 || q < 0 || _gemm[nb, q] != edgeId) return false;
            }

            return true;
        }

        private bool CleanSide(int edgeId, int side)
        {
            if (_edgesCount <= _target) return false;
            var invalid = GetInvalids(edgeId, side);
            while (invalid is not null && invalid.Length != 0 && _edgesCount > _target)
            {
                RemoveTriplet(invalid);
                if (_edgesCount <= _target) return false;
                if (HasBoundaries(edgeId) || !IsLocallyConsistent(edgeId)) return false;
                invalid = GetInvalids(edgeId, side);
            }

            return invalid is not null;
        }

        private bool IsOneRingValid(int edgeId)
        {
            int va = _edgeVertices[edgeId, 0];
            int vb = _edgeVertices[edgeId, 1];
            var ringA = new HashSet<int>();
            foreach (int e in _vertexEdges[va])
            {
                ringA.Add(_edgeVertices[e, 0]);
                ringA.Add(_edgeVertices[e, 1]);
            }

            var ringB = new HashSet<int>();
            foreach (int e in _vertexEdges[vb])
            {
                ringB.Add(_edgeVertices[e, 0]);
                ringB.Add(_edgeVertices[e, 1]);
            }

            ringB.Remove(va);
            ringB.Remove(vb);
            ringA.IntersectWith(ringB);
            return ringA.Count == 2;
        }

        private void PoolSide(int edgeId, int side)
        {
            int keyA = _gemm[edgeId, side];
            int keyB = _gemm[edgeId, side + 1];
            int sideA = _sides[edgeId, side];
            int sideB = _sides[edgeId, side + 1];
            int otherSideB = (sideB - (sideB % 2) + 2) % 4;
            int otherKeyB0 = _gemm[keyB, otherSideB];
            int otherKeyB1 = _gemm[keyB, otherSideB + 1];
            RedirectEdges(keyA, sideA - (sideA % 2), otherKeyB0, _sides[keyB, otherSideB]);
            RedirectEdges(keyA, sideA - (sideA % 2) + 1, otherKeyB1, _sides[keyB, otherSideB + 1]);
            Union(keyB, keyA);
            Union(edgeId, keyA);
            _mask[keyB] = false;
            RemoveEdge(keyB);
            _edgesCount--;
        }

        private int[]? GetInvalids(int edgeId, int side)
        {
            int keyA = _gemm[edgeId, side];
            int keyB = _gemm[edgeId, side + 1];
            int sideA = _sides[edgeId, side];
            int sideB = _sides[edgeId, side + 1];
            if (keyA < 0 || keyB < 0 || sideA < 0 || sideB < 0) return null;
            int otherSideA = (sideA - (sideA % 2) + 2) % 4;
            int otherSideB = (sideB - (sideB % 2) + 2) % 4;
            int[] otherKeysA = { _gemm[keyA, otherSideA], _gemm[keyA, otherSideA + 1] };
            int[] otherKeysB = { _gemm[keyB, otherSideB], _gemm[keyB, otherSideB + 1] };

            var shared = new List<int>();
            for (int i = 0; i < 2; i++)
            {
                for (int j = 0; j < 2; j++)
                {
                    if (otherKeysA[i] == otherKeysB[j])
                    {
                        shared.Add(i);
                        shared.Add(j);
                    }
                }
            }

            if (shared.Count == 0) return Array.Empty<int>();
            if (shared.Count != 2) return null; // the reference asserts exactly one shared edge

            int middleEdge = otherKeysA[shared[0]];
            int updateKeyA = otherKeysA[1 - shared[0]];
            int updateKeyB = otherKeysB[1 - shared[1]];
            int updateSideA = _sides[keyA, otherSideA + 1 - shared[0]];
            int updateSideB = _sides[keyB, otherSideB + 1 - shared[1]];
            if (middleEdge < 0 || updateKeyA < 0 || updateKeyB < 0 || updateSideA < 0 || updateSideB < 0
                || !_mask[keyA] || !_mask[keyB] || !_mask[middleEdge])
            {
                return null;
            }

            RedirectEdges(edgeId, side, updateKeyA, updateSideA);
            RedirectEdges(edgeId, side + 1, updateKeyB, updateSideB);
            RedirectEdges(updateKeyA, OtherSide(updateSideA), updateKeyB, OtherSide(updateSideB));
            Union(keyA, edgeId);
            Union(keyB, edgeId);
            Union(keyA, updateKeyA);
            Union(middleEdge, updateKeyA);
            Union(keyB, updateKeyB);
            Union(middleEdge, updateKeyB);
            return new[] { keyA, keyB, middleEdge };
        }

        private static int OtherSide(int side) => side + 1 - 2 * (side % 2);

        private void RedirectEdges(int edgeA, int sideA, int edgeB, int sideB)
        {
            _gemm[edgeA, sideA] = edgeB;
            _gemm[edgeB, sideB] = edgeA;
            _sides[edgeA, sideA] = sideB;
            _sides[edgeB, sideB] = sideA;
        }

        private void RemoveTriplet(int[] invalid)
        {
            foreach (int e in invalid)
            {
                _mask[e] = false;
                // Detach the dead edge from its vertices, as PoolSide does, so the removed triplet's vertex does
                // not count as a common neighbor in later one-ring checks.
                RemoveEdge(e);
            }

            _edgesCount -= 3;
        }

        private void Union(int source, int target) => _groups[target].UnionWith(_groups[source]);

        private void RemoveEdge(int edgeId)
        {
            _vertexEdges[_edgeVertices[edgeId, 0]].Remove(edgeId);
            if (_edgeVertices[edgeId, 1] != _edgeVertices[edgeId, 0])
                _vertexEdges[_edgeVertices[edgeId, 1]].Remove(edgeId);
        }

        private void MergeVertices(int edgeId)
        {
            RemoveEdge(edgeId);
            int va = _edgeVertices[edgeId, 0];
            int vb = _edgeVertices[edgeId, 1];
            if (va == vb) return;

            // Relabel only the edges incident to vb instead of scanning the whole edge array. Every edge whose
            // endpoint is ever read again is in _vertexEdges[vb]: only the collapsed edge, the pooled-side edges
            // and removed triplets leave the lists (RemoveEdge), and their endpoints are never read afterwards.
            // The lists are concatenated as the reference's ve[a].extend(ve[b]) (no de-duplication, for reference parity).
            var listB = _vertexEdges[vb];
            foreach (int e in listB)
            {
                if (_edgeVertices[e, 0] == vb) _edgeVertices[e, 0] = va;
                if (_edgeVertices[e, 1] == vb) _edgeVertices[e, 1] = va;
            }

            _vertexEdges[va].AddRange(listB);
            listB.Clear();
        }
    }
}

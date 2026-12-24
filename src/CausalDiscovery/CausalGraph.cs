using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using Newtonsoft.Json;

namespace AiDotNet.CausalDiscovery;

/// <summary>
/// Represents a causal graph discovered from observational data: a DAG, a CPDAG (Markov equivalence
/// class), a PAG or ADMG (with latent confounders), or a directed graph with cycles (feedback). This is both a standalone queryable model and an analysis result.
/// </summary>
/// <remarks>
/// <para>
/// A causal graph stores a weighted adjacency matrix and, for every ordered pair (i, j) with a nonzero
/// weight at [i, j], the endpoint marks of the edge recorded there (<see cref="EdgeEndpoint"/>): the mark at
/// i and the mark at j. A directed edge i -&gt; j (Tail at i, Arrow at j) is recorded at [i, j] only, so the
/// two directions of a pair are independent: i -&gt; j together with j -&gt; i is an exact directed 2-cycle
/// (feedback). Every other edge (undirected i — j with Tail at both ends, bidirected i &lt;-&gt; j for a
/// latent common cause, and the Circle edges of a PAG) is one edge recorded at both [i, j] and [j, i] as
/// mirror images. <see cref="Kind"/> tells which kind of graph this is. Parent, child, ancestor and
/// descendant queries follow directed edges only; undirected neighbours are returned by
/// <see cref="GetNeighbors(int)"/>.
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of this as a map of cause-and-effect relationships. Each variable
/// is a node, and arrows between nodes show which variables directly cause changes in others.
/// The weight of each arrow tells you how strong the causal effect is.
///
/// You can query this graph to answer questions like:
/// <list type="bullet">
/// <item>"What causes variable X?" — use <see cref="GetParents(int)"/></item>
/// <item>"What does variable X affect?" — use <see cref="GetChildren(int)"/></item>
/// <item>"What is the Markov blanket of X?" — use <see cref="GetMarkovBlanket(int)"/></item>
/// <item>"What order should I process variables?" — use <see cref="TopologicalSort"/></item>
/// </list>
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for edge weights (e.g., float, double).</typeparam>
public class CausalGraph<T>
{
    private readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Gets the weighted adjacency matrix where entry [i,j] represents the causal effect from variable i to variable j.
    /// </summary>
    /// <remarks>
    /// <para>A non-zero entry at [i,j] means there is a directed edge from variable i to variable j.</para>
    /// </remarks>
    public Matrix<T> AdjacencyMatrix { get; }

    /// <summary>
    /// Endpoint marks of the edge recorded at [i, j]: the mark at i.
    /// </summary>
    [JsonProperty("SourceMarks")]
    private readonly EdgeEndpoint[,] _sourceMarks;

    /// <summary>
    /// Endpoint marks of the edge recorded at [i, j]: the mark at j.
    /// </summary>
    [JsonProperty("TargetMarks")]
    private readonly EdgeEndpoint[,] _targetMarks;

    /// <summary>
    /// Gets the number of variables in the graph.
    /// </summary>
    [JsonIgnore]
    public int NumVariables { get; }

    /// <summary>
    /// Gets the feature/variable names.
    /// </summary>
    public string[] FeatureNames { get; }

    /// <summary>
    /// Initializes a new CausalGraph from a weighted adjacency matrix and optional endpoint marks.
    /// </summary>
    /// <param name="adjacencyMatrix">Weighted adjacency matrix [d x d]. Entry [i,j] = weight of the edge recorded from i to j.</param>
    /// <param name="featureNames">Variable names. Must have length equal to the matrix dimension.</param>
    /// <param name="sourceMarks">
    /// [d x d] marks at i of the edge recorded at [i, j]; give it together with <paramref name="targetMarks"/>.
    /// When both are null, every nonzero off-diagonal weight [i, j] is the directed edge i -&gt; j, so nonzero
    /// weights in both directions are a directed 2-cycle (undirected edges must be marked explicitly).
    /// </param>
    /// <param name="targetMarks">[d x d] marks at j of the edge recorded at [i, j].</param>
    /// <exception cref="ArgumentException">
    /// Thrown when the matrix is not square, the names don't match the dimension, or the marks are invalid:
    /// only one of the two mark matrices is given; a mark matrix is not [d x d]; a diagonal entry is marked;
    /// an entry has a mark at only one end; an entry is (Arrow, Tail) (record that edge at [j, i] instead);
    /// a non-directed edge at [i, j] is not mirrored at [j, i]; a directed edge has a zero weight; a nonzero
    /// weight has no marks; or a non-directed edge has zero weight in both directions.
    /// </exception>
    [JsonConstructor]
    public CausalGraph(Matrix<T> adjacencyMatrix, string[] featureNames,
        EdgeEndpoint[,]? sourceMarks = null, EdgeEndpoint[,]? targetMarks = null)
    {
        Guard.NotNull(adjacencyMatrix);
        Guard.NotNull(featureNames);

        if (adjacencyMatrix.Rows != adjacencyMatrix.Columns)
        {
            throw new ArgumentException("Adjacency matrix must be square.", nameof(adjacencyMatrix));
        }

        if (featureNames.Length != adjacencyMatrix.Rows)
        {
            throw new ArgumentException(
                $"Feature names length ({featureNames.Length}) must match matrix dimension ({adjacencyMatrix.Rows}).",
                nameof(featureNames));
        }

        if (featureNames.Length != new HashSet<string>(featureNames).Count)
        {
            throw new ArgumentException("Feature names must be unique.", nameof(featureNames));
        }

        AdjacencyMatrix = adjacencyMatrix;
        NumVariables = adjacencyMatrix.Rows;
        FeatureNames = featureNames;
        if (sourceMarks is null != targetMarks is null)
            throw new ArgumentException("Give both sourceMarks and targetMarks, or neither.", nameof(targetMarks));
        if (sourceMarks is null || targetMarks is null)
        {
            (_sourceMarks, _targetMarks) = DirectedMarksFromWeights();
        }
        else
        {
            ValidateMarks(sourceMarks, targetMarks);
            _sourceMarks = (EdgeEndpoint[,])sourceMarks.Clone();
            _targetMarks = (EdgeEndpoint[,])targetMarks.Clone();
        }
    }

    /// <summary>
    /// Gets the kind of graph, inferred from the endpoint marks with this precedence:
    /// <see cref="CausalGraphKind.Pag"/> when some edge has a Circle mark; otherwise
    /// <see cref="CausalGraphKind.Admg"/> when some edge is bidirected (Arrow at both ends); otherwise
    /// <see cref="CausalGraphKind.Cpdag"/> when some edge is undirected (Tail at both ends); otherwise
    /// <see cref="CausalGraphKind.Cyclic"/> when the directed edges contain a cycle (a 2-cycle included);
    /// otherwise <see cref="CausalGraphKind.Dag"/>.
    /// </summary>
    /// <remarks>
    /// Mixed graphs take the first kind that applies: a graph with Circle and bidirected edges is a Pag, one
    /// with bidirected and undirected edges an Admg, and one with undirected edges and a directed cycle a Cpdag.
    /// Only <see cref="CausalGraphKind.Dag"/> supports <see cref="TopologicalSort"/>.
    /// </remarks>
    [JsonIgnore]
    public CausalGraphKind Kind
    {
        get
        {
            bool bidirected = false, undirected = false;
            for (int i = 0; i < NumVariables; i++)
            {
                for (int j = 0; j < NumVariables; j++)
                {
                    EdgeEndpoint atI = _sourceMarks[i, j], atJ = _targetMarks[i, j];
                    if (atI == EdgeEndpoint.Circle || atJ == EdgeEndpoint.Circle) return CausalGraphKind.Pag;
                    if (atI == EdgeEndpoint.Arrow && atJ == EdgeEndpoint.Arrow) bidirected = true;
                    if (atI == EdgeEndpoint.Tail && atJ == EdgeEndpoint.Tail) undirected = true;
                }
            }

            if (bidirected) return CausalGraphKind.Admg;
            if (undirected) return CausalGraphKind.Cpdag;
            return DirectedTopologicalOrder() is null ? CausalGraphKind.Cyclic : CausalGraphKind.Dag;
        }
    }

    /// <summary>
    /// Gets the endpoint marks of the edge recorded from <paramref name="from"/> to <paramref name="to"/>:
    /// (Tail, Arrow) for a directed edge from -&gt; to, the two ends of a non-directed edge between them, or
    /// (None, None) when nothing is recorded at [from, to] (for example when the only edge is to -&gt; from).
    /// </summary>
    public (EdgeEndpoint AtFrom, EdgeEndpoint AtTo) GetEndpoints(int from, int to)
    {
        ValidateIndex(from);
        ValidateIndex(to);
        return (_sourceMarks[from, to], _targetMarks[from, to]);
    }

    /// <summary>
    /// Returns whether <paramref name="i"/> and <paramref name="j"/> are joined by an undirected edge
    /// (Tail at both ends), i.e. the data do not determine its direction.
    /// </summary>
    public bool IsUndirected(int i, int j)
    {
        ValidateIndex(i);
        ValidateIndex(j);
        return IsUndirectedSlot(i, j);
    }

    /// <summary>
    /// Gets the variables joined to <paramref name="variableIndex"/> by an undirected edge. They are neither
    /// parents nor children: the direction of those edges is not identified.
    /// </summary>
    public int[] GetNeighbors(int variableIndex)
    {
        ValidateIndex(variableIndex);
        var neighbors = new List<int>();
        for (int j = 0; j < NumVariables; j++)
            if (j != variableIndex && IsUndirectedSlot(variableIndex, j))
                neighbors.Add(j);
        return [.. neighbors];
    }

    /// <summary>
    /// Adds or replaces the directed edge from -&gt; to with weight <paramref name="weight"/>. A non-directed
    /// edge between the two variables is removed; a directed edge to -&gt; from is kept, which makes a 2-cycle.
    /// </summary>
    /// <exception cref="ArgumentException">When from equals to or the weight is zero.</exception>
    public void SetDirectedEdge(int from, int to, T weight)
    {
        ValidateEdgeUpdate(from, to, weight);
        if (!IsDirectedSlot(from, to) && _sourceMarks[from, to] != EdgeEndpoint.None)
            ClearSlots(from, to);
        AdjacencyMatrix[from, to] = weight;
        _sourceMarks[from, to] = EdgeEndpoint.Tail;
        _targetMarks[from, to] = EdgeEndpoint.Arrow;
    }

    /// <summary>
    /// Sets the edge between <paramref name="i"/> and <paramref name="j"/> to an undirected edge with weight
    /// <paramref name="weight"/> in both directions, replacing any edges between them.
    /// </summary>
    /// <exception cref="ArgumentException">When i equals j or the weight is zero.</exception>
    public void SetUndirectedEdge(int i, int j, T weight)
    {
        ValidateEdgeUpdate(i, j, weight);
        AdjacencyMatrix[i, j] = weight;
        AdjacencyMatrix[j, i] = weight;
        _sourceMarks[i, j] = EdgeEndpoint.Tail;
        _targetMarks[i, j] = EdgeEndpoint.Tail;
        _sourceMarks[j, i] = EdgeEndpoint.Tail;
        _targetMarks[j, i] = EdgeEndpoint.Tail;
    }

    /// <summary>
    /// Gets the indices of parent variables (direct causes) of the specified variable: the sources of
    /// directed edges p -&gt; variable, including both members of a 2-cycle. Undirected, bidirected and PAG
    /// edges are not included.
    /// </summary>
    /// <param name="variableIndex">The index of the variable to query.</param>
    /// <returns>Array of parent variable indices.</returns>
    public int[] GetParents(int variableIndex)
    {
        ValidateIndex(variableIndex);
        var parents = new List<int>();
        for (int p = 0; p < NumVariables; p++)
            if (IsDirectedSlot(p, variableIndex)) parents.Add(p);
        return [.. parents];
    }

    /// <summary>
    /// Gets the parent variables (direct causes) of a named variable.
    /// </summary>
    /// <param name="variableName">The name of the variable to query.</param>
    /// <returns>Array of parent variable names.</returns>
    public string[] GetParents(string variableName)
    {
        int idx = GetIndex(variableName);
        return GetParents(idx).Select(i => FeatureNames[i]).ToArray();
    }

    /// <summary>
    /// Gets the indices of child variables (direct effects) of the specified variable: the targets of
    /// directed edges variable -&gt; c, including both members of a 2-cycle. Undirected, bidirected and PAG
    /// edges are not included.
    /// </summary>
    /// <param name="variableIndex">The index of the variable to query.</param>
    /// <returns>Array of child variable indices.</returns>
    public int[] GetChildren(int variableIndex)
    {
        ValidateIndex(variableIndex);
        var children = new List<int>();
        for (int c = 0; c < NumVariables; c++)
            if (IsDirectedSlot(variableIndex, c)) children.Add(c);
        return [.. children];
    }

    /// <summary>
    /// Gets the child variables (direct effects) of a named variable.
    /// </summary>
    public string[] GetChildren(string variableName)
    {
        int idx = GetIndex(variableName);
        return GetChildren(idx).Select(i => FeatureNames[i]).ToArray();
    }

    /// <summary>
    /// Gets all ancestor variables (direct and indirect causes) of the specified variable.
    /// </summary>
    /// <param name="variableIndex">The index of the variable to query.</param>
    /// <returns>Array of ancestor variable indices.</returns>
    public int[] GetAncestors(int variableIndex)
    {
        ValidateIndex(variableIndex);
        var ancestors = new HashSet<int>();
        var queue = new Queue<int>(GetParents(variableIndex));

        while (queue.Count > 0)
        {
            int current = queue.Dequeue();
            if (ancestors.Add(current))
            {
                foreach (int parent in GetParents(current))
                {
                    queue.Enqueue(parent);
                }
            }
        }

        return [.. ancestors];
    }

    /// <summary>
    /// Gets all descendant variables (direct and indirect effects) of the specified variable.
    /// </summary>
    /// <param name="variableIndex">The index of the variable to query.</param>
    /// <returns>Array of descendant variable indices.</returns>
    public int[] GetDescendants(int variableIndex)
    {
        ValidateIndex(variableIndex);
        var descendants = new HashSet<int>();
        var queue = new Queue<int>(GetChildren(variableIndex));

        while (queue.Count > 0)
        {
            int current = queue.Dequeue();
            if (descendants.Add(current))
            {
                foreach (int child in GetChildren(current))
                {
                    queue.Enqueue(child);
                }
            }
        }

        return [.. descendants];
    }

    /// <summary>
    /// Gets the Markov blanket of a variable: its parents, children, and co-parents of its children.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Markov blanket is the minimal set of variables that makes a
    /// variable conditionally independent of all others. Knowing the Markov blanket values,
    /// you have all the information needed to predict the variable — no other variables help.
    /// </para>
    /// </remarks>
    /// <param name="variableIndex">The index of the variable to query.</param>
    /// <returns>Array of Markov blanket variable indices.</returns>
    public int[] GetMarkovBlanket(int variableIndex)
    {
        ValidateIndex(variableIndex);
        var blanket = new HashSet<int>();

        // Parents
        foreach (int parent in GetParents(variableIndex))
        {
            blanket.Add(parent);
        }

        // Children and co-parents of children
        foreach (int child in GetChildren(variableIndex))
        {
            blanket.Add(child);
            foreach (int coParent in GetParents(child))
            {
                if (coParent != variableIndex)
                {
                    blanket.Add(coParent);
                }
            }
        }

        return [.. blanket];
    }

    /// <summary>
    /// Gets the weight of the edge from one variable to another.
    /// </summary>
    /// <param name="fromIndex">Source variable index.</param>
    /// <param name="toIndex">Target variable index.</param>
    /// <returns>The edge weight, or zero if no edge exists.</returns>
    public T GetEdgeWeight(int fromIndex, int toIndex)
    {
        ValidateIndex(fromIndex);
        ValidateIndex(toIndex);
        return AdjacencyMatrix[fromIndex, toIndex];
    }

    /// <summary>
    /// Gets the weight of the edge between named variables.
    /// </summary>
    public T GetEdgeWeight(string fromName, string toName)
    {
        return GetEdgeWeight(GetIndex(fromName), GetIndex(toName));
    }

    /// <summary>
    /// Returns whether the weight recorded from one variable to another is nonzero: a directed edge
    /// from -&gt; to, or a non-directed (undirected, bidirected or PAG) edge between them.
    /// </summary>
    public bool HasEdge(int fromIndex, int toIndex)
    {
        ValidateIndex(fromIndex);
        ValidateIndex(toIndex);
        return !IsZero(AdjacencyMatrix[fromIndex, toIndex]);
    }

    /// <summary>
    /// Returns whether the graph is a valid DAG: every edge is directed and there is no directed cycle
    /// (<see cref="Kind"/> is <see cref="CausalGraphKind.Dag"/>).
    /// </summary>
    /// <remarks>
    /// <para>Uses Kahn's algorithm (topological sort) to check for cycles.</para>
    /// </remarks>
    public bool IsDAG() => Kind == CausalGraphKind.Dag;

    /// <summary>
    /// Returns a topological ordering of the variables (causes before effects).
    /// </summary>
    /// <returns>Array of variable indices in topological order.</returns>
    /// <exception cref="InvalidOperationException">
    /// Thrown if the graph is not a DAG: it has undirected, bidirected or PAG edges, or a directed cycle.
    /// </exception>
    public int[] TopologicalSort()
    {
        if (Kind == CausalGraphKind.Cyclic)
            throw new InvalidOperationException("Graph contains a cycle and cannot be topologically sorted.");
        RequireDagKind("topologically sorted");
        return DirectedTopologicalOrder()
            ?? throw new InvalidOperationException("Graph contains a cycle and cannot be topologically sorted.");
    }

    /// <summary>
    /// Gets all edges in the graph as (from, to, weight) tuples, optionally filtered by minimum weight.
    /// </summary>
    /// <param name="minAbsWeight">Minimum absolute weight to include an edge. Default: 0 (all non-zero edges).</param>
    /// <returns>List of (from, to, weight) tuples.</returns>
    public List<(int From, int To, T Weight)> GetEdges(double minAbsWeight = 0.0)
    {
        var edges = new List<(int From, int To, T Weight)>();
        var flat = Tensor<T>.FromMatrix(AdjacencyMatrix).Reshape(new[] { NumVariables * NumVariables });
        var kept = Engine.TensorGreaterThan(Engine.TensorAbs(flat), _numOps.FromDouble(minAbsWeight));
        int[] positions = Engine.TensorNonzero(kept).ToArray();
        if (positions.Length == 0)
            return edges;

        T[] weights = Engine.TensorIndexSelect(flat, new Tensor<int>(positions, new[] { positions.Length }), 0).ToArray();
        for (int e = 0; e < positions.Length; e++)
        {
            edges.Add((positions[e] / NumVariables, positions[e] % NumVariables, weights[e]));
        }

        return edges;
    }

    /// <summary>
    /// Gets all edges as named tuples for human-readable output.
    /// </summary>
    public List<(string From, string To, T Weight)> GetNamedEdges(double minAbsWeight = 0.0)
    {
        return GetEdges(minAbsWeight)
            .Select(e => (FeatureNames[e.From], FeatureNames[e.To], e.Weight))
            .ToList();
    }

    /// <summary>
    /// Computes a simple node importance score based on out-degree weighted by edge strength.
    /// </summary>
    /// <returns>Dictionary mapping variable index to importance score.</returns>
    public Dictionary<int, double> GetNodeImportance()
    {
        var importance = new Dictionary<int, double>();
        var scores = Engine.ReduceSum(Engine.TensorAbs(Tensor<T>.FromMatrix(AdjacencyMatrix)), new[] { 1 }, false)
            .Cast<double>().ToArray();
        for (int i = 0; i < NumVariables; i++)
        {
            importance[i] = scores[i];
        }

        return importance;
    }

    /// <summary>
    /// Gets the number of nonzero weights in the adjacency matrix (an undirected edge counts in both directions).
    /// </summary>
    [JsonIgnore]
    public int EdgeCount
    {
        get
        {
            return Engine.TensorCountNonzero(Tensor<T>.FromMatrix(AdjacencyMatrix));
        }
    }

    /// <summary>
    /// Gets the density of the graph (fraction of possible edges that exist).
    /// </summary>
    [JsonIgnore]
    public double Density => NumVariables > 1
        ? (double)EdgeCount / (NumVariables * (NumVariables - 1))
        : 0.0;

    /// <summary>
    /// Computes the interventional distribution P(target | do(intervention = value)) using the
    /// truncated factorization formula from Pearl's do-calculus.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The do-calculus intervention do(X = x) works by:
    /// <list type="number">
    /// <item>Removing all incoming edges to the intervention variable (breaking its causes)</item>
    /// <item>Setting the intervention variable to the specified value</item>
    /// <item>Propagating the effect forward through the causal graph using the learned relationships</item>
    /// </list>
    /// </para>
    /// <para>
    /// For a linear causal model X = W^T X + ε, the truncated factorization produces:
    /// For each sample, set X_intervention = value, then simulate downstream effects using the
    /// topological order of the graph, computing each variable from its parents' values.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This answers "what would happen to Y if we FORCE X to be some value?"
    /// It's like running a simulated experiment using the discovered causal relationships.
    /// </para>
    /// </remarks>
    /// <param name="interventionVariable">Index of the variable being intervened on.</param>
    /// <param name="interventionValue">The value to set the intervention variable to.</param>
    /// <param name="targetVariable">Index of the target variable whose distribution we want.</param>
    /// <param name="observationalData">The original observational data [n_samples x n_variables].</param>
    /// <returns>An <see cref="InterventionalDistribution{T}"/> representing P(target | do(intervention = value)).</returns>
    /// <exception cref="ArgumentException">If variable indices are out of range or the same variable is used for both.</exception>
    /// <exception cref="InvalidOperationException">
    /// If the graph has undirected, bidirected or PAG edges (<see cref="Kind"/> is Cpdag, Admg or Pag): the
    /// effect of an intervention is not determined by such a graph. Orient the edges first, for example with
    /// <see cref="SetDirectedEdge(int, int, T)"/>. Also if the graph has a directed cycle, or is the summary of a
    /// time-lagged graph, whose weights relate different points in time.
    /// </exception>
    public InterventionalDistribution<T> ComputeInterventionalDistribution(
        int interventionVariable, T interventionValue,
        int targetVariable, Matrix<T> observationalData)
    {
        ValidateIndex(interventionVariable);
        ValidateIndex(targetVariable);
        if (IsLaggedSummary)
        {
            throw new InvalidOperationException(
                "The summary of a time-lagged graph has no same-time effects to compute an interventional distribution from.");
        }

        RequireDagKind("used to compute an interventional distribution");

        if (observationalData.Columns != NumVariables)
        {
            throw new ArgumentException(
                $"Observational data columns ({observationalData.Columns}) must match graph variables ({NumVariables}).",
                nameof(observationalData));
        }

        int n = observationalData.Rows;
        int d = NumVariables;

        // Get topological order for forward propagation
        var topoOrder = TopologicalSort();

        // Compute observational mean of target for ACE calculation
        var data = Tensor<T>.FromMatrix(observationalData);
        T obsTargetMean = Engine.TensorMean(Engine.TensorSliceAxis(data, 1, targetVariable));

        // The diagonal holds no edges.
        var weights = Tensor<T>.FromMatrix(AdjacencyMatrix);
        var offDiagonal = Engine.TensorSubtract(Engine.TensorOnesLike(weights), Engine.TensorEye<T>(d));
        var activeWeights = Engine.TensorMultiply(weights, offDiagonal);

        // Pre-compute residuals (noise) for each variable using observational data:
        // ε_j = X_j - Σ_{i≠j} W[i,j] * X_i for every sample at once.
        var residuals = Engine.TensorSubtract(data, Engine.TensorMatMul(data, activeWeights)).ToMatrix();

        // Simulate the intervention for all samples together: start from the observational values,
        // force the intervention variable, then propagate forward in topological order.
        var simulated = observationalData.Clone();
        var forced = Engine.TensorFullLike(Engine.TensorSliceAxis(data, 1, interventionVariable), interventionValue)
            .ToVector();
        Engine.SetColumn(simulated, interventionVariable, forced);

        // Variables downstream of the intervention are recomputed from the structural equations;
        // upstream or unaffected variables keep their observational values.
        var affectedByIntervention = new HashSet<int>(GetDescendants(interventionVariable));
        affectedByIntervention.Add(interventionVariable);
        var activeWeightMatrix = activeWeights.ToMatrix();

        foreach (int j in topoOrder)
        {
            if (j == interventionVariable)
            {
                // Intervention variable: forced to intervention value
                Engine.SetColumn(simulated, j, forced);
                continue;
            }

            if (!affectedByIntervention.Contains(j))
            {
                // Not affected by intervention: keep observational value
                continue;
            }

            // Affected downstream variable: noise + Σ_i W[i,j] * simulated_i
            var parentsEffect = Engine.MatrixVectorMultiply(simulated, Engine.GetColumn(activeWeightMatrix, j));
            Engine.SetColumn(simulated, j, Engine.Add(Engine.GetColumn(residuals, j), parentsEffect));
        }

        var interventionalSamples = Engine.GetColumn(simulated, targetVariable).AsTensor().Cast<double>().ToArray();

        return new InterventionalDistribution<T>(
            interventionVariableIndex: interventionVariable,
            interventionVariableName: FeatureNames[interventionVariable],
            interventionValue: interventionValue,
            targetVariableIndex: targetVariable,
            targetVariableName: FeatureNames[targetVariable],
            samples: interventionalSamples,
            observationalMean: _numOps.ToDouble(obsTargetMean));
    }

    /// <summary>
    /// Computes the interventional distribution using named variables.
    /// </summary>
    /// <param name="interventionVariableName">Name of the intervention variable.</param>
    /// <param name="interventionValue">The value to set via do-operator.</param>
    /// <param name="targetVariableName">Name of the target variable.</param>
    /// <param name="observationalData">The original observational data.</param>
    /// <returns>An <see cref="InterventionalDistribution{T}"/> representing P(target | do(intervention = value)).</returns>
    public InterventionalDistribution<T> ComputeInterventionalDistribution(
        string interventionVariableName, T interventionValue,
        string targetVariableName, Matrix<T> observationalData)
    {
        return ComputeInterventionalDistribution(
            GetIndex(interventionVariableName), interventionValue,
            GetIndex(targetVariableName), observationalData);
    }

    /// <summary>
    /// Tests the main assumption of linear methods such as LiNGAM: that what each variable's parents leave unexplained is
    /// independent of what the other variables' parents leave unexplained.
    /// </summary>
    /// <param name="data">The samples, one column per variable of the graph, in the units the graph was found in.</param>
    /// <returns>
    /// The p-value of a kernel independence test (HSIC) for every pair of variables, and 0 on the diagonal. A small value
    /// speaks against independence: a hidden common cause, a wrong edge or an effect that is not linear.
    /// </returns>
    /// <exception cref="InvalidOperationException">
    /// The graph has edges without a direction, or it is a summary over time lags, so its weights are not the effects in one
    /// linear equation per variable.
    /// </exception>
    /// <exception cref="ArgumentException">
    /// The number of columns differs from the graph, there are fewer than 6 samples, or a value is not finite.
    /// </exception>
    /// <remarks>
    /// <para>
    /// The weights must be linear effects. Methods whose weights mean something else, such as strengths of nonlinear
    /// effects, don't fit this test. The time grows with the square of the number of samples.
    /// </para>
    /// </remarks>
    public Matrix<T> GetErrorIndependencePValues(Matrix<T> data)
    {
        Guard.NotNull(data);
        int n = data.Rows, d = NumVariables;
        if (IsLaggedSummary)
            throw new InvalidOperationException("The weights of a summary over time lags are not the effects within one time step.");
        if (data.Columns != d)
            throw new ArgumentException($"The graph has {d} variables, but the data have {data.Columns} columns.", nameof(data));
        if (n < HsicTest.MinimumSamples)
            throw new ArgumentException($"The test needs at least {HsicTest.MinimumSamples} samples, got {n}.", nameof(data));

        double[] values = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(data));
        if (values.Any(v => double.IsNaN(v) || double.IsInfinity(v)))
            throw new ArgumentException("Data must be finite.", nameof(data));
        double[] weights = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(AdjacencyMatrix));
        var kernels = new HsicTest.Kernel[d];
        for (int j = 0; j < d; j++)
        {
            var error = new double[n];
            for (int i = 0; i < n; i++) error[i] = values[(i * d) + j];
            for (int source = 0; source < d; source++)
            {
                if (source == j) continue;
                double weight = weights[(source * d) + j];
                if (weight == 0) continue;
                if (_sourceMarks[source, j] != EdgeEndpoint.Tail || _targetMarks[source, j] != EdgeEndpoint.Arrow)
                    throw new InvalidOperationException($"The edge between {FeatureNames[source]} and {FeatureNames[j]} has no direction.");
                for (int i = 0; i < n; i++) error[i] -= weight * values[(i * d) + source];
            }

            if (error.Any(v => double.IsNaN(v) || double.IsInfinity(v)))
                throw new InvalidOperationException($"Non-finite residuals for {FeatureNames[j]}. Check the edge weights and data scale.");
            kernels[j] = new HsicTest.Kernel(error);
        }

        var pValues = new double[d * d];
        for (int a = 0; a < d; a++)
            for (int b = a + 1; b < d; b++)
                pValues[(a * d) + b] = pValues[(b * d) + a] = HsicTest.PValue(kernels[a], kernels[b]);
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(pValues), new[] { d, d }).ToMatrix();
    }

    /// <summary>Whether the weights summarize a time-lagged graph instead of relating values of the same time.</summary>
    [JsonProperty("LaggedSummary")]
    internal bool IsLaggedSummary { get; set; }

    private bool IsZero(T value)
    {
        return _numOps.Equals(value, _numOps.Zero);
    }

    /// <summary>Whether [from, to] records the directed edge from -&gt; to (Tail at from, Arrow at to).</summary>
    private bool IsDirectedSlot(int from, int to)
        => from != to && _sourceMarks[from, to] == EdgeEndpoint.Tail && _targetMarks[from, to] == EdgeEndpoint.Arrow;

    private bool IsUndirectedSlot(int i, int j)
        => i != j && _sourceMarks[i, j] == EdgeEndpoint.Tail && _targetMarks[i, j] == EdgeEndpoint.Tail;

    /// <summary>Removes the edge recorded at [a, b] and at [b, a] (weights and marks).</summary>
    private void ClearSlots(int a, int b)
    {
        AdjacencyMatrix[a, b] = _numOps.Zero;
        AdjacencyMatrix[b, a] = _numOps.Zero;
        _sourceMarks[a, b] = EdgeEndpoint.None;
        _targetMarks[a, b] = EdgeEndpoint.None;
        _sourceMarks[b, a] = EdgeEndpoint.None;
        _targetMarks[b, a] = EdgeEndpoint.None;
    }

    /// <summary>Kahn's algorithm over the directed edges; null when they contain a cycle.</summary>
    private int[]? DirectedTopologicalOrder()
    {
        int d = NumVariables;
        var inDegree = new int[d];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                if (IsDirectedSlot(i, j)) inDegree[j]++;

        var queue = new Queue<int>();
        for (int i = 0; i < d; i++)
            if (inDegree[i] == 0) queue.Enqueue(i);

        var order = new List<int>();
        while (queue.Count > 0)
        {
            int node = queue.Dequeue();
            order.Add(node);
            for (int j = 0; j < d; j++)
            {
                if (!IsDirectedSlot(node, j)) continue;
                inDegree[j]--;
                if (inDegree[j] == 0) queue.Enqueue(j);
            }
        }

        return order.Count == d ? [.. order] : null;
    }

    private void RequireDagKind(string operation)
    {
        var kind = Kind;
        if (kind != CausalGraphKind.Dag)
        {
            throw new InvalidOperationException(
                $"A {kind} graph is not a DAG and cannot be {operation}; orient its edges and remove cycles first.");
        }
    }

    /// <summary>Row-major flags of the nonzero weights of the adjacency matrix.</summary>
    private bool[] NonZeroWeights()
    {
        int d = NumVariables;
        var flags = new bool[d * d];
        if (d == 0) return flags;
        foreach (int position in Engine.TensorNonzero(Tensor<T>.FromMatrix(AdjacencyMatrix).Reshape(new[] { d * d })).ToArray())
            flags[position] = true;
        return flags;
    }

    /// <summary>Every nonzero off-diagonal weight [i, j] as the directed edge i -&gt; j.</summary>
    private (EdgeEndpoint[,] Source, EdgeEndpoint[,] Target) DirectedMarksFromWeights()
    {
        int d = NumVariables;
        var weights = NonZeroWeights();
        var source = new EdgeEndpoint[d, d];
        var target = new EdgeEndpoint[d, d];
        for (int i = 0; i < d; i++)
        {
            for (int j = 0; j < d; j++)
            {
                if (i == j || !weights[i * d + j]) continue;
                source[i, j] = EdgeEndpoint.Tail;
                target[i, j] = EdgeEndpoint.Arrow;
            }
        }

        return (source, target);
    }

    /// <summary>Checks that the marks are well formed and match the weights.</summary>
    private void ValidateMarks(EdgeEndpoint[,] source, EdgeEndpoint[,] target)
    {
        int d = NumVariables;
        foreach (var (marks, name) in new[] { (source, "sourceMarks"), (target, "targetMarks") })
        {
            if (marks.GetLength(0) != d || marks.GetLength(1) != d)
            {
                throw new ArgumentException(
                    $"Edge marks must be [{d} x {d}] like the adjacency matrix, got [{marks.GetLength(0)} x {marks.GetLength(1)}].",
                    name);
            }
        }

        var weights = NonZeroWeights();
        for (int i = 0; i < d; i++)
        {
            for (int j = 0; j < d; j++)
            {
                EdgeEndpoint atI = source[i, j], atJ = target[i, j];
                if (!Enum.IsDefined(typeof(EdgeEndpoint), atI) || !Enum.IsDefined(typeof(EdgeEndpoint), atJ))
                    throw new ArgumentException($"The marks at [{i}, {j}] are not EdgeEndpoint values.", nameof(source));

                bool marked = atI != EdgeEndpoint.None;
                if (marked != (atJ != EdgeEndpoint.None))
                    throw new ArgumentException($"The edge at [{i}, {j}] has a mark at only one end.", nameof(source));

                if (i == j)
                {
                    if (marked) throw new ArgumentException($"Edge marks must be None on the diagonal (variable {i}).", nameof(source));
                    continue;
                }

                if (!marked)
                {
                    if (weights[i * d + j])
                        throw new ArgumentException($"The nonzero weight at [{i}, {j}] has no edge marks.", nameof(source));
                    continue;
                }

                if (atI == EdgeEndpoint.Arrow && atJ == EdgeEndpoint.Tail)
                {
                    throw new ArgumentException(
                        $"The marks at [{i}, {j}] are (Arrow, Tail); record the directed edge {j} -> {i} at [{j}, {i}].",
                        nameof(source));
                }

                if (atI == EdgeEndpoint.Tail && atJ == EdgeEndpoint.Arrow)
                {
                    if (!weights[i * d + j])
                        throw new ArgumentException($"The directed edge {i} -> {j} has a zero weight.", nameof(source));
                    continue;
                }

                // A non-directed edge is one edge recorded at both [i, j] and [j, i] as mirror images.
                if (source[j, i] != atJ || target[j, i] != atI)
                {
                    throw new ArgumentException(
                        $"The non-directed edge at [{i}, {j}] must be mirrored at [{j}, {i}].", nameof(source));
                }

                if (!weights[i * d + j] && !weights[j * d + i])
                    throw new ArgumentException($"The edge between {i} and {j} has zero weight in both directions.", nameof(source));
            }
        }
    }

    private void ValidateEdgeUpdate(int a, int b, T weight)
    {
        ValidateIndex(a);
        ValidateIndex(b);
        if (a == b) throw new ArgumentException("An edge needs two different variables.", nameof(b));
        if (IsZero(weight)) throw new ArgumentException("An edge weight must be nonzero.", nameof(weight));
    }

    private int GetIndex(string variableName)
    {
        int idx = Array.IndexOf(FeatureNames, variableName);
        if (idx < 0)
        {
            throw new ArgumentException($"Variable '{variableName}' not found in feature names.", nameof(variableName));
        }

        return idx;
    }

    private void ValidateIndex(int index)
    {
        if (index < 0 || index >= NumVariables)
        {
            throw new ArgumentOutOfRangeException(nameof(index),
                $"Variable index {index} is out of range [0, {NumVariables - 1}].");
        }
    }
}

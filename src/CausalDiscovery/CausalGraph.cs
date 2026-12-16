using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using Newtonsoft.Json;

namespace AiDotNet.CausalDiscovery;

/// <summary>
/// Represents a causal graph discovered from observational data: a DAG, a CPDAG (Markov equivalence
/// class) or a PAG (with latent confounders). This is both a standalone queryable model and an analysis result.
/// </summary>
/// <remarks>
/// <para>
/// A causal graph stores a weighted adjacency matrix and an endpoint mark for each end of every edge
/// (<see cref="EdgeEndpoint"/>). A directed edge i -&gt; j (Tail at i, Arrow at j) means "variable i directly
/// causes variable j", with its weight at [i, j]. An undirected edge i — j (Tail at both ends, weight at
/// [i, j] and [j, i]) means the data cannot orient it; Circle marks occur in PAGs and bidirected edges
/// (Arrow at both ends) in ADMGs.
/// <see cref="Kind"/> tells which kind of graph this is. Parent, child, ancestor and descendant queries
/// follow directed edges only; undirected neighbours are returned by <see cref="GetNeighbors(int)"/>.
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
    /// Endpoint marks: _marks[i, j] is the mark at the j end of the edge between i and j.
    /// </summary>
    [JsonProperty("Marks")]
    private readonly EdgeEndpoint[,] _marks;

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
    /// <param name="adjacencyMatrix">Weighted adjacency matrix [d x d]. Entry [i,j] = weight of edge i → j.</param>
    /// <param name="featureNames">Variable names. Must have length equal to the matrix dimension.</param>
    /// <param name="marks">
    /// Endpoint marks [d x d]: marks[i, j] is the mark at the j end of the edge between i and j. When null,
    /// marks are derived from the weights: a nonzero weight in one direction only is a directed edge, and
    /// nonzero weights in both directions are an undirected edge (Tail at both ends). Endpoint marks cannot
    /// express a directed 2-cycle; to state effects in both directions (feedback, or a latent common cause),
    /// pass Arrow at both ends, which makes the graph an <see cref="CausalGraphKind.Admg"/>. The causal
    /// discovery algorithms do this themselves: the time-series algorithms mark two-way weights as bidirected.
    /// </param>
    /// <exception cref="ArgumentException">
    /// Thrown when the matrix is not square, the names don't match the dimension, or the marks don't match
    /// the weights: the marks must be [d x d] with None on the diagonal, both ends of a pair must be None
    /// together, a pair has marks exactly when it has a nonzero weight in some direction, and a directed edge
    /// i -&gt; j has no weight at [j, i].
    /// </exception>
    [JsonConstructor]
    public CausalGraph(Matrix<T> adjacencyMatrix, string[] featureNames, EdgeEndpoint[,]? marks = null)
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
        _marks = marks is null ? MarksFromWeights() : ValidatedMarks(marks);
    }

    /// <summary>
    /// Gets the kind of graph, inferred from the endpoint marks in this order: <see cref="CausalGraphKind.Pag"/>
    /// when some edge has a Circle mark; otherwise <see cref="CausalGraphKind.Admg"/> when some edge is
    /// bidirected (Arrow at both ends), even if undirected edges are also present; otherwise
    /// <see cref="CausalGraphKind.Cpdag"/> when some edge is undirected (Tail at both ends); otherwise
    /// <see cref="CausalGraphKind.Dag"/>.
    /// </summary>
    /// <remarks>
    /// A graph of kind Dag has only directed edges; whether those contain a cycle is checked by
    /// <see cref="IsDAG"/>.
    /// </remarks>
    [JsonIgnore]
    public CausalGraphKind Kind
    {
        get
        {
            bool bidirected = false, undirected = false;
            for (int i = 0; i < NumVariables; i++)
            {
                for (int j = i + 1; j < NumVariables; j++)
                {
                    EdgeEndpoint atJ = _marks[i, j], atI = _marks[j, i];
                    if (atJ == EdgeEndpoint.Circle || atI == EdgeEndpoint.Circle) return CausalGraphKind.Pag;
                    if (atJ == EdgeEndpoint.Arrow && atI == EdgeEndpoint.Arrow) bidirected = true;
                    if (atJ == EdgeEndpoint.Tail && atI == EdgeEndpoint.Tail) undirected = true;
                }
            }

            if (bidirected) return CausalGraphKind.Admg;
            return undirected ? CausalGraphKind.Cpdag : CausalGraphKind.Dag;
        }
    }

    /// <summary>
    /// Gets the mark at the <paramref name="to"/> end of the edge between <paramref name="from"/> and
    /// <paramref name="to"/> (<see cref="EdgeEndpoint.None"/> when they are not adjacent).
    /// </summary>
    public EdgeEndpoint GetEndpoint(int from, int to)
    {
        ValidateIndex(from);
        ValidateIndex(to);
        return _marks[from, to];
    }

    /// <summary>
    /// Returns whether <paramref name="i"/> and <paramref name="j"/> are joined by an undirected edge
    /// (Tail at both ends), i.e. the data do not determine its direction.
    /// </summary>
    public bool IsUndirected(int i, int j)
    {
        ValidateIndex(i);
        ValidateIndex(j);
        return _marks[i, j] == EdgeEndpoint.Tail && _marks[j, i] == EdgeEndpoint.Tail;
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
            if (j != variableIndex && _marks[variableIndex, j] == EdgeEndpoint.Tail && _marks[j, variableIndex] == EdgeEndpoint.Tail)
                neighbors.Add(j);
        return [.. neighbors];
    }

    /// <summary>
    /// Sets the edge between <paramref name="from"/> and <paramref name="to"/> to the directed edge
    /// from -&gt; to with weight <paramref name="weight"/>, replacing any edge between them.
    /// </summary>
    /// <exception cref="ArgumentException">When from equals to or the weight is zero.</exception>
    public void SetDirectedEdge(int from, int to, T weight)
    {
        ValidateEdgeUpdate(from, to, weight);
        AdjacencyMatrix[from, to] = weight;
        AdjacencyMatrix[to, from] = _numOps.Zero;
        _marks[from, to] = EdgeEndpoint.Arrow;
        _marks[to, from] = EdgeEndpoint.Tail;
    }

    /// <summary>
    /// Sets the edge between <paramref name="i"/> and <paramref name="j"/> to an undirected edge with weight
    /// <paramref name="weight"/> in both directions, replacing any edge between them.
    /// </summary>
    /// <exception cref="ArgumentException">When i equals j or the weight is zero.</exception>
    public void SetUndirectedEdge(int i, int j, T weight)
    {
        ValidateEdgeUpdate(i, j, weight);
        AdjacencyMatrix[i, j] = weight;
        AdjacencyMatrix[j, i] = weight;
        _marks[i, j] = EdgeEndpoint.Tail;
        _marks[j, i] = EdgeEndpoint.Tail;
    }

    /// <summary>
    /// Gets the indices of parent variables (direct causes) of the specified variable: the sources of
    /// directed edges p -&gt; variable. Undirected and PAG edges are not included.
    /// </summary>
    /// <param name="variableIndex">The index of the variable to query.</param>
    /// <returns>Array of parent variable indices.</returns>
    public int[] GetParents(int variableIndex)
    {
        ValidateIndex(variableIndex);
        var parents = new List<int>();
        for (int p = 0; p < NumVariables; p++)
            if (IsDirected(p, variableIndex)) parents.Add(p);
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
    /// directed edges variable -&gt; c. Undirected and PAG edges are not included.
    /// </summary>
    /// <param name="variableIndex">The index of the variable to query.</param>
    /// <returns>Array of child variable indices.</returns>
    public int[] GetChildren(int variableIndex)
    {
        ValidateIndex(variableIndex);
        var children = new List<int>();
        for (int c = 0; c < NumVariables; c++)
            if (IsDirected(variableIndex, c)) children.Add(c);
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
    /// Returns whether the weight from one variable to another is nonzero: a directed edge from -&gt; to, or
    /// an undirected or PAG edge (which carry a weight in the directions they may point).
    /// </summary>
    public bool HasEdge(int fromIndex, int toIndex)
    {
        ValidateIndex(fromIndex);
        ValidateIndex(toIndex);
        return !IsZero(AdjacencyMatrix[fromIndex, toIndex]);
    }

    /// <summary>
    /// Returns whether the graph is a valid DAG: every edge is directed (<see cref="Kind"/> is
    /// <see cref="CausalGraphKind.Dag"/>) and there is no directed cycle.
    /// </summary>
    /// <remarks>
    /// <para>Uses Kahn's algorithm (topological sort) to check for cycles.</para>
    /// </remarks>
    public bool IsDAG() => Kind == CausalGraphKind.Dag && DirectedTopologicalOrder() is not null;

    /// <summary>
    /// Returns a topological ordering of the variables (causes before effects).
    /// </summary>
    /// <returns>Array of variable indices in topological order.</returns>
    /// <exception cref="InvalidOperationException">
    /// Thrown if the graph is not a DAG: it has undirected or PAG edges, or a directed cycle.
    /// </exception>
    public int[] TopologicalSort()
    {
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
    /// If the graph has undirected or PAG edges (<see cref="Kind"/> is not <see cref="CausalGraphKind.Dag"/>):
    /// the effect of an intervention is not determined by an equivalence class. Orient the edges first, for
    /// example with <see cref="SetDirectedEdge(int, int, T)"/>. A directed graph with a cycle uses a regression
    /// fallback.
    /// </exception>
    public InterventionalDistribution<T> ComputeInterventionalDistribution(
        int interventionVariable, T interventionValue,
        int targetVariable, Matrix<T> observationalData)
    {
        ValidateIndex(interventionVariable);
        ValidateIndex(targetVariable);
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
        var topoOrder = DirectedTopologicalOrder();
        if (topoOrder is null)
        {
            // Graph has cycles — fall back to simple linear regression estimate
            return ComputeInterventionalFallback(
                interventionVariable, interventionValue, targetVariable, observationalData);
        }

        // Compute observational mean of target for ACE calculation
        var data = Tensor<T>.FromMatrix(observationalData);
        T obsTargetMean = Engine.TensorMean(Engine.TensorSliceAxis(data, 1, targetVariable));

        // Edge weights whose magnitude exceeds 1e-10; the diagonal is excluded when computing noise.
        var weights = Tensor<T>.FromMatrix(AdjacencyMatrix);
        var significant = Engine.TensorGreaterThan(Engine.TensorAbs(weights), _numOps.FromDouble(1e-10));
        var activeWeights = Engine.TensorWhere(significant, weights, Engine.TensorZerosLike(weights));
        var offDiagonal = Engine.TensorSubtract(Engine.TensorOnesLike(weights), Engine.TensorEye<T>(d));
        var noiseWeights = Engine.TensorMultiply(activeWeights, offDiagonal);

        // Pre-compute residuals (noise) for each variable using observational data:
        // ε_j = X_j - Σ_{i≠j} W[i,j] * X_i for every sample at once.
        var residuals = Engine.TensorSubtract(data, Engine.TensorMatMul(data, noiseWeights)).ToMatrix();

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
    /// Fallback for computing interventional distribution when the graph is not a DAG.
    /// Uses simple linear regression of target on intervention variable.
    /// </summary>
    private InterventionalDistribution<T> ComputeInterventionalFallback(
        int interventionVariable, T interventionValue,
        int targetVariable, Matrix<T> observationalData)
    {
        var data = Tensor<T>.FromMatrix(observationalData);
        var x = Engine.TensorSliceAxis(data, 1, interventionVariable);
        var y = Engine.TensorSliceAxis(data, 1, targetVariable);

        // Simple OLS: target = a + b * intervention + noise, with the slope from the centered
        // moments sum(dx dy) / (sum(dx^2) + 1e-10). Centering first avoids the cancellation of
        // sum(x^2) - n mean(x)^2 when the intervention variable has a large mean.
        T mx = Engine.TensorMean(x), my = Engine.TensorMean(y);
        var dx = Engine.TensorSubtractScalar(x, mx);
        var dy = Engine.TensorSubtractScalar(y, my);
        T b = _numOps.Divide(
            Engine.TensorSum(Engine.TensorMultiply(dx, dy)),
            _numOps.Add(Engine.TensorSum(Engine.TensorSquare(dx)), _numOps.FromDouble(1e-10)));
        T a = _numOps.Subtract(my, _numOps.Multiply(b, mx));

        // Generate interventional samples using the regression residuals:
        // sample = a + b * value + (y - (a + b * x))
        var yPred = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(x, b), a);
        var noise = Engine.TensorSubtract(y, yPred);
        T intervened = _numOps.Add(a, _numOps.Multiply(b, interventionValue));
        var samples = Engine.TensorAddScalar(noise, intervened).Cast<double>().ToArray();

        return new InterventionalDistribution<T>(
            interventionVariableIndex: interventionVariable,
            interventionVariableName: FeatureNames[interventionVariable],
            interventionValue: interventionValue,
            targetVariableIndex: targetVariable,
            targetVariableName: FeatureNames[targetVariable],
            samples: samples,
            observationalMean: _numOps.ToDouble(my));
    }

    private bool IsZero(T value)
    {
        return _numOps.Equals(value, _numOps.Zero);
    }

    /// <summary>Whether there is a directed edge from -&gt; to (Tail at from, Arrow at to).</summary>
    private bool IsDirected(int from, int to)
        => from != to && _marks[from, to] == EdgeEndpoint.Arrow && _marks[to, from] == EdgeEndpoint.Tail;

    /// <summary>Kahn's algorithm over the directed edges; null when they contain a cycle.</summary>
    private int[]? DirectedTopologicalOrder()
    {
        int d = NumVariables;
        var inDegree = new int[d];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                if (IsDirected(i, j)) inDegree[j]++;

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
                if (!IsDirected(node, j)) continue;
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
                $"A {kind} graph has undirected or partially oriented edges and cannot be {operation}; " +
                "orient its edges first.");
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

    /// <summary>
    /// Marks implied by the weights alone: one-way nonzero weight = directed edge, two-way = undirected edge.
    /// </summary>
    private EdgeEndpoint[,] MarksFromWeights()
    {
        int d = NumVariables;
        var weights = NonZeroWeights();
        var marks = new EdgeEndpoint[d, d];
        for (int i = 0; i < d; i++)
        {
            for (int j = i + 1; j < d; j++)
            {
                bool forward = weights[i * d + j], backward = weights[j * d + i];
                if (forward && backward)
                {
                    marks[i, j] = EdgeEndpoint.Tail;
                    marks[j, i] = EdgeEndpoint.Tail;
                }
                else if (forward)
                {
                    marks[i, j] = EdgeEndpoint.Arrow;
                    marks[j, i] = EdgeEndpoint.Tail;
                }
                else if (backward)
                {
                    marks[j, i] = EdgeEndpoint.Arrow;
                    marks[i, j] = EdgeEndpoint.Tail;
                }
            }
        }

        return marks;
    }

    /// <summary>A copy of <paramref name="marks"/> after checking that it matches the weights.</summary>
    private EdgeEndpoint[,] ValidatedMarks(EdgeEndpoint[,] marks)
    {
        int d = NumVariables;
        if (marks.GetLength(0) != d || marks.GetLength(1) != d)
        {
            throw new ArgumentException(
                $"Edge marks must be [{d} x {d}] like the adjacency matrix, got [{marks.GetLength(0)} x {marks.GetLength(1)}].",
                nameof(marks));
        }

        var weights = NonZeroWeights();
        for (int i = 0; i < d; i++)
        {
            if (marks[i, i] != EdgeEndpoint.None)
                throw new ArgumentException($"Edge marks must be None on the diagonal (variable {i}).", nameof(marks));

            for (int j = i + 1; j < d; j++)
            {
                EdgeEndpoint atJ = marks[i, j], atI = marks[j, i];
                if (!Enum.IsDefined(typeof(EdgeEndpoint), atJ) || !Enum.IsDefined(typeof(EdgeEndpoint), atI))
                    throw new ArgumentException($"Edge marks between {i} and {j} are not EdgeEndpoint values.", nameof(marks));

                bool marked = atJ != EdgeEndpoint.None;
                if (marked != (atI != EdgeEndpoint.None))
                    throw new ArgumentException($"The edge between {i} and {j} has a mark at only one end.", nameof(marks));

                bool weighted = weights[i * d + j] || weights[j * d + i];
                if (marked != weighted)
                {
                    throw new ArgumentException(marked
                        ? $"Edge marks give an edge between {i} and {j}, but both weights are zero."
                        : $"Variables {i} and {j} have a nonzero weight but no edge marks.", nameof(marks));
                }

                if ((atJ == EdgeEndpoint.Arrow && atI == EdgeEndpoint.Tail && weights[j * d + i]) ||
                    (atI == EdgeEndpoint.Arrow && atJ == EdgeEndpoint.Tail && weights[i * d + j]))
                {
                    throw new ArgumentException(
                        $"The directed edge between {i} and {j} has a weight against its direction.", nameof(marks));
                }
            }
        }

        return (EdgeEndpoint[,])marks.Clone();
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

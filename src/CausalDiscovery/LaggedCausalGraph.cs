using AiDotNet.Enums;
using AiDotNet.Helpers;
using Newtonsoft.Json;

namespace AiDotNet.CausalDiscovery;

/// <summary>
/// The lag-resolved result of a time-series causal discovery algorithm: for every source variable i, target
/// variable j and lag τ = 0..<see cref="MaxLag"/>, the link X_i(t - τ) → X_j(t) with its endpoint marks,
/// weight and (when the algorithm tests links one by one) p-value.
/// </summary>
/// <remarks>
/// <para>
/// This is the time-series graph of tigramite (graph[i, j, τ]). A lagged link (τ ≥ 1) goes forward in time,
/// so it is directed (Tail at the source, Arrow at the target) unless the algorithm marks it otherwise, for
/// example Arrow at both ends for a latent common cause of X_i(t - τ) and X_j(t). Lagged links of a variable
/// on itself (autodependence, i = j) are kept. A contemporaneous link (τ = 0) is recorded like an edge of
/// <see cref="CausalGraph{T}"/>: a directed X_i(t) → X_j(t) at [i, j, 0] only, and a non-directed edge
/// (undirected, bidirected or with Circle marks) mirrored at [i, j, 0] and [j, i, 0].
/// </para>
/// <para>
/// <see cref="ToSummaryGraph"/> collapses the lags into the summary graph that
/// <c>DiscoverStructure</c> returns.
/// </para>
/// <para>
/// <b>For Beginners:</b> the summary graph says "X causes Y"; this graph also says when: "X two steps ago
/// causes Y now". Feedback, where X drives Y and Y drives X at later times, shows up here as two separate
/// lagged links, and in the summary graph as a directed 2-cycle.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class LaggedCausalGraph<T>
{
    private const double NoPValue = -1.0;

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>Link weights, [source, target, lag]; zero where there is no link.</summary>
    [JsonProperty("Weights")]
    private readonly double[,,] _weights;

    /// <summary>Link p-values, [source, target, lag]; negative where the algorithm reported none.</summary>
    [JsonProperty("PValues")]
    private readonly double[,,] _pValues;

    /// <summary>Mark at the source end of each link, [source, target, lag].</summary>
    [JsonProperty("SourceMarks")]
    private readonly EdgeEndpoint[,,] _sourceMarks;

    /// <summary>Mark at the target end of each link, [source, target, lag].</summary>
    [JsonProperty("TargetMarks")]
    private readonly EdgeEndpoint[,,] _targetMarks;

    /// <summary>
    /// Creates an empty lagged graph; time-series algorithms fill it through <see cref="SetLink"/>.
    /// </summary>
    internal LaggedCausalGraph(int numVariables, int maxLag, string[]? featureNames = null)
    {
        if (numVariables < 0) throw new ArgumentOutOfRangeException(nameof(numVariables), "numVariables must be non-negative.");
        if (maxLag < 0) throw new ArgumentOutOfRangeException(nameof(maxLag), "maxLag must be non-negative.");
        NumVariables = numVariables;
        MaxLag = maxLag;
        FeatureNames = CheckedNames(featureNames, numVariables);
        _weights = new double[numVariables, numVariables, maxLag + 1];
        _pValues = new double[numVariables, numVariables, maxLag + 1];
        _sourceMarks = new EdgeEndpoint[numVariables, numVariables, maxLag + 1];
        _targetMarks = new EdgeEndpoint[numVariables, numVariables, maxLag + 1];
        for (int i = 0; i < numVariables; i++)
            for (int j = 0; j < numVariables; j++)
                for (int lag = 0; lag <= maxLag; lag++)
                    _pValues[i, j, lag] = NoPValue;
    }

    [JsonConstructor]
    private LaggedCausalGraph(int numVariables, int maxLag, string[] featureNames, double[,,] weights,
        double[,,] pValues, EdgeEndpoint[,,] sourceMarks, EdgeEndpoint[,,] targetMarks)
    {
        if (numVariables < 0) throw new ArgumentOutOfRangeException(nameof(numVariables), "numVariables must be non-negative.");
        if (maxLag < 0) throw new ArgumentOutOfRangeException(nameof(maxLag), "maxLag must be non-negative.");
        NumVariables = numVariables;
        MaxLag = maxLag;
        FeatureNames = CheckedNames(featureNames, numVariables);
        foreach (var length in new[] { Lengths(weights), Lengths(pValues), Lengths(sourceMarks), Lengths(targetMarks) })
        {
            if (length.Item1 != numVariables || length.Item2 != numVariables || length.Item3 != maxLag + 1)
                throw new JsonSerializationException("Lagged graph arrays do not match NumVariables and MaxLag.");
        }

        _weights = weights;
        _pValues = pValues;
        _sourceMarks = sourceMarks;
        _targetMarks = targetMarks;
    }

    /// <summary>Gets the number of variables.</summary>
    public int NumVariables { get; }

    /// <summary>Gets the largest lag τ of the graph (lags run 0..MaxLag).</summary>
    public int MaxLag { get; }

    /// <summary>Gets the variable names.</summary>
    public string[] FeatureNames { get; private set; }

    /// <summary>
    /// Gets the weight of the link X_source(t - lag) → X_target(t): the algorithm's strength or coefficient
    /// for that link, or zero when there is no link.
    /// </summary>
    public T GetWeight(int source, int target, int lag)
    {
        ValidateLink(source, target, lag);
        return NumOps.FromDouble(_weights[source, target, lag]);
    }

    /// <summary>
    /// Gets the p-value of the test that kept the link X_source(t - lag) → X_target(t), or null when there is
    /// no link or the algorithm does not test links one by one.
    /// </summary>
    public double? GetPValue(int source, int target, int lag)
    {
        ValidateLink(source, target, lag);
        double p = _pValues[source, target, lag];
        return p < 0 ? null : p;
    }

    /// <summary>
    /// Gets the endpoint marks of the link X_source(t - lag) → X_target(t): (Tail, Arrow) for a directed link,
    /// the two ends of a non-directed one, or (None, None) when there is no link.
    /// </summary>
    public (EdgeEndpoint AtSource, EdgeEndpoint AtTarget) GetEndpoints(int source, int target, int lag)
    {
        ValidateLink(source, target, lag);
        return (_sourceMarks[source, target, lag], _targetMarks[source, target, lag]);
    }

    /// <summary>Returns whether there is a link X_source(t - lag) → X_target(t).</summary>
    public bool HasLink(int source, int target, int lag)
    {
        ValidateLink(source, target, lag);
        return _sourceMarks[source, target, lag] != EdgeEndpoint.None;
    }

    /// <summary>
    /// Gets every link, ordered by source, target and lag (a mirrored contemporaneous non-directed edge
    /// appears once per direction).
    /// </summary>
    public List<(int Source, int Target, int Lag, T Weight, double? PValue)> GetLinks()
    {
        var positions = new List<(int Source, int Target, int Lag)>();
        var weights = new List<double>();
        for (int i = 0; i < NumVariables; i++)
        {
            for (int j = 0; j < NumVariables; j++)
            {
                for (int lag = 0; lag <= MaxLag; lag++)
                {
                    if (_sourceMarks[i, j, lag] == EdgeEndpoint.None) continue;
                    positions.Add((i, j, lag));
                    weights.Add(_weights[i, j, lag]);
                }
            }
        }

        var converted = ConversionsHelper.FromDoubles<T>(weights.ToArray());
        var links = new List<(int Source, int Target, int Lag, T Weight, double? PValue)>(positions.Count);
        for (int k = 0; k < positions.Count; k++)
        {
            var (i, j, lag) = positions[k];
            double p = _pValues[i, j, lag];
            links.Add((i, j, lag, converted[k], p < 0 ? null : p));
        }

        return links;
    }

    /// <summary>
    /// Collapses the lags into a summary graph over the variables.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For each pair of distinct variables i and j: when some link between them (at any lag, in either
    /// direction) is non-directed, the summary has one non-directed edge with the marks of the strongest such
    /// link (oriented from i to j) and, in both directions, the largest |weight| among the pair's links. Otherwise
    /// each direction with directed links becomes a directed edge whose weight is the weight of its strongest
    /// link (ties go to the smaller lag), so feedback across lags (X_i(t-1) → X_j(t) and X_j(t-1) → X_i(t))
    /// becomes the directed 2-cycle i → j → i. Autodependence (i = j) is not part of the summary graph.
    /// </para>
    /// </remarks>
    public CausalGraph<T> ToSummaryGraph()
    {
        var (weights, source, target) = SummaryParts();
        return new CausalGraph<T>(weights, (string[])FeatureNames.Clone(), source, target) { IsLaggedSummary = true };
    }

    /// <summary>
    /// Records the link X_source(t - lag) → X_target(t) with weight <paramref name="weight"/>, replacing any link
    /// already at that position. A contemporaneous non-directed edge is mirrored at [target, source, 0]. A
    /// zero weight removes the link.
    /// </summary>
    internal void SetLink(int source, int target, int lag, double weight, double? pValue = null,
        EdgeEndpoint atSource = EdgeEndpoint.Tail, EdgeEndpoint atTarget = EdgeEndpoint.Arrow)
    {
        ValidateLink(source, target, lag);
        if (double.IsNaN(weight) || double.IsInfinity(weight))
            throw new ArgumentException("Link weights must be finite.", nameof(weight));
        if (pValue is double p && (double.IsNaN(p) || p < 0 || p > 1))
            throw new ArgumentOutOfRangeException(nameof(pValue), "p-values must lie in [0, 1].");
        if (atSource == EdgeEndpoint.None || atTarget == EdgeEndpoint.None)
            throw new ArgumentException("A link needs a mark at both ends.", nameof(atSource));
        if (lag == 0 && source == target)
            throw new ArgumentException("A variable cannot have a contemporaneous link to itself.", nameof(target));
        if (atSource == EdgeEndpoint.Arrow && atTarget == EdgeEndpoint.Tail)
        {
            throw new ArgumentException(lag == 0
                ? "Record a contemporaneous directed edge from its cause."
                : "A lagged link cannot point back in time.", nameof(atSource));
        }

        bool directed = atSource == EdgeEndpoint.Tail && atTarget == EdgeEndpoint.Arrow;
        bool mirrored = lag == 0 && !directed;
        if (weight == 0)
        {
            Clear(source, target, lag);
            if (mirrored) Clear(target, source, 0);
            return;
        }

        // Replacing a mirrored contemporaneous edge with a directed one removes its mirror image.
        if (lag == 0 && directed && _sourceMarks[source, target, 0] != EdgeEndpoint.None && !IsDirected(source, target, 0))
            Clear(target, source, 0);

        Store(source, target, lag, weight, pValue, atSource, atTarget);
        if (mirrored)
        {
            Store(target, source, 0, weight, pValue, atTarget, atSource);
        }
        else if (lag == 0 && _sourceMarks[target, source, 0] != EdgeEndpoint.None && !IsDirected(target, source, 0))
        {
            Clear(target, source, 0);
        }
    }

    /// <summary>Sets the variable names once the caller knows them.</summary>
    internal void SetFeatureNames(string[] featureNames)
        => FeatureNames = CheckedNames(featureNames, NumVariables);

    /// <summary>The summary graph's weights and per-entry marks (see <see cref="ToSummaryGraph"/>).</summary>
    internal (Matrix<T> Weights, EdgeEndpoint[,] Source, EdgeEndpoint[,] Target) SummaryParts()
    {
        int d = NumVariables;
        var weights = new double[d * d];
        var source = new EdgeEndpoint[d, d];
        var target = new EdgeEndpoint[d, d];
        for (int i = 0; i < d; i++)
        {
            for (int j = i + 1; j < d; j++)
            {
                // Strongest non-directed link of the pair, oriented from i to j, and the pair's largest |weight|.
                double pairMax = 0, bestNonDirected = -1;
                EdgeEndpoint atI = EdgeEndpoint.None, atJ = EdgeEndpoint.None;
                foreach (var (from, to) in new[] { (i, j), (j, i) })
                {
                    for (int lag = 0; lag <= MaxLag; lag++)
                    {
                        if (_sourceMarks[from, to, lag] == EdgeEndpoint.None) continue;
                        double magnitude = Math.Abs(_weights[from, to, lag]);
                        pairMax = Math.Max(pairMax, magnitude);
                        if (IsDirected(from, to, lag) || magnitude <= bestNonDirected) continue;
                        bestNonDirected = magnitude;
                        (atI, atJ) = from == i
                            ? (_sourceMarks[from, to, lag], _targetMarks[from, to, lag])
                            : (_targetMarks[from, to, lag], _sourceMarks[from, to, lag]);
                    }
                }

                if (atI != EdgeEndpoint.None)
                {
                    weights[i * d + j] = pairMax;
                    weights[j * d + i] = pairMax;
                    source[i, j] = atI; target[i, j] = atJ;
                    source[j, i] = atJ; target[j, i] = atI;
                    continue;
                }

                foreach (var (from, to) in new[] { (i, j), (j, i) })
                {
                    double strongest = 0;
                    for (int lag = 0; lag <= MaxLag; lag++)
                    {
                        if (!IsDirected(from, to, lag) || Math.Abs(_weights[from, to, lag]) <= Math.Abs(strongest)) continue;
                        strongest = _weights[from, to, lag];
                    }

                    if (strongest == 0) continue;
                    weights[from * d + to] = strongest;
                    source[from, to] = EdgeEndpoint.Tail;
                    target[from, to] = EdgeEndpoint.Arrow;
                }
            }
        }

        var matrix = new Tensor<T>(ConversionsHelper.FromDoubles<T>(weights), new[] { d, d }).ToMatrix();
        return (matrix, source, target);
    }

    private bool IsDirected(int source, int target, int lag)
        => _sourceMarks[source, target, lag] == EdgeEndpoint.Tail && _targetMarks[source, target, lag] == EdgeEndpoint.Arrow;

    private void Store(int source, int target, int lag, double weight, double? pValue, EdgeEndpoint atSource,
        EdgeEndpoint atTarget)
    {
        _weights[source, target, lag] = weight;
        _pValues[source, target, lag] = pValue ?? NoPValue;
        _sourceMarks[source, target, lag] = atSource;
        _targetMarks[source, target, lag] = atTarget;
    }

    private void Clear(int source, int target, int lag)
    {
        _weights[source, target, lag] = 0;
        _pValues[source, target, lag] = NoPValue;
        _sourceMarks[source, target, lag] = EdgeEndpoint.None;
        _targetMarks[source, target, lag] = EdgeEndpoint.None;
    }

    private void ValidateLink(int source, int target, int lag)
    {
        if (source < 0 || source >= NumVariables)
            throw new ArgumentOutOfRangeException(nameof(source), $"Variable index must be in [0, {NumVariables - 1}].");
        if (target < 0 || target >= NumVariables)
            throw new ArgumentOutOfRangeException(nameof(target), $"Variable index must be in [0, {NumVariables - 1}].");
        if (lag < 0 || lag > MaxLag)
            throw new ArgumentOutOfRangeException(nameof(lag), $"Lag must be in [0, {MaxLag}].");
    }

    private static string[] CheckedNames(string[]? featureNames, int numVariables)
    {
        if (featureNames is null)
            return Enumerable.Range(0, numVariables).Select(i => $"X{i}").ToArray();
        if (featureNames.Length != numVariables)
        {
            throw new ArgumentException(
                $"Feature names length ({featureNames.Length}) must match the number of variables ({numVariables}).",
                nameof(featureNames));
        }

        return (string[])featureNames.Clone();
    }

    private static (int, int, int) Lengths(Array? array)
        => array is null || array.Rank != 3 ? (-1, -1, -1) : (array.GetLength(0), array.GetLength(1), array.GetLength(2));
}

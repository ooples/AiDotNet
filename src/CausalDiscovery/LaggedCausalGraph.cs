using AiDotNet.Enums;
using AiDotNet.Helpers;
using Newtonsoft.Json;

namespace AiDotNet.CausalDiscovery;

/// <summary>
/// A causal graph over time: links from a variable at an earlier or the same time to a variable now, each with its
/// endpoint marks, its strength and, where the method tests links one by one, its p-value.
/// </summary>
/// <remarks>
/// <para>
/// In a stationary process the same links repeat at every time, so a link is described by its source variable,
/// its target variable and the lag between them: X_source(t - lag) to X_target(t). This is the time series graph
/// of Runge et al. (arXiv:1702.07007) and Runge (arXiv:2003.03685).
/// </para>
/// <list type="bullet">
/// <item>Lag 1 and above: the source comes first in time, so the target end is never a tail. A variable can have
/// a link to its own past.</item>
/// <item>Lag 0: a directed link is stored from its cause only. Any other link joins the two variables without a
/// direction and can be read from both sides, with the marks exchanged.</item>
/// </list>
/// <para>
/// <b>For Beginners:</b> an ordinary causal graph says "rain causes wet streets". This one also says after how
/// long: "X two days ago causes Y today". Use <see cref="GetLinks"/> to list everything that was found, or
/// <see cref="ToSummaryGraph"/> for the picture without times.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[JsonObject(MemberSerialization.OptIn)]
public class LaggedCausalGraph<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    // Only existing links have an entry. A lag-0 link without a direction has one entry, from the smaller index.
    private readonly SortedDictionary<(int Source, int Target, int Lag), Link> _links = new();

    /// <summary>Creates a graph without links.</summary>
    internal LaggedCausalGraph(int numVariables, int maxLag, string[]? featureNames = null)
    {
        if (numVariables < 0) throw new ArgumentOutOfRangeException(nameof(numVariables), "The number of variables must not be negative.");
        if (maxLag < 0) throw new ArgumentOutOfRangeException(nameof(maxLag), "The largest lag must not be negative.");

        NumVariables = numVariables;
        MaxLag = maxLag;
        FeatureNames = NamesOrDefault(featureNames, numVariables);
    }

    [JsonConstructor]
    private LaggedCausalGraph(int numVariables, int maxLag, string[]? featureNames, int[]? sources, int[]? targets,
        int[]? lags, double[]? weights, double?[]? pValues, EdgeEndpoint[]? sourceMarks, EdgeEndpoint[]? targetMarks)
        : this(numVariables, maxLag, featureNames)
    {
        if (sources is null || targets is null || lags is null || weights is null || pValues is null
            || sourceMarks is null || targetMarks is null)
        {
            throw new JsonSerializationException("The saved lagged graph has no complete list of links.");
        }

        int count = sources.Length;
        if (targets.Length != count || lags.Length != count || weights.Length != count || pValues.Length != count
            || sourceMarks.Length != count || targetMarks.Length != count)
        {
            throw new JsonSerializationException("The lists of the saved lagged graph have different lengths.");
        }

        for (int k = 0; k < count; k++)
            SetLink(sources[k], targets[k], lags[k], weights[k], pValues[k], sourceMarks[k], targetMarks[k]);
    }

    /// <summary>Gets the number of variables.</summary>
    [JsonProperty]
    public int NumVariables { get; }

    /// <summary>Gets the largest lag a link can have.</summary>
    [JsonProperty]
    public int MaxLag { get; }

    /// <summary>Gets the variable names.</summary>
    [JsonProperty]
    public string[] FeatureNames { get; private set; }

    [JsonProperty] private int[] Sources => _links.Keys.Select(key => key.Source).ToArray();

    [JsonProperty] private int[] Targets => _links.Keys.Select(key => key.Target).ToArray();

    [JsonProperty] private int[] Lags => _links.Keys.Select(key => key.Lag).ToArray();

    [JsonProperty] private double[] Weights => _links.Values.Select(link => link.Weight).ToArray();

    [JsonProperty] private double?[] PValues => _links.Values.Select(link => link.PValue).ToArray();

    [JsonProperty] private EdgeEndpoint[] SourceMarks => _links.Values.Select(link => link.AtSource).ToArray();

    [JsonProperty] private EdgeEndpoint[] TargetMarks => _links.Values.Select(link => link.AtTarget).ToArray();

    /// <summary>
    /// Gets the strength of the link from X_source(t - lag) to X_target(t), or zero when there is none. What it
    /// measures (a coefficient, a partial correlation, ...) depends on the method.
    /// </summary>
    public T GetWeight(int source, int target, int lag)
        => Find(source, target, lag) is { } link ? NumOps.FromDouble(link.Weight) : NumOps.Zero;

    /// <summary>
    /// Gets the p-value of the link from X_source(t - lag) to X_target(t), or null when there is no link or the
    /// method gave no p-value.
    /// </summary>
    public double? GetPValue(int source, int target, int lag) => Find(source, target, lag)?.PValue;

    /// <summary>
    /// Gets the marks at both ends of the link from X_source(t - lag) to X_target(t): (Tail, Arrow) when it is
    /// directed, and (None, None) when there is no link.
    /// </summary>
    public (EdgeEndpoint AtSource, EdgeEndpoint AtTarget) GetEndpoints(int source, int target, int lag)
        => Find(source, target, lag) is { } link
            ? (link.AtSource, link.AtTarget)
            : (EdgeEndpoint.None, EdgeEndpoint.None);

    /// <summary>Returns whether there is a link from X_source(t - lag) to X_target(t).</summary>
    public bool HasLink(int source, int target, int lag) => Find(source, target, lag) is not null;

    /// <summary>
    /// Gets all links, ordered by source, target and lag. A lag-0 link without a direction is listed from both sides.
    /// </summary>
    public List<(int Source, int Target, int Lag, T Weight, double? PValue)> GetLinks()
    {
        var entries = new List<(int Source, int Target, int Lag, Link Link)>();
        foreach (var entry in _links)
        {
            var (source, target, lag) = entry.Key;
            entries.Add((source, target, lag, entry.Value));
            if (lag == 0 && !entry.Value.IsDirected) entries.Add((target, source, 0, entry.Value.Reversed()));
        }

        entries.Sort((a, b) => (a.Source, a.Target, a.Lag).CompareTo((b.Source, b.Target, b.Lag)));
        T[] weights = ConversionsHelper.FromDoubles<T>(entries.Select(entry => entry.Link.Weight).ToArray());
        return entries.Zip(weights,
            (entry, weight) => (entry.Source, entry.Target, entry.Lag, weight, entry.Link.PValue)).ToList();
    }

    /// <summary>Leaves out the times: a graph over the variables with an edge wherever some lag has a link.</summary>
    /// <remarks>
    /// <para>For each pair of different variables:</para>
    /// <list type="bullet">
    /// <item>All links directed: a directed edge for each direction that has a link. Links in both directions
    /// (feedback over time) give a 2-cycle. The weight is that of the strongest link in the direction.</item>
    /// <item>Some link not directed (a circle, a conflict, a latent common cause or an undirected link): one edge
    /// with that link's marks and the weight of the pair's strongest link, since a directed edge would claim more
    /// than was found. When several such links disagree on the mark at one end, that end becomes a
    /// <see cref="EdgeEndpoint.Conflict"/> if one of them has a conflict there, and a
    /// <see cref="EdgeEndpoint.Circle"/> (undecided) otherwise. This graph still holds the pair's directed links.</item>
    /// </list>
    /// <para>
    /// "Strongest" means the largest absolute weight, and the smallest lag among equals. Links from a variable to
    /// its own past have no place in the summary graph.
    /// </para>
    /// </remarks>
    public CausalGraph<T> ToSummaryGraph()
    {
        var (weights, source, target) = SummaryParts();
        return new CausalGraph<T>(weights, (string[])FeatureNames.Clone(), source, target);
    }

    /// <summary>
    /// Sets the link from X_source(t - lag) to X_target(t), or removes it when the weight is zero in
    /// <typeparamref name="T"/>. At lag 0 a directed link replaces a link without direction between the same
    /// variables, and the other way round; two directed links in opposite directions can both exist.
    /// </summary>
    internal void SetLink(int source, int target, int lag, double weight, double? pValue = null,
        EdgeEndpoint atSource = EdgeEndpoint.Tail, EdgeEndpoint atTarget = EdgeEndpoint.Arrow)
    {
        CheckPosition(source, target, lag);
        if (lag == 0 && source == target)
            throw new ArgumentException("A variable cannot have a link to itself at lag 0.", nameof(target));
        if (!IsMark(atSource)) throw new ArgumentException("The source end needs a mark.", nameof(atSource));
        if (!IsMark(atTarget)) throw new ArgumentException("The target end needs a mark.", nameof(atTarget));
        if (lag > 0 && atTarget == EdgeEndpoint.Tail)
            throw new ArgumentException("The target of a lagged link comes later, so it cannot be the cause (Tail).", nameof(atTarget));
        if (pValue is { } p && !(p >= 0.0 && p <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(pValue), "A p-value must be in [0, 1].");

        double converted = NumOps.ToDouble(NumOps.FromDouble(weight));
        if (double.IsNaN(converted) || double.IsInfinity(converted))
            throw new ArgumentException($"The weight must be finite in {typeof(T).Name}.", nameof(weight));

        var link = new Link(weight, pValue, atSource, atTarget);
        if (lag == 0)
        {
            // A lag-0 link written from its effect is the directed link from its cause.
            bool fromEffect = atSource == EdgeEndpoint.Arrow && atTarget == EdgeEndpoint.Tail;
            if (fromEffect || (!link.IsDirected && source > target))
            {
                link = link.Reversed();
                (source, target) = (target, source);
            }

            var undirectedKey = (Math.Min(source, target), Math.Max(source, target), 0);
            if (!link.IsDirected)
            {
                _links.Remove((target, source, 0));
            }
            else if (_links.TryGetValue(undirectedKey, out var existing) && !existing.IsDirected)
            {
                _links.Remove(undirectedKey);
            }
        }

        if (converted == 0.0) _links.Remove((source, target, lag));
        else _links[(source, target, lag)] = link;
    }

    /// <summary>Sets the variable names.</summary>
    internal void SetFeatureNames(string[] featureNames)
    {
        Guard.NotNull(featureNames);
        FeatureNames = NamesOrDefault(featureNames, NumVariables);
    }

    /// <summary>The weights and marks of <see cref="ToSummaryGraph"/>.</summary>
    internal (Matrix<T> Weights, EdgeEndpoint[,] Source, EdgeEndpoint[,] Target) SummaryParts()
    {
        int d = NumVariables;
        var weights = new double[d * d];
        var source = new EdgeEndpoint[d, d];
        var target = new EdgeEndpoint[d, d];

        // The links of each pair i < j, seen from i. Directed links from j have their marks exchanged to (Arrow, Tail).
        var pairs = _links
            .Where(entry => entry.Key.Source != entry.Key.Target)
            .GroupBy(entry => (Math.Min(entry.Key.Source, entry.Key.Target), Math.Max(entry.Key.Source, entry.Key.Target)));
        foreach (var pair in pairs)
        {
            var (i, j) = pair.Key;
            var links = pair
                .OrderByDescending(entry => Math.Abs(entry.Value.Weight))
                .ThenBy(entry => entry.Key.Lag)
                .Select(entry => entry.Key.Source == i ? entry.Value : entry.Value.Reversed())
                .ToList();
            var undecided = links.Where(link => !link.IsDirected && !link.Reversed().IsDirected).ToList();
            if (undecided.Count > 0)
            {
                EdgeEndpoint atI = MergeMarks(undecided.Select(link => link.AtSource));
                EdgeEndpoint atJ = MergeMarks(undecided.Select(link => link.AtTarget));
                Record(i, j, links[0].Weight, atI, atJ);
                Record(j, i, links[0].Weight, atJ, atI);
                continue;
            }

            if (links.FirstOrDefault(link => link.IsDirected) is { } forward)
                Record(i, j, forward.Weight, EdgeEndpoint.Tail, EdgeEndpoint.Arrow);
            if (links.FirstOrDefault(link => !link.IsDirected) is { } backward)
                Record(j, i, backward.Weight, EdgeEndpoint.Tail, EdgeEndpoint.Arrow);
        }

        return (new Tensor<T>(ConversionsHelper.FromDoubles<T>(weights), new[] { d, d }).ToMatrix(), source, target);

        void Record(int from, int to, double weight, EdgeEndpoint atFrom, EdgeEndpoint atTo)
        {
            weights[from * d + to] = weight;
            source[from, to] = atFrom;
            target[from, to] = atTo;
        }
    }

    private static EdgeEndpoint MergeMarks(IEnumerable<EdgeEndpoint> marks)
    {
        var distinct = marks.Distinct().ToList();
        if (distinct.Count == 1) return distinct[0];
        return distinct.Contains(EdgeEndpoint.Conflict) ? EdgeEndpoint.Conflict : EdgeEndpoint.Circle;
    }

    private Link? Find(int source, int target, int lag)
    {
        CheckPosition(source, target, lag);
        if (_links.TryGetValue((source, target, lag), out var link)) return link;
        return lag == 0 && _links.TryGetValue((target, source, 0), out var opposite) && !opposite.IsDirected
            ? opposite.Reversed()
            : null;
    }

    private void CheckPosition(int source, int target, int lag)
    {
        if (source < 0 || source >= NumVariables)
            throw new ArgumentOutOfRangeException(nameof(source), $"The graph has {NumVariables} variables, got index {source}.");
        if (target < 0 || target >= NumVariables)
            throw new ArgumentOutOfRangeException(nameof(target), $"The graph has {NumVariables} variables, got index {target}.");
        if (lag < 0 || lag > MaxLag)
            throw new ArgumentOutOfRangeException(nameof(lag), $"The lag must be from 0 to {MaxLag}, got {lag}.");
    }

    private static bool IsMark(EdgeEndpoint mark)
        => mark != EdgeEndpoint.None && Enum.IsDefined(typeof(EdgeEndpoint), mark);

    private static string[] NamesOrDefault(string[]? names, int count)
    {
        if (names is null) return Enumerable.Range(0, count).Select(index => $"X{index}").ToArray();
        if (names.Length != count)
            throw new ArgumentException($"Expected {count} variable names, got {names.Length}.", nameof(names));
        return (string[])names.Clone();
    }

    /// <summary>One link as seen from its source.</summary>
    private sealed class Link
    {
        public Link(double weight, double? pValue, EdgeEndpoint atSource, EdgeEndpoint atTarget)
        {
            Weight = weight;
            PValue = pValue;
            AtSource = atSource;
            AtTarget = atTarget;
        }

        public double Weight { get; }

        public double? PValue { get; }

        public EdgeEndpoint AtSource { get; }

        public EdgeEndpoint AtTarget { get; }

        public bool IsDirected => AtSource == EdgeEndpoint.Tail && AtTarget == EdgeEndpoint.Arrow;

        public Link Reversed() => new(Weight, PValue, AtTarget, AtSource);
    }
}

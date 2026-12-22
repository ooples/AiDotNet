namespace AiDotNet.CausalDiscovery.Functional;

/// <summary>
/// The search of CAM-UV (Maeda and Shimizu 2021) as in <c>lingam.CAMUV</c>: a set of dependent variables gets a child when
/// an additive model of the others leaves an independent residual, and pairs that stay dependent without an edge have a
/// hidden cause.
/// </summary>
internal sealed class CamUvSearch
{
    private readonly double[][] _columns;
    private readonly int _count;
    private readonly int _maxExplanatory;
    private readonly ResidualIndependenceTest _independence;
    private readonly EdgeKnowledge _knowledge;
    private readonly HashSet<int>[] _parents;
    private readonly bool[,] _dependent;
    private readonly double[][] _unexplained;
    private readonly Dictionary<string, double[]> _residuals = new();

    public CamUvSearch(double[][] columns, int maxExplanatory, ResidualIndependenceTest independence,
        EdgeKnowledge knowledge)
    {
        _columns = columns;
        _count = columns.Length;
        _maxExplanatory = maxExplanatory;
        _independence = independence;
        _knowledge = knowledge;
        _parents = Enumerable.Range(0, _count).Select(_ => new HashSet<int>()).ToArray();
        _dependent = new bool[_count, _count];
        _unexplained = (double[][])columns.Clone();
    }

    /// <summary>The parents of every variable, and the pairs with a hidden common cause or a hidden variable between them.</summary>
    public (int[][] Parents, List<(int First, int Second)> Confounded) Run()
    {
        var samples = _columns.Select(c => _independence.Prepare(c)).ToArray();
        for (int i = 0; i < _count; i++)
            for (int j = i + 1; j < _count; j++)
                _dependent[i, j] = _dependent[j, i] = !_independence.AreIndependent(samples[i], samples[j]);

        FindParents();
        var confounded = new List<(int, int)>();
        for (int i = 0; i < _count; i++)
        {
            for (int j = i + 1; j < _count; j++)
            {
                if (!_parents[i].Contains(j) && !_parents[j].Contains(i) && _dependent[i, j]
                    && !AreIndependent(Residual(i, _parents[i]), Residual(j, _parents[j])))
                    confounded.Add((i, j));
            }
        }

        return (_parents.Select(p => p.OrderBy(j => j).ToArray()).ToArray(), confounded);
    }

    private void FindParents()
    {
        int size = 2;
        do
        {
            bool changed = false;
            foreach (var set in RcdSearch.Subsets(_count, size))
            {
                if (set.Any(i => set.Any(j => _parents[i].Contains(j)))) continue;
                int child = Child(set);
                if (child < 0) continue;
                var others = set.Where(j => j != child).ToArray();
                if (others.Any(j => AreIndependent(_unexplained[child], _unexplained[j]))) continue;
                _parents[child].UnionWith(others);
                _unexplained[child] = Residual(child, _parents[child]);
                changed = true;
            }

            size = changed ? 2 : size + 1;
        }
        while (size <= Math.Min(Math.Max(2, _maxExplanatory), _count));

        for (int i = 0; i < _count; i++)
        {
            int child = i;
            var unneeded = _parents[i].Where(j => AreIndependent(
                Residual(child, _parents[child].Where(k => k != j)), Residual(j, _parents[j]))).ToArray();
            _parents[i].ExceptWith(unneeded);
        }
    }

    /// <summary>The variable whose residual is the most independent of the others, or -1 when none is independent.</summary>
    private int Child(int[] set)
    {
        int best = -1;
        double value = _independence.LeastIndependent;
        foreach (int candidate in set)
        {
            var others = set.Where(j => j != candidate).ToArray();
            if (others.Any(j => _knowledge.Forbids(j, candidate) || !_dependent[candidate, j])) continue;
            double found = _independence.Value(
                _independence.Prepare(Residual(candidate, _parents[candidate].Union(others))),
                _independence.Prepare(others.Select(j => _unexplained[j]).ToArray()));
            if (!_independence.IsMoreIndependent(found, value)) continue;
            value = found;
            best = candidate;
        }

        return _independence.AcceptsValue(value) ? best : -1;
    }

    private double[] Residual(int variable, IEnumerable<int> given)
    {
        var predictors = given.OrderBy(j => j).ToArray();
        string key = $"{variable}|{string.Join(",", predictors)}";
        if (!_residuals.TryGetValue(key, out var residual))
        {
            _residuals[key] = residual =
                AdditiveSplineModel.Residual(_columns[variable], predictors.Select(j => _columns[j]).ToArray());
        }

        return residual;
    }

    private bool AreIndependent(double[] x, double[] y)
        => _independence.AreIndependent(_independence.Prepare(x), _independence.Prepare(y));
}

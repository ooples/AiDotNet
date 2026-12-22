using AiDotNet.Helpers;

namespace AiDotNet.CausalDiscovery.Functional;

/// <summary>
/// The search of RCD (Maeda and Shimizu 2020) as in <c>lingam.RCD</c>: find the ancestors of every variable, keep the
/// ancestors that are parents, and mark the other pairs whose unexplained parts are correlated as confounded.
/// </summary>
internal sealed class RcdSearch
{
    private readonly double[][] _columns;
    private readonly int _count;
    private readonly int _maxExplanatory;
    private readonly double _correlationLevel;
    private readonly double _normalityLevel;
    private readonly ResidualIndependenceTest _independence;
    private readonly bool _maximizeIndependence;
    private readonly HashSet<int>[] _ancestors;

    /// <param name="columns">The variables.</param>
    /// <param name="maxExplanatory">How many variables at most explain another one together.</param>
    /// <param name="correlationLevel">The significance level of Pearson's correlation.</param>
    /// <param name="normalityLevel">The significance level of the test for non-normal residuals.</param>
    /// <param name="independence">Whether a residual is independent of a variable.</param>
    /// <param name="maximizeIndependence">
    /// Whether a multiple regression whose residual is not independent is fitted again for the most independent residual.
    /// </param>
    public RcdSearch(double[][] columns, int maxExplanatory, double correlationLevel, double normalityLevel,
        ResidualIndependenceTest independence, bool maximizeIndependence)
    {
        _columns = columns;
        _count = columns.Length;
        _maxExplanatory = maxExplanatory;
        _correlationLevel = correlationLevel;
        _normalityLevel = normalityLevel;
        _independence = independence;
        _maximizeIndependence = maximizeIndependence;
        _ancestors = Enumerable.Range(0, _count).Select(_ => new HashSet<int>()).ToArray();
    }

    /// <summary>The parents of every variable, and the pairs with a hidden common cause.</summary>
    public (int[][] Parents, List<(int First, int Second)> Confounded) Run()
    {
        FindAncestors();
        var parents = Enumerable.Range(0, _count)
            .Select(i => _ancestors[i].Where(j => IsParent(j, i)).OrderBy(j => j).ToArray()).ToArray();

        var unexplained = Enumerable.Range(0, _count).Select(i => Residual(i, parents[i])).ToArray();
        var confounded = new List<(int, int)>();
        for (int i = 0; i < _count; i++)
        {
            for (int j = i + 1; j < _count; j++)
            {
                if (!parents[i].Contains(j) && !parents[j].Contains(i) && AreCorrelated(unexplained[i], unexplained[j]))
                    confounded.Add((i, j));
            }
        }

        return (parents, confounded);
    }

    private void FindAncestors()
    {
        // The result for a set of variables only depends on their common ancestors.
        var examined = new Dictionary<string, HashSet<int>>();
        int size = 2;
        while (size <= Math.Min(_maxExplanatory + 1, _count))
        {
            bool changed = false;
            foreach (var set in Subsets(_count, size))
            {
                var common = new HashSet<int>(_ancestors[set[0]]);
                foreach (int variable in set) common.IntersectWith(_ancestors[variable]);
                string key = string.Join(",", set);
                if (examined.TryGetValue(key, out var before) && before.SetEquals(common)) continue;
                examined[key] = common;
                changed |= AddAncestors(set, common.OrderBy(j => j).ToArray());
            }

            size = changed ? 2 : size + 1;
        }
    }

    /// <summary>Makes the others ancestors of the one variable of the set that is explained by them.</summary>
    private bool AddAncestors(int[] set, int[] common)
    {
        var parts = set.Select(i => Residual(i, common)).ToArray();
        if (parts.Any(part => ShapiroWilk.PValue(part) > _normalityLevel)) return false;
        for (int a = 0; a < set.Length; a++)
            for (int b = a + 1; b < set.Length; b++)
                if (!AreCorrelated(parts[a], parts[b])) return false;

        var samples = new ResidualIndependenceTest.Sample?[set.Length];
        int sink = -1;
        for (int a = 0; a < set.Length; a++)
        {
            int variable = set[a];
            var others = set.Where(j => j != variable).ToArray();
            if (others.Any(j => _ancestors[j].Contains(variable)) || others.All(j => _ancestors[variable].Contains(j)))
                continue;

            var rest = Enumerable.Range(0, set.Length).Where(b => b != a).ToArray();
            var causes = rest.Select(b => parts[b]).ToArray();
            var (residual, slopes) = LingamSolver.LeastSquares(parts[a], causes);
            if (!IsIndependentOf(rest, residual)
                && !(_maximizeIndependence && rest.Length > 1
                    && IsIndependentOf(rest, MostIndependentResidual(parts[a], causes, slopes))))
                continue;
            if (sink >= 0) return false;
            sink = a;
        }

        if (sink < 0) return false;
        int known = _ancestors[set[sink]].Count;
        _ancestors[set[sink]].UnionWith(set.Where((_, b) => b != sink));
        return _ancestors[set[sink]].Count > known;

        bool IsIndependentOf(int[] rest, double[] residual)
        {
            var sample = _independence.Prepare(residual);
            return rest.All(b => _independence.AreIndependent(sample, samples[b] ??= _independence.Prepare(parts[b])));
        }
    }

    /// <summary>
    /// The residual of the slopes near <paramref name="slopes"/> with the smallest sum of HSIC statistics between the
    /// residual and each cause (Mooij et al. 2009). As in lingam the kernel of the residual gets the width of the target
    /// less the widths of the causes times their slopes.
    /// </summary>
    private static double[] MostIndependentResidual(double[] target, double[][] causes, double[] slopes)
    {
        int n = target.Length, p = causes.Length;
        var kernels = causes.Select(c => new HsicTest.Kernel(c)).ToArray();
        double targetWidth = new HsicTest.Kernel(target).Width, mean = kernels.Sum(k => k.Mean);
        var rowMeans = Enumerable.Range(0, n).Select(i => kernels.Sum(k => k.RowMeans[i])).ToArray();
        double diagonal = rowMeans.Sum(m => p + mean - (2 * m));
        var residual = new double[n];
        var centred = new double[n];

        // A width of zero makes any residual look independent, so the search does not cross it. lingam's can.
        double startWidth = Width(slopes);
        var best = (double[])slopes.Clone();
        var unbounded = Enumerable.Repeat(double.PositiveInfinity, p).ToArray();
        new BoundedLbfgsMinimizer(p).Minimize(Dependence, best, unbounded.Select(v => -v).ToArray(), unbounded,
            Enumerable.Repeat(1.0, p).ToArray(), relativeTolerance: 1e-12, gradientTolerance: 1e-9);
        Fill(best);
        return residual;

        double Width(double[] at)
        {
            double width = targetWidth;
            for (int j = 0; j < p; j++) width -= at[j] * kernels[j].Width;
            return width;
        }

        void Fill(double[] at)
        {
            for (int i = 0; i < n; i++)
            {
                residual[i] = target[i];
                for (int j = 0; j < p; j++) residual[i] -= at[j] * causes[j][i];
            }
        }

        double Dependence(double[] at, double[] gradient)
        {
            Fill(at);
            double width = Width(at);
            if (!(width * startWidth > 0)) return double.PositiveInfinity;
            double precision = 1 / (width * width), sum = 0;
            Array.Clear(gradient, 0, p);
            for (int i = 0; i < n; i++)
            {
                for (int k = 0; k < i; k++) centred[k] = mean - rowMeans[i] - rowMeans[k];
                foreach (var kernel in kernels)
                {
                    var (values, start) = kernel.Row(i);
                    for (int k = 0; k < i; k++) centred[k] += values[start + k];
                }

                for (int k = 0; k < i; k++)
                {
                    double difference = residual[i] - residual[k];
                    double value = Math.Exp(-difference * difference * precision / 2) * centred[k];
                    sum += value;
                    double slope = value * difference * precision;
                    double widening = slope * difference / width;
                    for (int j = 0; j < p; j++)
                        gradient[j] += (slope * (causes[j][i] - causes[j][k])) - (widening * kernels[j].Width);
                }
            }

            for (int j = 0; j < p; j++) gradient[j] *= 2.0 / n;
            return ((2 * sum) + diagonal) / n;
        }
    }

    private bool IsParent(int source, int target)
    {
        var ofTarget = Residual(target, _ancestors[target].Where(j => j != source).ToArray());
        var ofSource = Residual(source, _ancestors[target].Where(j => _ancestors[source].Contains(j)).ToArray());
        return AreCorrelated(ofSource, ofTarget);
    }

    private double[] Residual(int variable, int[] given)
        => LingamSolver.LeastSquaresResidual(_columns[variable], given.Select(j => _columns[j]).ToArray());

    private bool AreCorrelated(double[] x, double[] y) => CorrelationPValue(x, y) < _correlationLevel;

    /// <summary>The two-sided p-value of Pearson's correlation; 1 when a variable is constant.</summary>
    internal static double CorrelationPValue(double[] x, double[] y)
    {
        double meanX = x.Average(), meanY = y.Average(), xx = 0, yy = 0, xy = 0;
        for (int i = 0; i < x.Length; i++)
        {
            xx += (x[i] - meanX) * (x[i] - meanX);
            yy += (y[i] - meanY) * (y[i] - meanY);
            xy += (x[i] - meanX) * (y[i] - meanY);
        }

        if (!(xx > 0) || !(yy > 0)) return 1;
        double r = Math.Max(-1, Math.Min(1, xy / Math.Sqrt(xx) / Math.Sqrt(yy)));
        return StatisticalSpecialFunctions.RegularizedIncompleteBeta((x.Length - 2) / 2.0, 0.5, (1 - r) * (1 + r));
    }

    /// <summary>All sets of <paramref name="size"/> variables in ascending order.</summary>
    internal static IEnumerable<int[]> Subsets(int count, int size)
    {
        var set = Enumerable.Range(0, size).ToArray();
        while (true)
        {
            yield return (int[])set.Clone();
            int position = size - 1;
            while (position >= 0 && set[position] == count - size + position) position--;
            if (position < 0) yield break;
            set[position]++;
            for (int k = position + 1; k < size; k++) set[k] = set[k - 1] + 1;
        }
    }
}

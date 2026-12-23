using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.CausalDiscovery.TimeSeries;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>
/// PCMCI+ and LPCMCI on linear systems whose graph is known. The exact tests use the covariance that follows from the
/// coefficients, so the papers' statements about perfect tests apply without sampling error.
/// </summary>
public class LaggedSearchTests
{
    private const EdgeEndpoint Tail = EdgeEndpoint.Tail, Arrow = EdgeEndpoint.Arrow, Circle = EdgeEndpoint.Circle;

    /// <summary>Partial correlations from a covariance Cov(x_i(t - a), x_j(t - b)).</summary>
    private sealed class CovarianceTest : ILaggedIndependenceTest
    {
        private readonly Func<int, int, int, int, double> _covariance;
        private readonly Func<double, int, double> _pValue;

        public CovarianceTest(int variables, int history, Func<int, int, int, int, double> covariance,
            Func<double, int, double> pValue)
            => (Variables, History, _covariance, _pValue) = (variables, history, covariance, pValue);

        public int Variables { get; }
        public int History { get; }

        public (double Statistic, double PValue) Test((int Variable, int Lag) x, (int Variable, int Lag) y,
            IReadOnlyList<(int Variable, int Lag)> given)
        {
            var nodes = given.Concat(new[] { x, y }).ToArray();
            Assert.Equal(nodes.Length, nodes.Distinct().Count());
            Assert.All(nodes, node => Assert.InRange(node.Lag, 0, History));
            int n = nodes.Length;
            var m = new double[n, n];
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++) m[i, j] = _covariance(nodes[i].Variable, nodes[i].Lag, nodes[j].Variable, nodes[j].Lag);

            // Eliminate the conditions; what is left is the covariance of x and y given them.
            for (int k = 0; k < n - 2; k++)
                for (int i = k + 1; i < n; i++)
                {
                    double factor = m[i, k] / m[k, k];
                    for (int j = k; j < n; j++) m[i, j] -= factor * m[k, j];
                }

            double r = m[n - 2, n - 1] / Math.Sqrt(m[n - 2, n - 2] * m[n - 1, n - 1]);
            return (r, _pValue(r, given.Count));
        }
    }

    /// <summary>A linear system: x_target(t) = sum of coefficient * x_source(t - lag) + noise of variance 1.</summary>
    private sealed class LinearSystem
    {
        private const int Horizon = 1500;
        private readonly double[][,] _response = new double[Horizon][,];
        private readonly Dictionary<(int, int, int), double> _covariance = new();
        private readonly int _all;

        public LinearSystem(int variables, params (int Source, int Target, int Lag, double Coefficient)[] links)
        {
            _all = variables;
            for (int s = 0; s < Horizon; s++)
            {
                var now = new double[variables, variables];
                for (int e = 0; e < variables; e++)
                {
                    if (s == 0) now[e, e] = 1;
                    foreach (var link in links.Where(link => link.Lag > 0 && link.Lag <= s))
                        now[link.Target, e] += link.Coefficient * _response[s - link.Lag][link.Source, e];

                    // Effects within the step: as many passes as there are variables reach the end of every chain.
                    var direct = Enumerable.Range(0, variables).Select(i => now[i, e]).ToArray();
                    for (int pass = 0; pass < variables; pass++)
                    {
                        var next = (double[])direct.Clone();
                        foreach (var link in links.Where(link => link.Lag == 0))
                            next[link.Target] += link.Coefficient * now[link.Source, e];
                        for (int i = 0; i < variables; i++) now[i, e] = next[i];
                    }
                }

                _response[s] = now;
            }
        }

        /// <summary>The exact test on the variables <paramref name="observed"/>, in that order.</summary>
        public ILaggedIndependenceTest Oracle(int history, params int[] observed)
            => new CovarianceTest(observed.Length, history,
                (i, a, j, b) => a >= b ? Covariance(observed[j], observed[i], a - b) : Covariance(observed[i], observed[j], b - a),
                (r, _) => Math.Abs(r) < 1e-8 ? 1 : 0);

        /// <summary>Cov(x_i(t), x_j(t - lag)).</summary>
        private double Covariance(int i, int j, int lag)
        {
            if (_covariance.TryGetValue((i, j, lag), out double known)) return known;
            double sum = 0;
            for (int s = 0; s + lag < Horizon; s++)
                for (int e = 0; e < _all; e++) sum += _response[s + lag][i, e] * _response[s][j, e];
            return _covariance[(i, j, lag)] = sum;
        }
    }

    private static string[] Describe(IEnumerable<LaggedLink> links, params string[] names)
    {
        string At(EdgeEndpoint mark, char arrow) => mark switch
        {
            Tail => "-", Arrow => arrow.ToString(), Circle => "o", _ => "x"
        };
        return links.Select(link =>
        {
            string source = names[link.Source] + link.Lag, target = names[link.Target] + "0";
            bool turn = link.Lag == 0 && link.AtSource == link.AtTarget && string.CompareOrdinal(source, target) > 0;
            return turn ? $"{target} {At(link.AtTarget, '<')}-{At(link.AtSource, '>')} {source}"
                : $"{source} {At(link.AtSource, '<')}-{At(link.AtTarget, '>')} {target}";
        }).OrderBy(text => text, StringComparer.Ordinal).ToArray();
    }

    /// <summary>The example of the paper's correction (section S0): the lagged phase must drop X4(t-1).</summary>
    private static LinearSystem CorrectionExample() => new(4,
        (0, 0, 1, 0.5), (2, 0, 0, 0.5), (3, 0, 0, -0.3), (1, 1, 1, -0.5), (1, 2, 0, -0.8));

    [Fact]
    public void PcmciPlus_LaggedPhase_FollowsTheCorrectedAlgorithm()
    {
        var search = new PcmciPlusSearch(CorrectionExample().Oracle(2, 0, 1, 2, 3), new PcmciPlusSettings { MaxLag = 1 });
        Assert.Equal(new[] { 4, 5 }, search.Candidates[0].OrderBy(node => node));
    }

    [Theory]
    [InlineData(ColliderRule.Majority)]
    [InlineData(ColliderRule.Conservative)]
    [InlineData(ColliderRule.FirstSeparatingSet)]
    public void PcmciPlus_WithExactTests_FindsTheEquivalenceClass(ColliderRule rule)
    {
        // c -> a and d -> a collide. b has a past, so b -> c follows from rule R1.
        var links = new PcmciPlusSearch(CorrectionExample().Oracle(2, 0, 1, 2, 3),
            new PcmciPlusSettings { MaxLag = 1, ColliderRule = rule }).Run();
        Assert.Equal(new[] { "a1 -> a0", "b0 -> c0", "b1 -> b0", "c0 -> a0", "d0 -> a0" }, Describe(links, "a", "b", "c", "d"));

        // Without a past a chain has no directions.
        var chain = new LinearSystem(3, (0, 1, 0, 0.6), (1, 2, 0, 0.6));
        Assert.Equal(new[] { "a0 -- b0", "b0 -- c0" }, Describe(new PcmciPlusSearch(chain.Oracle(4, 0, 1, 2),
            new PcmciPlusSettings { MaxLag = 2, ColliderRule = rule }).Run(), "a", "b", "c"));
    }

    [Fact]
    public void Pcmci_WithExactTests_FindsTheLaggedParentsAndLeavesLagZeroOpen()
    {
        var system = new LinearSystem(3, (0, 0, 1, 0.8), (0, 1, 1, 0.5), (1, 2, 2, 0.5), (1, 1, 1, 0.4));
        Assert.Equal(new[] { "a1 -> a0", "a1 -> b0", "b1 -> b0", "b2 -> c0" },
            Describe(PcmciSearch.Run(system.Oracle(4, 0, 1, 2), new PcmciSettings { MaxLag = 2 }), "a", "b", "c"));

        var together = new LinearSystem(2, (0, 0, 1, 0.8), (0, 1, 0, 0.5));
        Assert.Contains("a0 -- b0", Describe(PcmciSearch.Run(together.Oracle(2, 0, 1), new PcmciSettings()), "a", "b"));
        Assert.DoesNotContain("a0 -- b0",
            Describe(PcmciSearch.Run(together.Oracle(2, 0, 1), new PcmciSettings { MinLag = 1 }), "a", "b"));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(4)]
    public void Lpcmci_WithExactTests_FindsTheHiddenCause(int phases)
    {
        // The system of the paper's figure 1: a hidden variable (3) drives x and y in the same step, and y drives z one step later.
        var system = new LinearSystem(4,
            (0, 0, 1, 0.9), (1, 1, 1, 0.9), (2, 2, 1, 0.9), (3, 0, 0, 0.8), (3, 1, 0, 0.8), (1, 2, 1, 0.4));
        foreach (int maxLag in new[] { 1, 2 })
        {
            var links = new LpcmciSearch(system.Oracle(2 * maxLag, 0, 1, 2), 0.01, maxLag, phases).Run();
            Assert.Equal(new[] { "x0 <-> y0", "x1 -> x0", "y1 -> y0", "y1 -> z0", "z1 -> z0" }, Describe(links, "x", "y", "z"));
        }
    }

    [Fact]
    public void Lpcmci_WithoutAPast_IsAPag()
    {
        // The standard example: a -> c <- b, c -> d. The collider gives heads at c, and c -> d is certain.
        var system = new LinearSystem(4, (0, 2, 0, 0.6), (1, 2, 0, 0.6), (2, 3, 0, 0.6));
        Assert.Equal(new[] { "a0 o-> c0", "b0 o-> c0", "c0 -> d0" },
            Describe(new LpcmciSearch(system.Oracle(2, 0, 1, 2, 3), 0.01, 1, 1).Run(), "a", "b", "c", "d"));
    }

    /// <summary>A sample of a random system in which some variables are left out, as a test with Fisher's z.</summary>
    private static ILaggedIndependenceTest Sample(int seed, int[] order, int history)
    {
        const int Rows = 150, All = 6;
        var rng = new Random(seed);
        var links = Enumerable.Range(0, 8).Select(_ => (Source: rng.Next(All), Target: rng.Next(All), Lag: rng.Next(3),
            Coefficient: (rng.Next(2) == 0 ? -1 : 1) * (0.2 + (0.3 * rng.NextDouble())))).Where(link => link.Lag > 0 || link.Source < link.Target)
            .ToArray();
        var x = new double[Rows, All];
        for (int t = 0; t < Rows; t++)
        {
            for (int i = 0; i < All; i++)
            {
                x[t, i] = rng.NextDouble() + rng.NextDouble() - 1 + (t > 0 ? 0.5 * x[t - 1, i] : 0);
                foreach (var link in links.Where(link => link.Target == i && link.Lag <= t))
                    x[t, i] += link.Coefficient * x[t - link.Lag, link.Source] * (link.Lag == 0 ? 1 : 0.5);
            }
        }

        var known = new Dictionary<(int, int, int, int), double>();
        double Mean(int i, int a)
        {
            double sum = 0;
            for (int t = history; t < Rows; t++) sum += x[t - a, i];
            return sum / (Rows - history);
        }

        double Covariance(int i, int a, int j, int b)
        {
            var key = (order[i], a, order[j], b);
            if (key.CompareTo((order[j], b, order[i], a)) > 0) key = (order[j], b, order[i], a);
            if (known.TryGetValue(key, out double value)) return value;
            double first = Mean(key.Item1, key.Item2), second = Mean(key.Item3, key.Item4), sum = 0;
            for (int t = history; t < Rows; t++) sum += (x[t - key.Item2, key.Item1] - first) * (x[t - key.Item4, key.Item3] - second);
            return known[key] = sum;
        }

        return new CovarianceTest(order.Length, history, Covariance, (r, count) => StatisticalSpecialFunctions.NormalTwoSidedPValue(
            Math.Sqrt(Rows - history - count - 3) * 0.5 * Math.Log((1 + r) / (1 - r))));
    }

    [Theory]
    [InlineData("PCMCI+ majority")]
    [InlineData("PCMCI+ conservative")]
    [InlineData("LPCMCI")]
    public void TheOrderOfTheVariables_DoesNotMatter(string method)
    {
        const int MaxLag = 2;
        string[] names = { "a", "b", "c", "d", "e" };
        int found = 0;
        for (int seed = 0; seed < 12; seed++)
        {
            string[] Links(int[] order)
            {
                var test = Sample(seed, order, 2 * MaxLag);
                var links = method == "LPCMCI" ? new LpcmciSearch(test, 0.05, MaxLag, 2).Run()
                    : new PcmciPlusSearch(test, new PcmciPlusSettings
                    {
                        Level = 0.05, MaxLag = MaxLag,
                        ColliderRule = method.EndsWith("majority", StringComparison.Ordinal) ? ColliderRule.Majority : ColliderRule.Conservative
                    }).Run();
                return Describe(links, order.Select(i => names[i]).ToArray());
            }

            var one = Links(new[] { 0, 1, 2, 3, 4 });
            found += one.Length;
            Assert.Equal(one, Links(new[] { 4, 2, 0, 3, 1 }));
            Assert.Equal(one, Links(new[] { 1, 0, 4, 2, 3 }));
        }

        Assert.True(found > 50, $"Only {found} links were found, so the comparison shows little.");
    }

    [Fact]
    public void Subsets_AreCompleteAndStartWithTheFirstItems()
    {
        Assert.Equal(new[] { "7,8", "7,9", "8,9" }, LaggedTests.Subsets(new[] { 7, 8, 9 }, 2).Select(set => string.Join(",", set)));
        Assert.Equal(new[] { "" }, LaggedTests.Subsets(new[] { 7 }, 0).Select(set => string.Join(",", set)));
        Assert.Empty(LaggedTests.Subsets(new[] { 7 }, 2));
    }
}

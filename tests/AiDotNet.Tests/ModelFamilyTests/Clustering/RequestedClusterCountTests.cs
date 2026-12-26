using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.Ensemble;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Neural;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Probabilistic;
using AiDotNet.Clustering.SemiSupervised;
using AiDotNet.Clustering.Spectral;
using AiDotNet.Clustering.Streaming;
using AiDotNet.Clustering.Subspace;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

/// <summary>
/// Issue #2884: a post-fit step merged every pair of clusters whose centers were closer than 10% of the widest
/// feature's range, so one far group (here at x = 200) collapsed the groups at x = 0, 5 and 10 into one and a model
/// asked for four clusters returned two. scikit-learn's KMeans(4) and GaussianMixture(4) recover the four groups
/// exactly (ARI 1.0): the groups are more than 15 standard deviations apart. Every fixed-k model must do the same
/// and return exactly the k it was asked for.
/// </summary>
public class RequestedClusterCountTests
{
    private const int K = 4;

    // Four groups of 30 points in 2-D at x = 0, 5, 10 and 200 (y = 0), standard deviation 0.3, from a fixed seed.
    private static (Matrix<double> X, Vector<double> Truth) FourGroups()
    {
        var random = new Random(3);
        double Gaussian() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        double[] centers = { 0.0, 5.0, 10.0, 200.0 };
        var x = new Matrix<double>(centers.Length * 30, 2);
        var truth = new Vector<double>(centers.Length * 30);
        for (int g = 0, row = 0; g < centers.Length; g++)
        {
            for (int i = 0; i < 30; i++, row++)
            {
                x[row, 0] = centers[g] + 0.3 * Gaussian();
                x[row, 1] = 0.3 * Gaussian();
                truth[row] = g;
            }
        }

        return (x, truth);
    }

    public static IEnumerable<object[]> FixedKModels()
    {
        yield return new object[] { "KMeans" };
        yield return new object[] { "MiniBatchKMeans" };
        yield return new object[] { "BisectingKMeans" };
        yield return new object[] { "KMedoids" };
        yield return new object[] { "CLARANS" };
        yield return new object[] { "FuzzyCMeans" };
        yield return new object[] { "GaussianMixtureModel" };
        yield return new object[] { "AgglomerativeClustering" };
        yield return new object[] { "BIRCH" };
        yield return new object[] { "CURE" };
        yield return new object[] { "SpectralClustering" };
        yield return new object[] { "COPKMeans" };
        yield return new object[] { "SeededKMeans" };
        yield return new object[] { "OnlineKMeans" };
        yield return new object[] { "ConsensusClustering" };
    }

    private static ClusteringBase<double> Create(string name) => name switch
    {
        "KMeans" => new KMeans<double>(new KMeansOptions<double> { NumClusters = K, Seed = 42 }),
        "MiniBatchKMeans" => new MiniBatchKMeans<double>(new MiniBatchKMeansOptions<double> { NumClusters = K, Seed = 42 }),
        "BisectingKMeans" => new BisectingKMeans<double>(new BisectingKMeansOptions<double> { NumClusters = K, Seed = 42 }),
        "KMedoids" => new KMedoids<double>(new KMedoidsOptions<double> { NumClusters = K, Seed = 42 }),
        "CLARANS" => new CLARANS<double>(new CLARANSOptions<double> { NumClusters = K, Seed = 42 }),
        // One start, the default as in scikit-fuzzy, misses these groups for 52% of 300 seeds in scikit-fuzzy and here; ten for 0.3%
        "FuzzyCMeans" => new FuzzyCMeans<double>(new FuzzyCMeansOptions<double> { NumClusters = K, Seed = 42, NumInitializations = 10 }),
        "GaussianMixtureModel" => new GaussianMixtureModel<double>(new GMMOptions<double> { NumComponents = K, Seed = 42 }),
        "AgglomerativeClustering" => new AgglomerativeClustering<double>(new HierarchicalOptions<double> { NumClusters = K }),
        "BIRCH" => new BIRCH<double>(new BIRCHOptions<double> { NumClusters = K }),
        "CURE" => new CURE<double>(new CUREOptions<double> { NumClusters = K, Seed = 42 }),
        "SpectralClustering" => new SpectralClustering<double>(new SpectralOptions<double> { NumClusters = K, Seed = 42 }),
        "COPKMeans" => new COPKMeans<double>(new COPKMeansOptions<double> { NumClusters = K, Seed = 42 }),
        "SeededKMeans" => new SeededKMeans<double>(new SeededKMeansOptions<double> { NumClusters = K, Seed = 42 }),
        "OnlineKMeans" => new OnlineKMeans<double>(new OnlineKMeansOptions<double> { NumClusters = K, Seed = 42 }),
        "ConsensusClustering" => new ConsensusClustering<double>(new ConsensusClusteringOptions<double> { NumClusters = K, Seed = 42 }),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, null),
    };

    [Theory]
    [MemberData(nameof(FixedKModels))]
    public void SeparatedGroups_WithOneFarGroup_ReturnTheRequestedKAndTheTrueGroups(string model)
    {
        var (x, truth) = FourGroups();
        var clusterer = Create(model);
        clusterer.Train(x, new Vector<double>(x.Rows));

        Assert.Equal(K, clusterer.NumClusters);
        var labels = Assert.IsType<Vector<double>>(clusterer.Labels);
        Assert.Equal(K, labels.ToArray().Where(l => l >= 0).Distinct().Count());
        Assert.Equal(1.0, ModelTestHelpers.CalculateAdjustedRandIndex(labels, truth), 12);
    }

    // The self-organizing map has no requested k: a 4-by-4 map clusters its 16 neurons into min(sqrt(16), 10) = 4
    // groups, and that is the model's cluster count. Neurons strung across the empty gap between x = 10 and x = 200
    // win no rows, so fewer than four groups hold data, but the count is no longer cut by a distance merge (it was
    // two), and every row keeps its winning neuron's group, as Predict gives it.
    [Fact]
    public void SelfOrganizingMap_KeepsItsCodebookClusterCount()
    {
        var (x, _) = FourGroups();
        var som = new SelfOrganizingMap<double>(new SOMOptions<double> { GridWidth = 4, GridHeight = 4, MaxIterations = 2000, Seed = 42 });
        som.Train(x, new Vector<double>(x.Rows));

        Assert.Equal(K, som.NumClusters);
        var labels = Assert.IsType<Vector<double>>(som.Labels);
        var predicted = som.Predict(x);
        for (int i = 0; i < x.Rows; i++) Assert.Equal(predicted[i], labels[i]);
    }

    // CLIQUE has no k: its clusters are the connected dense units of its grid. On one feature with 200 intervals
    // (about 1 wide) the four groups, at least 3 apart, fall in units separated by empty ones. With every occupied unit dense (MinPoints = 1) the grid
    // itself gives the four groups, which the merge used to cut to two.
    [Fact]
    public void Clique_KeepsTheGridsOwnClusters()
    {
        var (x2, truth) = FourGroups();
        var x = new Matrix<double>(x2.Rows, 1);
        for (int i = 0; i < x2.Rows; i++) x[i, 0] = x2[i, 0];
        var clique = new CLIQUE<double>(new CLIQUEOptions<double> { NumIntervals = 200, MinPoints = 1 });
        clique.Train(x, new Vector<double>(x.Rows));

        Assert.Equal(K, clique.NumClusters);
        var labels = Assert.IsType<Vector<double>>(clique.Labels);
        Assert.Equal(1.0, ModelTestHelpers.CalculateAdjustedRandIndex(labels, truth), 12);
    }

    // scikit-learn's OPTICS(min_cluster_size=None) uses min_samples as the minimum cluster size. On the standardized
    // Seeds data with every default, scikit-learn 1.10 finds six clusters (below); the old default minimum of
    // max(2, 0.01 n) = 2 admitted a seventh, a 4-point run of the reachability plot. Labels in row order, '.' noise:
    private const string SklearnOpticsDefaultsOnSeeds =
        "0.....11.....1..........0...1.....0...1........110...1001.0..........24335433..............5...4..........54" +
        "..........5..4....4....5.3..4..4........2...........2......2..............................2...........";

    [Fact]
    public void Optics_Defaults_MatchScikitLearnOnSeeds()
    {
        var data = ClusteringReference.Load("OPTICS").Data;
        var optics = new OPTICS<double>(new OPTICSOptions<double>());
        optics.Train(data, new Vector<double>(data.Rows));

        var expected = new Vector<double>(SklearnOpticsDefaultsOnSeeds.Select(c => c == '.' ? -1.0 : c - '0').ToArray());
        Assert.Equal(data.Rows, expected.Length);
        Assert.Equal(6, optics.NumClusters);
        var labels = Assert.IsType<Vector<double>>(optics.Labels);
        for (int i = 0; i < data.Rows; i++) Assert.Equal(expected[i] < 0, labels[i] < 0);
        Assert.Equal(1.0, ModelTestHelpers.CalculateAdjustedRandIndex(labels, expected), 12);
    }

    // A positive MinClusterSizeFraction is scikit-learn's float min_cluster_size: max(2, fraction * n). Three tight
    // groups of four, MinSamples = 3 and a quarter of the rows: scikit-learn gives the three groups.
    [Fact]
    public void Optics_MinClusterSizeFraction_IsAFractionOfTheRows()
    {
        var x = new Matrix<double>(12, 1);
        for (int g = 0; g < 3; g++)
            for (int i = 0; i < 4; i++)
                x[g * 4 + i, 0] = 100.0 * g + 0.01 * i;

        var optics = new OPTICS<double>(new OPTICSOptions<double> { MinSamples = 3, MinClusterSizeFraction = 0.25 });
        optics.Train(x, new Vector<double>(x.Rows));
        Assert.Equal(3, optics.NumClusters);
        var labels = Assert.IsType<Vector<double>>(optics.Labels);
        var truth = new Vector<double>(Enumerable.Range(0, 12).Select(i => (double)(i / 4)).ToArray());
        Assert.Equal(1.0, ModelTestHelpers.CalculateAdjustedRandIndex(labels, truth), 12);
    }
    private static Matrix<double> ThreeGroupsOfFour()
    {
        var x = new Matrix<double>(12, 1);
        for (int g = 0; g < 3; g++)
            for (int i = 0; i < 4; i++)
                x[g * 4 + i, 0] = 100.0 * g + 0.01 * i;
        return x;
    }

    // The fraction decides which runs qualify. MinSamples = 3 alone (fraction 0) keeps the three groups of four;
    // a fraction of 0.42 gives max(2, int(0.42 * 12)) = 5, so no four-row group qualifies and, as in scikit-learn
    // 1.10, only the whole plot (all twelve rows) is a cluster. Ignoring the fraction would keep three clusters.
    [Fact]
    public void Optics_MinClusterSizeFraction_DecidesWhichGroupsQualify()
    {
        var x = ThreeGroupsOfFour();
        var unset = new OPTICS<double>(new OPTICSOptions<double> { MinSamples = 3 });
        unset.Train(x, new Vector<double>(x.Rows));
        Assert.Equal(3, unset.NumClusters);

        var fraction = new OPTICS<double>(new OPTICSOptions<double> { MinSamples = 3, MinClusterSizeFraction = 0.42 });
        fraction.Train(x, new Vector<double>(x.Rows));
        Assert.Equal(1, fraction.NumClusters);
        var labels = Assert.IsType<Vector<double>>(fraction.Labels);
        Assert.All(labels.ToArray(), l => Assert.Equal(0.0, l));
    }

    // scikit-learn computes the size as max(2, int(fraction * n)). At 100 rows, 0.07 * 100 is 7.000000000000001 in
    // binary64, which truncates to 7: fourteen 7-row groups (plus two isolated rows) are all clusters, as scikit-learn
    // 1.10 finds. Rounding the product up would demand 8 rows and reject every group; 0.08 does demand 8.
    [Fact]
    public void Optics_MinClusterSizeFraction_TruncatesAWholeNumberOfRows()
    {
        var x = new Matrix<double>(100, 1);
        int row = 0;
        for (int g = 0; g < 14; g++)
            for (int i = 0; i < 7; i++)
                x[row++, 0] = 100.0 * g + 0.01 * i;
        x[row++, 0] = 5000.0;
        x[row, 0] = 5050.0;

        var seven = new OPTICS<double>(new OPTICSOptions<double> { MinSamples = 3, MinClusterSizeFraction = 0.07 });
        seven.Train(x, new Vector<double>(x.Rows));
        Assert.Equal(14, seven.NumClusters);

        var eight = new OPTICS<double>(new OPTICSOptions<double> { MinSamples = 3, MinClusterSizeFraction = 0.08 });
        eight.Train(x, new Vector<double>(x.Rows));
        Assert.Equal(1, eight.NumClusters);
    }

    // A refit that finds no cluster must not keep the previous fit's centers. With MaxEpsilon = 0.5
    // the three tight groups are clusters, but evenly spaced rows are all unreachable from each other, so
    // every row is noise, as in scikit-learn.
    [Fact]
    public void Optics_RefitWithNoCluster_ClearsTheCenters()
    {
        var optics = new OPTICS<double>(new OPTICSOptions<double> { MinSamples = 3, MaxEpsilon = 0.5 });
        var grouped = ThreeGroupsOfFour();
        optics.Train(grouped, new Vector<double>(grouped.Rows));
        Assert.Equal(3, optics.NumClusters);
        Assert.NotNull(optics.ClusterCenters);

        var even = new Matrix<double>(12, 1);
        for (int i = 0; i < 12; i++) even[i, 0] = i;
        optics.Train(even, new Vector<double>(even.Rows));

        Assert.Equal(0, optics.NumClusters);
        Assert.Null(optics.ClusterCenters);
        var labels = Assert.IsType<Vector<double>>(optics.Labels);
        Assert.All(labels.ToArray(), l => Assert.True(l < 0));
        var predicted = optics.Predict(even);
        Assert.All(predicted.ToArray(), l => Assert.True(l < 0));
    }
}

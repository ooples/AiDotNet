using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Spectral;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.ScikitLearnParity;

/// <summary>
/// Coefficients, predictions and partitions of classical estimators compared with scikit-learn 1.10 on
/// the stored Diabetes and Seeds data (issues #2799, #2800, #2801 and #2802).
/// </summary>
/// <remarks>
/// <para>
/// Regression references: the 353 train rows of ReferenceData/diabetes.csv in file order, scikit-learn
/// <c>Lasso(alpha=1)</c>, <c>ElasticNet(alpha=1)</c> (both with tol=1e-12, max_iter=100000 so they are at the
/// optimum), <c>KNeighborsRegressor()</c> and <c>KNeighborsRegressor(weights="distance")</c>; predictions are for
/// the first test rows in file order.
/// </para>
/// <para>
/// Clustering references: ReferenceData/seeds.csv is the UCI Seeds data (Charytanowicz et al. 2010), 210 rows,
/// 7 raw features. Ward labels from <c>AgglomerativeClustering(n_clusters=3)</c> (SciPy's
/// <c>linkage(X, "ward")</c> cut at 3 clusters gives the same partition). Spectral labels from
/// <c>SpectralClustering(n_clusters=3, gamma=1/7, random_state=0)</c>; scikit-learn's own partitions across seeds
/// and label-assignment methods differ from it by at most 5 rows.
/// </para>
/// </remarks>
[Trait("Category", "Integration")]
public class ClassicalEstimatorReferenceTests
{
    private readonly ITestOutputHelper _output;

    public ClassicalEstimatorReferenceTests(ITestOutputHelper output)
    {
        _output = output;
    }

    // scikit-learn 1.10.0 Lasso(alpha=1): coef_ and intercept_ with the default tol=1e-4, which stops after 8 rounds
    private static readonly double[] LassoDefaultCoefficients =
        { 0, 0, 413.43184792314196, 34.830515180609865, 0, 0, 0, 0, 258.152893631246, 0 };
    private const double LassoDefaultIntercept = 152.6639595689638;

    // scikit-learn Lasso(alpha=1, tol=1e-12): the optimum of the same objective
    private static readonly double[] LassoCoefficients =
        { 0, 0, 413.4357585598, 34.838571826, 0, 0, 0, 0, 258.1480186783, 0 };
    private const double LassoIntercept = 152.66394920775372;
    private static readonly double[] LassoPredictions =
        { 184.0724479356, 185.1427245882, 133.8499262428, 157.3064739108, 141.4908097709, 134.8794932168 };

    // scikit-learn ElasticNet(alpha=1, l1_ratio=0.5): coef_ and intercept_
    private static readonly double[] ElasticNetCoefficients =
    {
        0.4010035497, 0, 3.4135334664, 2.326143577, 0.4595763752,
        0.1255521861, -1.7831123816, 2.1240101952, 3.0713913644, 1.9061834395
    };
    private const double ElasticNetIntercept = 153.71775117048935;
    private static readonly double[] ElasticNetPredictions =
        { 154.0691937448, 153.956653326, 153.5729149552, 154.2067017125, 153.2660058699, 153.3097927121 };

    // scikit-learn KNeighborsRegressor() and KNeighborsRegressor(weights="distance")
    private static readonly double[] KnnUniformPredictions = { 175.8, 184.6, 150.6, 210.2, 120.4, 150.8 };
    private static readonly double[] KnnDistancePredictions =
        { 176.7087887898, 176.2439114594, 148.0869389406, 207.4205327224, 122.4521770045, 150.1664245843 };

    private const string WardSeedsLabels =
        "222222222222222202202220220022022222222022022222222222222220000000222011111111121111111111111111111111" +
        "111111111111111111111121111111212212210000000000000000000000000000000000000000000000000000000000000000000000";

    private const string SpectralSeedsLabels =
        "111111111111111101101111111111111111111011111111111111111111000011111021221122211222222222222221222212" +
        "222222222222222222221212222222111121110000000000000000000000000000000000000001000000000000000000010100000000";

    [Fact(Timeout = 120000)]
    public async Task Lasso_Defaults_StopWhereScikitLearnStops()
    {
        await Task.Yield();
        var data = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("diabetes.csv");
        var model = new LassoRegression<double>();
        model.Train(data.TrainX, data.TrainY);

        AssertClose(LassoDefaultCoefficients, model.Coefficients, 1e-8, "coefficient");
        Assert.Equal(LassoDefaultIntercept, model.Intercept, 1e-8);
        Assert.Equal(8, model.IterationsUsed);
    }

    [Fact(Timeout = 120000)]
    public async Task Lasso_Converged_MatchesScikitLearnOptimum()
    {
        await Task.Yield();
        var data = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("diabetes.csv");
        var model = new LassoRegression<double>(new LassoRegressionOptions<double> { Alpha = 1.0, Tolerance = 1e-12 });
        model.Train(data.TrainX, data.TrainY);

        AssertClose(LassoCoefficients, model.Coefficients, 1e-6, "coefficient");
        Assert.Equal(LassoIntercept, model.Intercept, 1e-6);
        AssertClose(LassoPredictions, model.Predict(data.TestX), 1e-6, "prediction");
    }

    [Fact(Timeout = 120000)]
    public async Task ElasticNet_DefaultAlpha_MatchesScikitLearnObjective()
    {
        await Task.Yield();
        var data = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("diabetes.csv");
        var model = new ElasticNetRegression<double>(
            new ElasticNetRegressionOptions<double> { Alpha = 1.0, L1Ratio = 0.5 });
        model.Train(data.TrainX, data.TrainY);

        AssertClose(ElasticNetCoefficients, model.Coefficients, 1e-3, "coefficient");
        Assert.Equal(ElasticNetIntercept, model.Intercept, 1e-3);
        AssertClose(ElasticNetPredictions, model.Predict(data.TestX), 1e-3, "prediction");
    }

    [Fact(Timeout = 120000)]
    public async Task KNearestNeighbors_Default_IsPlainAverage()
    {
        await Task.Yield();
        var data = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("diabetes.csv");
        var model = new KNearestNeighborsRegression<double>();
        model.Train(data.TrainX, data.TrainY);

        AssertClose(KnnUniformPredictions, model.Predict(data.TestX), 1e-9, "prediction");
    }

    [Fact(Timeout = 120000)]
    public async Task KNearestNeighbors_DistanceWeights_MatchesScikitLearn()
    {
        await Task.Yield();
        var data = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("diabetes.csv");
        var model = new KNearestNeighborsRegression<double>(
            new KNearestNeighborsOptions { Weights = WeightingScheme.Distance });
        model.Train(data.TrainX, data.TrainY);

        AssertClose(KnnDistancePredictions, model.Predict(data.TestX), 1e-7, "prediction");
    }

    [Fact(Timeout = 120000)]
    public async Task KNearestNeighbors_DistanceWeights_ExactMatchUsesOnlyZeroDistanceNeighbors()
    {
        await Task.Yield();
        var x = new Matrix<double>(new double[,] { { 0 }, { 1 }, { 2 }, { 3 } });
        var y = new Vector<double>(new double[] { 10, 20, 30, 40 });
        var model = new KNearestNeighborsRegression<double>(
            new KNearestNeighborsOptions { K = 3, Weights = WeightingScheme.Distance });
        model.Train(x, y);

        var predictions = model.Predict(x);
        for (int i = 0; i < y.Length; i++)
        {
            Assert.Equal(y[i], predictions[i], 12);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task AgglomerativeWard_Seeds_MatchesScikitLearnPartition()
    {
        await Task.Yield();
        var data = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv");
        var model = new AgglomerativeClustering<double>(new HierarchicalOptions<double> { NumClusters = 3 });
        model.Train(data.TrainX, new Vector<double>(data.TrainX.Rows));

        // Predicting the training rows (a copy, as after a data pipeline) must return the fitted partition,
        // not a nearest-centroid reassignment of it (which moves 9 rows)
        var labels = model.Predict(data.TrainX.Clone());
        int mismatched = MismatchedRows(WardSeedsLabels, labels);
        _output.WriteLine($"Ward: {mismatched} of {labels.Length} rows differ from scikit-learn");
        Assert.Equal(0, mismatched);
        Assert.Equal(0, MismatchedRows(WardSeedsLabels, model.FitPredict(data.TrainX)));
    }

    [Fact(Timeout = 120000)]
    public async Task Spectral_Seeds_WithinScikitLearnSpread()
    {
        await Task.Yield();
        var data = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv");
        var model = new SpectralClustering<double>(new SpectralOptions<double> { NumClusters = 3, Gamma = 1.0 / 7 });
        model.Train(data.TrainX, new Vector<double>(data.TrainX.Rows));

        var labels = model.Predict(data.TrainX.Clone());
        int mismatched = MismatchedRows(SpectralSeedsLabels, labels);
        _output.WriteLine($"Spectral: {mismatched} of {labels.Length} rows differ from scikit-learn");
        Assert.True(mismatched <= 5, $"{mismatched} rows differ from scikit-learn (its own spread is 5).");
        Assert.True(MismatchedRows(SpectralSeedsLabels, model.FitPredict(data.TrainX)) <= 5);
    }

    private static void AssertClose(double[] expected, Vector<double> actual, double tolerance, string what)
    {
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance,
                $"{what} {i}: expected {expected[i]:R}, got {actual[i]:R}");
        }
    }

    /// <summary>Rows in a different cluster than the reference, under the best renaming of the cluster ids.</summary>
    private static int MismatchedRows(string reference, Vector<double> labels)
    {
        Assert.Equal(reference.Length, labels.Length);
        int best = int.MaxValue;
        foreach (var permutation in Permutations(new[] { 0, 1, 2 }))
        {
            int mismatched = 0;
            for (int i = 0; i < reference.Length; i++)
            {
                int label = (int)labels[i];
                if (label < 0 || label > 2 || permutation[label] != reference[i] - '0')
                {
                    mismatched++;
                }
            }

            best = Math.Min(best, mismatched);
        }

        return best;
    }

    private static IEnumerable<int[]> Permutations(int[] items)
    {
        if (items.Length <= 1)
        {
            yield return items;
            yield break;
        }

        for (int i = 0; i < items.Length; i++)
        {
            var rest = items.Where((_, j) => j != i).ToArray();
            foreach (var tail in Permutations(rest))
            {
                yield return new[] { items[i] }.Concat(tail).ToArray();
            }
        }
    }
}

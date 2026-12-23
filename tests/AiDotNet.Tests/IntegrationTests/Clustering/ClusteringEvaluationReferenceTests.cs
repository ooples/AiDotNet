using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.AutoML;
using AiDotNet.Clustering.Ensemble;
using AiDotNet.Clustering.Evaluation;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// The measures of agreement and the gap statistic against scikit-learn 1.10.0, and what the searches and the resampling
/// classes must do whatever the data.
/// </summary>
public class ClusteringEvaluationReferenceTests
{
    public static IEnumerable<object[]> AgreementCases => ClassicalUnsupervisedReference.Names("agreement");

    public static IEnumerable<object[]> GapCases => ClassicalUnsupervisedReference.Names("gap");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(AgreementCases))]
    public async Task Agreement_MatchesScikitLearn(string name)
    {
        await Task.Yield();
        var reference = Case("agreement", name);
        Vector<double> truth = Row(Field(reference, "true")), predicted = Row(Field(reference, "predicted"));
        void Same(string field, double actual) => Assert.Equal(Number(reference, field), actual, 10);

        Same("adjustedRand", new AdjustedRandIndex<double>().Compute(truth, predicted));
        Same("adjustedRand", new RandIndex<double>(adjusted: true).Compute(truth, predicted));
        Same("rand", new RandIndex<double>().Compute(truth, predicted));
        Same("fowlkesMallows", new FowlkesMallowsIndex<double>().ComputeWithTrueLabels(null, predicted, truth));
        var v = new VMeasure<double>();
        Same("homogeneity", v.ComputeHomogeneity(predicted, truth));
        Same("completeness", v.ComputeCompleteness(predicted, truth));
        Same("vMeasure", v.ComputeWithTrueLabels(null, predicted, truth));
        Same("vMeasureBeta", new VMeasure<double>(0.3).ComputeWithTrueLabels(null, predicted, truth));

        var normalized = Row(Field(reference, "normalized"));
        var kinds = new[] { NMINormalization.Arithmetic, NMINormalization.Geometric, NMINormalization.Min, NMINormalization.Max };
        for (int i = 0; i < kinds.Length; i++)
        {
            Assert.Equal(normalized[i], new NormalizedMutualInformation<double>(kinds[i]).Compute(truth, predicted), 10);
        }

        var variation = new VariationOfInformation<double>();
        Assert.Equal(normalized[0], variation.ComputeNMI(truth, predicted), 10);
        Same("adjusted", variation.ComputeAMI(truth, predicted));
        double information = Number(reference, "information"), joint = Number(reference, "jointEntropy");
        Assert.Equal((joint - information) / Math.Log(2), variation.Compute(truth, predicted), 10);
        Assert.Equal(joint > 0 ? (joint - information) / joint : 0,
            new VariationOfInformation<double>(normalized: true).Compute(truth, predicted), 10);

        // scikit-learn's table is { { neither, predicted only }, { true only, both } }.
        var pairs = ((JArray)Field(reference, "pairs")).SelectMany(row => row.Select(cell => cell.Value<long>())).ToArray();
        Assert.Equal((pairs[3], pairs[2], pairs[1], pairs[0]), new JaccardIndex<double>().ComputePairConfusionMatrix(truth, predicted));
        long together = pairs[1] + pairs[2] + pairs[3];
        Assert.Equal(together > 0 ? (double)pairs[3] / together : 1, new JaccardIndex<double>().Compute(truth, predicted), 12);
    }

    [Fact(Timeout = 120000)]
    public async Task MetricsThatNeedTrueLabels_SaySo()
    {
        await Task.Yield();
        var data = new Matrix<double>(4, 1);
        var labels = new Vector<double>(new[] { 0.0, 0, 1, 1 });
        Assert.Throws<InvalidOperationException>(() => new VMeasure<double>().Compute(data, labels));
        Assert.Throws<InvalidOperationException>(() => new FowlkesMallowsIndex<double>().Compute(data, labels));
        Assert.Throws<ArgumentException>(() => new RandIndex<double>().Compute(labels, new Vector<double>(3)));
        Assert.Throws<ArgumentException>(() => new VariationOfInformation<double>().ComputeNMI(labels, new Vector<double>(3)));
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(GapCases))]
    public async Task GapStatistic_FollowsItsDefinition(string name)
    {
        await Task.Yield();
        var reference = Case("gap", name);
        var gaps = Row(Field(reference, "gaps"));
        var errors = Row(Field(reference, "errors"));
        const int references = 60;
        var result = new GapStatistic<double>(references, randomState: 5).Compute(Matrix<double>(reference, "data"), 1, gaps.Length);
        Assert.Equal(Integer(reference, "chosen"), result.OptimalK);
        for (int i = 0; i < gaps.Length; i++)
        {
            // Both are means over random data: 200 sets there, 60 here. Five standard errors of their difference.
            double tolerance = 5 * errors[i] * Math.Sqrt(1.0 / 200 + 1.0 / references);
            Assert.InRange(result.GapValues[i], gaps[i] - tolerance, gaps[i] + tolerance);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task UndefinedMetrics_AreNaN_AndNeverRecommended()
    {
        await Task.Yield();
        var data = Groups();
        var one = new Vector<double>(data.Rows);
        foreach (IClusterMetric<double> metric in new IClusterMetric<double>[]
            { new SilhouetteScore<double>(), new DaviesBouldinIndex<double>(), new CalinskiHarabaszIndex<double>(), new DunnIndex<double>() })
        {
            Assert.True(double.IsNaN(metric.Compute(data, one)), metric.Name);
        }

        var analysis = new ClusteringEvaluator<double>().FindOptimalK(data, k => KMeans(k).FitPredict(data), (1, 5));
        Assert.Equal(3, analysis.ConsensusK);
        Assert.All(analysis.Recommendations.Values, k => Assert.InRange(k, 2, 5));
        Assert.Equal(3, analysis.Recommendations["Davies-Bouldin Index"]);
        Assert.Throws<InvalidOperationException>(() => new ClusteringEvaluator<double>().FindOptimalK(data, _ => one, (1, 3)));
    }

    [Fact(Timeout = 120000)]
    public async Task CustomMetrics_AreRankedInTheirOwnDirection()
    {
        await Task.Yield();
        var data = Groups();
        var evaluator = new ClusteringEvaluator<double>();
        evaluator.AddInternalMetric(new ClusterCount());
        var analysis = evaluator.FindOptimalK(data, k => KMeans(k).FitPredict(data), (2, 5));
        Assert.Equal(5, analysis.Recommendations["Clusters"]);
    }

    [Fact(Timeout = 120000)]
    public async Task CompositeScore_DoesNotDependOnTheScaleOfTheData()
    {
        await Task.Yield();
        var data = Groups();
        var labels = new List<Vector<double>> { KMeans(2).FitPredict(data), KMeans(3).FitPredict(data), KMeans(6).FitPredict(data) };
        var results = new ClusteringEvaluator<double>().CompareClusterings(data, labels, new List<string> { "2", "3", "6" });
        Assert.Equal("3", results[0].AlgorithmName);
        var scaled = new ClusteringEvaluator<double>().CompareClusterings(data.Multiply(1000.0), labels, new List<string> { "2", "3", "6" });
        Assert.Equal(results.Select(result => (result.AlgorithmName, result.CompositeScore)),
            scaled.Select(result => (result.AlgorithmName, result.CompositeScore)));
    }

    [Fact(Timeout = 120000)]
    public async Task SearchCV_ScoresRowsThatTheModelDidNotSee()
    {
        await Task.Yield();
        var data = Groups();
        var result = new ClusteringGridSearch<double>().SearchCV(
            data, parameters => KMeans((int)parameters["K"]), new() { ["K"] = new object[] { 2, 3, 4 } }, numFolds: 4);
        var best = result.BestResult ?? throw new InvalidOperationException("no result");
        Assert.Equal(3, best.Parameters["K"]);
        Assert.Empty(result.Warnings);
        for (int fold = 0; fold < 4; fold++)
        {
            int[] held = Enumerable.Range(0, data.Rows).Where(i => i % 4 == fold).ToArray(), others = Enumerable.Range(0, data.Rows).Where(i => i % 4 != fold).ToArray();
            var model = KMeans(3);
            model.Train(Rows(data, others));
            Assert.Equal(new SilhouetteScore<double>().Compute(Rows(data, held), model.Predict(Rows(data, held))), best.FoldScores[fold], 12);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Searches_ReportFailures_AndKeepTheirLimits()
    {
        await Task.Yield();
        var data = Groups();
        var search = new ClusteringGridSearch<double>();
        var grid = new Dictionary<string, object[]> { ["K"] = new object[] { 1, 2, 3, 1000 } };
        var result = search.Search(data, parameters => KMeans((int)parameters["K"]), grid);
        Assert.Equal(2, result.SuccessfulTrials);
        Assert.Equal(2, result.Warnings.Count);
        Assert.Contains(result.Warnings, warning => warning.StartsWith("K=1000: ", StringComparison.Ordinal));
        Assert.Equal(4, search.TrialsEvaluated);
        Assert.Equal(result.BestResult?.PrimaryScore, search.BestScore);

        search.MaxTrials = 2;
        var limited = search.Search(data, parameters => KMeans((int)parameters["K"]), grid);
        Assert.Equal(2, search.TrialsEvaluated);
        Assert.Contains(limited.Warnings, warning => warning.Contains("MaxTrials"));

        var automl = new ClusteringAutoML<double>(new() { KRange = new[] { 2, 3, 1000 }, RandomSeed = 3 }) { MaxTrials = 20 };
        var fitted = automl.Fit(data);
        Assert.Equal(20, fitted.TotalTrials);
        Assert.Contains(fitted.Warnings, warning => warning.StartsWith("KMeans (K=1000): ", StringComparison.Ordinal));
        Assert.Equal(3, fitted.BestResult?.Evaluation.NumClusters);
    }

    [Fact(Timeout = 120000)]
    public async Task AutoML_DoesNotPreferAClusteringThatIsMostlyNoise()
    {
        await Task.Yield();
        // Three groups, and two pairs of equal rows: a small radius finds only the pairs, which then score perfectly.
        var groups = Groups();
        var data = new Matrix<double>(groups.Rows + 20, 2);
        for (int i = 0; i < data.Rows; i++)
        {
            data[i, 0] = i < groups.Rows ? groups[i, 0] : i % 2 * 40;
            data[i, 1] = i < groups.Rows ? groups[i, 1] : 40;
        }

        var result = new ClusteringAutoML<double>(new() { TryGaussianMixture = false, TryFuzzyCMeans = false, RandomSeed = 3 }).Fit(data);
        var best = result.BestResult ?? throw new InvalidOperationException("no result");
        Assert.True(Labels(best.Labels).Count(label => label < 0) < data.Rows / 4, best.AlgorithmName);
    }

    [Fact(Timeout = 120000)]
    public async Task AssignmentConfidence_IsHighForClearGroups()
    {
        await Task.Yield();
        var confidence = new BootstrapValidation<double>(30, randomState: 5).ComputeAssignmentConfidence(Groups(), 3);
        Assert.All(confidence, value => Assert.Equal(1, value, 12));
    }

    [Fact(Timeout = 120000)]
    public async Task Consensus_FindsTheGroups_AndRepeatsWithItsSeed()
    {
        await Task.Yield();
        var data = Groups();
        foreach (var method in new[] { ConsensusMethod.CoAssociation, ConsensusMethod.EvidenceAccumulation })
        {
            foreach (var final in new[] { FinalClusteringAlgorithm.Hierarchical, FinalClusteringAlgorithm.Spectral })
            {
                var model = new ConsensusClustering<double>(new() { Method = method, FinalAlgorithm = final, NumBaseClusterings = 100 });
                model.Train(data);
                Assert.Equal(3, model.NumClusters);
                Assert.Equal(1, new AdjustedRandIndex<double>().Compute(Truth(data.Rows), model.Labels ?? new Vector<double>(0)), 12);
                var again = new ConsensusClustering<double>(new()
                {
                    Method = method, FinalAlgorithm = final, NumBaseClusterings = 100, Seed = model.UsedSeed
                });
                again.Train(data);
                Assert.Equal(model.CoAssociationMatrix?.ToArray(), again.CoAssociationMatrix?.ToArray());
            }
        }

        Assert.Throws<ArgumentException>(() => new ConsensusClustering<double>(new() { NumBaseClusterings = 0 }).Train(data));
        Assert.Throws<ArgumentException>(() => new ConsensusClustering<double>(new() { NumClusters = 1000 }).Train(data));
    }

    private sealed class ClusterCount : IClusterMetric<double>
    {
        public string Name => "Clusters";

        public bool HigherIsBetter => true;

        public double Compute(Matrix<double> data, Vector<double> labels) => labels.ToArray().Distinct().Count();
    }

    private static Vector<double> Row(JToken values) => new(values.Select(value => value.Value<double>()).ToArray());

    private static Vector<double> Truth(int rows) => new(Enumerable.Range(0, rows).Select(i => (double)(i % 3)).ToArray());

    private static KMeans<double> KMeans(int k) => new(new KMeansOptions<double> { NumClusters = k, NumInitializations = 5, Seed = 1 });

    private static Matrix<double> Rows(Matrix<double> data, int[] rows)
    {
        var result = new Matrix<double>(rows.Length, data.Columns);
        for (int i = 0; i < rows.Length; i++)
        {
            for (int c = 0; c < data.Columns; c++) result[i, c] = data[rows[i], c];
        }

        return result;
    }

    // Three groups of 30 rows, row i in group i % 3.
    private static Matrix<double> Groups()
    {
        var random = new Random(11);
        var centers = new[] { (0.0, 0.0), (20, 0), (10, 17) };
        var data = new Matrix<double>(90, 2);
        for (int i = 0; i < 90; i++)
        {
            data[i, 0] = centers[i % 3].Item1 + 3 * random.NextDouble();
            data[i, 1] = centers[i % 3].Item2 + 3 * random.NextDouble();
        }

        return data;
    }
}

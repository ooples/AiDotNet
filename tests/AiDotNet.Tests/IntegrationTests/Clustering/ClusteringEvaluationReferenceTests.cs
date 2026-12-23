using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.AutoML;
using AiDotNet.Clustering.Evaluation;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// The measures of agreement and the gap statistic against scikit-learn 1.10.0, and what the searches and the resampling
/// classes must do whatever the data.
/// </summary>
public class ClusteringEvaluationReferenceTests
{
    public static IEnumerable<object[]> AgreementCases => Names("agreement");

    public static IEnumerable<object[]> GapCases => Names("gap");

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
        var result = new GapStatistic<double>(references, randomState: 5).Compute(Points(reference), 1, gaps.Length);
        Assert.Equal(Field(reference, "chosen").Value<int>(), result.OptimalK);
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
    }

    [Fact(Timeout = 120000)]
    public async Task AssignmentConfidence_IsHighForClearGroups()
    {
        await Task.Yield();
        var confidence = new BootstrapValidation<double>(30, randomState: 5).ComputeAssignmentConfidence(Groups(), 3);
        Assert.All(confidence, value => Assert.Equal(1, value, 12));
    }

    private sealed class ClusterCount : IClusterMetric<double>
    {
        public string Name => "Clusters";

        public bool HigherIsBetter => true;

        public double Compute(Matrix<double> data, Vector<double> labels) => labels.ToArray().Distinct().Count();
    }

    // Written by scripts/reference-fixtures/clustering_evaluation.py.
    private static readonly Lazy<JObject> Reference = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "Clustering", "ReferenceData", "clustering_evaluation_reference.json"))));

    private static IEnumerable<object[]> Names(string section)
        => Field(Reference.Value, section).Select(entry => new object[] { Field(entry, "name").Value<string>() ?? string.Empty }).ToArray();

    private static JToken Case(string section, string name)
        => Field(Reference.Value, section).Single(entry => Field(entry, "name").Value<string>() == name);

    private static JToken Field(JToken entry, string field)
        => entry[field] ?? throw new InvalidOperationException($"The reference has no {field}.");

    private static double Number(JToken entry, string field) => Field(entry, field).Value<double>();

    private static Matrix<double> Points(JToken entry)
    {
        var rows = Field(entry, "data").Select(row => row.Select(value => value.Value<double>()).ToArray()).ToArray();
        var matrix = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < rows.Length; i++)
        {
            for (int c = 0; c < rows[i].Length; c++) matrix[i, c] = rows[i][c];
        }

        return matrix;
    }

    private static Vector<double> Row(JToken values) => new(values.Select(value => value.Value<double>()).ToArray());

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

    /// <summary>
    /// A bootstrap sample of these rows can hold one distinct value only, so one cluster, for which no score is defined.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task Bootstrap_LeavesOutSamplesWithoutAScore()
    {
        await Task.Yield();
        var data = new Matrix<double>(new double[,] { { 0 }, { 0 }, { 10 }, { 10 } });
        var result = new BootstrapValidation<double>(numBootstraps: 200, randomState: 5).Evaluate(data, 2);
        foreach (var interval in new[] { result.Silhouette, result.DaviesBouldin })
        {
            Assert.InRange(interval.NumSamples, 1, 199);
            Assert.False(double.IsNaN(interval.Mean) || double.IsNaN(interval.StdDev) || double.IsNaN(interval.Median));
            Assert.InRange(interval.Mean, interval.Lower, interval.Upper);
        }

        // One cluster has no silhouette in any sample.
        var single = new BootstrapValidation<double>(numBootstraps: 10, randomState: 5).Evaluate(data, 1);
        Assert.Equal(0, single.Silhouette.NumSamples);
        Assert.True(double.IsNaN(single.Silhouette.Mean));
    }

    [Fact(Timeout = 60000)]
    public async Task DunnIndex_DoesNotOverflow_WhenTheRatioOfSquaresWould()
    {
        await Task.Yield();
        var data = new Matrix<double>(new double[,] { { 0 }, { 1e-100 }, { 1e100 }, { 1e100 } });
        double score = new DunnIndex<double>().Compute(data, new Vector<double>(new double[] { 0, 0, 1, 1 }));
        Assert.Equal(1.0, score / 1e200, 10);
    }

    // Three groups of 30 rows, row i in group i % 3.
    internal static Matrix<double> Groups()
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

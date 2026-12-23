using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.CausalDiscovery;
using AiDotNet.CausalDiscovery.TimeSeries;
using AiDotNet.Enums;
using AiDotNet.Evaluation.Options;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>
/// PCMCI, PCMCI+ and LPCMCI through their public classes, on small simulated systems. The reference numbers come from running
/// tigramite 5.2.10.1 with its partial-correlation test.
/// </summary>
public class LaggedMethodReferenceTests
{
    private const double Tolerance = 1e-9;

    private static JsonElement Fixture(string name)
    {
        string relative = Path.Combine("IntegrationTests", "CausalDiscovery", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }

        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static Matrix<double> Table(JsonElement rows)
    {
        var values = rows.EnumerateArray().Select(row => row.EnumerateArray().Select(v => v.GetDouble()).ToArray()).ToArray();
        var table = new double[values.Length, values[0].Length];
        for (int i = 0; i < values.Length; i++)
            for (int j = 0; j < values[i].Length; j++) table[i, j] = values[i][j];
        return new Matrix<double>(table);
    }

    private static LaggedCausalGraph<double> Search(TimeSeriesCausalBase<double> method, Matrix<double> data)
    {
        method.DiscoverStructure(data);
        var graph = method.LaggedGraph;
        Assert.NotNull(graph);
        return graph ?? throw new InvalidOperationException("No lagged graph.");
    }

    private static CausalDiscoveryOptions Options(JsonElement options)
    {
        int? Whole(string name) => options.TryGetProperty(name, out var v) ? v.GetInt32() : null;
        double? Real(string name) => options.TryGetProperty(name, out var v) ? v.GetDouble() : null;
        bool? Flag(string name) => options.TryGetProperty(name, out var v) ? v.GetBoolean() : null;
        bool pcmci = options.TryGetProperty("alpha_level", out _);
        return new CausalDiscoveryOptions
        {
            SignificanceLevel = Real(pcmci ? "alpha_level" : "pc_alpha") ?? 0.01,
            ConditionSelectionAlpha = pcmci ? Real("pc_alpha") : null,
            MaxLag = Whole("tau_max") ?? 1,
            MinLag = Whole("tau_min"),
            MaxConditioningSetSize = Whole("max_conds_dim"),
            MaxTargetConditions = Whole("max_conds_py"),
            MaxSourceConditions = Whole("max_conds_px"),
            MaxLaggedSourceConditions = Whole("max_conds_px_lagged"),
            RetestLaggedLinks = Flag("reset_lagged_links"),
            MarkConflictingOrientations = Flag("conflict_resolution"),
            CorrectionMethod = options.TryGetProperty("fdr_method", out _) ? MultipleTestingCorrectionMethod.BenjaminiHochberg : null,
            ColliderRule = !options.TryGetProperty("contemp_collider_rule", out var rule) ? null
                : rule.GetString() == "none" ? ColliderRule.FirstSeparatingSet : ColliderRule.Conservative,
        };
    }

    private static string Marks(LaggedCausalGraph<double> graph, int i, int j, int lag, bool partial)
    {
        if (!graph.HasLink(i, j, lag))
            return lag == 0 && graph.HasLink(j, i, 0) ? new string(Marks(graph, j, i, 0, partial)
                .Reverse().Select(c => c == '<' ? '>' : c == '>' ? '<' : c).ToArray()) : "";
        var (source, target) = graph.GetEndpoints(i, j, lag);
        string At(EdgeEndpoint mark, string arrow) => mark switch
        {
            EdgeEndpoint.Arrow => arrow, EdgeEndpoint.Conflict => "x", EdgeEndpoint.Circle => "o",
            _ => !partial && source == target ? "o" : "-"
        };
        return At(source, "<") + "-" + At(target, ">");
    }

    /// <summary>What differs between a graph and a reference run; empty when nothing does.</summary>
    private static List<string> Differences(LaggedCausalGraph<double> graph, JsonElement run, bool partial)
    {
        var differences = new List<string>();
        for (int i = 0; i < graph.NumVariables; i++)
            for (int j = 0; j < graph.NumVariables; j++)
                for (int lag = 0; lag <= graph.MaxLag; lag++)
                {
                    string expected = run.GetProperty("graph")[i][j][lag].GetString() ?? "";
                    string actual = Marks(graph, i, j, lag, partial);
                    string link = $"{i}->{j} lag {lag}";
                    if (expected != actual) differences.Add($"{link}: '{expected}' vs '{actual}'");
                    if (expected == "" || actual == "") continue;
                    var (a, b) = graph.HasLink(i, j, lag) ? (i, j) : (j, i);
                    double value = run.GetProperty("values")[i][j][lag].GetDouble(), p = run.GetProperty("pValues")[i][j][lag].GetDouble();
                    double weight = graph.GetWeight(a, b, lag), found = graph.GetPValue(a, b, lag) ?? double.NaN;
                    if (!(Math.Abs(value - weight) < Tolerance)) differences.Add($"{link}: value {value} vs {weight}");
                    if (!(Math.Abs(p - found) < Tolerance)) differences.Add($"{link}: p {p} vs {found}");
                }

        return differences;
    }

    private static void AssertEqualRuns(string file, Func<JsonElement, TimeSeriesCausalBase<double>> create, bool partial = false)
    {
        var fixture = Fixture(file);
        var failed = new List<string>();
        int count = 0;
        foreach (var run in fixture.GetProperty("runs").EnumerateArray())
        {
            count++;
            string data = run.GetProperty("data").GetString() ?? "";
            var graph = Search(create(run.GetProperty("options")), Table(fixture.GetProperty("data").GetProperty(data)));
            var differences = Differences(graph, run, partial);
            if (differences.Count > 0) failed.Add($"{data} {run.GetProperty("options")}: {string.Join("; ", differences)}");
        }

        Assert.True(count > 0);
        Assert.True(failed.Count == 0, $"{failed.Count} of {count} runs differ:\n{string.Join("\n", failed)}");
    }

    [Fact]
    public void Pcmci_EqualsTheReference()
        => AssertEqualRuns("pcmci_reference.json", options => new PCMCIAlgorithm<double>(Options(options)));

    /// <summary>The reference predates the correction of 2026, so this runs the algorithm as first published.</summary>
    [Fact]
    public void PcmciPlus_AsFirstPublished_EqualsTheReference()
        => AssertEqualRuns("causal_pcmci_plus_reference.json", options =>
        {
            var settings = Options(options);
            settings.RepeatConditionSelection = false;
            return new PCMCIPlusAlgorithm<double>(settings);
        });

    [Fact]
    public void Lpcmci_EqualsTheReference()
        => AssertEqualRuns("lpcmci_reference.json", options =>
        {
            var settings = Options(options);
            settings.PreliminaryPhases = options.TryGetProperty("n_preliminary_iterations", out var phases) ? phases.GetInt32() : 1;
            return new LPCMCIAlgorithm<double>(settings);
        }, partial: true);

    private static TimeSeriesCausalBase<double> Create(string method, CausalDiscoveryOptions? options = null) => method switch
    {
        "PCMCI" => new PCMCIAlgorithm<double>(options),
        "PCMCI+" => new PCMCIPlusAlgorithm<double>(options),
        _ => new LPCMCIAlgorithm<double>(options)
    };

    private static Matrix<double> Fork() => Table(Fixture("causal_pcmci_plus_reference.json").GetProperty("data").GetProperty("fork"));

    [Theory]
    [InlineData("PCMCI")]
    [InlineData("PCMCI+")]
    [InlineData("LPCMCI")]
    public void ConstantColumn_HasNoLinks(string method)
    {
        var data = Fork();
        for (int t = 0; t < data.Rows; t++) data[t, 0] = 7;
        var links = Search(Create(method, new CausalDiscoveryOptions { MaxLag = 1 }), data).GetLinks();
        Assert.NotEmpty(links);
        Assert.DoesNotContain(links, link => link.Source == 0 || link.Target == 0);
    }

    /// <summary>With lags inside the recordings only, it doesn't matter which recording comes first.</summary>
    [Theory]
    [InlineData("PCMCI")]
    [InlineData("PCMCI+")]
    [InlineData("LPCMCI")]
    public void TheOrderOfTheRecordings_DoesNotMatter(string method)
    {
        var data = Fork();
        int first = 90, rest = data.Rows - first;
        var swapped = new double[data.Rows, data.Columns];
        for (int t = 0; t < data.Rows; t++)
            for (int j = 0; j < data.Columns; j++) swapped[t < first ? t + rest : t - first, j] = data[t, j];

        var one = Search(Create(method, new CausalDiscoveryOptions { MaxLag = 1, SeriesLengths = new[] { first, rest } }), data);
        var other = Search(Create(method, new CausalDiscoveryOptions { MaxLag = 1, SeriesLengths = new[] { rest, first } }),
            new Matrix<double>(swapped));
        var links = one.GetLinks();
        Assert.NotEmpty(links);
        Assert.Equal(links.Select(l => (l.Source, l.Target, l.Lag)), other.GetLinks().Select(l => (l.Source, l.Target, l.Lag)));
        foreach (var link in links)
            Assert.Equal(link.Weight, other.GetWeight(link.Source, link.Target, link.Lag), 9);
    }

    [Theory]
    [InlineData("PCMCI")]
    [InlineData("PCMCI+")]
    [InlineData("LPCMCI")]
    public void DataThatDoNotFit_Throw(string method)
    {
        Assert.Throws<ArgumentException>(() => Create(method, new CausalDiscoveryOptions { SeriesLengths = new[] { 5, 6 } })
            .DiscoverStructure(Fork()));
        Assert.Throws<ArgumentException>(() => Create(method, new CausalDiscoveryOptions { MaxLag = 4 })
            .DiscoverStructure(new Matrix<double>(8, 2)));
    }

    /// <summary>Each option with the methods that have it.</summary>
    public static IEnumerable<object[]> OwnOptions()
    {
        yield return new object[] { "ConditionSelectionAlpha", 0.1, "PCMCI" };
        yield return new object[] { "MinLag", 1, "PCMCI PCMCIPlus" };
        yield return new object[] { "SeriesLengths", new[] { 100 }, "PCMCI PCMCIPlus LPCMCI" };
        yield return new object[] { "CorrectionMethod", MultipleTestingCorrectionMethod.BonferroniHolm, "PCMCI PCMCIPlus" };
        yield return new object[] { "ColliderRule", ColliderRule.Conservative, "PCMCIPlus" };
        yield return new object[] { "MarkConflictingOrientations", false, "PCMCIPlus" };
        yield return new object[] { "RetestLaggedLinks", true, "PCMCIPlus" };
        yield return new object[] { "RepeatConditionSelection", true, "PCMCI PCMCIPlus" };
        yield return new object[] { "MaxTargetConditions", 2, "PCMCI PCMCIPlus" };
        yield return new object[] { "MaxSourceConditions", 2, "PCMCI PCMCIPlus" };
        yield return new object[] { "MaxLaggedSourceConditions", 2, "PCMCIPlus" };
        yield return new object[] { "PreliminaryPhases", 2, "LPCMCI" };
        yield return new object[] { "MaxVoteConditions", 2, "LPCMCI" };
        yield return new object[] { "MaxConditioningSetSize", 2, "PCMCI PCMCIPlus LPCMCI" };
    }

    [Theory]
    [MemberData(nameof(OwnOptions))]
    public void AnOption_IsKeptByACopyAndRefusedByOtherMethods(string name, object value, string methods)
    {
        var property = typeof(CausalDiscoveryOptions).GetProperty(name);
        Assert.NotNull(property);
        if (property is null) return;
        var options = new CausalDiscoveryOptions();
        property.SetValue(options, value);
        Assert.Equal(value, property.GetValue(new CausalDiscoveryOptions(options)));

        foreach (var type in Enum.GetValues(typeof(CausalDiscoveryAlgorithmType)).Cast<CausalDiscoveryAlgorithmType>())
        {
            bool lagged = type is CausalDiscoveryAlgorithmType.PCMCI or CausalDiscoveryAlgorithmType.PCMCIPlus
                or CausalDiscoveryAlgorithmType.LPCMCI;
            if (methods.Split(' ').Contains(type.ToString())) CausalDiscoveryAlgorithmFactory<double>.Create(type, options);
            else if (lagged || name != "MaxConditioningSetSize")
                Assert.Contains(name, Assert.Throws<ArgumentException>(() =>
                    CausalDiscoveryAlgorithmFactory<double>.Create(type, options)).Message);
        }
    }

    public static IEnumerable<object[]> BadOptions()
    {
        yield return new object[] { "PCMCI", new CausalDiscoveryOptions { SignificanceLevel = 0 } };
        yield return new object[] { "PCMCI", new CausalDiscoveryOptions { ConditionSelectionAlpha = 1.5 } };
        yield return new object[] { "PCMCI", new CausalDiscoveryOptions { MaxLag = 2, MinLag = 3 } };
        yield return new object[] { "PCMCI", new CausalDiscoveryOptions { CorrectionMethod = (MultipleTestingCorrectionMethod)99 } };
        yield return new object[] { "PCMCI+", new CausalDiscoveryOptions { SignificanceLevel = double.NaN } };
        yield return new object[] { "PCMCI+", new CausalDiscoveryOptions { MaxSourceConditions = -1 } };
        yield return new object[] { "PCMCI+", new CausalDiscoveryOptions { ColliderRule = (ColliderRule)99 } };
        yield return new object[] { "PCMCI+", new CausalDiscoveryOptions { CountOnlyTestedLinks = true } };
        yield return new object[] { "LPCMCI", new CausalDiscoveryOptions { PreliminaryPhases = -1 } };
        yield return new object[] { "LPCMCI", new CausalDiscoveryOptions { MaxVoteConditions = -1 } };
        yield return new object[] { "LPCMCI", new CausalDiscoveryOptions { SeriesLengths = new[] { 5, 0 } } };
        yield return new object[] { "LPCMCI", new CausalDiscoveryOptions { CorrelationThreshold = 0.1 } };
    }

    [Theory]
    [MemberData(nameof(BadOptions))]
    public void BadOptions_Throw(string method, CausalDiscoveryOptions options)
        => Assert.ThrowsAny<ArgumentException>(() => Create(method, options));

    /// <summary>Without the preselection's removals in the count, a correction can only find more.</summary>
    [Fact]
    public void CountOnlyTestedLinks_LowersThePValues()
    {
        LaggedCausalGraph<double> Run(bool onlyTested) => Search(new PCMCIPlusAlgorithm<double>(new CausalDiscoveryOptions
        {
            MaxLag = 2, CorrectionMethod = MultipleTestingCorrectionMethod.Bonferroni, CountOnlyTestedLinks = onlyTested
        }), Fork());
        var all = Run(false).GetLinks();
        var tested = Run(true);
        Assert.NotEmpty(all);
        Assert.All(all, link => Assert.True((tested.GetPValue(link.Source, link.Target, link.Lag)
            ?? tested.GetPValue(link.Target, link.Source, link.Lag)) <= link.PValue));
        Assert.Contains(all, link => (tested.GetPValue(link.Source, link.Target, link.Lag)
            ?? tested.GetPValue(link.Target, link.Source, link.Lag)) < link.PValue);
    }
}

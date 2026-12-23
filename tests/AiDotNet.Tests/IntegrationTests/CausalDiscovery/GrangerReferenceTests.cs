using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.CausalDiscovery;
using AiDotNet.CausalDiscovery.TimeSeries;
using AiDotNet.Enums;
using AiDotNet.Evaluation.Options;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>Granger's test against statsmodels; the data come from scripts/reference-fixtures/causal_granger.py.</summary>
public class GrangerReferenceTests
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "CausalDiscovery", "ReferenceData", "causal_granger_reference.json"))));

    private static TValue Read<TValue>(JToken from, string name)
        => (from[name] ?? throw new InvalidDataException($"The fixture has no {name}.")).ToObject<TValue>()
            ?? throw new InvalidDataException($"The fixture's {name} is empty.");

    private static Matrix<double> Table(double[][] rows)
    {
        var data = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < data.Rows; i++)
            for (int j = 0; j < data.Columns; j++) data[i, j] = rows[i][j];
        return data;
    }

    private static LaggedCausalGraph<double> Links(CausalDiscoveryOptions options, Matrix<double> data)
    {
        var method = new GrangerCausalityAlgorithm<double>(options);
        method.DiscoverStructure(data);
        return method.LaggedGraph ?? throw new InvalidOperationException("No lagged graph.");
    }

    [Theory(Timeout = 120000)]
    [InlineData("pairs", "data", false)]
    [InlineData("conditional", "data", true)]
    [InlineData("recordings", "recorded", false)]
    public async Task Links_EqualStatsmodels(string part, string data, bool conditional)
    {
        await Task.Yield();
        const double level = 0.05;
        int maxLag = Read<int>(Fixture.Value, "lag");
        var found = Links(new CausalDiscoveryOptions
        {
            MaxLag = maxLag,
            ConditionOnOtherSeries = conditional ? true : null,
            SeriesLengths = part == "recordings" ? Read<int[]>(Fixture.Value, "lengths") : null,
        }, Table(Read<double[][]>(Fixture.Value, data)));

        var expected = Read<JObject>(Fixture.Value, part);
        var pairs = Read<double[][]>(expected, "pValues");
        var slopes = Read<double[][][]>(expected, "slopes");
        var lags = Read<double[][][]>(expected, "lagPValues");
        for (int cause = 0; cause < pairs.Length; cause++)
        {
            for (int target = 0; target < pairs.Length; target++)
            {
                if (cause == target) continue;
                for (int lag = 1; lag <= maxLag; lag++)
                {
                    double p = lags[cause][target][lag - 1];
                    bool linked = pairs[cause][target] <= level && (p <= level || p == lags[cause][target].Min());
                    Assert.True(linked == found.HasLink(cause, target, lag), $"{part}, {cause} to {target} at lag {lag}");
                    if (!linked) continue;
                    Assert.Equal(slopes[cause][target][lag - 1], found.GetWeight(cause, target, lag), 8);
                    Assert.Equal(p, found.GetPValue(cause, target, lag) ?? double.NaN, 8);
                }
            }
        }
    }

    /// <summary>The level lies just above and just below the p-value that statsmodels gives the pair.</summary>
    [Fact(Timeout = 120000)]
    public async Task ThePValueOfAPair_IsThatOfStatsmodels()
    {
        await Task.Yield();
        int maxLag = Read<int>(Fixture.Value, "lag");
        var data = Table(Read<double[][]>(Fixture.Value, "data"));
        var expected = Read<double[][]>(Read<JObject>(Fixture.Value, "pairs"), "pValues");
        var pairs = from cause in Enumerable.Range(0, 4)
                    from target in Enumerable.Range(0, 4)
                    where cause != target && expected[cause][target] > 1e-6
                    select (cause, target, p: expected[cause][target]);
        foreach (var (cause, target, p) in pairs)
        {
            var above = new CausalDiscoveryOptions { MaxLag = maxLag, SignificanceLevel = p * (1 + 1e-7) };
            var below = new CausalDiscoveryOptions { MaxLag = maxLag, SignificanceLevel = p * (1 - 1e-7) };
            Assert.True(Enumerable.Range(1, maxLag).Any(lag => Links(above, data).HasLink(cause, target, lag)));
            Assert.False(Enumerable.Range(1, maxLag).Any(lag => Links(below, data).HasLink(cause, target, lag)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ACorrection_RemovesThePairsThatOnlyPassAlone()
    {
        await Task.Yield();
        int maxLag = Read<int>(Fixture.Value, "lag");
        var data = Table(Read<double[][]>(Fixture.Value, "data"));
        var expected = Read<double[][]>(Read<JObject>(Fixture.Value, "pairs"), "pValues");
        var ordered = Enumerable.Range(0, 16).Where(k => k / 4 != k % 4).OrderBy(k => expected[k / 4][k % 4]).ToArray();
        var kept = ordered.Take(1 + Enumerable.Range(0, 12).Last(k => expected[ordered[k] / 4][ordered[k] % 4] <= 0.05 * (k + 1) / 12)).ToArray();
        Assert.True(kept.Length < ordered.Count(k => expected[k / 4][k % 4] <= 0.05), "The correction changes nothing in these data.");

        var found = Links(new CausalDiscoveryOptions
        {
            MaxLag = maxLag,
            CorrectionMethod = MultipleTestingCorrectionMethod.BenjaminiHochberg,
        }, data);
        foreach (int k in ordered)
            Assert.Equal(kept.Contains(k), Enumerable.Range(1, maxLag).Any(lag => found.HasLink(k / 4, k % 4, lag)));
    }

    /// <summary>A target that its own past determines exactly needs no cause, however strongly the columns correlate.</summary>
    [Fact(Timeout = 120000)]
    public async Task SeriesWithoutNoise_AndConstantColumns_GetNoLinks()
    {
        await Task.Yield();
        var data = new Matrix<double>(60, 3);
        for (int t = 0; t < data.Rows; t++)
        {
            data[t, 0] = Math.Sin(0.3 * t);
            data[t, 1] = 2 * Math.Sin((0.3 * t) + 1);
            data[t, 2] = 4;
        }

        var found = Links(new CausalDiscoveryOptions { MaxLag = 2 }, data);
        for (int cause = 0; cause < 3; cause++)
            for (int target = 0; target < 3; target++)
                for (int lag = 1; lag <= 2; lag++) Assert.False(found.HasLink(cause, target, lag), $"{cause} to {target}");
    }
}

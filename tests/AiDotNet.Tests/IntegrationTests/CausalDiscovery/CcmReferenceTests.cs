using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.CausalDiscovery;
using AiDotNet.CausalDiscovery.TimeSeries;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>Convergent cross mapping against pyEDM; the data come from scripts/reference-fixtures/causal_ccm.py.</summary>
public class CcmReferenceTests
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "CausalDiscovery", "ReferenceData", "causal_ccm_reference.json"))));

    private static TValue Read<TValue>(JToken from, string name)
        => (from[name] ?? throw new InvalidDataException($"The fixture has no {name}.")).ToObject<TValue>()
            ?? throw new InvalidDataException($"The fixture's {name} is empty.");

    private static Matrix<double> Maps()
    {
        var rows = Read<double[][]>(Fixture.Value, "data");
        var data = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < data.Rows; i++)
            for (int j = 0; j < data.Columns; j++) data[i, j] = rows[i][j];
        return data;
    }

    private static LaggedCausalGraph<double> Links(CausalDiscoveryOptions? options, Matrix<double> data)
    {
        var method = new CCMAlgorithm<double>(options);
        method.DiscoverStructure(data);
        return method.LaggedGraph ?? throw new InvalidOperationException("No lagged graph.");
    }

    [Theory(Timeout = 120000)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(4)]
    public async Task TheSkill_EqualsPyEdm(int dimension)
    {
        await Task.Yield();
        var skills = Read<double[][]>(Read<JObject>(Fixture.Value, "skills"), dimension.ToString());
        var found = Links(new CausalDiscoveryOptions { EmbeddingDimension = dimension }, Maps());
        Assert.True(found.HasLink(0, 1, 0), "Column 0 drives column 1.");
        for (int cause = 0; cause < 3; cause++)
        {
            for (int effect = 0; effect < 3; effect++)
                if (found.HasLink(cause, effect, 0)) Assert.Equal(skills[cause][effect], found.GetWeight(cause, effect, 0), 5);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task TheNumberOfPastValues_IsTheOneThatPyEdmPredictsBestWith()
    {
        await Task.Yield();
        int chosen = Read<int[]>(Fixture.Value, "dimensions")[1];
        double skill = Read<double[][]>(Read<JObject>(Fixture.Value, "skills"), chosen.ToString())[0][1];
        Assert.Equal(skill, Links(null, Maps()).GetWeight(0, 1, 0), 5);
    }

    /// <summary>Autocorrelated series that have nothing to do with each other: about one pair in twenty may pass.</summary>
    [Fact(Timeout = 120000)]
    public async Task UnrelatedSeries_RarelyGetALink()
    {
        await Task.Yield();
        int links = 0, pairs = 0;
        for (int seed = 0; seed < 20; seed++)
        {
            var random = new Random(seed);
            var data = new Matrix<double>(100, 3);
            for (int t = 1; t < data.Rows; t++)
                for (int j = 0; j < 3; j++) data[t, j] = (0.6 * data[t - 1, j]) + random.NextDouble() - 0.5;
            var found = Links(new CausalDiscoveryOptions { MaxLag = 3 }, data);
            for (int cause = 0; cause < 3; cause++)
            {
                for (int effect = 0; effect < 3; effect++)
                {
                    if (cause == effect) continue;
                    pairs++;
                    if (found.HasLink(cause, effect, 0)) links++;
                }
            }
        }

        // 120 pairs at a level of 5%: more than 12 has a probability below 1%.
        Assert.True(links <= 12, $"{links} of {pairs} unrelated pairs got a link.");
    }

    [Fact(Timeout = 120000)]
    public async Task TheSameSeed_GivesTheSameLinks_AndRecordingsAreKeptApart()
    {
        await Task.Yield();
        var data = Maps();
        var options = new CausalDiscoveryOptions { MaxLag = 3, Seed = 7, SeriesLengths = new[] { 120, 80 } };
        var first = Links(options, data);
        var second = Links(options, data);
        Assert.True(first.HasLink(0, 1, 0));
        Assert.Equal(first.GetPValue(0, 1, 0), second.GetPValue(0, 1, 0));

        // The rows of a recording that cross into the next one are left out, so the skill is not that of one recording.
        Assert.NotEqual(Links(new CausalDiscoveryOptions { MaxLag = 3, Seed = 7 }, data).GetWeight(0, 1, 0), first.GetWeight(0, 1, 0));
    }

    [Fact(Timeout = 120000)]
    public async Task ConstantColumns_AndThresholds_LeaveLinksOut()
    {
        await Task.Yield();
        var data = Maps();
        for (int t = 0; t < data.Rows; t++) data[t, 2] = 5;
        var found = Links(null, data);
        for (int other = 0; other < 2; other++)
        {
            Assert.False(found.HasLink(2, other, 0));
            Assert.False(found.HasLink(other, 2, 0));
        }

        double skill = found.GetWeight(0, 1, 0);
        Assert.False(Links(new CausalDiscoveryOptions { CorrelationThreshold = skill + 0.01 }, data).HasLink(0, 1, 0));
        Assert.False(Links(new CausalDiscoveryOptions { EdgeThreshold = 0.99 }, data).HasLink(0, 1, 0));
    }

    [Fact]
    public void InvalidOptions_Throw()
    {
        foreach (var options in new[]
                 {
                     new CausalDiscoveryOptions { EmbeddingDimension = 0 },
                     new CausalDiscoveryOptions { CrossMapSamples = 0 },
                     new CausalDiscoveryOptions { CrossMapSamples = 10 },
                     new CausalDiscoveryOptions { CorrelationThreshold = -0.1 },
                     new CausalDiscoveryOptions { DirectionalityAsymmetryThreshold = double.NaN },
                 })
        {
            Assert.ThrowsAny<ArgumentException>(() => new CCMAlgorithm<double>(options));
        }
    }
}

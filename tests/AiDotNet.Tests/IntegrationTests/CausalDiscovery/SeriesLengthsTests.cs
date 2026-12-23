using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.CausalDiscovery;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>Several recordings in one table (<see cref="CausalDiscoveryOptions.SeriesLengths"/>).</summary>
public class SeriesLengthsTests
{
    private static double Gaussian(Random rng)
        => Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble());

    private static Matrix<double> Table(double[][] rows)
    {
        var table = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < table.Rows; i++)
            for (int j = 0; j < table.Columns; j++) table[i, j] = rows[i][j];
        return table;
    }

    private static LaggedCausalGraph<double> Links(CausalDiscoveryAlgorithmType type, double[][] rows, params int[] lengths)
    {
        var options = new CausalDiscoveryOptions { MaxLag = 1, SeriesLengths = lengths.Length == 0 ? null : lengths };
        var method = Assert.IsAssignableFrom<CausalDiscoveryBase<double>>(
            CausalDiscoveryAlgorithmFactory<double>.Create(type, options));
        method.DiscoverStructure(Table(rows));
        return method.LagsOfLastRun ?? throw new InvalidOperationException($"{type} reported no links by lag.");
    }

    /// <summary>
    /// Two unrelated variables. The first recording ends with an extreme value of X0 and the second begins with one of X1.
    /// </summary>
    private static double[][] JumpBetweenRecordings()
    {
        var rng = new Random(11);
        var rows = Enumerable.Range(0, 200).Select(_ => new[] { Gaussian(rng), Gaussian(rng) }).ToArray();
        rows[99][0] = 40;
        rows[100][1] = 40;
        return rows;
    }

    [Theory(Timeout = 120000)]
    [InlineData(CausalDiscoveryAlgorithmType.PCMCI)]
    [InlineData(CausalDiscoveryAlgorithmType.GrangerCausality)]
    [InlineData(CausalDiscoveryAlgorithmType.VARLiNGAM)]
    [InlineData(CausalDiscoveryAlgorithmType.DYNOTEARS)]
    [InlineData(CausalDiscoveryAlgorithmType.NTSNOTEARS)]
    public async Task AJumpBetweenRecordings_IsALinkOnlyWhenTheyAreStacked(CausalDiscoveryAlgorithmType type)
    {
        await Task.Yield();
        var rows = JumpBetweenRecordings();
        Assert.True(Links(type, rows).HasLink(0, 1, 1), "The stacked recordings should show the false link.");
        Assert.False(Links(type, rows, 100, 100).HasLink(0, 1, 1));
    }

    [Theory(Timeout = 120000)]
    [InlineData(CausalDiscoveryAlgorithmType.PCMCI)]
    [InlineData(CausalDiscoveryAlgorithmType.GrangerCausality)]
    [InlineData(CausalDiscoveryAlgorithmType.VARLiNGAM)]
    [InlineData(CausalDiscoveryAlgorithmType.DYNOTEARS)]
    [InlineData(CausalDiscoveryAlgorithmType.NTSNOTEARS)]
    public async Task TheOrderOfTheRecordings_DoesNotMatter(CausalDiscoveryAlgorithmType type)
    {
        await Task.Yield();
        var rng = new Random(4);
        var rows = new double[180][];
        for (int t = 0; t < rows.Length; t++)
        {
            double before = t is 0 or 70 ? 0 : rows[t - 1][0];
            double first = (0.5 * before) + (4 * rng.NextDouble());
            rows[t] = new[] { first, before + (2 * rng.NextDouble()) };
        }

        var one = Links(type, rows, 70, 110);
        var other = Links(type, rows.Skip(70).Concat(rows.Take(70)).ToArray(), 110, 70);
        Assert.True(one.HasLink(0, 1, 1));
        for (int source = 0; source < 2; source++)
        {
            for (int target = 0; target < 2; target++)
            {
                for (int lag = 0; lag <= 1; lag++)
                    Assert.InRange(other.GetWeight(source, target, lag) - one.GetWeight(source, target, lag), -0.01, 0.01);
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Pcmci_FindsTheLinksOfTigramite()
    {
        await Task.Yield();
        var run = JObject.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "IntegrationTests", "CausalDiscovery",
            "ReferenceData", "causal_recordings_reference.json")));
        TValue Read<TValue>(string name) => (run[name] ?? throw new InvalidDataException($"The fixture has no {name}."))
            .ToObject<TValue>() ?? throw new InvalidDataException($"The fixture's {name} is empty.");

        var values = Read<double[][][]>("values");
        var pValues = Read<double[][][]>("pValues");
        int maxLag = Read<int>("maxLag");
        var method = new AiDotNet.CausalDiscovery.TimeSeries.PCMCIAlgorithm<double>(new CausalDiscoveryOptions
        {
            MaxLag = maxLag,
            SeriesLengths = Read<int[]>("lengths"),
        });
        method.DiscoverStructure(Table(Read<double[][]>("data")));
        var graph = method.LaggedGraph ?? throw new InvalidOperationException("PCMCI reported no lagged graph.");
        for (int source = 0; source < values.Length; source++)
        {
            for (int target = 0; target < values.Length; target++)
            {
                for (int lag = 1; lag <= maxLag; lag++)
                {
                    bool expected = pValues[source][target][lag] <= 0.05;
                    Assert.Equal(expected, graph.HasLink(source, target, lag));
                    if (!expected) continue;
                    Assert.Equal(values[source][target][lag], graph.GetWeight(source, target, lag), 8);
                    double? found = graph.GetPValue(source, target, lag);
                    Assert.True(found.HasValue);
                    Assert.Equal(pValues[source][target][lag], found.GetValueOrDefault(), 8);
                }
            }
        }
    }

    [Theory]
    [InlineData(CausalDiscoveryAlgorithmType.PCMCI)]
    [InlineData(CausalDiscoveryAlgorithmType.GrangerCausality)]
    [InlineData(CausalDiscoveryAlgorithmType.VARLiNGAM)]
    [InlineData(CausalDiscoveryAlgorithmType.DYNOTEARS)]
    [InlineData(CausalDiscoveryAlgorithmType.NTSNOTEARS)]
    [InlineData(CausalDiscoveryAlgorithmType.CCM)]
    public void LengthsThatDoNotFitTheData_Throw(CausalDiscoveryAlgorithmType type)
    {
        var rows = JumpBetweenRecordings();
        foreach (var lengths in new[] { new[] { 100, 99 }, new[] { 199, 1 }, new[] { 200, 0 }, new[] { 250, -50 } })
        {
            var error = Assert.Throws<ArgumentException>(() => Links(type, rows, lengths));
            Assert.Contains(nameof(CausalDiscoveryOptions.SeriesLengths), error.Message);
        }
    }

    [Fact]
    public void ACopyOfTheOptions_HasItsOwnLengths()
    {
        var options = new CausalDiscoveryOptions { SeriesLengths = new[] { 3, 4 }, LaggedSparsityPenalty = 0.2 };
        var copy = new CausalDiscoveryOptions(options);
        Assert.Equal(options.SeriesLengths, copy.SeriesLengths);
        Assert.NotSame(options.SeriesLengths, copy.SeriesLengths);
        Assert.Equal(0.2, copy.LaggedSparsityPenalty);
    }
}

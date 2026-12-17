using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.SyntheticData;

/// <summary>
/// Issue #3019 items 8-10: the tabular generators' causal SEM, TabLLMGen training and MisGAN's missing values.
/// Expected values come from numpy (numpy.linalg.inv for the SEM) with w(k, a) = a·sin(0.7548776662466927k + 0.3).
/// </summary>
public class SyntheticGeneratorIssue3019Tests
{
    private static double W(int k, double a) => a * Math.Sin(0.7548776662466927 * k + 0.3);

    [Fact(Timeout = 120000)]
    public async Task CausalGan_PropagatesEffectsToEveryDescendant_AsTheLinearSem()
    {
        await Task.Yield();
        const int n = 4;
        var adjacency = new Tensor<double>(new[] { n, n });
        int k = 0;
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
                adjacency[i, j] = W(100 + k++, 0.8);
        var z = new Tensor<double>(new[] { 2, n });
        for (int i = 0; i < z.Length; i++) z[i] = W(5000 + i, 1.0);

        var x = new CausalGANGenerator<double>().PropagateLinearSem(z, adjacency);

        // numpy: z @ inv(I - W). The one-hop form z(I + W) gave -0.9788 and 0.0740 for row 0's last two entries.
        double[] expected =
        {
            -0.9979039369147973, -0.9856632809782022, -1.0924372190796512, 0.886430800052398,
            0.9983574269027271, 1.069729370208091, 1.2460708625364818, -0.9152338635061863,
        };
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], x[i], 12);
    }

    private static (Matrix<double> Data, List<ColumnMetadata> Columns) IncompleteData()
    {
        // Issue repro: x = 10 + w(5000 + r, 1) with every third x missing, and a 3-category column.
        var data = new Matrix<double>(60, 2);
        for (int r = 0; r < 60; r++)
        {
            data[r, 0] = r % 3 == 0 ? double.NaN : 10 + W(5000 + r, 1.0);
            data[r, 1] = r % 3;
        }

        var columns = new List<ColumnMetadata>
        {
            new("x", ColumnDataType.Continuous, columnIndex: 0),
            new("c", ColumnDataType.Categorical, new[] { "a", "b", "c" }, columnIndex: 1),
        };
        return (data, columns);
    }

    private static MisGANGenerator<double> MisGan() =>
        new(new NeuralNetworkArchitecture<double>(2, 2, NetworkComplexity.Simple), new MisGANOptions<double>
        {
            Seed = 1, EmbeddingDimension = 4, HiddenDimensions = [6], BatchSize = 30, DiscriminatorSteps = 1, VGMModes = 2,
        });

    [Fact(Timeout = 120000)]
    public async Task MisGan_MaskIsTheDataMissingness_AndObservedValuesAreKept()
    {
        await Task.Yield();
        var (data, _) = IncompleteData();
        var fill = typeof(MisGANGenerator<double>).GetMethod("FillMissingForEncoding",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new InvalidOperationException("FillMissingForEncoding not found.");
        var (filled, observed) = ((Matrix<double>, Tensor<double>))(fill.Invoke(MisGan(), new object[] { data })
            ?? throw new InvalidOperationException());

        // Li et al. 2019: m = 1 - isnan(x).
        var observedValues = Enumerable.Range(0, 60).Where(r => r % 3 != 0).Select(r => data[r, 0]).ToHashSet();
        for (int r = 0; r < 60; r++)
        {
            Assert.Equal(r % 3 == 0 ? 0.0 : 1.0, observed[r, 0]);
            Assert.Equal(1.0, observed[r, 1]);
            Assert.Equal(data[r, 1], filled[r, 1]);
            if (r % 3 == 0) Assert.Contains(filled[r, 0], observedValues);
            else Assert.Equal(data[r, 0], filled[r, 0]);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task MisGan_FitsIncompleteData_AndGeneratesCompleteRows()
    {
        await Task.Yield();
        var (data, columns) = IncompleteData();
        var generator = MisGan();

        generator.Fit(data, columns, 2); // threw "Categorical probabilities must be finite and non-negative"
        var generated = generator.Generate(50);

        for (int r = 0; r < generated.Rows; r++)
            for (int c = 0; c < generated.Columns; c++)
                Assert.False(double.IsNaN(generated[r, c]) || double.IsInfinity(generated[r, c]));
    }

    [Fact(Timeout = 300000)]
    public async Task TabLlmGen_Fit_TrainsTheNextTokenModel()
    {
        await Task.Yield();
        // Issue repro: 40 rows, x = 10 + w(5000 + r, 3) and a categorical column that is always category 2 of 3.
        var data = new Matrix<double>(40, 2);
        for (int r = 0; r < 40; r++)
        {
            data[r, 0] = 10 + W(5000 + r, 3.0);
            data[r, 1] = 2;
        }
        var columns = new List<ColumnMetadata>
        {
            new("x", ColumnDataType.Continuous, columnIndex: 0),
            new("c", ColumnDataType.Categorical, new[] { "a", "b", "c" }, columnIndex: 1),
        };
        var generator = new TabLLMGenGenerator<double>(new NeuralNetworkArchitecture<double>(2, 2, NetworkComplexity.Simple),
            new TabLLMGenOptions<double>
            {
                Seed = 1, NumLayers = 1, NumHeads = 2, EmbeddingDimension = 8, FeedForwardDimension = 16, NumBins = 5,
                BatchSize = 20, LearningRate = 0.01,
            });

        generator.Fit(data, columns, 20);
        var generated = generator.Generate(100);

        // The column's value token is deterministic, so next-token cross-entropy drives p(category 2) to 1 (a
        // torch replica of this model reaches p > 0.999 after the same 40 Adam steps at lr 0.01). Untrained, about
        // a third of the samples were category 2 (0.21 on master, where Fit never trained).
        int category2 = Enumerable.Range(0, generated.Rows).Count(r => generated[r, 1] == 2);
        Assert.True(category2 >= 95, $"category 2 share {category2}/100");
    }
}

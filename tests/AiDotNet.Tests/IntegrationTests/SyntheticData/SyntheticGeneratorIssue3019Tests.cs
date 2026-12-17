using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.Helpers;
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

    // TabLLMGen (item 9): the implementation and these two tests are the ones of PR #3017, carried here unchanged so
    // the two PRs hold one TabLLMGen whichever merges first.
    private static (Matrix<double> Data, List<ColumnMetadata> Columns) CopyTable()
    {
        // 300 rows whose column 1 copies column 0 (categorical, 100 rows of each of 0, 1, 2) and column 2 is
        // Discrete 0..10.
        var random = RandomHelper.CreateSeededRandom(7);
        var data = new Matrix<double>(300, 3);
        for (int i = 0; i < 300; i++)
        {
            data[i, 0] = i % 3;
            data[i, 1] = i % 3;
            data[i, 2] = random.Next(11);
        }

        return (data, new List<ColumnMetadata>
        {
            new("a", ColumnDataType.Categorical, columnIndex: 0),
            new("b", ColumnDataType.Categorical, columnIndex: 1),
            new("n", ColumnDataType.Discrete, columnIndex: 2),
        });
    }

    private static TabLLMGenGenerator<double> SmallTabLLMGen() =>
        new(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Generative, inputSize: 3, outputSize: 3),
            new TabLLMGenOptions<double>
            {
                Seed = 42, EmbeddingDimension = 16, NumHeads = 2, NumLayers = 1, FeedForwardDimension = 32,
                BatchSize = 50, NumBins = 20, LearningRate = 1e-2, Temperature = 1.0, DropoutRate = 0.0,
                SchemaTokensPerColumn = 2,
            });

    /// <summary>
    /// TabLLMGen's Fit tokenized the rows and then ran an empty training loop, so Generate sampled from the random
    /// initial network. It now trains the causal transformer on the teacher-forced next-token cross entropy of the
    /// value tokens (GReaT, Borisov et al. 2023), whose minimizer is the data distribution: column 0 uniform over
    /// {0, 1, 2} and column 1 equal to column 0.
    /// </summary>
    [Fact(Timeout = 300000)]
    public async Task TabLlmGen_LearnsTheMarginalAndTheDependencyOnEarlierColumns()
    {
        await Task.Yield();
        var (data, columns) = CopyTable();
        var generator = SmallTabLLMGen();
        generator.Fit(data, columns, 40);
        var generated = generator.Generate(300);

        int agree = 0;
        var counts = new int[3];
        for (int i = 0; i < generated.Rows; i++)
        {
            Assert.Contains(generated[i, 0], new[] { 0.0, 1.0, 2.0 });
            counts[(int)generated[i, 0]]++;
            if (generated[i, 1] == generated[i, 0]) agree++;
        }

        foreach (int count in counts) Assert.InRange(count / 300.0, 0.2, 0.47);
        Assert.True(agree >= 0.8 * generated.Rows, $"column 1 matched column 0 in only {agree} of {generated.Rows} rows");
        for (int i = 0; i < generated.Rows; i++)
        {
            Assert.Equal(Math.Round(generated[i, 2]), generated[i, 2]);
            Assert.InRange(generated[i, 2], 0, 10);
        }
    }

    [Fact(Timeout = 300000)]
    public async Task TabLlmGen_SameSeed_GivesTheSameRows()
    {
        await Task.Yield();
        var (data, columns) = CopyTable();
        var first = SmallTabLLMGen();
        first.Fit(data, columns, 3);
        var second = SmallTabLLMGen();
        second.Fit(data, columns, 3);

        var a = first.Generate(50);
        var b = second.Generate(50);
        for (int i = 0; i < a.Rows; i++)
            for (int j = 0; j < a.Columns; j++)
                Assert.Equal(a[i, j], b[i, j]);
    }
}

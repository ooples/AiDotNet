using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNetTests.IntegrationTests.Training;

/// <summary>A generator of rows trained through the model builder.</summary>
public class RowGeneratorBuildTests
{
    private const int Rows = 60;

    // A number around 1000 and a category 0 or 1.
    private static Tensor<double> Table()
    {
        var table = new Tensor<double>(new[] { Rows, 2 });
        for (int i = 0; i < Rows; i++)
        {
            table[i, 0] = 1000 + 20 * Math.Sin(i);
            table[i, 1] = i % 3 == 0 ? 1 : 0;
        }

        return table;
    }

    private static IReadOnlyList<ColumnMetadata> Columns() => new[]
    {
        new ColumnMetadata("amount", ColumnDataType.Continuous, columnIndex: 0),
        new ColumnMetadata("kind", ColumnDataType.Categorical, new[] { "0", "1" }, columnIndex: 1),
    };

    private static TVAEGenerator<double> Generator(int epochs, IReadOnlyList<ColumnMetadata>? columns) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 2),
        new TVAEOptions<double>
        {
            Seed = 1, EncoderDimensions = new[] { 8 }, DecoderDimensions = new[] { 8 }, LatentDimension = 4,
            BatchSize = 20, VGMModes = 2, Epochs = epochs, Columns = columns,
        });

    [Fact(Timeout = 120000)]
    public async Task ABuild_FitsTheGeneratorForItsOwnEpochs_AndItMakesRows()
    {
        var table = Table();
        int epochs = 0;
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureTrainingCallback(_ => { epochs++; return true; })
            .ConfigureModel(Generator(3, Columns()))
            .ConfigureDataLoader(DataLoaders.FromTensors(table, table)).BuildAsync();

        Assert.Equal(3, epochs);
        var rows = result.GenerateSamples(25);
        Assert.Equal(25, rows.Rows);
        Assert.Equal(2, rows.Columns);
        for (int i = 0; i < rows.Rows; i++)
        {
            Assert.InRange(rows[i, 0], 800, 1200);
            Assert.Contains(rows[i, 1], new[] { 0.0, 1.0 });
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ACallback_StopsTheFitAfterItsEpoch()
    {
        var table = Table();
        int epochs = 0;
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureTrainingCallback(_ => ++epochs < 2)
            .ConfigureModel(Generator(50, Columns()))
            .ConfigureDataLoader(DataLoaders.FromTensors(table, table)).BuildAsync();

        Assert.Equal(2, epochs);
        Assert.Equal(5, result.GenerateSamples(5).Rows);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task WithoutTheRightColumns_TheBuildStops(bool tooFew)
    {
        var table = Table();
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(Generator(1, tooFew ? Columns().Take(1).ToArray() : null))
            .ConfigureDataLoader(DataLoaders.FromTensors(table, table));
        var stopped = await Assert.ThrowsAsync<InvalidOperationException>(() => builder.BuildAsync());
        Assert.Contains("Columns", stopped.Message);
    }

    [Fact]
    public void ACopyOfTheOptions_KeepsTheColumns()
    {
        var columns = Columns();
        Assert.Same(columns, new TVAEOptions<double>(new TVAEOptions<double> { Columns = columns }).Columns);
    }
}

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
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

    /// <summary>Small generators. The last epochs of the ones with phases train the networks that make the rows.</summary>
    private static ISyntheticTabularGenerator<double> Small(string kind)
    {
        var shape = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 2);
        return kind switch
        {
            "TabSyn" => new TabSynGenerator<double>(shape, new TabSynOptions<double>
            {
                Seed = 1, EncoderDimensions = new[] { 8 }, DecoderDimensions = new[] { 8 }, DiffusionMLPDimensions = new[] { 8 },
                LatentDimension = 4, DiffusionSteps = 10, TimestepEmbeddingDimension = 8, BatchSize = 30, VGMModes = 2,
                VAEEpochs = 2, DiffusionEpochs = 2, Columns = Columns(),
            }),
            "TimeGAN" => new TimeGANGenerator<double>(shape, new TimeGANOptions<double>
            {
                Seed = 1, SequenceLength = 6, HiddenDimension = 8, NumLayers = 1, BatchSize = 30, Epochs = 6, Columns = Columns(),
            }),
            "MedGAN" => new MedGANGenerator<double>(shape, new MedGANOptions<double>
            {
                Seed = 1, EmbeddingDimension = 8, GeneratorDimensions = new[] { 8, 8 }, DiscriminatorDimensions = new[] { 8 },
                BatchSize = 30, VGMModes = 2, AutoencoderPretrainEpochs = 2, Epochs = 4, Columns = Columns(),
            }),
            "MisGAN" => new MisGANGenerator<double>(shape, new MisGANOptions<double>
            {
                Seed = 1, EmbeddingDimension = 8, HiddenDimensions = new[] { 8 }, BatchSize = 30, VGMModes = 2,
                DiscriminatorSteps = 1, Epochs = 2, Columns = Columns(),
            }),
            "OCTGAN" => new OCTGANGenerator<double>(shape, new OCTGANOptions<double>
            {
                Seed = 1, EmbeddingDimension = 8, GeneratorDimensions = new[] { 8 }, DiscriminatorDimensions = new[] { 8 },
                BatchSize = 30, VGMModes = 2, Epochs = 2, Columns = Columns(),
            }),
            "TabTransformerGen" => new TabTransformerGenGenerator<double>(shape, new TabTransformerGenOptions<double>
            {
                Seed = 1, NumLayers = 1, NumHeads = 2, EmbeddingDimension = 8, FeedForwardDimension = 8, BatchSize = 30,
                VGMModes = 2, Epochs = 2, Columns = Columns(),
            }),
            "TabLLMGen" => new TabLLMGenGenerator<double>(shape, new TabLLMGenOptions<double>
            {
                Seed = 1, NumLayers = 1, NumHeads = 2, EmbeddingDimension = 8, FeedForwardDimension = 8, NumBins = 5,
                BatchSize = 30, Epochs = 2, Columns = Columns(),
            }),
            _ => throw new ArgumentOutOfRangeException(nameof(kind)),
        };
    }

    /// <summary>
    /// Epochs that only prepare for the networks that make the rows leave nothing to make rows with: the build returns,
    /// says so, and the generator does not pass for fitted. One epoch of those networks is enough to keep the result.
    /// </summary>
    [Theory(Timeout = 240000)]
    [InlineData("TabSyn", 1, false)]
    [InlineData("TabSyn", 2, false)]
    [InlineData("TabSyn", 3, true)]
    [InlineData("TimeGAN", 1, false)]
    [InlineData("TimeGAN", 4, false)]
    [InlineData("TimeGAN", 5, true)]
    [InlineData("MedGAN", 2, false)]
    [InlineData("MedGAN", 3, true)]
    public async Task AStoppedFit_IsFittedOnlyWhenItsRowMakerLearned(string kind, int stopAfter, bool fitted)
    {
        var table = Table();
        var generator = Small(kind);
        int epochs = 0;
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureTrainingCallback(_ => ++epochs < stopAfter)
            .ConfigureModel((IFullModel<double, Tensor<double>, Tensor<double>>)generator)
            .ConfigureDataLoader(DataLoaders.FromTensors(table, table)).BuildAsync();

        Assert.Equal(stopAfter, epochs);
        Assert.Equal(fitted, generator.IsFitted);
        Assert.Equal(!fitted, result.TrainingNotices.Any(notice => notice.Contains("makes no rows")));
        if (fitted) Assert.Equal(5, generator.Generate(5).Rows);
        else Assert.Throws<InvalidOperationException>(() => generator.Generate(5));
    }

    /// <summary>
    /// A plan without an epoch for the networks that make the rows completed, and rows then came from random weights. It is
    /// refused before it changes anything, so a fitted generator stays fitted.
    /// </summary>
    [Theory(Timeout = 240000)]
    [InlineData("TabSyn")]
    [InlineData("TimeGAN")]
    [InlineData("MedGAN")]
    public async Task APlanThatNeverTrainsTheRowMaker_IsRefused(string kind)
    {
        await Task.Yield();
        var table = Table().ToMatrix();
        var generator = Small(kind);
        void FitWithoutRowMaker()
        {
            if (generator is TabSynGenerator<double> tabSyn) ((TabSynOptions<double>)tabSyn.GetOptions()).DiffusionEpochs = 0;
            // MedGAN's Small() gives its first two epochs to the autoencoder; TimeGAN divides them over three phases.
            generator.Fit(table, Columns(), 2);
        }

        Assert.Throws<ArgumentException>(FitWithoutRowMaker);
        Assert.False(generator.IsFitted);

        if (generator is TabSynGenerator<double> again) ((TabSynOptions<double>)again.GetOptions()).DiffusionEpochs = 2;
        generator.Fit(table, Columns());
        var weights = ((IFullModel<double, Tensor<double>, Tensor<double>>)generator).GetParameters().ToArray();
        Assert.Throws<ArgumentException>(FitWithoutRowMaker);
        Assert.True(generator.IsFitted);
        Assert.Equal(weights, ((IFullModel<double, Tensor<double>, Tensor<double>>)generator).GetParameters().ToArray());
    }

    /// <summary>A refit replaces the networks, so a fitted generator whose refit is cancelled is not fitted any more.</summary>
    [Theory(Timeout = 240000)]
    [InlineData("TabSyn")]
    [InlineData("TimeGAN")]
    [InlineData("MedGAN")]
    [InlineData("MisGAN")]
    [InlineData("OCTGAN")]
    [InlineData("TabTransformerGen")]
    [InlineData("TabLLMGen")]
    public async Task ACancelledRefit_LeavesNoFittedGenerator(string kind)
    {
        await Task.Yield();
        var table = Table().ToMatrix();
        var generator = Small(kind);
        generator.Fit(table, Columns());
        Assert.True(generator.IsFitted);
        Assert.Equal(5, generator.Generate(5).Rows);

        using var stop = new CancellationTokenSource();
        stop.Cancel();
        using (BuildCancellation.Enter(stop.Token))
            Assert.ThrowsAny<OperationCanceledException>(() => generator.Fit(table, Columns()));
        Assert.False(generator.IsFitted);
        Assert.Throws<InvalidOperationException>(() => generator.Generate(5));

        generator.Fit(table, Columns());
        Assert.True(generator.IsFitted);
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

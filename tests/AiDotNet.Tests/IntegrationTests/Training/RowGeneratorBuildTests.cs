using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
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
            "TabDDPM" => new TabDDPMGenerator<double>(shape, new TabDDPMOptions<double>
            {
                Seed = 1, MLPDimensions = new[] { 8 }, NumTimesteps = 10, NumCategoricalDiffusionSteps = 10,
                TimestepEmbeddingDimension = 8, BatchSize = 30, Epochs = 2, Columns = Columns(),
            }),
            "FinDiff" => new FinDiffGenerator<double>(shape, new FinDiffOptions<double>
            {
                Seed = 1, MLPDimensions = new[] { 8 }, NumTimesteps = 10, TimestepEmbeddingDimension = 8, BatchSize = 30,
                VGMModes = 2, Epochs = 2, Columns = Columns(),
            }),
            "AutoDiffTab" => new AutoDiffTabGenerator<double>(shape, new AutoDiffTabOptions<double>
            {
                Seed = 1, MLPDimensions = new[] { 8 }, SearchTrials = 1, TrialEpochs = 1, TimestepEmbeddingDimension = 8,
                BatchSize = 30, VGMModes = 2, Epochs = 2, Columns = Columns(),
            }),
            "TabFlow" => new TabFlowGenerator<double>(shape, new TabFlowOptions<double>
            {
                Seed = 1, MLPDimensions = new[] { 8 }, NumSteps = 5, TimeEmbeddingDimension = 8, BatchSize = 30, VGMModes = 2,
                Epochs = 2, Columns = Columns(),
            }),
            "GOGGLE" => new GOGGLEGenerator<double>(shape, new GOGGLEOptions<double>
            {
                Seed = 1, HiddenDimension = 8, Epochs = 2, Columns = Columns(),
            }),
            "REaLTabFormer" => new REaLTabFormerGenerator<double>(shape, new REaLTabFormerOptions<double>
            {
                Seed = 1, NumLayers = 1, NumHeads = 2, EmbeddingDimension = 8, FeedForwardDimension = 8, NumBins = 5,
                BatchSize = 30, Epochs = 2, Columns = Columns(),
            }),
            _ => throw new ArgumentOutOfRangeException(nameof(kind)),
        };
    }

    /// <summary>The loss of the autoencoder reaches the callbacks and the result, one mean per epoch, and falls.</summary>
    [Fact(Timeout = 240000)]
    public async Task ATvaeBuild_ReportsTheMeanLossOfEveryEpoch()
    {
        const int epochs = 80;
        var table = Table();
        var seen = new List<TrainingProgress<double>>();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureTrainingCallback(progress => { seen.Add(progress); return true; })
            .ConfigureModel(Generator(epochs, Columns()))
            .ConfigureDataLoader(DataLoaders.FromTensors(table, table)).BuildAsync();

        var losses = TrainLosses(result.GetTrainingMetricsHistory());
        Assert.Equal(epochs, losses.Count);
        Assert.Equal(losses, seen.Select(progress => progress.Loss));
        Assert.All(seen, progress => Assert.Null(progress.NoLossReason));
        Assert.All(losses, loss => Assert.False(double.IsNaN(loss) || double.IsInfinity(loss)));
        Assert.True(losses.Skip(epochs - 10).Average() < losses.Take(10).Average(), string.Join(", ", losses));
    }

    /// <summary>Nobody has to watch the training for the result to hold its losses.</summary>
    [Fact(Timeout = 120000)]
    public async Task WithoutACallback_TheResultHoldsTheLosses()
    {
        var table = Table();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(Generator(3, Columns()))
            .ConfigureDataLoader(DataLoaders.FromTensors(table, table)).BuildAsync();

        Assert.Equal(3, TrainLosses(result.GetTrainingMetricsHistory()).Count);
    }

    [Fact(Timeout = 120000)]
    public async Task AStoppedFit_HoldsTheLossesOfTheEpochsItRan()
    {
        var table = Table();
        int epochs = 0;
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureTrainingCallback(_ => ++epochs < 2)
            .ConfigureModel(Generator(50, Columns()))
            .ConfigureDataLoader(DataLoaders.FromTensors(table, table)).BuildAsync();

        Assert.Equal(2, TrainLosses(result.GetTrainingMetricsHistory()).Count);
    }

    /// <summary>Generators that train on one objective report it.</summary>
    [Theory(Timeout = 240000)]
    [InlineData("TabDDPM")]
    [InlineData("FinDiff")]
    [InlineData("AutoDiffTab")]
    [InlineData("TabFlow")]
    [InlineData("GOGGLE")]
    [InlineData("REaLTabFormer")]
    [InlineData("TabTransformerGen")]
    [InlineData("TabLLMGen")]
    public async Task AGeneratorWithOneObjective_ReportsItsLoss(string kind)
    {
        var table = Table();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel((IFullModel<double, Tensor<double>, Tensor<double>>)Small(kind))
            .ConfigureDataLoader(DataLoaders.FromTensors(table, table)).BuildAsync();

        var losses = TrainLosses(result.GetTrainingMetricsHistory());
        Assert.Equal(2, losses.Count);
        // Every one of these objectives is above zero, so a zero would be a loss that was never read.
        Assert.All(losses, loss => Assert.True(loss > 0 && !double.IsInfinity(loss), $"loss {loss}"));
    }

    /// <summary>Competing networks and phases with different objectives have no single loss, and none is made up.</summary>
    [Theory(Timeout = 240000)]
    [InlineData("TabSyn")]
    [InlineData("TimeGAN")]
    [InlineData("MedGAN")]
    [InlineData("MisGAN")]
    [InlineData("OCTGAN")]
    public async Task AGeneratorWithoutOneLoss_SaysSo(string kind)
    {
        var table = Table();
        var seen = new List<TrainingProgress<double>>();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureTrainingCallback(progress => { seen.Add(progress); return true; })
            .ConfigureModel((IFullModel<double, Tensor<double>, Tensor<double>>)Small(kind))
            .ConfigureDataLoader(DataLoaders.FromTensors(table, table)).BuildAsync();

        Assert.NotEmpty(seen);
        Assert.All(seen, progress => Assert.False(string.IsNullOrEmpty(progress.NoLossReason)));
        Assert.All(seen, progress => Assert.False(progress.Metrics.ContainsKey("loss")));
        Assert.False(result.GetTrainingMetricsHistory()?.ContainsKey("train_loss") ?? false);
    }

    /// <summary>Reporting the losses draws no random number and changes no weight.</summary>
    [Fact(Timeout = 120000)]
    public async Task WatchingTheLosses_ChangesNoRow()
    {
        await Task.Yield();
        var table = Table().ToMatrix();
        double[] Make(bool watched)
        {
            var generator = new TVAEGenerator<double>(
                new NeuralNetworkArchitecture<double>(
                    InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 2) { RandomSeed = 5 },
                new TVAEOptions<double>
                {
                    Seed = 5, EncoderDimensions = new[] { 8 }, DecoderDimensions = new[] { 8 }, LatentDimension = 4,
                    BatchSize = 25, VGMModes = 2, Epochs = 4,
                });
            int reported = 0;
            if (watched) generator.FitWithProgress(() => generator.Fit(table, Columns()), _ => { reported++; return true; });
            else generator.Fit(table, Columns());
            Assert.Equal(watched ? 4 : 0, reported);
            var rows = generator.Generate(20);
            return Enumerable.Range(0, rows.Rows).SelectMany(i => new[] { rows[i, 0], rows[i, 1] }).ToArray();
        }

        Assert.Equal(Make(watched: false), Make(watched: true));
    }

    private static List<double> TrainLosses(Dictionary<string, List<double>>? history)
    {
        Assert.NotNull(history);
        return history is not null && history.TryGetValue("train_loss", out var losses) ? losses : new List<double>();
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
    // One epoch of its search, then two of the fit. A stop did not end the search before.
    [InlineData("AutoDiffTab", 1, false)]
    [InlineData("AutoDiffTab", 2, true)]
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

    private static object Call(object target, string method, params object[] arguments)
        => (target.GetType().GetMethod(method, BindingFlags.NonPublic | BindingFlags.Instance)
                ?? throw new InvalidOperationException($"{target.GetType().Name} has no method '{method}'."))
            .Invoke(target, arguments) ?? throw new InvalidOperationException($"{method} returned nothing.");

    private static T Field<T>(object target, string name)
        => (target.GetType().GetField(name, BindingFlags.NonPublic | BindingFlags.Instance)
                ?? throw new InvalidOperationException($"{target.GetType().Name} has no field '{name}'."))
            .GetValue(target) is T value ? value : throw new InvalidOperationException($"'{name}' is no {typeof(T).Name}.");

    /// <summary>
    /// The search compares its trials by their mean loss over the rows. It read the loss of the last eager step, which a
    /// compiled step does not set, so every trial after such a step had the same loss and the first one won.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task TheSearchOfAutoDiffTab_ComparesTheMeanLossOfItsTrials()
    {
        await Task.Yield();
        var table = Table().ToMatrix();
        var generator = (AutoDiffTabGenerator<double>)Small("AutoDiffTab");
        generator.Fit(table, Columns());
        var encoded = Field<TabularDataTransformer<double>>(generator, "_transformer").Transform(table);

        object best = Call(generator, "SearchConfigurations", encoded, 2, CancellationToken.None);
        double loss = best.GetType().GetProperty("Loss")?.GetValue(best) is double value ? value : double.NaN;
        Assert.InRange(loss, 1e-6, 1e6);
        // One trial of one epoch: the last row's loss alone is not the mean of all sixty.
        Assert.NotEqual(generator.GetLastLoss(), loss);

        // Sixty rows in batches of thirty: the trial's loss is the two batches' summed losses over all sixty rows. Keeping
        // only the last batch, or averaging the two batch sums, gives another number.
        var batches = Field<List<double>>(generator, "_trialBatchLosses");
        Assert.Equal(2, batches.Count);
        Assert.NotEqual(batches[0], batches[1]);
        Assert.Equal((batches[0] + batches[1]) / table.Rows, loss, 12);
        Assert.NotEqual(batches[1] / table.Rows, loss);
    }

    /// <summary>The search of AutoDiffTab is part of the fit: its epochs are counted and come first.</summary>
    [Fact(Timeout = 120000)]
    public async Task TheSearchOfAutoDiffTab_ReportsItsEpochs()
    {
        await Task.Yield();
        var generator = (AutoDiffTabGenerator<double>)Small("AutoDiffTab");
        var seen = new List<TrainingProgress<double>>();
        generator.FitWithProgress(() => generator.Fit(Table().ToMatrix(), Columns()), progress => { seen.Add(progress); return true; });

        Assert.Equal(new[] { 0, 1, 2 }, seen.Select(progress => progress.Epoch));
        Assert.All(seen, progress => Assert.Equal(3, progress.TotalEpochs));
        // The trials are other networks with other noise, so only the fit itself has a loss to follow.
        Assert.Equal(new[] { false, true, true }, seen.Select(progress => progress.NoLossReason is null));
    }

    [Fact(Timeout = 120000)]
    public async Task ACancelledSearchOfAutoDiffTab_EndsFitAsync()
    {
        var generator = (AutoDiffTabGenerator<double>)Small("AutoDiffTab");
        ((AutoDiffTabOptions<double>)generator.GetOptions()).TrialEpochs = 100_000;
        using var stop = new CancellationTokenSource(TimeSpan.FromSeconds(2));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => generator.FitAsync(Table().ToMatrix(), Columns(), ct: stop.Token));
        Assert.False(generator.IsFitted);
    }

    /// <summary>
    /// TabSyn with the published 1000 steps after one epoch each. Its network answered with the noise itself, on codes as
    /// they were, and the codes grew about a thousandfold on the way: the decoder's tanh was then exactly 1 or -1, and all
    /// rows of a kind had the same amount.
    /// </summary>
    [Theory(Timeout = 240000)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public async Task ABarelyTrainedTabSyn_StillMakesDifferentRows(int seed)
    {
        await Task.Yield();
        var generator = NewTabSyn(seed);
        generator.Fit(Table().ToMatrix(), Columns(), 1);

        const int made = 12;
        var rows = generator.Generate(made);
        Assert.Equal(made, Enumerable.Range(0, made).Select(i => rows[i, 0]).Distinct().Count());
    }

    /// <summary>
    /// The factors against Karras et al. 2022, Table 1, written out in the paper's own terms: x = y + s n with s = b / a,
    /// the network sees c_in x and learns (y - c_skip x) / c_out, and the noise found from that answer is the one added.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task TabSyn_ScalesItsCodesAsThePaperDoes()
    {
        await Task.Yield();
        var generator = NewTabSyn(1);
        generator.Fit(Table().ToMatrix(), Columns(), 1);
        var clean = new Vector<double>(new[] { 0.4, -0.7, 0.1, 0.9 });
        var noise = new Vector<double>(new[] { 1.2, 0.3, -0.8, -1.5 });
        double product = 1;
        for (int t = 0; t < 1000; t++)
        {
            product *= 1 - (1e-4 + (0.02 - 1e-4) * t / 999);
            if (t % 333 != 0) continue;
            double a = Math.Sqrt(product), s = Math.Sqrt(1 - product) / a, data = 0.5;
            double skip = data * data / (s * s + data * data), result = s * data / Math.Sqrt(s * s + data * data);
            double scale = 1 / Math.Sqrt(s * s + data * data);
            var noisy = new Vector<double>(clean.Length);
            for (int i = 0; i < clean.Length; i++) noisy[i] = a * (clean[i] + s * noise[i]);

            var input = (Vector<double>)Call(generator, "NetworkInput", noisy, t);
            var target = (Vector<double>)Call(generator, "NetworkTarget", clean, noise, t);
            var found = (Vector<double>)Call(generator, "NoiseFromAnswer", noisy, target, t);
            for (int i = 0; i < clean.Length; i++)
            {
                double x = clean[i] + s * noise[i];
                Assert.Equal(scale * x, input[i], 8);
                Assert.Equal((clean[i] - skip * x) / result, target[i], 8);
                Assert.Equal(noise[i], found[i], 8);
            }
        }
    }

    /// <summary>The shift and scale of the codes travel with a saved model.</summary>
    [Fact(Timeout = 240000)]
    public async Task ASavedTabSyn_KeepsTheScaleOfItsCodes()
    {
        await Task.Yield();
        var generator = NewTabSyn(1);
        generator.Fit(Table().ToMatrix(), Columns(), 1);
        var restored = NewTabSyn(1);
        restored.Deserialize(generator.Serialize());
        Assert.Equal(Field<double[]>(generator, "_latentMeans"), Field<double[]>(restored, "_latentMeans"));
        Assert.Equal(Field<double>(generator, "_latentScale"), Field<double>(restored, "_latentScale"));
    }

    private static TabSynGenerator<double> NewTabSyn(int seed) => new(
        new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 2) { RandomSeed = seed },
        new TabSynOptions<double>
        {
            Seed = seed, EncoderDimensions = new[] { 32 }, DecoderDimensions = new[] { 32 }, DiffusionMLPDimensions = new[] { 32 },
            LatentDimension = 4, TimestepEmbeddingDimension = 8, VGMModes = 2, DiffusionEpochs = 1,
        });

    /// <summary>
    /// With every weight zero the answers are the biases of the last layers, so the made-up rows have to follow exactly
    /// those probabilities: three quarters of the first kind. Taking the likeliest kind made every row the same.
    /// </summary>
    [Fact(Timeout = 240000)]
    public async Task TabTransformerGen_DrawsFromWhatItPredicts()
    {
        await Task.Yield();
        var generator = (TabTransformerGenGenerator<double>)Small("TabTransformerGen");
        generator.Fit(Table().ToMatrix(), Columns(), 1);
        foreach (var layer in generator.Layers) layer.SetParameters(new Vector<double>(layer.GetParameters().Length));
        var kindDecoder = generator.Layers[generator.Layers.Count - 1];
        var weights = new Vector<double>(kindDecoder.GetParameters().Length);
        weights[weights.Length - 2] = 0.75;
        weights[weights.Length - 1] = 0.25;
        kindDecoder.SetParameters(weights);

        const int made = 2000;
        var rows = generator.Generate(made);
        double first = Enumerable.Range(0, made).Count(i => rows[i, 1] == 0) / (double)made;
        // Five standard deviations of a share of 0.75 in 2000 draws.
        Assert.InRange(first, 0.70, 0.80);
        // Numbers spread around the prediction as far as the training values did.
        Assert.True(Enumerable.Range(0, made).Select(i => Math.Round(rows[i, 0], 6)).Distinct().Count() > made / 2);
    }

    /// <summary>Two columns that always agree in the data agree in the made-up rows, and both values keep occurring.</summary>
    [Fact(Timeout = 240000)]
    public async Task TabTransformerGen_KeepsColumnsThatBelongTogether()
    {
        await Task.Yield();
        var table = new Matrix<double>(100, 2);
        for (int i = 0; i < table.Rows; i++) table[i, 0] = table[i, 1] = i % 2;
        var columns = new[]
        {
            new ColumnMetadata("left", ColumnDataType.Categorical, new[] { "0", "1" }, columnIndex: 0),
            new ColumnMetadata("right", ColumnDataType.Categorical, new[] { "0", "1" }, columnIndex: 1),
        };
        var generator = (TabTransformerGenGenerator<double>)Small("TabTransformerGen");
        generator.Fit(table, columns, 40);

        const int made = 400;
        var rows = generator.Generate(made);
        Assert.InRange(Enumerable.Range(0, made).Count(i => rows[i, 0] == rows[i, 1]) / (double)made, 0.8, 1);
        Assert.InRange(Enumerable.Range(0, made).Count(i => rows[i, 0] == 1) / (double)made, 0.25, 0.75);
    }

    /// <summary>
    /// Two number columns that are equal in the data. Once one is drawn the other is predicted from it, so it gets the
    /// small spread left given that column, not the spread measured over all contexts; the made-up pairs stay close.
    /// </summary>
    [Fact(Timeout = 240000)]
    public async Task TabTransformerGen_KeepsNumbersThatAgreeClose()
    {
        await Task.Yield();
        var table = new Matrix<double>(120, 2);
        for (int i = 0; i < table.Rows; i++) table[i, 0] = table[i, 1] = (i * 37 % 120) / 12.0;
        var columns = new[]
        {
            new ColumnMetadata("left", ColumnDataType.Continuous, columnIndex: 0),
            new ColumnMetadata("right", ColumnDataType.Continuous, columnIndex: 1),
        };
        var generator = new TabTransformerGenGenerator<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 2),
            new TabTransformerGenOptions<double>
            {
                Seed = 1, NumLayers = 1, NumHeads = 2, EmbeddingDimension = 16, FeedForwardDimension = 32, BatchSize = 30,
                VGMModes = 1, DropoutRate = 0, LearningRate = 5e-3, Columns = columns,
            });
        generator.Fit(table, columns, 300);

        var spreadGiven = typeof(TabTransformerGenGenerator<double>).GetMethod("SpreadGiven", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new InvalidOperationException("TabTransformerGen has no SpreadGiven.");
        double Spread(int column, bool otherKnown)
        {
            var known = new bool[2];
            known[1 - column] = otherKnown;
            return spreadGiven.Invoke(generator, new object[] { column, known }) is double value ? value : double.NaN;
        }

        for (int column = 0; column < 2; column++)
        {
            Assert.True(Spread(column, otherKnown: true) < 0.5 * Spread(column, otherKnown: false),
                $"Column {column}: spread {Spread(column, true)} with the other known, {Spread(column, false)} without.");
        }

        const int made = 400;
        var rows = generator.Generate(made);
        double together = Enumerable.Range(0, made).Average(i => Math.Abs(rows[i, 0] - rows[i, 1]));
        double apart = Enumerable.Range(0, made).Average(i => Math.Abs(rows[i, 0] - rows[(i + made / 2) % made, 1]));
        Assert.True(together < 0.5 * apart, $"Pairs differ by {together} on average; unrelated rows by {apart}.");
    }

    /// <summary>
    /// EnforcePositive keeps a column that is never below zero that way, and nothing else. It mirrored the encoded values,
    /// which are distances to a mean, so no made-up number was ever below average.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task EnforcePositive_OnlyRaisesValuesBelowZero()
    {
        await Task.Yield();
        var table = new Matrix<double>(Rows, 2);
        for (int i = 0; i < Rows; i++)
        {
            table[i, 0] = i % 20;
            table[i, 1] = i % 20 - 100;
        }
        var generator = new FinDiffGenerator<double>(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 2),
            new FinDiffOptions<double>
            {
                Seed = 1, MLPDimensions = new[] { 8 }, NumTimesteps = 10, TimestepEmbeddingDimension = 8, BatchSize = 30,
                VGMModes = 1, EnforcePositive = true,
            });
        generator.Fit(table, new[]
        {
            new ColumnMetadata("price", ColumnDataType.Continuous, columnIndex: 0),
            new ColumnMetadata("change", ColumnDataType.Continuous, columnIndex: 1),
        }, 2);

        var rows = generator.Generate(200);
        var prices = Enumerable.Range(0, rows.Rows).Select(i => rows[i, 0]).ToArray();
        Assert.All(prices, price => Assert.True(price >= 0, $"price {price}"));
        Assert.Contains(prices, price => price < 9);
        Assert.Contains(Enumerable.Range(0, rows.Rows), i => rows[i, 1] < -91);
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

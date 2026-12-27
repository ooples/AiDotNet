using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Optimization;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.SyntheticData;

/// <summary>
/// The fused (compiled) training step must update every tensor the eager step updates. TabDDPM keeps its timestep
/// projection and both output heads outside <c>Layers</c>; the fused path compiled with only
/// <c>CollectParameters(Layers)</c>, so those three layers were constants in the plan and never trained on the GPU
/// path (measured: max weight change 0 over a batch, while the eager step moved them by 0.02-0.05).
/// </summary>
[Collection("DirectGpuSerial")]
public class FusedTrainableSetTests
{
    private static readonly string[] AuxFields = { "_timestepProjection", "_numericalOutputHead", "_categoricalOutputHead" };
    private readonly ITestOutputHelper _out;
    public FusedTrainableSetTests(ITestOutputHelper output) => _out = output;

    [Fact]
    public void TabDDPM_eager_step_updates_every_layer()
    {
        // Compilation off, so this exercises the eager DenoiserForwardTensors / BackwardAndStepOnPrecomputedLoss
        // path whatever engine or codec setting the process happens to carry (the fused plan also commits on CPU).
        var codec = TensorCodecOptions.Current;
        bool saved = codec.EnableCompilation;
        codec.EnableCompilation = false;
        try { AssertEveryLayerTrains(fused: false); }
        finally { codec.EnableCompilation = saved; }
    }

    [SkippableFact]
    public void TabDDPM_fused_step_updates_every_layer_the_eager_step_does()
    {
        DirectGpuTensorEngine? gpu = null;
        try { gpu = new DirectGpuTensorEngine(); } catch (System.Exception bestEffortError) { System.Diagnostics.Trace.TraceWarning($"FusedTrainableSetTests: a best-effort step failed ({bestEffortError.GetType().Name}: {bestEffortError.Message})"); }
        Skip.IfNot(gpu is not null && gpu.SupportsGpu, "The fused multi-slot path needs a GPU engine.");
        var prior = AiDotNetEngine.Current;
        var codec = TensorCodecOptions.Current;
        bool saved = codec.EnableCompilation;
        AiDotNetEngine.Current = gpu;
        codec.EnableCompilation = true;
        try { AssertEveryLayerTrains(fused: true); }
        finally
        {
            codec.EnableCompilation = saved;
            AiDotNetEngine.Current = prior;
            gpu.Dispose();
        }
    }

    /// <summary>
    /// Every row is learned in every epoch, also the rows after the last full batch: with a step per row, 60 rows in
    /// batches of 25 are 60 steps, not 50. The reference loaders keep the smaller last batch (tab-ddpm's FastTensorDataLoader, and TabSyn's
    /// DataLoader without drop_last).
    /// </summary>
    [Theory]
    [InlineData("TabDDPM")]
    [InlineData("TabFlow")]
    [InlineData("TabSyn")]
    [InlineData("TabTransformerGen")]
    [InlineData("FinDiff")]
    public void EveryRow_IsLearnedInEveryEpoch(string kind)
    {
        var generator = Small(kind);
        var (data, columns) = Table();

        // The eager step counts itself on the optimizer; a compiled plan would not. The setting belongs to this thread.
        var codec = TensorCodecOptions.Current;
        bool saved = codec.EnableCompilation;
        codec.EnableCompilation = false;
        try { generator.Fit(data, columns, Epochs); }
        finally { codec.EnableCompilation = saved; }

        var optimizer = Assert.IsAssignableFrom<AiDotNet.Optimizers.GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
            generator.GetType().GetField("_optimizer", BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(generator));
        // TabTransformerGen takes one step per batch: two of 25 rows and one with the 10 that are left.
        // TabSyn trains its autoencoder first and then its diffusion network, each for these epochs.
        int stepsPerEpoch = kind switch { "TabTransformerGen" => 3, "TabSyn" => 2 * TableRows, _ => TableRows };
        Assert.Equal(stepsPerEpoch * Epochs, optimizer.TapeStepCount);
    }

    /// <summary>FitAsync has its own loop, and learns the same rows in the same order as Fit.</summary>
    [Theory]
    [InlineData("TabDDPM")]
    [InlineData("TabFlow")]
    [InlineData("TabSyn")]
    [InlineData("FinDiff")]
    public async System.Threading.Tasks.Task FitAsync_LearnsTheSameRowsAsFit(string kind)
    {
        var (data, columns) = Table();
        var fitted = Small(kind);
        fitted.Fit(data, columns, Epochs);
        var fittedAsync = Small(kind);
        await fittedAsync.FitAsync(data, columns, Epochs);
        var expected = fitted.Generate(10);
        var actual = fittedAsync.Generate(10);
        for (int i = 0; i < expected.Rows; i++)
            for (int j = 0; j < expected.Columns; j++)
                Assert.Equal(expected[i, j], actual[i, j], 6);
    }

    private const int TableRows = 60;
    private const int Epochs = 2;

    private static ISyntheticTabularGenerator<double> Small(string kind)
    {
        var shape = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 2) { RandomSeed = 5 };
        return kind switch
        {
            "TabDDPM" => new TabDDPMGenerator<double>(shape, new TabDDPMOptions<double>
            {
                Seed = 1, MLPDimensions = [8], NumTimesteps = 10, NumCategoricalDiffusionSteps = 10,
                TimestepEmbeddingDimension = 8, BatchSize = 25,
            }),
            "TabFlow" => new TabFlowGenerator<double>(shape, new TabFlowOptions<double>
            {
                Seed = 1, MLPDimensions = [8], NumSteps = 5, TimeEmbeddingDimension = 8, BatchSize = 25, VGMModes = 2,
            }),
            "TabSyn" => new TabSynGenerator<double>(shape, new TabSynOptions<double>
            {
                Seed = 1, EncoderDimensions = [8], DecoderDimensions = [8], DiffusionMLPDimensions = [8], LatentDimension = 4,
                DiffusionSteps = 10, TimestepEmbeddingDimension = 8, BatchSize = 25, VGMModes = 2, DiffusionEpochs = Epochs,
            }),
            "TabTransformerGen" => new TabTransformerGenGenerator<double>(shape, new TabTransformerGenOptions<double>
            {
                Seed = 1, NumLayers = 1, NumHeads = 2, EmbeddingDimension = 8, FeedForwardDimension = 8, BatchSize = 25,
                VGMModes = 2,
            }),
            _ => new FinDiffGenerator<double>(shape, new FinDiffOptions<double>
            {
                Seed = 1, MLPDimensions = [8], NumTimesteps = 10, TimestepEmbeddingDimension = 8, BatchSize = 25, VGMModes = 2,
            }),
        };
    }

    private static (Matrix<double> Data, ColumnMetadata[] Columns) Table()
    {
        var data = new Matrix<double>(TableRows, 2);
        for (int i = 0; i < TableRows; i++)
        {
            data[i, 0] = 1000 + 20 * Math.Sin(i);
            data[i, 1] = i % 3 == 0 ? 1 : 0;
        }

        return (data, new[]
        {
            new ColumnMetadata("amount", ColumnDataType.Continuous, columnIndex: 0),
            new ColumnMetadata("kind", ColumnDataType.Categorical, new[] { "0", "1" }, columnIndex: 1),
        });
    }

    private void AssertEveryLayerTrains(bool fused)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(7);
        var data = new Matrix<float>(60, 5);
        for (int i = 0; i < 60; i++)
        {
            data[i, 0] = (float)(50 + 10 * random.NextDouble());
            data[i, 1] = (float)(100 + 20 * random.NextDouble());
            data[i, 2] = (float)random.NextDouble();
            data[i, 3] = random.Next(3);
            data[i, 4] = random.Next(2);
        }
        var columns = new List<ColumnMetadata>
        {
            new("F1", ColumnDataType.Continuous, columnIndex: 0),
            new("F2", ColumnDataType.Continuous, columnIndex: 1),
            new("F3", ColumnDataType.Continuous, columnIndex: 2),
            new("C1", ColumnDataType.Categorical, new[] { "A", "B", "C" }, columnIndex: 3),
            new("C2", ColumnDataType.Categorical, new[] { "Y", "N" }, columnIndex: 4),
        };
        var generator = new TabDDPMGenerator<float>(new NeuralNetworkArchitecture<float>(5, 5, NetworkComplexity.Simple),
            new TabDDPMOptions<float> { Seed = 3, MLPDimensions = [32, 32], NumTimesteps = 10, BatchSize = 20 });
        generator.Fit(data, columns, 1);   // builds the layers for the data's actual widths

        // Fit rebuilds its layers, so compare ONE training call on the fitted model: TrainBatch over its own data.
        var flags = BindingFlags.NonPublic | BindingFlags.Instance;
        var type = typeof(TabDDPMGenerator<float>);
        var layers = AuxFields.Select(f => (name: f, layer: (type.GetField(f, flags)
                    ?? throw new InvalidOperationException($"TabDDPMGenerator has no field '{f}'."))
                .GetValue(generator) as ILayer<float>
                ?? throw new InvalidOperationException($"TabDDPMGenerator field '{f}' is not a layer.")))
            .Concat(generator.Layers.Select((l, i) => (name: $"Layers[{i}]", layer: l)))
            .ToArray();
        var before = layers.Select(x => x.layer.GetParameters().ToArray()).ToArray();

        var prepared = (type.GetMethod("PreprocessData", flags) ?? throw new InvalidOperationException("type.GetMethod(\"PreprocessData\", flags) is null where it is required."))
            .Invoke(generator, new[] { data, (type.GetField("_columns", flags) ?? throw new InvalidOperationException("type.GetField(\"_columns\", flags) is null where it is required.")).GetValue(generator) });
        generator.SetTrainingMode(true);
        long fusedStepsBefore = FusedOptimizerStepCount(generator);
        (type.GetMethod("TrainBatch", flags) ?? throw new InvalidOperationException("type.GetMethod(\"TrainBatch\", flags) is null where it is required.")).Invoke(generator, new object[]
        {
            PreparedItem(prepared, "Item1"),
            PreparedItem(prepared, "Item2"),
            0, 60, 0.001f,
        });

        // The weight checks below pass on either path, so first prove which one THIS call took.
        long fusedStepsAfter = FusedOptimizerStepCount(generator);
        if (fused)
        {
            Assert.True(fusedStepsAfter > fusedStepsBefore,
                $"TrainBatch did not advance the retained fused plan (optimizer step {fusedStepsBefore} -> {fusedStepsAfter}); "
                + "it fell back to the eager step, so the fused trainable set was not exercised.");
        }
        else
        {
            Assert.True(fusedStepsAfter == fusedStepsBefore,
                $"TrainBatch advanced a fused plan (optimizer step {fusedStepsBefore} -> {fusedStepsAfter}) with compilation "
                + "off, so the eager step was not the one exercised.");
        }

        for (int i = 0; i < layers.Length; i++)
        {
            var after = layers[i].layer.GetParameters().ToArray();
            double change = before[i].Zip(after, (a, b) => Math.Abs(a - b)).DefaultIfEmpty(0).Max();
            _out.WriteLine($"[{(fused ? "fused" : "eager")}] {layers[i].name}: max change {change:G4}");
            Assert.True(change > 0, $"{(fused ? "fused" : "eager")} step left {layers[i].name} untrained");
        }
    }

    /// <summary>The retained fused plan's optimizer step count, or -1 when no fused step or plan exists.</summary>
    // PreprocessData returns a value tuple; TrainBatch takes its two items.
    private static object PreparedItem(object? prepared, string item)
    {
        if (prepared is null)
            throw new InvalidOperationException("PreprocessData returned null.");
        var field = prepared.GetType().GetField(item)
            ?? throw new InvalidOperationException($"PreprocessData's result has no '{item}'.");
        return field.GetValue(prepared)
            ?? throw new InvalidOperationException($"PreprocessData's '{item}' is null.");
    }

    private static long FusedOptimizerStepCount(TabDDPMGenerator<float> generator)
    {
        var flags = BindingFlags.NonPublic | BindingFlags.Instance;
        // The steps the generator's retained multi-slot step has run on the fused plan (-1 before it exists).
        var step = typeof(TabDDPMGenerator<float>).GetField("_fusedMultiSlotStep", flags)?.GetValue(generator)
            as AiDotNet.Training.MultiSlotFusedStep<float>;
        return step is null ? -1 : step.FusedStepCount;
    }
}

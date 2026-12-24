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
/// The fused (compiled) training step must update every tensor the eager step updates. TabDDPM once kept
/// three layers outside <c>Layers</c>; the fused path compiled without them, so they never trained on the GPU path.
/// </summary>
[Collection("DirectGpuSerial")]
public class FusedTrainableSetTests
{
    private readonly ITestOutputHelper _out;
    public FusedTrainableSetTests(ITestOutputHelper output) => _out = output;

    [Fact]
    public void TabDDPM_eager_step_updates_every_layer()
    {
        // Compilation off, so this exercises the eager BackwardAndStepOnPrecomputedLoss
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

        // Fit rebuilds its layers, so compare one training step on the fitted model.
        var process = generator.Process;
        var numbers = new Tensor<float>(new[] { 20, process.NumberCount });
        var codes = new Tensor<float>(new[] { 20, process.CategoryWidth });
        for (int i = 0; i < 20; i++)
        {
            for (int j = 0; j < process.NumberCount; j++) numbers[i, j] = (float)(random.NextDouble() * 2 - 1);
            codes[i, i % 3] = 1f;
            codes[i, 3 + i % 2] = 1f;
        }
        var batch = process.Draw(numbers, codes, Enumerable.Repeat(1.0 / 20, 20).ToArray(), 0.0, random);
        var tensors = generator.Layers.OfType<ITrainableLayer<float>>().SelectMany(layer => layer.GetTrainableParameters()).ToArray();
        Assert.Equal(12, tensors.Length);   // Six linear layers.
        var before = tensors.Select(tensor => tensor.ToArray()).ToArray();
        generator.SetTrainingMode(true);
        long fusedStepsBefore = FusedOptimizerStepCount(generator);
        generator.TrainStep(batch, null);

        // The weight checks below pass on either path, so first prove which one this call took.
        long fusedStepsAfter = FusedOptimizerStepCount(generator);
        Assert.True(fused ? fusedStepsAfter > fusedStepsBefore : fusedStepsAfter == fusedStepsBefore,
            $"The step took the wrong path (fused steps {fusedStepsBefore} -> {fusedStepsAfter}, expected fused: {fused}).");
        for (int i = 0; i < tensors.Length; i++)
        {
            double change = before[i].Zip(tensors[i].ToArray(), (a, b) => (double)Math.Abs(a - b)).Max();
            _out.WriteLine($"[{(fused ? "fused" : "eager")}] tensor {i}: max change {change:G4}");
            Assert.True(change > 0, $"The {(fused ? "fused" : "eager")} step left tensor {i} untrained.");
        }
    }

    /// <summary>The retained fused plan's optimizer step count, or -1 when no fused step or plan exists.</summary>
    private static long FusedOptimizerStepCount(TabDDPMGenerator<float> generator)
    {
        var flags = BindingFlags.NonPublic | BindingFlags.Instance;
        // The steps the generator's retained multi-slot step has run on the fused plan (-1 before it exists).
        var step = typeof(TabDDPMGenerator<float>).GetField("_fusedMultiSlotStep", flags)?.GetValue(generator)
            as AiDotNet.Training.MultiSlotFusedStep<float>;
        return step is null ? -1 : step.FusedStepCount;
    }
}

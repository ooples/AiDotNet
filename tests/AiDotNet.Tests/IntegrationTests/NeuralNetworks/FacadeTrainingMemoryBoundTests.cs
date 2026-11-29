// GC.GetTotalAllocatedBytes does not exist on net471, which this project also builds.
#if NET8_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>Runs alone: the bounds below read process-wide allocation and heap counters.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class FacadeTrainingMemoryCollection
{
    public const string Name = "FacadeTrainingMemory";
}

/// <summary>
/// A neural network trained through <c>new AiModelBuilder&lt;...&gt;().BuildAsync()</c> runs in bounded memory: once
/// warm, more training steps allocate no fresh large-object-heap buffers for their activations and gradients, and keep
/// no more memory alive. The step's activations are large enough (256 KB) to take the pooled-result path, so a step
/// that stopped recycling them, or that kept them past the step, fails here.
/// </summary>
[Collection(FacadeTrainingMemoryCollection.Name)]
public sealed class FacadeTrainingMemoryBoundTests
{
    private const int Inputs = 256, Hidden = 512, Classes = 10, Samples = 512, Batch = 128;

    private readonly ITestOutputHelper _output;
    public FacadeTrainingMemoryBoundTests(ITestOutputHelper output) => _output = output;

    private static (Tensor<float> x, Tensor<float> y) Data()
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(20261127);
        var x = new Tensor<float>(new[] { Samples, Inputs });
        var y = new Tensor<float>(new[] { Samples, Classes });
        for (int n = 0; n < Samples; n++)
        {
            int c = n % Classes;
            for (int d = 0; d < Inputs; d++) x[n, d] = (float)(rng.NextDouble() - 0.5 + (d % Classes == c ? 1.0 : 0.0));
            y[n, c] = 1f;
        }
        return (x, y);
    }

    private static NeuralNetwork<float> Mlp()
    {
        var layers = new List<ILayer<float>>
        {
            new FullyConnectedLayer<float>(Inputs, Hidden, new ReLUActivation<float>()),
            new FullyConnectedLayer<float>(Hidden, Hidden, new ReLUActivation<float>()),
            new FullyConnectedLayer<float>(Hidden, Classes, new SoftmaxActivation<float>()),
        };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Medium,
            inputSize: Inputs,
            outputSize: Classes,
            layers: layers)
        {
            RandomSeed = 7,
        };
        return new NeuralNetwork<float>(architecture);
    }

    // Exposes how many iterations actually ran, so a run cut short cannot pass as a longer one.
    private sealed class CountingAdam : AdamOptimizer<float, Tensor<float>, Tensor<float>>
    {
        public CountingAdam(AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> options) : base(null, options) { }

        public int IterationsRun => IterationHistoryList.Count;
    }

    // Allocated bytes, gen-2 collections and live heap after training for `iterations` optimizer iterations.
    private static async Task<(long Allocated, int Gen2, long LiveAfter)> Train(int iterations)
    {
        var (x, y) = Data();
        var model = Mlp();
        var adam = new CountingAdam(
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 1e-3,
                MaxIterations = iterations,
                BatchSize = Batch,
                // Every configured iteration runs: no early stop, no convergence stop.
                UseEarlyStopping = false,
                Tolerance = 0,
            });
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        long before = GC.GetTotalAllocatedBytes(precise: true);
        int gen2 = GC.CollectionCount(2);
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(adam)
            .ConfigureLossFunction(new CategoricalCrossEntropyLoss<float>())
            .ConfigureDataLoader(new InMemoryDataLoader<float, Tensor<float>, Tensor<float>>(x, y))
            .BuildAsync();
        long allocated = GC.GetTotalAllocatedBytes(precise: true) - before;
        int collections = GC.CollectionCount(2) - gen2;
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        long live = GC.GetTotalMemory(forceFullCollection: true);
        GC.KeepAlive(result);
        Assert.Equal(iterations, adam.IterationsRun);
        return (allocated, collections, live);
    }

    [Fact(Timeout = 600_000)]
    public async Task MoreTrainingSteps_AllocateNoFreshLargeBuffers_AndKeepNoMoreMemory()
    {
        // The optimizer releases its model cache (one evaluation snapshot per entry) as the run ends, so how far a run
        // filled it does not show in the memory kept afterwards.
        const int Short = 12, Long = 32;
        int stepsPerIteration = Samples / Batch;
        await Train(Short);   // warm: JIT, kernel plans, caches
        var shortRun = await Train(Short);
        var longRun = await Train(Long);

        int extraSteps = (Long - Short) * stepsPerIteration;
        long perStep = (longRun.Allocated - shortRun.Allocated) / extraSteps;
        _output.WriteLine($"short: {shortRun.Allocated >> 10} KB, gen2 {shortRun.Gen2}, live {shortRun.LiveAfter >> 20} MB");
        _output.WriteLine($"long:  {longRun.Allocated >> 10} KB, gen2 {longRun.Gen2}, live {longRun.LiveAfter >> 20} MB");
        _output.WriteLine($"per extra step: {perStep} B");

        // One step's activations and gradients are several 256 KB buffers; a step that allocated even one of them
        // fresh would exceed this. What is left is small per-step bookkeeping.
        const long ActivationBytes = (long)Batch * Hidden * sizeof(float);
        Assert.True(perStep < ActivationBytes,
            $"each extra training step allocated {perStep} B, at least one {ActivationBytes} B activation buffer: " +
            "the step's large buffers are not being recycled");
        // More steps keep no more alive: nothing accumulates across steps.
        Assert.True(longRun.LiveAfter - shortRun.LiveAfter < 4 * ActivationBytes,
            $"{extraSteps} more steps left {(longRun.LiveAfter - shortRun.LiveAfter) >> 10} KB more live memory");
        Assert.True(longRun.Gen2 <= shortRun.Gen2 + 1,
            $"{extraSteps} more steps ran {longRun.Gen2 - shortRun.Gen2} more gen-2 collections");
    }
}
#endif

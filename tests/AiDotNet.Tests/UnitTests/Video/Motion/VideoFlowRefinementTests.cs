using System;
using System.Linq;
using AiDotNet.Configuration;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Motion;
using AiDotNet.Video.Options;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Video.Motion;

[Collection("FusedTrainingSerial")]
public sealed class VideoFlowRefinementTests
{
    [Fact]
    public void FirstCompiledStepKeepsAnIndependentPredictionArenaActive()
    {
        // A training trace and a simultaneous prediction used to share a process-wide
        // allocation flag. Hold the training scope for the whole independent rent.
        bool previous = TensorPool.ForceFreshAllocations;
        bool predictionFresh = true;
        long peak = 0;
        Exception? failure = null;
        using (AiDotNet.Training.CompiledTapeTrainingStep<float>.EnterFirstCompiledStepAllocation(true))
        {
            Assert.True(TensorPool.ForceFreshAllocations);
            var prediction = new System.Threading.Thread(() =>
            {
                try
                {
                    predictionFresh = TensorPool.ForceFreshAllocations;
                    using var arena = TensorArena.Create();
                    using var scratch = TensorAllocator.Rent<float>(new[] { 1, 8, 8, 8 });
                    peak = arena.PeakBackingBytes;
                }
                catch (Exception error)
                {
                    failure = error;
                }
            });
            prediction.Start();
            prediction.Join();
            Assert.True(TensorPool.ForceFreshAllocations);
        }
        Assert.Null(failure);
        Assert.Equal(previous, TensorPool.ForceFreshAllocations);
        Assert.False(predictionFresh);
        Assert.True(peak > 0);
    }

    // Keep the same type, graph, optimizer settings and seed on both sides. Only the
    // lifetime of the compiled CPU workspace changes.
    private sealed class LifetimeProbe(bool release) : VideoFlow<float>(
        new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputDepth: 6, inputHeight: 64, inputWidth: 64, outputSize: 2 * 64 * 64) { RandomSeed = 153 },
        new VideoFlowOptions { NumFeatures = 8, NumIterations = 2, Seed = 153 })
    {
        internal override bool ReleaseCpuTrainingWorkspaceAfterFit => release && base.ReleaseCpuTrainingWorkspaceAfterFit;
    }

    [Fact]
    public async System.Threading.Tasks.Task ReleasingTheIdlePlanPreservesAdamWAndExactCompiledContinuation()
    {
        var outside = AiDotNetEngine.Current;
        var random = new Random(153);
        using var input = new Tensor<float>(Enumerable.Range(0, 2 * 6 * 64 * 64).Select(_ => (float)random.Next(256)).ToArray(), new[] { 2, 6, 64, 64 });
        using var target = new Tensor<float>(Enumerable.Range(0, 2 * 2 * 64 * 64).Select(_ => (float)random.NextDouble()).ToArray(), new[] { 2, 2, 64, 64 });

        async System.Threading.Tasks.Task<(float[] Weights, byte[] First, byte[] Last)> Run(bool release)
        {
            using var model = new LifetimeProbe(release);
            var optimizer = Assert.IsType<AiDotNet.Optimizers.AdamWOptimizer<float, Tensor<float>, Tensor<float>>>(model.ResolveTrainingOptimizer());
            optimizer.GetOptions().MaxIterations = 2;
            var loader = AiDotNet.Data.Loaders.DataLoaders.FromTensors(input, target);
            System.Threading.Tasks.Task<AiModelResult<float, Tensor<float>, Tensor<float>>> Fit()
                => new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu })
                    .ConfigureDataLoader(loader).ConfigureModel(model).BuildAsync();

            byte[] State()
            {
                Assert.True(model.FusedSession.IsCommitted);
                Assert.False(model.FusedSession.IsDisabled);
                var plans = AiDotNet.Training.CompiledTapeTrainingStep<float>.ConfiguredPlansOf(model);
                var pending = optimizer.PeekPendingFusedOptimizerState();
                if (release)
                {
                    Assert.Empty(plans);
                    Assert.NotNull(pending);
                    return pending.ToArray();
                }

                Assert.Null(pending);
                var plan = Assert.IsAssignableFrom<AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlan<float>>(Assert.Single(plans));
                var state = plan.ExportOptimizerState();
                Assert.NotNull(state);
                return state;
            }

            using var first = await Fit();
            var firstState = State();
            long steps = AiDotNet.Training.CompiledTapeTrainingStep<float>.FusedStepsOf(model);
            Assert.True(steps > 0);
            using var second = await Fit();
            var lastState = State();
            Assert.True(AiDotNet.Training.CompiledTapeTrainingStep<float>.FusedStepsOf(model) > steps);
            Assert.False(firstState.AsSpan().SequenceEqual(lastState));
            return (model.GetParameters().ToArray(), firstState, lastState);
        }

        var retained = await Run(false);
        var released = await Run(true);
        Assert.True(retained.First.AsSpan().SequenceEqual(released.First), "The first fit's optimizer bytes changed.");
        Assert.True(retained.Last.AsSpan().SequenceEqual(released.Last), "The resumed fit's optimizer bytes changed.");
        Assert.True(retained.Weights.AsSpan().SequenceEqual(released.Weights), "The resumed updates changed.");
        Assert.Same(outside, AiDotNetEngine.Current);
    }

    [Fact]
    public void RecycledRefinementsMatchUnrecycledFlowAndKeepTheCallerAndPreviousAnswerIntact()
    {
        bool enabled = InferenceArenaSettings.Enabled;
        bool recycle = InferenceArenaSettings.RecycleLayerScratch;
        var outside = AiDotNetEngine.Current;
        try
        {
            InferenceArenaSettings.Enabled = true;
            InferenceArenaSettings.RecycleLayerScratch = false;
            var architecture = new NeuralNetworkArchitecture<float>(
                inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
                inputDepth: 6, inputHeight: 64, inputWidth: 64, outputSize: 2 * 64 * 64) { RandomSeed = 153 };
            using var result = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu })
                .ConfigureModel(new VideoFlow<float>(architecture, new VideoFlowOptions { NumFeatures = 8, NumIterations = 4 }))
                .ConfigureJitCompilation(JitCompilationConfig.Disabled)
                .BuildForInference();
            var random = new Random(153);
            var values = Enumerable.Range(0, 6 * 64 * 64).Select(_ => (float)random.Next(256)).ToArray();
            using var input = new Tensor<float>(values.ToArray(), new[] { 1, 6, 64, 64 });
            using var changed = new Tensor<float>(Enumerable.Reverse(values).ToArray(), new[] { 1, 6, 64, 64 });
            using var warm = result.Predict(input);
            using var baseline = result.Predict(input);
            long unrecycled = TensorArena.LastDisposedPeakBackingBytes;
            var expected = baseline.ToArray();
            using var different = result.Predict(changed);
            var expectedDifferent = different.ToArray();
            Assert.False(expected.SequenceEqual(expectedDifferent));

            InferenceArenaSettings.RecycleLayerScratch = true;
            using var caller = TensorArena.Create();
            using var sentinel = TensorAllocator.Rent<float>(new[] { 1, 8, 8, 8 });
            sentinel.Fill(0.125f);
            using var first = result.Predict(input);
            long outer = TensorArena.LastDisposedPeakBackingBytes;
            using var second = result.Predict(changed);
            Assert.True(outer > 0 && outer < unrecycled,
                $"The decoder still occupies the caller's pool. Full arena {unrecycled} bytes, outer arena {outer} bytes.");
            Assert.Equal(expectedDifferent, second.ToArray());
            Assert.Equal(expected, first.ToArray());
            Assert.Equal(values, input.ToArray());
            Assert.All(sentinel.ToArray(), x => Assert.Equal(0.125f, x));
            Assert.Same(outside, AiDotNetEngine.Current);
        }
        finally
        {
            InferenceArenaSettings.Enabled = enabled;
            InferenceArenaSettings.RecycleLayerScratch = recycle;
        }
    }
}

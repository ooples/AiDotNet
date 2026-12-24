using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Engines;

/// <summary>Builds select an engine for their own execution context and leave the caller's engine in place.</summary>
[Collection("EngineCurrentGlobalState")]
public class GpuDeviceIndexSelectionTests
{
    // An explicit CPU build selects the plain CPU engine, even when its caller supplied a custom engine.
    private sealed class CallerEngine : CpuEngine { }

    private static NeuralNetwork<float> Model()
    {
        var layers = new List<ILayer<float>>
        {
            new DenseLayer<float>(4, (IActivationFunction<float>)new TanhActivation<float>()),
            new DenseLayer<float>(2, (IActivationFunction<float>)new IdentityActivation<float>())
        };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple, inputSize: 3, outputSize: 2, layers: layers);
        return new NeuralNetwork<float>(architecture, lossFunction: new MeanSquaredErrorLoss<float>());
    }

    private static IAiModelBuilder<float, Tensor<float>, Tensor<float>> Build(
        NeuralNetwork<float> model, GpuAccelerationConfig config, Func<Task> observe)
    {
        var loader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(8, async (i, _) =>
        {
            await observe();
            return (new Tensor<float>(new[] { 3 }, new Vector<float>(new float[] { i, 1 - i, 0.5f * i })),
                new Tensor<float>(new[] { 2 }, new Vector<float>(new float[] { 0.1f * i, -0.1f * i })));
        }, 4);
        return new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureLossFunction(new MeanSquaredErrorLoss<float>())
            .ConfigureDataLoader(loader, new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 1 })
            .ConfigureGpuAcceleration(config);
    }

    [Fact]
    public async Task ConcurrentBuilds_KeepDistinctEnginesAcrossLoaderAwaits()
    {
        var caller = new CallerEngine();
        var baseline = AiDotNetEngine.Current;
        var first = new TaskCompletionSource<IEngine>(TaskCreationOptions.RunContinuationsAsynchronously);
        var second = new TaskCompletionSource<IEngine>(TaskCreationOptions.RunContinuationsAsynchronously);
        using (AiDotNetEngine.UseInCurrentContext(caller))
        {
            async Task Run(TaskCompletionSource<IEngine> mine, Task<IEngine> other)
            {
                using var model = Model();
                var config = new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu };
                using var result = await Build(model, config, async () =>
                {
                    var selected = Assert.IsType<CpuEngine>(AiDotNetEngine.Current);
                    mine.TrySetResult(selected);
                    Assert.Same(other, await Task.WhenAny(other, Task.Delay(TimeSpan.FromSeconds(30))));
                    Assert.NotSame(selected, await other);
                    await Task.Yield();
                    Assert.Same(await mine.Task, AiDotNetEngine.Current);
                }).BuildAsync();
                Assert.Same(caller, AiDotNetEngine.Current);
            }

            await Task.WhenAll(Task.Run(() => Run(first, second.Task)), Task.Run(() => Run(second, first.Task)));
            Assert.True(first.Task.IsCompleted && second.Task.IsCompleted);
            Assert.Same(caller, AiDotNetEngine.Current);
        }
        Assert.Same(baseline, AiDotNetEngine.Current);
    }

    [Fact]
    public async Task FailureDuringBuild_RestoresCallerAndProcessEngines()
    {
        var baseline = AiDotNetEngine.Current;
        var caller = new CallerEngine();
        using (AiDotNetEngine.UseInCurrentContext(caller))
        {
            using var model = Model();
            var failure = new InvalidOperationException("Diagnostic callback failed");
            var builder = Build(model, new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu },
                () => Task.CompletedTask).ReportAccelerationStatus(_ =>
                {
                    Assert.IsType<CpuEngine>(AiDotNetEngine.Current);
                    throw failure;
                });
            Assert.Same(failure, await Assert.ThrowsAsync<InvalidOperationException>(() => builder.BuildAsync()));
            Assert.Same(caller, AiDotNetEngine.Current);
        }
        Assert.Same(baseline, AiDotNetEngine.Current);
    }

    private static bool HasSecondCudaDevice()
    {
        if (!CudaBackend.IsCudaAvailable) return false;
        using var probe = new CudaBackend(1);
        return probe.IsAvailable;
    }

    [SkippableFact]
    public async Task DeviceIndexOne_TrainsOnTheSecondDevice()
    {
        Skip.IfNot(HasSecondCudaDevice(), "Needs two CUDA devices.");
        var disableGpu = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            var caller = AiDotNetEngine.Current;
            using var model = Model();
            int? observed = null;
            using var result = await Build(model, new GpuAccelerationConfig { DeviceIndex = 1 }, () =>
            {
                observed = GpuDeviceSelection.CurrentCudaDeviceOrdinal();
                return Task.CompletedTask;
            }).BuildAsync();
            Assert.Equal(1, observed);
            Assert.Same(caller, AiDotNetEngine.Current);

            using var first = GpuDeviceSelection.Acquire(new GpuAccelerationConfig { DeviceIndex = 0 });
            using (first.Enter()) Assert.Equal(0, GpuDeviceSelection.CurrentCudaDeviceOrdinal());
            Assert.Same(caller, AiDotNetEngine.Current);
        }
        finally
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", disableGpu);
        }
    }

    [SkippableFact]
    public void MissingDevice_FallsBackToFirstWithoutChangingCaller()
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "Needs CUDA.");
        var disabled = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            var caller = AiDotNetEngine.Current;
            using var selected = GpuDeviceSelection.Acquire(
                new GpuAccelerationConfig { DeviceIndex = 64, DeviceType = GpuDeviceType.CUDA });
            using (selected.Enter()) Assert.Equal(0, GpuDeviceSelection.CurrentCudaDeviceOrdinal());
            Assert.Same(caller, AiDotNetEngine.Current);
        }
        finally
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", disabled);
        }
    }

    [Fact]
    public void NegativeIndex_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            () => GpuDeviceSelection.Acquire(new GpuAccelerationConfig { DeviceIndex = -1 }));
    }
}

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
using System.Threading;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tests.Helpers;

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

[Collection("EngineCurrentGlobalState")]
public class ModelEngineLeaseTests
{
    private sealed class TrackingEngine : CpuEngine, IDisposable
    {
        internal int DisposeCount;
        public void Dispose() => Interlocked.Increment(ref DisposeCount);
    }

    private sealed class ThrowingEngine : CpuEngine, IDisposable
    {
        public void Dispose() => throw new InvalidOperationException("engine cleanup failed");
    }

    private sealed class ConstructorBoundModel : MockFullModel, IDisposable
    {
        internal IEngine CreatedOn { get; } = AiDotNetEngine.Current;
        internal IEngine? DisposedOn { get; private set; }
        internal ConstructorBoundModel(IEngine engine) : base(input =>
        {
            Assert.Same(engine, AiDotNetEngine.Current);
            return new Vector<double>(input.Rows);
        }) { }
        void IDisposable.Dispose() => DisposedOn = AiDotNetEngine.Current;
    }

    [Fact]
    public void FactoryCreatesEachInferenceModelOnItsOwnSelectedEngine()
    {
        using var caller = new TrackingEngine();
        using var scope = AiDotNetEngine.UseInCurrentContext(caller);
        var models = new List<ConstructorBoundModel>();
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        var configured = builder.ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu })
            .ConfigureModelFactory(() =>
            {
                var model = new ConstructorBoundModel(AiDotNetEngine.Current);
                models.Add(model);
                return model;
            });
        Assert.Empty(models);
        using var first = configured.BuildForInference();
        using var second = configured.BuildForInference();
        Assert.Equal(2, models.Count);
        Assert.IsType<CpuEngine>(models[0].CreatedOn);
        Assert.IsType<CpuEngine>(models[1].CreatedOn);
        Assert.NotSame(models[0].CreatedOn, models[1].CreatedOn);
        Assert.Null(builder.ConfiguredModel);
        first.Predict(new Matrix<double>(1, 5));
        second.Predict(new Matrix<double>(1, 5));
        Assert.All(models, model => Assert.Null(model.DisposedOn));
        Assert.Same(caller, AiDotNetEngine.Current);
    }

    [Fact]
    public async Task FactoryFailedTrainingDisposesModelBeforeLeavingItsEngine()
    {
        using var caller = new TrackingEngine();
        using var scope = AiDotNetEngine.UseInCurrentContext(caller);
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        ConstructorBoundModel? model = null;
        var failure = new InvalidOperationException("Diagnostic callback failed");
        var configured = builder.ConfigureModelFactory(() => model = new ConstructorBoundModel(AiDotNetEngine.Current))
            .ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu })
            .ReportAccelerationStatus(_ => throw failure);

        Assert.Same(failure, await Assert.ThrowsAsync<InvalidOperationException>(() => configured.BuildAsync()));
        Assert.NotNull(model);
        Assert.IsType<CpuEngine>(model.CreatedOn);
        Assert.Same(model.CreatedOn, model.DisposedOn);
        Assert.Null(builder.ConfiguredModel);
        Assert.Same(caller, AiDotNetEngine.Current);
    }

    [Fact]
    public void ThrowingFactoryRestoresCallerAndCanBeReplacedByAnInstance()
    {
        using var caller = new TrackingEngine();
        using var scope = AiDotNetEngine.UseInCurrentContext(caller);
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        var model = new MockFullModel(input => new Vector<double>(input.Rows));
        var failure = new InvalidOperationException("Construction failed");
        var configured = builder.ConfigureModel(model)
            .ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu })
            .ConfigureModelFactory(() => throw failure);
        Assert.Same(failure, Assert.Throws<InvalidOperationException>(() => configured.BuildForInference()));
        Assert.Same(caller, AiDotNetEngine.Current);
        Assert.Null(builder.ConfiguredModel);
        using var result = configured.ConfigureModel(model).BuildForInference();
        Assert.Same(model, builder.ConfiguredModel);
    }

    private static AiModelResult<double, Matrix<double>, Vector<double>> Bind(
        ModelEngineLease handle, Action inspect, bool inference = true)
    {
        var result = new AiModelResult<double, Matrix<double>, Vector<double>>
        {
            Model = new MockFullModel(input =>
            {
                inspect();
                return new Vector<double>(input.Rows);
            })
        };
        result.BindModelEngine(handle, inference);
        return result;
    }

    [Fact]
    public async Task NestedAndParallelCallsRestoreEngineAndOptionsAfterFailures()
    {
        var outer = new CpuEngine();
        using var ambient = AiDotNetEngine.UseInCurrentContext(outer);
        var previous = ModelEngineLease.Current;
        using var first = ModelEngineLease.Create(new CpuEngine(), ownsEngine: true, options: new GpuExecutionOptions());
        using var second = ModelEngineLease.Create(new CpuEngine(), ownsEngine: true, options: new GpuExecutionOptions());
        using var child = Bind(second, () =>
        {
            Assert.Same(second.Engine, AiDotNetEngine.Current);
            throw new ArithmeticException();
        });
        using var parent = Bind(first, () =>
        {
            Assert.Same(first.Engine, AiDotNetEngine.Current);
            var options = ModelEngineLease.CurrentOptions;
            Assert.NotNull(options);
            Assert.Throws<ArithmeticException>(() => child.Predict(new Matrix<double>(1, 5)));
            Assert.Same(first.Engine, AiDotNetEngine.Current);
            Assert.Same(options, ModelEngineLease.CurrentOptions);
        });
        using var peer = Bind(second, () => Assert.Same(second.Engine, AiDotNetEngine.Current));
        await Task.WhenAll(Check(parent), Check(peer));
        Assert.Same(outer, AiDotNetEngine.Current);
        Assert.Same(previous, ModelEngineLease.Current);

        async Task Check(AiModelResult<double, Matrix<double>, Vector<double>> result)
        {
            for (int i = 0; i < 20; i++)
            {
                await Task.Yield();
                result.Predict(new Matrix<double>(1, 5));
                Assert.Same(outer, AiDotNetEngine.Current);
                Assert.Same(previous, ModelEngineLease.Current);
            }
        }
    }

    [Fact]
    public void CopiesKeepTheirEngineAliveUntilLastOperationFinishes()
    {
        var engine = new TrackingEngine();
        using var lease = ModelEngineLease.Create(engine, ownsEngine: true);
        using var result = Bind(lease, () => Assert.Same(engine, AiDotNetEngine.Current));
        using var copy = result.DeepCopy();
        using var updated = result.WithParameters(result.GetParameters());
        var outstanding = lease.Enter();
        lease.Dispose();
        result.Dispose();
        outstanding.Dispose();
        copy.Predict(new Matrix<double>(1, 5));
        copy.Dispose();
        updated.Predict(new Matrix<double>(1, 5));
        Assert.Equal(0, engine.DisposeCount);
        updated.Dispose();
        updated.Dispose();
        Assert.Equal(1, engine.DisposeCount);
        Assert.Throws<ObjectDisposedException>(() => lease.Retain());
    }

    [Fact]
    public void SequenceRetainsCleanupResourcesButCannotInvokeADisposedResult()
    {
        var caller = AiDotNetEngine.Current;
        var engine = new TrackingEngine();
        using var lease = ModelEngineLease.Create(engine, ownsEngine: true);
        using var result = Bind(lease, () => Assert.Same(engine, AiDotNetEngine.Current));
        using var session = result.BeginInferenceSession();
        using var sequence = session.CreateSequence();
        sequence.Predict(new Matrix<double>(1, 5));
        lease.Dispose();
        result.Dispose();
        Assert.Equal(0, engine.DisposeCount);
        Assert.Throws<ObjectDisposedException>(() => result.BeginInferenceSession());
        Assert.Throws<ObjectDisposedException>(() => result.EvaluateTextSafety("probe"));
        Assert.Throws<ObjectDisposedException>(() => result.Tokenize("probe"));
        Assert.Throws<ObjectDisposedException>(() => session.CreateSequence());
        Assert.Throws<ObjectDisposedException>(() => sequence.Predict(new Matrix<double>(1, 5)));
        Assert.Throws<ObjectDisposedException>(sequence.Reset);
        sequence.Dispose();
        sequence.Dispose();
        Assert.Equal(1, engine.DisposeCount);
        Assert.Same(caller, AiDotNetEngine.Current);
    }

    [Fact]
    public void FailedWrapperCleanupStillReleasesOwnedBackendOnce()
    {
        var backend = new TrackingEngine();
        var lease = ModelEngineLease.Create(new ThrowingEngine(), ownsEngine: true, ownedBackend: backend);
        Assert.Throws<InvalidOperationException>(lease.Dispose);
        lease.Dispose();
        Assert.Equal(1, backend.DisposeCount);
    }

    [Fact]
    public void ActiveScopeRetainsEngineAndBackendEvenWhenTheOwnerIsReleased()
    {
        var engine = new TrackingEngine();
        var backend = new TrackingEngine();
        using var lease = ModelEngineLease.Create(engine, ownsEngine: true, ownedBackend: backend);
        var active = lease.Enter();
        lease.Dispose();
        Assert.Equal(0, engine.DisposeCount);
        Assert.Equal(0, backend.DisposeCount);
        active.Dispose();
        active.Dispose();
        Assert.Equal(1, engine.DisposeCount);
        Assert.Equal(1, backend.DisposeCount);
    }

    [Fact]
    public void TrainingOnlyUsesCpuForInferenceAndNeverClosesBorrowedEngine()
    {
        using var engine = new TrackingEngine();
        using var ambient = AiDotNetEngine.UseInCurrentContext(engine);
        using var lease = ModelEngineLease.Create(engine, ownsEngine: false);
        using var result = Bind(lease, () =>
        {
            Assert.IsType<CpuEngine>(AiDotNetEngine.Current);
            Assert.Null(ModelEngineLease.CurrentOptions);
        }, inference: false);
        result.Predict(new Matrix<double>(1, 5));
        Assert.Same(engine, AiDotNetEngine.Current);
        result.Dispose();
        lease.Dispose();
        Assert.Equal(0, engine.DisposeCount);
    }
}

using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Diffusion.Extensions;
using AiDotNet.Graphs.Extensions;
using AiDotNet.NeuralRadianceFields.Extensions;
using AiDotNet.Onnx;
using AiDotNet.Transformers.Extensions;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using System.Threading;
using AiDotNet.Models.Results;
#if NET
using System.Reflection;
using AiDotNet.Tensors.Helpers;
#endif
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
        => new(ProbeArchitecture(), lossFunction: new MeanSquaredErrorLoss<float>());

    private static NeuralNetworkArchitecture<float> ProbeArchitecture()
    {
        var layers = new List<ILayer<float>>
        {
            new DenseLayer<float>(4, (IActivationFunction<float>)new TanhActivation<float>()),
            new DenseLayer<float>(2, (IActivationFunction<float>)new IdentityActivation<float>())
        };
        return new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple, inputSize: 3, outputSize: 2, layers: layers);
    }

    private static IAiModelBuilder<float, Tensor<float>, Tensor<float>> Build(
        NeuralNetwork<float> model, GpuAccelerationConfig config, Func<Task> observe)
        => ConfigureLoader(new AiModelBuilder<float, Tensor<float>, Tensor<float>>().ConfigureModel(model), config, observe);

    private static IAiModelBuilder<float, Tensor<float>, Tensor<float>> ConfigureLoader(
        IAiModelBuilder<float, Tensor<float>, Tensor<float>> builder, GpuAccelerationConfig config, Func<Task> observe)
    {
        var loader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(8, async (i, _) =>
        {
            await observe();
            return (new Tensor<float>(new[] { 3 }, new Vector<float>(new float[] { i, 1 - i, 0.5f * i })),
                new Tensor<float>(new[] { 2 }, new Vector<float>(new float[] { 0.1f * i, -0.1f * i })));
        }, 4);
        return builder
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
        return probe.IsAvailable && probe.DeviceOrdinal == 1;
    }

    // Check engine selection inside the actual dense network as well as the data loader.
    private sealed class DeviceNetwork : NeuralNetwork<float>
    {
        private readonly int _ordinal;
        private DirectGpuTensorEngine? _observed;
        internal DirectGpuTensorEngine DeviceEngine => _observed
            ?? throw new InvalidOperationException("The device has not been checked during a model operation.");
        internal IEngine? DisposedOn { get; private set; }
        internal bool Trained { get; private set; }
        internal int Predictions { get; private set; }
        internal InvalidOperationException? Failure { get; set; }

        internal DeviceNetwork(int ordinal)
            : base(ProbeArchitecture(), lossFunction: new MeanSquaredErrorLoss<float>())
        {
            _ordinal = ordinal;

        }

        internal void VerifyDevice()
        {
            _observed ??= Assert.IsType<DirectGpuTensorEngine>(AiDotNetEngine.Current);
            Assert.Same(DeviceEngine, AiDotNetEngine.Current);
            Assert.Equal(_ordinal, GpuDeviceSelection.CurrentCudaDeviceOrdinal());
        }

        public override void Train(Tensor<float> input, Tensor<float> expectedOutput)
        {
            VerifyDevice();
            // Training is sequential in this nonparallel collection. Detection's probe
            // is excluded from TotalEver, so CPU fallback cannot satisfy this check.
            long before = GpuLaunchProbe.TotalEver;
            base.Train(input, expectedOutput);
            Assert.True(GpuLaunchProbe.TotalEver > before, $"No training launch on CUDA device {_ordinal}.");
            VerifyDevice();
            Trained = true;
        }

        public override Tensor<float> Predict(Tensor<float> input)
        {
            VerifyDevice();
            if (Failure is { } failure) throw failure;
            Predictions++;
            return base.Predict(input);
        }

        protected override IFullModel<float, Tensor<float>, Tensor<float>> CreateNewInstance()
        {
            VerifyDevice();
            var copy = new DeviceNetwork(_ordinal);
            copy.VerifyDevice();
            return copy;
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing) DisposedOn = AiDotNetEngine.Current;
            base.Dispose(disposing);
        }
    }

    [SkippableFact]
    public async Task TwoCudaDevices_KeepPrebuiltTrainingPredictionAndCloneOnTheirOwnEngine()
    {
        // TestAssemblyDeterminismInit forces CPU for every test. This nonparallel collection
        // can lift that default for the two-device case without changing CUDA visibility.
        var disabled = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        var baseline = AiDotNetEngine.Current;
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            Skip.IfNot(HasSecondCudaDevice(), "Needs two visible CUDA devices.");
            await VerifyTwoCudaDevices();
        }
        finally
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", disabled);
        }
        Assert.Same(baseline, AiDotNetEngine.Current);
    }

    private static void VerifyNativeDevice(CudaBackend backend, int ordinal)
    {
        // DeviceOrdinal records the requested index. Ask the driver which card owns
        // this backend's retained context, and restore the thread before the next call.
        Assert.Equal(CudaResult.Success, CuBlasNative.cuDeviceGet(out var expected, ordinal));
        Assert.Equal(CudaResult.Success, CuBlasNative.cuCtxPushCurrent(backend.ContextHandle));
        try
        {
            Assert.Equal(CudaResult.Success, CudaNativeBindings.cuCtxGetDevice(out var actual));
            Assert.Equal(expected, actual);
        }
        finally
        {
            Assert.Equal(CudaResult.Success, CuBlasNative.cuCtxPopCurrent(out var popped));
            Assert.Equal(backend.ContextHandle, popped);
        }
    }

    private static async Task VerifyTwoCudaDevices()
    {
        var caller = new CallerEngine();
        using var scope = AiDotNetEngine.UseInCurrentContext(caller);

        async Task<AiModelResult<float, Tensor<float>, Tensor<float>>> TrainOn(int ordinal)
        {
            Assert.Same(caller, AiDotNetEngine.Current);
            var created = new DeviceNetwork(ordinal);
            var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(created)
                .ConfigureCompilation(CompilationOptions.Eager);
            var config = new GpuAccelerationConfig
            {
                UsageLevel = GpuUsageLevel.AlwaysGpu,
                DeviceType = GpuDeviceType.CUDA,
                DeviceIndex = ordinal
            };
            var result = await ConfigureLoader(builder, config, async () =>
            {
                await Task.Yield();
                created.VerifyDevice();
            }).BuildAsync();
            try
            {
                Assert.True(created.Trained);
                Assert.Same(caller, AiDotNetEngine.Current);
                return result;
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }

        using var first = await TrainOn(0);
        using var second = await TrainOn(1);
        var zero = Assert.IsType<DeviceNetwork>(first.Model);
        var one = Assert.IsType<DeviceNetwork>(second.Model);
        Assert.NotSame(zero.DeviceEngine, one.DeviceEngine);
        var firstBackend = Assert.IsType<CudaBackend>(zero.DeviceEngine.GetBackend());
        var secondBackend = Assert.IsType<CudaBackend>(one.DeviceEngine.GetBackend());
        Assert.NotEqual(firstBackend.ContextHandle, secondBackend.ContextHandle);
        VerifyNativeDevice(firstBackend, 0);
        VerifyNativeDevice(secondBackend, 1);

        static Tensor<float> Input() => new(new float[] { 1, 2, 3 }, new[] { 1, 3 });
        float[] Predict(AiModelResult<float, Tensor<float>, Tensor<float>> model, DeviceNetwork network)
        {
            int before = network.Predictions;
            var output = model.Predict(Input()).ToArray();
            Assert.True(network.Predictions > before);
            Assert.Same(caller, AiDotNetEngine.Current);
            return output;
        }

        // The counter is process-wide. Check each card in isolation before exercising
        // concurrent calls, where the other card's launches would mask a CPU fallback.
        long before = GpuLaunchProbe.TotalEver;
        var firstOutput = Predict(first, zero);
        Assert.True(GpuLaunchProbe.TotalEver > before, "No inference launch on CUDA device 0.");
        before = GpuLaunchProbe.TotalEver;
        var secondOutput = Predict(second, one);
        Assert.True(GpuLaunchProbe.TotalEver > before, "No inference launch on CUDA device 1.");

        var outputs = await Task.WhenAll(
            Task.Run(() => Predict(first, zero)),
            Task.Run(() => Predict(second, one)));
        Assert.Equal(firstOutput, outputs[0]);
        Assert.Equal(secondOutput, outputs[1]);
        Assert.All(outputs, output =>
        {
            Assert.Equal(2, output.Length);
            Assert.All(output, value => Assert.False(float.IsNaN(value) || float.IsInfinity(value)));
        });

        using (first.EnterModelEngine())
        {
            var failure = new InvalidOperationException("Second device prediction failed");
            one.Failure = failure;
            Assert.Same(failure, Assert.Throws<InvalidOperationException>(() => second.Predict(Input())));
            one.Failure = null;
            zero.VerifyDevice();
        }
        Assert.Same(caller, AiDotNetEngine.Current);

        using var copy = Assert.IsType<AiModelResult<float, Tensor<float>, Tensor<float>>>(second.DeepCopy());
        var clone = Assert.IsType<DeviceNetwork>(copy.Model);
        Assert.NotSame(one, clone);
        Assert.Same(one.DeviceEngine, clone.DeviceEngine);
        first.Dispose();
        Assert.Same(zero.DeviceEngine, zero.DisposedOn);
        Assert.True(zero.DeviceEngine.IsDisposed);
        Assert.True(firstBackend.IsAvailable, "A selected device stays open, so results still on it can be read.");
        second.Dispose();
        Assert.Same(one.DeviceEngine, one.DisposedOn);
        Assert.False(one.DeviceEngine.IsDisposed);
        Assert.True(secondBackend.IsAvailable);
        Assert.Equal(outputs[1], Predict(copy, clone));
        copy.Dispose();
        Assert.Same(one.DeviceEngine, clone.DisposedOn);
        Assert.True(one.DeviceEngine.IsDisposed);
        Assert.True(secondBackend.IsAvailable);
        Assert.Same(caller, AiDotNetEngine.Current);
    }

    [SkippableFact]
    public async Task DeviceIndexOne_TrainsOnTheSecondDevice()
    {
        var disableGpu = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            Skip.IfNot(HasSecondCudaDevice(), "Needs two CUDA devices.");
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
        var disabled = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            Skip.IfNot(CudaBackend.IsCudaAvailable, "Needs CUDA.");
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

    [SkippableTheory]
    [InlineData(GpuDeviceType.Auto, 0, GpuBackendType.None)]
    [InlineData(GpuDeviceType.CUDA, 0, GpuBackendType.None)]
    [InlineData(GpuDeviceType.CUDA, 1, GpuBackendType.None)]
    [InlineData(GpuDeviceType.Auto, 0, GpuBackendType.Cuda)]
    public void PredictionIsReadableAfterItsResultIsDisposed(GpuDeviceType type, int index, GpuBackendType required)
        => VerifyPredictionOutlivesItsResult(type, index, required);

    internal static void VerifyPredictionOutlivesItsResult(GpuDeviceType type, int index, GpuBackendType required)
    {
        bool openCl = type == GpuDeviceType.OpenCL || required == GpuBackendType.OpenCl;
        var disabled = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        var previous = GpuBackendOptions.RequiredBackend;
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            Skip.If(!openCl && !CudaBackend.IsCudaAvailable, "Needs CUDA.");
            Skip.If(openCl && !OpenClBackend.IsOpenClAvailable, "Needs OpenCL.");
            Skip.If(index == 1 && !HasSecondCudaDevice(), "Needs two CUDA devices.");
            if (required != GpuBackendType.None) GpuBackendOptions.RequiredBackend = required;
            using var model = Model();
            using var result = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureGpuAcceleration(new GpuAccelerationConfig
                {
                    UsageLevel = GpuUsageLevel.AlwaysGpu, DeviceType = type, DeviceIndex = index
                })
                .BuildForInference();
            var input = new Tensor<float>(new[] { 1, 3 }, new Vector<float>(new float[] { 0.3f, -0.2f, 0.9f }));
            var expected = result.Predict(input).ToArray();
            var output = result.Predict(input);
            result.Dispose();
            Assert.Equal(expected, output.ToArray());
        }
        finally
        {
            GpuBackendOptions.RequiredBackend = previous;
            AiDotNetEngine.CancelDeferredGpuAutoDetection();
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", disabled);
        }
    }

    // Only the connection and its base memory may outlive the models. No collection is forced: what a model holds
    // has to go with its result, not with a finalizer.
    [SkippableTheory]
    [InlineData(0, false)]
    [InlineData(0, true)]
    [InlineData(1, false)]
    [InlineData(1, true)]
    public async Task ModelsOnOneDeviceShareItsConnectionAndLeaveNoMemoryBehind(int index, bool train)
    {
        var disabled = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            Skip.IfNot(CudaBackend.IsCudaAvailable, "Needs CUDA.");
            Skip.If(index == 1 && !HasSecondCudaDevice(), "Needs two CUDA devices.");
            var config = new GpuAccelerationConfig
            {
                UsageLevel = GpuUsageLevel.AlwaysGpu, DeviceType = GpuDeviceType.CUDA, DeviceIndex = index
            };
            CudaBackend? connection = null;
            var allocated = new List<long>();
            var reserved = new List<long>();
            for (int i = 0; i < 12; i++)
            {
                using (var model = Model())
                using (var result = train
                    ? await Build(model, config, () => Task.CompletedTask).BuildAsync()
                    : new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                        .ConfigureModel(model).ConfigureGpuAcceleration(config).BuildForInference())
                using (var input = new Tensor<float>(new[] { 1, 3 }, new Vector<float>(new float[] { 0.3f, -0.2f, 0.9f })))
                using (var output = result.Predict(input))
                {
                    Assert.Equal(2, output.ToArray().Length);
                    using var scope = result.EnterModelEngine();
                    var backend = Assert.IsType<CudaBackend>(Assert.IsType<DirectGpuTensorEngine>(AiDotNetEngine.Current).GetBackend());
                    Assert.Equal(index, backend.DeviceOrdinal);
                    Assert.Same(connection ??= backend, backend);
                }

                Assert.NotNull(connection);
                var account = ((IDeviceMemoryAccounted)connection).MemoryAccount;
                allocated.Add(account.AllocatedBytes);
                reserved.Add(account.ReservedBytes);
            }

            // The first two iterations also bring what the connection itself keeps. A small pooled block can
            // occasionally be released before reading the counter and re-acquired on the next iteration without
            // any net growth, so check that no subsequent iteration exceeds the post-warmup peak.
            string levels = $"allocated {string.Join(", ", allocated)}; reserved {string.Join(", ", reserved)}";
            long peakWarmupAllocated = Math.Max(allocated[0], allocated[1]);
            long peakWarmupReserved = Math.Max(reserved[0], reserved[1]);
            for (int i = 2; i < allocated.Count; i++)
                Assert.True(allocated[i] <= peakWarmupAllocated && reserved[i] <= peakWarmupReserved, levels);
        }
        finally
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", disabled);
        }
    }

    [Fact]
    public void Adam_DisposeGpuState_PreservesCpuMomentsAcrossSteps()
    {
        var pUninterrupted = new Tensor<float>(new[] { 1.0f, -2.0f, 0.5f, 3.0f }, new[] { 4 });
        var pWithDispose = new Tensor<float>(new[] { 1.0f, -2.0f, 0.5f, 3.0f }, new[] { 4 });
        var grad1 = new Tensor<float>(new[] { 0.25f, -0.5f, 0.75f, -0.1f }, new[] { 4 });
        var grad2 = new Tensor<float>(new[] { -0.3f, 0.4f, -0.2f, 0.6f }, new[] { 4 });

        var optUninterrupted = new AiDotNet.Optimizers.AdamOptimizer<float, Tensor<float>, Tensor<float>>(
            null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.01 });
        var optWithDispose = new AiDotNet.Optimizers.AdamOptimizer<float, Tensor<float>, Tensor<float>>(
            null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.01 });

        optUninterrupted.Step(new AiDotNet.Tensors.Engines.Autodiff.TapeStepContext<float>(
            new[] { pUninterrupted },
            new Dictionary<Tensor<float>, Tensor<float>> { [pUninterrupted] = grad1 },
            0.0f));
        optWithDispose.Step(new AiDotNet.Tensors.Engines.Autodiff.TapeStepContext<float>(
            new[] { pWithDispose },
            new Dictionary<Tensor<float>, Tensor<float>> { [pWithDispose] = grad1 },
            0.0f));

        optWithDispose.DisposeGpuState();

        optUninterrupted.Step(new AiDotNet.Tensors.Engines.Autodiff.TapeStepContext<float>(
            new[] { pUninterrupted },
            new Dictionary<Tensor<float>, Tensor<float>> { [pUninterrupted] = grad2 },
            0.0f));
        optWithDispose.Step(new AiDotNet.Tensors.Engines.Autodiff.TapeStepContext<float>(
            new[] { pWithDispose },
            new Dictionary<Tensor<float>, Tensor<float>> { [pWithDispose] = grad2 },
            0.0f));

        Assert.Equal(pUninterrupted.ToArray(), pWithDispose.ToArray());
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

    [Fact]
    public void PrebuiltModelUsesSelectedInferenceEngineAndRestoresCaller()
    {
        using var caller = new TrackingEngine();
        using var scope = AiDotNetEngine.UseInCurrentContext(caller);
        bool called = false;
        var model = new MockFullModel(input =>
        {
            Assert.IsType<CpuEngine>(AiDotNetEngine.Current);
            Assert.NotSame(caller, AiDotNetEngine.Current);
            called = true;
            return new Vector<double>(input.Rows);
        });
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        using var result = builder.ConfigureModel(model)
            .ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu })
            .BuildForInference();
        Assert.Same(model, builder.ConfiguredModel);
        Assert.Same(model, result.Model);
        result.Predict(new Matrix<double>(1, 1));
        Assert.True(called);
        Assert.Same(caller, AiDotNetEngine.Current);
    }

    [Fact]
    public async Task PrebuiltModelRemainsConfiguredWhenBuildFails()
    {
        using var caller = new TrackingEngine();
        using var scope = AiDotNetEngine.UseInCurrentContext(caller);
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        var model = new MockFullModel(input => new Vector<double>(input.Rows));
        var failure = new InvalidOperationException("Diagnostic callback failed");
        var configured = builder.ConfigureModel(model)
            .ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu })
            .ReportAccelerationStatus(_ => throw failure);
        Assert.Same(failure, await Assert.ThrowsAsync<InvalidOperationException>(() => configured.BuildAsync()));
        Assert.Same(model, builder.ConfiguredModel);
        Assert.Same(caller, AiDotNetEngine.Current);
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

    // The same probe checks each facade path, including work deferred until enumeration or Task.Run.
    private sealed class ExtensionProbe : FeedForwardNeuralNetwork<float>, IFeatureAware,
        IGraphInferenceModel<float>, ILanguageModel<float>, IDiffusionModel<float>,
        AiDotNet.NeuralRadianceFields.Interfaces.IRadianceField<float>, AiDotNet.Onnx.IOnnxExportableModel
    {
        private readonly Action _inspect;
        internal ExtensionProbe(Action inspect) : base(new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: 1, outputSize: 1)) => _inspect = inspect;

        IEnumerable<int> IFeatureAware.GetActiveFeatureIndices()
        {
            _inspect();
            yield return 0;
            _inspect();
            yield return 1;
        }

        public void SetAdjacencyMatrix(Tensor<float> adjacencyMatrix) => _inspect();
        public Tensor<float> ForwardOnGraph(Tensor<float> nodeFeatures) { _inspect(); return nodeFeatures; }

        public Tensor<float> ForwardLogits(Tensor<float> tokenIds)
        {
            _inspect();
            return new Tensor<float>(new[] { 0f, 1f }, new[] { 1, 1, 2 });
        }

        public INoiseScheduler<float> Scheduler => throw new NotSupportedException();
        public Tensor<float> Generate(int[] shape, int? numInferenceSteps = null, int? seed = null)
        {
            _inspect();
            return new Tensor<float>(shape);
        }
        public Tensor<float> PredictNoise(Tensor<float> noisySample, int timestep) { _inspect(); return noisySample; }
        public float ComputeLoss(Tensor<float> cleanSamples, Tensor<float> noise, int[] timesteps) => throw new NotSupportedException();

        public Tensor<float> RenderImage(Vector<float> cameraPosition, Matrix<float> cameraRotation, int imageWidth, int imageHeight, float focalLength)
        {
            _inspect();
            return new Tensor<float>(new[] { 1 });
        }
        public Tensor<float> RenderRays(Tensor<float> rayOrigins, Tensor<float> rayDirections, int numSamples, float nearBound, float farBound)
            => throw new NotSupportedException();
        public (Tensor<float> rgb, Tensor<float> density) QueryField(Tensor<float> positions, Tensor<float> viewingDirections)
        {
            _inspect();
            return (positions, viewingDirections);
        }

        int AiDotNet.Onnx.IOnnxExportableModel.OnnxInputFeatureCount { get { _inspect(); return 0; } }
        AiDotNet.Onnx.OnnxLayerOutputs AiDotNet.Onnx.IOnnxExportableModel.ConvertToOnnx(
            AiDotNet.Onnx.OnnxGraphBuilder builder, AiDotNet.Onnx.OnnxLayerInputs inputs) => throw new NotSupportedException();
    }

    [Fact]
    public async Task InferenceExtensionsAndDeferredIndicesUseTheResultEngine()
    {
        using var caller = ModelEngineLease.Create(new CpuEngine(), ownsEngine: true, options: new GpuExecutionOptions());
        using var outer = caller.Enter();
        var original = ModelEngineLease.CurrentOptions;
        var options = new GpuExecutionOptions();
        using var selected = ModelEngineLease.Create(new CpuEngine(), ownsEngine: true, options: options);
        bool fail = false;
        void Inspect()
        {
            Assert.Same(selected.Engine, AiDotNetEngine.Current);
            Assert.Same(options, ModelEngineLease.CurrentOptions);
            if (fail) throw new ArithmeticException();
        }

        using var result = new AiModelResult<float, Tensor<float>, Tensor<float>> { Model = new ExtensionProbe(Inspect) };
        result.BindModelEngine(selected);
        var data = new Tensor<float>(new[] { 1, 1 });
        var indices = result.GetActiveFeatureIndices();
        Assert.Same(caller.Engine, AiDotNetEngine.Current);
        Assert.Equal(new[] { 0, 1 }, indices);
        Assert.Same(data, result.PredictOnGraph(data, data));
        Assert.Same(data, await result.PredictOnGraphAsync(data, data));
        IEnumerable<(Tensor<float>, Tensor<float>)> Graphs()
        {
            Inspect();
            yield return (data, data);
        }
        Assert.Same(data, Assert.Single(result.PredictOnGraphBatch(Graphs())));
        Assert.Same(data, result.PredictNoise(data, 0));
        await result.GenerateAsync(new[] { 1 });
        Assert.Same(data, result.QueryField(data, data).rgb);
        var camera = new Vector<float>(3);
        var rotation = new Matrix<float>(3, 3);
        await result.RenderImageAsync(camera, rotation, 1, 1, 1f);
        var view = (camera, rotation, 1, 1, 1f);
        Assert.Equal(2, result.RenderImageBatch(new[] { view, view }).Length);
        Assert.False(result.CanExportToOnnx());
        Assert.Equal(2, (await result.GenerateGreedyAsync(data, 1)).Length);
        Assert.Equal(2, result.GenerateGreedyBatch(new[] { data, data }, 1).Length);
        Assert.Same(caller.Engine, AiDotNetEngine.Current);
        Assert.Same(original, ModelEngineLease.CurrentOptions);

        fail = true;
        Assert.Throws<ArithmeticException>(() => result.PredictOnGraph(data, data));
        Assert.Same(caller.Engine, AiDotNetEngine.Current);
        Assert.Same(original, ModelEngineLease.CurrentOptions);
        await Assert.ThrowsAsync<ArithmeticException>(() => result.GenerateGreedyAsync(data, 1));
        Assert.Same(caller.Engine, AiDotNetEngine.Current);
        Assert.Same(original, ModelEngineLease.CurrentOptions);
    }

    [Fact]
    public async Task CpuOffloadPreservesTheCallersCpuAcrossNestedSteps()
    {
        var prior = ModelEngineLease.Current;
        var engine = new CpuEngine();
        using var caller = AiDotNetEngine.UseInCurrentContext(engine);
        using (CpuEngineScope.Enter())
        {
            Assert.Same(engine, AiDotNetEngine.Current);
            Assert.Same(engine, ModelEngineLease.Current?.Engine);
            Assert.Null(ModelEngineLease.CurrentOptions);
            using (CpuEngineScope.Enter())
            {
                await Task.Yield();
                Assert.Same(engine, AiDotNetEngine.Current);
                Assert.Same(engine, ModelEngineLease.Current?.Engine);
            }
            Assert.Same(engine, AiDotNetEngine.Current);
        }
        Assert.Same(prior, ModelEngineLease.Current);
        Assert.Same(engine, AiDotNetEngine.Current);
    }

    [Fact]
    public async Task NestedCpuOffloadRestoresTheModelAndLeavesTheProcessEngineAlone()
    {
        var baseline = AiDotNetEngine.Current;
        var previous = ModelEngineLease.Current;
        var model = new TrackingEngine();
        var options = new GpuExecutionOptions();
        using (var lease = ModelEngineLease.Create(model, ownsEngine: true, options: options))
        using (lease.Enter())
        {
            Assert.Same(model, AiDotNetEngine.Current);
            using (CpuEngineScope.Enter())
            {
                var cpu = Assert.IsType<CpuEngine>(AiDotNetEngine.Current);
                Assert.Null(ModelEngineLease.CurrentOptions);
                using (CpuEngineScope.Enter())
                {
                    await Task.Yield();
                    Assert.Same(cpu, AiDotNetEngine.Current);
                }
                Assert.Same(cpu, AiDotNetEngine.Current);
            }
            Assert.Same(model, AiDotNetEngine.Current);
            Assert.Same(options, ModelEngineLease.CurrentOptions);
        }
        Assert.Equal(1, model.DisposeCount);
        Assert.Same(previous, ModelEngineLease.Current);
        Assert.Same(baseline, AiDotNetEngine.Current);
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

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CopyingNestedResultsReleasesEveryRetainedEngine(bool replaceParameters)
    {
        var engine = new TrackingEngine();
        using var lease = ModelEngineLease.Create(engine, ownsEngine: true);
        using var inner = Bind(lease, () => Assert.Same(engine, AiDotNetEngine.Current));
        using var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(inner)
            .ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu })
            .BuildForInference();
        var parameters = result.GetParameters();
        if (replaceParameters) parameters[0] = 42;

        using var copy = replaceParameters ? result.WithParameters(parameters) : result.Clone();
        var facade = Assert.IsType<AiModelResult<double, Matrix<double>, Vector<double>>>(copy);
        Assert.Same(facade.Model, facade.OptimizationResult.BestSolution);
        Assert.NotSame(inner, facade.Model);
        Assert.Equal(parameters[0], copy.GetParameters()[0]);
        lease.Dispose();
        result.Dispose();
        Assert.Equal(0, engine.DisposeCount);
        copy.Predict(new Matrix<double>(1, 5));
        copy.Dispose();
        Assert.Equal(1, engine.DisposeCount);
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
    public void VisionMambaUsesTheModelEngineAndHonorsCpuInference()
    {
        using var original = new TrackingEngine();
        using var training = new TrackingEngine();
        using var lease = ModelEngineLease.Create(training, ownsEngine: false);
        using var result = new AiModelResult<float, Tensor<float>, Tensor<float>>();
        result.BindModelEngine(lease, enableForInference: false);
        var layers = new List<LayerBase<float>>();
        var network = new VimNetwork<float>(original, layers, new VimConfiguration
        {
            ImageHeight = 4, ImageWidth = 4, PatchSize = 2, Stride = 2, Dim = 4, Depth = 1
        });
        try
        {
            Assert.Same(original, network.Engine);
            using (result.EnterModelEngine(training: true))
            {
                Assert.Same(training, network.Engine);
                using (result.EnterModelEngine())
                {
                    Assert.IsType<CpuEngine>(network.Engine);
                    Assert.Same(AiDotNetEngine.Current, network.Engine);
                    using var tokens = new Tensor<float>(new[] { 1, 5, 4 });
                    tokens[0, 2, 1] = 7f;
                    using var features = network.ClassFeatures(tokens);
                    Assert.Equal(7f, features[0, 1]);
                }
                Assert.Same(training, network.Engine);
            }
            Assert.Same(original, network.Engine);
        }
        finally
        {
            foreach (var layer in layers)
                (layer as IDisposable)?.Dispose();
        }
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

#if NET
/// <summary>The outputs of a result outlive it.</summary>
[Collection("EngineCurrentGlobalState")]
public class ModelEngineOutputTests
{
    // Stands in for a GPU: hands out data until it is disposed, as a real device does.
    public class DeviceDouble : DispatchProxy
    {
        internal bool Disposed { get; private set; }

        protected override object? Invoke(MethodInfo? method, object?[]? args)
        {
            switch (method?.Name)
            {
                case "get_IsAvailable": return !Disposed;
                case "Dispose": Disposed = true; return null;
                case "DownloadBuffer" when Disposed: throw new ObjectDisposedException(nameof(DeviceDouble));
                case "DownloadBuffer" when method.ReturnType == typeof(float[]): return new float[] { 1, 2, 3 };
                default: return Default(method);
            }
        }
    }

    internal static object? Default(MethodInfo? method)
        => method is { ReturnType: { IsValueType: true } type } && type != typeof(void) ? Activator.CreateInstance(type) : null;

    // Here and not beside the CUDA cases: the two-card CI job fails when a test of that class is skipped.
    [SkippableTheory]
    [InlineData(GpuDeviceType.OpenCL, GpuBackendType.None)]
    [InlineData(GpuDeviceType.Auto, GpuBackendType.OpenCl)]
    public void OpenClPredictionIsReadableAfterItsResultIsDisposed(GpuDeviceType type, GpuBackendType required)
        => GpuDeviceIndexSelectionTests.VerifyPredictionOutlivesItsResult(type, 0, required);

    [Fact]
    public void OutputStillOnTheDeviceIsReadableAfterItsResultIsDisposed()
    {
        var backend = DispatchProxy.Create<IDirectGpuBackend, DeviceDouble>();
        var buffer = DispatchProxy.Create<IGpuBuffer, DeviceDouble>();
        var device = new DirectGpuEngine(backend);
        using var lease = GpuDeviceSelection.CreateLease(new DirectGpuTensorEngine(device), device, null);
        var output = Tensor<double>.CreateGpuResident(new[] { 3 });
        HostSync.Register(output.DataVector, _ => output.DataVector.MaterializeBacking(
            Array.ConvertAll(backend.DownloadBuffer(buffer), value => (double)value)));
        using var result = new AiModelResult<double, Matrix<double>, Vector<double>> { Model = new MockFullModel(_ => output.DataVector) };
        result.BindModelEngine(lease);
        lease.Dispose();

        result.Predict(new Matrix<double>(3, 5));
        Assert.True(HostSync.IsPending(output.DataVector));
        result.Dispose();

        Assert.Equal(new double[] { 1, 2, 3 }, output.ToArray());
    }

    private sealed class TrackingGpuStateOptimizer : AiDotNet.Optimizers.AdamWOptimizer<float, Tensor<float>, Tensor<float>>
    {
        internal int DisposeGpuStateCalls;

        public TrackingGpuStateOptimizer(IFullModel<float, Tensor<float>, Tensor<float>>? model)
            : base(model) { }

        public override void DisposeGpuState()
        {
            Interlocked.Increment(ref DisposeGpuStateCalls);
            base.DisposeGpuState();
        }
    }

    [Fact]
    public void DisposingNeuralNetwork_ReleasesOwnedOptimizerGpuState()
    {
        var layers = new List<ILayer<float>>
        {
            new DenseLayer<float>(4, (IActivationFunction<float>)new TanhActivation<float>()),
            new DenseLayer<float>(2, (IActivationFunction<float>)new IdentityActivation<float>())
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple, inputSize: 3, outputSize: 2, layers: layers);
        var optimizer = new TrackingGpuStateOptimizer(null);
        var model = new NeuralNetwork<float>(arch, optimizer: optimizer, lossFunction: new MeanSquaredErrorLoss<float>());
        var result = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu })
            .BuildForInference();

        Assert.Equal(0, optimizer.DisposeGpuStateCalls);
        result.Dispose();
        Assert.Equal(1, optimizer.DisposeGpuStateCalls);
    }
}
#endif

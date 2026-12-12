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

/// <summary>
/// <see cref="GpuAccelerationConfig.DeviceIndex"/> selects the CUDA device a build runs on. Needs two CUDA devices; skips
/// otherwise.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class GpuDeviceIndexSelectionTests
{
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
        var saved = AiDotNetEngine.Current;
        // The test assembly sets the AIDOTNET_DISABLE_GPU opt-out at load; this test lifts it for its build.
        var disableGpu = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            AiDotNetEngine.Current = new CpuEngine();

            var layers = new List<ILayer<float>> { new DenseLayer<float>(4, (IActivationFunction<float>)new TanhActivation<float>()), new DenseLayer<float>(2, (IActivationFunction<float>)new IdentityActivation<float>()) };
            var architecture = new NeuralNetworkArchitecture<float>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Simple, inputSize: 3, outputSize: 2, layers: layers);
            using var model = new NeuralNetwork<float>(architecture, lossFunction: new MeanSquaredErrorLoss<float>());
            var xs = new Tensor<float>[8];
            var ys = new Tensor<float>[8];
            for (int i = 0; i < xs.Length; i++)
            {
                xs[i] = new Tensor<float>(new[] { 3 }, new Vector<float>(new float[] { i, 1 - i, 0.5f * i }));
                ys[i] = new Tensor<float>(new[] { 2 }, new Vector<float>(new float[] { 0.1f * i, -0.1f * i }));
            }

            await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureLossFunction(new MeanSquaredErrorLoss<float>())
                .ConfigureDataLoader(
                    new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(xs.Length, (i, _) => Task.FromResult((xs[i], ys[i])), 4),
                    new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 1 })
                .ConfigureGpuAcceleration(new GpuAccelerationConfig { DeviceIndex = 1 })
                .BuildAsync();

            Assert.Equal(1, GpuDeviceSelection.CurrentCudaDeviceOrdinal());
            var a = new Tensor<float>(new[] { 2, 2 }, new Vector<float>(new float[] { 1, 2, 3, 4 }));
            Assert.Equal(new float[] { 7, 10, 15, 22 }, AiDotNetEngine.Current.TensorMatMul(a, a).ToArray());

            // Asking for device 0 moves it back.
            GpuDeviceSelection.ApplyRequestedDevice(new GpuAccelerationConfig { DeviceIndex = 0 });
            Assert.Equal(0, GpuDeviceSelection.CurrentCudaDeviceOrdinal());
        }
        finally
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", disableGpu);
            AiDotNetEngine.Current = saved;
        }
    }

    [SkippableFact]
    public void MissingDevice_FallsBackWithoutThrowing()
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "Needs CUDA.");
        var saved = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = new CpuEngine();
            GpuDeviceSelection.ApplyRequestedDevice(new GpuAccelerationConfig { DeviceIndex = 64 });
            Assert.Null(GpuDeviceSelection.CurrentCudaDeviceOrdinal());
        }
        finally
        {
            AiDotNetEngine.Current = saved;
        }
    }

    [Fact]
    public void NegativeIndex_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            () => GpuDeviceSelection.ApplyRequestedDevice(new GpuAccelerationConfig { DeviceIndex = -1 }));
    }
}

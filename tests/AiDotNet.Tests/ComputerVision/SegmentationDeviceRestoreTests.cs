using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.ComputerVision;

[Collection("EngineCurrentGlobalState")]
[Trait("Category", "GPU")]
public sealed class SegmentationDeviceRestoreTests
{
    private readonly ITestOutputHelper _output;

    public SegmentationDeviceRestoreTests(ITestOutputHelper output) => _output = output;

    [Theory]
    [InlineData(true, DiffusionPredictionType.Epsilon)]
    [InlineData(false, DiffusionPredictionType.Sample)]
    public Task MedSegMaskSurvivesCpuToCudaAndBack(bool medical, DiffusionPredictionType target)
        => Cross<double>(() => MedSegDiffV2FacadeTests.Builder(medical, target),
            MedSegDiffV2FacadeTests.Train, () => MedSegDiffV2FacadeTests.Images(3));

    [Fact]
    public Task UMambaMaskSurvivesCpuToCudaAndBack()
        => Cross<float>(() => UMambaFacadeTests.Builder(UMambaVariant.Enc),
            UMambaFacadeTests.Train, () => UMambaFacadeTests.Images(3));

    private async Task Cross<T>(
        Func<AiModelBuilder<T, Tensor<T>, Tensor<T>>> configure,
        Func<AiModelBuilder<T, Tensor<T>, Tensor<T>>, Task<AiModelResult<T, Tensor<T>, Tensor<T>>>> train,
        Func<Tensor<T>> input)
    {
        var previous = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            var caller = new CpuEngine();
            using var scope = AiDotNetEngine.UseInCurrentContext(caller);
            var cpu = new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu };
            var cuda = new GpuAccelerationConfig
            {
                DeviceIndex = 0, DeviceType = GpuDeviceType.CUDA, UsageLevel = GpuUsageLevel.AlwaysGpu
            };

            T[] Predict(AiModelResult<T, Tensor<T>, Tensor<T>> result, bool expectCuda)
            {
                Assert.Same(caller, AiDotNetEngine.Current);
                using (result.EnterModelEngine())
                {
                    if (expectCuda)
                        Assert.Equal(0, GpuDeviceSelection.CurrentCudaDeviceOrdinal());
                    else
                        Assert.IsType<CpuEngine>(AiDotNetEngine.Current);
                }
                using var image = input();
                var values = result.Predict(image).ToArray();
                Assert.Equal(2 * 32 * 32, values.Length);
                Assert.All(values, value => Assert.True(!double.IsNaN(Convert.ToDouble(value)) && !double.IsInfinity(Convert.ToDouble(value))));
                Assert.Same(caller, AiDotNetEngine.Current);
                return values;
            }

            var builder = configure();
            builder.ConfigureGpuAcceleration(cpu);
            using var trained = await train(builder);
            var before = Predict(trained, false);
            var gpuLoader = new AiModelBuilder<T, Tensor<T>, Tensor<T>>();
            gpuLoader.ConfigureGpuAcceleration(cuda);
            using var onGpu = gpuLoader.DeserializeModel(trained.Serialize());
            var after = Predict(onGpu, true);
            Assert.Equal(after, Predict(onGpu, true));
            _output.WriteLine("Largest score difference on CUDA {0:R}",
                before.Zip(after, (a, b) => Math.Abs(Convert.ToDouble(a) - Convert.ToDouble(b))).Max());
            var cpuLoader = new AiModelBuilder<T, Tensor<T>, Tensor<T>>();
            cpuLoader.ConfigureGpuAcceleration(cpu);
            using var onCpu = cpuLoader.DeserializeModel(onGpu.Serialize());
            Assert.Equal(before, Predict(onCpu, false));
            Assert.Equal(before, Predict(trained, false));

            // The application chooses foreground exactly when its score beats background.
            int area = before.Length / 2;
            for (int i = 0; i < area; i++)
                Assert.Equal(Convert.ToDouble(before[i]) < Convert.ToDouble(before[area + i]),
                    Convert.ToDouble(after[i]) < Convert.ToDouble(after[area + i]));
        }
        finally
        {
            AiDotNetEngine.CancelDeferredGpuAutoDetection();
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", previous);
        }
    }
}

using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Data.Loaders;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

[Collection("InferenceArena")]
public sealed class UMambaFacadeTests
{
    private const int Side = 32;
    private const int Area = Side * Side;

    internal static Tensor<float> Images(params int[] offsets) => new(
        offsets.SelectMany(offset => Enumerable.Range(0, 3 * Area)
            .Select(i => (float)(0.5 + 0.45 * Math.Sin(i * 0.17 + offset)))).ToArray(),
        new[] { offsets.Length, 3, Side, Side });

    internal static AiModelBuilder<float, Tensor<float>, Tensor<float>> Builder(UMambaVariant variant)
    {
        var architecture = new NeuralNetworkArchitecture<float>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.ImageSegmentation, inputHeight: Side, inputWidth: Side,
            inputDepth: 3, outputSize: 2) { RandomSeed = 401 };
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
        builder.ConfigureModel(new UMamba<float>(architecture, options: new UMambaOptions
        {
            Seed = 401, Variant = variant, SpatialDimensions = 2, NumClasses = 2
        }));
        return builder;
    }

    internal static async Task<AiModelResult<float, Tensor<float>, Tensor<float>>> Train(
        AiModelBuilder<float, Tensor<float>, Tensor<float>> builder)
    {
        var loader = DataLoaders.Streaming<float, Tensor<float>, Tensor<float>>(2, (row, token) =>
        {
            using var source = Images(row);
            var pixels = new Tensor<float>(source.ToArray(), new[] { 3, Side, Side });
            var mask = new float[2 * Area];
            for (int i = 0; i < Area; i++)
                mask[i + (i % Side > 8 + row ? Area : 0)] = 1;
            return Task.FromResult((pixels, new Tensor<float>(mask, new[] { 2, Side, Side })));
        }, 2);
        return await builder
            .ConfigureDataLoader(loader, new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                MaxSteps = 1, Seed = 401
            })
            .BuildAsync();
    }

    [Theory]
    [InlineData(UMambaVariant.Enc)]
    [InlineData(UMambaVariant.Bot)]
    public async Task TrainedOutlineSurvivesCloneFreshLoadAndConfiguredReceiver(UMambaVariant variant)
    {
        var caller = AiDotNetEngine.Current;
        using var image = Images(3);
        using var batch = Images(9, 3);
        float[] initial;
        using (var untrained = Builder(variant).BuildForInference())
            initial = untrained.Predict(image).ToArray();

        using var trained = await Train(Builder(variant));
        var expected = trained.Predict(image).ToArray();
        Assert.NotEqual(initial, expected);
        Assert.Equal(2 * Area, expected.Length);
        Assert.All(expected, score => Assert.True(!float.IsNaN(score) && !float.IsInfinity(score)));
        var scores = trained.Predict(batch).ToArray();
        Assert.Equal(4 * Area, scores.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            // Match the float precision contract in NeuralNetworkModelTestBase.
            var error = Math.Abs(expected[i] - scores[2 * Area + i]);
            Assert.InRange(error, 0f, 1e-5f * Math.Max(1f, Math.Abs(expected[i])));
        }
        for (int i = 0; i < Area; i++)
            Assert.Equal(expected[i] < expected[Area + i], scores[2 * Area + i] < scores[3 * Area + i]);
        Assert.Same(caller, AiDotNetEngine.Current);

        var saved = trained.Serialize();
        using (var cloned = Assert.IsType<AiModelResult<float, Tensor<float>, Tensor<float>>>(trained.Clone()))
            Assert.Equal(expected, cloned.Predict(image).ToArray());
        Assert.Same(caller, AiDotNetEngine.Current);
        using (var reopened = new AiModelBuilder<float, Tensor<float>, Tensor<float>>().DeserializeModel(saved))
            Assert.Equal(expected, reopened.Predict(image).ToArray());
        Assert.Same(caller, AiDotNetEngine.Current);
        using var receiver = Builder(variant).BuildForInference();
        receiver.Deserialize(saved);
        Assert.Equal(expected, receiver.Predict(image).ToArray());
        Assert.Equal(expected, trained.Predict(image).ToArray());
        Assert.Same(caller, AiDotNetEngine.Current);
    }
}

[Collection("EngineCurrentGlobalState")]
[Trait("Category", "GPU")]
public sealed class UMambaDeviceTests
{
    [Fact]
    public async Task EncoderTrainingAndRestoreStayBoundToTheChosenDevice()
    {
        var previous = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            var caller = new CpuEngine();
            using var scope = AiDotNetEngine.UseInCurrentContext(caller);
            var device = new GpuAccelerationConfig
            {
                DeviceIndex = 0, DeviceType = GpuDeviceType.CUDA, UsageLevel = GpuUsageLevel.AlwaysGpu
            };
            var builder = UMambaFacadeTests.Builder(UMambaVariant.Enc);
            builder.ConfigureGpuAcceleration(device);
            using var trained = await UMambaFacadeTests.Train(builder);
            using var image = UMambaFacadeTests.Images(3);
            var expected = trained.Predict(image).ToArray();
            Assert.All(expected, score => Assert.True(!float.IsNaN(score) && !float.IsInfinity(score)));
            using var clone = Assert.IsType<AiModelResult<float, Tensor<float>, Tensor<float>>>(trained.Clone());
            var loader = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
            loader.ConfigureGpuAcceleration(device);
            using var restored = loader.DeserializeModel(trained.Serialize());
            foreach (var result in new[] { trained, clone, restored })
            {
                Assert.Same(caller, AiDotNetEngine.Current);
                using (result.EnterModelEngine()) Assert.Equal(0, GpuDeviceSelection.CurrentCudaDeviceOrdinal());
                Assert.Equal(expected, result.Predict(image).ToArray());
                Assert.Same(caller, AiDotNetEngine.Current);
            }
        }
        finally
        {
            AiDotNetEngine.CancelDeferredGpuAutoDetection();
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", previous);
        }
    }
}

using AiDotNet.Diffusion.SuperResolution;
using AiDotNet.Models.Options;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.SizeOptions;

/// <summary>
/// Building and counting Upscale-A-Video must not allocate its weights: the paper-scale U-Net is about 3.2 GB as float,
/// and before the fix registering its components for <c>ParameterCount</c> ran a conditioned forward pass that allocated
/// all of it.
/// </summary>
public class UpscaleAVideoLazyCountTests
{
#if NET5_0_OR_GREATER
    [Fact]
    public void PaperScale_CountingDoesNotAllocateTheWeights()
    {
        long before = GC.GetAllocatedBytesForCurrentThread();
        using var model = new UpscaleAVideoModel<float>();
        long count = model.ParameterCount;
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        Assert.Equal(DiffusionModelCatalog.PaperParameterCounts["AiDotNet.Diffusion.SuperResolution.UpscaleAVideoModel"], count);
        Assert.True(allocated < 256L * 1024 * 1024,
            $"Counting a paper-scale Upscale-A-Video allocated {allocated / (1024 * 1024)} MB.");
    }
#endif

    [Fact]
    public void Count_MatchesTheWeightsTheRegistryStreams()
    {
        var options = new DiffusionModelOptions<float>
        {
            NoisePredictor = new DiffusionNoisePredictorOptions { BaseChannels = 32, NumResBlocks = 1, NumHeads = 2 },
            Vae = new DiffusionVaeOptions { BaseChannels = 32, NumResBlocksPerLevel = 1, NumTemporalLayers = 1 },
        };
        using var model = new UpscaleAVideoModel<float>(options: options);
        long declared = model.ParameterCount;

        long streamed = 0;
        foreach (var chunk in model.GetParameterChunks())
            streamed += chunk.Length;

        Assert.Equal(streamed, declared);
        Assert.Equal(streamed, model.GetParameters().Length);
    }
}

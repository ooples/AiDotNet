using AiDotNet.Diffusion.ImageEditing;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Transformers;

/// <summary>BrushEdit draws with BrushNetX's network, which <see cref="BrushNetModelPaperTests"/> compares with the official code.
/// <see cref="BrushNetModelTrainingTests"/> tests its planner.</summary>
public class BrushEditModelPaperTests
{
    [Fact]
    public void TheDefaultModel_HasThePublishedNetworks()
    {
        var model = new BrushEditModel<float>();
        Assert.Equal(859520964L + 618830080L + 83653863L, model.ParameterCount);
        var unet = Assert.IsType<BrushNetNoisePredictor<float>>(model.NoisePredictor).GetTextToImageNetwork();
        Assert.Equal((4, 4, 320, 768), (unet.InputChannels, unet.OutputChannels, unet.BaseChannels, unet.ContextDimension));
        Assert.Equal(7.5, model.GuidanceScale);
        Assert.IsType<DDIMScheduler<float>>(model.Scheduler);
    }
}

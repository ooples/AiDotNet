using AiDotNet.Diffusion.ImageEditing;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Transformers;

/// <summary>BrushNetX's published configuration, brushnetX/config.json of TencentARC/BrushEdit, is Stable Diffusion 1.5's. Its network is
/// compared with the official code in <see cref="BrushNetModelPaperTests"/>.</summary>
public class BrushNetXModelPaperTests
{
    [Fact]
    public void TheDefaultModel_HasThePublishedNetworks()
    {
        var model = new BrushNetXModel<float>();
        Assert.Equal(859520964L + 618830080L + 83653863L, model.ParameterCount);
        var unet = Assert.IsType<BrushNetNoisePredictor<float>>(model.NoisePredictor).GetTextToImageNetwork();
        Assert.Equal((4, 4, 320, 768), (unet.InputChannels, unet.OutputChannels, unet.BaseChannels, unet.ContextDimension));
        Assert.Equal(7.5, model.GuidanceScale);
        Assert.IsType<DDIMScheduler<float>>(model.Scheduler);
    }
}

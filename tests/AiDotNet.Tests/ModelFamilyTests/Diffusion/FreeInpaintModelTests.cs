using AiDotNet.Diffusion;
using AiDotNet.Diffusion.ImageEditing;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Diffusion;

public class FreeInpaintModelTests : UnfinishedDiffusionModelTestBase
{
    protected override LatentDiffusionModelBase<float> CreateModel() => new FreeInpaintModel<float>(options: SmallOptions);
}

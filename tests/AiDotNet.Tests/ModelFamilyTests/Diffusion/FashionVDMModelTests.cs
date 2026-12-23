using AiDotNet.Diffusion;
using AiDotNet.Diffusion.VirtualTryOn;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Diffusion;

public class FashionVDMModelTests : UnfinishedDiffusionModelTestBase
{
    protected override LatentDiffusionModelBase<float> CreateModel() => new FashionVDMModel<float>(options: SmallOptions);
}

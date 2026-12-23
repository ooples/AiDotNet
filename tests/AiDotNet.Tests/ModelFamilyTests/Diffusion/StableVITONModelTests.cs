using AiDotNet.Diffusion;
using AiDotNet.Diffusion.VirtualTryOn;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Diffusion;

public class StableVITONModelTests : UnfinishedDiffusionModelTestBase
{
    protected override LatentDiffusionModelBase<float> CreateModel() => new StableVITONModel<float>(options: SmallOptions);
}

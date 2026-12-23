using AiDotNet.Diffusion;
using AiDotNet.Diffusion.VirtualTryOn;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Diffusion;

public class CATDMModelTests : UnfinishedDiffusionModelTestBase
{
    protected override LatentDiffusionModelBase<float> CreateModel() => new CATDMModel<float>(options: SmallOptions);
}

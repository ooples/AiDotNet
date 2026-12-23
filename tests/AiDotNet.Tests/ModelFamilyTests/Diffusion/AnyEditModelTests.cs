using AiDotNet.Diffusion;
using AiDotNet.Diffusion.ImageEditing;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Diffusion;

public class AnyEditModelTests : UnfinishedDiffusionModelTestBase
{
    protected override LatentDiffusionModelBase<float> CreateModel() => new AnyEditModel<float>(options: SmallOptions);
}

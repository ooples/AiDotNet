using AiDotNet.Diffusion.Control;
using AiDotNet.Diffusion.Guidance;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.Diffusion.Models;

/// <summary>
/// Contract tests for Phase 3 guidance methods and control models.
/// </summary>
public class ControlModelContractTests : DiffusionUnitTestBase
{
    #region Guidance Method Tests

    [Fact(Timeout = 120000)]
    public async Task PerturbedAttentionGuidance_DefaultConstructor_CreatesValid()
    {
        var guidance = new PerturbedAttentionGuidance<float>();

        Assert.NotNull(guidance);
    }

    [Fact(Timeout = 120000)]
    public async Task SelfAttentionGuidance_DefaultConstructor_CreatesValid()
    {
        var guidance = new SelfAttentionGuidance<float>();

        Assert.NotNull(guidance);
    }

    [Fact(Timeout = 120000)]
    public async Task DynamicCFGScheduler_DefaultConstructor_CreatesValid()
    {
        var scheduler = new DynamicCFGScheduler<float>();

        Assert.NotNull(scheduler);
    }

    [Fact(Timeout = 120000)]
    public async Task RescaledCFG_DefaultConstructor_CreatesValid()
    {
        var cfg = new RescaledCFG<float>();

        Assert.NotNull(cfg);
    }

    [Fact(Timeout = 120000)]
    public async Task AdaptiveProjectedGuidance_DefaultConstructor_CreatesValid()
    {
        var guidance = new AdaptiveProjectedGuidance<float>();

        Assert.NotNull(guidance);
    }

    #endregion

    #region New Control Model Constructor Tests

    [Fact(Timeout = 120000)]
    public async Task ControlNetPlusPlusModel_DefaultConstructor_CreatesValidModel()
    {
        var model = new ControlNetPlusPlusModel<float>();

        Assert.NotNull(model);
        Assert.NotNull(model.NoisePredictor);
        Assert.NotNull(model.VAE);
        Assert.Equal(4, model.LatentChannels);
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    // HeavyTimeout (#1706): Flux backbone (~12B params ~= 48 GB fp32) — constructing it alone exceeds
    // the 16 GB PR runner, which SIGTERM-cancelled the 03b shard. Runs in the nightly HeavyTimeout lane.
    [Trait("Category", "HeavyTimeout")]
    public async Task ControlNetFluxModel_DefaultConstructor_CreatesValidModel()
    {
        var model = new ControlNetFluxModel<float>();

        Assert.NotNull(model);
        Assert.NotNull(model.NoisePredictor);
        Assert.NotNull(model.VAE);
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    // HeavyTimeout (#1706): SD3 MMDiT backbone (billions of params) — constructing it alone exceeds the
    // 16 GB PR runner, which SIGTERM-cancelled the 03b shard. Runs in the nightly HeavyTimeout lane.
    [Trait("Category", "HeavyTimeout")]
    public async Task ControlNetSD3Model_DefaultConstructor_CreatesValidModel()
    {
        var model = new ControlNetSD3Model<float>();

        Assert.NotNull(model);
        Assert.NotNull(model.NoisePredictor);
        Assert.NotNull(model.VAE);
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task ControlNetUnionProModel_DefaultConstructor_CreatesValidModel()
    {
        var model = new ControlNetUnionProModel<float>();

        Assert.NotNull(model);
        Assert.NotNull(model.NoisePredictor);
        Assert.NotNull(model.VAE);
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task IPAdapterPlusModel_DefaultConstructor_CreatesValidModel()
    {
        var model = new IPAdapterPlusModel<float>();

        Assert.NotNull(model);
        Assert.NotNull(model.NoisePredictor);
        Assert.NotNull(model.VAE);
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task IPAdapterFaceIDPlusModel_DefaultConstructor_CreatesValidModel()
    {
        var model = new IPAdapterFaceIDPlusModel<float>();

        Assert.NotNull(model);
        Assert.NotNull(model.NoisePredictor);
        Assert.NotNull(model.VAE);
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task ControlNetLiteModel_DefaultConstructor_CreatesValidModel()
    {
        var model = new ControlNetLiteModel<float>();

        Assert.NotNull(model);
        Assert.NotNull(model.NoisePredictor);
        Assert.NotNull(model.VAE);
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task ControlNetQRModel_DefaultConstructor_CreatesValidModel()
    {
        var model = new ControlNetQRModel<float>();

        Assert.NotNull(model);
        Assert.NotNull(model.NoisePredictor);
        Assert.NotNull(model.VAE);
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task ReferenceOnlyModel_DefaultConstructor_CreatesValidModel()
    {
        var model = new ReferenceOnlyModel<float>();

        Assert.NotNull(model);
        Assert.NotNull(model.NoisePredictor);
        Assert.NotNull(model.VAE);
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task StyleAlignedModel_DefaultConstructor_CreatesValidModel()
    {
        var model = new StyleAlignedModel<float>();

        Assert.NotNull(model);
        Assert.NotNull(model.NoisePredictor);
        Assert.NotNull(model.VAE);
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task ControlNetTileModel_DefaultConstructor_CreatesValidModel()
    {
        var model = new ControlNetTileModel<float>();

        Assert.NotNull(model);
        Assert.NotNull(model.NoisePredictor);
        Assert.NotNull(model.VAE);
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task ControlNetInpaintingModel_DefaultConstructor_CreatesValidModel()
    {
        var model = new ControlNetInpaintingModel<float>();

        Assert.NotNull(model);
        Assert.NotNull(model.NoisePredictor);
        Assert.NotNull(model.VAE);
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task ControlNeXtModel_DefaultConstructor_CreatesValidModel()
    {
        var model = new ControlNeXtModel<float>();

        Assert.NotNull(model);
        Assert.NotNull(model.NoisePredictor);
        Assert.NotNull(model.VAE);
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task ControlARModel_DefaultConstructor_CreatesValidModel()
    {
        var model = new ControlARModel<float>();

        Assert.NotNull(model);
        Assert.NotNull(model.NoisePredictor);
        Assert.NotNull(model.VAE);
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    // HeavyTimeout (#1706): Flux backbone (~12B params ~= 48 GB fp32) — constructing it alone exceeds
    // the 16 GB PR runner, which SIGTERM-cancelled the 03b shard. Runs in the nightly HeavyTimeout lane.
    [Trait("Category", "HeavyTimeout")]
    public async Task ControlNetPlusPlusFluxModel_DefaultConstructor_CreatesValidModel()
    {
        var model = new ControlNetPlusPlusFluxModel<float>();

        Assert.NotNull(model);
        Assert.NotNull(model.NoisePredictor);
        Assert.NotNull(model.VAE);
        Assert.True(model.ParameterCount > 0);
    }

    #endregion

    #region Clone Contract Tests

    [Fact(Timeout = 120000)]
    public async Task ControlNetPlusPlusModel_Clone_CreatesIndependentCopy()
    {
        // Clone semantics do not require allocating the production 865M-parameter SD 1.5 U-Net.
        // Keep the real ControlNet++ encoder while injecting the same small UNet/VAE contracts used
        // by the diffusion parameter tests; this still detects missing component state and sharing.
        var model = new ControlNetPlusPlusModel<float>(
            baseUNet: new UNetNoisePredictor<float>(
                inputChannels: 4,
                outputChannels: 4,
                baseChannels: 8,
                channelMultipliers: [1],
                numResBlocks: 1,
                attentionResolutions: [],
                contextDim: 0,
                numHeads: 1,
                inputHeight: 8),
            vae: new StandardVAE<float>(
                inputChannels: 3,
                latentChannels: 4,
                baseChannels: 8,
                channelMultipliers: [1],
                numResBlocksPerLevel: 1),
            seed: 42);
        var clone = model.Clone();

        Assert.NotNull(clone);
        Assert.NotSame(model, clone);
        Assert.Equal(model.ParameterCount, clone.ParameterCount); // long==long: (int) truncated valid >2.1B (e.g. 12B FLUX) counts
    }

    [Fact(Timeout = 120000)]
    // HeavyTimeout (#1706): Clone constructs a second ~12B-param Flux model — exceeds the 16 GB PR
    // runner, which SIGTERM-cancelled the 03b shard. Runs in the nightly HeavyTimeout lane.
    [Trait("Category", "HeavyTimeout")]
    public async Task ControlNetFluxModel_Clone_CreatesIndependentCopy()
    {
        var model = new ControlNetFluxModel<float>();
        // The ControlNet's zero-initialized control embedding. Marked, so that a clone which shares nothing (and
        // would report the same count and the same zeros) is told apart from one that carries the source.
        var sourceConv = model.ControlNet.ControlInputEmbedding;
        sourceConv.MaterializeParameters(); // the zero layer allocates on first use
        var marked = new Vector<float>(checked((int)sourceConv.ParameterCount));
        for (int i = 0; i < marked.Length; i++) marked[i] = 0.25f + (i % 251) * 0.003f;
        sourceConv.SetParameters(marked);

        var clone = model.Clone();

        Assert.NotNull(clone);
        Assert.NotSame(model, clone);
        Assert.Equal(model.ParameterCount, clone.ParameterCount); // long==long: (int) truncated valid >2.1B (e.g. 12B FLUX) counts

        var cloneConv = Assert.IsType<ControlNetFluxModel<float>>(clone).ControlNet.ControlInputEmbedding;
        Assert.NotSame(sourceConv, cloneConv);
        Assert.Equal(marked.ToArray(), cloneConv.GetParameters().ToArray());

        // Independent: a write to either side leaves the other as it was.
        var cloneValues = new Vector<float>(marked.Length);
        for (int i = 0; i < cloneValues.Length; i++) cloneValues[i] = -0.75f + (i % 251) * 0.003f;
        cloneConv.SetParameters(cloneValues);
        Assert.Equal(marked.ToArray(), sourceConv.GetParameters().ToArray());

        var sourceValues = new Vector<float>(marked.Length);
        for (int i = 0; i < sourceValues.Length; i++) sourceValues[i] = 1.5f + (i % 251) * 0.003f;
        sourceConv.SetParameters(sourceValues);
        Assert.Equal(cloneValues.ToArray(), cloneConv.GetParameters().ToArray());
    }

    #endregion

    #region Missing Model Coverage Tests

    [Fact(Timeout = 120000)]
    public async Task IPAdapterModel_DefaultConstructor_CreatesValidModel()
    {
        var model = new IPAdapterModel<float>();

        Assert.NotNull(model);
        Assert.NotNull(model.NoisePredictor);
        Assert.NotNull(model.VAE);
        Assert.True(model.ParameterCount > 0);
    }

    #endregion
}

using System.Linq;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.Control;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.PaperFidelity;

/// <summary>Small transformers for the transformer ControlNet tests.</summary>
internal static class SmallTransformerParts
{
    internal static FluxDoubleStreamPredictor<float> Flux() =>
        new(inputChannels: 16, hiddenSize: 64, numJointLayers: 2, numSingleLayers: 2, numHeads: 4, contextDim: 32, seed: 1);

    internal static MMDiTXNoisePredictor<float> SD3() =>
        new(inputChannels: 16, contextDim: 32, seed: 1, hiddenSizeOverride: 64, numLayersOverride: 2, numHeadsOverride: 4);

    internal static StandardVAE<float> Vae() =>
        new(inputChannels: 3, latentChannels: 16, baseChannels: 8, channelMultipliers: new[] { 1, 2 },
            numResBlocksPerLevel: 1, seed: 1);
}

/// <summary>
/// The transformer ControlNets (diffusers' FluxControlNetModel and SD3ControlNetModel): a copy of the transformer's
/// first blocks reads the noisy latent plus the VAE-encoded control image through a zero-initialized embedding, and
/// zero-initialized linear layers turn each copied block's image tokens into residuals for the base's image tokens.
/// </summary>
public abstract class TransformerControlNetWiringTestBase : ControlWiringTestBase
{
    internal abstract TransformerControlNetBranch<float> Branch(DiffusionModelBase<float> model);

    internal override IParameterSource<float> ControlWeights(DiffusionModelBase<float> model) => Branch(model);

    internal override int[] LatentShape => new[] { 1, 16, 8, 8 };
    internal override int[] ControlShape => new[] { 1, 3, 16, 16 };

    [Fact]
    public void FreshCopy_StartsFromTheTransformersWeights_WithZeroProjections()
    {
        var model = CreateModel();
        var branch = Branch(model);
        Assert.False(branch.IsInitialized);

        PredictWithControl(model, Latent(5), Control(vertical: true), 1.0);

        Assert.True(branch.IsInitialized);
        foreach (var (source, copy) in branch.CopiedLayers())
            Assert.Equal(source.GetParameters().ToArray(), copy.GetParameters().ToArray());
        foreach (var layer in branch.ZeroProjections.Append(branch.ControlInputEmbedding))
            Assert.All(layer.GetParameters().ToArray(), v => Assert.Equal(0f, v));
    }
}

[Collection("FoundationScaleSerial")]
public class ControlNetFluxWiringTests : TransformerControlNetWiringTestBase
{
    internal override DiffusionModelBase<float> CreateModel() =>
        new ControlNetFluxModel<float>(predictor: SmallTransformerParts.Flux(), vae: SmallTransformerParts.Vae(), seed: 1);

    internal override TransformerControlNetBranch<float> Branch(DiffusionModelBase<float> model) =>
        ((ControlNetFluxModel<float>)model).ControlNet;

    internal override Tensor<float> PredictWithControl(
        DiffusionModelBase<float> model, Tensor<float> latent, Tensor<float> control, double strength) =>
        ((ControlNetFluxModel<float>)model).PredictNoiseWithControl(latent, 10, null, control, strength);

    internal override Tensor<float> GenerateWithControl(DiffusionModelBase<float> model, Tensor<float> control) =>
        ((ControlNetFluxModel<float>)model).GenerateWithControl(
            "", control, width: 16, height: 16, numInferenceSteps: 1, guidanceScale: 1.0, seed: 7);

    [Theory]
    [InlineData(null, 0, 28)]
    [InlineData(null, 3, 3)]
    [InlineData(2, 3, 2)]
    public void GenerateWithControl_TakesTheCallsStepsThenTheOptionsThenThePublished(int? requested, int inOptions, int expected)
    {
        var model = new ControlNetFluxModel<float>(
            options: new DiffusionModelOptions<float> { DefaultInferenceSteps = inOptions },
            predictor: SmallTransformerParts.Flux(), vae: SmallTransformerParts.Vae(), seed: 1);
        model.GenerateWithControl("", Control(vertical: true), width: 16, height: 16,
            numInferenceSteps: requested, guidanceScale: 1.0, seed: 7);
        Assert.Equal(expected, model.Scheduler.Timesteps.Length);
    }

    [Fact]
    public void CopiesAQuarterOfEachBlockStack()
    {
        // 2 double- and 2 single-stream blocks: one of each is copied (a quarter, rounded up), so each residual
        // serves both blocks of its stack.
        var model = CreateModel();
        var predictor = Assert.IsAssignableFrom<MMDiTNoisePredictor<float>>(((ILatentDiffusionModel<float>)model).NoisePredictor);
        var (joint, single) = Branch(model).ComputeResiduals(predictor, Latent(6), 10, null, new Tensor<float>(LatentShape));
        Assert.Single(joint);
        Assert.Single(single);
        Assert.Equal(new[] { 1, 16, 64 }, joint[0].Shape.ToArray());
    }
}

[Collection("FoundationScaleSerial")]
public class ControlNetPlusPlusFluxWiringTests : TransformerControlNetWiringTestBase
{
    internal override DiffusionModelBase<float> CreateModel() =>
        new ControlNetPlusPlusFluxModel<float>(predictor: SmallTransformerParts.Flux(), vae: SmallTransformerParts.Vae(), seed: 1);

    internal override TransformerControlNetBranch<float> Branch(DiffusionModelBase<float> model) =>
        ((ControlNetPlusPlusFluxModel<float>)model).ControlNet;

    internal override Tensor<float> PredictWithControl(
        DiffusionModelBase<float> model, Tensor<float> latent, Tensor<float> control, double strength) =>
        ((ControlNetPlusPlusFluxModel<float>)model).PredictNoiseWithControl(latent, 10, null, control, strength);

    internal override Tensor<float> GenerateWithControl(DiffusionModelBase<float> model, Tensor<float> control) =>
        ((ControlNetPlusPlusFluxModel<float>)model).GenerateWithControl(
            "", control, width: 16, height: 16, numInferenceSteps: 1, guidanceScale: 1.0, seed: 7);
}

[Collection("FoundationScaleSerial")]
public class ControlNetSD3WiringTests : TransformerControlNetWiringTestBase
{
    internal override DiffusionModelBase<float> CreateModel() =>
        new ControlNetSD3Model<float>(predictor: SmallTransformerParts.SD3(), vae: SmallTransformerParts.Vae(), seed: 1);

    internal override TransformerControlNetBranch<float> Branch(DiffusionModelBase<float> model) =>
        ((ControlNetSD3Model<float>)model).ControlNet;

    internal override Tensor<float> PredictWithControl(
        DiffusionModelBase<float> model, Tensor<float> latent, Tensor<float> control, double strength) =>
        ((ControlNetSD3Model<float>)model).PredictNoiseWithControl(latent, 10, null, control, strength);

    internal override Tensor<float> GenerateWithControl(DiffusionModelBase<float> model, Tensor<float> control) =>
        ((ControlNetSD3Model<float>)model).GenerateWithControl(
            "", control, width: 16, height: 16, numInferenceSteps: 1, guidanceScale: 1.0, seed: 7);

    [Theory]
    [InlineData(null, 0, 28)]
    [InlineData(null, 3, 3)]
    [InlineData(2, 3, 2)]
    public void GenerateWithControl_TakesTheCallsStepsThenTheOptionsThenThePublished(int? requested, int inOptions, int expected)
    {
        var model = new ControlNetSD3Model<float>(
            options: new DiffusionModelOptions<float> { DefaultInferenceSteps = inOptions },
            predictor: SmallTransformerParts.SD3(), vae: SmallTransformerParts.Vae(), seed: 1);
        model.GenerateWithControl("", Control(vertical: true), width: 16, height: 16,
            numInferenceSteps: requested, guidanceScale: 1.0, seed: 7);
        Assert.Equal(expected, model.Scheduler.Timesteps.Length);
    }
}

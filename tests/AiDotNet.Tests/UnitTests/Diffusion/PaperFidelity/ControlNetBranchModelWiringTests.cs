using AiDotNet.Diffusion;
using AiDotNet.Diffusion.Control;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.PaperFidelity;

/// <summary>Small U-Nets and VAEs for the control models' wiring tests.</summary>
internal static class SmallControlParts
{
    internal static UNetNoisePredictor<float> UNet(int inputChannels = 4, int outputChannels = 4) =>
        new(
            inputChannels: inputChannels, outputChannels: outputChannels, baseChannels: 32,
            channelMultipliers: new[] { 1, 2 }, numResBlocks: 1,
            attentionResolutions: new[] { 1 }, contextDim: 768, numHeads: 4, inputHeight: 16,
            seed: 42);

    internal static StandardVAE<float> Vae(int latentChannels = 4) =>
        new(
            inputChannels: 3, latentChannels: latentChannels, baseChannels: 16,
            channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: 42);

    /// <summary>A VAE with the paper's 8x downsampling, for models that encode an image of the control's size.</summary>
    internal static StandardVAE<float> Vae8x(int latentChannels = 4) =>
        new(
            inputChannels: 3, latentChannels: latentChannels, baseChannels: 8,
            channelMultipliers: new[] { 1, 2, 4, 4 }, numResBlocksPerLevel: 1, seed: 42);
}

/// <summary>
/// ControlNet-Tile (Zhang et al. 2023): the tile image is read by a ControlNet whose zero-convolution residuals are
/// added to the U-Net's skips and middle block.
/// </summary>
[Collection("FoundationScaleSerial")]
public class ControlNetTileWiringTests : ControlWiringTestBase
{
    internal override DiffusionModelBase<float> CreateModel() =>
        new ControlNetTileModel<float>(baseUNet: SmallControlParts.UNet(), vae: SmallControlParts.Vae(), seed: 42);

    internal override IParameterSource<float> ControlWeights(DiffusionModelBase<float> model) =>
        ((ControlNetTileModel<float>)model).ControlNet;

    internal override Tensor<float> PredictWithControl(
        DiffusionModelBase<float> model, Tensor<float> latent, Tensor<float> control, double strength) =>
        ((ControlNetTileModel<float>)model).PredictNoiseWithControl(latent, 10, null, control, strength);

    internal override Tensor<float> GenerateWithControl(DiffusionModelBase<float> model, Tensor<float> control) =>
        ((ControlNetTileModel<float>)model).GenerateWithControl(
            "", control, width: 128, height: 128, numInferenceSteps: 1, guidanceScale: 1.0, seed: 7);

    internal override int[] LatentShape => new[] { 1, 4, 16, 16 };
    internal override int[] ControlShape => new[] { 1, 3, 128, 128 };
}

/// <summary>ControlNet for QR codes: a ControlNet reading the single-channel QR pattern.</summary>
[Collection("FoundationScaleSerial")]
public class ControlNetQRWiringTests : ControlWiringTestBase
{
    internal override DiffusionModelBase<float> CreateModel() =>
        new ControlNetQRModel<float>(baseUNet: SmallControlParts.UNet(), vae: SmallControlParts.Vae(), seed: 42);

    internal override IParameterSource<float> ControlWeights(DiffusionModelBase<float> model) =>
        ((ControlNetQRModel<float>)model).ControlNet;

    internal override Tensor<float> PredictWithControl(
        DiffusionModelBase<float> model, Tensor<float> latent, Tensor<float> control, double strength) =>
        ((ControlNetQRModel<float>)model).PredictNoiseWithControl(latent, 10, null, control, strength);

    internal override Tensor<float> GenerateWithControl(DiffusionModelBase<float> model, Tensor<float> control) =>
        ((ControlNetQRModel<float>)model).GenerateWithControl(
            "", control, width: 128, height: 128, numInferenceSteps: 1, guidanceScale: 1.0, seed: 7);

    internal override int[] LatentShape => new[] { 1, 4, 16, 16 };
    internal override int[] ControlShape => new[] { 1, 1, 128, 128 };
}

/// <summary>ControlNet++ (Li et al. 2024): the ControlNet architecture, with a Canny edge map as control.</summary>
[Collection("FoundationScaleSerial")]
public class ControlNetPlusPlusWiringTests : ControlWiringTestBase
{
    internal override DiffusionModelBase<float> CreateModel() =>
        new ControlNetPlusPlusModel<float>(baseUNet: SmallControlParts.UNet(), vae: SmallControlParts.Vae(), seed: 42);

    internal override IParameterSource<float> ControlWeights(DiffusionModelBase<float> model) =>
        ((ControlNetPlusPlusModel<float>)model).ControlNet;

    internal override Tensor<float> PredictWithControl(
        DiffusionModelBase<float> model, Tensor<float> latent, Tensor<float> control, double strength) =>
        ((ControlNetPlusPlusModel<float>)model).PredictNoiseWithControl(latent, 10, null, control, strength);

    internal override Tensor<float> GenerateWithControl(DiffusionModelBase<float> model, Tensor<float> control) =>
        ((ControlNetPlusPlusModel<float>)model).GenerateWithControl(
            "", control, width: 128, height: 128, numInferenceSteps: 1, guidanceScale: 1.0, seed: 7);

    [Theory]
    [InlineData(null, 0, 20)]
    [InlineData(null, 3, 3)]
    [InlineData(2, 3, 2)]
    public void GenerateWithControl_TakesTheCallsStepsThenTheOptionsThenThePublished(int? requested, int inOptions, int expected)
    {
        var model = new ControlNetPlusPlusModel<float>(
            options: new DiffusionModelOptions<float> { DefaultInferenceSteps = inOptions },
            baseUNet: SmallControlParts.UNet(), vae: SmallControlParts.Vae(), seed: 42);
        model.GenerateWithControl("", Control(vertical: true), width: 128, height: 128,
            numInferenceSteps: requested, guidanceScale: 1.0, seed: 7);
        Assert.Equal(expected, model.Scheduler.Timesteps.Length);
    }

    internal override int[] LatentShape => new[] { 1, 4, 16, 16 };
    internal override int[] ControlShape => new[] { 1, 1, 128, 128 };
}

/// <summary>
/// ControlNet with an inpainting U-Net: the ControlNet's copy reads the U-Net's nine-channel input (noisy latent, mask,
/// masked-image latent), and its residuals act inside the inpainting U-Net.
/// </summary>
[Collection("FoundationScaleSerial")]
public class ControlNetInpaintingWiringTests : ControlWiringTestBase
{
    internal override DiffusionModelBase<float> CreateModel() =>
        new ControlNetInpaintingModel<float>(
            baseUNet: SmallControlParts.UNet(inputChannels: 9), vae: SmallControlParts.Vae8x(), seed: 42);

    internal override IParameterSource<float> ControlWeights(DiffusionModelBase<float> model) =>
        ((ControlNetInpaintingModel<float>)model).ControlNet;

    internal override Tensor<float> PredictWithControl(
        DiffusionModelBase<float> model, Tensor<float> latent, Tensor<float> control, double strength) =>
        ((ControlNetInpaintingModel<float>)model).PredictNoiseWithControl(latent, 10, null, control, strength);

    internal override Tensor<float> GenerateWithControl(DiffusionModelBase<float> model, Tensor<float> control)
    {
        var image = Random(new[] { 1, 3, 128, 128 }, seed: 11);
        var mask = new Tensor<float>(new[] { 1, 1, 128, 128 });
        for (int y = 32; y < 96; y++)
            for (int x = 32; x < 96; x++)
                mask[0, 0, y, x] = 1f;
        return ((ControlNetInpaintingModel<float>)model).InpaintWithControl(
            image, mask, control, "", numInferenceSteps: 1, guidanceScale: 1.0, seed: 7);
    }

    internal override int[] LatentShape => new[] { 1, 9, 16, 16 };
    internal override int[] ControlShape => new[] { 1, 1, 128, 128 };
}

/// <summary>
/// ControlNet-Union: one ControlNet for every control type, told the type by an embedding added to its time embedding.
/// </summary>
[Collection("FoundationScaleSerial")]
public class ControlNetUnionProWiringTests : ControlWiringTestBase
{
    internal override DiffusionModelBase<float> CreateModel() =>
        new ControlNetUnionProModel<float>(baseUNet: SmallControlParts.UNet(), vae: SmallControlParts.Vae(), seed: 42);

    internal override IParameterSource<float> ControlWeights(DiffusionModelBase<float> model) =>
        ((ControlNetUnionProModel<float>)model).ControlNet;

    internal override Tensor<float> PredictWithControl(
        DiffusionModelBase<float> model, Tensor<float> latent, Tensor<float> control, double strength) =>
        ((ControlNetUnionProModel<float>)model).PredictNoiseWithControl(
            latent, 10, null, new[] { control }, new[] { ControlType.Canny }, strength);

    internal override Tensor<float> GenerateWithControl(DiffusionModelBase<float> model, Tensor<float> control) =>
        ((ControlNetUnionProModel<float>)model).GenerateWithControl(
            "", control, ControlType.Canny, width: 128, height: 128, numInferenceSteps: 1, guidanceScale: 1.0, seed: 7);

    internal override int[] LatentShape => new[] { 1, 4, 16, 16 };
    internal override int[] ControlShape => new[] { 1, 3, 128, 128 };

    [Fact]
    public void ControlType_ChangesThePrediction()
    {
        // The same image read as a different condition type gives a different prediction: the type embedding reaches
        // the ControlNet's time embedding.
        var model = (ControlNetUnionProModel<float>)CreateModel();
        SetTrainedLikeWeights(model);
        var latent = Latent(5);
        var control = Control(vertical: true);

        var asEdges = model.PredictNoiseWithControl(latent, 10, null, new[] { control }, new[] { ControlType.Canny }).ToArray();
        var asDepth = model.PredictNoiseWithControl(latent, 10, null, new[] { control }, new[] { ControlType.Depth }).ToArray();

        Assert.NotEqual(asEdges, asDepth);
        Assert.Throws<System.ArgumentException>(() => model.PredictNoiseWithControl(
            latent, 10, null, new[] { control }, new[] { ControlType.QR }));
    }
}

using AiDotNet.Diffusion;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.SizeOptions;

/// <summary>
/// U-Nets VERIFIED AGAINST A REFERENCE: each model's default noise predictor has exactly the parameter count of the
/// released checkpoint's diffusers <c>UNet2DConditionModel</c> (built from the repository's unet/config.json with
/// diffusers 0.36). The catalog's <see cref="DiffusionModelCatalog.PaperParameterCounts"/> rows with a diffusers
/// comment verify whole models (U-Net plus VAE); these pin the U-Net alone, so a U-Net change cannot hide behind an
/// offsetting VAE change.
/// </summary>
public class DiffusionUNetReferenceCountTests
{
    /// <summary>Model, reference checkpoint, diffusers U-Net parameter count.</summary>
    internal static readonly (string Model, string Reference, long Count)[] Verified =
    {
        ("AiDotNet.Diffusion.TextToImage.StableDiffusion15Model", "stable-diffusion-v1-5/stable-diffusion-v1-5", 859_520_964L),
        ("AiDotNet.Diffusion.ImageEditing.InstructPix2PixModel", "timbrooks/instruct-pix2pix", 859_532_484L),
        ("AiDotNet.Diffusion.ImageEditing.PowerPaintModel",
            "JunhaoZhuang/PowerPaint-v1 (diffusers config: Sanster/PowerPaint-V1-stable-diffusion-inpainting)", 859_535_364L),
        ("AiDotNet.Diffusion.TextToImage.StableDiffusion2Model", "sd2-community/stable-diffusion-2-1", 865_910_724L),
        ("AiDotNet.Diffusion.FastGeneration.SDTurboModel", "stabilityai/sd-turbo", 865_910_724L),
        ("AiDotNet.Diffusion.TextToImage.SDXLModel", "stabilityai/stable-diffusion-xl-base-1.0", 2_567_463_684L),
        ("AiDotNet.Diffusion.FastGeneration.SDXLTurboModel", "stabilityai/sdxl-turbo", 2_567_463_684L),
        ("AiDotNet.Diffusion.TextToImage.PlaygroundV25Model", "playgroundai/playground-v2.5-1024px-aesthetic", 2_567_463_684L),
        ("AiDotNet.Diffusion.ImageEditing.SDXLInpaintingModel", "diffusers/stable-diffusion-xl-1.0-inpainting-0.1", 2_567_478_084L),
    };

    public static IEnumerable<object[]> VerifiedRows => Verified.Select(v => new object[] { v.Model, v.Reference, v.Count });

    [Theory]
    [MemberData(nameof(VerifiedRows))]
    public void DefaultUNet_EqualsTheReferenceCheckpoint(string model, string reference, long count)
    {
        using var built = DiffusionModelCatalog.Build(DiffusionModelCatalog.Find(model), options: null);
        var latent = Assert.IsAssignableFrom<LatentDiffusionModelBase<float>>(built);
        long actual = latent.NoisePredictor.ParameterCount;
        Assert.True(count == actual, $"{model}'s U-Net has {actual:N0} parameters; {reference}'s diffusers U-Net has {count:N0}.");
    }
}

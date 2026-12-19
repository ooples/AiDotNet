using AiDotNet.Diffusion;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.SizeOptions;

/// <summary>
/// U-Nets VERIFIED AGAINST A REFERENCE: each model's default noise predictor has exactly the parameter count of the
/// released checkpoint's diffusers <c>UNet2DConditionModel</c> (counted with diffusers 0.36 from the repository's
/// unet/config.json), unlike <see cref="DiffusionModelCatalog.PaperParameterCounts"/>, which is a regression snapshot
/// of whole models.
/// </summary>
/// <remarks>
/// <see cref="KnownGaps"/> lists U-Nets that match their reference except for a named, deliberate difference.
/// </remarks>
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
    };

    /// <summary>
    /// Model, reference checkpoint, expected count, and the gap: these SDXL derivatives do not feed SDXL's size and
    /// crop micro-conditioning, so their U-Nets omit add_embedding (5,245,440 parameters for SDXL base's 2816 inputs).
    /// </summary>
    internal static readonly (string Model, string Reference, long Count, string Gap)[] KnownGaps =
    {
        ("AiDotNet.Diffusion.FastGeneration.SDXLTurboModel", "stabilityai/sdxl-turbo", 2_567_463_684L - 5_245_440L,
            "no add_embedding (micro-conditioning not fed)"),
        ("AiDotNet.Diffusion.TextToImage.PlaygroundV25Model", "playgroundai/playground-v2.5-1024px-aesthetic",
            2_567_463_684L - 5_245_440L, "no add_embedding (micro-conditioning not fed)"),
        ("AiDotNet.Diffusion.ImageEditing.SDXLInpaintingModel", "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
            2_567_478_084L - 5_245_440L, "no add_embedding (micro-conditioning not fed)"),
    };

    public static IEnumerable<object[]> VerifiedRows => Verified.Select(v => new object[] { v.Model, v.Reference, v.Count });

    public static IEnumerable<object[]> GapRows => KnownGaps.Select(v => new object[] { v.Model, v.Reference, v.Count, v.Gap });

    private static long UNetCount(string modelName)
    {
        using var model = DiffusionModelCatalog.Build(DiffusionModelCatalog.Find(modelName), options: null);
        var latent = Assert.IsAssignableFrom<LatentDiffusionModelBase<float>>(model);
        return latent.NoisePredictor.ParameterCount;
    }

    [Theory]
    [MemberData(nameof(VerifiedRows))]
    public void DefaultUNet_EqualsTheReferenceCheckpoint(string model, string reference, long count)
    {
        Assert.True(count == UNetCount(model), $"{model}'s U-Net differs from {reference}'s diffusers U-Net ({count:N0}).");
    }

    [Theory]
    [MemberData(nameof(GapRows))]
    public void DefaultUNet_EqualsTheReferenceExceptItsKnownGap(string model, string reference, long count, string gap)
    {
        Assert.True(count == UNetCount(model), $"{model}'s U-Net is not {reference}'s minus the known gap ({gap}).");
    }
}

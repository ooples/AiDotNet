using System.Reflection;
using AiDotNet.Diffusion;
using AiDotNet.Models.Options;

namespace AiDotNet.Tests.UnitTests.Diffusion.SizeOptions;

/// <summary>
/// Every concrete diffusion model in the library, found by reflection, and the constructor a test builds it through.
/// </summary>
internal static class DiffusionModelCatalog
{
    /// <summary>
    /// Models that cannot be built in a test host yet, each with the reason. A stack overflow cannot be caught, so a
    /// model whose construction overflows would take every other row down with it.
    /// </summary>
    internal static readonly IReadOnlyDictionary<string, string> CannotBuild = new Dictionary<string, string>(StringComparer.Ordinal)
    {
    };

    /// <summary>Models whose sizes do not come from DiffusionModelOptions, each with the reason.</summary>
    internal static readonly IReadOnlyDictionary<string, string> SizedElsewhere = new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["AiDotNet.Diffusion.ThreeD.DreamFusionModel"] = "its constructor takes no DiffusionModelOptions",
        ["AiDotNet.AutoML.DiffusionAutoMLModel"] = "its sizes are the trial configuration the architecture search chose",
    };

    /// <summary>Open generic definitions of every concrete diffusion model, by full name.</summary>
    internal static IReadOnlyList<Type> ModelTypes { get; } = typeof(DiffusionModelBase<>).Assembly.GetTypes()
        .Where(t => t.IsClass && !t.IsAbstract && t.IsGenericTypeDefinition && t.GetGenericArguments().Length == 1)
        .Where(t => IsDiffusionModel(t))
        .OrderBy(t => t.FullName, StringComparer.Ordinal)
        .ToList();

    internal static string NameOf(Type openType)
    {
        var full = openType.FullName ?? openType.Name;
        int tick = full.IndexOf('`');
        return tick < 0 ? full : full.Substring(0, tick);
    }

    internal static Type Find(string name) =>
        ModelTypes.Single(t => string.Equals(NameOf(t), name, StringComparison.Ordinal));

    /// <summary>
    /// Builds the float model through its all-optional constructor, passing <paramref name="options"/> to its
    /// diffusion-options parameter (null leaves every parameter at its default).
    /// </summary>
    /// <param name="openType">The model's open generic definition.</param>
    /// <param name="options">The diffusion options to pass, or null for the default.</param>
    /// <param name="boundOtherOptions">
    /// Also pass generated test-scale bounds for the constructor's other options parameters, as the generated sweeps do
    /// (SmartEdit's SmartEditOptions, MGIE's MGIEOptions).
    /// </param>
    internal static DiffusionModelBase<float> Build(Type openType, DiffusionModelOptions<float>? options, bool boundOtherOptions = false)
    {
        var closed = openType.MakeGenericType(typeof(float));
        var constructor = AllOptionalConstructor(closed)
            ?? throw new InvalidOperationException($"{closed.Name} has no constructor whose parameters are all optional.");
        var parameters = constructor.GetParameters();
        var arguments = parameters.Select(p => p.DefaultValue).ToArray();
        if (options is not null)
        {
            int slot = Array.FindIndex(parameters, p => p.ParameterType == typeof(DiffusionModelOptions<float>));
            if (slot < 0)
                throw new InvalidOperationException($"{closed.Name} takes no DiffusionModelOptions, so its sizes cannot be set.");
            arguments[slot] = options;
        }

        if (boundOtherOptions)
        {
            for (int i = 0; i < parameters.Length; i++)
            {
                var type = Nullable.GetUnderlyingType(parameters[i].ParameterType) ?? parameters[i].ParameterType;
                if (type == typeof(DiffusionModelOptions<float>) || !type.IsClass || type == typeof(string)
                    || !type.Name.EndsWith("Options", StringComparison.Ordinal))
                    continue;
                if (AiDotNet.Testing.ModelTestScale.CreateBoundedOptions(type) is { } bounded)
                    arguments[i] = bounded;
            }
        }

        try
        {
            return (DiffusionModelBase<float>)constructor.Invoke(arguments);
        }
        catch (TargetInvocationException ex) when (ex.InnerException is not null)
        {
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(ex.InnerException).Throw();
            throw;
        }
    }

    /// <summary>The all-optional constructor taking diffusion options, else the widest all-optional one.</summary>
    private static ConstructorInfo? AllOptionalConstructor(Type closed) =>
        closed.GetConstructors()
            .Where(c => c.GetParameters().All(p => p.HasDefaultValue))
            .OrderByDescending(c => c.GetParameters().Any(p => p.ParameterType == typeof(DiffusionModelOptions<float>)))
            .ThenByDescending(c => c.GetParameters().Length)
            .FirstOrDefault();

    private static bool IsDiffusionModel(Type openType)
    {
        try
        {
            return typeof(DiffusionModelBase<float>).IsAssignableFrom(openType.MakeGenericType(typeof(float)));
        }
        catch (ArgumentException)
        {
            // A generic constraint float does not satisfy; not a model this catalog can build.
            return false;
        }
    }

    /// <summary>
    /// Parameter counts of every model built with default options, recorded from origin/master before the size
    /// settings existed (57f2abe861). Unset size settings must reproduce these exactly.
    /// </summary>
    /// <remarks>
    /// A REGRESSION SNAPSHOT, NOT PAPER TOTALS. The U-Net's attention is a simplified self- plus cross-attention pair
    /// (no SpatialTransformer projections or GEGLU feed-forward, depth 1, two decoder blocks per level where LDM has
    /// three), so no U-Net model here reaches its paper's count yet; the LDM SpatialTransformer work replaces these
    /// rows with the diffusers config totals. Rows change only for a cited architecture fix:
    /// <list type="bullet">
    /// <item>#3050 read <c>attentionResolutions</c> as LDM downsampling factors and added LDM's output GroupNorm. Every
    /// U-Net now attends where its declared config says (SD 1.5 family [4, 2, 1] from LDM v1-inference.yaml: +4,429,440
    /// = 4 attention pairs at 320 channels + GroupNorm(320); SD 1.5 itself -42,776,960, its 1280-channel level-3
    /// attention moving to level 0; SDXL family [4, 2] from sgm sd_xl_base.yaml: +20,327,040 = 4 pairs at 640 channels,
    /// context 2048, + GroupNorm(320); DDPM +256 = GroupNorm(128), diffusers google/ddpm-cifar10-32 conv_norm_out).</item>
    /// <item>SDXL, DALL-E 2 (unCLIP decoder), Kandinsky 2.1, Imagen, AudioLDM and AudioLDM 2 declared another model's layout and
    /// now declare their diffusers configs (stable-diffusion-xl-base-1.0, karlo-v1-alpha, kandinsky-2-1,
    /// audioldm-l-full, audioldm2; Imagen from its App. F via imagen-pytorch BaseUnet64/SRUnet256).</item>
    /// </list>
    /// </remarks>
    internal static readonly IReadOnlyDictionary<string, long> PaperParameterCounts = new Dictionary<string, long>(StringComparer.Ordinal)
    {
        ["AiDotNet.AutoML.DiffusionAutoMLModel"] = 120858211L,
        ["AiDotNet.Diffusion.Audio.AudioLDM2Model"] = 1116103537L,
        ["AiDotNet.Diffusion.Audio.AudioLDMModel"] = 433900017L,
        ["AiDotNet.Diffusion.Audio.JEN1Model"] = 439864193L,
        ["AiDotNet.Diffusion.Audio.RiffusionModel"] = 643792419L,
        ["AiDotNet.Diffusion.Audio.StableAudioModel"] = 1206167041L,
        ["AiDotNet.Diffusion.Audio.UdioModel"] = 2771604481L,
        // master -181,328: the unused ControlNetEncoder is replaced by ControlAR's control encoder (hint encoder, one conv per U-Net encoder block at half width, zero 1x1 projections into the skips and middle block).
        ["AiDotNet.Diffusion.Control.ControlARModel"] = 732274867L,
        // master -6,225,344: the unused ControlNetEncoder is replaced by ControlNeXt's light conv module (Peng et al. 2024), added cross-normalized after the input conv.
        ["AiDotNet.Diffusion.Control.ControlNeXtModel"] = 645507939L,
        // master +3,288,275,008: the unused ControlNetEncoder is replaced by a FLUX ControlNet: copy of the embeddings and 5 double + 10 single blocks, zero control embedding and projections.
        ["AiDotNet.Diffusion.Control.ControlNetFluxModel"] = 15290245107L,
        // master +246,014,832: the unused ControlNetEncoder is replaced by a ControlNet branch (copy of the 9-channel inpainting U-Net's encoder and middle, hint encoder, zero convs), Zhang et al. 2023.
        ["AiDotNet.Diffusion.Control.ControlNetInpaintingModel"] = 918612371L,
        // master +5,564,032: the unused ControlNetEncoder is replaced by a reduced ControlNet (hint encoder, latent input conv, one conv per encoder block at quarter width, zero convs).
        ["AiDotNet.Diffusion.Control.ControlNetLiteModel"] = 652460931L,
        // U-Net + VAE + the ControlNet branch (encoder copy, hint encoder, zero convolutions), Zhang et al. 2023.
        ["AiDotNet.Diffusion.Control.ControlNetModel"] = 918583571L,
        // master +3,288,275,008: the unused ControlNetEncoder is replaced by a FLUX ControlNet: copy of the embeddings and 5 double + 10 single blocks, zero control embedding and projections.
        ["AiDotNet.Diffusion.Control.ControlNetPlusPlusFluxModel"] = 15290245107L,
        // master +246,000,432: the unused ControlNetEncoder is replaced by a ControlNet branch (encoder copy, 1-channel hint encoder, zero convs), Zhang et al. 2023.
        ["AiDotNet.Diffusion.Control.ControlNetPlusPlusModel"] = 918583571L,
        // master +246,006,192: the unused ControlNetEncoder is replaced by a ControlNet branch (encoder copy, 1-channel hint encoder, zero convs), Zhang et al. 2023.
        ["AiDotNet.Diffusion.Control.ControlNetQRModel"] = 918583571L,
        // master +1,864,071,232: the unused ControlNetEncoder is replaced by an SD3 ControlNet: copy of the embeddings and 12 of 24 joint blocks, zero control embedding and projections.
        ["AiDotNet.Diffusion.Control.ControlNetSD3Model"] = 5612673011L,
        // master +246,000,720: the unused ControlNetEncoder is replaced by a ControlNet branch (encoder copy, 3-channel hint encoder, zero convs), Zhang et al. 2023.
        ["AiDotNet.Diffusion.Control.ControlNetTileModel"] = 918583859L,
        ["AiDotNet.Diffusion.Control.ControlNetUnionModel"] = 833797543L,
        // master +274,804,240: the control types' unregistered, unused ControlNetEncoders are replaced by one ControlNet branch plus the control-type embedding (9 types -> 1280).
        ["AiDotNet.Diffusion.Control.ControlNetUnionProModel"] = 918596659L,
        ["AiDotNet.Diffusion.Control.ControlNetXSModel"] = 646162951L,
        ["AiDotNet.Diffusion.Control.IPAdapterFaceIDModel"] = 643792419L,
        ["AiDotNet.Diffusion.Control.IPAdapterFaceIDPlusModel"] = 644973603L,
        // master + 28,359,168: the image encoder's blocks gained the self-attention and layer norms it lacked (review of #2852);
        // + 768: its learned class token, CLIP's pooled image embedding (Radford et al. 2021).
        ["AiDotNet.Diffusion.Control.IPAdapterModel"] = 732365091L,
        ["AiDotNet.Diffusion.Control.IPAdapterPlusModel"] = 644579619L,
        ["AiDotNet.Diffusion.Control.InstantIDModel"] = 444834339L,
        ["AiDotNet.Diffusion.Control.PhotoMakerModel"] = 444834339L,
        ["AiDotNet.Diffusion.Control.ReferenceOnlyModel"] = 643792419L,
        ["AiDotNet.Diffusion.Control.StyleAlignedModel"] = 643792419L,
        ["AiDotNet.Diffusion.Control.T2IAdapterModel"] = 659291815L,
        ["AiDotNet.Diffusion.Control.UniControlNetModel"] = 643792419L,
        ["AiDotNet.Diffusion.DDPMModel"] = 30734851L,
        ["AiDotNet.Diffusion.FastGeneration.ARDiffusionModel"] = 846344827L,
        ["AiDotNet.Diffusion.FastGeneration.AuraFlowModel"] = 1451085999L,
        ["AiDotNet.Diffusion.FastGeneration.AutoRegressiveMaskedDiffusion"] = 846529395L,
        ["AiDotNet.Diffusion.FastGeneration.ConsistencyModel"] = 643792419L,
        ["AiDotNet.Diffusion.FastGeneration.DMD2Model"] = 643792419L,
        ["AiDotNet.Diffusion.FastGeneration.EasyConsistencyModel"] = 643792419L,
        ["AiDotNet.Diffusion.FastGeneration.FlashDiffusionModel"] = 643792419L,
        ["AiDotNet.Diffusion.FastGeneration.FlowMapModel"] = 643792419L,
        ["AiDotNet.Diffusion.FastGeneration.Flux2SchnellModel"] = 11973179379L,
        ["AiDotNet.Diffusion.FastGeneration.FluxSchnellModel"] = 11973179379L,
        ["AiDotNet.Diffusion.FastGeneration.HyperSDModel"] = 444834339L,
        ["AiDotNet.Diffusion.FastGeneration.ImprovedConsistencyModel"] = 358595491L,
        ["AiDotNet.Diffusion.FastGeneration.InstaFlowModel"] = 643792419L,
        ["AiDotNet.Diffusion.FastGeneration.LatentConsistencyModel"] = 643792419L,
        ["AiDotNet.Diffusion.FastGeneration.MARModel"] = 592538611L,
        ["AiDotNet.Diffusion.FastGeneration.MultiStepConsistencyModel"] = 643792419L,
        ["AiDotNet.Diffusion.FastGeneration.MultistepLCModel"] = 643792419L,
        ["AiDotNet.Diffusion.FastGeneration.OSDSModel"] = 643792419L,
        ["AiDotNet.Diffusion.FastGeneration.PCMModel"] = 444834339L,
        ["AiDotNet.Diffusion.FastGeneration.PeRFlowModel"] = 643792419L,
        ["AiDotNet.Diffusion.FastGeneration.PixArtDeltaLCMModel"] = 846252591L,
        ["AiDotNet.Diffusion.FastGeneration.SANASprintModel"] = 1848666979L,
        ["AiDotNet.Diffusion.FastGeneration.SCottModel"] = 643792419L,
        ["AiDotNet.Diffusion.FastGeneration.SD3FlashModel"] = 3719811059L,
        ["AiDotNet.Diffusion.FastGeneration.SD3TurboModel"] = 3719811059L,
        ["AiDotNet.Diffusion.FastGeneration.SDTurboModel"] = 648379939L,
        ["AiDotNet.Diffusion.FastGeneration.SDXLLightningModel"] = 444834339L,
        ["AiDotNet.Diffusion.FastGeneration.SDXLTurboModel"] = 444834339L,
        ["AiDotNet.Diffusion.FastGeneration.SenseFlowModel"] = 11973179379L,
        ["AiDotNet.Diffusion.FastGeneration.SiDDiTModel"] = 846252591L,
        ["AiDotNet.Diffusion.FastGeneration.SiDModel"] = 643792419L,
        ["AiDotNet.Diffusion.FastGeneration.SwiftBrushModel"] = 643792419L,
        ["AiDotNet.Diffusion.FastGeneration.TCDModel"] = 643792419L,
        ["AiDotNet.Diffusion.FastGeneration.TrainingEfficientLCM"] = 643792419L,
        ["AiDotNet.Diffusion.ImageEditing.AnyEditModel"] = 643803939L,
        ["AiDotNet.Diffusion.ImageEditing.BlendedDiffusionModel"] = 643792419L,
        ["AiDotNet.Diffusion.ImageEditing.BrushEditModel"] = 643806819L,
        ["AiDotNet.Diffusion.ImageEditing.BrushNetModel"] = 643806819L,
        ["AiDotNet.Diffusion.ImageEditing.BrushNetXModel"] = 444848739L,
        ["AiDotNet.Diffusion.ImageEditing.CycleGANTurboModel"] = 444845859L,
        ["AiDotNet.Diffusion.ImageEditing.DiffEditModel"] = 643792419L,
        ["AiDotNet.Diffusion.ImageEditing.FlowEditModel"] = 11973179379L,
        ["AiDotNet.Diffusion.ImageEditing.FluxInpaintingModel"] = 11973179379L,
        ["AiDotNet.Diffusion.ImageEditing.FreeInpaintModel"] = 643806819L,
        ["AiDotNet.Diffusion.ImageEditing.HDPainterModel"] = 643806819L,
        ["AiDotNet.Diffusion.ImageEditing.ICEditModel"] = 846529395L,
        ["AiDotNet.Diffusion.ImageEditing.ImagicModel"] = 643792419L,
        ["AiDotNet.Diffusion.ImageEditing.InstructPix2PixModel"] = 643803939L,
        ["AiDotNet.Diffusion.ImageEditing.LEDITSPPModel"] = 643792419L,
        ["AiDotNet.Diffusion.ImageEditing.MagicBrushModel"] = 643792419L,
        ["AiDotNet.Diffusion.ImageEditing.NullTextInversionModel"] = 643792419L,
        ["AiDotNet.Diffusion.ImageEditing.OmniGen2Model"] = 846529395L,
        ["AiDotNet.Diffusion.ImageEditing.PaintByExampleModel"] = 643806819L,
        ["AiDotNet.Diffusion.ImageEditing.Pix2PixZeroModel"] = 643792419L,
        ["AiDotNet.Diffusion.ImageEditing.PowerPaintModel"] = 648394339L,
        ["AiDotNet.Diffusion.ImageEditing.PromptToPromptModel"] = 643792419L,
        ["AiDotNet.Diffusion.ImageEditing.RADModel"] = 643806819L,
        ["AiDotNet.Diffusion.ImageEditing.ReplaceAnythingModel"] = 643806819L,
        ["AiDotNet.Diffusion.ImageEditing.SD3InpaintingModel"] = 3719811059L,
        ["AiDotNet.Diffusion.ImageEditing.SDEditModel"] = 643792419L,
        ["AiDotNet.Diffusion.ImageEditing.SDXLInpaintingModel"] = 444848739L,
        ["AiDotNet.Diffusion.ImageEditing.SeedEdit3Model"] = 846529395L,
        ["AiDotNet.Diffusion.ImageEditing.Step1XEditModel"] = 846529395L,
        ["AiDotNet.Diffusion.ImageEditing.TurboEditModel"] = 444845859L,
        ["AiDotNet.Diffusion.ImageEditing.TurboFillModel"] = 444848739L,
        ["AiDotNet.Diffusion.ImageEditing.UltraEditModel"] = 643803939L,
        ["AiDotNet.Diffusion.MotionGeneration.MoMaskModel"] = 846252591L,
        ["AiDotNet.Diffusion.MotionGeneration.MotionDiffuseModel"] = 846252591L,
        ["AiDotNet.Diffusion.MotionGeneration.MotionDiffusionModel"] = 852890217L,
        ["AiDotNet.Diffusion.Panorama.CubeDiffModel"] = 643792419L,
        ["AiDotNet.Diffusion.Panorama.DiffPanoModel"] = 643792419L,
        ["AiDotNet.Diffusion.Panorama.MultiDiffusionModel"] = 643792419L,
        ["AiDotNet.Diffusion.Panorama.SpotDiffusionModel"] = 643792419L,
        ["AiDotNet.Diffusion.Panorama.StitchDiffusionModel"] = 643792419L,
        ["AiDotNet.Diffusion.Panorama.SyncDiffusionModel"] = 643792419L,
        ["AiDotNet.Diffusion.StyleTransfer.ConsisLoRAModel"] = 643792419L,
        ["AiDotNet.Diffusion.StyleTransfer.InstantStyleModel"] = 444834339L,
        ["AiDotNet.Diffusion.StyleTransfer.KLoRAStyleModel"] = 643792419L,
        ["AiDotNet.Diffusion.StyleTransfer.RBModulationModel"] = 643792419L,
        ["AiDotNet.Diffusion.StyleTransfer.SASTDModel"] = 643792419L,
        ["AiDotNet.Diffusion.StyleTransfer.StyDiffModel"] = 643792419L,
        ["AiDotNet.Diffusion.StyleTransfer.StyleAlignedEditModel"] = 444834339L,
        ["AiDotNet.Diffusion.StyleTransfer.StyleStudioModel"] = 643792419L,
        ["AiDotNet.Diffusion.StyleTransfer.TLoRAModel"] = 648382243L,
        ["AiDotNet.Diffusion.StyleTransfer.UniVSTModel"] = 428450339L,
        ["AiDotNet.Diffusion.SuperResolution.CCSRModel"] = 648391459L,
        ["AiDotNet.Diffusion.SuperResolution.DiffBIRModel"] = 643792419L,
        ["AiDotNet.Diffusion.SuperResolution.PASDModel"] = 648391459L,
        ["AiDotNet.Diffusion.SuperResolution.SDUpscalerModel"] = 648388579L,
        ["AiDotNet.Diffusion.SuperResolution.SUPIRModel"] = 444834339L,
        ["AiDotNet.Diffusion.SuperResolution.SeeSRModel"] = 648391459L,
        ["AiDotNet.Diffusion.SuperResolution.StableSRModel"] = 643792419L,
        ["AiDotNet.Diffusion.SuperResolution.TSDSRModel"] = 648391459L,
        ["AiDotNet.Diffusion.SuperResolution.UpscaleAVideoModel"] = 733249679L,
        ["AiDotNet.Diffusion.TextToImage.CogView4Model"] = 846529395L,
        ["AiDotNet.Diffusion.TextToImage.DallE2Model"] = 915829912L,
        ["AiDotNet.Diffusion.TextToImage.DallE3Model"] = 643792419L,
        ["AiDotNet.Diffusion.TextToImage.DeepFloydIFModel"] = 607753691L,
        ["AiDotNet.Diffusion.TextToImage.EDiffIModel"] = 666730019L,
        ["AiDotNet.Diffusion.TextToImage.Flux1Model"] = 11973179379L,
        ["AiDotNet.Diffusion.TextToImage.Flux2Model"] = 11973179379L,
        ["AiDotNet.Diffusion.TextToImage.HiDreamModel"] = 9081767923L,
        ["AiDotNet.Diffusion.TextToImage.HunyuanDiTModel"] = 1808401711L,
        ["AiDotNet.Diffusion.TextToImage.Ideogram3Model"] = 846529395L,
        ["AiDotNet.Diffusion.TextToImage.Imagen2Model"] = 946623459L,
        ["AiDotNet.Diffusion.TextToImage.Imagen3Model"] = 846529395L,
        ["AiDotNet.Diffusion.TextToImage.ImagenModel"] = 1304674267L,
        ["AiDotNet.Diffusion.TextToImage.KandinskyModel"] = 1799649827L,
        ["AiDotNet.Diffusion.TextToImage.KolorsModel"] = 471048739L,
        ["AiDotNet.Diffusion.TextToImage.LuminaImage2Model"] = 9000943603L,
        ["AiDotNet.Diffusion.TextToImage.LuminaT2XModel"] = 61140399L,
        ["AiDotNet.Diffusion.TextToImage.MeissonicModel"] = 517754867L,
        ["AiDotNet.Diffusion.TextToImage.MidJourneyV7Model"] = 9081767923L,
        ["AiDotNet.Diffusion.TextToImage.OmniGenModel"] = 2905325231L,
        ["AiDotNet.Diffusion.TextToImage.PixArtDeltaModel"] = 1036175919L,
        ["AiDotNet.Diffusion.TextToImage.PixArtModel"] = 1036175919L,
        ["AiDotNet.Diffusion.TextToImage.PixArtSigmaModel"] = 1036175919L,
        ["AiDotNet.Diffusion.TextToImage.PlaygroundV25Model"] = 444834339L,
        ["AiDotNet.Diffusion.TextToImage.PlaygroundV3Model"] = 9081767923L,
        ["AiDotNet.Diffusion.TextToImage.RAPHAELModel"] = 648379939L,
        ["AiDotNet.Diffusion.TextToImage.RecraftV3Model"] = 3719811059L,
        ["AiDotNet.Diffusion.TextToImage.SANAModel"] = 482477091L,
        ["AiDotNet.Diffusion.TextToImage.SDXLModel"] = 672958499L,
        ["AiDotNet.Diffusion.TextToImage.StableCascadeModel"] = 1824048059L,
        ["AiDotNet.Diffusion.TextToImage.StableDiffusion15Model"] = 690998819L,
        ["AiDotNet.Diffusion.TextToImage.StableDiffusion2Model"] = 648379939L,
        ["AiDotNet.Diffusion.TextToImage.StableDiffusion35Model"] = 3719811059L,
        ["AiDotNet.Diffusion.TextToImage.StableDiffusion3Model"] = 2118885363L,
        ["AiDotNet.Diffusion.ThreeD.DreamGaussianModel"] = 643792419L,
        ["AiDotNet.Diffusion.ThreeD.Instant3DModel"] = 431727139L,
        ["AiDotNet.Diffusion.ThreeD.LGMModel"] = 107858093L,
        ["AiDotNet.Diffusion.ThreeD.MVDreamModel"] = 1242550247L,
        ["AiDotNet.Diffusion.ThreeD.Magic3DModel"] = 1067815718L,
        ["AiDotNet.Diffusion.ThreeD.MeshyModel"] = 431727139L,
        ["AiDotNet.Diffusion.ThreeD.One2345Model"] = 643803939L,
        ["AiDotNet.Diffusion.ThreeD.PointEModel"] = 88324453L,
        ["AiDotNet.Diffusion.ThreeD.ShapEModel"] = 224443487L,
        ["AiDotNet.Diffusion.ThreeD.SyncDreamerModel"] = 643792419L,
        ["AiDotNet.Diffusion.ThreeD.TripoSRModel"] = 407519907L,
        ["AiDotNet.Diffusion.ThreeD.Wonder3DModel"] = 643792419L,
        // Recorded after #2847 fixed its construction (it overflowed the stack before).
        ["AiDotNet.Diffusion.ThreeD.DreamFusionModel"] = 42914247L,
        // Includes the camera projection, (768 + 4) x 768 + 768 = 593,664 (Liu et al. 2023, section 3.2), and the
        // image encoder's self-attention and layer norms, +28,359,168 (review of #2852), and its learned class token, + 768:
        // the conditioning is the single pooled CLIP image embedding (Liu et al. 2023, section 3.2).
        ["AiDotNet.Diffusion.ThreeD.Zero123Model"] = 730017315L,
        ["AiDotNet.Diffusion.Video.AllegroModel"] = 2857885083L,
        ["AiDotNet.Diffusion.Video.AnimateDiffModel"] = 643792419L,
        ["AiDotNet.Diffusion.Video.AudioVisual.EmuVideo2Model"] = 4829918179L,
        ["AiDotNet.Diffusion.Video.AudioVisual.EmuVideoModel"] = 2858247651L,
        // CogVideo: the paper default of 2 temporal layers per block is now built; was 1,738,801,331 (+344,942,208).
        ["AiDotNet.Diffusion.Video.CogVideoModel"] = 2083743539L,
        ["AiDotNet.Diffusion.Video.CogVideoX15Model"] = 5444841187L,
        ["AiDotNet.Diffusion.Video.HunyuanVideo15Model"] = 7997947107L,
        ["AiDotNet.Diffusion.Video.HunyuanVideoModel"] = 8374288867L,
        ["AiDotNet.Diffusion.Video.Kling26Model"] = 7556129251L,
        ["AiDotNet.Diffusion.Video.KlingModel"] = 3630360035L,
        ["AiDotNet.Diffusion.Video.LTXVideoModel"] = 1720360451L,
        ["AiDotNet.Diffusion.Video.LatteModel"] = 1036175919L,
        ["AiDotNet.Diffusion.Video.LongVideo.FreeNoiseVideoModel"] = 1092427407L,
        ["AiDotNet.Diffusion.Video.LongVideo.LoongModel"] = 2472191459L,
        ["AiDotNet.Diffusion.Video.LongVideo.Show1Model"] = 1092427407L,
        ["AiDotNet.Diffusion.Video.LongVideo.SnapVideoModel"] = 2858247651L,
        ["AiDotNet.Diffusion.Video.LongVideo.StreamingT2VModel"] = 1092427407L,
        ["AiDotNet.Diffusion.Video.LumaRay2Model"] = 4829918179L,
        ["AiDotNet.Diffusion.Video.LumaRay3Model"] = 8374288867L,
        ["AiDotNet.Diffusion.Video.LumiereModel"] = 1092427407L,
        ["AiDotNet.Diffusion.Video.LuminaT2XModel"] = 1607002287L,
        ["AiDotNet.Diffusion.Video.MAGI1Model"] = 8374288867L,
        ["AiDotNet.Diffusion.Video.MakeAVideoModel"] = 930477219L,
        ["AiDotNet.Diffusion.Video.MinimaxVideoModel"] = 4829918179L,
        ["AiDotNet.Diffusion.Video.Mochi1Model"] = 9977716427L,
        ["AiDotNet.Diffusion.Video.Mochi1PreviewModel"] = 10010454475L,
        ["AiDotNet.Diffusion.Video.ModelScopeT2VModel"] = 936046179L,
        ["AiDotNet.Diffusion.Video.MovieGenModel"] = 17159970275L,
        ["AiDotNet.Diffusion.Video.OpenSora13Model"] = 1106356507L,
        ["AiDotNet.Diffusion.Video.OpenSora2Model"] = 3277041891L,
        ["AiDotNet.Diffusion.Video.OpenSoraModel"] = 1073618459L,
        ["AiDotNet.Diffusion.Video.Pika21Model"] = 2472191459L,
        ["AiDotNet.Diffusion.Video.PyramidFlowModel"] = 1521580003L,
        ["AiDotNet.Diffusion.Video.RunwayGen4Model"] = 8374288867L,
        ["AiDotNet.Diffusion.Video.RunwayGenModel"] = 940752271L,
        ["AiDotNet.Diffusion.Video.Seedance1Model"] = 8374288867L,
        ["AiDotNet.Diffusion.Video.SkyReelsV1Model"] = 7997947107L,
        ["AiDotNet.Diffusion.Video.Sora2Model"] = 17159970275L,
        ["AiDotNet.Diffusion.Video.SoraModel"] = 10010608099L,
        ["AiDotNet.Diffusion.Video.StableVideoDiffusion"] = 940752271L,
        ["AiDotNet.Diffusion.Video.StepVideoModel"] = 8374288867L,
        ["AiDotNet.Diffusion.Video.Veo3Model"] = 17159970275L,
        ["AiDotNet.Diffusion.Video.VeoModel"] = 5994288099L,
        ["AiDotNet.Diffusion.Video.VideoCrafter2Model"] = 1092427407L,
        // VideoCrafter: the paper default of 2 temporal layers per block is now built; was 973,490,319 (+206,795,200).
        ["AiDotNet.Diffusion.Video.VideoCrafterModel"] = 1180285519L,
        ["AiDotNet.Diffusion.Video.VideoEditing.FateZeroModel"] = 1092427407L,
        ["AiDotNet.Diffusion.Video.VideoEditing.FlowVidModel"] = 1092427407L,
        ["AiDotNet.Diffusion.Video.VideoEditing.InstructVid2VidModel"] = 1092427407L,
        ["AiDotNet.Diffusion.Video.VideoEditing.TokenFlowModel"] = 1092427407L,
        ["AiDotNet.Diffusion.Video.VideoEditing.VideoP2PModel"] = 1092427407L,
        ["AiDotNet.Diffusion.Video.VideoPoetModel"] = 17159970275L,
        ["AiDotNet.Diffusion.Video.Wan21Model"] = 8374288867L,
        ["AiDotNet.Diffusion.Video.Wan22Model"] = 8374288867L,
        ["AiDotNet.Diffusion.Video.WanVideoModel"] = 8374288867L,
        ["AiDotNet.Diffusion.Video.WorldModels.CosmosModel"] = 8374288867L,
        ["AiDotNet.Diffusion.Video.WorldModels.DIAMONDModel"] = 1521580003L,
        ["AiDotNet.Diffusion.Video.WorldModels.GameGenXModel"] = 2858247651L,
        ["AiDotNet.Diffusion.Video.WorldModels.Genie2Model"] = 2858247651L,
        ["AiDotNet.Diffusion.Video.WorldModels.OasisModel"] = 1521580003L,
        ["AiDotNet.Diffusion.Video.WorldModels.UniSimModel"] = 2858247651L,
        ["AiDotNet.Diffusion.VirtualTryOn.CATDMModel"] = 643806819L,
        ["AiDotNet.Diffusion.VirtualTryOn.CatVTONModel"] = 643815459L,
        ["AiDotNet.Diffusion.VirtualTryOn.FashionVDMModel"] = 643806819L,
        ["AiDotNet.Diffusion.VirtualTryOn.IDMVTONModel"] = 643806819L,
        ["AiDotNet.Diffusion.VirtualTryOn.StableVITONModel"] = 643803939L,
        ["AiDotNet.VisionLanguage.Editing.EmuEdit"] = 672416067L,
        ["AiDotNet.VisionLanguage.Editing.MGIE"] = 7715378983L,
        ["AiDotNet.VisionLanguage.Editing.SmartEdit"] = 672146211L,
    };
}

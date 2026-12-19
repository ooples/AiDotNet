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
    /// A REGRESSION SNAPSHOT OF WHOLE MODELS, NOT PAPER TOTALS. Each row is what the model builds by default (U-Net or
    /// other denoiser, VAE and any extra modules this library constructs); it is not checked against a reference. The
    /// U-Nets that ARE verified against a released checkpoint's diffusers U-Net are listed, with their sources, in
    /// <see cref="DiffusionUNetReferenceCountTests"/> (verified rows, and SDXL derivatives with a named gap). Rows change
    /// only for a cited architecture fix:
    /// <list type="bullet">
    /// <item>#3050 read <c>attentionResolutions</c> as LDM downsampling factors and added LDM's output GroupNorm. Every
    /// U-Net now attends where its declared config says (SD 1.5 family [4, 2, 1] from LDM v1-inference.yaml: +4,429,440
    /// = 4 attention pairs at 320 channels + GroupNorm(320); SD 1.5 itself -42,776,960, its 1280-channel level-3
    /// attention moving to level 0; SDXL family [4, 2] from sgm sd_xl_base.yaml: +20,327,040 = 4 pairs at 640 channels,
    /// context 2048, + GroupNorm(320); DDPM +256 = GroupNorm(128), diffusers google/ddpm-cifar10-32 conv_norm_out).</item>
    /// <item>SDXL, DALL-E 2 (unCLIP decoder), Kandinsky 2.1, Imagen, AudioLDM and AudioLDM 2 declared another model's layout and
    /// now declare their diffusers configs (stable-diffusion-xl-base-1.0, karlo-v1-alpha, kandinsky-2-1,
    /// audioldm-l-full, audioldm2; Imagen from its App. F via imagen-pytorch BaseUnet64/SRUnet256).</item>
    /// <item>The U-Net became LDM's: SpatialTransformer attention (GroupNorm, projections, BasicTransformerBlocks with
    /// GEGLU, per-level depth), LDM's skips (input conv, every res block and downsample) with numResBlocks + 1 decoder
    /// blocks per level, nearest + 3x3 conv upsampling, a base-width timestep sinusoid, and SDXL's depth [1, 2, 10] and
    /// add_embedding. SD 1.5, SD 2.1 and SDXL base U-Nets now equal diffusers exactly
    /// (<see cref="DiffusionUNetReferenceCountTests"/>); every U-Net row changed with it.</item>
    /// <item>PowerPaint declared SD 2.1 / OpenCLIP (1024 context); the released PowerPaint-v1 U-Net and text encoder are
    /// SD 1.5 inpainting / CLIP ViT-L (768), and its U-Net now equals that checkpoint's (-6,389,760).</item>
    /// </list>
    /// </remarks>
    internal static readonly IReadOnlyDictionary<string, long> PaperParameterCounts = new Dictionary<string, long>(StringComparer.Ordinal)
    {
        ["AiDotNet.AutoML.DiffusionAutoMLModel"] = 156228835L,
        ["AiDotNet.Diffusion.Audio.AudioLDM2Model"] = 244575473L,
        ["AiDotNet.Diffusion.Audio.AudioLDMModel"] = 770397681L,
        ["AiDotNet.Diffusion.Audio.JEN1Model"] = 616036481L,
        ["AiDotNet.Diffusion.Audio.RiffusionModel"] = 915392099L,
        ["AiDotNet.Diffusion.Audio.StableAudioModel"] = 1206167041L,
        ["AiDotNet.Diffusion.Audio.UdioModel"] = 2771604481L,
        // master -181,328: the unused ControlNetEncoder is replaced by ControlAR's control encoder (hint encoder, one conv per U-Net encoder block at half width, zero 1x1 projections into the skips and middle block).
        ["AiDotNet.Diffusion.Control.ControlARModel"] = 1033502707L,
        // master -6,225,344: the unused ControlNetEncoder is replaced by ControlNeXt's light conv module (Peng et al. 2024), added cross-normalized after the input conv.
        ["AiDotNet.Diffusion.Control.ControlNeXtModel"] = 917107619L,
        // master +3,288,275,008: the unused ControlNetEncoder is replaced by a FLUX ControlNet: copy of the embeddings and 5 double + 10 single blocks, zero control embedding and projections.
        ["AiDotNet.Diffusion.Control.ControlNetFluxModel"] = 15290245107L,
        // master +246,014,832: the unused ControlNetEncoder is replaced by a ControlNet branch (copy of the 9-channel inpainting U-Net's encoder and middle, hint encoder, zero convs), Zhang et al. 2023.
        ["AiDotNet.Diffusion.Control.ControlNetInpaintingModel"] = 1276699731L,
        // master +5,564,032: the unused ControlNetEncoder is replaced by a reduced ControlNet (hint encoder, latent input conv, one conv per encoder block at quarter width, zero convs).
        ["AiDotNet.Diffusion.Control.ControlNetLiteModel"] = 925894211L,
        // U-Net + VAE + the ControlNet branch (encoder copy, hint encoder, zero convolutions), Zhang et al. 2023.
        ["AiDotNet.Diffusion.Control.ControlNetModel"] = 1276670931L,
        // master +3,288,275,008: the unused ControlNetEncoder is replaced by a FLUX ControlNet: copy of the embeddings and 5 double + 10 single blocks, zero control embedding and projections.
        ["AiDotNet.Diffusion.Control.ControlNetPlusPlusFluxModel"] = 15290245107L,
        // master +246,000,432: the unused ControlNetEncoder is replaced by a ControlNet branch (encoder copy, 1-channel hint encoder, zero convs), Zhang et al. 2023.
        ["AiDotNet.Diffusion.Control.ControlNetPlusPlusModel"] = 1276670931L,
        // master +246,006,192: the unused ControlNetEncoder is replaced by a ControlNet branch (encoder copy, 1-channel hint encoder, zero convs), Zhang et al. 2023.
        ["AiDotNet.Diffusion.Control.ControlNetQRModel"] = 1276670931L,
        // master +1,864,071,232: the unused ControlNetEncoder is replaced by an SD3 ControlNet: copy of the embeddings and 12 of 24 joint blocks, zero control embedding and projections.
        ["AiDotNet.Diffusion.Control.ControlNetSD3Model"] = 5612673011L,
        // master +246,000,720: the unused ControlNetEncoder is replaced by a ControlNet branch (encoder copy, 3-channel hint encoder, zero convs), Zhang et al. 2023.
        ["AiDotNet.Diffusion.Control.ControlNetTileModel"] = 1276671219L,
        ["AiDotNet.Diffusion.Control.ControlNetUnionModel"] = 3253466663L,
        // master +274,804,240: the control types' unregistered, unused ControlNetEncoders are replaced by one ControlNet branch plus the control-type embedding (9 types -> 1280).
        ["AiDotNet.Diffusion.Control.ControlNetUnionProModel"] = 1276684019L,
        ["AiDotNet.Diffusion.Control.ControlNetXSModel"] = 919971463L,
        ["AiDotNet.Diffusion.Control.IPAdapterFaceIDModel"] = 915392099L,
        ["AiDotNet.Diffusion.Control.IPAdapterFaceIDPlusModel"] = 916573283L,
        // master + 28,359,168: the image encoder's blocks gained the self-attention and layer norms it lacked (review of #2852);
        // + 768: its learned class token, CLIP's pooled image embedding (Radford et al. 2021).
        ["AiDotNet.Diffusion.Control.IPAdapterModel"] = 1003964771L,
        ["AiDotNet.Diffusion.Control.IPAdapterPlusModel"] = 916179299L,
        ["AiDotNet.Diffusion.Control.InstantIDModel"] = 2618089379L,
        ["AiDotNet.Diffusion.Control.PhotoMakerModel"] = 2618089379L,
        ["AiDotNet.Diffusion.Control.ReferenceOnlyModel"] = 915392099L,
        ["AiDotNet.Diffusion.Control.StyleAlignedModel"] = 915392099L,
        ["AiDotNet.Diffusion.Control.T2IAdapterModel"] = 940038375L,
        ["AiDotNet.Diffusion.Control.UniControlNetModel"] = 915392099L,
        ["AiDotNet.Diffusion.DDPMModel"] = 41272835L,
        ["AiDotNet.Diffusion.FastGeneration.ARDiffusionModel"] = 846344827L,
        ["AiDotNet.Diffusion.FastGeneration.AuraFlowModel"] = 1451085999L,
        ["AiDotNet.Diffusion.FastGeneration.AutoRegressiveMaskedDiffusion"] = 846529395L,
        ["AiDotNet.Diffusion.FastGeneration.ConsistencyModel"] = 915392099L,
        ["AiDotNet.Diffusion.FastGeneration.DMD2Model"] = 915392099L,
        ["AiDotNet.Diffusion.FastGeneration.EasyConsistencyModel"] = 915392099L,
        ["AiDotNet.Diffusion.FastGeneration.FlashDiffusionModel"] = 915392099L,
        ["AiDotNet.Diffusion.FastGeneration.FlowMapModel"] = 915392099L,
        ["AiDotNet.Diffusion.FastGeneration.Flux2SchnellModel"] = 11973179379L,
        ["AiDotNet.Diffusion.FastGeneration.FluxSchnellModel"] = 11973179379L,
        ["AiDotNet.Diffusion.FastGeneration.HyperSDModel"] = 2618089379L,
        ["AiDotNet.Diffusion.FastGeneration.ImprovedConsistencyModel"] = 489241763L,
        ["AiDotNet.Diffusion.FastGeneration.InstaFlowModel"] = 915392099L,
        ["AiDotNet.Diffusion.FastGeneration.LatentConsistencyModel"] = 915392099L,
        ["AiDotNet.Diffusion.FastGeneration.MARModel"] = 592538611L,
        ["AiDotNet.Diffusion.FastGeneration.MultiStepConsistencyModel"] = 915392099L,
        ["AiDotNet.Diffusion.FastGeneration.MultistepLCModel"] = 915392099L,
        ["AiDotNet.Diffusion.FastGeneration.OSDSModel"] = 915392099L,
        ["AiDotNet.Diffusion.FastGeneration.PCMModel"] = 2618089379L,
        ["AiDotNet.Diffusion.FastGeneration.PeRFlowModel"] = 915392099L,
        ["AiDotNet.Diffusion.FastGeneration.PixArtDeltaLCMModel"] = 846252591L,
        ["AiDotNet.Diffusion.FastGeneration.SANASprintModel"] = 1848666979L,
        ["AiDotNet.Diffusion.FastGeneration.SCottModel"] = 915392099L,
        ["AiDotNet.Diffusion.FastGeneration.SD3FlashModel"] = 3719811059L,
        ["AiDotNet.Diffusion.FastGeneration.SD3TurboModel"] = 3719811059L,
        ["AiDotNet.Diffusion.FastGeneration.SDTurboModel"] = 921781859L,
        ["AiDotNet.Diffusion.FastGeneration.SDXLLightningModel"] = 2618089379L,
        ["AiDotNet.Diffusion.FastGeneration.SDXLTurboModel"] = 2618089379L,
        ["AiDotNet.Diffusion.FastGeneration.SenseFlowModel"] = 11973179379L,
        ["AiDotNet.Diffusion.FastGeneration.SiDDiTModel"] = 846252591L,
        ["AiDotNet.Diffusion.FastGeneration.SiDModel"] = 915392099L,
        ["AiDotNet.Diffusion.FastGeneration.SwiftBrushModel"] = 915392099L,
        ["AiDotNet.Diffusion.FastGeneration.TCDModel"] = 915392099L,
        ["AiDotNet.Diffusion.FastGeneration.TrainingEfficientLCM"] = 915392099L,
        ["AiDotNet.Diffusion.ImageEditing.AnyEditModel"] = 915403619L,
        ["AiDotNet.Diffusion.ImageEditing.BlendedDiffusionModel"] = 915392099L,
        ["AiDotNet.Diffusion.ImageEditing.BrushEditModel"] = 915406499L,
        ["AiDotNet.Diffusion.ImageEditing.BrushNetModel"] = 915406499L,
        ["AiDotNet.Diffusion.ImageEditing.BrushNetXModel"] = 2618103779L,
        ["AiDotNet.Diffusion.ImageEditing.CycleGANTurboModel"] = 691259939L,
        ["AiDotNet.Diffusion.ImageEditing.DiffEditModel"] = 915392099L,
        ["AiDotNet.Diffusion.ImageEditing.FlowEditModel"] = 11973179379L,
        ["AiDotNet.Diffusion.ImageEditing.FluxInpaintingModel"] = 11973179379L,
        ["AiDotNet.Diffusion.ImageEditing.FreeInpaintModel"] = 915406499L,
        ["AiDotNet.Diffusion.ImageEditing.HDPainterModel"] = 915406499L,
        ["AiDotNet.Diffusion.ImageEditing.ICEditModel"] = 846529395L,
        ["AiDotNet.Diffusion.ImageEditing.ImagicModel"] = 915392099L,
        ["AiDotNet.Diffusion.ImageEditing.InstructPix2PixModel"] = 915403619L,
        ["AiDotNet.Diffusion.ImageEditing.LEDITSPPModel"] = 915392099L,
        ["AiDotNet.Diffusion.ImageEditing.MagicBrushModel"] = 915392099L,
        ["AiDotNet.Diffusion.ImageEditing.NullTextInversionModel"] = 915392099L,
        ["AiDotNet.Diffusion.ImageEditing.OmniGen2Model"] = 846529395L,
        ["AiDotNet.Diffusion.ImageEditing.PaintByExampleModel"] = 915406499L,
        ["AiDotNet.Diffusion.ImageEditing.Pix2PixZeroModel"] = 915392099L,
        ["AiDotNet.Diffusion.ImageEditing.PowerPaintModel"] = 915406499L,
        ["AiDotNet.Diffusion.ImageEditing.PromptToPromptModel"] = 915392099L,
        ["AiDotNet.Diffusion.ImageEditing.RADModel"] = 915406499L,
        ["AiDotNet.Diffusion.ImageEditing.ReplaceAnythingModel"] = 915406499L,
        ["AiDotNet.Diffusion.ImageEditing.SD3InpaintingModel"] = 3719811059L,
        ["AiDotNet.Diffusion.ImageEditing.SDEditModel"] = 915392099L,
        ["AiDotNet.Diffusion.ImageEditing.SDXLInpaintingModel"] = 2618103779L,
        ["AiDotNet.Diffusion.ImageEditing.SeedEdit3Model"] = 846529395L,
        ["AiDotNet.Diffusion.ImageEditing.Step1XEditModel"] = 846529395L,
        ["AiDotNet.Diffusion.ImageEditing.TurboEditModel"] = 2618100899L,
        ["AiDotNet.Diffusion.ImageEditing.TurboFillModel"] = 2618103779L,
        ["AiDotNet.Diffusion.ImageEditing.UltraEditModel"] = 915403619L,
        ["AiDotNet.Diffusion.MotionGeneration.MoMaskModel"] = 846252591L,
        ["AiDotNet.Diffusion.MotionGeneration.MotionDiffuseModel"] = 846252591L,
        ["AiDotNet.Diffusion.MotionGeneration.MotionDiffusionModel"] = 852890217L,
        ["AiDotNet.Diffusion.Panorama.CubeDiffModel"] = 915392099L,
        ["AiDotNet.Diffusion.Panorama.DiffPanoModel"] = 915392099L,
        ["AiDotNet.Diffusion.Panorama.MultiDiffusionModel"] = 915392099L,
        ["AiDotNet.Diffusion.Panorama.SpotDiffusionModel"] = 915392099L,
        ["AiDotNet.Diffusion.Panorama.StitchDiffusionModel"] = 915392099L,
        ["AiDotNet.Diffusion.Panorama.SyncDiffusionModel"] = 915392099L,
        ["AiDotNet.Diffusion.StyleTransfer.ConsisLoRAModel"] = 915392099L,
        ["AiDotNet.Diffusion.StyleTransfer.InstantStyleModel"] = 2618089379L,
        ["AiDotNet.Diffusion.StyleTransfer.KLoRAStyleModel"] = 915392099L,
        ["AiDotNet.Diffusion.StyleTransfer.RBModulationModel"] = 915392099L,
        ["AiDotNet.Diffusion.StyleTransfer.SASTDModel"] = 915392099L,
        ["AiDotNet.Diffusion.StyleTransfer.StyDiffModel"] = 915392099L,
        ["AiDotNet.Diffusion.StyleTransfer.StyleAlignedEditModel"] = 2618089379L,
        ["AiDotNet.Diffusion.StyleTransfer.StyleStudioModel"] = 915392099L,
        ["AiDotNet.Diffusion.StyleTransfer.TLoRAModel"] = 918589027L,
        ["AiDotNet.Diffusion.StyleTransfer.UniVSTModel"] = 663395619L,
        ["AiDotNet.Diffusion.SuperResolution.CCSRModel"] = 921793379L,
        ["AiDotNet.Diffusion.SuperResolution.DiffBIRModel"] = 915392099L,
        ["AiDotNet.Diffusion.SuperResolution.PASDModel"] = 921793379L,
        ["AiDotNet.Diffusion.SuperResolution.SDUpscalerModel"] = 921790499L,
        ["AiDotNet.Diffusion.SuperResolution.SUPIRModel"] = 2618089379L,
        ["AiDotNet.Diffusion.SuperResolution.SeeSRModel"] = 921793379L,
        ["AiDotNet.Diffusion.SuperResolution.StableSRModel"] = 915392099L,
        ["AiDotNet.Diffusion.SuperResolution.TSDSRModel"] = 921793379L,
        ["AiDotNet.Diffusion.SuperResolution.UpscaleAVideoModel"] = 733249679L,
        ["AiDotNet.Diffusion.TextToImage.CogView4Model"] = 846529395L,
        ["AiDotNet.Diffusion.TextToImage.DallE2Model"] = 1422971480L,
        ["AiDotNet.Diffusion.TextToImage.DallE3Model"] = 915392099L,
        ["AiDotNet.Diffusion.TextToImage.DeepFloydIFModel"] = 839453275L,
        ["AiDotNet.Diffusion.TextToImage.EDiffIModel"] = 947340899L,
        ["AiDotNet.Diffusion.TextToImage.Flux1Model"] = 11973179379L,
        ["AiDotNet.Diffusion.TextToImage.Flux2Model"] = 11973179379L,
        ["AiDotNet.Diffusion.TextToImage.HiDreamModel"] = 9081767923L,
        ["AiDotNet.Diffusion.TextToImage.HunyuanDiTModel"] = 1808401711L,
        ["AiDotNet.Diffusion.TextToImage.Ideogram3Model"] = 846529395L,
        ["AiDotNet.Diffusion.TextToImage.Imagen2Model"] = 1308413859L,
        ["AiDotNet.Diffusion.TextToImage.Imagen3Model"] = 846529395L,
        ["AiDotNet.Diffusion.TextToImage.ImagenModel"] = 3485664219L,
        ["AiDotNet.Diffusion.TextToImage.KandinskyModel"] = 2354863907L,
        ["AiDotNet.Diffusion.TextToImage.KolorsModel"] = 735812899L,
        ["AiDotNet.Diffusion.TextToImage.LuminaImage2Model"] = 9000943603L,
        ["AiDotNet.Diffusion.TextToImage.LuminaT2XModel"] = 61140399L,
        ["AiDotNet.Diffusion.TextToImage.MeissonicModel"] = 517754867L,
        ["AiDotNet.Diffusion.TextToImage.MidJourneyV7Model"] = 9081767923L,
        ["AiDotNet.Diffusion.TextToImage.OmniGenModel"] = 2905325231L,
        ["AiDotNet.Diffusion.TextToImage.PixArtDeltaModel"] = 1036175919L,
        ["AiDotNet.Diffusion.TextToImage.PixArtModel"] = 1036175919L,
        ["AiDotNet.Diffusion.TextToImage.PixArtSigmaModel"] = 1036175919L,
        ["AiDotNet.Diffusion.TextToImage.PlaygroundV25Model"] = 2618089379L,
        ["AiDotNet.Diffusion.TextToImage.PlaygroundV3Model"] = 9081767923L,
        ["AiDotNet.Diffusion.TextToImage.RAPHAELModel"] = 921781859L,
        ["AiDotNet.Diffusion.TextToImage.RecraftV3Model"] = 3719811059L,
        ["AiDotNet.Diffusion.TextToImage.SANAModel"] = 482477091L,
        ["AiDotNet.Diffusion.TextToImage.SDXLModel"] = 2623334819L,
        ["AiDotNet.Diffusion.TextToImage.StableCascadeModel"] = 2583855227L,
        ["AiDotNet.Diffusion.TextToImage.StableDiffusion15Model"] = 915392099L,
        ["AiDotNet.Diffusion.TextToImage.StableDiffusion2Model"] = 921781859L,
        ["AiDotNet.Diffusion.TextToImage.StableDiffusion35Model"] = 3719811059L,
        ["AiDotNet.Diffusion.TextToImage.StableDiffusion3Model"] = 2118885363L,
        ["AiDotNet.Diffusion.ThreeD.DreamGaussianModel"] = 915392099L,
        ["AiDotNet.Diffusion.ThreeD.Instant3DModel"] = 668966179L,
        ["AiDotNet.Diffusion.ThreeD.LGMModel"] = 158423085L,
        ["AiDotNet.Diffusion.ThreeD.MVDreamModel"] = 1789354087L,
        ["AiDotNet.Diffusion.ThreeD.Magic3DModel"] = 1496480102L,
        ["AiDotNet.Diffusion.ThreeD.MeshyModel"] = 668966179L,
        ["AiDotNet.Diffusion.ThreeD.One2345Model"] = 915403619L,
        ["AiDotNet.Diffusion.ThreeD.PointEModel"] = 88324453L,
        ["AiDotNet.Diffusion.ThreeD.ShapEModel"] = 224443487L,
        ["AiDotNet.Diffusion.ThreeD.SyncDreamerModel"] = 915392099L,
        ["AiDotNet.Diffusion.ThreeD.TripoSRModel"] = 407519907L,
        ["AiDotNet.Diffusion.ThreeD.Wonder3DModel"] = 915392099L,
        // Recorded after #2847 fixed its construction (it overflowed the stack before).
        ["AiDotNet.Diffusion.ThreeD.DreamFusionModel"] = 51535111L,
        // Includes the camera projection, (768 + 4) x 768 + 768 = 593,664 (Liu et al. 2023, section 3.2), and the
        // image encoder's self-attention and layer norms, +28,359,168 (review of #2852), and its learned class token, + 768:
        // the conditioning is the single pooled CLIP image embedding (Liu et al. 2023, section 3.2).
        ["AiDotNet.Diffusion.ThreeD.Zero123Model"] = 1001616995L,
        ["AiDotNet.Diffusion.Video.AllegroModel"] = 2857885083L,
        ["AiDotNet.Diffusion.Video.AnimateDiffModel"] = 915392099L,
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
        ["AiDotNet.Diffusion.VirtualTryOn.CATDMModel"] = 915406499L,
        ["AiDotNet.Diffusion.VirtualTryOn.CatVTONModel"] = 915415139L,
        ["AiDotNet.Diffusion.VirtualTryOn.FashionVDMModel"] = 915406499L,
        ["AiDotNet.Diffusion.VirtualTryOn.IDMVTONModel"] = 915406499L,
        ["AiDotNet.Diffusion.VirtualTryOn.StableVITONModel"] = 915403619L,
        ["AiDotNet.VisionLanguage.Editing.EmuEdit"] = 944015747L,
        ["AiDotNet.VisionLanguage.Editing.MGIE"] = 7986978663L,
        ["AiDotNet.VisionLanguage.Editing.SmartEdit"] = 943745891L,
    };
}

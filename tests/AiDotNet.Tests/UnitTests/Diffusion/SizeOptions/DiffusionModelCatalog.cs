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
    /// diffusion-options parameter (null leaves every parameter at its default). A model with its own subclass of
    /// <see cref="DiffusionModelOptions{T}"/> gets that subclass with the same settings.
    /// </summary>
    /// <param name="openType">The model's open generic definition.</param>
    /// <param name="options">The diffusion options to pass, or null for the default.</param>
    /// <param name="boundOtherOptions">
    /// Also pass generated test-scale bounds for the constructor's other options parameters, as the generated sweeps do
    /// and for a model's own settings when its options class derives from the diffusion options.
    /// </param>
    internal static DiffusionModelBase<float> Build(Type openType, DiffusionModelOptions<float>? options, bool boundOtherOptions = false)
    {
        var closed = openType.MakeGenericType(typeof(float));
        var constructor = AllOptionalConstructor(closed)
            ?? throw new InvalidOperationException($"{closed.Name} has no constructor whose parameters are all optional.");
        var parameters = constructor.GetParameters();
        var arguments = parameters.Select(p => p.DefaultValue).ToArray();
        int slot = -1;
        if (options is not null)
        {
            slot = Array.FindIndex(parameters, p => p.ParameterType == typeof(DiffusionModelOptions<float>));
            if (slot < 0) slot = Array.FindIndex(parameters, p => TakesDiffusionOptions(p.ParameterType));
            if (slot < 0)
                throw new InvalidOperationException($"{closed.Name} takes no DiffusionModelOptions, so its sizes cannot be set.");
            arguments[slot] = InOptionsType(options, parameters[slot].ParameterType, boundOtherOptions);
        }

        if (boundOtherOptions)
        {
            for (int i = 0; i < parameters.Length; i++)
            {
                var type = Nullable.GetUnderlyingType(parameters[i].ParameterType) ?? parameters[i].ParameterType;
                if (i == slot || type == typeof(DiffusionModelOptions<float>) || !type.IsClass || type == typeof(string)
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

    private static bool TakesDiffusionOptions(Type type) => typeof(DiffusionModelOptions<float>).IsAssignableFrom(type);

    /// <summary>
    /// The settings of <paramref name="options"/> as the options type a constructor takes. A setting left at its default
    /// keeps the subclass's own default, such as UniVST's noise schedule. With <paramref name="bounded"/> the sizes only the
    /// subclass has are small ones.
    /// </summary>
    private static DiffusionModelOptions<float> InOptionsType(DiffusionModelOptions<float> options, Type type, bool bounded)
    {
        if (type.IsInstanceOfType(options)) return options;

        var own = ((bounded ? AiDotNet.Testing.ModelTestScale.CreateBoundedOptions(type) : null)
            ?? Activator.CreateInstance(type)) as DiffusionModelOptions<float>
            ?? throw new InvalidOperationException($"{type.Name} cannot be created without arguments.");
        // Its vision encoder reads patches of 14 pixels, which the bounded 32 does not divide into.
        if (bounded && own is AiDotNet.VisionLanguage.Editing.SmartEditOptions<float> smart) smart.ImageSize = 28;
        var unset = new DiffusionModelOptions<float>();
        foreach (var setting in typeof(DiffusionModelOptions<float>).GetProperties(BindingFlags.Public | BindingFlags.Instance))
        {
            if (!setting.CanRead || !setting.CanWrite || setting.GetIndexParameters().Length > 0) continue;
            object? value = setting.GetValue(options);
            if (value is ModelOptions || !Equals(value, setting.GetValue(unset))) setting.SetValue(own, value);
        }

        return own;
    }

    /// <summary>The all-optional constructor taking diffusion options, else the widest all-optional one.</summary>
    private static ConstructorInfo? AllOptionalConstructor(Type closed) =>
        closed.GetConstructors()
            .Where(c => c.GetParameters().All(p => p.HasDefaultValue))
            .OrderByDescending(c => c.GetParameters().Any(p => p.ParameterType == typeof(DiffusionModelOptions<float>)))
            .ThenByDescending(c => c.GetParameters().Any(p => TakesDiffusionOptions(p.ParameterType)))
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
    /// Parameter counts of every model built with default options. Unset size settings must reproduce these exactly.
    /// </summary>
    /// <remarks>
    /// An entry with a diffusers source comment is the parameter count of that reference architecture, counted with
    /// diffusers' <c>from_config</c> (no weights). An entry marked unverified, or with no comment, is the default
    /// build's count and has not yet been checked against a reference configuration.
    /// </remarks>
    internal static readonly IReadOnlyDictionary<string, long> PaperParameterCounts = new Dictionary<string, long>(StringComparer.Ordinal)
    {
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.AutoML.DiffusionAutoMLModel"] = 163181611L,
        // diffusers 0.43 from_config: AudioLDM2UNet2DConditionModel from the cvssp/audioldm2-large unet config (718,012,296) + AutoencoderKL from the cvssp/audioldm2-large vae config (55,376,873) + AudioLDM2ProjectionModel from the cvssp/audioldm2-large projection_model config (1,184,256).
        ["AiDotNet.Diffusion.Audio.AudioLDM2Model"] = 774573425L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the cvssp/audioldm-s-full-v2 unet config (185,036,552) + AutoencoderKL from the cvssp/audioldm-s-full-v2 vae config (55,376,873).
        ["AiDotNet.Diffusion.Audio.AudioLDMModel"] = 240413425L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.Audio.JEN1Model"] = 616036481L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.Audio.RiffusionModel"] = 943174827L,
        ["AiDotNet.Diffusion.Audio.StableAudioModel"] = 1206167041L,
        ["AiDotNet.Diffusion.Audio.UdioModel"] = 2771604481L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.Control.ControlARModel"] = 1056216627L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.Control.ControlNeXtModel"] = 944890923L,
        // Unverified: reference config gated; the default build's count, not checked against a reference configuration.
        ["AiDotNet.Diffusion.Control.ControlNetFluxModel"] = 15318028819L,
        // Unverified: the default build's count. SD1.5 U-Net and VAE with a 9-channel inpainting U-Net and a 3-channel-hint ControlNet branch (lllyasviel/control_v11p_sd15_inpaint pairs the 4-channel SD1.5 U-Net with a 361,279,120 ControlNet); no reference config matches this variant.
        ["AiDotNet.Diffusion.Control.ControlNetInpaintingModel"] = 1304482747L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.Control.ControlNetLiteModel"] = 952409387L,
        // diffusers 0.43 from_config: UNet2DConditionModel and AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 configs (859,520,964 + 83,653,863) + ControlNetModel from the lllyasviel/sd-controlnet-canny config (361,279,120).
        ["AiDotNet.Diffusion.Control.ControlNetModel"] = 1304453947L,
        // Unverified: reference config gated; the default build's count, not checked against a reference configuration.
        ["AiDotNet.Diffusion.Control.ControlNetPlusPlusFluxModel"] = 15318028819L,
        // diffusers 0.43 from_config: UNet2DConditionModel and AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 configs (859,520,964 + 83,653,863) + ControlNetModel from the lllyasviel/sd-controlnet-canny config (361,279,120).
        ["AiDotNet.Diffusion.Control.ControlNetPlusPlusModel"] = 1304453947L,
        // diffusers 0.43 from_config: UNet2DConditionModel and AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 configs (859,520,964 + 83,653,863) + ControlNetModel from the lllyasviel/sd-controlnet-canny config (361,279,120).
        ["AiDotNet.Diffusion.Control.ControlNetQRModel"] = 1304453947L,
        // Unverified: reference config gated; the default build's count, not checked against a reference configuration.
        ["AiDotNet.Diffusion.Control.ControlNetSD3Model"] = 5640456723L,
        // diffusers 0.43 from_config: SD1.5 UNet2DConditionModel and AutoencoderKL (as above, 943,174,827) + ControlNetModel from the lllyasviel/sd-controlnet-canny config (361,279,120).
        ["AiDotNet.Diffusion.Control.ControlNetTileModel"] = 1304453947L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stabilityai/stable-diffusion-xl-base-1.0 unet config (2,567,463,684) + ControlNetUnionModel from the xinsir/controlnet-union-sdxl-1.0 config (1,255,958,800) + AutoencoderKL from the stabilityai/stable-diffusion-xl-base-1.0 vae config (83,653,863).
        ["AiDotNet.Diffusion.Control.ControlNetUnionModel"] = 3907076347L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.Control.ControlNetUnionProModel"] = 1304466747L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.Control.ControlNetXSModel"] = 947754191L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.Control.IPAdapterFaceIDModel"] = 943174827L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.Control.IPAdapterFaceIDPlusModel"] = 944356011L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.Control.IPAdapterModel"] = 1031747499L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.Control.IPAdapterPlusModel"] = 943962027L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stabilityai/stable-diffusion-xl-base-1.0 unet config (2,567,463,684) + AutoencoderKL from the stabilityai/stable-diffusion-xl-base-1.0 vae config (83,653,863).
        ["AiDotNet.Diffusion.Control.InstantIDModel"] = 2651117547L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stabilityai/stable-diffusion-xl-base-1.0 unet config (2,567,463,684) + AutoencoderKL from the stabilityai/stable-diffusion-xl-base-1.0 vae config (83,653,863).
        ["AiDotNet.Diffusion.Control.PhotoMakerModel"] = 2651117547L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.Control.ReferenceOnlyModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.Control.StyleAlignedModel"] = 943174827L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.Control.T2IAdapterModel"] = 967821103L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.Control.UniControlNetModel"] = 943174827L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.DDPMModel"] = 35741699L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.FastGeneration.ARDiffusionModel"] = 874127755L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.FastGeneration.AuraFlowModel"] = 1478868727L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.FastGeneration.AutoRegressiveMaskedDiffusion"] = 874313107L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.ConsistencyModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.DMD2Model"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.EasyConsistencyModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.FlashDiffusionModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.FlowMapModel"] = 943174827L,
        // Unverified: reference config gated; the default build's count, not checked against a reference configuration.
        ["AiDotNet.Diffusion.FastGeneration.Flux2SchnellModel"] = 12000963091L,
        // Unverified: reference config gated; the default build's count, not checked against a reference configuration.
        ["AiDotNet.Diffusion.FastGeneration.FluxSchnellModel"] = 12000963091L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stabilityai/stable-diffusion-xl-base-1.0 unet config (2,567,463,684) + AutoencoderKL from the stabilityai/stable-diffusion-xl-base-1.0 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.HyperSDModel"] = 2651117547L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.FastGeneration.ImprovedConsistencyModel"] = 517024491L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.InstaFlowModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.LatentConsistencyModel"] = 943174827L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.FastGeneration.MARModel"] = 620322323L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.MultiStepConsistencyModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.MultistepLCModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.OSDSModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stabilityai/stable-diffusion-xl-base-1.0 unet config (2,567,463,684) + AutoencoderKL from the stabilityai/stable-diffusion-xl-base-1.0 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.PCMModel"] = 2651117547L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.PeRFlowModel"] = 943174827L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.FastGeneration.PixArtDeltaLCMModel"] = 874035319L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.FastGeneration.SANASprintModel"] = 1876453795L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.SCottModel"] = 943174827L,
        // Unverified: reference config gated; the default build's count, not checked against a reference configuration.
        ["AiDotNet.Diffusion.FastGeneration.SD3FlashModel"] = 3747594771L,
        // Unverified: reference config gated; the default build's count, not checked against a reference configuration.
        ["AiDotNet.Diffusion.FastGeneration.SD3TurboModel"] = 3747594771L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the sd2-community/stable-diffusion-2-1 unet config (865,910,724) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.SDTurboModel"] = 949564587L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stabilityai/stable-diffusion-xl-base-1.0 unet config (2,567,463,684) + AutoencoderKL from the stabilityai/stable-diffusion-xl-base-1.0 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.SDXLLightningModel"] = 2651117547L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stabilityai/stable-diffusion-xl-base-1.0 unet config (2,567,463,684) + AutoencoderKL from the stabilityai/stable-diffusion-xl-base-1.0 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.SDXLTurboModel"] = 2651117547L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.FastGeneration.SenseFlowModel"] = 12000963091L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.FastGeneration.SiDDiTModel"] = 874035319L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.SiDModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.SwiftBrushModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.TCDModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.FastGeneration.TrainingEfficientLCM"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the timbrooks/instruct-pix2pix unet config (in_channels 8) (859,532,484) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.AnyEditModel"] = 943186347L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.BlendedDiffusionModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-inpainting unet config (in_channels 9) (859,535,364) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.BrushEditModel"] = 943189227L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-inpainting unet config (in_channels 9) (859,535,364) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.BrushNetModel"] = 943189227L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the diffusers/stable-diffusion-xl-1.0-inpainting-0.1 unet config (2,567,478,084) + AutoencoderKL from the stabilityai/stable-diffusion-xl-base-1.0 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.BrushNetXModel"] = 2651131947L,
        // diffusers 0.36 from_config: UNet2DConditionModel from the stabilityai/sd-turbo unet config, which GaParmar/img2img-turbo loads (865,910,724) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.CycleGANTurboModel"] = 949564587L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.DiffEditModel"] = 943174827L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.ImageEditing.FlowEditModel"] = 12000963091L,
        // Unverified: reference config gated; the default build's count, not checked against a reference configuration.
        ["AiDotNet.Diffusion.ImageEditing.FluxInpaintingModel"] = 12000963091L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-inpainting unet config (in_channels 9) (859,535,364) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.FreeInpaintModel"] = 943189227L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-inpainting unet config (in_channels 9) (859,535,364) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.HDPainterModel"] = 943189227L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.ImageEditing.ICEditModel"] = 874313107L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.ImagicModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the timbrooks/instruct-pix2pix unet config (in_channels 8) (859,532,484) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.InstructPix2PixModel"] = 943186347L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.LEDITSPPModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.MagicBrushModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.NullTextInversionModel"] = 943174827L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.ImageEditing.OmniGen2Model"] = 874313107L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-inpainting unet config (in_channels 9) (859,535,364) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.PaintByExampleModel"] = 943189227L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.Pix2PixZeroModel"] = 943174827L,
        // diffusers 0.36 from_config: UNet2DConditionModel from the PowerPaint-v1 unet config (JunhaoZhuang/PowerPaint-v1, packaged for diffusers as Sanster/PowerPaint-V1-stable-diffusion-inpainting: SD 1.5 inpainting, in_channels 9, cross_attention_dim 768; 859,535,364) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.PowerPaintModel"] = 943189227L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.PromptToPromptModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-inpainting unet config (in_channels 9) (859,535,364) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.RADModel"] = 943189227L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-inpainting unet config (in_channels 9) (859,535,364) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.ReplaceAnythingModel"] = 943189227L,
        // Unverified: reference config gated; the default build's count, not checked against a reference configuration.
        ["AiDotNet.Diffusion.ImageEditing.SD3InpaintingModel"] = 3747594771L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.SDEditModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the diffusers/stable-diffusion-xl-1.0-inpainting-0.1 unet config (2,567,478,084) + AutoencoderKL from the stabilityai/stable-diffusion-xl-base-1.0 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.SDXLInpaintingModel"] = 2651131947L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.ImageEditing.SeedEdit3Model"] = 874313107L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.ImageEditing.Step1XEditModel"] = 874313107L,
        // Unverified: the default build's count. SDXL base's U-Net layout (transformer_layers_per_block [1, 2, 10], add-embedding 2816) reading 8 input channels, + the SDXL VAE; no reference config has been checked.
        ["AiDotNet.Diffusion.ImageEditing.TurboEditModel"] = 2651129067L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the diffusers/stable-diffusion-xl-1.0-inpainting-0.1 unet config (2,567,478,084) + AutoencoderKL from the stabilityai/stable-diffusion-xl-base-1.0 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.TurboFillModel"] = 2651131947L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the timbrooks/instruct-pix2pix unet config (in_channels 8) (859,532,484) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ImageEditing.UltraEditModel"] = 943186347L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.MotionGeneration.MoMaskModel"] = 874035319L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.MotionGeneration.MotionDiffuseModel"] = 874035319L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.MotionGeneration.MotionDiffusionModel"] = 880950075L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.Panorama.CubeDiffModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.Panorama.DiffPanoModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.Panorama.MultiDiffusionModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.Panorama.SpotDiffusionModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.Panorama.StitchDiffusionModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.Panorama.SyncDiffusionModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.StyleTransfer.ConsisLoRAModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stabilityai/stable-diffusion-xl-base-1.0 unet config (2,567,463,684) + AutoencoderKL from the stabilityai/stable-diffusion-xl-base-1.0 vae config (83,653,863).
        ["AiDotNet.Diffusion.StyleTransfer.InstantStyleModel"] = 2651117547L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.StyleTransfer.KLoRAStyleModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.StyleTransfer.RBModulationModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.StyleTransfer.SASTDModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.StyleTransfer.StyDiffModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stabilityai/stable-diffusion-xl-base-1.0 unet config (2,567,463,684) + AutoencoderKL from the stabilityai/stable-diffusion-xl-base-1.0 vae config (83,653,863).
        ["AiDotNet.Diffusion.StyleTransfer.StyleAlignedEditModel"] = 2651117547L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.StyleTransfer.StyleStudioModel"] = 943174827L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.StyleTransfer.TLoRAModel"] = 946371755L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.StyleTransfer.UniVSTModel"] = 691178347L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the sd2-community/stable-diffusion-2-1 unet config with in_channels 8 (865,922,244) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.SuperResolution.CCSRModel"] = 949576107L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.SuperResolution.DiffBIRModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the sd2-community/stable-diffusion-2-1 unet config with in_channels 8 (865,922,244) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.SuperResolution.PASDModel"] = 949576107L,
        // diffusers 0.36 from_config: UNet2DConditionModel from the stabilityai/stable-diffusion-x4-upscaler unet config (473,398,020) + AutoencoderKL from its vae config (55,325,927).
        ["AiDotNet.Diffusion.SuperResolution.SDUpscalerModel"] = 528723947L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stabilityai/stable-diffusion-xl-base-1.0 unet config (2,567,463,684) + AutoencoderKL from the stabilityai/stable-diffusion-xl-base-1.0 vae config (83,653,863).
        ["AiDotNet.Diffusion.SuperResolution.SUPIRModel"] = 2651117547L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the sd2-community/stable-diffusion-2-1 unet config with in_channels 8 (865,922,244) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.SuperResolution.SeeSRModel"] = 949576107L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.SuperResolution.StableSRModel"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the sd2-community/stable-diffusion-2-1 unet config with in_channels 8 (865,922,244) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.SuperResolution.TSDSRModel"] = 949576107L,
        ["AiDotNet.Diffusion.SuperResolution.UpscaleAVideoModel"] = 733249679L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.CogView4Model"] = 874313107L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.DallE2Model"] = 1429201794L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.TextToImage.DallE3Model"] = 943174827L,
        // Unverified: reference config gated; the default build's count, not checked against a reference configuration.
        ["AiDotNet.Diffusion.TextToImage.DeepFloydIFModel"] = 845683589L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.EDiffIModel"] = 975123627L,
        // Unverified: reference config gated; the default build's count, not checked against a reference configuration.
        ["AiDotNet.Diffusion.TextToImage.Flux1Model"] = 12000963091L,
        // Unverified: reference config gated; the default build's count, not checked against a reference configuration.
        ["AiDotNet.Diffusion.TextToImage.Flux2Model"] = 12000963091L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.HiDreamModel"] = 9109551635L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.HunyuanDiTModel"] = 1836184439L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.Ideogram3Model"] = 874313107L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.Imagen2Model"] = 1336196587L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.Imagen3Model"] = 874313107L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.ImagenModel"] = 3491894533L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.KandinskyModel"] = 2382646635L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the Kwai-Kolors/Kolors-diffusers unet config (2,579,458,820, with the 4096-to-2048 ChatGLM text projection) + AutoencoderKL from the Kwai-Kolors/Kolors-diffusers vae config (83,653,863).
        ["AiDotNet.Diffusion.TextToImage.KolorsModel"] = 2663112683L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.LuminaImage2Model"] = 9028727315L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.LuminaT2XModel"] = 88923127L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.MeissonicModel"] = 545538579L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.MidJourneyV7Model"] = 9109551635L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.OmniGenModel"] = 2933107959L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.PixArtDeltaModel"] = 1063958647L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.PixArtModel"] = 1063958647L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.PixArtSigmaModel"] = 1063958647L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stabilityai/stable-diffusion-xl-base-1.0 unet config (2,567,463,684) + AutoencoderKL from the stabilityai/stable-diffusion-xl-base-1.0 vae config (83,653,863).
        ["AiDotNet.Diffusion.TextToImage.PlaygroundV25Model"] = 2651117547L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.PlaygroundV3Model"] = 9109551635L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the sd2-community/stable-diffusion-2-1 unet config (865,910,724) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.TextToImage.RAPHAELModel"] = 949564587L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.RecraftV3Model"] = 3747594771L,
        ["AiDotNet.Diffusion.TextToImage.SANAModel"] = 482477091L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stabilityai/stable-diffusion-xl-base-1.0 unet config (2,567,463,684) + AutoencoderKL from the stabilityai/stable-diffusion-xl-base-1.0 vae config (83,653,863).
        ["AiDotNet.Diffusion.TextToImage.SDXLModel"] = 2651117547L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.TextToImage.StableCascadeModel"] = 2611628731L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.TextToImage.StableDiffusion15Model"] = 943174827L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the sd2-community/stable-diffusion-2-1 unet config (865,910,724) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.TextToImage.StableDiffusion2Model"] = 949564587L,
        // Unverified: reference config gated; the default build's count, not checked against a reference configuration.
        ["AiDotNet.Diffusion.TextToImage.StableDiffusion35Model"] = 3747594771L,
        // Unverified: reference config gated; the default build's count, not checked against a reference configuration.
        ["AiDotNet.Diffusion.TextToImage.StableDiffusion3Model"] = 2146669075L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ThreeD.DreamGaussianModel"] = 943174827L,
        // Unverified: the default build's count. SDXL base's U-Net layout (transformer_layers_per_block [1, 2, 10], add-embedding 2816) with 1024-wide cross-attention, + the SDXL VAE; no reference config has been checked.
        ["AiDotNet.Diffusion.ThreeD.Instant3DModel"] = 2480723947L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.ThreeD.LGMModel"] = 186205813L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.ThreeD.MVDreamModel"] = 1817136815L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.ThreeD.Magic3DModel"] = 1524262830L,
        // Unverified: the default build's count. SDXL base's U-Net layout (transformer_layers_per_block [1, 2, 10], add-embedding 2816) with 1024-wide cross-attention, + the SDXL VAE; no reference config has been checked.
        ["AiDotNet.Diffusion.ThreeD.MeshyModel"] = 2480723947L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the timbrooks/instruct-pix2pix unet config (in_channels 8) (859,532,484) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ThreeD.One2345Model"] = 943186347L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.ThreeD.PointEModel"] = 95277229L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.ThreeD.ShapEModel"] = 231396263L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ThreeD.SyncDreamerModel"] = 943174827L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.ThreeD.TripoSRModel"] = 435302635L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.ThreeD.Wonder3DModel"] = 943174827L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.ThreeD.DreamFusionModel"] = 58487887L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.ThreeD.Zero123Model"] = 1029399723L,
        ["AiDotNet.Diffusion.Video.AllegroModel"] = 2857885083L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config (859,520,964) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.Video.AnimateDiffModel"] = 943174827L,
        ["AiDotNet.Diffusion.Video.AudioVisual.EmuVideo2Model"] = 4829918179L,
        ["AiDotNet.Diffusion.Video.AudioVisual.EmuVideoModel"] = 2858247651L,
        // CogVideo: the paper default of 2 temporal layers per block is now built; was 1,738,801,331 (+345,108,864).
        ["AiDotNet.Diffusion.Video.CogVideoModel"] = 2083910195L,
        ["AiDotNet.Diffusion.Video.CogVideoX15Model"] = 5444841187L,
        ["AiDotNet.Diffusion.Video.HunyuanVideo15Model"] = 7997947107L,
        ["AiDotNet.Diffusion.Video.HunyuanVideoModel"] = 8374288867L,
        ["AiDotNet.Diffusion.Video.Kling26Model"] = 7556129251L,
        ["AiDotNet.Diffusion.Video.KlingModel"] = 3630360035L,
        ["AiDotNet.Diffusion.Video.LTXVideoModel"] = 1720360451L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.Video.LatteModel"] = 1063958647L,
        ["AiDotNet.Diffusion.Video.LongVideo.FreeNoiseVideoModel"] = 1092531727L,
        ["AiDotNet.Diffusion.Video.LongVideo.LoongModel"] = 2472191459L,
        ["AiDotNet.Diffusion.Video.LongVideo.Show1Model"] = 1092531727L,
        ["AiDotNet.Diffusion.Video.LongVideo.SnapVideoModel"] = 2858247651L,
        ["AiDotNet.Diffusion.Video.LongVideo.StreamingT2VModel"] = 1092531727L,
        ["AiDotNet.Diffusion.Video.LumaRay2Model"] = 4829918179L,
        ["AiDotNet.Diffusion.Video.LumaRay3Model"] = 8374288867L,
        ["AiDotNet.Diffusion.Video.LumiereModel"] = 1092531727L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.Video.LuminaT2XModel"] = 1634785015L,
        ["AiDotNet.Diffusion.Video.MAGI1Model"] = 8374288867L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.Video.MakeAVideoModel"] = 958325867L,
        ["AiDotNet.Diffusion.Video.MinimaxVideoModel"] = 4829918179L,
        ["AiDotNet.Diffusion.Video.Mochi1Model"] = 9977716427L,
        ["AiDotNet.Diffusion.Video.Mochi1PreviewModel"] = 10010454475L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.Diffusion.Video.ModelScopeT2VModel"] = 963894827L,
        ["AiDotNet.Diffusion.Video.MovieGenModel"] = 17159970275L,
        ["AiDotNet.Diffusion.Video.OpenSora13Model"] = 1106356507L,
        ["AiDotNet.Diffusion.Video.OpenSora2Model"] = 3277041891L,
        ["AiDotNet.Diffusion.Video.OpenSoraModel"] = 1073618459L,
        ["AiDotNet.Diffusion.Video.Pika21Model"] = 2472191459L,
        ["AiDotNet.Diffusion.Video.PyramidFlowModel"] = 1521580003L,
        ["AiDotNet.Diffusion.Video.RunwayGen4Model"] = 8374288867L,
        ["AiDotNet.Diffusion.Video.RunwayGenModel"] = 940818191L,
        ["AiDotNet.Diffusion.Video.Seedance1Model"] = 8374288867L,
        ["AiDotNet.Diffusion.Video.SkyReelsV1Model"] = 7997947107L,
        ["AiDotNet.Diffusion.Video.Sora2Model"] = 17159970275L,
        ["AiDotNet.Diffusion.Video.SoraModel"] = 10010608099L,
        ["AiDotNet.Diffusion.Video.StableVideoDiffusion"] = 940818191L,
        ["AiDotNet.Diffusion.Video.StepVideoModel"] = 8374288867L,
        ["AiDotNet.Diffusion.Video.Veo3Model"] = 17159970275L,
        ["AiDotNet.Diffusion.Video.VeoModel"] = 5994288099L,
        ["AiDotNet.Diffusion.Video.VideoCrafter2Model"] = 1092531727L,
        // VideoCrafter: the paper default of 2 temporal layers per block is now built; was 973,490,319 (+206,882,880).
        ["AiDotNet.Diffusion.Video.VideoCrafterModel"] = 1180373199L,
        ["AiDotNet.Diffusion.Video.VideoEditing.FateZeroModel"] = 1092531727L,
        ["AiDotNet.Diffusion.Video.VideoEditing.FlowVidModel"] = 1092531727L,
        ["AiDotNet.Diffusion.Video.VideoEditing.InstructVid2VidModel"] = 1092531727L,
        ["AiDotNet.Diffusion.Video.VideoEditing.TokenFlowModel"] = 1092531727L,
        ["AiDotNet.Diffusion.Video.VideoEditing.VideoP2PModel"] = 1092531727L,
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
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-inpainting unet config (in_channels 9) (859,535,364) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.VirtualTryOn.CATDMModel"] = 943189227L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-v1-5 unet config with in_channels 12 (859,544,004) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.VirtualTryOn.CatVTONModel"] = 943197867L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-inpainting unet config (in_channels 9) (859,535,364) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.VirtualTryOn.FashionVDMModel"] = 943189227L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the stable-diffusion-v1-5/stable-diffusion-inpainting unet config (in_channels 9) (859,535,364) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.VirtualTryOn.IDMVTONModel"] = 943189227L,
        // diffusers 0.43 from_config: UNet2DConditionModel from the timbrooks/instruct-pix2pix unet config (in_channels 8) (859,532,484) + AutoencoderKL from the stable-diffusion-v1-5/stable-diffusion-v1-5 vae config (83,653,863).
        ["AiDotNet.Diffusion.VirtualTryOn.StableVITONModel"] = 943186347L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.VisionLanguage.Editing.EmuEdit"] = 996793267L,
        // Unverified: the default build's count; no reference config has been checked for this model.
        ["AiDotNet.VisionLanguage.Editing.MGIE"] = 8014761391L,
        // The official 7B model by its parts: CLIP ViT-L/14 at 224 pixels (303,179,776), LLaVA's projector (4,198,400), LLaMA-7B
        // (6,738,415,616), rank-16 LoRA on its query and value projections (8,388,608), 35 added tokens in both tables (286,720),
        // the six-layer QFormer with 77 queries (65,015,040), the interaction module (29,210,624: transformer 27,308,544, input
        // 787,456, outputs 328,000 and 787,200, position table 1,024), the empty prompt's states (59,136), plus the
        // timbrooks/instruct-pix2pix UNet2DConditionModel (859,532,484) and the Stable Diffusion 1.5 AutoencoderKL (83,653,863).
        ["AiDotNet.VisionLanguage.Editing.SmartEdit"] = 8091941867L,
    };
}

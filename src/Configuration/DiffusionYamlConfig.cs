using System;
using System.Linq;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.Control;
using AiDotNet.Diffusion.ImageEditing;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Panorama;
using AiDotNet.Diffusion.StyleTransfer;
using AiDotNet.Diffusion.SuperResolution;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.ThreeD;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;
using YamlDotNet.Serialization;

namespace AiDotNet.Configuration;

/// <summary>Explicit components for a latent diffusion run. Model-specific scheduler and
/// conditioning defaults come from the selected architecture.</summary>
internal sealed class DiffusionYamlConfig
{
    public DiffusionYamlConfig() { }
    public int? Seed { get; set; }
    public DiffusionTrainingSampleSpace TrainingSampleSpace { get; set; } = DiffusionTrainingSampleSpace.Image;
    public int ImageChannels { get; set; }
    public int LatentChannels { get; set; }
    public int BaseChannels { get; set; }
    public int[] ChannelMultipliers { get; set; } = Array.Empty<int>();
    public int ResidualBlocks { get; set; }
    public int[] AttentionResolutions { get; set; } = Array.Empty<int>();
    public int ContextDimension { get; set; }
    public int Heads { get; set; }

    internal static void Apply<T, TInput, TOutput>(ModelRecipeConfig spec, AiModelBuilder<T, TInput, TOutput> builder,
        ISerializer writer, IDeserializer reader)
    {
        if (typeof(TInput) != typeof(Tensor<T>) || typeof(TOutput) != typeof(Tensor<T>))
            throw new ArgumentException("Latent diffusion requires tensor inputs and targets.");
        if (spec.Options is null || spec.InputHeight <= 0 || spec.InputHeight != spec.InputWidth)
            throw new ArgumentException("Supply a square latent grid and explicit diffusion component options.");

        var config = reader.Deserialize<DiffusionYamlConfig>(writer.Serialize(spec.Options));
        if (config.ImageChannels <= 0 || config.LatentChannels <= 0 || config.BaseChannels <= 0 ||
            config.ResidualBlocks <= 0 || config.ContextDimension <= 0 || config.Heads <= 0 ||
            config.ChannelMultipliers is not { Length: > 0 } || config.ChannelMultipliers.Any(n => n <= 0) ||
            !Enum.IsDefined(typeof(DiffusionTrainingSampleSpace), config.TrainingSampleSpace))
            throw new ArgumentException("Invalid diffusion component settings.");
        var tensors = (AiModelBuilder<T, Tensor<T>, Tensor<T>>)(object)builder;
        tensors.ConfigureModel(config.Select<T>(spec.Type.Trim(), spec.InputHeight));
    }

    private LatentDiffusionModelBase<T> Select<T>(string type, int height)
    {
        int? seed = Seed;
        // A two-stage model needs independent parameter slots for both denoisers.
        // Sharing an instance collapses their checkpoint entries into one.
        UNetNoisePredictor<T> CreateDenoiser(int? initializationSeed) => new UNetNoisePredictor<T>(
            inputChannels: LatentChannels, outputChannels: LatentChannels, baseChannels: BaseChannels,
            channelMultipliers: ChannelMultipliers, numResBlocks: ResidualBlocks,
            attentionResolutions: AttentionResolutions, contextDim: ContextDimension, numHeads: Heads,
            inputHeight: height, seed: initializationSeed);
        var unet = CreateDenoiser(seed);
        var vae = new StandardVAE<T>(
            inputChannels: ImageChannels, latentChannels: LatentChannels, baseChannels: BaseChannels,
            channelMultipliers: ChannelMultipliers, numResBlocksPerLevel: ResidualBlocks, seed: seed);
        LatentDiffusionModelBase<T> model = type switch
        {
            "AnyEditModel" => new AnyEditModel<T>(null, null, null, unet, vae, null, seed),
            "BrushEditModel" => new BrushEditModel<T>(null, null, null, unet, vae, null, seed),
            "BrushNetModel" => new BrushNetModel<T>(null, null, null, unet, vae, null, seed),
            "BrushNetXModel" => new BrushNetXModel<T>(null, null, null, unet, vae, null, seed),
            "ControlNeXtModel" => new ControlNeXtModel<T>(baseUNet: unet, vae: vae, seed: seed),
            "ControlNetInpaintingModel" => new ControlNetInpaintingModel<T>(baseUNet: unet, vae: vae, seed: seed),
            "ControlNetModel" => new ControlNetModel<T>(baseUNet: unet, vae: vae, seed: seed),
            "ControlNetPlusPlusModel" => new ControlNetPlusPlusModel<T>(baseUNet: unet, vae: vae, seed: seed),
            "ControlNetQRModel" => new ControlNetQRModel<T>(baseUNet: unet, vae: vae, seed: seed),
            "ControlNetTileModel" => new ControlNetTileModel<T>(baseUNet: unet, vae: vae, seed: seed),
            "ControlNetUnionProModel" => new ControlNetUnionProModel<T>(baseUNet: unet, vae: vae, seed: seed),
            "CycleGANTurboModel" => new CycleGANTurboModel<T>(null, null, null, unet, vae, null, seed),
            "DallE3Model" => new DallE3Model<T>(null, null, null, unet, vae, null, seed),
            "DiffPanoModel" => new DiffPanoModel<T>(null, null, null, unet, vae, null, seed),
            "DreamGaussianModel" => new DreamGaussianModel<T>(unet: unet, vae: vae, seed: seed),
            "EDiffIModel" => new EDiffIModel<T>(null, null, null, unet, vae, null, seed),
            "FreeInpaintModel" => new FreeInpaintModel<T>(null, null, null, unet, vae, null, seed),
            "HDPainterModel" => new HDPainterModel<T>(null, null, null, unet, vae, null, seed),
            "IPAdapterFaceIDModel" => new IPAdapterFaceIDModel<T>(unet: unet, vae: vae, seed: seed),
            "IPAdapterFaceIDPlusModel" => new IPAdapterFaceIDPlusModel<T>(baseUNet: unet, vae: vae, seed: seed),
            "IPAdapterPlusModel" => new IPAdapterPlusModel<T>(baseUNet: unet, vae: vae, seed: seed),
            "Imagen2Model" => new Imagen2Model<T>(null, null, null, unet, vae, null, seed: seed),
            "Instant3DModel" => new Instant3DModel<T>(unet: unet, vae: vae),
            "KandinskyModel" => new KandinskyModel<T>(null, null, null, unet, CreateDenoiser(seed ^ 0x5A17), vae, null, seed: seed),
            "KolorsModel" => new KolorsModel<T>(null, null, null, unet, vae, null, seed),
            "LEDITSPPModel" => new LEDITSPPModel<T>(null, null, null, unet, vae, null, seed),
            "LGMModel" => new LGMModel<T>(unet: unet, vae: vae, seed: seed),
            "Magic3DModel" => new Magic3DModel<T>(null, null, null, unet, CreateDenoiser(seed ^ 0x5A17), vae, null, seed: seed),
            "MeshyModel" => new MeshyModel<T>(unet: unet, vae: vae, seed: seed),
            "PhotoMakerModel" => new PhotoMakerModel<T>(unet: unet, vae: vae, seed: seed),
            "PlaygroundV25Model" => new PlaygroundV25Model<T>(null, null, null, unet, vae, null, seed),
            "PowerPaintModel" => new PowerPaintModel<T>(null, null, null, unet, vae, null, seed),
            "RADModel" => new RADModel<T>(null, null, null, unet, vae, null, seed),
            "RAPHAELModel" => new RAPHAELModel<T>(null, null, null, unet, vae, null, seed),
            "ReferenceOnlyModel" => new ReferenceOnlyModel<T>(baseUNet: unet, vae: vae, seed: seed),
            "ReplaceAnythingModel" => new ReplaceAnythingModel<T>(null, null, null, unet, vae, null, seed),
            "SDXLInpaintingModel" => new SDXLInpaintingModel<T>(null, null, null, unet, vae, null, seed),
            "SUPIRModel" => new SUPIRModel<T>(null, null, null, unet, vae, null, seed),
            "SeeSRModel" => new SeeSRModel<T>(null, null, null, unet, vae, null, seed),
            "StableSRModel" => new StableSRModel<T>(null, null, null, unet, vae, null, seed),
            "StyleAlignedModel" => new StyleAlignedModel<T>(baseUNet: unet, vae: vae, seed: seed),
            "T2IAdapterModel" => new T2IAdapterModel<T>(unet: unet, vae: vae, seed: seed),
            "TSDSRModel" => new TSDSRModel<T>(null, null, null, unet, vae, null, seed),
            "TurboEditModel" => new TurboEditModel<T>(null, null, null, unet, vae, null, seed),
            "TurboFillModel" => new TurboFillModel<T>(null, null, null, unet, vae, null, seed),
            "UltraEditModel" => new UltraEditModel<T>(null, null, null, unet, vae, null, seed),
            "UniControlNetModel" => new UniControlNetModel<T>(unet: unet, vae: vae, seed: seed),
            "UniVSTModel" => new UniVSTModel<T>(null, null, null, unet, vae, null, seed),
            _ => throw new ArgumentException($"Unknown latent diffusion model '{type}'.", nameof(type))
        };
        model.TrainingSampleSpace = TrainingSampleSpace;
        return model;
    }
}

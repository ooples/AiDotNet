namespace AiDotNet.Models.Options;

/// <summary>
/// Base configuration options for all neural network models.
/// </summary>
/// <remarks>
/// <para>
/// This class provides the foundational options shared by all neural network models,
/// inheriting the Seed property from ModelOptions. Neural network-specific options
/// like learning rate, epochs, and batch size can be added here as the library evolves.
/// </para>
/// <para><b>For Beginners:</b> This contains the basic settings that all neural networks share.
/// More specific neural network types (audio, document, financial, etc.) extend this with
/// domain-specific settings.
/// </para>
/// </remarks>
public class NeuralNetworkOptions : ModelOptions
{
    /// <summary>Initializes the shared neural-network settings with their defaults.</summary>
    public NeuralNetworkOptions()
    {
    }

    /// <summary>Copies the shared neural-network and model settings.</summary>
    /// <param name="other">The source options.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public NeuralNetworkOptions(NeuralNetworkOptions other) : base(other)
    {
        EncoderLayerCount = other.EncoderLayerCount;
    }

    /// <summary>
    /// When providing custom layers via Architecture.Layers, specifies where the encoder ends
    /// and the decoder begins. If null, defaults to half the total layer count.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Most segmentation models split their layers into an encoder (extracts features)
    /// and a decoder (produces predictions). When you supply your own custom layers, set this to indicate
    /// how many of those layers belong to the encoder. If not set, the model assumes an even split.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Synthetic tabular GANs use separate generator and critic networks rather than an encoder/decoder layer split; native generator schema tests exercise inherited split metadata.", ModelType = typeof(AiDotNet.NeuralNetworks.SyntheticData.NeuralSyntheticTabularGeneratorBase<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("IconVSR is bidirectional recurrent propagation with keyframe refill and an upsampler, not an encoder/decoder stack; its custom-layer path runs the supplied layers in sequence, so no layer index marks an encoder end.", ModelType = typeof(AiDotNet.Video.Enhancement.IconVSR<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("UPRNet is a recurrent pyramid of shared flow and synthesis modules, not an encoder/decoder stack; its custom-layer path runs the supplied layers in sequence, so no layer index marks an encoder end.", ModelType = typeof(AiDotNet.Video.FrameInterpolation.UPRNet<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("A detection backbone is an encoder only: it returns the multi-scale feature maps for a detection head, so there is no decoder for an encoder/decoder split to separate.", ModelType = typeof(AiDotNet.ComputerVision.Detection.Backbones.VGG16Backbone<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("Medical SAM 2's Hiera image encoder depth is MedicalSAM2Options.HieraStageDepths (or the ModelSize preset).", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Medical.MedicalSAM2<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("DualX-VSR is a recurrent dual-axial spatial-temporal transformer with an upsampler, not an encoder/decoder stack; its custom-layer path runs the supplied layers in sequence, so no layer index marks an encoder end.", ModelType = typeof(AiDotNet.Video.Enhancement.DualXVSR<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("Upscale-A-Video's native graph is its own latent diffusion model (U-Net, VAE and propagation modules), not a layer list; its custom-layer path runs the supplied layers in sequence, so no layer index marks an encoder end.", ModelType = typeof(AiDotNet.Video.Enhancement.StableVideoSR<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("A network for tables ends in a prediction head, not a decoder; its custom-layer path runs the supplied layers in sequence, so no layer index marks an encoder end.", ModelType = typeof(AiDotNet.NeuralNetworks.Tabular.TabularNeuralNetworkBase<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("A value-at-risk model for tables ends in a prediction head, not a decoder; its custom-layer path runs the supplied layers in sequence, so no layer index marks an encoder end.", ModelType = typeof(AiDotNet.Finance.Base.QuantileRiskModelBase<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("A diffusion text encoder has no decoder, so no layer index marks where the encoder ends; its depth is TextConditionerOptions.NumLayers.", ModelType = typeof(AiDotNet.Diffusion.Conditioning.TextConditioningBase<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("A network for tables ends in a prediction head, not a decoder; its custom-layer path runs the supplied layers in sequence, so no layer index marks an encoder end.", ModelType = typeof(AiDotNet.NeuralNetworks.Tabular.TabularNeuralNetworkBase<>))]
    public int? EncoderLayerCount { get; set; }
}

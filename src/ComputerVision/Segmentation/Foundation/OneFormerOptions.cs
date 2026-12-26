using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// Configuration options for the OneFormer universal segmentation model.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> OneFormer options inherit from NeuralNetworkOptions. OneFormer is trained
/// once on panoptic data and can perform semantic, instance, or panoptic segmentation by simply
/// providing a text prompt describing which task to perform. This "one model, all tasks" approach
/// simplifies deployment.
/// </para>
/// </remarks>
public class OneFormerOptions : CustomBackboneSegmentationOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public OneFormerOptions()
    {
        NumClasses = 150;   // ADE20K
        NumQueries = 250;   // oneformer_swin_large_bs16_160k.yaml (ADE20K, Swin-L)
        DropRate = 0.3;     // Swin-L drop_path_rate
        ModelSize = OneFormerModelSize.SwinLarge;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public OneFormerOptions(OneFormerOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        Seed = other.Seed;
        NumClasses = other.NumClasses;
        NumQueries = other.NumQueries;
        DropRate = other.DropRate;
        CustomLayerRole = other.CustomLayerRole;
        IgnoreIndex = other.IgnoreIndex;
        ModelSize = other.ModelSize;
        ChannelDimensions = other.ChannelDimensions?.ToArray();
        StageDepths = other.StageDepths?.ToArray();
        AttentionHeads = other.AttentionHeads?.ToArray();
        DecoderDimension = other.DecoderDimension;
        WindowSize = other.WindowSize;
        PatchSize = other.PatchSize;
        MlpRatio = other.MlpRatio;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        MaxGradientNorm = other.MaxGradientNorm;
    }

    /// <summary>
    /// Gets or sets the four backbone stage dimensions. A null value uses the paper's
    /// Swin-L and DiNAT-L dimensions [192, 384, 768, 1536]. Each stage must be twice the preceding stage.
    /// </summary>
    public int[]? ChannelDimensions { get; set; }

    /// <summary>
    /// Gets or sets the four backbone stage depths. A null value uses the paper's Swin-L [2, 2, 18, 2] or DiNAT-L
    /// [3, 4, 18, 5] (a DiNAT stage deeper than its paper dilation list repeats that list).
    /// </summary>
    public int[]? StageDepths { get; set; }

    /// <summary>
    /// Gets or sets the four backbone attention-head counts. A null value uses [6, 12, 24, 48].
    /// </summary>
    public int[]? AttentionHeads { get; set; }

    /// <summary>Gets or sets the decoder width. A null value uses the paper default of 256.</summary>
    public int? DecoderDimension { get; set; }

    /// <summary>Gets or sets the Swin attention window size. The paper default is 12 (Swin-L, 384 pretraining). DiNAT-L
    /// always uses its paper 11x11 neighborhood.</summary>
    public int WindowSize { get; set; } = 12;

    /// <summary>Gets or sets the Swin patch size. The paper default is 4. DiNAT-L always uses NAT's stride-4
    /// convolutional tokenizer.</summary>
    public int PatchSize { get; set; } = 4;

    /// <summary>Gets or sets the Swin MLP expansion ratio. The paper default is 4. DiNAT-L always uses its paper ratio
    /// of 2.</summary>
    public int MlpRatio { get; set; } = 4;

    /// <summary>Gets or sets the AdamW learning rate. The paper default is 1e-4 for OneFormer.</summary>
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>Gets or sets the decoupled AdamW weight decay. The paper default is 0.05.</summary>
    public double WeightDecay { get; set; } = 0.05;

    /// <summary>Gets or sets the global gradient-norm clipping threshold. Set to 0 to disable clipping.</summary>
    public double MaxGradientNorm { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets the backbone size variant. Default: <see cref="OneFormerModelSize.SwinLarge"/>.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Which size of backbone to use. A larger one is more
    /// accurate and slower.</para>
    /// </remarks>
    public OneFormerModelSize ModelSize { get; set; }

    /// <summary>
    /// Throws if a value this model requires has been left unset or is not positive.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is zero or negative.
    /// </exception>
    public void Validate() => ValidateCore();
}

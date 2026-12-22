using System.Globalization;

namespace AiDotNet.Models.Options;

/// <summary>
/// The hyperparameters every segmentation model in the library has: how many classes it predicts,
/// and how much dropout its encoder uses.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A segmentation model labels every pixel (or point, or voxel) of its input.
/// Two settings apply to all of them regardless of the architecture: how many different labels it
/// can choose between, and how much of the network is randomly switched off during training to stop
/// it memorising the training images. Everything else — patch sizes, embedding widths, decoder
/// shapes — differs per model and lives on that model's own options class.
/// </para>
/// <para>
/// Both values were previously constructor parameters on all 62 segmentation models, which is the
/// defect <see href="https://github.com/ooples/AiDotNet/issues/2090">issue #2090</see> describes:
/// the options object existed and was stored, but the values that actually shape the model arrived
/// past it and could not be set through it. They are declared here rather than repeated on each
/// leaf because every one of the 62 has both, and every one of them called them by these names.
/// </para>
/// <para>
/// A model's <i>size variant</i> is deliberately NOT here. Each model names its own variants with
/// its own enum (<c>SegFormerModelSize</c>, <c>SAMModelSize</c>, and so on), so there is no common
/// type to declare; the variant stays a property on the leaf options class.
/// </para>
/// </remarks>
public abstract class SegmentationModelOptions : ModelHyperparameterOptions, AiDotNet.Models.IConfigurationCopyCompletion
{
    /// <summary>
    /// Gets or sets the number of classes the model predicts per pixel.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The number of different labels the model can assign. A model trained
    /// on ADE20K predicts 150, one trained on Cityscapes 19, and a model that only separates a
    /// single object from its background predicts 1.
    /// </para>
    /// <para>
    /// Each model's parameterless constructor sets this to the class count of the dataset its paper
    /// reports results on, so the default reproduces the published configuration.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Medical SAM 2 segments one prompted structure at a time (Zhu et al. 2024); its constructor requires NumClasses=1.", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Medical.MedicalSAM2<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("SAM 2.1 segments one prompted object at a time (Ravi et al. 2024, section 4); its constructor requires NumClasses=1.", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Foundation.SAM21<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("EfficientTAM segments one prompted object per mask (Xiong et al. 2024, following SAM 2); its constructor requires NumClasses=1.", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Video.EfficientTAM<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("SAM predicts class-agnostic masks for a prompt (Kirillov et al. 2023, section 3); its constructor requires NumClasses=1.", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Foundation.SAM<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("MobileSAM distils SAM's image encoder and keeps its prompt-conditioned, class-agnostic mask decoder; its options require NumClasses=1.", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Efficient.MobileSAM<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("EdgeSAM distils SAM's image encoder and keeps its prompt-conditioned, class-agnostic mask decoder; its options require NumClasses=1.", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Efficient.EdgeSAM<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("SlimSAM prunes SAM's image encoder and keeps its prompt-conditioned, class-agnostic mask decoder; its options require NumClasses=1.", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Efficient.SlimSAM<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("MedSAM predicts the one mask inside its box prompt (Ma et al. 2024); its options require NumClasses=1.", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Medical.MedSAM<>))]
    public int NumClasses { get; set; }

    /// <summary>
    /// Gets or sets the dropout rate applied inside the encoder during training. Zero disables
    /// dropout.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> During training the model randomly ignores this fraction of its own
    /// internal signals, which stops it leaning too hard on any one of them. It has no effect at
    /// prediction time. Zero is a normal, meaningful setting — many of these models publish no
    /// dropout at all — so it is accepted rather than rejected as "unset".
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Medical SAM 2 regularizes with Hiera's stochastic depth (MedicalSAM2Options.DropPath); its constructor requires DropRate=0.", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Medical.MedicalSAM2<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("SAM 2.1 regularizes with Hiera's stochastic depth (SAM21Options.DropPath, Ravi et al. 2024 Table 12); its constructor requires DropRate=0.", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Foundation.SAM21<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("EfficientTAM regularizes with stochastic depth (EfficientTAMOptions.DropPath); its constructor requires DropRate=0.", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Video.EfficientTAM<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("MobileSAM's TinyViT encoder applies no dropout; its options require DropRate=0.", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Efficient.MobileSAM<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("EdgeSAM's encoder applies no dropout; its options require DropRate=0.", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Efficient.EdgeSAM<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("SlimSAM's ViT encoder has no dropout; its options require DropRate=0.", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Efficient.SlimSAM<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("MedSAM's SAM ViT encoder has no dropout; its options require DropRate=0.", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Medical.MedSAM<>))]
    public double DropRate { get; set; }

    /// <summary>
    /// Gets or sets the class label whose pixels training leaves out of the loss, or null (the default) to score every
    /// pixel and reject any label that names no class.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Some datasets mark pixels nobody could label (object borders in Pascal VOC, "void" in
    /// Cityscapes) with a special value such as 255. Set this to that value and training simply skips those pixels
    /// instead of rejecting the mask.
    /// </para>
    /// <para>
    /// It follows PyTorch's <c>CrossEntropyLoss(ignore_index=...)</c>: the cross-entropy is averaged over the scored
    /// pixels only. Dice terms follow MONAI's masked Dice: the predicted probabilities and the one-hot target are both
    /// zeroed at ignored pixels before the sums. Any value is accepted, including one inside <c>[0, NumClasses)</c>
    /// (which then never counts as a target). The default null keeps the published training recipes, which have no
    /// ignore label.
    /// </para>
    /// <para>
    /// Only models trained on class labels read it: TransUNet, Swin UNETR, nnU-Net and ViM-UNet, with at least two
    /// classes. Their default losses leave the label out themselves; a loss passed to the constructor is wrapped so it
    /// receives the prediction and the one-hot target zeroed at the ignored pixels (MONAI's <c>MaskedLoss</c>). Every
    /// other segmentation model rejects a non-null value in <c>Validate()</c>, since its targets are not class labels.
    /// </para>
    /// <para>
    /// The open-vocabulary models CAT-Seg, SED and SAN also read it, but follow their official training code rather than
    /// the averaging above: CAT-Seg and SED give an ignored pixel an all-zero one-hot target in their per-class binary
    /// cross-entropy, still averaged over every pixel, and SAN (like Mask2Former's semantic dataset mapper) drops the
    /// ignored label from the ground-truth segments, so its pixels belong to no segment mask.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("The ignored label only changes training on targets that contain it, which the generated class-label fixtures do not; models whose losses do not read class labels reject a non-null value. The label-loss reference tests cover it.")]
    public int? IgnoreIndex { get; set; }

    /// <summary>
    /// Whether the model these options configure trains with a class-label loss that honours <see cref="IgnoreIndex"/>.
    /// </summary>
    private protected virtual bool SupportsIgnoreIndex => false;

    /// <summary>
    /// Throws when the values shared by every segmentation model cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="NumClasses"/> is not positive, when <see cref="DropRate"/> is not
    /// a fraction in [0, 1), or when <see cref="IgnoreIndex"/> is set for a model that has no class-label loss (or
    /// fewer than two classes).
    /// </exception>
    /// <remarks>
    /// <para>
    /// Each leaf exposes its own <c>Validate()</c> that calls this, rather than this being called
    /// automatically: a leaf with extra requirements adds them alongside, and the coverage guard in
    /// <c>OptionsDefaultsValidateTests</c> can see that each class opted in.
    /// </para>
    /// <para>
    /// <see cref="DropRate"/> is range-checked rather than required, because zero is meaningful and
    /// <c>Require</c> rejects zero. One is excluded at the top: dropping every signal leaves the
    /// encoder with nothing to pass on.
    /// </para>
    /// </remarks>
    protected void ValidateSegmentationCore()
    {
        Require(NumClasses, nameof(NumClasses));

        if (double.IsNaN(DropRate) || DropRate < 0.0 || DropRate >= 1.0)
        {
            throw new ArgumentException(
                $"{GetType().Name}.{nameof(DropRate)} is "
                    + $"{DropRate.ToString(CultureInfo.InvariantCulture)}, but it must be at least 0 "
                    + "and less than 1. Zero disables dropout.",
                OptionsParameterName);
        }

        ValidateIgnoreIndex();
    }

    /// <summary>
    /// Throws when <see cref="IgnoreIndex"/> is set but the model has no class-label loss to honour it (or fewer than
    /// two classes). Part of <see cref="ValidateSegmentationCore"/>; options whose <c>Validate()</c> checks the shared
    /// values itself call it directly.
    /// </summary>
    private protected void ValidateIgnoreIndex()
    {
        if (IgnoreIndex is int ignored && (!SupportsIgnoreIndex || NumClasses < 2))
        {
            throw new ArgumentException(
                $"{GetType().Name}.{nameof(IgnoreIndex)} is {ignored.ToString(CultureInfo.InvariantCulture)}, but "
                    + (SupportsIgnoreIndex
                        ? "an ignored label needs class-label targets, which need at least two classes."
                        : "this model's loss does not read class labels, so it cannot leave any out.")
                    + " Leave it null.",
                OptionsParameterName);
        }
    }

    /// <summary>
    /// Carries every derived type's non-public settings (test-scale widths, architecture overrides, internal loss
    /// weights), which the generated property-based options copy does not see.
    /// </summary>
    void AiDotNet.Models.IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
        => CopyNonPublicConfiguration(source, this);

    /// <summary>
    /// Copies the settings the generated clone plan does not see. The plan carries every PUBLIC settable property; an
    /// options type's internal settings (test-scale widths, architecture overrides, internal loss weights) were each copied
    /// by a hand-written completion, and one that was missed or incomplete made a clone rebuild a different network.
    /// The segmentation options bases call this from their completion so every derived type is covered.
    /// </summary>
    /// <remarks>
    /// Copies every instance property of <paramref name="source"/>'s runtime type that has both accessors but not both
    /// public onto <paramref name="target"/> (arrays are copied, not shared). Properties marked
    /// <c>[NotConfiguration]</c> or <c>[ExternalResource]</c> are left alone, as the clone plan leaves them.
    /// </remarks>
    internal static void CopyNonPublicConfiguration(object source, object target)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (source.GetType() != target.GetType())
            throw new ArgumentException($"A configuration copy needs the same type; got {source.GetType().Name} and {target.GetType().Name}.", nameof(target));

        for (var type = target.GetType(); type is not null && type != typeof(object); type = type.BaseType)
        {
            foreach (var property in type.GetProperties(System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public
                | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.DeclaredOnly))
            {
                if (property.GetIndexParameters().Length != 0) continue;
                var getter = property.GetGetMethod(true);
                var setter = property.GetSetMethod(true);
                if (getter is null || setter is null || (getter.IsPublic && setter.IsPublic)) continue;
                if (property.GetCustomAttributes(true).Any(a => a.GetType().Name is "NotConfigurationAttribute" or "ExternalResourceAttribute"))
                    continue;
                var value = property.GetValue(source);
                property.SetValue(target, value is Array array ? array.Clone() : value);
            }
        }
    }
}

namespace AiDotNet.Models.Options;

/// <summary>
/// Base class for the per-model-family hyperparameter options: the sizes and shapes that
/// come from the paper a model was published in.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Every model in this library ships with the settings from the
/// research paper that introduced it, so you can use a model without configuring anything.
/// This class holds the settings that apply to nearly every model, and the family classes
/// that derive from it add the ones specific to a kind of model.
/// </para>
/// <para>
/// <b>Pattern.</b> Properties here are non-nullable, and each concrete options class assigns
/// its published defaults in its parameterless constructor. This differs deliberately from
/// the nullable + <c>GetEffectiveX()</c> pattern used for infrastructure configuration
/// (telemetry, profiling, AutoML): <c>null</c> there means "decide at runtime from the data
/// or the hardware", which is meaningful for a batch size and meaningless for a layer count.
/// </para>
/// <para>
/// <b>Every property here must be read by the model that owns it.</b> A property nobody
/// reads is worse than no property, because it advertises configurability that does not
/// exist. The options-surface ratchet test enforces this.
/// </para>
/// </remarks>
public abstract class ModelHyperparameterOptions : NeuralNetworkOptions
{
    /// <summary>Initializes the shared hyperparameters with their defaults.</summary>
    protected ModelHyperparameterOptions()
    {
    }

    /// <summary>Copies the shared hyperparameters and inherited model settings.</summary>
    /// <param name="other">The source options.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    protected ModelHyperparameterOptions(ModelHyperparameterOptions other) : base(other)
    {
        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
    }

    /// <summary>
    /// Gets or sets the maximum global gradient norm, above which gradients are rescaled
    /// during training. Zero or negative disables clipping.
    /// </summary>
    /// <value>Defaults to 1.0, a library safeguard rather than a model-specific paper value.
    /// Zero or a negative value disables clipping.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> During training the model adjusts itself based on how wrong
    /// it was. Occasionally that correction is enormous and destabilises everything learned so
    /// far. Gradient clipping caps the size of a single correction. 1.0 is the usual choice.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1.0, Source = "Library safeguard: global L2 gradient norm clipping at 1.0 (Pascanu et al. 2013, Sec. 4.2)")]
    [AiDotNet.Attributes.OptionBehaviourExempt("Medical SAM 2 clips at MedicalSAM2Options.MaxGradientNorm, the SAM 2 recipe's 0.1 (Ravi et al. 2024 Table 12).", ModelType = typeof(AiDotNet.ComputerVision.Segmentation.Medical.MedicalSAM2<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("A detection backbone refuses standalone training: it trains inside its parent detector (Faster R-CNN, SSD), whose optimizer clips the joint step, so the backbone's own threshold has no step to clip.", ModelType = typeof(AiDotNet.ComputerVision.Detection.Backbones.VGG16Backbone<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("A detection backbone refuses standalone training: it trains inside its parent detector (YOLO), whose optimizer clips the joint step, so the backbone's own threshold has no step to clip.", ModelType = typeof(AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO.YoloStagedBackboneBase<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("A detection backbone refuses standalone training: it trains inside its parent detector (YOLO), whose optimizer clips the joint step, so the backbone's own threshold has no step to clip.", ModelType = typeof(AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO.YOLOv9Backbone<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("A detection backbone refuses standalone training: it trains inside its parent detector (YOLO), whose optimizer clips the joint step, so the backbone's own threshold has no step to clip.", ModelType = typeof(AiDotNet.ComputerVision.Detection.Backbones.CSPDarknet<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("A detection backbone refuses standalone training: it trains inside its parent detector (a Swin detector such as DINO), whose optimizer clips the joint step, so the backbone's own threshold has no step to clip.", ModelType = typeof(AiDotNet.ComputerVision.Detection.Backbones.SwinTransformer<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("A detection backbone refuses standalone training: it trains inside its parent detector (CRAFT), whose optimizer clips the joint step, so the backbone's own threshold has no step to clip.", ModelType = typeof(AiDotNet.ComputerVision.Detection.Backbones.VGG16BNBackbone<>))]
    public double MaxGradNorm
    {
        get => _maxGradNorm;
        set
        {
            _maxGradNorm = value;
            MaxGradNormWasSet = true;
        }
    }

    private double _maxGradNorm = 1.0;

    /// <summary>
    /// The constructor parameter name reported when validation fails.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Every model takes its configuration as a parameter called <c>options</c>, so an invalid
    /// value always reached the model that way. Naming it keeps the exception actionable and
    /// keeps the contract these constructors already had before their scalar parameters moved
    /// here.
    /// </para>
    /// </remarks>
    protected const string OptionsParameterName = "options";

    /// <summary>
    /// Throws when a required dimension has been left unset.
    /// </summary>
    /// <param name="value">The value to check.</param>
    /// <param name="propertyName">The name of the property being checked.</param>
    /// <exception cref="ArgumentException">
    /// Thrown when <paramref name="value"/> is zero or negative. Reported against the
    /// <c>options</c> parameter, because that is how an invalid value reaches a model.
    /// </exception>
    /// <remarks>
    /// <para>
    /// Fails loudly rather than letting a zero-width dimension through. A zero produces layers
    /// that appear to build and then misbehave a long way from the cause, which is far more
    /// expensive to diagnose than an exception naming the property.
    /// </para>
    /// </remarks>
    protected void Require(int value, string propertyName)
    {
        if (value <= 0)
        {
            throw new ArgumentException(
                $"{GetType().Name}.{propertyName} is {value}, but it must be greater than zero. "
                    + $"Set it explicitly, or ensure {GetType().Name}'s parameterless constructor "
                    + "assigns its model's published default.",
                OptionsParameterName);
        }
    }

    /// <summary>
    /// Throws when a required rate or ratio has been left unset.
    /// </summary>
    /// <param name="value">The value to check.</param>
    /// <param name="propertyName">The name of the property being checked.</param>
    /// <exception cref="ArgumentException">
    /// Thrown when <paramref name="value"/> is not a finite number greater than zero.
    /// </exception>
    protected void Require(double value, string propertyName)
    {
        if (double.IsNaN(value) || double.IsInfinity(value) || value <= 0.0)
        {
            throw new ArgumentException(
                $"{GetType().Name}.{propertyName} is {value.ToString(System.Globalization.CultureInfo.InvariantCulture)}, "
                    + "but it must be a finite number greater than zero. Set it explicitly, or ensure "
                    + $"{GetType().Name}'s parameterless constructor assigns its model's published default.",
                OptionsParameterName);
        }
    }

    /// <summary>Requires a finite, non-negative setting, allowing zero to disable a penalty.</summary>
    /// <param name="value">The value to check.</param>
    /// <param name="propertyName">The name of the property being checked.</param>
    /// <exception cref="ArgumentException">Thrown when the value is non-finite or negative.</exception>
    protected void RequireNonNegative(double value, string propertyName)
    {
        if (double.IsNaN(value) || double.IsInfinity(value) || value < 0.0)
        {
            throw new ArgumentException(
                $"{GetType().Name}.{propertyName} must be a finite number greater than or equal to zero.",
                OptionsParameterName);
        }
    }

    /// <summary>Requires a finite decay coefficient in the half-open interval [0, 1).</summary>
    /// <param name="value">The value to check.</param>
    /// <param name="propertyName">The name of the property being checked.</param>
    /// <exception cref="ArgumentException">Thrown when the value is non-finite or outside [0, 1).</exception>
    /// <remarks>Adam bias correction divides by one minus a power of this coefficient;
    /// a coefficient of exactly one is therefore invalid, while zero is supported.</remarks>
    protected void RequireDecayCoefficient(double value, string propertyName)
    {
        if (double.IsNaN(value) || double.IsInfinity(value) || value < 0.0 || value >= 1.0)
        {
            throw new ArgumentException(
                $"{GetType().Name}.{propertyName} must be a finite number greater than or equal to zero and less than one.",
                OptionsParameterName);
        }
    }
}

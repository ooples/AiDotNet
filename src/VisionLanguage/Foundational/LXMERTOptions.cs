using AiDotNet.VisionLanguage.Encoders;

namespace AiDotNet.VisionLanguage.Foundational;

/// <summary>
/// Configuration options for LXMERT cross-modal encoder.
/// </summary>
/// <remarks>
/// <para>LXMERT (Tan and Bansal, EMNLP 2019) has three encoder types: object relationship encoder,
/// language encoder, and cross-modality encoder with cross-attention layers.</para>
/// </remarks>
public class LXMERTOptions : FoundationalVLMOptions
{
    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public LXMERTOptions(LXMERTOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        ImageSize = other.ImageSize;
        VisionDim = other.VisionDim;
        TextDim = other.TextDim;
        FusionDim = other.FusionDim;
        NumVisionLayers = other.NumVisionLayers;
        NumTextLayers = other.NumTextLayers;
        NumFusionLayers = other.NumFusionLayers;
        NumHeads = other.NumHeads;
        MaxSequenceLength = other.MaxSequenceLength;
        VocabSize = other.VocabSize;
        DropoutRate = other.DropoutRate;
        FusionType = other.FusionType;
        VisualFeatureType = other.VisualFeatureType;
        ImageMean = other.ImageMean;
        ImageStd = other.ImageStd;
        ModelPath = other.ModelPath;
        OnnxOptions = other.OnnxOptions;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        MaxVisualObjects = other.MaxVisualObjects;
    }

    private bool _readingOptions;
    private int? _savedRelationshipLayers;
    private int? _savedCrossModalityLayers;

    /// <summary>Depth of the visual relationship encoder, also set by <see cref="FoundationalVLMOptions.NumVisionLayers"/>.</summary>
    /// <remarks>Both names refer to the same stack. In code the most recent assignment wins.</remarks>
    public int NumRelationshipLayers
    {
        get => NumVisionLayers;
        set
        {
            NumVisionLayers = value;
            if (_readingOptions) _savedRelationshipLayers = value;
        }
    }

    /// <summary>Depth of the cross-modality encoder, also set by <see cref="FoundationalVLMOptions.NumFusionLayers"/>.</summary>
    /// <remarks>Both names refer to the same stack. In code the most recent assignment wins.</remarks>
    public int NumCrossModalityLayers
    {
        get => NumFusionLayers;
        set
        {
            NumFusionLayers = value;
            if (_readingOptions) _savedCrossModalityLayers = value;
        }
    }

    // Older files contain four independent fields, including the inherited vision
    // default of 12. Only the two LXMERT-specific names sized the saved weights.
    // Honor those values regardless of JSON field order, including explicit zeros.
    [System.Runtime.Serialization.OnDeserializing]
    private void BeginRead(System.Runtime.Serialization.StreamingContext context)
    {
        _readingOptions = true;
        _savedRelationshipLayers = _savedCrossModalityLayers = null;
    }

    [System.Runtime.Serialization.OnDeserialized]
    private void FinishRead(System.Runtime.Serialization.StreamingContext context)
    {
        _readingOptions = false;
        if (_savedRelationshipLayers.HasValue) NumVisionLayers = _savedRelationshipLayers.Value;
        if (_savedCrossModalityLayers.HasValue) NumFusionLayers = _savedCrossModalityLayers.Value;
        _savedRelationshipLayers = _savedCrossModalityLayers = null;
    }

    /// <summary>Gets or sets the maximum number of visual objects.</summary>
    public int MaxVisualObjects { get; set; } = 36;

    /// <summary>Initializes a new instance with default values.</summary>
    public LXMERTOptions()
    {
        FusionType = FusionType.CrossModal;
        VisualFeatureType = VisualFeatureType.RegionFeatures;
        VisionDim = 2048;
        TextDim = 768;
        FusionDim = 768;
        NumVisionLayers = 5;
        NumTextLayers = 9;
        NumFusionLayers = 5;
    }
}

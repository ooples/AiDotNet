namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// A model that runs SAM's network (SAM, MobileSAM, EdgeSAM, SlimSAM, EfficientSAM, MedSAM): distillation between two
/// of them reaches their prompt encoders and mask decoders through it.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal interface ISamFamilyModel<T>
{
    /// <summary>The model's SAM network.</summary>
    SamNetwork<T> SamNetwork { get; }

    /// <summary>The model's predictor, which brings images and prompts to its encoder frame.</summary>
    SamPredictor<T> SamPredictor { get; }
}

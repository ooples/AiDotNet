namespace AiDotNet.Enums;

/// <summary>
/// What the layers supplied through a model's architecture (<c>NeuralNetworkArchitecture.Layers</c>) stand for in a model
/// that has a backbone and a task-specific part on top of it.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> A segmentation model first turns the image into feature maps (the backbone) and then turns
/// those into masks and classes (the decoder). When you bring your own layers, this says whether they replace only the first
/// step, or the whole model.</para>
/// </remarks>
public enum CustomLayerRole
{
    /// <summary>
    /// The layers replace the backbone: the model builds its own decoder and training objective on the feature maps they
    /// produce.
    /// </summary>
    Backbone = 0,

    /// <summary>
    /// The layers are the whole network: their output is the model's class scores, one channel per class, and none of the
    /// model's own parts are built.
    /// </summary>
    WholeNetwork = 1,
}

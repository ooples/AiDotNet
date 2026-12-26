namespace AiDotNet.Enums;

/// <summary>Which layers of a neural network a training changes.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> A network that was already trained on many pictures has learned to see edges, textures and
/// shapes. For a small data set of your own it is often enough, and much safer, to train only its last layer: the one that
/// turns what the network sees into your groups.</para>
/// </remarks>
public enum TrainedLayerScope
{
    /// <summary>Every layer is trained.</summary>
    AllLayers = 0,

    /// <summary>
    /// Only the last layer with weights is trained. The layers before it keep their weights and run as in prediction, so
    /// their batch-normalization statistics stay as they are and their dropout is off.
    /// </summary>
    LastLayer = 1,
}

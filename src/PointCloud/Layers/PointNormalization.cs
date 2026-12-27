using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.PointCloud.Layers;

/// <summary>The batch normalization between a layer of a point network and its activation.</summary>
internal static class PointNormalization
{
    /// <summary>
    /// Normalizes each channel over every point of every cloud. The channels are declared to be last: as many points as
    /// channels would otherwise be ambiguous.
    /// </summary>
    internal static BatchNormalizationLayer<T> Create<T>(int channels) =>
        new(channels) { Layout = BatchNormDataLayout.ChannelsLast };
}

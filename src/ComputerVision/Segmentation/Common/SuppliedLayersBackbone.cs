using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// The leading layers of a model, supplied by its user, as a backbone at strides 4, 8, 16 and 32.
/// </summary>
/// <remarks>
/// The layers run in order and are tapped at every resolution they pass through
/// (<see cref="FeaturePyramidOps.RunAndTapStages"/>). Each stride reads the coarsest map that is at least as fine as the
/// stride, or the finest map when none is, resized (nearest) to the stride: so a chain that produces one map only, at any
/// resolution, serves all four. Which map serves a stride is fixed at the size the model is built for, since the map's
/// width sizes the decoder.
/// </remarks>
internal sealed class SuppliedLayersBackbone<T> : IMultiScaleBackbone<T>
{
    private static readonly int[] Strides = { 4, 8, 16, 32 };

    // The model's own list rather than the supplied one: restoring a model may put rebuilt layers in it.
    private readonly IReadOnlyList<ILayer<T>> _layers;
    private readonly int _count;
    private readonly int _maps;
    private readonly int[] _mapOfStride;

    /// <param name="layers">The model's layer list, which starts with the supplied layers.</param>
    /// <param name="count">The number of supplied layers.</param>
    /// <param name="probe">An image batch of the size the model is built for; the layers run on it once.</param>
    /// <exception cref="ArgumentException">The layers' output cannot feed a decoder.</exception>
    public SuppliedLayersBackbone(IReadOnlyList<ILayer<T>> layers, int count, Tensor<T> probe)
    {
        _layers = layers ?? throw new ArgumentNullException(nameof(layers));
        if (probe is null) throw new ArgumentNullException(nameof(probe));
        if (count < 1 || count > layers.Count) throw new ArgumentOutOfRangeException(nameof(count));
        _count = count;
        int height = probe.Shape[2], width = probe.Shape[3];
        var (output, maps) = Run(probe);
        string shape = string.Join(", ", output.Shape.ToArray());
        if (output.Rank != 4 || output.Shape[0] != probe.Shape[0])
            throw new ArgumentException(
                $"The architecture's layers are the backbone, so they must output feature maps [B, C, H, W]; for a {height}x{width} image they output [{shape}].",
                nameof(layers));
        if (output.Shape[2] * output.Shape[3] == 1 && Math.Max(height, width) > Strides[Strides.Length - 1])
            throw new ArgumentException(
                $"The architecture's layers are the backbone, but for a {height}x{width} image they output [{shape}]: one value per channel has no positions left to segment. Remove the global pooling.",
                nameof(layers));

        _maps = maps.Count;
        _mapOfStride = new int[Strides.Length];
        var channels = new int[Strides.Length];
        for (int s = 0; s < Strides.Length; s++)
        {
            int rows = Side(height, Strides[s]), columns = Side(width, Strides[s]);
            int best = -1, finest = 0;
            for (int m = 0; m < maps.Count; m++)
            {
                long area = Area(maps[m]);
                if (area >= Area(maps[finest])) finest = m; // of equally fine maps the later one, which has seen more layers
                if (maps[m].Shape[2] < rows || maps[m].Shape[3] < columns) continue;
                if (best < 0 || area <= Area(maps[best])) best = m;
            }

            _mapOfStride[s] = best < 0 ? finest : best;
            channels[s] = maps[_mapOfStride[s]].Shape[1];
        }

        Channels = channels;
    }

    public IReadOnlyList<int> Channels { get; }

    /// <summary>The supplied layers as the model holds them now.</summary>
    public IReadOnlyList<ILayer<T>> Layers => _layers.Take(_count).ToList();

    public List<Tensor<T>> Forward(Tensor<T> image)
    {
        int height = image.Shape[2], width = image.Shape[3];
        var (_, maps) = Run(image);
        if (maps.Count != _maps)
            throw new ArgumentException(
                $"The supplied backbone passes through {maps.Count} resolutions for a {height}x{width} image but {_maps} at the size the model was built for.",
                nameof(image));
        var features = new List<Tensor<T>>(Strides.Length);
        for (int s = 0; s < Strides.Length; s++)
        {
            var map = maps[_mapOfStride[s]];
            int rows = Side(height, Strides[s]), columns = Side(width, Strides[s]);
            features.Add(map.Shape[2] == rows && map.Shape[3] == columns
                ? map
                : AiDotNetEngine.Current.Interpolate(map, new[] { rows, columns }, InterpolateMode.Nearest, false));
        }

        return features;
    }

    /// <summary>
    /// Runs the layers. A forward under <see cref="InferenceMode"/> may be a shape probe on a blank image of a model in
    /// training mode, which normalization statistics must not take in: such a forward uses evaluation mode.
    /// </summary>
    private (Tensor<T> Output, List<Tensor<T>> Maps) Run(Tensor<T> image)
    {
        var modes = InferenceMode.IsActive ? Modes() : new List<(LayerBase<T> Layer, bool Training)>();
        foreach (var (layer, training) in modes)
            if (training) layer.SetTrainingMode(false);
        try
        {
            return FeaturePyramidOps.RunAndTapStages(_layers, 0, _count, image);
        }
        finally
        {
            // Parents first: a parent's call resets its children, whose own recorded modes are applied after it.
            foreach (var (layer, training) in modes) layer.SetTrainingMode(training);
        }
    }

    /// <summary>
    /// The training mode of every layer in the supplied tree (sub-layers included, since a child's mode may differ from
    /// its parent's), parents before their children; empty when no layer is in training mode.
    /// </summary>
    private List<(LayerBase<T> Layer, bool Training)> Modes()
    {
        var modes = new List<(LayerBase<T> Layer, bool Training)>();
        var seen = new HashSet<LayerBase<T>>();   // layers keep reference equality
        var stack = new Stack<ILayer<T>>();
        for (int i = _count - 1; i >= 0; i--) stack.Push(_layers[i]);
        bool anyTraining = false;
        while (stack.Count > 0)
        {
            if (stack.Pop() is not LayerBase<T> layer || !seen.Add(layer)) continue;
            modes.Add((layer, layer.InTrainingMode));
            anyTraining |= layer.InTrainingMode;
            var children = layer.GetSubLayers();
            for (int i = children.Count - 1; i >= 0; i--) stack.Push(children[i]);
        }

        if (!anyTraining) modes.Clear();
        return modes;
    }

    private static int Side(int size, int stride) => (size + stride - 1) / stride;

    private static long Area(Tensor<T> map) => (long)map.Shape[2] * map.Shape[3];
}

using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// The network of Spiking-FullSubNet (Hao et al. 2024, Sec. III): noisy complex spectrograms <c>[B, 2, F, T]</c> to clean ones.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Spiking neurons first read the low frequencies together. The spectrum is then cut into bands, with narrow groups of
/// frequencies where hearing is sharp and wide ones above. For every group more neurons write a filter over its last few frames. The
/// highest frequency passes through.</para>
/// <para><b>For Beginners:</b> The network treats deep tones one small group at a time and high ones in bulk, as our ears do, and
/// that saves work.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class SpikingFullSubNetNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _fullInputs;
    private readonly int _fullHidden;
    private readonly int _fullLayers;
    private readonly int _hidden;
    private readonly int _layers;
    private readonly int[] _edges;
    private readonly int[] _groups;
    private readonly int[] _neighbors;
    private readonly int[] _orders;
    private readonly double _power;
    private readonly bool _shared;
    private readonly double _threshold;

    // The full band's, then each band's.
    private readonly LayerNormalizationLayer<T>[] _norms;
    private readonly SpikingGatedLayer<T>[] _neurons;
    private readonly DenseLayer<T>[] _projections;
    // Which rows of the magnitudes, followed by the full band's output, each band reads.
    private readonly Tensor<int>[] _picks;
    [Scratch]
    private Tensor<T>? _operations;

    /// <summary>Initializes the network.</summary>
    /// <param name="fullInputs">Low frequencies that the full-band neurons read.</param>
    /// <param name="fullHidden">Neurons in each of their layers.</param>
    /// <param name="fullLayers">Their layers.</param>
    /// <param name="hidden">Neurons in each layer of a band.</param>
    /// <param name="layers">Layers of a band.</param>
    /// <param name="edges">Frequencies where the bands start, and where the last one ends.</param>
    /// <param name="groups">Frequencies that each band treats at once.</param>
    /// <param name="neighbors">Frequencies on each side of a group that its neurons see too.</param>
    /// <param name="orders">Frames in each band's filters.</param>
    /// <param name="power">Power of the magnitudes that the neurons read.</param>
    /// <param name="shared">Whether a neuron's gate has the weights of its input.</param>
    /// <param name="threshold">Potential at which a neuron fires.</param>
    public SpikingFullSubNetNetworkLayer([LayerState] int fullInputs, [LayerState] int fullHidden, [LayerState] int fullLayers, [LayerState] int hidden,
        [LayerState] int layers, [LayerState] int[] edges, [LayerState] int[] groups, [LayerState] int[] neighbors, [LayerState] int[] orders,
        [LayerState] double power, [LayerState] bool shared, [LayerState] double threshold)
        : base(new[] { 2, Last(edges) + 1, -1 }, new[] { 2, Last(edges) + 1, -1 })
    {
        if (groups is null) throw new ArgumentNullException(nameof(groups));
        if (neighbors is null) throw new ArgumentNullException(nameof(neighbors));
        if (orders is null) throw new ArgumentNullException(nameof(orders));
        int bands = edges.Length - 1, bins = edges[bands];
        if (groups.Length != bands || neighbors.Length != bands || orders.Length != bands)
            throw new ArgumentException($"{bands} bands need as many group sizes, neighbor counts and filter orders, not {groups.Length}, {neighbors.Length} and {orders.Length}.", nameof(groups));
        for (int b = 0; b < bands; b++)
        {
            if (groups[b] <= 0 || edges[b + 1] <= edges[b] || (edges[b + 1] - edges[b]) % groups[b] != 0)
                throw new ArgumentException($"Groups of {groups[b]} frequencies do not fill the band from {edges[b]} to {edges[b + 1]}.", nameof(groups));
            if (neighbors[b] < 0 || neighbors[b] >= bins) throw new ArgumentException($"A group has between 0 and {bins - 1} neighbors on a side.", nameof(neighbors));
            if (orders[b] <= 0) throw new ArgumentException("A filter needs at least one frame.", nameof(orders));
        }

        if (fullInputs <= 0 || bins % fullInputs != 0)
            throw new ArgumentOutOfRangeException(nameof(fullInputs), fullInputs, $"The full band's output repeats over all {bins} frequencies, so its size must divide them.");
        if (fullHidden <= 0) throw new ArgumentOutOfRangeException(nameof(fullHidden));
        if (fullLayers <= 0) throw new ArgumentOutOfRangeException(nameof(fullLayers));
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        if (layers <= 0) throw new ArgumentOutOfRangeException(nameof(layers));
        if (power <= 0) throw new ArgumentOutOfRangeException(nameof(power));
        _fullInputs = fullInputs;
        _fullHidden = fullHidden;
        _fullLayers = fullLayers;
        _hidden = hidden;
        _layers = layers;
        _edges = (int[])edges.Clone();
        _groups = (int[])groups.Clone();
        _neighbors = (int[])neighbors.Clone();
        _orders = (int[])orders.Clone();
        _power = power;
        _shared = shared;
        _threshold = threshold;

        int Seen(int band) => (2 * groups[band]) + (2 * neighbors[band]);
        var inputs = Enumerable.Range(0, bands).Select(Seen).Prepend(fullInputs).ToArray();
        var outputs = Enumerable.Range(0, bands).Select(b => 2 * groups[b] * orders[b]).Prepend(fullInputs).ToArray();
        _norms = inputs.Select(n => new LayerNormalizationLayer<T>(n, 1e-5)).ToArray();
        _neurons = inputs.SelectMany((n, model) => Enumerable.Range(0, model == 0 ? fullLayers : layers)
            .Select(i => new SpikingGatedLayer<T>(i > 0 ? (model == 0 ? fullHidden : hidden) : n, model == 0 ? fullHidden : hidden, shared, threshold))).ToArray();
        _projections = outputs.Select(n => new DenseLayer<T>(n, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always)).ToArray();

        _picks = new Tensor<int>[bands];
        for (int b = 0; b < bands; b++)
        {
            var picks = new List<int>();
            for (int start = edges[b]; start < edges[b + 1]; start += groups[b])
            {
                // The spectrum is mirrored at its ends.
                for (int k = start - neighbors[b]; k < start + groups[b] + neighbors[b]; k++) picks.Add(bins - 1 - Math.Abs(bins - 1 - Math.Abs(k)));
                for (int k = start; k < start + groups[b]; k++) picks.Add(bins + (k % fullInputs));
            }

            _picks[b] = new Tensor<int>(new[] { picks.Count }, new Vector<int>(picks.ToArray()));
        }
    }

    private static int Last(int[] edges)
    {
        if (edges is null) throw new ArgumentNullException(nameof(edges));
        if (edges.Length < 2 || edges[0] != 0) throw new ArgumentException("The bands start at frequency 0 and need an end.", nameof(edges));
        return edges[^1];
    }

    internal IReadOnlyList<LayerNormalizationLayer<T>> Norms => _norms;
    internal IReadOnlyList<SpikingGatedLayer<T>> Neurons => _neurons;
    internal IReadOnlyList<DenseLayer<T>> Projections => _projections;

    /// <summary>The operations that the spikes of the last training pass set off in a frame, once: each spike reaches the neurons of its own
    /// layer and all of the next.</summary>
    internal Tensor<T>? TakeOperations()
    {
        var operations = _operations;
        _operations = null;
        return operations;
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 4 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(2)),
            new(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
            new(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int bins = _edges[^1];
        if (input.Rank != 4 || input.Shape[1] != 2 || input.Shape[2] != bins + 1 || input.Shape[3] == 0)
            throw new ArgumentException($"Expected [batch, 2, {bins + 1}, time], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], frames = input.Shape[3];
        var turned = new[] { 0, 2, 1 };
        _operations = null;

        var low = Engine.TensorSlice(input, new[] { 0, 0, 0, 0 }, new[] { batch, 2, bins, frames });
        // The tiny offset only keeps the power's gradient finite for silence.
        var magnitude = Engine.TensorPower(Engine.TensorAddScalar(Engine.ReduceSum(Engine.TensorSquare(low), new[] { 1 }, keepDims: false),
            NumOps.FromDouble(1e-30)), NumOps.FromDouble(_power / 2));
        var full = Engine.TensorSlice(magnitude, new[] { 0, 0, 0 }, new[] { batch, _fullInputs, frames });
        full = Engine.TensorPermute(Sequence(0, Engine.TensorPermute(full, turned).Contiguous()), turned).Contiguous();
        var rows = Engine.TensorConcatenate(new[] { magnitude, full }, 1);

        var clean = new List<Tensor<T>>();
        for (int b = 0; b < _groups.Length; b++)
        {
            int width = _edges[b + 1] - _edges[b], count = width / _groups[b], order = _orders[b];
            var seen = Engine.Reshape(Engine.TensorIndexSelect(rows, _picks[b], 1), new[] { batch * count, _picks[b].Length / count, frames });
            var filter = Sequence(b + 1, Engine.TensorPermute(seen, turned).Contiguous());
            // [B, groups, T, 2, frequencies, taps] to [B, 2, frequencies of the band, T] per tap.
            filter = Engine.TensorPermute(Engine.Reshape(filter, new[] { batch, count, frames, 2, _groups[b], order }), new[] { 5, 0, 3, 1, 4, 2 }).Contiguous();
            filter = Engine.Reshape(filter, new[] { order, batch, 2, width, frames });
            var band = Engine.TensorSlice(low, new[] { 0, 0, _edges[b], 0 }, new[] { batch, 2, width, frames });
            clean.Add(Filtered(band, filter));
        }

        clean.Add(Engine.TensorSlice(input, new[] { 0, 0, bins, 0 }, new[] { batch, 2, 1, frames }));
        return Engine.TensorConcatenate(clean.ToArray(), 2);
    }

    /// <summary>Normalizes <c>[B, T, F]</c>, runs one model's neurons over it and projects their spikes.</summary>
    private Tensor<T> Sequence(int model, Tensor<T> x)
    {
        x = _norms[model].Forward(x);
        int first = model == 0 ? 0 : _fullLayers + ((model - 1) * _layers), count = model == 0 ? _fullLayers : _layers;
        for (int i = 0; i < count; i++)
        {
            x = _neurons[first + i].Forward(x);
            if (!IsTrainingMode) continue;
            int size = x.Shape[2], next = i + 1 < count ? size : model == 0 ? _fullInputs : 2 * _groups[model - 1] * _orders[model - 1];
            var share = Engine.ReduceMean(Engine.Reshape(x, new[] { x.Length }), new[] { 0 }, keepDims: false);
            var operations = Engine.TensorMultiplyScalar(share, NumOps.FromDouble((double)size * (next + size) * (_shared ? 1 : 2)));
            _operations = _operations is null ? operations : Engine.TensorAdd(_operations, operations);
        }

        return _projections[model].Forward(x);
    }

    /// <summary>The sum of a band's last frames, each times its own complex weight. The oldest comes first.</summary>
    private Tensor<T> Filtered(Tensor<T> band, Tensor<T> filter)
    {
        int order = filter.Shape[0], batch = band.Shape[0], width = band.Shape[2], frames = band.Shape[3];
        if (order > 1) band = Engine.TensorConstantPad(band, new[] { order - 1, 0 }, NumOps.Zero);
        var part = new[] { batch, 1, width, frames };
        Tensor<T>? real = null, imaginary = null;
        for (int tap = 0; tap < order; tap++)
        {
            Tensor<T> Heard(int c) => Engine.TensorSlice(band, new[] { 0, c, 0, tap }, part);
            Tensor<T> Weight(int c) => Engine.Reshape(Engine.TensorSlice(filter, new[] { tap, 0, c, 0, 0 }, new[] { 1, batch, 1, width, frames }), part);
            Tensor<T> xr = Heard(0), xi = Heard(1), wr = Weight(0), wi = Weight(1);
            var r = Engine.TensorSubtract(Engine.TensorMultiply(xr, wr), Engine.TensorMultiply(xi, wi));
            var i = Engine.TensorAdd(Engine.TensorMultiply(xr, wi), Engine.TensorMultiply(xi, wr));
            real = real is null ? r : Engine.TensorAdd(real, r);
            imaginary = imaginary is null ? i : Engine.TensorAdd(imaginary, i);
        }

        return Engine.TensorConcatenate(new[] { real!, imaginary! }, 1);
    }

    private IEnumerable<LayerBase<T>> Parts => _norms.Concat<LayerBase<T>>(_neurons).Concat(_projections);

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in Parts) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _operations = null;
        foreach (var layer in Parts) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        string List(int[] values) => string.Join(",", values.Select(v => v.ToString(culture)));
        var metadata = base.GetMetadata();
        metadata["FullInputs"] = _fullInputs.ToString(culture);
        metadata["FullHidden"] = _fullHidden.ToString(culture);
        metadata["FullLayers"] = _fullLayers.ToString(culture);
        metadata["Hidden"] = _hidden.ToString(culture);
        metadata["Layers"] = _layers.ToString(culture);
        metadata["Edges"] = List(_edges);
        metadata["Groups"] = List(_groups);
        metadata["Neighbors"] = List(_neighbors);
        metadata["Orders"] = List(_orders);
        metadata["Power"] = _power.ToString("R", culture);
        metadata["Shared"] = _shared.ToString(culture);
        metadata["Threshold"] = _threshold.ToString("R", culture);
        return metadata;
    }
}

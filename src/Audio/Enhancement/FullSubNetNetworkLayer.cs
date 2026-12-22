using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Audio.SourceSeparation;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// The network of FullSubNet+ (Chen et al. 2022, Sec. 2): the real and imaginary parts of a noisy spectrogram,
/// <c>[B, 2, F, T]</c>, to the compressed complex mask that cleans it.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Three extractors of the same form read all frequencies of the magnitude, the real part and the imaginary part. One LSTM
/// then goes over every frequency on its own. It sees the frequency with its neighbors and what the extractors found there.</para>
/// <para><b>For Beginners:</b> One half of the network listens to the whole sound, the other to one pitch at a time with a hint from
/// the first half.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class FullSubNetNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    // Keeps the scale of silence finite.
    private const double Floor = 1e-5;
    private const double Smallest = 1e-12;
    // The dilations of one stack of an extractor.
    private static readonly int[] Dilations = [1, 2, 5, 9];

    private readonly int _frequencies;
    private readonly int _bandHidden;
    private readonly int _stacks;
    private readonly int[] _attentionKernels;
    private readonly bool _complex;
    private readonly int _neighbors;
    private readonly int _hidden;
    private readonly int _lstmLayers;
    private readonly int _lookAhead;
    private readonly int _bandGroups;

    // Per extractor; none without attention.
    private readonly FullSubNetAttentionLayer<T>[] _attention;
    private readonly FullSubNetBlockLayer<T>[] _blocks;
    // Per extractor, then the mask's.
    private readonly DenseLayer<T>[] _projections;
    private readonly LSTMLayer<T>[] _lstm;

    /// <summary>Initializes the network.</summary>
    /// <param name="frequencies">Frequencies of the spectrograms.</param>
    /// <param name="bandHidden">Channels inside the extractors' blocks.</param>
    /// <param name="stacks">Stacks of four blocks in an extractor.</param>
    /// <param name="attentionKernels">Kernel sizes of the channel attention, or none to leave it out.</param>
    /// <param name="complex">Whether extractors read the real and imaginary parts too, not only the magnitude.</param>
    /// <param name="neighbors">Neighbors on each side that the LSTMs see of a frequency.</param>
    /// <param name="hidden">Units of the LSTMs.</param>
    /// <param name="lstmLayers">LSTMs after each other.</param>
    /// <param name="lookAhead">Later frames that a frame's mask may depend on.</param>
    /// <param name="bandGroups">Training on more recordings than this gives the LSTMs only every so many frequencies of each.</param>
    public FullSubNetNetworkLayer([LayerState] int frequencies, [LayerState] int bandHidden, [LayerState] int stacks, [LayerState] int[] attentionKernels,
        [LayerState] bool complex, [LayerState] int neighbors, [LayerState] int hidden, [LayerState] int lstmLayers, [LayerState] int lookAhead,
        [LayerState] int bandGroups)
        // Training on large batches returns fewer frequencies.
        : base(new[] { 2, frequencies, -1 }, new[] { 2, bandGroups > 1 ? -1 : frequencies, -1 })
    {
        if (frequencies < 2) throw new ArgumentOutOfRangeException(nameof(frequencies));
        if (bandHidden <= 0) throw new ArgumentOutOfRangeException(nameof(bandHidden));
        if (stacks <= 0) throw new ArgumentOutOfRangeException(nameof(stacks));
        if (attentionKernels is null) throw new ArgumentNullException(nameof(attentionKernels));
        if (neighbors < 0 || neighbors >= frequencies)
            throw new ArgumentOutOfRangeException(nameof(neighbors), neighbors, $"A frequency has between 0 and {frequencies - 1} neighbors on a side.");
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        if (lstmLayers <= 0) throw new ArgumentOutOfRangeException(nameof(lstmLayers));
        if (lookAhead < 0) throw new ArgumentOutOfRangeException(nameof(lookAhead));
        if (bandGroups <= 0 || bandGroups > frequencies) throw new ArgumentOutOfRangeException(nameof(bandGroups));
        _frequencies = frequencies;
        _bandHidden = bandHidden;
        _stacks = stacks;
        _attentionKernels = (int[])attentionKernels.Clone();
        _complex = complex;
        _neighbors = neighbors;
        _hidden = hidden;
        _lstmLayers = lstmLayers;
        _lookAhead = lookAhead;
        _bandGroups = bandGroups;

        DenseLayer<T> Linear(int outputs) => new(outputs, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always);
        int extractors = complex ? 3 : 1;
        _attention = Enumerable.Range(0, attentionKernels.Length == 0 ? 0 : extractors)
            .Select(_ => new FullSubNetAttentionLayer<T>(frequencies, attentionKernels)).ToArray();
        _blocks = Enumerable.Range(0, extractors * stacks * Dilations.Length)
            .Select(i => new FullSubNetBlockLayer<T>(frequencies, bandHidden, Dilations[i % Dilations.Length])).ToArray();
        _projections = Enumerable.Range(0, extractors).Select(_ => Linear(frequencies)).Append(Linear(2)).ToArray();
        _lstm = Enumerable.Range(0, lstmLayers).Select(_ => new LSTMLayer<T>(hidden, (IActivationFunction<T>?)null)).ToArray();
    }

    internal IReadOnlyList<FullSubNetAttentionLayer<T>> Attention => _attention;
    internal IReadOnlyList<FullSubNetBlockLayer<T>> Blocks => _blocks;
    internal IReadOnlyList<DenseLayer<T>> Projections => _projections;
    internal IReadOnlyList<LSTMLayer<T>> Lstm => _lstm;
    internal DenseLayer<T> Output => _projections[^1];

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        // In training, a batch larger than the groups keeps only some of the frequencies.
        => inputRank != 4 || (IsTrainingMode && _bandGroups > 1) ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(2)),
            new(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
            new(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
        ];

    /// <summary>
    /// The frequencies that training compares, <c>[B, C, F / groups, T]</c> of <c>[B, C, F, T]</c>: recording b keeps every
    /// <paramref name="groups"/>-th one from b modulo <paramref name="groups"/> on.
    /// </summary>
    internal static Tensor<T> Bands(Tensor<T> x, int groups)
    {
        int batch = x.Shape[0], channels = x.Shape[1], frequencies = x.Shape[2], frames = x.Shape[3], kept = frequencies / groups;
        var turned = new[] { 0, 2, 1, 3 };
        var engine = AiDotNetEngine.Current;
        var rows = engine.Reshape(engine.TensorPermute(x, turned).Contiguous(), new[] { batch * frequencies, channels, frames });
        return engine.TensorPermute(engine.Reshape(engine.TensorIndexSelect(rows, BandRows(batch, frequencies, groups), 0),
            new[] { batch, kept, channels, frames }), turned).Contiguous();
    }

    private static Tensor<int> BandRows(int batch, int frequencies, int groups)
    {
        int kept = frequencies / groups;
        var picks = Enumerable.Range(0, batch * kept).Select(i => (i / kept * frequencies) + (i / kept % groups) + (i % kept * groups)).ToArray();
        return new Tensor<int>(new[] { picks.Length }, new Vector<int>(picks));
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != 2 || input.Shape[2] != _frequencies || input.Shape[3] == 0)
            throw new ArgumentException($"Expected [batch, 2, {_frequencies}, time], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], given = input.Shape[3], frames = given + _lookAhead;
        var turned = new[] { 0, 2, 1 };
        if (_lookAhead > 0) input = Engine.TensorConstantPad(input, new[] { 0, _lookAhead }, NumOps.Zero);
        var band = new[] { batch, _frequencies, frames };
        Tensor<T> Part(int part) => Engine.Reshape(Engine.TensorSlice(input, new[] { 0, part, 0, 0 }, new[] { batch, 1, _frequencies, frames }), band);

        Tensor<T> real = Part(0), imaginary = Part(1);
        // The tiny offset only keeps the root's gradient finite for silence.
        var magnitude = Engine.TensorSqrt(Engine.TensorAddScalar(
            Engine.TensorAdd(Engine.TensorSquare(real), Engine.TensorSquare(imaginary)), NumOps.FromDouble(1e-30)));

        // What the LSTMs see of a frequency: its neighbors in the weighted magnitude, then a value of every extractor.
        var seen = new List<Tensor<T>>();
        var parts = _complex ? new[] { magnitude, real, imaginary } : new[] { magnitude };
        int depth = _stacks * Dilations.Length;
        for (int e = 0; e < parts.Length; e++)
        {
            var x = Scaled(parts[e]);
            if (_attention.Length > 0) x = _attention[e].Forward(x);
            if (e == 0) seen.Add(Neighborhoods(x));
            for (int i = 0; i < depth; i++) x = _blocks[(e * depth) + i].Forward(x);
            x = Engine.ReLU(_projections[e].Forward(Engine.TensorPermute(Engine.ReLU(x), turned).Contiguous()));
            seen.Add(Engine.Reshape(Engine.TensorPermute(x, turned).Contiguous(), new[] { batch * _frequencies, 1, frames }));
        }

        int width = (2 * _neighbors) + 1 + parts.Length, bands = _frequencies;
        var sub = Scaled(Engine.Reshape(Engine.TensorConcatenate(seen.ToArray(), 1), new[] { batch, _frequencies * width, frames }));
        sub = Engine.Reshape(sub, new[] { batch * _frequencies, width, frames });
        if (IsTrainingMode && _bandGroups > 1 && batch > _bandGroups)
        {
            bands = _frequencies / _bandGroups;
            sub = Engine.TensorIndexSelect(sub, BandRows(batch, _frequencies, _bandGroups), 0);
        }

        sub = Engine.TensorPermute(sub, turned).Contiguous();
        foreach (var lstm in _lstm) sub = lstm.Forward(sub);
        // The mask of a frame comes out once the network has seen the frames ahead of it.
        sub = Engine.TensorSlice(Output.Forward(sub), new[] { 0, _lookAhead, 0 }, new[] { batch * bands, given, 2 });
        return Engine.TensorPermute(Engine.Reshape(sub, new[] { batch, bands, given, 2 }), new[] { 0, 3, 1, 2 }).Contiguous();
    }

    /// <summary>Every recording over its mean.</summary>
    private Tensor<T> Scaled(Tensor<T> x)
    {
        var mean = Engine.TensorAddScalar(Engine.ReduceMean(x, new[] { 1, 2 }, keepDims: true), NumOps.FromDouble(Floor));
        // Real and imaginary parts have either sign, so their mean can cancel the floor.
        var canceled = Engine.StopGradient(Engine.TensorLessThan(Engine.TensorAbs(mean), NumOps.FromDouble(Smallest)));
        mean = Engine.TensorAdd(mean, Engine.TensorMultiplyScalar(canceled, NumOps.FromDouble(2 * Smallest)));
        return Engine.TensorDivide(x, Engine.TensorBroadcastTo(mean, x.Shape.ToArray()));
    }

    /// <summary>A frequency with its neighbors, <c>[B x F, 2 N + 1, T]</c>. The spectrum is mirrored at its ends.</summary>
    private Tensor<T> Neighborhoods(Tensor<T> x)
    {
        int batch = x.Shape[0], frames = x.Shape[2], width = (2 * _neighbors) + 1, last = _frequencies - 1;
        var picks = Enumerable.Range(0, _frequencies * width).Select(i => last - Math.Abs(last - Math.Abs((i / width) + (i % width) - _neighbors))).ToArray();
        return Engine.Reshape(Engine.TensorIndexSelect(x, new Tensor<int>(new[] { picks.Length }, new Vector<int>(picks)), 1),
            new[] { batch * _frequencies, width, frames });
    }

    private IEnumerable<LayerBase<T>> Parts => _attention.Concat<LayerBase<T>>(_blocks).Concat(_projections).Concat(_lstm);

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in Parts) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in Parts) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Frequencies"] = _frequencies.ToString(culture);
        metadata["BandHidden"] = _bandHidden.ToString(culture);
        metadata["Stacks"] = _stacks.ToString(culture);
        metadata["AttentionKernels"] = string.Join(",", _attentionKernels.Select(k => k.ToString(culture)));
        metadata["Complex"] = _complex.ToString(culture);
        metadata["Neighbors"] = _neighbors.ToString(culture);
        metadata["Hidden"] = _hidden.ToString(culture);
        metadata["LstmLayers"] = _lstmLayers.ToString(culture);
        metadata["LookAhead"] = _lookAhead.ToString(culture);
        metadata["BandGroups"] = _bandGroups.ToString(culture);
        return metadata;
    }
}

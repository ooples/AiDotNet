using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// Basic Pitch's network (Bittner et al. 2022, Figure 1; Spotify's <c>basic_pitch/models.py</c>): a normalized
/// constant-Q transform <c>[batch, frames, bins]</c> to note, onset and contour posteriorgrams.
/// </summary>
/// <remarks>
/// <para>
/// The transform is batch-normalized and stacked with copies shifted by each harmonic (0.5, 1, 2, ...), so one small
/// kernel sees a note's harmonics together. A 3x39 and a 5x5 convolution give the contours, two more reduce the contours
/// to notes, and a 5x5 convolution of the stack joined with the notes gives the onsets. At the published sizes the
/// network has 16,782 weights.
/// </para>
/// <para>
/// The output is <c>[batch, frames, notes + notes + contour bins]</c>: the note, onset and contour probabilities, in
/// that order.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
internal sealed partial class BasicPitchNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _contourBins;
    private readonly int _notes;
    private readonly int _harmonics;
    private readonly int _binsPerOctave;
    private readonly int _filters;
    private readonly int _contourLayers;
    private readonly double _dropoutRate;

    private readonly BatchNormalizationLayer<T> _inputNorm;
    private readonly BasicPitchConvLayer<T>[] _contourConvs;
    private readonly BatchNormalizationLayer<T>[] _contourNorms;
    private readonly BasicPitchConvLayer<T> _contourOut;
    private readonly BasicPitchConvLayer<T> _noteConv;
    private readonly BasicPitchConvLayer<T> _noteOut;
    private readonly BasicPitchConvLayer<T> _onsetConv;
    private readonly BatchNormalizationLayer<T> _onsetNorm;
    private readonly BasicPitchConvLayer<T> _onsetOut;
    private readonly DropoutLayer<T>? _dropout;

    /// <param name="contourBins">Frequency bins of the contour output.</param>
    /// <param name="notes">Notes of the note and onset outputs.</param>
    /// <param name="harmonics">Channels of the harmonic stack: 0.5, 1, 2, ... times the pitch.</param>
    /// <param name="binsPerOctave">Bins per octave of the input.</param>
    /// <param name="filters">Filters of the note and onset convolutions; the contour convolution has a quarter.</param>
    /// <param name="contourLayers">3x39 convolutions before the contour output.</param>
    /// <param name="dropoutRate">Dropout before each output convolution.</param>
    public BasicPitchNetworkLayer(
        [LayerState] int contourBins,
        [LayerState] int notes,
        [LayerState] int harmonics,
        [LayerState] int binsPerOctave,
        [LayerState] int filters,
        [LayerState] int contourLayers = 1,
        [LayerState] double dropoutRate = 0.0)
        : base(new[] { -1, -1 }, new[] { -1, (2 * notes) + contourBins })
    {
        if (notes <= 0) throw new ArgumentOutOfRangeException(nameof(notes));
        if (contourBins <= 0 || contourBins % notes != 0)
            throw new ArgumentException($"The contour bins ({contourBins}) must be a whole number of bins for each of the {notes} notes.", nameof(contourBins));
        if (binsPerOctave != 12 * (contourBins / notes))
            throw new ArgumentException($"{contourBins} bins for {notes} notes are {contourBins / notes} per semitone, which needs {12 * (contourBins / notes)} bins per octave, not {binsPerOctave}.", nameof(binsPerOctave));
        if (harmonics <= 0) throw new ArgumentOutOfRangeException(nameof(harmonics));
        if (filters <= 0) throw new ArgumentOutOfRangeException(nameof(filters));
        if (contourLayers <= 0) throw new ArgumentOutOfRangeException(nameof(contourLayers));
        _contourBins = contourBins;
        _notes = notes;
        _harmonics = harmonics;
        _binsPerOctave = binsPerOctave;
        _filters = filters;
        _contourLayers = contourLayers;
        _dropoutRate = dropoutRate;

        int perNote = contourBins / notes, contourFilters = Math.Max(1, filters / 4);
        _inputNorm = Norm(1);
        _contourConvs = new BasicPitchConvLayer<T>[contourLayers];
        _contourNorms = new BatchNormalizationLayer<T>[contourLayers];
        for (int i = 0; i < contourLayers; i++)
        {
            _contourConvs[i] = new BasicPitchConvLayer<T>(i == 0 ? harmonics : contourFilters, contourFilters, 3, 39);
            _contourNorms[i] = Norm(contourFilters);
        }

        _contourOut = new BasicPitchConvLayer<T>(contourFilters, 1, 5, 5);
        _noteConv = new BasicPitchConvLayer<T>(1, filters, 7, 7, perNote);
        _noteOut = new BasicPitchConvLayer<T>(filters, 1, 7, 3);
        _onsetConv = new BasicPitchConvLayer<T>(harmonics, filters, 5, 5, perNote);
        _onsetNorm = Norm(filters);
        _onsetOut = new BasicPitchConvLayer<T>(filters + 1, 1, 3, 3);
        _dropout = dropoutRate > 0 ? new DropoutLayer<T>(dropoutRate) : null;
    }

    // Keras's BatchNormalization defaults.
    private static BatchNormalizationLayer<T> Norm(int channels)
        => new(channels, epsilon: 1e-3, momentum: 0.99) { Layout = BatchNormDataLayout.ChannelsFirst };

    /// <summary>The convolutions, in the order contours, notes, onsets.</summary>
    internal IReadOnlyList<BasicPitchConvLayer<T>> Convolutions => [.. _contourConvs, _contourOut, _noteConv, _noteOut, _onsetConv, _onsetOut];

    /// <summary>The batch normalizations: input, contours, onsets.</summary>
    internal IReadOnlyList<BatchNormalizationLayer<T>> Normalizations => [_inputNorm, .. _contourNorms, _onsetNorm];

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        var time = new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time));
        var features = new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed((2 * _notes) + _contourBins));
        return inputRank switch
        {
            3 => [new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), time, features],
            2 => [time, features],
            _ => null,
        };
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 && input.Rank != 2)
            throw new ArgumentException($"Expected [batch, frames, bins] or [frames, bins], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int frames = input.Shape[input.Rank - 2], bins = input.Shape[input.Rank - 1], batch = input.Rank == 3 ? input.Shape[0] : 1;
        var stack = StackHarmonics(_inputNorm.Forward(Engine.Reshape(input, new[] { batch, 1, frames, bins })));

        var h = stack;
        for (int i = 0; i < _contourLayers; i++) h = Engine.ReLU(_contourNorms[i].Forward(_contourConvs[i].Forward(h)));
        var contour = Engine.Sigmoid(_contourOut.Forward(Drop(h)));
        var note = Engine.Sigmoid(_noteOut.Forward(Drop(Engine.ReLU(_noteConv.Forward(contour)))));
        var onset = Engine.ReLU(_onsetNorm.Forward(_onsetConv.Forward(stack)));
        onset = Engine.Sigmoid(_onsetOut.Forward(Drop(Engine.TensorConcatenate(new[] { note, onset }, 1))));

        int width = (2 * _notes) + _contourBins;
        return Engine.Reshape(Engine.TensorConcatenate(new[] { note, onset, contour }, 3),
            input.Rank == 3 ? new[] { batch, frames, width } : new[] { frames, width });
    }

    // nn.py HarmonicStacking: channel k is the transform shifted so that bin f holds harmonic k of f, zero outside it.
    private Tensor<T> StackHarmonics(Tensor<T> x)
    {
        int batch = x.Shape[0], frames = x.Shape[2], bins = x.Shape[3];
        var channels = new Tensor<T>[_harmonics];
        for (int k = 0; k < _harmonics; k++)
        {
            // A single channel is the pitch itself; otherwise the first is the octave below.
            double harmonic = _harmonics == 1 ? 1.0 : k == 0 ? 0.5 : k;
            int shift = (int)Math.Round(_binsPerOctave * Math.Log(harmonic) / Math.Log(2.0));
            int before = Math.Min(Math.Max(0, -shift), _contourBins), start = Math.Max(0, shift);
            int kept = Math.Max(0, Math.Min(bins - start, _contourBins - before)), after = _contourBins - before - kept;
            if (kept == 0)
            {
                channels[k] = new Tensor<T>(new[] { batch, 1, frames, _contourBins });
                continue;
            }

            var part = start == 0 && kept == bins ? x
                : Engine.TensorSlice(x, new[] { 0, 0, 0, start }, new[] { batch, 1, frames, kept });
            channels[k] = before == 0 && after == 0 ? part : Engine.TensorConstantPad(part, new[] { before, after }, NumOps.Zero);
        }

        return channels.Length == 1 ? channels[0] : Engine.TensorConcatenate(channels, 1);
    }

    private Tensor<T> Drop(Tensor<T> x) => _dropout is null ? x : _dropout.Forward(x);

    /// <summary>Applies the kernels' unit-norm constraint, as Keras does after each optimizer step.</summary>
    internal void NormalizeKernels()
    {
        foreach (var convolution in Convolutions) convolution.NormalizeKernels();
    }

    private IEnumerable<LayerBase<T>> WeightedLayers() => [.. Normalizations, .. Convolutions];

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        foreach (var layer in WeightedLayers()) layer.UpdateParameters(learningRate);
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in WeightedLayers()) layer.SetTrainingMode(isTraining);
        _dropout?.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in WeightedLayers()) layer.ResetState();
        _dropout?.ResetState();
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        try
        {
            if (disposing) AiDotNet.Helpers.DisposeOnceGuard.DisposeAll(GetSubLayers(), GetType().Name);
        }
        finally
        {
            base.Dispose(disposing);
        }
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["ContourBins"] = _contourBins.ToString(culture);
        metadata["Notes"] = _notes.ToString(culture);
        metadata["Harmonics"] = _harmonics.ToString(culture);
        metadata["BinsPerOctave"] = _binsPerOctave.ToString(culture);
        metadata["Filters"] = _filters.ToString(culture);
        metadata["ContourLayers"] = _contourLayers.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        return metadata;
    }
}

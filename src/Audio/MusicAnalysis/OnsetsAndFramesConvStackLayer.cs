using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// The acoustic model of Onsets and Frames (Hawthorne et al. 2018), after Kelz et al. 2016: three 3x3 convolutions, two
/// poolings that halve the mel axis, and one dense layer per frame. The number of frames never changes.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Magenta's <c>conv_net_kelz</c>: 32 filters; 32 filters with batch normalization, pooling and dropout; 64 filters,
/// pooling and dropout; then 512 rectified units and dropout. The filter counts scale with <c>units</c>.</para>
/// <para><b>For Beginners:</b> This is the part that looks at the spectrogram like a picture and describes each moment of
/// it with a list of numbers.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class OnsetsAndFramesConvStackLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _mels;
    private readonly int _units;
    private readonly double _dropoutRate;
    private readonly int _filters;
    private readonly int _flat;

    private readonly BasicPitchConvLayer<T> _conv1;
    [SubLayerInput("1, _filters, 3, _mels")]
    private readonly ConvolutionalLayer<T> _conv2;
    private readonly BatchNormalizationLayer<T> _norm;
    private readonly BasicPitchConvLayer<T> _conv3;
    [SubLayerInput("1, _flat")]
    private readonly DenseLayer<T> _dense;
    private readonly DropoutLayer<T>? _convDropout;
    private readonly DropoutLayer<T>? _denseDropout;

    /// <summary>Initializes the acoustic model.</summary>
    /// <param name="mels">Mel bands per frame.</param>
    /// <param name="units">Units of the dense layer; the convolutions have a sixteenth, a sixteenth and an eighth of it.</param>
    /// <param name="dropoutRate">Rate after each pooling; the dense layer drops two thirds of it.</param>
    public OnsetsAndFramesConvStackLayer([LayerState] int mels, [LayerState] int units, [LayerState] double dropoutRate = 0.75)
        : base(new[] { -1, mels }, new[] { -1, units })
    {
        if (mels < 4) throw new ArgumentOutOfRangeException(nameof(mels), "Two poolings need at least 4 mel bands.");
        if (units <= 0) throw new ArgumentOutOfRangeException(nameof(units));
        if (dropoutRate < 0 || dropoutRate >= 1) throw new ArgumentOutOfRangeException(nameof(dropoutRate));
        _mels = mels;
        _units = units;
        _dropoutRate = dropoutRate;
        _filters = Math.Max(1, units / 16);
        int last = Math.Max(1, units / 8);
        _flat = mels / 2 / 2 * last;

        _conv1 = new BasicPitchConvLayer<T>(1, _filters, 3, 3);
        // Normalized next, so it has no bias.
        _conv2 = new ConvolutionalLayer<T>(_filters, 3, 1, 1, new ActivationFunctions.IdentityActivation<T>(),
            new HeInitializationStrategy<T>(useNormal: false), biasMode: BiasMode.Never);
        // slim.batch_norm's defaults.
        _norm = new BatchNormalizationLayer<T>(_filters, epsilon: 1e-3, momentum: 0.999) { Layout = BatchNormDataLayout.ChannelsFirst };
        _conv3 = new BasicPitchConvLayer<T>(_filters, last, 3, 3);
        _dense = new DenseLayer<T>(units, new ActivationFunctions.IdentityActivation<T>() as IActivationFunction<T>, new HeInitializationStrategy<T>(useNormal: false));
        if (dropoutRate > 0)
        {
            _convDropout = new DropoutLayer<T>(dropoutRate);
            _denseDropout = new DropoutLayer<T>(dropoutRate * 2 / 3);
        }
    }

    internal BasicPitchConvLayer<T> First => _conv1;
    internal ConvolutionalLayer<T> Second => _conv2;
    internal BatchNormalizationLayer<T> Norm => _norm;
    internal BasicPitchConvLayer<T> Third => _conv3;
    internal DenseLayer<T> Dense => _dense;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new(TensorAxis.Features, AxisRelation.Fixed(_units)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[2] != _mels)
            throw new ArgumentException($"Expected [batch, frames, {_mels}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], frames = input.Shape[1];
        var h = Engine.ReLU(_conv1.Forward(Engine.Reshape(input, new[] { batch, 1, frames, _mels })));
        h = Drop(_convDropout, HalveBands(Engine.ReLU(_norm.Forward(_conv2.Forward(h)))));
        h = Drop(_convDropout, HalveBands(Engine.ReLU(_conv3.Forward(h))));
        // Bands, then filters, as TensorFlow lays them out.
        h = Engine.Reshape(Engine.TensorPermute(h, new[] { 0, 2, 3, 1 }), new[] { batch, frames, _flat });
        return Drop(_denseDropout, Engine.ReLU(_dense.Forward(h)));
    }

    // Max pooling over pairs of bands; an odd last band is dropped.
    private Tensor<T> HalveBands(Tensor<T> x)
    {
        int batch = x.Shape[0], filters = x.Shape[1], frames = x.Shape[2], half = x.Shape[3] / 2;
        var even = x.Shape[3] == 2 * half ? x
            : Engine.TensorSlice(x, new[] { 0, 0, 0, 0 }, new[] { batch, filters, frames, 2 * half });
        return Engine.ReduceMax(Engine.Reshape(even, new[] { batch, filters, frames, half, 2 }), new[] { 4 }, keepDims: false);
    }

    private static Tensor<T> Drop(DropoutLayer<T>? dropout, Tensor<T> x) => dropout is null ? x : dropout.Forward(x);

    private LayerBase<T>[] WeightedLayers() => [_conv1, _conv2, _norm, _conv3, _dense];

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
        _convDropout?.SetTrainingMode(isTraining);
        _denseDropout?.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in WeightedLayers()) layer.ResetState();
        _convDropout?.ResetState();
        _denseDropout?.ResetState();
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
        metadata["Mels"] = _mels.ToString(culture);
        metadata["Units"] = _units.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        return metadata;
    }
}

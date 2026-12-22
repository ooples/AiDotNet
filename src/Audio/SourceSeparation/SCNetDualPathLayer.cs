using AiDotNet.Attributes;
using AiDotNet.Audio.MusicAnalysis;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// One dual-path layer of SCNet's separation network (Tong et al. 2024, Sec. 2.3) over <c>[B, C, F, T]</c>: a bidirectional
/// LSTM across the frequencies of every frame, then one across the frames of every frequency, each in a residual branch
/// after group normalization.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The layer first reads each moment from low to high pitch, which shows what sounds together.
/// It then reads each pitch from start to end, which shows how a sound continues.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class SCNetDualPathLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _channels;
    private readonly int _units;
    private readonly int _timeUnits;
    private readonly bool _timeFirst;

    private readonly GroupNormalizationLayer<T> _frequencyNorm;
    private readonly OnsetsAndFramesBiLstmLayer<T> _frequencyLstm;
    [SubLayerInput("1, 1, 2 * _units")]
    private readonly DenseLayer<T> _frequencyOut;
    private readonly GroupNormalizationLayer<T> _timeNorm;
    private readonly OnsetsAndFramesBiLstmLayer<T> _timeLstm;
    [SubLayerInput("1, 1, 2 * _timeUnits")]
    private readonly DenseLayer<T> _timeOut;

    /// <summary>Initializes the layer.</summary>
    /// <param name="channels">Channels in and out.</param>
    /// <param name="units">Units, in each direction, of the LSTM across the frequencies.</param>
    /// <param name="timeUnits">Units, in each direction, of the LSTM across the frames.</param>
    /// <param name="timeFirst">Whether the frames come before the frequencies, as in band-split RNN.</param>
    public SCNetDualPathLayer([LayerState] int channels, [LayerState] int units, [LayerState] int timeUnits, [LayerState] bool timeFirst)
        : base(new[] { channels, -1, -1 }, new[] { channels, -1, -1 })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (units <= 0) throw new ArgumentOutOfRangeException(nameof(units));
        if (timeUnits <= 0) throw new ArgumentOutOfRangeException(nameof(timeUnits));
        _channels = channels;
        _units = units;
        _timeUnits = timeUnits;
        _timeFirst = timeFirst;
        DenseLayer<T> Project() => new(channels, new ActivationFunctions.IdentityActivation<T>() as IActivationFunction<T>);
        _frequencyNorm = new GroupNormalizationLayer<T>(1, channels, 1e-5);
        _frequencyLstm = new OnsetsAndFramesBiLstmLayer<T>(channels, units);
        _frequencyOut = Project();
        _timeNorm = new GroupNormalizationLayer<T>(1, channels, 1e-5);
        _timeLstm = new OnsetsAndFramesBiLstmLayer<T>(channels, timeUnits);
        _timeOut = Project();
    }

    internal (GroupNormalizationLayer<T> Norm, OnsetsAndFramesBiLstmLayer<T> Lstm, DenseLayer<T> Out) FrequencyPath
        => (_frequencyNorm, _frequencyLstm, _frequencyOut);

    internal (GroupNormalizationLayer<T> Norm, OnsetsAndFramesBiLstmLayer<T> Lstm, DenseLayer<T> Out) TimePath
        => (_timeNorm, _timeLstm, _timeOut);

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 4 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(_channels)),
            new(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
            new(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != _channels)
            throw new ArgumentException($"Expected [batch, {_channels}, frequency, time], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        return _timeFirst ? AcrossFrequencies(AcrossFrames(input)) : AcrossFrames(AcrossFrequencies(input));
    }

    private Tensor<T> AcrossFrequencies(Tensor<T> x)
    {
        // [B, C, F, T] to one sequence of bins per frame, and back.
        int batch = x.Shape[0], bins = x.Shape[2], frames = x.Shape[3];
        var h = Engine.TensorPermute(_frequencyNorm.Forward(x), new[] { 0, 3, 2, 1 });
        h = _frequencyOut.Forward(_frequencyLstm.Forward(Engine.Reshape(h, new[] { batch * frames, bins, _channels })));
        return Engine.TensorAdd(x, Engine.TensorPermute(Engine.Reshape(h, new[] { batch, frames, bins, _channels }), new[] { 0, 3, 2, 1 }));
    }

    private Tensor<T> AcrossFrames(Tensor<T> x)
    {
        // One sequence of frames per bin.
        int batch = x.Shape[0], bins = x.Shape[2], frames = x.Shape[3];
        var h = Engine.TensorPermute(_timeNorm.Forward(x), new[] { 0, 2, 3, 1 });
        h = _timeOut.Forward(_timeLstm.Forward(Engine.Reshape(h, new[] { batch * bins, frames, _channels })));
        return Engine.TensorAdd(x, Engine.TensorPermute(Engine.Reshape(h, new[] { batch, bins, frames, _channels }), new[] { 0, 3, 1, 2 }));
    }

    private LayerBase<T>[] WeightedLayers() => [_frequencyNorm, _frequencyLstm, _frequencyOut, _timeNorm, _timeLstm, _timeOut];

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
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in WeightedLayers()) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(culture);
        metadata["Units"] = _units.ToString(culture);
        metadata["TimeUnits"] = _timeUnits.ToString(culture);
        metadata["TimeFirst"] = _timeFirst.ToString();
        return metadata;
    }
}

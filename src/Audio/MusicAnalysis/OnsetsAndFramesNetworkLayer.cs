using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// The Onsets and Frames network (Hawthorne et al. 2018): from <c>[batch, frames, mels]</c>, or <c>[frames, mels]</c>, to the
/// probability of each note's onset and then of each note sounding, <c>2 x notes</c> values per frame.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Magenta's <c>get_model</c>, as trained for the paper. The onset detector is an acoustic model, a bidirectional LSTM
/// and a sigmoid layer. The frame detector has its own acoustic model and sigmoid layer; those probabilities and the
/// onsets' go through a second bidirectional LSTM and a last sigmoid layer. The frame loss trains the onset detector too.</para>
/// <para><b>For Beginners:</b> One half of the network listens for keys being struck. The other half decides which keys
/// are still sounding, and it is told what the first half heard.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class OnsetsAndFramesNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _mels;
    private readonly int _notes;
    private readonly int _acousticUnits;
    private readonly int _lstmUnits;
    private readonly int _lstmLayers;
    private readonly double _dropoutRate;

    private readonly OnsetsAndFramesConvStackLayer<T> _onsetStack;
    private readonly OnsetsAndFramesBiLstmLayer<T>[] _onsetLstms;
    [SubLayerInput("1, _lstmUnits")]
    private readonly DenseLayer<T> _onsetOut;
    private readonly OnsetsAndFramesConvStackLayer<T> _frameStack;
    [SubLayerInput("1, _acousticUnits")]
    private readonly DenseLayer<T> _activationOut;
    private readonly OnsetsAndFramesBiLstmLayer<T>[] _frameLstms;
    [SubLayerInput("1, _lstmUnits")]
    private readonly DenseLayer<T> _frameOut;

    /// <summary>Initializes the network.</summary>
    /// <param name="mels">Mel bands per frame.</param>
    /// <param name="notes">Notes to detect.</param>
    /// <param name="acousticUnits">Units of each acoustic model's dense layer.</param>
    /// <param name="lstmUnits">Units of each bidirectional LSTM, half in each direction.</param>
    /// <param name="lstmLayers">Bidirectional LSTMs stacked in each detector.</param>
    /// <param name="dropoutRate">Dropout rate of the acoustic models' convolutions.</param>
    public OnsetsAndFramesNetworkLayer(
        [LayerState] int mels,
        [LayerState] int notes,
        [LayerState] int acousticUnits,
        [LayerState] int lstmUnits,
        [LayerState] int lstmLayers = 1,
        [LayerState] double dropoutRate = 0.75)
        : base(new[] { -1, mels }, new[] { -1, 2 * notes })
    {
        if (notes <= 0) throw new ArgumentOutOfRangeException(nameof(notes));
        if (lstmUnits <= 0 || lstmUnits % 2 != 0)
            throw new ArgumentException($"The LSTM units ({lstmUnits}) are split between two directions, so they must be even.", nameof(lstmUnits));
        if (lstmLayers <= 0) throw new ArgumentOutOfRangeException(nameof(lstmLayers));
        _mels = mels;
        _notes = notes;
        _acousticUnits = acousticUnits;
        _lstmUnits = lstmUnits;
        _lstmLayers = lstmLayers;
        _dropoutRate = dropoutRate;

        _onsetStack = new OnsetsAndFramesConvStackLayer<T>(mels, acousticUnits, dropoutRate);
        _onsetLstms = Lstms(acousticUnits);
        _onsetOut = Output();
        _frameStack = new OnsetsAndFramesConvStackLayer<T>(mels, acousticUnits, dropoutRate);
        _activationOut = Output();
        _frameLstms = Lstms(2 * notes);
        _frameOut = Output();
    }

    private OnsetsAndFramesBiLstmLayer<T>[] Lstms(int inputSize)
    {
        var layers = new OnsetsAndFramesBiLstmLayer<T>[_lstmLayers];
        for (int i = 0; i < _lstmLayers; i++) layers[i] = new OnsetsAndFramesBiLstmLayer<T>(i == 0 ? inputSize : _lstmUnits, _lstmUnits / 2);
        return layers;
    }

    private DenseLayer<T> Output() => new(_notes, new ActivationFunctions.IdentityActivation<T>() as IActivationFunction<T>);

    internal OnsetsAndFramesConvStackLayer<T> OnsetStack => _onsetStack;
    internal IReadOnlyList<OnsetsAndFramesBiLstmLayer<T>> OnsetLstms => _onsetLstms;
    internal DenseLayer<T> OnsetOutput => _onsetOut;
    internal OnsetsAndFramesConvStackLayer<T> FrameStack => _frameStack;
    internal DenseLayer<T> ActivationOutput => _activationOut;
    internal IReadOnlyList<OnsetsAndFramesBiLstmLayer<T>> FrameLstms => _frameLstms;
    internal DenseLayer<T> FrameOutput => _frameOut;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        var time = new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time));
        var features = new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(2 * _notes));
        return inputRank switch
        {
            2 => [time, features],
            3 => [new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), time, features],
            _ => null,
        };
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if ((input.Rank != 3 && input.Rank != 2) || input.Shape[input.Rank - 1] != _mels)
            throw new ArgumentException($"Expected [batch, frames, {_mels}] or [frames, {_mels}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int frames = input.Shape[input.Rank - 2];
        var x = input.Rank == 3 ? input : Engine.Reshape(input, new[] { 1, frames, _mels });

        var h = _onsetStack.Forward(x);
        foreach (var lstm in _onsetLstms) h = lstm.Forward(h);
        var onsets = Engine.Sigmoid(_onsetOut.Forward(h));

        var activations = Engine.Sigmoid(_activationOut.Forward(_frameStack.Forward(x)));
        h = Engine.TensorConcatenate(new[] { onsets, activations }, 2);
        foreach (var lstm in _frameLstms) h = lstm.Forward(h);
        var output = Engine.TensorConcatenate(new[] { onsets, Engine.Sigmoid(_frameOut.Forward(h)) }, 2);
        return input.Rank == 3 ? output : Engine.Reshape(output, new[] { frames, 2 * _notes });
    }

    private LayerBase<T>[] WeightedLayers() => [_onsetStack, .. _onsetLstms, _onsetOut, _frameStack, _activationOut, .. _frameLstms, _frameOut];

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
        metadata["Notes"] = _notes.ToString(culture);
        metadata["AcousticUnits"] = _acousticUnits.ToString(culture);
        metadata["LstmUnits"] = _lstmUnits.ToString(culture);
        metadata["LstmLayers"] = _lstmLayers.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        return metadata;
    }
}

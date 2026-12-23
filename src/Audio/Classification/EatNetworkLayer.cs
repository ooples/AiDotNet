using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// EAT's encoder with its classifier (Chen et al. 2024): scaled filterbanks <c>[B, 1, T, F]</c> to every event's score in the clip,
/// <c>[B, classes]</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>The spectrogram is cut into square patches, and fixed sines tell where each one is in time and frequency. One more token, which
/// belongs to no patch, collects what the clip is about; the classifier reads only that one.</para>
/// <para><b>For Beginners:</b> The model treats a sound like a picture cut into tiles. An extra tile gathers the summary.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class EatNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _patch;
    private readonly int _stride;
    private readonly int _width;
    private readonly int _blockCount;
    private readonly int _heads;
    private readonly int _hidden;
    private readonly int _classes;
    private readonly double _dropoutRate;
    private readonly double _attentionDropoutRate;
    private readonly double _dropPathRate;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _patches;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _patchBias;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _summary;
    // Of the first block's input, then of the summary.
    private readonly LayerNormalizationLayer<T>[] _norms;
    private readonly EatBlockLayer<T>[] _blocks;
    private readonly DenseLayer<T>[] _head;
    private readonly DropoutLayer<T>[] _dropout;

    /// <summary>Initializes the network.</summary>
    /// <param name="patch">Frames and mel bands of a patch.</param>
    /// <param name="stride">Frames and mel bands from one patch to the next.</param>
    /// <param name="width">Features of a token.</param>
    /// <param name="blocks">Transformer blocks.</param>
    /// <param name="heads">Attention heads.</param>
    /// <param name="hidden">Hidden units of the feed-forward networks.</param>
    /// <param name="classes">Events.</param>
    /// <param name="dropoutRate">Dropout of the first block's input and of the attention's output.</param>
    /// <param name="attentionDropoutRate">Dropout of the attention's shares.</param>
    /// <param name="dropPathRate">How often training leaves out a branch of the last block; earlier blocks lose theirs less often.</param>
    public EatNetworkLayer([LayerState] int patch, [LayerState] int stride, [LayerState] int width, [LayerState] int blocks, [LayerState] int heads,
        [LayerState] int hidden, [LayerState] int classes, [LayerState] double dropoutRate, [LayerState] double attentionDropoutRate,
        [LayerState] double dropPathRate)
        : base(new[] { 1, -1, -1 }, new[] { classes })
    {
        if (patch <= 0) throw new ArgumentOutOfRangeException(nameof(patch));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        if (width <= 0 || width % 4 != 0) throw new ArgumentException("The positions need a multiple of 4 features.", nameof(width));
        if (blocks <= 0) throw new ArgumentOutOfRangeException(nameof(blocks));
        if (classes <= 0) throw new ArgumentOutOfRangeException(nameof(classes));
        _patch = patch;
        _stride = stride;
        _width = width;
        _blockCount = blocks;
        _heads = heads;
        _hidden = hidden;
        _classes = classes;
        _dropoutRate = dropoutRate;
        _attentionDropoutRate = attentionDropoutRate;
        _dropPathRate = dropPathRate;

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        _patches = new Tensor<T>(new[] { width, 1, patch, patch });
        _patchBias = new Tensor<T>(new[] { width });
        _summary = new Tensor<T>(new[] { 1, 1, width });
        _norms = new[] { new LayerNormalizationLayer<T>(width, 1e-6), new LayerNormalizationLayer<T>(width, 1e-5) };
        _blocks = Enumerable.Range(0, blocks).Select(i => new EatBlockLayer<T>(width, heads, hidden, dropoutRate, attentionDropoutRate,
            blocks == 1 ? dropPathRate : dropPathRate * i / (blocks - 1))).ToArray();
        _head = new[] { new DenseLayer<T>(classes, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always) };
        Draw(random);
        _dropout = new[] { new DropoutLayer<T>(dropoutRate) };
        RegisterTrainableParameter(_patches, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_patchBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_summary, PersistentTensorRole.Weights);
        NoteConstructorInitialization(Drawn);
    }

    private Tensor<T>[] Drawn => [_patches, _patchBias, _summary, _head[0].GetWeights(), _head[0].GetBiases()];

    private void Draw(Random random)
    {
        double Even() => (2 * random.NextDouble()) - 1;
        double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
        void Fill(Tensor<T> tensor, Func<double> draw, double scale)
        {
            var values = new double[tensor.Length];
            for (int i = 0; i < values.Length; i++) values[i] = scale * draw();
            new Tensor<double>(values, tensor.Shape.ToArray()).Cast<T>().AsSpan().CopyTo(tensor.AsWritableSpan());
            Engine.InvalidatePersistentTensor(tensor);
        }

        Fill(_patches, Even, Math.Sqrt(6.0 / ((_patch * _patch) + _width)));
        Fill(_summary, Normal, 0.02);
        TorchParameters.Linear(Engine, _head[0], _width, _classes, () => 0.02 * Normal(), () => 0);
    }

    /// <inheritdoc />
    /// <remarks>A layer that a caller built before the model existed starts again from the model's seed.</remarks>
    protected override void OnRandomSeedAssigned()
    {
        // The base constructor can assign a seed before there is anything to draw.
        if (_head is null) return;
        var drawn = Drawn;
        if (TryBeginSeededReinitialization(drawn, out var random))
        {
            Draw(random);
            CompleteSeededReinitialization(drawn);
        }

        PropagateSeedToSubLayers();
    }

    internal Tensor<T> Patches => _patches;
    internal Tensor<T> PatchBias => _patchBias;
    internal Tensor<T> Summary => _summary;
    internal IReadOnlyList<LayerNormalizationLayer<T>> Norms => _norms;
    internal IReadOnlyList<EatBlockLayer<T>> Blocks => _blocks;
    internal DenseLayer<T> Head => _head[0];

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 4 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Features, AxisRelation.Fixed(_classes)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != 1 || input.Shape[2] < _patch || input.Shape[3] < _patch)
            throw new ArgumentException($"Expected [batch, 1, time, frequency] with at least one patch of {_patch} by {_patch}, got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        var x = Engine.Conv2D(input, _patches, new[] { _stride, _stride }, new[] { 0, 0 }, new[] { 1, 1 });
        int batch = x.Shape[0], rows = x.Shape[2], columns = x.Shape[3], tokens = rows * columns;
        x = Engine.TensorPermute(Engine.Reshape(x, new[] { batch, _width, tokens }), new[] { 0, 2, 1 }).Contiguous();
        var fixedPart = Engine.TensorAdd(Engine.TensorBroadcastTo(Engine.Reshape(_patchBias, new[] { 1, 1, _width }), new[] { 1, tokens, _width }), Positions(rows, columns));
        x = Engine.TensorAdd(x, Engine.TensorBroadcastTo(fixedPart, new[] { batch, tokens, _width }));
        x = Engine.TensorConcatenate(new[] { Engine.TensorBroadcastTo(_summary, new[] { batch, 1, _width }), x }, 1);
        x = _dropout[0].Forward(_norms[0].Forward(x));
        foreach (var block in _blocks) x = block.Forward(x);
        var summary = Engine.Reshape(Engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { batch, 1, _width }), new[] { batch, _width });
        return Head.Forward(_norms[1].Forward(summary));
    }

    /// <summary>Sines and cosines of every patch's place, <c>[1, N, C]</c>: the first half of the features for its frequency, the rest for its time.</summary>
    private Tensor<T> Positions(int rows, int columns)
    {
        int quarter = _width / 4;
        var values = new double[rows * columns * _width];
        for (int n = 0; n < rows * columns; n++)
            for (int k = 0; k < quarter; k++)
            {
                double rate = Math.Pow(10000, -(double)k / quarter), frequency = n % columns * rate, time = n / columns * rate;
                int at = (n * _width) + k;
                values[at] = Math.Sin(frequency);
                values[at + quarter] = Math.Cos(frequency);
                values[at + (2 * quarter)] = Math.Sin(time);
                values[at + (3 * quarter)] = Math.Cos(time);
            }

        return new Tensor<double>(values, new[] { 1, rows * columns, _width }).Cast<T>();
    }

    private IEnumerable<LayerBase<T>> Parts => _norms.Concat<LayerBase<T>>(_blocks).Concat(_head).Concat(_dropout);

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
    protected override void Dispose(bool disposing)
    {
        try
        {
            if (disposing) AiDotNet.Helpers.DisposeOnceGuard.DisposeAll(Parts, GetType().Name);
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
        metadata["Patch"] = _patch.ToString(culture);
        metadata["Stride"] = _stride.ToString(culture);
        metadata["Width"] = _width.ToString(culture);
        metadata["Blocks"] = _blockCount.ToString(culture);
        metadata["Heads"] = _heads.ToString(culture);
        metadata["Hidden"] = _hidden.ToString(culture);
        metadata["Classes"] = _classes.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        metadata["AttentionDropoutRate"] = _attentionDropoutRate.ToString("R", culture);
        metadata["DropPathRate"] = _dropPathRate.ToString("R", culture);
        return metadata;
    }
}

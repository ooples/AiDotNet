using AiDotNet.Attributes;
using AiDotNet.Audio.SourceSeparation;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// A convolution block of FDY-SED (Nam et al. 2022, Sec. 2) over <c>[B, C, T, F]</c>: a convolution whose kernel differs per frequency,
/// normalization, context gating, dropout and pooling.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>The block learns a few basis kernels. Every frequency looks at its mean over time and mixes the basis kernels to suit.</para>
/// <para><b>For Beginners:</b> In a photograph, a cat looks the same at the top and at the bottom. In a spectrogram, up and down are
/// high and low tones, so the same shape means something else, and one filter for all of them does not fit.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class FrequencyDynamicBlockLayer<T> : LayerBase<T>, IShapeContract
{
    private const int Reduction = 4;

    private readonly int _inputs;
    private readonly int _outputs;
    private readonly int _kernels;
    private readonly double _temperature;
    private readonly bool _halvesTime;
    private readonly double _dropoutRate;

    // The basis kernels after each other, or the only one.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _kernel;
    [TrainableParameter(Role = PersistentTensorRole.Biases, Condition = nameof(Plain))]
    private Tensor<T> _bias;
    [TrainableParameter(Role = PersistentTensorRole.Weights, Condition = nameof(Dynamic))]
    private Tensor<T> _attentionIn;
    [TrainableParameter(Role = PersistentTensorRole.Weights, Condition = nameof(Dynamic))]
    private Tensor<T> _attentionOut;
    [TrainableParameter(Role = PersistentTensorRole.Biases, Condition = nameof(Dynamic))]
    private Tensor<T> _attentionBias;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _gate;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _gateBias;
    // The convolution's, then the attention's.
    private readonly BatchNormalizationLayer<T>[] _norms;
    private readonly DropoutLayer<T>[] _dropout;

    /// <summary>Initializes the block.</summary>
    /// <param name="inputs">Channels in.</param>
    /// <param name="outputs">Channels out.</param>
    /// <param name="kernels">Basis kernels, or 0 for an ordinary convolution.</param>
    /// <param name="temperature">What the basis kernels' scores are divided by: a high one makes every kernel train.</param>
    /// <param name="halvesTime">Whether pooling halves the frames too, not only the frequencies.</param>
    /// <param name="dropoutRate">Dropout before the pooling.</param>
    public FrequencyDynamicBlockLayer([LayerState] int inputs, [LayerState] int outputs, [LayerState] int kernels, [LayerState] double temperature,
        [LayerState] bool halvesTime, [LayerState] double dropoutRate)
        : base(new[] { inputs, -1, -1 }, new[] { outputs, -1, -1 })
    {
        if (inputs <= 0) throw new ArgumentOutOfRangeException(nameof(inputs));
        if (outputs <= 0) throw new ArgumentOutOfRangeException(nameof(outputs));
        if (kernels < 0) throw new ArgumentOutOfRangeException(nameof(kernels));
        if (!(temperature > 0)) throw new ArgumentOutOfRangeException(nameof(temperature));
        _inputs = inputs;
        _outputs = outputs;
        _kernels = kernels;
        _temperature = temperature;
        _halvesTime = halvesTime;
        _dropoutRate = dropoutRate;

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        var drawn = Draw(random);
        (_kernel, _bias, _attentionIn, _attentionOut, _gate, _gateBias) = (drawn[0], drawn[1], drawn[2], drawn[3], drawn[4], drawn[5]);
        _attentionBias = new Tensor<T>(new[] { Math.Max(1, kernels) });
        int hidden = Math.Max(4, inputs / Reduction);
        // The authors' normalization after a convolution all but takes over the latest batch's statistics.
        var norms = new List<BatchNormalizationLayer<T>> { new(outputs, 1e-3, 0.01) { Layout = BatchNormDataLayout.ChannelsFirst } };
        if (Dynamic) norms.Add(new BatchNormalizationLayer<T>(hidden, 1e-5, 0.9) { Layout = BatchNormDataLayout.ChannelsFirst });
        _norms = norms.ToArray();
        _dropout = dropoutRate > 0 ? new[] { new DropoutLayer<T>(dropoutRate) } : Array.Empty<DropoutLayer<T>>();

        RegisterTrainableParameter(_kernel, PersistentTensorRole.Weights);
        if (Plain) RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
        if (Dynamic)
        {
            RegisterTrainableParameter(_attentionIn, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_attentionOut, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_attentionBias, PersistentTensorRole.Biases);
        }

        RegisterTrainableParameter(_gate, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_gateBias, PersistentTensorRole.Biases);
        NoteConstructorInitialization(drawn);
    }

    // The kernel, its bias, the attention's two weights, the gate and its bias.
    private Tensor<T>[] Draw(Random random)
    {
        double Even() => (2 * random.NextDouble()) - 1;
        double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
        Tensor<T> Filled(Func<double> draw, double scale, params int[] shape)
        {
            var values = new double[shape.Aggregate(1, (a, b) => a * b)];
            for (int i = 0; i < values.Length; i++) values[i] = scale * draw();
            return new Tensor<double>(values, shape).Cast<T>();
        }

        int seen = _inputs * 9, hidden = Math.Max(4, _inputs / Reduction), basis = Math.Max(1, _kernels);
        return
        [
            Dynamic ? Filled(Normal, Math.Sqrt(2.0 / seen), basis * _outputs, _inputs, 3, 3) : Filled(Even, 1 / Math.Sqrt(seen), _outputs, _inputs, 3, 3),
            Filled(Even, 1 / Math.Sqrt(seen), _outputs),
            Filled(Normal, Math.Sqrt(2.0 / (hidden * 3)), hidden, _inputs, 3),
            Filled(Normal, Math.Sqrt(2.0 / basis), basis, hidden, 1),
            Filled(Even, 1 / Math.Sqrt(_outputs), _outputs, _outputs, 1, 1),
            Filled(Even, 1 / Math.Sqrt(_outputs), _outputs),
        ];
    }

    /// <inheritdoc />
    /// <remarks>A layer that a caller built before the model existed starts again from the model's seed.</remarks>
    protected override void OnRandomSeedAssigned()
    {
        Tensor<T>[] weights = [_kernel, _bias, _attentionIn, _attentionOut, _gate, _gateBias];
        if (TryBeginSeededReinitialization(weights, out var random))
        {
            var drawn = Draw(random);
            for (int i = 0; i < weights.Length; i++) drawn[i].AsSpan().CopyTo(weights[i].AsWritableSpan());
            CompleteSeededReinitialization(weights);
        }

        PropagateSeedToSubLayers();
    }

    /// <summary>Whether every frequency mixes a kernel of its own.</summary>
    internal bool Dynamic => _kernels > 0;
    internal bool Plain => _kernels == 0;
    /// <summary>The kernel and its bias or the attention's three tensors, then the gate and its bias.</summary>
    internal IReadOnlyList<Tensor<T>> Weights => Dynamic
        ? [_kernel, _attentionIn, _attentionOut, _attentionBias, _gate, _gateBias]
        : [_kernel, _bias, _gate, _gateBias];
    internal IReadOnlyList<BatchNormalizationLayer<T>> Norms => _norms;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => null;

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != _inputs || input.Shape[2] == 0 || input.Shape[3] == 0)
            throw new ArgumentException($"Expected [batch, {_inputs}, time, frequency], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], frames = input.Shape[2], bins = input.Shape[3];
        int[] one = { 1, 1 };
        var x = Engine.Conv2D(input, _kernel, one, one, one);
        if (Dynamic)
        {
            var mixed = new[] { batch, _kernels, _outputs, frames, bins };
            var shares = Engine.TensorBroadcastTo(Engine.Reshape(Shares(input), new[] { batch, _kernels, 1, 1, bins }), mixed);
            x = Engine.ReduceSum(Engine.TensorMultiply(Engine.Reshape(x, mixed), shares), new[] { 1 }, keepDims: false);
        }
        else
        {
            x = DemucsOperations<T>.AddPerChannel(x, _bias);
        }

        x = Normalized(0, x);
        var gate = DemucsOperations<T>.AddPerChannel(Engine.Conv2D(x, _gate, one, new[] { 0, 0 }, one), _gateBias);
        x = Engine.TensorMultiply(x, Engine.Sigmoid(gate));
        if (_dropout.Length > 0) x = _dropout[0].Forward(x);
        return Pooled(x);
    }

    /// <summary>How much of each basis kernel every frequency uses, <c>[B, kernels, F]</c>.</summary>
    private Tensor<T> Shares(Tensor<T> x)
    {
        var scores = Engine.Conv1D(Engine.ReduceMean(x, new[] { 2 }, keepDims: false), _attentionIn, 1, 1, 1);
        scores = Engine.Conv1D(Engine.ReLU(Normalized(1, scores)), _attentionOut, 1, 0, 1);
        scores = Engine.TensorMultiplyScalar(DemucsOperations<T>.AddPerChannel(scores, _attentionBias), NumOps.FromDouble(1 / _temperature));
        return Engine.Softmax(scores, 1);
    }

    private Tensor<T> Normalized(int norm, Tensor<T> x)
    {
        // A single value per channel has no statistics of its own.
        _norms[norm].SetTrainingMode(IsTrainingMode && x.Length > x.Shape[1]);
        return _norms[norm].Forward(x);
    }

    /// <summary>The means of neighbors. A rest that has no neighbor is left out, and a single frame or frequency stays.</summary>
    private Tensor<T> Pooled(Tensor<T> x)
    {
        int batch = x.Shape[0], frames = x.Shape[2], bins = x.Shape[3];
        int across = _halvesTime && frames > 1 ? 2 : 1, up = bins > 1 ? 2 : 1;
        if (across == 1 && up == 1) return x;
        var kept = new[] { batch, _outputs, frames / across * across, bins / up * up };
        if (kept[2] != frames || kept[3] != bins) x = Engine.TensorSlice(x, new int[4], kept);
        return Engine.ReduceMean(Engine.Reshape(x.Contiguous(), new[] { batch, _outputs, frames / across, across, bins / up, up }), new[] { 3, 5 }, keepDims: false);
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in _norms.Concat<LayerBase<T>>(_dropout)) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in _norms.Concat<LayerBase<T>>(_dropout)) layer.ResetState();
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        try
        {
            if (disposing) AiDotNet.Helpers.DisposeOnceGuard.DisposeAll(_norms.Concat<LayerBase<T>>(_dropout), GetType().Name);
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
        metadata["Inputs"] = _inputs.ToString(culture);
        metadata["Outputs"] = _outputs.ToString(culture);
        metadata["Kernels"] = _kernels.ToString(culture);
        metadata["Temperature"] = _temperature.ToString("R", culture);
        metadata["HalvesTime"] = _halvesTime.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        return metadata;
    }
}

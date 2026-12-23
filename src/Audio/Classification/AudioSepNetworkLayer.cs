using AiDotNet.Attributes;
using AiDotNet.Audio.SourceSeparation;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// AudioSep's separation network (Liu et al. 2024, Sec. III-B): a residual U-Net over the spectrogram that a query steers. A row of the input
/// is the query's embedding followed by the mixture's samples, and a row of the output is the separated sound.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>The network predicts, for every time and frequency, how much of the magnitude belongs to the sound and how far to turn the
/// phase. Every normalization is followed by a shift per channel that is a linear function of the query.</para>
/// <para><b>For Beginners:</b> Think of a stencil laid over a picture of the sound. The query decides where the holes go, and
/// only what shows through the holes is turned back into sound.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class AudioSepNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    private const double Slope = 0.01;

    private readonly int _fftSize;
    private readonly int _hopLength;
    private readonly int[] _channels;
    private readonly int _conditionSize;

    // Per block (the encoder's, the one in the middle, the decoder's), two convolutions.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T>[] _kernels;
    // Where a block changes the number of channels, the convolution around it.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T>[] _shortcuts;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly Tensor<T>[] _shortcutBiases;
    // The decoder's transposed convolutions.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T>[] _expansions;
    // The first convolution and the last.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T>[] _ends;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly Tensor<T>[] _endBiases;
    // What the query adds after each normalization: two per block, then one per transposed convolution.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T>[] _films;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly Tensor<T>[] _filmBiases;
    // In the same order, then the one over the frequencies.
    private readonly BatchNormalizationLayer<T>[] _norms;
    private readonly Tensor<T> _window;

    /// <summary>Initializes the network.</summary>
    /// <param name="fftSize">Samples of a spectrogram frame; half of it must halve once per level.</param>
    /// <param name="hopLength">Samples between frames.</param>
    /// <param name="channels">Channels of every level of the encoder.</param>
    /// <param name="conditionSize">Width of the query's embedding.</param>
    public AudioSepNetworkLayer([LayerState] int fftSize, [LayerState] int hopLength, [LayerState] int[] channels, [LayerState] int conditionSize)
        : base(new[] { -1 }, new[] { -1 })
    {
        if (channels is null || channels.Length == 0 || channels.Any(c => c <= 0))
            throw new ArgumentException("Every level needs a positive number of channels.", nameof(channels));
        if (fftSize <= 0 || fftSize % (2L << channels.Length) != 0)
            throw new ArgumentOutOfRangeException(nameof(fftSize), fftSize, $"The FFT size must be a multiple of {2L << channels.Length} for {channels.Length} levels.");
        if (hopLength <= 0 || hopLength > fftSize / 2) throw new ArgumentOutOfRangeException(nameof(hopLength), hopLength, "The hop must be between 1 and half the FFT size.");
        if (conditionSize <= 0) throw new ArgumentOutOfRangeException(nameof(conditionSize));
        _fftSize = fftSize;
        _hopLength = hopLength;
        _channels = (int[])channels.Clone();
        _conditionSize = conditionSize;
        _window = Engine.TensorHannWindow<T>(fftSize, periodic: true);

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        Tensor<T> Even(params int[] shape)   // Glorot and Bengio's uniform draw
        {
            int field = shape.Skip(2).Aggregate(1, (a, b) => a * b);
            double limit = Math.Sqrt(6.0 / ((shape[0] + shape[1]) * field));
            var values = new double[shape.Aggregate(1, (a, b) => a * b)];
            for (int i = 0; i < values.Length; i++) values[i] = limit * ((2 * random.NextDouble()) - 1);
            return new Tensor<double>(values, shape).Cast<T>();
        }

        int blocks = (2 * Levels) + 1;
        var kernels = new List<Tensor<T>>();
        var shortcuts = new List<Tensor<T>>();
        var widths = new List<int>();
        for (int block = 0; block < blocks; block++)
        {
            var (from, to) = Widths(block);
            kernels.Add(Even(to, from, 3, 3));
            kernels.Add(Even(to, to, 3, 3));
            if (from != to) shortcuts.Add(Even(to, from, 1, 1));
            widths.Add(from);
            widths.Add(to);
        }

        var expansions = new List<Tensor<T>>();
        for (int level = Levels - 1; level >= 0; level--)
        {
            int from = _channels[Math.Min(level + 1, Levels - 1)];
            expansions.Add(Even(from, _channels[level], Halving(level), 2));
            widths.Add(from);
        }

        _kernels = kernels.ToArray();
        _shortcuts = shortcuts.ToArray();
        _shortcutBiases = shortcuts.Select(s => new Tensor<T>(new[] { s.Shape[0] })).ToArray();
        _expansions = expansions.ToArray();
        _ends = new[] { Even(_channels[0], 1, 1, 1), Even(3, _channels[0], 1, 1) };
        _endBiases = new[] { new Tensor<T>(new[] { _channels[0] }), new Tensor<T>(new[] { 3 }) };
        _films = widths.Select(w => Even(w, conditionSize)).ToArray();
        _filmBiases = widths.Select(w => new Tensor<T>(new[] { w })).ToArray();
        _norms = widths.Append((fftSize / 2) + 1)
            .Select(w => new BatchNormalizationLayer<T>(w, 1e-5, 0.99) { Layout = BatchNormDataLayout.ChannelsFirst }).ToArray();

        foreach (var weight in _kernels.Concat(_shortcuts)) RegisterTrainableParameter(weight, PersistentTensorRole.Weights);
        foreach (var bias in _shortcutBiases) RegisterTrainableParameter(bias, PersistentTensorRole.Biases);
        foreach (var weight in _expansions.Concat(_ends)) RegisterTrainableParameter(weight, PersistentTensorRole.Weights);
        foreach (var bias in _endBiases) RegisterTrainableParameter(bias, PersistentTensorRole.Biases);
        foreach (var weight in _films) RegisterTrainableParameter(weight, PersistentTensorRole.Weights);
        foreach (var bias in _filmBiases) RegisterTrainableParameter(bias, PersistentTensorRole.Biases);
    }

    private int Levels => _channels.Length;

    // The last level keeps the frames and halves the frequencies only.
    private int Halving(int level) => level == Levels - 1 ? 1 : 2;

    private (int From, int To) Widths(int block)
    {
        if (block < Levels) return (_channels[Math.Max(block - 1, 0)], _channels[block]);
        if (block == Levels) return (_channels[Levels - 1], _channels[Levels - 1]);
        int to = _channels[(2 * Levels) - block];
        return (2 * to, to);
    }

    /// <summary>Width of the query's embedding.</summary>
    internal int ConditionSize => _conditionSize;

    /// <summary>Fills the network from the authors' <c>ResUNet30</c>, whose names start with <c>base.</c> and <c>film.</c></summary>
    internal void LoadTorchWeights(TorchStateDictLoader<T> loader)
    {
        loader.BatchNorm(_norms[^1], "base.bn0");
        loader.Tensor(_ends[0], "base.pre_conv.weight");
        loader.Tensor(_endBiases[0], "base.pre_conv.bias");
        loader.Tensor(_ends[1], "base.after_conv.weight");
        loader.Tensor(_endBiases[1], "base.after_conv.bias");
        int shortcut = 0, blocks = (2 * Levels) + 1;
        for (int block = 0; block < blocks; block++)
        {
            string stage = block < Levels ? $"encoder_block{block + 1}" : block == Levels ? "conv_block7a" : $"decoder_block{block - Levels}";
            string part = block <= Levels ? "conv_block1" : "conv_block2";
            for (int i = 0; i < 2; i++)
            {
                loader.Tensor(_kernels[(2 * block) + i], $"base.{stage}.{part}.conv{i + 1}.weight");
                loader.BatchNorm(_norms[(2 * block) + i], $"base.{stage}.{part}.bn{i + 1}");
                loader.Tensor(_films[(2 * block) + i], $"film.{stage}->{part}->beta{i + 1}.weight");
                loader.Tensor(_filmBiases[(2 * block) + i], $"film.{stage}->{part}->beta{i + 1}.bias");
            }

            var (from, to) = Widths(block);
            if (from != to)
            {
                loader.Tensor(_shortcuts[shortcut], $"base.{stage}.{part}.shortcut.weight");
                loader.Tensor(_shortcutBiases[shortcut++], $"base.{stage}.{part}.shortcut.bias");
            }

            if (block <= Levels) continue;
            int expansion = block - Levels - 1, site = (2 * blocks) + expansion;
            loader.Tensor(_expansions[expansion], $"base.{stage}.conv1.weight");
            loader.BatchNorm(_norms[site], $"base.{stage}.bn1");
            loader.Tensor(_films[site], $"film.{stage}->beta1.weight");
            loader.Tensor(_filmBiases[site], $"film.{stage}->beta1.bias");
        }
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    protected override bool ParametersAreConstructionSized => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => null;

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 2 || input.Shape[1] <= _conditionSize)
            throw new ArgumentException($"Expected [batch, {_conditionSize} + samples], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], samples = input.Shape[1] - _conditionSize, bins = _fftSize / 2;
        var condition = Engine.TensorSlice(input, new[] { 0, 0 }, new[] { batch, _conditionSize });
        var mixture = Engine.TensorSlice(input, new[] { 0, _conditionSize }, new[] { batch, samples });
        // The spectrogram mirrors half a frame at the ends, which takes more samples than that.
        int length = Math.Max(samples, bins + 1);
        if (length > samples) mixture = Engine.TensorConcatenate(new[] { mixture, new Tensor<T>(new[] { batch, length - samples }) }, 1);
        Engine.STFT(mixture, _fftSize, _hopLength, _window, center: true, out var magnitude, out var phase);   // [B, bins + 1, T]
        int frames = magnitude.Shape[2];

        var x = Normalized(_norms.Length - 1, Engine.TensorClampMin(magnitude, NumOps.FromDouble(1e-5)));
        // The network leaves the highest frequency out and pads the frames to a multiple it can halve.
        var inner = new[] { batch, bins, frames };
        x = Engine.TensorSlice(x, new int[3], inner);
        x = Engine.Reshape(Engine.TensorPermute(x, new[] { 0, 2, 1 }).Contiguous(), new[] { batch, 1, frames, bins });
        int unit = 1 << (Levels - 1), rest = (unit - (frames % unit)) % unit;
        if (rest > 0) x = Engine.TensorConcatenate(new[] { x, new Tensor<T>(new[] { batch, 1, rest, bins }) }, 2);
        x = End(0, x);

        int shortcut = 0;
        var skips = new Tensor<T>[Levels];
        for (int level = 0; level < Levels; level++)
        {
            skips[level] = Block(level, x, condition, ref shortcut);
            x = Pooled(skips[level], Halving(level));
        }

        x = Block(Levels, x, condition, ref shortcut);
        for (int i = 0; i < Levels; i++)
        {
            int level = Levels - 1 - i;
            var stride = new[] { Halving(level), 2 };
            x = Engine.ConvTranspose2D(Shifted((4 * Levels) + 2 + i, x, condition), _expansions[i], stride, new[] { 0, 0 }, new[] { 0, 0 });
            x = Block(Levels + 1 + i, Engine.TensorConcatenate(new[] { x, skips[level] }, 1), condition, ref shortcut);
        }

        x = End(1, x);
        Tensor<T> Part(int index) => Engine.TensorPermute(Engine.Reshape(
            Engine.TensorSlice(x, new[] { 0, index, 0, 0 }, new[] { batch, 1, frames, bins }), new[] { batch, frames, bins }), new[] { 0, 2, 1 }).Contiguous();
        var share = Engine.Sigmoid(Part(0));
        var (sine, cosine) = (Engine.Tanh(Part(2)), Engine.Tanh(Part(1)));
        // The angle of (0, 0) is 0 but has no gradient (0 / 0): there, and only there, one is added to the cosine.
        var somewhere = Engine.TensorSign(Engine.TensorAdd(Engine.TensorAbs(sine), Engine.TensorAbs(cosine)));
        var turn = Engine.TensorAtan2(sine, Engine.TensorAdd(cosine, Engine.ScalarMinusTensor(NumOps.One, somewhere)));
        // Nothing comes back at the highest frequency.
        var silent = new Tensor<T>(new[] { batch, 1, frames });
        Tensor<T> Whole(Tensor<T> part) => Engine.TensorConcatenate(new[] { part, silent }, 1);
        var separated = Engine.ISTFT(
            Whole(Engine.TensorMultiply(Engine.TensorSlice(magnitude, new int[3], inner), share)),
            Whole(Engine.TensorAdd(Engine.TensorSlice(phase, new int[3], inner), turn)),
            _fftSize, _hopLength, _window, center: true, length: length);
        separated = Engine.Reshape(separated, new[] { batch, length });
        return length > samples ? Engine.TensorSlice(separated, new int[2], new[] { batch, samples }) : separated;
    }

    private Tensor<T> End(int end, Tensor<T> x)
        => DemucsOperations<T>.AddPerChannel(Engine.Conv2D(x, _ends[end], new[] { 1, 1 }, new[] { 0, 0 }, new[] { 1, 1 }), _endBiases[end]);

    private Tensor<T> Block(int block, Tensor<T> x, Tensor<T> condition, ref int shortcut)
    {
        int[] one = { 1, 1 };
        var y = Engine.Conv2D(Shifted(2 * block, x, condition), _kernels[2 * block], one, one, one);
        y = Engine.Conv2D(Shifted((2 * block) + 1, y, condition), _kernels[(2 * block) + 1], one, one, one);
        var (from, to) = Widths(block);
        if (from != to)
        {
            x = DemucsOperations<T>.AddPerChannel(Engine.Conv2D(x, _shortcuts[shortcut], one, new[] { 0, 0 }, one), _shortcutBiases[shortcut]);
            shortcut++;
        }

        return Engine.TensorAdd(x, y);
    }

    /// <summary>A normalization, the query's shift, and a leaky rectifier.</summary>
    private Tensor<T> Shifted(int site, Tensor<T> x, Tensor<T> condition)
    {
        var shift = DemucsOperations<T>.AddPerChannel(Engine.TensorMatMul(condition, Engine.TensorTranspose(_films[site])), _filmBiases[site]);
        shift = Engine.TensorBroadcastTo(Engine.Reshape(shift, new[] { x.Shape[0], x.Shape[1], 1, 1 }), x._shape);
        return Engine.LeakyReLU(Engine.TensorAdd(Normalized(site, x), shift), NumOps.FromDouble(Slope));
    }

    private Tensor<T> Normalized(int site, Tensor<T> x)
    {
        // A single value per channel has no statistics of its own.
        _norms[site].SetTrainingMode(IsTrainingMode && x.Length > x.Shape[1]);
        return _norms[site].Forward(x);
    }

    private Tensor<T> Pooled(Tensor<T> x, int across)
    {
        int batch = x.Shape[0], channels = x.Shape[1], frames = x.Shape[2] / across, bins = x.Shape[3] / 2;
        return Engine.ReduceMean(Engine.Reshape(x.Contiguous(), new[] { batch, channels, frames, across, bins, 2 }), new[] { 3, 5 }, keepDims: false);
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var norm in _norms) norm.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var norm in _norms) norm.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["FftSize"] = _fftSize.ToString(culture);
        metadata["HopLength"] = _hopLength.ToString(culture);
        metadata["Channels"] = string.Join(",", _channels.Select(c => c.ToString(culture)));
        metadata["ConditionSize"] = _conditionSize.ToString(culture);
        return metadata;
    }
}

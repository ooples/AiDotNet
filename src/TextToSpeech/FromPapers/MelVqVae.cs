using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>The sizes of a <see cref="MelVqVae{T}"/>.</summary>
internal sealed record MelVqVaeConfiguration
{
    public int MelChannels { get; init; } = 80;

    /// <summary>The width after the first of the two downsampling convolutions.</summary>
    public int TopWidth { get; init; } = 512;

    /// <summary>The width after the second one.</summary>
    public int BottomWidth { get; init; } = 1024;

    public int ResidualBlocks { get; init; } = 1;

    public int CodeWidth { get; init; } = 256;

    /// <summary>The codes that are trained.</summary>
    public int Codes { get; init; } = 8192;

    /// <summary>The codes that stay after training.</summary>
    public int KeptCodes { get; init; } = 1024;

    /// <summary>How much of the averaged weights a step keeps, or 0 to use the trained weights themselves.</summary>
    public double WeightAveraging { get; init; }
}

/// <summary>
/// A vector-quantized autoencoder of mel spectrograms with four frames per code (Tortoise, Betker 2023, arXiv:2305.07243,
/// App. B.1), whose codebook can be reduced to its most used codes (XTTS, arXiv:2406.04904, Sec. 2).
/// </summary>
/// <remarks>
/// The convolutions follow the autoencoder Tortoise names as its model (van den Oord et al. 2017, arXiv:1711.00937, Sec.
/// 4.1): two with stride 2 and kernel 4, then residual blocks of ReLU, kernel 3, ReLU, kernel 1; the decoder mirrors them.
/// The codebook isn't trained by gradients. Each code is the moving average of the vectors assigned to it (App. A.1 there).
/// </remarks>
internal sealed class MelVqVae<T>
{
    private const int FramesPerCode = 4;
    private const double SmallestCount = 1e-4;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;
    private readonly MelVqVaeConfiguration _c;
    private readonly Convolutions _trained;

    // Saved with the model but not trained by gradients.
    private readonly Convolutions? _averaged;
    private readonly BiasFreeLinearLayer<T>? _averagedSteps;
    private readonly BiasFreeLinearLayer<T> _codebook;
    private readonly BiasFreeLinearLayer<T> _counts;
    private readonly BiasFreeLinearLayer<T> _sums;
    private readonly BiasFreeLinearLayer<T> _kept;

    /// <param name="engine">The engine.</param>
    /// <param name="layers">Receives every layer, the codebook's included.</param>
    /// <param name="configuration">The sizes.</param>
    /// <param name="random">The stream of the starting codebook.</param>
    public MelVqVae(IEngine engine, List<LayerBase<T>> layers, MelVqVaeConfiguration configuration, Random random)
    {
        _engine = engine;
        _c = configuration;
        _trained = new Convolutions(engine, configuration);
        layers.AddRange(_trained.Layers);
        if (_c.WeightAveraging > 0)
        {
            _averaged = new Convolutions(engine, configuration);
            layers.AddRange(_averaged.Layers);
            for (int i = 0; i < _trained.Layers.Count; i++) _averaged.Layers[i].SetParameters(_trained.Layers[i].GetParameters());
            _averagedSteps = SpeechParameters<T>.Constant(layers, 1, 0.0);
        }

        _codebook = SpeechParameters<T>.Normal(layers, _c.Codes, _c.CodeWidth, 1.0 / Math.Sqrt(_c.CodeWidth), random);
        // One vector counted for every code, equal to the code itself.
        _counts = SpeechParameters<T>.Constant(layers, _c.Codes, 1.0);
        _sums = SpeechParameters<T>.Normal(layers, _c.Codes, _c.CodeWidth, 0.0, random);
        _sums.ReplaceOutputs(_engine.TensorAddScalar(SpeechParameters<T>.Read(_codebook), NumOps.Zero));
        _kept = SpeechParameters<T>.Constant(layers, _c.KeptCodes, -1.0);
    }

    /// <summary>The layers that gradients train.</summary>
    public IReadOnlyList<LayerBase<T>> TrainedLayers => _trained.Layers;

    /// <summary>The trained codes that were kept, in the order of their new numbers; null before <see cref="Keep"/>.</summary>
    public int[]? KeptCodes
    {
        get
        {
            var ids = SpeechParameters<T>.Read(_kept).Cast<double>().ToArray();
            return ids[0] < 0 ? null : Array.ConvertAll(ids, id => (int)Math.Round(id));
        }
    }

    /// <summary>The reconstruction loss plus the weighted commitment loss of a mel spectrogram <c>[frames, melChannels]</c>.</summary>
    /// <param name="mel">The spectrogram.</param>
    /// <param name="codes">Its codes from <see cref="Assign"/>.</param>
    /// <param name="commitmentWeight">The weight of the commitment loss.</param>
    /// <param name="averaged">Whether to use the averaged weights, if there are any, as after training.</param>
    public Tensor<T> Loss(Tensor<T> mel, int[] codes, double commitmentWeight, bool averaged = false)
    {
        var network = averaged ? Final : _trained;
        var input = Channels(mel);
        var vectors = network.Encode(input);
        var chosen = SpeechParameters<T>.Look(_engine, _codebook, codes);
        var difference = _engine.TensorSubtract(vectors, _engine.StopGradient(chosen));
        // The decoder reads the code; its gradient passes to the encoder unchanged.
        var passed = _engine.TensorAdd(vectors, _engine.StopGradient(_engine.TensorSubtract(chosen, vectors)));
        var error = _engine.TensorSubtract(network.Decode(passed), input);
        return _engine.TensorAdd(MeanSquare(error), _engine.TensorMultiplyScalar(MeanSquare(difference), NumOps.FromDouble(commitmentWeight)));
    }

    /// <summary>The nearest trained code of every group of four frames, and the vectors they stand for.</summary>
    /// <param name="mel">The spectrogram.</param>
    /// <param name="averaged">Whether to use the averaged weights, if there are any, as after training.</param>
    public (int[] Codes, Tensor<T> Vectors) Assign(Tensor<T> mel, bool averaged = false)
    {
        var vectors = (averaged ? Final : _trained).Encode(Channels(mel));
        return (Nearest(vectors, SpeechParameters<T>.Read(_codebook)), vectors);
    }

    /// <summary>The nearest kept code of every group of four frames, numbered from 0 to the number of kept codes.</summary>
    public int[] AssignKept(Tensor<T> mel)
    {
        var kept = KeptCodes ?? throw new InvalidOperationException("The codebook hasn't been reduced to its most used codes yet.");
        return Nearest(Final.Encode(Channels(mel)), SpeechParameters<T>.Look(_engine, _codebook, kept));
    }

    /// <summary>Moves the averaged weights towards the trained ones, after a step.</summary>
    /// <remarks>Until the average covers as many steps as its decay stands for, it is their plain mean. Without that, the random
    /// starting weights would weigh on it for thousands of steps.</remarks>
    public void AverageWeights()
    {
        if (_averaged is null || _averagedSteps is null) return;
        double steps = SpeechParameters<T>.Read(_averagedSteps).Cast<double>()[0], keep = Math.Min(_c.WeightAveraging, steps / (steps + 1.0));
        for (int i = 0; i < _trained.Layers.Count; i++)
        {
            var average = _engine.Multiply(_averaged.Layers[i].GetParameters(), NumOps.FromDouble(keep));
            _averaged.Layers[i].SetParameters(_engine.Add(average, _engine.Multiply(_trained.Layers[i].GetParameters(), NumOps.FromDouble(1.0 - keep))));
        }
        // The count is only needed until the plain mean ends.
        if (keep < _c.WeightAveraging) _averagedSteps.ReplaceOutputs(new Tensor<T>(new[] { NumOps.FromDouble(steps + 1.0) }, new[] { 1, 1 }));
    }

    /// <summary>Makes every code the moving average of the vectors assigned to it.</summary>
    public void UpdateCodebook(int[] codes, Tensor<T> vectors, double decay)
    {
        var assigned = new T[codes.Length * _c.Codes];
        for (int i = 0; i < assigned.Length; i++) assigned[i] = NumOps.Zero;
        for (int i = 0; i < codes.Length; i++) assigned[i * _c.Codes + codes[i]] = NumOps.One;
        var oneHot = new Tensor<T>(assigned, new[] { codes.Length, _c.Codes });
        var keep = NumOps.FromDouble(decay);
        var add = NumOps.FromDouble(1.0 - decay);
        var counts = _engine.TensorAdd(_engine.TensorMultiplyScalar(SpeechParameters<T>.Read(_counts), keep),
            _engine.TensorMultiplyScalar(_engine.ReduceSum(oneHot, new[] { 0 }, keepDims: true), add));
        var sums = _engine.TensorAdd(_engine.TensorMultiplyScalar(SpeechParameters<T>.Read(_sums), keep),
            _engine.TensorMultiplyScalar(_engine.TensorMatMul(_engine.TensorPermute(oneHot, new[] { 1, 0 }), vectors), add));
        // The count and the sum of a code nobody uses shrink together, so the code stays. Before they vanish, both are set
        // to the smallest count times the code.
        var isSmall = Array.ConvertAll(counts.Cast<double>().ToArray(), count => count < SmallestCount ? NumOps.One : NumOps.Zero);
        var small = new Tensor<T>(isSmall, new[] { 1, _c.Codes });
        var smallest = NumOps.FromDouble(SmallestCount);
        counts = Choose(small, _engine.TensorMultiplyScalar(small, smallest), counts);
        var smallRows = Rows(small);
        sums = Choose(smallRows, _engine.TensorMultiplyScalar(SpeechParameters<T>.Read(_codebook), smallest), sums);
        var codebook = _engine.TensorDivide(sums, Rows(counts));
        _counts.ReplaceOutputs(counts);
        _sums.ReplaceOutputs(sums);
        _codebook.ReplaceOutputs(codebook);
    }

    /// <summary>Keeps the codes with the largest <paramref name="uses"/>; the most used one becomes code 0.</summary>
    public void Keep(IReadOnlyList<long> uses)
    {
        if (uses.Count != _c.Codes) throw new ArgumentException($"Expected {_c.Codes} counts, got {uses.Count}.", nameof(uses));
        var ids = Enumerable.Range(0, _c.Codes).OrderByDescending(code => uses[code]).ThenBy(code => code).Take(_c.KeptCodes).ToArray();
        _kept.ReplaceOutputs(new Tensor<T>(Array.ConvertAll(ids, id => NumOps.FromDouble(id)), new[] { 1, _c.KeptCodes }));
    }

    // mask * a + (1 - mask) * b
    private Tensor<T> Choose(Tensor<T> mask, Tensor<T> a, Tensor<T> b) => _engine.TensorAdd(_engine.TensorMultiply(mask, a),
        _engine.TensorMultiply(_engine.TensorAddScalar(_engine.TensorNegate(mask), NumOps.One), b));

    // [1, codes] repeated to [codes, codeWidth].
    private Tensor<T> Rows(Tensor<T> perCode) =>
        _engine.TensorBroadcastTo(_engine.Reshape(perCode, new[] { _c.Codes, 1 }), new[] { _c.Codes, _c.CodeWidth });

    // [frames, melChannels] to [1, melChannels, frames], without the last frames that don't fill a code.
    private Tensor<T> Channels(Tensor<T> mel)
    {
        if (mel.Rank != 2 || mel.Shape[1] != _c.MelChannels)
            throw new ArgumentException($"Expected a mel spectrogram [frames, {_c.MelChannels}], got [{string.Join(", ", mel.Shape.ToArray())}].", nameof(mel));
        int frames = mel.Shape[0] / FramesPerCode * FramesPerCode;
        if (frames == 0)
            throw new ArgumentException($"The recording has {mel.Shape[0]} mel frames; a code needs {FramesPerCode}.", nameof(mel));
        var whole = frames == mel.Shape[0] ? mel : _engine.TensorSlice(mel, new[] { 0, 0 }, new[] { frames, _c.MelChannels });
        return _engine.Reshape(_engine.TensorPermute(whole, new[] { 1, 0 }), new[] { 1, _c.MelChannels, frames });
    }

    // The row of the table closest to each vector. |v|² is the same for every row, so it is left out.
    private int[] Nearest(Tensor<T> vectors, Tensor<T> table)
    {
        var squares = _engine.TensorPermute(_engine.ReduceSum(_engine.TensorMultiply(table, table), new[] { 1 }, keepDims: true), new[] { 1, 0 });
        var products = _engine.TensorMatMul(vectors, _engine.TensorPermute(table, new[] { 1, 0 }));
        var distances = _engine.TensorSubtract(_engine.TensorBroadcastTo(squares, products.Shape.ToArray()),
            _engine.TensorMultiplyScalar(products, NumOps.FromDouble(2.0)));
        return _engine.TensorArgMin(distances, 1).ToArray();
    }

    private Tensor<T> MeanSquare(Tensor<T> x) =>
        _engine.TensorMultiplyScalar(_engine.ReduceSum(_engine.TensorMultiply(x, x), null), NumOps.FromDouble(1.0 / x.Length));

    // The weights that are used after training.
    private Convolutions Final => _averaged ?? _trained;

    // The encoder's and decoder's convolutions.
    private sealed class Convolutions
    {
        private readonly IEngine _engine;
        private readonly MelVqVaeConfiguration _c;
        private readonly List<LayerBase<T>> _layers = new();
        private readonly Conv1DLayer<T> _downFirst;
        private readonly Conv1DLayer<T> _downSecond;
        private readonly Conv1DLayer<T> _toCode;
        private readonly Conv1DLayer<T> _fromCode;
        private readonly Conv1DTransposeLayer<T> _upFirst;
        private readonly Conv1DTransposeLayer<T> _upSecond;
        private readonly List<(Conv1DLayer<T> Wide, Conv1DLayer<T> Narrow)> _encoderBlocks = new();
        private readonly List<(Conv1DLayer<T> Wide, Conv1DLayer<T> Narrow)> _decoderBlocks = new();

        public Convolutions(IEngine engine, MelVqVaeConfiguration configuration)
        {
            _engine = engine;
            _c = configuration;
            _downFirst = Add(new Conv1DLayer<T>(_c.MelChannels, _c.TopWidth, 4, 1, 2, 1));
            _downSecond = Add(new Conv1DLayer<T>(_c.TopWidth, _c.BottomWidth, 4, 1, 2, 1));
            AddBlocks(_encoderBlocks);
            _toCode = Add(new Conv1DLayer<T>(_c.BottomWidth, _c.CodeWidth, 1, 1, 1, 0));
            _fromCode = Add(new Conv1DLayer<T>(_c.CodeWidth, _c.BottomWidth, 1, 1, 1, 0));
            AddBlocks(_decoderBlocks);
            _upFirst = Add(new Conv1DTransposeLayer<T>(inputChannels: _c.BottomWidth, outputChannels: _c.TopWidth, kernelSize: 4, stride: 2, padding: 1));
            _upSecond = Add(new Conv1DTransposeLayer<T>(inputChannels: _c.TopWidth, outputChannels: _c.MelChannels, kernelSize: 4, stride: 2, padding: 1));
        }

        public IReadOnlyList<LayerBase<T>> Layers => _layers;

        // [1, melChannels, frames] to [codes, codeWidth].
        public Tensor<T> Encode(Tensor<T> x)
        {
            x = _downSecond.Forward(_engine.ReLU(_downFirst.Forward(x)));
            foreach (var block in _encoderBlocks) x = Residual(block, x);
            var y = _toCode.Forward(_engine.ReLU(x));
            return _engine.TensorPermute(_engine.Reshape(y, new[] { _c.CodeWidth, y.Shape[2] }), new[] { 1, 0 });
        }

        // [codes, codeWidth] to [1, melChannels, frames].
        public Tensor<T> Decode(Tensor<T> vectors)
        {
            int count = vectors.Shape[0];
            var x = _fromCode.Forward(_engine.Reshape(_engine.TensorPermute(vectors, new[] { 1, 0 }), new[] { 1, _c.CodeWidth, count }));
            foreach (var block in _decoderBlocks) x = Residual(block, x);
            return _upSecond.Forward(_engine.ReLU(_upFirst.Forward(_engine.ReLU(x))));
        }

        private Tensor<T> Residual((Conv1DLayer<T> Wide, Conv1DLayer<T> Narrow) block, Tensor<T> x) =>
            _engine.TensorAdd(x, block.Narrow.Forward(_engine.ReLU(block.Wide.Forward(_engine.ReLU(x)))));

        private void AddBlocks(List<(Conv1DLayer<T>, Conv1DLayer<T>)> blocks)
        {
            for (int i = 0; i < _c.ResidualBlocks; i++)
                blocks.Add((Add(new Conv1DLayer<T>(_c.BottomWidth, _c.BottomWidth, 3, 1, 1, 1)), Add(new Conv1DLayer<T>(_c.BottomWidth, _c.BottomWidth, 1, 1, 1, 0))));
        }

        private TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            _layers.Add(layer);
            return layer;
        }
    }
}

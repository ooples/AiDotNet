using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Training;

namespace AiDotNet.Audio.Foundations;

/// <summary>The self-distillation settings of data2vec 2.0 (Baevski et al. 2023, Table 9, Base Librispeech).</summary>
internal sealed record Data2Vec2PretrainingConfiguration
{
    /// <summary>The share of the frames that spans cover before overlaps, and a span's frames.</summary>
    public double MaskProbability { get; init; } = 0.5;
    public int MaskSpan { get; init; } = 5;

    /// <summary>Differently masked copies of every clip.</summary>
    public int Copies { get; init; } = 8;

    /// <summary>The last blocks whose feed-forward outputs the teacher averages.</summary>
    public int TopLayers { get; init; } = 8;

    /// <summary>The teacher's decay at the start and after <see cref="DecaySteps"/> updates.</summary>
    public double Decay { get; init; } = 0.999;
    public double FinalDecay { get; init; } = 0.99999;
    public int DecaySteps { get; init; } = 75000;

    public int DecoderWidth { get; init; } = 384;
    public int DecoderLayers { get; init; } = 4;
    public int DecoderKernel { get; init; } = 7;
    public int DecoderGroups { get; init; } = 16;
    public double DecoderDropout { get; init; } = 0.1;

    /// <summary>Standard deviation of the noise the decoder reads in place of a masked frame.</summary>
    public double NoiseDeviation { get; init; } = 0.01;
}

/// <summary>
/// data2vec 2.0's training without labels (Baevski et al. 2023, Sec. 3): the student encodes only the frames that several masks leave
/// visible, a small convolutional decoder fills in the rest, and the result should equal what the teacher, a moving average of the student,
/// makes of the whole clip.
/// </summary>
/// <remarks>
/// <para>Follows fairseq's <c>data2vec_multi</c>. The decoder's layers belong to the owner; the teacher is no part of the model. It starts as
/// a copy of the student at the first training step, also after a model was loaded or copied.</para>
/// </remarks>
internal sealed class Data2Vec2Pretraining<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly Wav2Vec2Network<T> _student;
    private readonly List<LayerBase<T>> _studentLayers;
    private readonly int _width;
    private Wav2Vec2Network<T>? _teacher;
    private List<LayerBase<T>> _teacherLayers = new();

    /// <summary>Creates the decoder and adds its layers to <paramref name="layers"/>, which already hold the student's.</summary>
    public Data2Vec2Pretraining(IEngine engine, List<LayerBase<T>> layers, Data2Vec2PretrainingConfiguration configuration, Wav2Vec2Network<T> student)
    {
        var c = configuration;
        if (!(c.MaskProbability > 0 && c.MaskProbability < 1)) throw new ArgumentException("The masked share must lie between 0 and 1.", nameof(configuration));
        if (c.MaskSpan <= 0 || c.Copies <= 0 || c.TopLayers <= 0 || c.DecaySteps <= 0) throw new ArgumentException("Spans, copies, layers and steps must be positive.", nameof(configuration));
        if (!(c.Decay >= 0 && c.Decay <= 1 && c.FinalDecay >= 0 && c.FinalDecay <= 1)) throw new ArgumentException("The teacher's decay must lie in [0, 1].", nameof(configuration));
        if (c.DecoderLayers <= 0) throw new ArgumentException("The decoder needs a layer.", nameof(configuration));
        _constructionEngine = engine;
        _student = student;
        _studentLayers = new List<LayerBase<T>>(layers);
        _width = student.Configuration.HiddenSize;
        Configuration = configuration;
        for (int i = 0; i < c.DecoderLayers; i++)
        {
            var layer = new AiDotNet.NeuralNetworks.Layers.GroupedConv1DLayer<T>(i == 0 ? _width : c.DecoderWidth, c.DecoderWidth, c.DecoderKernel, c.DecoderGroups, c.DecoderKernel / 2);
            layers.Add(layer);
            Decoder.Add(layer);
        }

        Projection = new DenseLayer<T>(_width, (IActivationFunction<T>)new IdentityActivation<T>());
        layers.Add(Projection);
    }

    public Data2Vec2PretrainingConfiguration Configuration { get; }
    public List<AiDotNet.NeuralNetworks.Layers.GroupedConv1DLayer<T>> Decoder { get; } = new();
    public DenseLayer<T> Projection { get; }

    /// <summary>Training steps so far, which set the teacher's decay.</summary>
    public int Updates { get; private set; }

    /// <summary>The decoder's projection as PyTorch starts it, U(±1/√in).</summary>
    public void Initialize(Random random)
    {
        double bound = 1 / Math.Sqrt(Configuration.DecoderWidth);
        double Even() => bound * ((2 * random.NextDouble()) - 1);
        AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(_engine, Projection, Configuration.DecoderWidth, _width, Even, Even);
        ForgetTeacher();
    }

    /// <summary>The next step starts with a new copy of the student as its teacher.</summary>
    public void ForgetTeacher()
    {
        _teacher = null;
        _teacherLayers = new List<LayerBase<T>>();
        Updates = 0;
    }

    /// <summary>
    /// The masks of a step, <c>[B · copies, L]</c>: random spans as fairseq draws them, with as many masked frames in every row as in the one
    /// that has the fewest.
    /// </summary>
    public bool[,] DrawMasks(int batch, int length, Random random)
    {
        if (length < 2) throw new ArgumentException("A clip needs at least two frames, one to hide and one to see.", nameof(length));
        int rows = batch * Configuration.Copies;
        var drawn = new bool[rows][];
        for (int r = 0; r < rows; r++)
        {
            int spans = Math.Max(1, (int)((Configuration.MaskProbability * length / Configuration.MaskSpan) + random.NextDouble()));
            drawn[r] = Wav2Vec2Network<T>.DrawSpans(length, Math.Min(spans, length - 1), Configuration.MaskSpan, random);
        }

        int fewest = drawn.Min(row => row.Count(m => m));
        var masks = new bool[rows, length];
        for (int r = 0; r < rows; r++)
        {
            var hidden = Enumerable.Range(0, length).Where(t => drawn[r][t]).ToList();
            while (hidden.Count > fewest) hidden.RemoveAt(random.Next(hidden.Count));
            foreach (int t in hidden) masks[r, t] = true;
        }

        return masks;
    }

    /// <summary>
    /// The loss of waveforms under <paramref name="masks"/>: the squared error between prediction and target in the masked frames, summed over
    /// the features, divided by √features and averaged over the frames.
    /// </summary>
    public Tensor<T> Loss(Tensor<T> waveforms, bool[,] masks, bool training, Random random)
    {
        int rows = masks.GetLength(0), length = masks.GetLength(1);
        var local = _student.LocalFeatures(waveforms);
        int batch = local.Shape[0], copies = rows / batch;
        var targets = Targets(_engine.StopGradient(local));
        var predicted = Decode(_student.Contextualize(local, masks, training, random), masks, training, random);

        var values = new double[rows * length];
        int masked = 0;
        for (int r = 0; r < rows; r++)
            for (int t = 0; t < length; t++)
                if (masks[r, t])
                {
                    values[(r * length) + t] = 1;
                    masked++;
                }

        var weights = _engine.TensorBroadcastTo(new Tensor<double>(values, new[] { rows, length, 1 }).Cast<T>(), new[] { rows, length, _width });
        var error = _engine.TensorSubtract(predicted, Wav2Vec2Network<T>.Copies(_engine, targets, copies));
        var squares = _engine.ReduceSum(_engine.TensorMultiply(_engine.TensorMultiply(error, error), weights), new[] { 0, 1, 2 }, keepDims: false);
        return _engine.TensorMultiplyScalar(squares, NumOps.FromDouble(1 / (Math.Sqrt(_width) * masked)));
    }

    /// <summary>
    /// The mean over the teacher's last blocks of their feed-forward outputs, each feature normalized over the clip's frames, <c>[B, L, H]</c>.
    /// </summary>
    private Tensor<T> Targets(Tensor<T> local)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var outputs = new List<Tensor<T>>();
        Teacher().Contextualize(local, null, training: false, new Random(0), outputs);
        int from = Math.Max(0, outputs.Count - Configuration.TopLayers), length = local.Shape[1];
        Tensor<T>? sum = null;
        for (int i = from; i < outputs.Count; i++)
        {
            Tensor<T> Wide(Tensor<T> x) => _engine.TensorBroadcastTo(x, outputs[i]._shape);
            var centered = _engine.TensorSubtract(outputs[i], Wide(_engine.ReduceMean(outputs[i], new[] { 1 }, keepDims: true)));
            var variance = _engine.ReduceMean(_engine.TensorMultiply(centered, centered), new[] { 1 }, keepDims: true);
            var normal = _engine.TensorDivide(centered, Wide(_engine.TensorSqrt(_engine.TensorAddScalar(variance, NumOps.FromDouble(1e-5)))));
            sum = sum is null ? normal : _engine.TensorAdd(sum, normal);
        }

        return _engine.TensorMultiplyScalar(sum ?? throw new InvalidOperationException("The teacher has no block."), NumOps.FromDouble(1.0 / (outputs.Count - from)));
    }

    /// <summary>The decoder's prediction for every frame from the encoded visible ones, <c>[B · copies, L, H]</c>.</summary>
    private Tensor<T> Decode(Tensor<T> visible, bool[,] masks, bool training, Random random)
    {
        var c = Configuration;
        int rows = masks.GetLength(0), length = masks.GetLength(1), kept = visible.Shape[1], hidden = length - kept;
        visible = _student.Drop(visible, c.DecoderDropout, training, random);
        var noise = _engine.TensorMultiplyScalar(CompiledStepRandom<T>.StandardNormal(new[] { rows * hidden, _width }, random), NumOps.FromDouble(c.NoiseDeviation));
        var parts = _engine.TensorConcatenate(new[] { _engine.Reshape(visible, new[] { rows * kept, _width }), noise }, 0);
        var places = new int[rows * length];
        for (int r = 0, seen = 0, unseen = rows * kept; r < rows; r++)
            for (int t = 0; t < length; t++) places[(r * length) + t] = masks[r, t] ? unseen++ : seen++;
        var x = _engine.Reshape(_engine.TensorGather(parts, new Tensor<int>(new[] { places.Length }, new Vector<int>(places)), axis: 0), new[] { rows, length, _width });

        x = _engine.TensorPermute(x, new[] { 0, 2, 1 }).Contiguous();
        foreach (var layer in Decoder)
        {
            var y = layer.Forward(x);
            // An even kernel gives one frame too many.
            if (y.Shape[2] > length) y = _engine.TensorSlice(y, new[] { 0, 0, 0 }, new[] { rows, c.DecoderWidth, length });
            y = ActivationHelper.ExactGelu(_student.NormalizeLastAxis(_engine.TensorPermute(y, new[] { 0, 2, 1 }).Contiguous()), _engine);
            y = _engine.TensorPermute(y, new[] { 0, 2, 1 }).Contiguous();
            x = x.Shape[1] == y.Shape[1] ? _engine.TensorAdd(y, x) : y;
        }

        return _student.Dense(Projection, _engine.TensorPermute(x, new[] { 0, 2, 1 }).Contiguous());
    }

    /// <summary>Moves the teacher toward the student after an update of the student.</summary>
    public void AfterUpdate()
    {
        Updates++;
        var c = Configuration;
        double decay = Updates >= c.DecaySteps ? c.FinalDecay : c.FinalDecay - ((c.FinalDecay - c.Decay) * (1 - ((double)Updates / c.DecaySteps)));
        Teacher();
        Blend(decay);
    }

    private Wav2Vec2Network<T> Teacher()
    {
        if (_teacher is not null) return _teacher;
        // The teacher is built lazily during training, potentially on another model's
        // construction thread. Keep the same fixed initialization used before copying
        // the student, and leave the caller's generator and deferred model seed untouched.
        var enclosing = LayerInitializationSeedScope.CaptureScope();
        LayerInitializationSeedScope.ResumeSequence(new Random(0));
        try
        {
            _teacher = new Wav2Vec2Network<T>(_constructionEngine, _teacherLayers, _student.Configuration);
            _teacher.InitializeLikeReference(new Random(0));
            Blend(0);
            return _teacher;
        }
        finally
        {
            LayerInitializationSeedScope.RestoreScope(enclosing);
        }
    }

    // teacher = decay · teacher + (1 − decay) · student. The features before the encoder are the student's own, so the teacher has none to follow.
    private void Blend(double decay)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        for (int l = _student.FirstEncoderLayer; l < _studentLayers.Count; l++)
        {
            var from = _studentLayers[l].GetTrainableParameters();
            var to = _teacherLayers[l].GetTrainableParameters();
            for (int p = 0; p < to.Count; p++)
            {
                var next = decay == 0 ? from[p]
                    : _engine.TensorAdd(_engine.TensorMultiplyScalar(to[p], NumOps.FromDouble(decay)), _engine.TensorMultiplyScalar(from[p], NumOps.FromDouble(1 - decay)));
                next.AsSpan().CopyTo(to[p].AsWritableSpan());
                _engine.InvalidatePersistentTensor(to[p]);
            }
        }
    }
}

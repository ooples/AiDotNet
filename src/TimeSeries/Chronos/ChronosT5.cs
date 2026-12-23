using System.IO;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.TextToSpeech.CodecBased;
using Newtonsoft.Json.Linq;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Chronos's <c>MeanScaleUniformBins</c> tokenizer (Ansari et al. 2024, §3.1; the official <c>chronos.chronos</c>):
/// a series is divided by the mean absolute value of its observed context, and each scaled value becomes the token of
/// its bin among NumTokens − 3 uniformly spaced centers on [LowLimit, HighLimit] (edges midway between centers), after
/// the PAD (0) and EOS (1) tokens. Missing values become PAD and are masked; an EOS token ends each sequence. As in the
/// reference, values are tokenized in single precision.
/// </summary>
internal sealed class ChronosTokenizer
{
    public const int SpecialTokens = 2;
    public const int PadTokenId = 0;
    public const int EosTokenId = 1;

    private readonly int _numTokens;
    private readonly int _contextLength;

    /// <summary>The bin centers (torch.linspace in single precision).</summary>
    public float[] Centers { get; }

    /// <summary>The bin edges: −1e20, the midpoints of successive centers, and 1e20.</summary>
    public float[] Boundaries { get; }

    public ChronosTokenizer(int numTokens, double lowLimit, double highLimit, int contextLength)
    {
        _numTokens = numTokens;
        _contextLength = contextLength;
        int count = numTokens - SpecialTokens - 1;
        // torch.linspace's CPU kernel: step = (end − start) / (steps − 1); the first half counts up from start, the
        // second down from end, all in the tensor's precision.
        float start = (float)lowLimit, end = (float)highLimit;
        float step = count > 1 ? (end - start) / (count - 1) : 0f;
        int halfway = count / 2;
        Centers = new float[count];
        for (int i = 0; i < count; i++) Centers[i] = i < halfway ? start + step * i : end - step * (count - i - 1);
        Boundaries = new float[count + 1];
        Boundaries[0] = -1e20f;
        for (int i = 1; i < count; i++) Boundaries[i] = (Centers[i] + Centers[i - 1]) / 2f;
        Boundaries[count] = 1e20f;
    }

    /// <summary>
    /// The context's tokens followed by EOS, their mask (false where a value is missing) and the mean scale, from the
    /// last ContextLength values (<c>context_input_transform</c>).
    /// </summary>
    /// <remarks>The scale is the mean absolute observed value (1 when that is not positive), accumulated in double
    /// precision and rounded to single, where the reference sums in single precision; the two agree to rounding.</remarks>
    public (int[] Ids, bool[] Mask, float Scale) Context(IReadOnlyList<double> context)
    {
        int length = Math.Min(context.Count, _contextLength), offset = context.Count - length;
        double sum = 0;
        int observed = 0;
        for (int i = 0; i < length; i++)
        {
            float v = (float)context[offset + i];
            if (float.IsNaN(v)) continue;
            sum += Math.Abs(v);
            observed++;
        }
        float scale = observed > 0 ? (float)sum / observed : float.NaN;
        if (!(scale > 0)) scale = 1f;
        var values = new double[length];
        for (int i = 0; i < length; i++) values[i] = context[offset + i];
        var (ids, mask) = Tokens(values, scale);
        return (ids, mask, scale);
    }

    /// <summary>The future values' tokens followed by EOS, and their mask, on the context's scale
    /// (<c>label_input_transform</c>).</summary>
    public (int[] Ids, bool[] Mask) Label(IReadOnlyList<double> label, float scale) => Tokens(label, scale);

    private (int[] Ids, bool[] Mask) Tokens(IReadOnlyList<double> values, float scale)
    {
        var ids = new int[values.Count + 1];
        var mask = new bool[values.Count + 1];
        for (int i = 0; i < values.Count; i++)
        {
            float v = (float)values[i];
            if (float.IsNaN(v))
            {
                ids[i] = PadTokenId;
                continue;
            }
            mask[i] = true;
            float scaled = v / scale;
            // torch.bucketize(right=True): the number of edges at or below the value.
            int lo = 0, hi = Boundaries.Length;
            while (lo < hi)
            {
                int mid = (lo + hi) / 2;
                if (Boundaries[mid] <= scaled) lo = mid + 1;
                else hi = mid;
            }
            ids[i] = Math.Max(0, Math.Min(lo + SpecialTokens, _numTokens - 1));
        }
        ids[values.Count] = EosTokenId;
        mask[values.Count] = true;
        return (ids, mask);
    }

    /// <summary>The value of a sampled token on the given scale (<c>output_transform</c>).</summary>
    public double Value(int token, float scale)
    {
        int index = Math.Max(0, Math.Min(token - SpecialTokens - 1, Centers.Length - 1));
        return Centers[index] * scale;
    }
}

/// <summary>
/// Chronos-T5: the tokenizer, a T5 encoder-decoder over its tokens, the cross-entropy objective, sampled forecasts
/// and training on a series. Both Chronos models (<see cref="ChronosFoundationModel{T}"/> and
/// <c>Finance.Forecasting.Foundation.Chronos</c>) are built on it.
/// </summary>
internal sealed class ChronosT5<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;
    private readonly List<LayerBase<T>> _layers;

    /// <summary>The model's own copy of the settings it was built with; do not modify it.</summary>
    public ChronosT5Settings Settings { get; }
    public ChronosTokenizer Tokenizer { get; }
    public T5Seq2Seq<T> Network { get; }

    /// <summary>Builds the network into <paramref name="layers"/> from a copy of <paramref name="settings"/>.</summary>
    public ChronosT5(IEngine engine, List<LayerBase<T>> layers, ChronosT5Settings settings, double dropoutRate)
    {
        var own = new ChronosT5Settings(settings);
        own.Validate();
        if (!(dropoutRate >= 0 && dropoutRate < 1)) throw new ArgumentException("DropoutRate must be in [0, 1).", nameof(dropoutRate));
        _engine = engine;
        _layers = layers;
        PassMemoryBytes = engine.SupportsGpu ? 8L << 30 : 1L << 30;
        Settings = own;
        Tokenizer = new ChronosTokenizer(own.NumTokens, own.LowLimit, own.HighLimit, own.ContextLength);
        // T5 v1.0 (ReLU feed-forward, tied embeddings), with the vocabulary resized to the token count and the pad token
        // as the decoder start.
        Network = new T5Seq2Seq<T>(engine, layers, new T5Configuration(own.NumTokens, own.ModelDim, own.FeedForwardDim,
            own.KeyValueDim, own.NumHeads, own.NumLayers, own.NumLayers, own.RelativeAttentionBuckets,
            own.RelativeAttentionMaxDistance, dropoutRate, LayerNormEpsilon: 1e-6,
            DecoderStartTokenId: ChronosTokenizer.PadTokenId, EndTokenId: ChronosTokenizer.EosTokenId, GatedGelu: false,
            TieWordEmbeddings: true, PadTokenId: ChronosTokenizer.PadTokenId));
    }

    /// <summary>The official training's random initialization: Hugging Face's T5 initialization with
    /// <c>initializer_factor</c> 0.05 (train.py: "the default initializer_factor (1.0) in transformers is too large").</summary>
    public void InitializeLikeReference(Random random) => Network.InitializeLikeHuggingFace(random, factor: 0.05);

    /// <summary>Loads a Hugging Face <c>T5ForConditionalGeneration</c> state dict (a released Chronos-T5 checkpoint).</summary>
    public void LoadTorchWeights(Func<string, int[], double[]> read) => Network.LoadHuggingFaceWeights(read);

    /// <summary>Loads a released checkpoint's <c>model.safetensors</c>, checking every tensor's shape.</summary>
    public void LoadPretrainedWeights(string path)
    {
        if (string.IsNullOrWhiteSpace(path)) throw new ArgumentException("The checkpoint path is empty.", nameof(path));
        using var file = AiDotNet.ModelLoading.TorchCheckpointFile.Open(path, strictAxes: true);
        Network.LoadHuggingFaceWeights(file);
    }

    /// <summary>
    /// Reads a released checkpoint's <c>config.json</c>: the T5 sizes, its <c>chronos_config</c> and the dropout rate. The
    /// training settings keep their defaults.
    /// </summary>
    public static (ChronosT5Settings Settings, double DropoutRate) ReadConfiguration(string configJson)
    {
        var root = JObject.Parse(configJson);
        var chronos = root["chronos_config"] as JObject ?? throw new InvalidDataException("Not a Chronos config: no chronos_config.");
        if ((string?)chronos["model_type"] != "seq2seq" || (string?)chronos["tokenizer_class"] != "MeanScaleUniformBins")
            throw new InvalidDataException("Only seq2seq Chronos-T5 models with the MeanScaleUniformBins tokenizer are supported.");
        if ((int?)chronos["n_special_tokens"] != ChronosTokenizer.SpecialTokens || (int?)chronos["pad_token_id"] != ChronosTokenizer.PadTokenId
            || (int?)chronos["eos_token_id"] != ChronosTokenizer.EosTokenId || (bool?)chronos["use_eos_token"] != true)
            throw new InvalidDataException("Only the released special tokens (PAD 0, EOS 1, appended EOS) are supported.");
        if ((string?)root["feed_forward_proj"] is { } projection && projection != "relu")
            throw new InvalidDataException($"Only the ReLU feed-forward of T5 v1.0 is supported, not '{projection}'.");
        int layers = Required<int>(root, "num_layers");
        if (root["num_decoder_layers"] is { Type: not JTokenType.Null } decoderLayers && (int)decoderLayers != layers)
            throw new InvalidDataException("Encoder and decoder depths differ.");
        var kwargs = chronos["tokenizer_kwargs"] as JObject;
        var settings = new ChronosT5Settings
        {
            ContextLength = Required<int>(chronos, "context_length"),
            PredictionLength = Required<int>(chronos, "prediction_length"),
            NumTokens = Required<int>(chronos, "n_tokens"),
            LowLimit = (double?)kwargs?["low_limit"] ?? -15.0,
            HighLimit = (double?)kwargs?["high_limit"] ?? 15.0,
            ModelDim = Required<int>(root, "d_model"),
            FeedForwardDim = Required<int>(root, "d_ff"),
            KeyValueDim = Required<int>(root, "d_kv"),
            NumHeads = Required<int>(root, "num_heads"),
            NumLayers = layers,
            RelativeAttentionBuckets = (int?)root["relative_attention_num_buckets"] ?? 32,
            RelativeAttentionMaxDistance = (int?)root["relative_attention_max_distance"] ?? 128,
            NumSamples = Required<int>(chronos, "num_samples"),
            Temperature = Required<double>(chronos, "temperature"),
            TopK = Required<int>(chronos, "top_k"),
            TopP = Required<double>(chronos, "top_p"),
        };
        return (settings, (double?)root["dropout_rate"] ?? 0.1);
    }

    private static TValue Required<TValue>(JObject config, string name) where TValue : struct
        => config[name] is { Type: not JTokenType.Null } token
            ? token.ToObject<TValue>()
            : throw new InvalidDataException($"The Chronos config has no {name}.");

    private static Tensor<T> Ids(int[] ids)
    {
        var tensor = new Tensor<T>(new[] { ids.Length });
        for (int i = 0; i < ids.Length; i++) tensor[i] = NumOps.FromDouble(ids[i]);
        return tensor;
    }

    /// <summary>
    /// The cross-entropy of the future values' tokens (and EOS) given the context (§3.2), as the official training
    /// computes it with <c>T5ForConditionalGeneration(labels=...)</c>: missing future values are ignored (−100) and
    /// missing context values masked. <paramref name="counted"/> is the number of tokens the mean is over.
    /// </summary>
    public Tensor<T> Loss(IReadOnlyList<double> context, IReadOnlyList<double> future, bool training, Random random, out int counted)
    {
        var (ids, mask, scale) = Tokenizer.Context(context);
        var (labelIds, labelMask) = Tokenizer.Label(future, scale);
        counted = 0;
        for (int i = 0; i < labelIds.Length; i++)
        {
            if (labelMask[i]) counted++;
            else labelIds[i] = -100;
        }
        return Network.Loss(Ids(ids), labelIds, training, random, inputMask: mask);
    }

    /// <summary>
    /// The loss of a batch of windows as <c>T5ForConditionalGeneration</c> computes it on the batch: the mean
    /// cross-entropy over every counted label token of every window (so a window weighs by its counted tokens).
    /// </summary>
    public Tensor<T> BatchLoss(IReadOnlyList<(double[] Context, double[] Future)> windows, bool training, Random random)
    {
        if (windows.Count == 0) throw new ArgumentException("The batch is empty.", nameof(windows));
        if (windows.Count == 1)
            return Loss(windows[0].Context, windows[0].Future, training, random, out _);

        var examples = new List<(int[] InputIds, bool[]? InputMask, int[] Labels)>(windows.Count);
        foreach (var (context, future) in windows)
        {
            var (ids, mask, scale) = Tokenizer.Context(context);
            var (labelIds, labelMask) = Tokenizer.Label(future, scale);
            for (int i = 0; i < labelIds.Length; i++)
            {
                if (!labelMask[i]) labelIds[i] = -100;
            }
            examples.Add((ids, mask, labelIds));
        }
        return Network.BatchLoss(examples, training, random);
    }

    /// <summary>The memory one forward and backward pass may record before a batch is split into several (see
    /// <see cref="WindowsPerPass"/>): 1 GB on the CPU, where a larger pass is no faster per window, and 8 GB on a GPU,
    /// where it is.</summary>
    internal long PassMemoryBytes { get; set; }

    /// <summary>
    /// How many windows of <paramref name="settings"/>'s sizes one pass can record within <paramref name="passBytes"/>,
    /// at least one. The recorded activations are dominated by the encoder's attention: every layer keeps about six
    /// arrays of heads x tokens x tokens (scores, biased scores, probabilities, dropout mask and what they produce), so
    /// a window of the default sizes takes about 0.6 GB in single precision.
    /// </summary>
    internal static int WindowsPerPass(ChronosT5Settings settings, long passBytes)
    {
        double encoder = settings.ContextLength + 1, decoder = settings.PredictionLength + 1;
        double inner = (double)settings.NumHeads * settings.KeyValueDim;
        double attention = 6.0 * settings.NumHeads * (encoder * encoder + decoder * decoder + decoder * encoder);
        double states = (encoder + 2 * decoder) * (10.0 * settings.ModelDim + 8.0 * inner + 5.0 * settings.FeedForwardDim);
        double elements = settings.NumLayers * (attention + states) + 3.0 * decoder * settings.NumTokens;
        double windows = passBytes / (elements * System.Runtime.CompilerServices.Unsafe.SizeOf<T>());
        return (int)Math.Max(1, Math.Min(int.MaxValue, Math.Floor(windows)));
    }

    /// <summary>
    /// One optimizer step on <see cref="BatchLoss"/> of <paramref name="windows"/>. A batch larger than
    /// <see cref="WindowsPerPass"/> is differentiated a few windows at a time and the gradients are added up, so the
    /// memory does not grow with the batch; every pass counts by its label tokens, so the gradient is the batch's own.
    /// (The official recipe spreads its batch of 256 over eight GPUs.)
    /// </summary>
    public T TrainStep(IReadOnlyList<Tensor<T>> parameters, IReadOnlyList<(double[] Context, double[] Future)> windows,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer, Random random,
        Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>>? onGradients = null)
    {
        var passes = Passes(windows);
        if (passes.Count == 1)
            return Training.TapeTrainingStepper<T>.EagerObjectiveStep(parameters,
                () => BatchLoss(windows, training: true, random), optimizer, onGradients);
        // The accumulated step averages its passes, so each carries its share of the tokens times their number.
        return Training.TapeTrainingStepper<T>.EagerAccumulatedObjectiveStep(parameters, passes.Count,
            i => _engine.TensorMultiplyScalar(BatchLoss(passes[i].Windows, training: true, random),
                NumOps.FromDouble(passes[i].Share * passes.Count)),
            optimizer, onGradients);
    }

    /// <summary><see cref="BatchLoss"/> of <paramref name="windows"/> without dropout or gradients, computed in the same
    /// passes as <see cref="TrainStep"/>.</summary>
    public T EvaluateLoss(IReadOnlyList<(double[] Context, double[] Future)> windows, Random random)
    {
        using var _ = new NoGradScope<T>();
        return NumOps.FromDouble(Passes(windows).Sum(pass =>
            pass.Share * NumOps.ToDouble(BatchLoss(pass.Windows, training: false, random)[0])));
    }

    // The batch cut into passes, each with its share of the batch's counted label tokens.
    private List<(List<(double[] Context, double[] Future)> Windows, double Share)> Passes(
        IReadOnlyList<(double[] Context, double[] Future)> windows)
    {
        if (windows.Count == 0) throw new ArgumentException("The batch is empty.", nameof(windows));
        // The observed future values and the EOS token.
        static double Counted(IEnumerable<(double[] Context, double[] Future)> of) =>
            of.Sum(w => 1.0 + w.Future.Count(v => !double.IsNaN(v)));
        int size = WindowsPerPass(Settings, PassMemoryBytes);
        double total = Counted(windows);
        var passes = new List<(List<(double[] Context, double[] Future)> Windows, double Share)>();
        for (int start = 0; start < windows.Count; start += size)
        {
            var part = windows.Skip(start).Take(size).ToList();
            passes.Add((part, Counted(part) / total));
        }
        return passes;
    }

    /// <summary>
    /// <see cref="Settings"/>.NumSamples sample paths of the <paramref name="steps"/> values after
    /// <paramref name="context"/>, as the official pipeline's <c>predict</c> draws them: the tokens of up to
    /// PredictionLength steps are sampled (temperature, top-k, top-p; EOS suppressed until the length is reached, as
    /// <c>min_new_tokens</c> does) and mapped back to values; a longer horizon continues from the context extended by
    /// the median of the samples so far.
    /// </summary>
    public double[][] SamplePaths(IReadOnlyList<double> context, int steps, Random random)
    {
        if (steps < 1) throw new ArgumentException("The number of forecast steps must be positive.", nameof(steps));
        var c = Settings;
        var history = context.ToList();
        var paths = new double[c.NumSamples][];
        for (int s = 0; s < paths.Length; s++) paths[s] = new double[steps];
        int produced = 0;
        using var _ = new NoGradScope<T>();
        // Outside the caller's inference arena: Predict runs PredictCore inside one per-call arena that keeps every
        // buffer it hands out until the call returns, and this loop runs NumSamples x PredictionLength decoder passes
        // (1,280 by default). Under that arena they all stayed live: 3.4 GB for one default-sized series and twice
        // that for two, which got shared CI hosts' test processes killed. Each pass's tensors are dead once its token
        // is read, so the collector reclaims them as the loop goes.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        while (produced < steps)
        {
            var (ids, mask, scale) = Tokenizer.Context(history);
            var memory = Network.Encode(Ids(ids), training: false, random, mask);
            int length = Math.Min(steps - produced, c.PredictionLength);
            for (int s = 0; s < paths.Length; s++)
            {
                var tokens = Network.Sample(memory, mask, Array.Empty<int>(), c.Temperature, c.TopK, c.TopP, length, random,
                    (token, _) => token != ChronosTokenizer.EosTokenId);
                for (int h = 0; h < length; h++) paths[s][produced + h] = Tokenizer.Value(tokens[h], scale);
            }
            for (int h = 0; h < length; h++) history.Add(Median(paths.Select(p => p[produced + h])));
            produced += length;
        }
        return paths;
    }

    /// <summary>torch.median: the lower of the two middle values for an even count.</summary>
    public static double Median(IEnumerable<double> values)
    {
        var sorted = values.OrderBy(v => v).ToArray();
        return sorted[(sorted.Length - 1) / 2];
    }

    /// <summary>torch.quantile's default (linear interpolation between the closest ranks).</summary>
    public static double Quantile(IEnumerable<double> values, double q)
    {
        var sorted = values.OrderBy(v => v).ToArray();
        double position = q * (sorted.Length - 1);
        int below = (int)Math.Floor(position), above = Math.Min(below + 1, sorted.Length - 1);
        return sorted[below] + (position - below) * (sorted[above] - sorted[below]);
    }

    /// <summary>
    /// The official optimizer: AdamW (betas 0.9 and 0.999, ε 1e-8) with the given weight decay on every parameter except
    /// the relative attention bias tables (the transformers Trainer skips parameters named "bias"), the learning rate
    /// decayed linearly to zero over TrainingSteps, and global-norm clipping at MaxGradNorm.
    /// </summary>
    public AdamWOptimizer<T, Tensor<T>, Tensor<T>> CreateOptimizer()
    {
        var settings = Settings;
        var parameters = Training.TapeTrainingStep<T>.CollectParameters(_layers);
        var noDecay = new HashSet<Tensor<T>>(
            Training.TapeTrainingStep<T>.CollectParameters(new LayerBase<T>[] { Network.EncoderBias }
                .Concat(Network.DecoderBias is null ? Array.Empty<LayerBase<T>>() : new LayerBase<T>[] { Network.DecoderBias })),
            TensorReferenceComparer<Tensor<T>>.Instance);
        var mask = new Vector<T>(parameters.Sum(p => p.Length));
        int offset = 0;
        foreach (var p in parameters)
        {
            var value = noDecay.Contains(p) ? NumOps.Zero : NumOps.One;
            for (int i = 0; i < p.Length; i++) mask[offset + i] = value;
            offset += p.Length;
        }
        return new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(null, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = settings.LearningRate,
            Beta1 = 0.9,
            Beta2 = 0.999,
            Epsilon = 1e-8,
            WeightDecay = settings.WeightDecay,
            MaskParameters = parameters,
            WeightDecayMask = mask,
            UseAdaptiveLearningRate = false,
            UseAdaptiveBetas = false,
            EnableGradientClipping = settings.MaxGradNorm > 0,
            GradientClippingMethod = GradientClippingMethod.ByNorm,
            MaxGradientNorm = settings.MaxGradNorm > 0 ? settings.MaxGradNorm : 1.0,
            LearningRateScheduler = new PolynomialLRScheduler(settings.LearningRate, settings.TrainingSteps, power: 1.0, endLearningRate: 0.0),
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
        });
    }

    /// <summary>
    /// Trains on <paramref name="series"/> with the official recipe: each step slices BatchSize random windows (a
    /// split point at least MinPast values in and PredictionLength from the end; the context is up to ContextLength
    /// values before it and the label the PredictionLength after), drops each value to missing with a probability
    /// drawn from U(0, MissingValueProbability) per window, and minimizes the cross-entropy of the label tokens, averaged over
    /// the batch's tokens, with AdamW. The learning rate decays linearly to zero over TrainingSteps, gradients are clipped to a
    /// global norm of MaxGradNorm, and weight decay skips the relative attention bias tables, as the transformers
    /// Trainer skips parameters named "bias". Dropout is on. <paramref name="prepare"/> changes each drawn window.
    /// </summary>
    public void Train(IReadOnlyList<double> series, Random random, CancellationToken cancellation,
        bool stopAtCancellation, Func<int, double, bool>? report = null,
        Func<double[], double[], (double[] Context, double[] Future)>? prepare = null)
    {
        var c = Settings;
        int lastSplit = series.Count - c.PredictionLength;
        if (lastSplit < c.MinPast)
            throw new ArgumentException($"Training needs a series of at least MinPast + PredictionLength ({c.MinPast + c.PredictionLength}) " +
                $"values; got {series.Count}.", nameof(series));

        var parameters = Training.TapeTrainingStep<T>.CollectParameters(_layers);
        var optimizer = CreateOptimizer();

        for (int step = 0; step < c.TrainingSteps; step++)
        {
            if (stopAtCancellation && cancellation.IsCancellationRequested) break;
            cancellation.ThrowIfCancellationRequested();
            var windows = new List<(double[] Context, double[] Future)>(c.BatchSize);
            while (windows.Count < c.BatchSize)
            {
                var window = Window(series, random);
                windows.Add(prepare is null ? window : prepare(window.Context, window.Future));
            }

            // One update on the shared step (which also advances the per-step schedule). The windows are drawn before
            // it so a re-evaluation would replay them.
            T lossValue = TrainStep(parameters, windows, optimizer, random);
            if (report is not null && !report(step, NumOps.ToDouble(lossValue))) break;
        }
    }

    // One training window (the official InstanceSplitter on a randomly sampled split point, after the missing-value
    // augmentation); a window whose context has no observed value is redrawn, as the official filter drops it.
    private (double[] Context, double[] Future) Window(IReadOnlyList<double> series, Random random)
    {
        var c = Settings;
        while (true)
        {
            int split = c.MinPast + random.Next(series.Count - c.PredictionLength - c.MinPast + 1);
            int start = Math.Max(0, split - c.ContextLength);
            double drop = random.NextDouble() * c.MissingValueProbability;
            var context = new double[split - start];
            var future = new double[c.PredictionLength];
            bool observed = false;
            for (int i = 0; i < context.Length; i++)
            {
                context[i] = drop > 0 && random.NextDouble() < drop ? double.NaN : series[start + i];
                observed |= !double.IsNaN(context[i]);
            }
            for (int h = 0; h < future.Length; h++)
                future[h] = drop > 0 && random.NextDouble() < drop ? double.NaN : series[split + h];
            if (observed) return (context, future);
        }
    }
}

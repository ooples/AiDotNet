using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.Enums;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Training;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// Medical SAM 2 as its authors' code runs it (MedicineToken/Medical-SAM2, <c>func_2d/function.py</c> and
/// <c>func_3d/function.py</c>), which differs from the paper: weighted cross-entropy and plain Adam, one update per image,
/// images left at 0..1, and one drawn memory per image.
/// </summary>
internal sealed class MedicalSam2OfficialRecipe<T>
{
    private const int ClickEvery = 5;       // images between two clicks (func_2d: ind % 5)
    private const int PromptEvery = 2;      // slices between two boxes (func_3d: prompt_freq)
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private enum Group { ImageNetwork, ImageMemoryAttention, VolumeDecoder, VolumeMemory }

    private readonly IEngine _engine;
    private readonly Sam2Runtime<T> _runtime;
    private readonly Sam2BankSettings _bank;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _userOptimizer;
    private readonly object _owner;
    private readonly Dictionary<Group, double> _rates;
    private readonly Dictionary<Group, AdamOptimizer<T, Tensor<T>, Tensor<T>>> _optimizers = new();
    private readonly double _positiveWeight;

    public MedicalSam2OfficialRecipe(IEngine engine, object owner, Sam2Runtime<T> runtime, Sam2BankSettings bank, MedicalSAM2Options options,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer)
    {
        _engine = engine;
        _owner = owner;
        _runtime = runtime;
        _bank = bank;
        _userOptimizer = optimizer;
        double image = options.OfficialImageLearningRate ?? 1e-4;
        _rates = new Dictionary<Group, double>
        {
            [Group.ImageNetwork] = image,
            [Group.ImageMemoryAttention] = image,
            [Group.VolumeDecoder] = options.OfficialMaskDecoderLearningRate ?? 1e-4,
            [Group.VolumeMemory] = options.OfficialMemoryLearningRate ?? 1e-8,
        };
        _positiveWeight = options.OfficialPositiveWeight ?? 2.0;
    }

    private Sam2Network<T> Network => _runtime.Network;

    // ------------------------------------------------------------------ image sets

    /// <summary>An image <c>[1, 3, H, W]</c> resized to the encoder's square. The authors' image-set code does not normalize
    /// it, neither in training nor in validation.</summary>
    private Tensor<T> Resized(Tensor<T> image)
    {
        int size = _runtime.ImageSize;
        return image.Shape[2] == size && image.Shape[3] == size ? image : SpatialResampling.ResizeAntialias(_engine, image, size, size);
    }

    /// <summary>One image of a set: its features attend to one memory drawn from the bank (unchanged while it is empty), the
    /// single mask is decoded from its prompt, and the memory of that mask, encoded with the attended features, is offered
    /// to the bank.</summary>
    private Sam2FrameOutput<T> Segment(Tensor<T> image, Sam2Prompt<T>? prompt, Sam2VideoTracker<T> tracker, Sam2SortedMemoryBank<T> bank, Random random)
    {
        var (raw, highRes0, highRes1) = Network.EncodeFeatures(image);
        var features = raw;
        if (bank.Count > 0)
        {
            int channels = (Network.Configuration.Memory ?? throw new InvalidOperationException("This network has no memory.")).MemoryDim, grid = Network.Configuration.Grid;
            Tensor<T> Sequence(Tensor<T> map) => _engine.TensorPermute(_engine.Reshape(map, new[] { 1, channels, grid * grid }), new[] { 0, 2, 1 });
            var drawn = bank.Resample(raw, random, 1)[0];
            features = Network.AttendMemory(raw, Sequence(drawn.Memory), Sequence(Network.SinePositional(channels, grid, grid)), 1, 0);
        }

        Tensor<T> low, high, iou, pointer;
        double score;
        if (prompt?.Mask is { } mask)
        {
            // The authors only click; a given mask is taken as the output, as SAM 2 does.
            var heads = tracker.MaskAsOutput(raw, highRes0, highRes1, mask);
            (low, high, iou, pointer, score) = (heads.Low, heads.High, heads.Iou, heads.Pointer, heads.Score(NumOps));
        }
        else
        {
            Tensor<T>? sparse;
            Tensor<T> dense;
            using (new NoGradScope<T>())       // the authors encode the prompt without gradients
                (sparse, dense) = Network.EncodePrompts(prompt?.Points, prompt?.Labels, null, null);
            // Without a click their decoder gets no prompt token at all, not SAM 2's padding token.
            if (prompt?.Points is null) sparse = null;
            var (masks, ious, tokens, objectScore) = Network.DecodeAll(features, highRes0, highRes1, Network.DensePositional(), sparse, dense);
            (low, iou, _) = Network.SelectOutputs(masks, ious, multimask: false);
            high = SpatialResampling.Resize(_engine, low, _runtime.ImageSize, _runtime.ImageSize);
            pointer = _engine.TensorSlice(tokens, new[] { 0, 0, 0 }, new[] { 1, 1, Network.Configuration.Dim });
            score = NumOps.ToDouble(objectScore[0, 0]);
        }

        var memory = tracker.EncodeMemory(features, high, objectScore: 1, fromPoints: false);
        bank.Add(Detached(memory), Detached(features), NumOps.ToDouble(iou[0, 0]));
        return new Sam2FrameOutput<T> { LowRes = low, HighRes = high, Pointer = pointer, ObjectScore = score, Memory = memory };
    }

    private (Sam2VideoTracker<T> Tracker, Sam2SortedMemoryBank<T> Bank) Start() =>
        (new Sam2VideoTracker<T>(_engine, Network), new Sam2SortedMemoryBank<T>(_bank));

    /// <summary>Segments a set of images <c>[1, 3, H, W]</c> (values in 0..1) from its prompts.</summary>
    public Sam2FrameOutput<T>[] Track(IReadOnlyList<Tensor<T>> images, IReadOnlyDictionary<int, Sam2Prompt<T>> prompts, int seed)
    {
        using var _arena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var _ = new NoGradScope<T>();
        var (tracker, bank) = Start();
        var random = new Random(seed);
        return images.Select((image, t) => Segment(Resized(image), prompts.TryGetValue(t, out var prompt) ? prompt : null, tracker, bank, random)).ToArray();
    }

    /// <summary>One epoch over an image set <c>[B, 3, H, W]</c> and its masks <c>[B, H, W]</c>, as the authors run it with
    /// batch size 1: a new bank, one update per image, and a click on the first image and every fifth one after it. Returns
    /// the images' mean loss. <paramref name="configured"/> replaces the authors' optimizers.</summary>
    public T TrainImages(Tensor<T> images, Tensor<T> masks, Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>> onGradients,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? configured = null)
    {
        List<(Tensor<T> Image, double[] Mask)> set;
        Sam2VideoTracker<T> tracker;
        Sam2SortedMemoryBank<T> bank;
        using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
        {
            set = ImageSet(images, masks);
            (tracker, bank) = Start();
        }

        var attention = new HashSet<Tensor<T>>(Parameters(MemoryAttentionLayers()), TensorReferenceComparer<Tensor<T>>.Instance);
        double total = 0;
        for (int t = 0; t < set.Count; t++)
        {
            int index = t;
            var parameters = Parameters(_runtime.Layers);
            var groups = new[]
            {
                (Group.ImageNetwork, parameters.Where(p => !attention.Contains(p)).ToList()),
                (Group.ImageMemoryAttention, parameters.Where(attention.Contains).ToList()),
            };
            total += Update(groups, zeroWhenUnreached: false, configured, onGradients,
                () => Loss(Segment(set[index].Image, Click(index, set[index].Mask, _runtime.TrainingRandom), tracker, bank, _runtime.TrainingRandom).LowRes,
                    set[index].Mask, nearest: true));
        }

        return NumOps.FromDouble(total / set.Count);
    }

    /// <summary>The mean loss of an image set over four passes with fixed draws, without an update.</summary>
    public T EvaluateImages(Tensor<T> images, Tensor<T> masks, int seed)
    {
        const int passes = 4;
        using var _arena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var _ = new NoGradScope<T>();
        var set = ImageSet(images, masks);
        var random = new Random(seed);
        bool wasTraining = Network.Training;
        var previous = Network.TrainingRandom;
        Network.Training = true;
        Network.TrainingRandom = random;
        try
        {
            var losses = new List<Tensor<T>>();
            for (int pass = 0; pass < passes; pass++)
            {
                var (tracker, bank) = Start();
                for (int t = 0; t < set.Count; t++)
                    losses.Add(Loss(Segment(set[t].Image, Click(t, set[t].Mask, random), tracker, bank, random).LowRes, set[t].Mask, nearest: true));
            }

            return Mean(losses)[0];
        }
        finally
        {
            Network.Training = wasTraining;
            Network.TrainingRandom = previous;
        }
    }

    private List<(Tensor<T> Image, double[] Mask)> ImageSet(Tensor<T> images, Tensor<T> masks)
    {
        var truth = _runtime.Example(images, masks).Masks;
        return truth.Select((mask, t) => (Resized(_engine.TensorSlice(images, new[] { t, 0, 0, 0 }, new[] { 1, 3, images.Shape[2], images.Shape[3] })), mask)).ToList();
    }

    /// <summary>The authors' <c>random_click</c>: a pixel drawn uniformly from the mask, or from the whole image with label 0
    /// when the mask is empty; null for an image without a click.</summary>
    private Sam2Prompt<T>? Click(int index, double[] mask, Random random)
    {
        if (index % ClickEvery != 0) return null;
        bool present = mask.Any(v => v > 0.5);
        var pixels = Enumerable.Range(0, mask.Length).Where(i => mask[i] > 0.5 == present).ToList();
        int row = Math.DivRem(pixels[random.Next(pixels.Count)], _runtime.ImageSize, out int column);
        var point = new Tensor<T>(new[] { 1, 1, 2 }, new Vector<T>(new[] { NumOps.FromDouble(column), NumOps.FromDouble(row) }));
        var label = new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.FromDouble(present ? 1 : 0) }));
        return new Sam2Prompt<T>(point, label, null);
    }

    // ------------------------------------------------------------------ volumes

    /// <summary>
    /// One update on the slices <c>[1, 3, H, W]</c> (values in 0..1) of a volume and their masks <c>[D, H, W]</c>: every
    /// second slice, from the first, is prompted with the structure's box (an empty mask where it is missing), the others
    /// are tracked from them. Only the mask decoder and the memory layers are trained. Returns false for a volume whose
    /// prompted slices all miss the structure, which the authors skip.
    /// </summary>
    public bool TrainVolume(IReadOnlyList<Tensor<T>> slices, Tensor<T> masks, Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>> onGradients, out T loss,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? configured = null)
    {
        List<Tensor<T>> images;
        List<double[]> truth;
        using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
        {
            truth = _runtime.Example(_engine.TensorConcatenate(slices.ToArray(), 0), masks).Masks;
            images = slices.Select(slice => _runtime.Preprocess(slice, video: true)).ToList();
        }

        int count = images.Count;
        loss = NumOps.Zero;
        if (!Enumerable.Range(0, count).Any(t => t % PromptEvery == 0 && truth[t].Any(v => v > 0.5))) return false;

        // The memory layers have a gradient, if only zero, whenever a slice is tracked; so has every mask-decoder weight.
        var groups = new List<(Group, List<Tensor<T>>)> { (Group.VolumeDecoder, Parameters(DecoderLayers())) };
        if (count > 1) groups.Add((Group.VolumeMemory, Parameters(MemoryLayers())));
        loss = NumOps.FromDouble(Update(groups, zeroWhenUnreached: true, configured, onGradients, () => VolumeLoss(images, truth)));
        return true;
    }

    private Tensor<T> VolumeLoss(IReadOnlyList<Tensor<T>> images, IReadOnlyList<double[]> truth)
    {
        int size = _runtime.ImageSize;
        var tracker = new Sam2VideoTracker<T>(_engine, Network) { Frames = images.Count };
        var losses = new Dictionary<bool, List<Tensor<T>>> { [true] = new(), [false] = new() };
        foreach (int t in Enumerable.Range(0, images.Count).OrderBy(t => t % PromptEvery == 0 ? 0 : 1))
        {
            bool prompted = t % PromptEvery == 0;
            var features = Network.EncodeFeatures(images[t]);
            var (heads, _) = tracker.Step(t, prompted, features, prompted ? BoxOrEmptyMask(truth[t]) : null, reverse: false);
            var low = FillHoles(heads.Low);
            // A prompted slice's memory comes from the filled mask, a tracked slice's from the decoder's.
            var high = prompted ? SpatialResampling.Resize(_engine, low, size, size) : heads.High;
            var output = new Sam2FrameOutput<T> { LowRes = low, HighRes = high, Pointer = heads.Pointer, ObjectScore = heads.Score(NumOps) };
            output.Memory = tracker.EncodeMemory(features.Features, high, output.ObjectScore, fromPoints: prompted);
            (prompted ? tracker.Conditioning : tracker.Tracked)[t] = output;
            losses[prompted].Add(Loss(low, truth[t], nearest: false));
        }

        var total = Mean(losses[true]);
        return losses[false].Count == 0 ? total : _engine.TensorAdd(total, Mean(losses[false]));
    }

    private Tensor<T> Mean(List<Tensor<T>> values) =>
        _engine.TensorMultiplyScalar(values.Aggregate((a, b) => _engine.TensorAdd(a, b)), NumOps.FromDouble(1.0 / values.Count));

    /// <summary>The structure's exact pixel extent as a box prompt, or an empty mask where it is missing.</summary>
    private Sam2Prompt<T> BoxOrEmptyMask(double[] mask)
    {
        int size = _runtime.ImageSize;
        var pixels = Enumerable.Range(0, mask.Length).Where(i => mask[i] > 0.5).ToList();
        if (pixels.Count == 0) return new Sam2Prompt<T>(null, null, new Tensor<T>(new[] { 1, 1, size, size }));
        return _runtime.BoxPrompt(new double[] { pixels.Min(i => i % size), pixels.Min(i => i / size), pixels.Max(i => i % size), pixels.Max(i => i / size) }, size, size);
    }

    /// <summary>The video predictor's hole filling, as part of the graph: a filled pixel is the constant 0.1.</summary>
    private Tensor<T> FillHoles(Tensor<T> logits)
    {
        var filled = Sam2Runtime<T>.FillHoles(logits, Sam2Runtime<T>.FillHoleArea);
        if (ReferenceEquals(filled, logits)) return logits;
        // Filling only raises pixels, from at most 0 to 0.1.
        var hole = _engine.TensorGreaterThan(_engine.TensorSubtract(filled, logits), NumOps.Zero);
        var zeros = _engine.TensorZerosLike(filled);
        var keep = _engine.TensorWhere(hole, zeros, _engine.TensorOnesLike(filled));
        var constant = _engine.TensorWhere(hole, filled, zeros);
        return _engine.TensorAdd(_engine.TensorMultiply(logits, keep), constant);
    }

    // ------------------------------------------------------------------ loss and updates

    /// <summary>The mean cross-entropy of low-resolution logits enlarged to the mask (nearest for image sets, bilinear for
    /// volumes), the structure's pixels weighted by the positive weight.</summary>
    private Tensor<T> Loss(Tensor<T> low, double[] mask, bool nearest)
    {
        int size = _runtime.ImageSize, side = low.Shape[2], factor = size / side;
        var enlarged = nearest
            ? _engine.TensorBroadcastTo(_engine.Reshape(low, new[] { side, 1, side, 1 }), new[] { side, factor, side, factor })
            : SpatialResampling.Resize(_engine, low, size, size);
        var x = _engine.Reshape(enlarged, new[] { 1, size * size });
        // y·w·softplus(−x) + (1 − y)·softplus(x) = (1 + (w − 1)·y)·softplus(x) − w·y·x, softplus(x) = max(x, 0) + log(1 + exp(−|x|)).
        var softplus = _engine.TensorAdd(_engine.ReLU(x), _engine.TensorLog(_engine.TensorAddScalar(
            _engine.TensorExp(_engine.TensorMultiplyScalar(_engine.TensorAbs(x), NumOps.FromDouble(-1.0))), NumOps.One)));
        var y = new Tensor<double>(new[] { 1, size * size }, new Vector<double>(mask)).Cast<T>();
        var weight = _engine.TensorAddScalar(_engine.TensorMultiplyScalar(y, NumOps.FromDouble(_positiveWeight - 1)), NumOps.One);
        var loss = _engine.TensorSubtract(_engine.TensorMultiply(softplus, weight),
            _engine.TensorMultiply(x, _engine.TensorMultiplyScalar(y, NumOps.FromDouble(_positiveWeight))));
        return _engine.Reshape(_engine.ReduceMean(loss, new[] { 1 }, keepDims: false), new[] { 1 });
    }

    /// <summary>One backward pass and an Adam update of each group. PyTorch counts Adam's steps per tensor, so weights that
    /// are first reached later (the memory attention at a set's second image) have an optimizer of their own.</summary>
    private double Update(IReadOnlyList<(Group Group, List<Tensor<T>> Parameters)> groups, bool zeroWhenUnreached,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? configured, Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>> onGradients, Func<Tensor<T>> objective)
    {
        var parameters = groups.SelectMany(g => g.Parameters).ToList();
        var placeholder = new Tensor<T>(new[] { 1 });
        void Apply(TapeStepContext<T> context)
        {
            if ((configured ?? _userOptimizer) is { } chosen)
            {
                Step(chosen, parameters);
                return;
            }

            foreach (var (group, members) in groups)
                if (_rates[group] > 0) Step(Optimizer(group), members);

            void Step(IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer, List<Tensor<T>> members)
            {
                var gradients = new Dictionary<Tensor<T>, Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
                foreach (var member in members)
                    if (context.Gradients.TryGetValue(member, out var gradient)) gradients[member] = gradient;
                    else if (zeroWhenUnreached) gradients[member] = new Tensor<T>(member.Shape.ToArray());
                if (gradients.Count == 0) return;
                optimizer.Step(new TapeStepContext<T>(members, gradients, context.Loss, placeholder, placeholder,
                    (_, _) => objective(), (value, _) => value, parameterBuffer: null));
            }
        }

        return NumOps.ToDouble(TapeTrainingStepper<T>.EagerTapeStep(objective, () => parameters, Apply, placeholder, placeholder,
            (_, _) => objective(), (value, _) => value, new TapeTrainingStepper<T>.EagerStepHooks { Owner = _owner, OnGradients = onGradients }));
    }

    private AdamOptimizer<T, Tensor<T>, Tensor<T>> Optimizer(Group group)
    {
        if (_optimizers.TryGetValue(group, out var optimizer)) return optimizer;
        return _optimizers[group] = new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _rates[group],
            Beta1 = 0.9,
            Beta2 = 0.999,
            Epsilon = 1e-8,
            UseAdaptiveLearningRate = false,
            UseAdaptiveBetas = false,
            EnableGradientClipping = false,
        });
    }

    private static List<Tensor<T>> Parameters(IEnumerable<LayerBase<T>> layers) =>
        TapeTrainingStep<T>.CollectParameters(layers.Cast<ILayer<T>>().ToList()).ToList();

    private static IEnumerable<LayerBase<T>> Present(params LayerBase<T>?[] layers) => layers.OfType<LayerBase<T>>();

    private static IEnumerable<LayerBase<T>> Of(Sam2Network<T>.Attention a) => new LayerBase<T>[] { a.Query, a.Key, a.Value, a.Output };

    /// <summary>The authors' <c>sam_mask_decoder</c>.</summary>
    private IEnumerable<LayerBase<T>> DecoderLayers() =>
        Present(Network.HighRes0, Network.HighRes1, Network.ObjectToken, Network.IouToken, Network.MaskTokenTable, Network.FinalNorm, Network.Upscale1.Weight,
                Network.Upscale1.Bias, Network.UpscaleNorm, Network.Upscale2.Weight, Network.Upscale2.Bias)
            .Concat(Network.TwoWayBlocks.SelectMany(b => Of(b.SelfAttention).Concat(Of(b.TokenToImage)).Concat(Of(b.ImageToToken))
                .Concat(new LayerBase<T>[] { b.Norm1, b.Norm2, b.Mlp1, b.Mlp2, b.Norm3, b.Norm4 })))
            .Concat(Of(Network.FinalAttention)).Concat(Network.Hypernetworks.SelectMany(h => h)).Concat(Network.IouHead).Concat(Network.ObjectHead);

    /// <summary>The authors' <c>memory_attention</c>.</summary>
    private IEnumerable<LayerBase<T>> MemoryAttentionLayers() =>
        Network.MemoryLayers.SelectMany(m => Of(m.SelfAttention).Concat(Of(m.CrossAttention))
            .Concat(new LayerBase<T>[] { m.Norm1, m.Norm2, m.Norm3, m.Linear1, m.Linear2 })).Concat(Present(Network.MemoryNorm));

    /// <summary>The authors' <c>obj_ptr_proj</c>, <c>memory_encoder</c>, <c>memory_attention</c> and <c>mask_downsample</c>.</summary>
    private IEnumerable<LayerBase<T>> MemoryLayers() =>
        (Network.PointerProjection ?? Array.Empty<DenseLayer<T>>()).Concat(MemoryAttentionLayers())
            .Concat(Network.MaskDownsampler.SelectMany(d => new LayerBase<T>[] { d.Conv, d.Norm }))
            .Concat(Network.Fuser.SelectMany(f => new LayerBase<T>[] { f.DepthwiseWeight, f.DepthwiseBias, f.Norm, f.Pointwise1, f.Pointwise2, f.Scale }))
            .Concat(Present(Network.MaskDownsamplerOutput, Network.FeatureProjection, Network.MemoryProjection, Network.MaskPromptDownsample));

    private static Tensor<T> Detached(Tensor<T> x) => new(x.Shape.ToArray(), new Vector<T>(x.ToArray()));
}

using AiDotNet.LossFunctions;
using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>
/// Creates the layers of the open-vocabulary segmentation networks (SAN, CAT-Seg, SED, Mask-Adapter), appending each to
/// the model's layer list as it is made and giving it PyTorch's default initialization, so every parameter exists before
/// the first forward.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class OpenVocabLayerFactory<T>
{
    private readonly List<LayerBase<T>> _layers;
    private readonly Random _random;
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    internal OpenVocabLayerFactory(IEngine engine, List<LayerBase<T>> layers, Random random)
    {
        _constructionEngine = engine ?? throw new ArgumentNullException(nameof(engine));
        _layers = layers ?? throw new ArgumentNullException(nameof(layers));
        _random = random ?? throw new ArgumentNullException(nameof(random));
    }

    internal IEngine Engine => _engine;

    internal TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
    {
        _layers.Add(layer);
        return layer;
    }

    private Func<double> Uniform(double bound) => () => (2 * _random.NextDouble() - 1) * bound;

    /// <summary>A normal draw with standard deviation <paramref name="std"/>.</summary>
    internal Func<double> Normal(double std) => () =>
    {
        double u1 = 1.0 - _random.NextDouble(), u2 = _random.NextDouble();
        return std * Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    };

    /// <summary><c>nn.Linear(inputs, outputs)</c> with PyTorch's default initialization.</summary>
    internal DenseLayer<T> Linear(int inputs, int outputs)
    {
        var layer = Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
        double bound = 1.0 / Math.Sqrt(inputs);
        TorchParameters.Linear(_engine, layer, inputs, outputs, Uniform(bound), Uniform(bound));
        return layer;
    }

    /// <summary><c>nn.Linear(inputs, outputs, bias=False)</c> (or a projection parameter <c>[inputs, outputs]</c>).</summary>
    internal BiasFreeLinearLayer<T> LinearWithoutBias(int inputs, int outputs, double? std = null)
    {
        var layer = Add(new BiasFreeLinearLayer<T>(inputs, outputs));
        TorchParameters.Linear(layer, inputs, outputs, std is double s ? Normal(s) : Uniform(1.0 / Math.Sqrt(inputs)));
        return layer;
    }

    /// <summary>A learned parameter of <paramref name="count"/> values, read with <see cref="OpenVocabOps.Table{T}"/>.</summary>
    internal BiasFreeLinearLayer<T> Table(int count, Func<double> initial)
    {
        var layer = Add(new BiasFreeLinearLayer<T>(1, count));
        TorchParameters.Linear(layer, 1, count, initial);
        return layer;
    }

    /// <summary>A learned parameter filled with one value (a layer scale or a zero embedding).</summary>
    internal BiasFreeLinearLayer<T> Table(int count, double value) => Table(count, () => value);

    /// <summary><c>nn.LayerNorm(features, eps)</c>.</summary>
    internal LayerNormalizationLayer<T> LayerNorm(int features, double epsilon) => Add(new LayerNormalizationLayer<T>(features, epsilon));

    /// <summary><c>nn.GroupNorm(groups, channels)</c>.</summary>
    internal GroupNormalizationLayer<T> GroupNorm(int groups, int channels, double epsilon = 1e-5)
        => Add(new GroupNormalizationLayer<T>(groups, channels, epsilon));

    /// <summary><c>nn.Conv2d(inputs, outputs, kernel, stride, padding, groups, bias)</c>.</summary>
    internal ConvolutionalLayer<T> Conv(int inputs, int outputs, int kernel, int stride = 1, int padding = 0, bool bias = true, int groups = 1)
    {
        var layer = Add(ConvolutionalLayer<T>.WithInputDepth(inputs, outputs, kernel, stride, padding,
            (IActivationFunction<T>)new IdentityActivation<T>(), groups: groups,
            biasMode: bias ? Enums.BiasMode.Always : Enums.BiasMode.Never));
        layer.MaterializeParameters();
        return layer;
    }

    /// <summary><c>nn.ConvTranspose2d(inputs, outputs, kernel, stride)</c>.</summary>
    internal SpatialConvolutionLayer<T> ConvTranspose(int inputs, int outputs, int kernel, int stride)
        => Add(new SpatialConvolutionLayer<T>(2, inputs, outputs, kernel, stride, 0, bias: true, transposed: true));
}

/// <summary>Tensor steps shared by the open-vocabulary segmentation networks.</summary>
internal static class OpenVocabOps
{
    /// <summary>Applies a row-wise layer (linear or layer norm) to the last axis of <paramref name="x"/>.</summary>
    internal static Tensor<T> Rows<T>(LayerBase<T> layer, Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return engine.Reshape(y, shape);
    }

    /// <summary>A layer applied to the channel axis of <c>[B, C, H, W]</c> (ConvNeXt's channels-first LayerNorm).</summary>
    internal static Tensor<T> Channels<T>(LayerBase<T> layer, Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var last = Rows(layer, engine.TensorPermute(x, new[] { 0, 2, 3, 1 }));
        return engine.TensorPermute(last, new[] { 0, 3, 1, 2 });
    }

    /// <summary>The values of a learned table, reshaped to <paramref name="shape"/>.</summary>
    internal static Tensor<T> Table<T>(BiasFreeLinearLayer<T> table, params int[] shape)
    {
        var one = new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { MathHelper.GetNumericOperations<T>().One }));
        return AiDotNetEngine.Current.Reshape(table.Forward(one), shape);
    }

    /// <summary><c>F.normalize(x, dim=axis)</c>: <c>x / max(||x||, 1e-12)</c>.</summary>
    internal static Tensor<T> Normalize<T>(Tensor<T> x, int axis)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var norm = engine.TensorSqrt(engine.ReduceSum(engine.TensorMultiply(x, x), new[] { axis }, true));
        norm = engine.TensorClampMin(norm, ops.FromDouble(1e-12));
        return engine.TensorDivide(x, engine.TensorBroadcastTo(norm, x.Shape.ToArray()));
    }

    /// <summary>CLIP's <c>QuickGELU</c>: <c>x * sigmoid(1.702 x)</c>.</summary>
    internal static Tensor<T> QuickGelu<T>(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        return engine.TensorMultiply(x, engine.TensorSigmoid(engine.TensorMultiplyScalar(x, ops.FromDouble(1.702))));
    }

    /// <summary>The exact (erf) GELU, <c>nn.GELU()</c>.</summary>
    internal static Tensor<T> Gelu<T>(Tensor<T> x) => ActivationHelper.ExactGelu(x, AiDotNetEngine.Current);

    /// <summary>Adds <paramref name="b"/> broadcast to the shape of <paramref name="a"/>.</summary>
    internal static Tensor<T> AddBroadcast<T>(Tensor<T> a, Tensor<T> b)
        => AiDotNetEngine.Current.TensorAdd(a, AiDotNetEngine.Current.TensorBroadcastTo(b, a.Shape.ToArray()));

    /// <summary>Multiplies <paramref name="a"/> by <paramref name="b"/> broadcast to its shape.</summary>
    internal static Tensor<T> MultiplyBroadcast<T>(Tensor<T> a, Tensor<T> b)
        => AiDotNetEngine.Current.TensorMultiply(a, AiDotNetEngine.Current.TensorBroadcastTo(b, a.Shape.ToArray()));

    /// <summary>
    /// Scaled dot-product attention of <c>[N, L, heads * d]</c> queries over <c>[N, S, heads * d]</c> keys and values, with
    /// an optional additive bias <c>[N * heads, L, S]</c>; returns <c>[N, L, heads * d]</c>.
    /// </summary>
    internal static Tensor<T> Attention<T>(Tensor<T> q, Tensor<T> k, Tensor<T> v, int heads, Tensor<T>? bias = null)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = q.Shape[0], l = q.Shape[1], s = k.Shape[1], d = q.Shape[2], hd = d / heads;
        Tensor<T> Split(Tensor<T> x, int length)
            => engine.Reshape(engine.TensorPermute(engine.Reshape(x, new[] { n, length, heads, hd }), new[] { 0, 2, 1, 3 }),
                new[] { n * heads, length, hd });
        var qh = Split(q, l);
        var kh = Split(k, s);
        var vh = Split(v, s);
        var scores = engine.TensorMultiplyScalar(engine.BatchMatMul(qh, engine.TensorPermute(kh, new[] { 0, 2, 1 })),
            ops.FromDouble(1.0 / Math.Sqrt(hd)));
        if (bias is not null) scores = engine.TensorAdd(scores, bias);
        var context = engine.BatchMatMul(engine.Softmax(scores, axis: 2), vh);
        return engine.Reshape(engine.TensorPermute(engine.Reshape(context, new[] { n, heads, l, hd }), new[] { 0, 2, 1, 3 }),
            new[] { n, l, d });
    }

    /// <summary>Bilinear resize of <c>[B, C, H, W]</c>.</summary>
    internal static Tensor<T> Resize<T>(Tensor<T> x, int height, int width, bool alignCorners = false)
        => x.Shape[2] == height && x.Shape[3] == width
            ? x
            : AiDotNetEngine.Current.Interpolate(x, new[] { height, width }, InterpolateMode.Bilinear, alignCorners);

    /// <summary><c>F.logsigmoid(x)</c> = <c>-softplus(-x)</c>.</summary>
    internal static Tensor<T> LogSigmoid<T>(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorNegate(engine.Softplus(engine.TensorNegate(x)));
    }

    /// <summary>
    /// The mean binary cross-entropy with logits of <c>[B, K, H, W]</c> logits against the one-hot of a class-index map
    /// <c>[B, H, W]</c>, as CAT-Seg and SED train: logits are resized bilinearly to the target's size, and pixels labelled
    /// <paramref name="ignoreIndex"/> (or outside <c>[0, K)</c> when it is set) get an all-zero target row but still count.
    /// </summary>
    internal static Tensor<T> OneHotBinaryCrossEntropy<T>(Tensor<T> logits, Tensor<T> labels, int? ignoreIndex)
    {
        var target = OneHot(labels, logits.Shape[1], ignoreIndex);
        return BinaryCrossEntropy(logits, target);
    }

    /// <summary>The mean binary cross-entropy of <c>[B, K, h, w]</c> logits, resized to the one-hot target's size.</summary>
    internal static Tensor<T> BinaryCrossEntropy<T>(Tensor<T> logits, Tensor<T> target)
    {
        var engine = AiDotNetEngine.Current;
        var x = Resize(logits, target.Shape[2], target.Shape[3]);
        // softplus(x) - x * y, the numerically stable BCE with logits.
        var loss = engine.TensorSubtract(engine.Softplus(x), engine.TensorMultiply(x, target));
        return engine.ReduceMean(loss, new[] { 0, 1, 2, 3 }, false);
    }

    /// <summary>A <c>[B, K, H, W]</c> mask that is 1 at every pixel not labelled <paramref name="ignoreIndex"/>.</summary>
    internal static Tensor<T> ValidPixels<T>(Tensor<T> labels, int classes, int? ignoreIndex)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int b = labels.Shape[0], h = labels.Shape[1], w = labels.Shape[2], hw = h * w;
        var values = new T[b * classes * hw];
        var span = labels.Cast<double>().ToArray();
        for (int i = 0; i < b; i++)
            for (int p = 0; p < hw; p++)
            {
                if (ignoreIndex is int ignored && (int)Math.Round(span[i * hw + p]) == ignored) continue;
                for (int c = 0; c < classes; c++) values[(i * classes + c) * hw + p] = ops.One;
            }
        return new Tensor<T>(new[] { b, classes, h, w }, new Vector<T>(values));
    }

    /// <summary>The one-hot <c>[B, K, H, W]</c> of a class-index map <c>[B, H, W]</c>; ignored pixels are all zero.</summary>
    internal static Tensor<T> OneHot<T>(Tensor<T> labels, int classes, int? ignoreIndex)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int b = labels.Shape[0], h = labels.Shape[1], w = labels.Shape[2], hw = h * w;
        var values = new T[b * classes * hw];
        var span = labels.Cast<double>().ToArray();
        for (int i = 0; i < b; i++)
            for (int p = 0; p < hw; p++)
            {
                double raw = span[i * hw + p];
                int c = (int)Math.Round(raw);
                if (ignoreIndex is int ignored && c == ignored) continue;
                if (c < 0 || c >= classes)
                    throw new ArgumentException($"Label {raw} names no class in [0, {classes}).", nameof(labels));
                values[(i * classes + c) * hw + p] = ops.One;
            }
        return new Tensor<T>(new[] { b, classes, h, w }, new Vector<T>(values));
    }

    /// <summary>
    /// The ground-truth segments of class-index maps <c>[B, H, W]</c> at <paramref name="height"/> x
    /// <paramref name="width"/> (nearest-neighbour resampled): one binary mask per class present in each image; pixels
    /// labelled <paramref name="ignoreIndex"/> belong to no segment.
    /// </summary>
    internal static Common.MaskSetPredictionLoss.Segments<T>[] SegmentsOf<T>(Tensor<T> labels, int classes, int? ignoreIndex, int height, int width)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int b = labels.Shape[0], h = labels.Shape[1], w = labels.Shape[2], hw = height * width;
        var span = labels.Cast<double>().ToArray();
        var result = new Common.MaskSetPredictionLoss.Segments<T>[b];
        for (int i = 0; i < b; i++)
        {
            var map = new int[hw];
            var present = new SortedSet<int>();
            for (int r = 0; r < height; r++)
                for (int c = 0; c < width; c++)
                {
                    // PyTorch's nearest: source index floor(dst * in / out).
                    int sr = Math.Min(h - 1, (int)((long)r * h / height)), sc = Math.Min(w - 1, (int)((long)c * w / width));
                    double raw = span[(i * h + sr) * w + sc];
                    int label = (int)Math.Round(raw);
                    if (ignoreIndex is int ignored && label == ignored) { map[r * width + c] = -1; continue; }
                    if (label < 0 || label >= classes)
                        throw new ArgumentException($"Label {raw} names no class in [0, {classes}).", nameof(labels));
                    map[r * width + c] = label;
                    present.Add(label);
                }
            var ids = present.ToArray();
            var values = new T[ids.Length * hw];
            for (int m = 0; m < ids.Length; m++)
                for (int p = 0; p < hw; p++)
                    if (map[p] == ids[m]) values[m * hw + p] = ops.One;
            result[i] = new Common.MaskSetPredictionLoss.Segments<T>(new Tensor<T>(new[] { ids.Length, hw }, new Vector<T>(values)), ids);
        }
        return result;
    }

    /// <summary>
    /// The class-index map <c>[B, H, W]</c> of a training target for images of batch <paramref name="batch"/>: a map
    /// <c>[B, H, W]</c> (or <c>[H, W]</c> for one image, or <c>[B, 1, H, W]</c>), or class scores <c>[B, K, H, W]</c>
    /// (<c>[K, H, W]</c> for one image), argmaxed over K.
    /// </summary>
    internal static Tensor<T> ClassIndexMap<T>(Tensor<T> target, int batch, int classes)
    {
        var engine = AiDotNetEngine.Current;
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (target.Rank == 2 && batch == 1) return engine.Reshape(target, new[] { 1, target.Shape[0], target.Shape[1] });
        if (target.Rank == 3 && batch == 1 && target.Shape[0] == classes && classes > 1)
            target = engine.Reshape(target, new[] { 1 }.Concat(target.Shape.ToArray()).ToArray());
        if (target.Rank == 3 && target.Shape[0] == batch) return target;
        if (target.Rank == 4 && target.Shape[0] == batch && target.Shape[1] == 1 && classes > 1)
            return engine.Reshape(target, new[] { batch, target.Shape[2], target.Shape[3] });
        if (target.Rank == 4 && target.Shape[0] == batch && target.Shape[1] == classes)
            return engine.TensorArgMax(target, 1).Cast<T>();
        throw new ArgumentException(
            $"The target must be a class-index map [{batch}, H, W] or class scores [{batch}, {classes}, H, W]; got " +
            $"[{string.Join(", ", target.Shape.ToArray())}].", nameof(target));
    }
}

/// <summary>
/// The CLIP text side of the open-vocabulary models: each class name is written into the paper's prompt templates and
/// encoded with the CLIP text encoder; the embeddings are cached per vocabulary.
/// </summary>
internal sealed class PromptEnsemble<T>
{
    /// <summary>The 14 ViLD templates SAN and Mask-Adapter (FC-CLIP) average.</summary>
    internal static readonly string[] VildTemplates =
    {
        "a photo of a {}.", "This is a photo of a {}", "There is a {} in the scene", "There is the {} in the scene",
        "a photo of a {} in the scene", "a photo of a small {}.", "a photo of a medium {}.", "a photo of a large {}.",
        "This is a photo of a small {}.", "This is a photo of a medium {}.", "This is a photo of a large {}.",
        "There is a small {} in the scene.", "There is a medium {} in the scene.", "There is a large {} in the scene.",
    };

    /// <summary>CAT-Seg's single template (<c>PROMPT_ENSEMBLE_TYPE: "single"</c>).</summary>
    internal static readonly string[] CatSegTemplates = { "A photo of a {} in the scene" };

    /// <summary>The 80 ImageNet templates of CLIP (Radford et al. 2021) that SED keeps per prompt (<c>"imagenet"</c>).</summary>
    internal static readonly string[] ImageNetTemplates =
    {
        "a bad photo of a {}.", "a photo of many {}.", "a sculpture of a {}.", "a photo of the hard to see {}.",
        "a low resolution photo of the {}.", "a rendering of a {}.", "graffiti of a {}.", "a bad photo of the {}.",
        "a cropped photo of the {}.", "a tattoo of a {}.", "the embroidered {}.", "a photo of a hard to see {}.",
        "a bright photo of a {}.", "a photo of a clean {}.", "a photo of a dirty {}.", "a dark photo of the {}.",
        "a drawing of a {}.", "a photo of my {}.", "the plastic {}.", "a photo of the cool {}.",
        "a close-up photo of a {}.", "a black and white photo of the {}.", "a painting of the {}.", "a painting of a {}.",
        "a pixelated photo of the {}.", "a sculpture of the {}.", "a bright photo of the {}.", "a cropped photo of a {}.",
        "a plastic {}.", "a photo of the dirty {}.", "a jpeg corrupted photo of a {}.", "a blurry photo of the {}.",
        "a photo of the {}.", "a good photo of the {}.", "a rendering of the {}.", "a {} in a video game.",
        "a photo of one {}.", "a doodle of a {}.", "a close-up photo of the {}.", "a photo of a {}.",
        "the origami {}.", "the {} in a video game.", "a sketch of a {}.", "a doodle of the {}.",
        "a origami {}.", "a low resolution photo of a {}.", "the toy {}.", "a rendition of the {}.",
        "a photo of the clean {}.", "a photo of a large {}.", "a rendition of a {}.", "a photo of a nice {}.",
        "a photo of a weird {}.", "a blurry photo of a {}.", "a cartoon {}.", "art of a {}.",
        "a sketch of the {}.", "a embroidered {}.", "a pixelated photo of a {}.", "itap of the {}.",
        "a jpeg corrupted photo of the {}.", "a good photo of a {}.", "a plushie {}.", "a photo of the nice {}.",
        "a photo of the small {}.", "a photo of the weird {}.", "the cartoon {}.", "art of the {}.",
        "a drawing of the {}.", "a photo of the large {}.", "a black and white photo of a {}.", "the plushie {}.",
        "a dark photo of a {}.", "itap of a {}.", "graffiti of the {}.", "a toy {}.",
        "itap of my {}.", "a photo of a cool {}.", "a photo of a small {}.", "a tattoo of the {}.",
    };

    private readonly ITextEncoder<T> _encoder;
    private readonly string[] _templates;
    private string[]? _cachedNames;
    private Tensor<T>? _cachedPerTemplate;
    private Tensor<T>? _cachedAveraged;

    internal PromptEnsemble(ITextEncoder<T> encoder, IReadOnlyList<string> templates)
    {
        _encoder = encoder ?? throw new ArgumentNullException(nameof(encoder));
        if (templates is null || templates.Count == 0) throw new ArgumentException("At least one prompt template is needed.", nameof(templates));
        _templates = templates.ToArray();
    }

    /// <summary>The number of templates (CAT-Seg's and SED's prompt channels <c>P</c>).</summary>
    internal int Count => _templates.Length;

    /// <summary>The normalized embedding of every name in every template, <c>[K, P, D]</c>.</summary>
    internal Tensor<T> PerTemplate(IReadOnlyList<string> names)
    {
        Refresh(names);
        return Owned(_cachedPerTemplate ?? throw new InvalidOperationException("The text embeddings were not computed."));
    }

    /// <summary>
    /// The template-averaged embedding of every name, renormalized, <c>[K, D]</c>: SAN's and FC-CLIP's text classifier.
    /// </summary>
    internal Tensor<T> Averaged(IReadOnlyList<string> names)
    {
        Refresh(names);
        return Owned(_cachedAveraged ?? throw new InvalidOperationException("The text embeddings were not computed."));
    }

    // A copy in fresh storage, so neither the cache nor a caller's in-place op can change the other.
    private static Tensor<T> Owned(Tensor<T> x) => new(x.Shape.ToArray(), new Vector<T>(x.ToArray()));

    private void Refresh(IReadOnlyList<string> names)
    {
        if (names is null || names.Count == 0) throw new ArgumentException("At least one class name is needed.", nameof(names));
        if (_cachedNames is not null && _cachedNames.SequenceEqual(names)) return;
        var engine = AiDotNetEngine.Current;
        int k = names.Count, p = _templates.Length;
        var texts = new List<string>(k * p);
        foreach (var name in names)
            foreach (var template in _templates) texts.Add(template.Replace("{}", name));
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        // The first step may fill the cache while a compiled plan is traced: the values are needed now, not on replay.
        using var noTrace = AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording();
        var rows = Common.TextEmbeddingClassifier.EncodeNormalized(_encoder, texts);                   // [K * P, D]
        int d = rows.Shape[1];
        var perTemplate = engine.Reshape(rows, new[] { k, p, d });
        var averaged = OpenVocabOps.Normalize(engine.ReduceMean(perTemplate, new[] { 1 }, false), 1);
        // The cache owns its storage: a view of an engine or arena buffer can be overwritten by later steps.
        _cachedPerTemplate = Owned(perTemplate);
        _cachedAveraged = Owned(averaged);
        _cachedNames = names.ToArray();
    }
}

/// <summary>
/// The default loss of SAN, CAT-Seg, SED and Mask-Adapter. Its presence selects the paper's training objective (the
/// model's own set-prediction, per-class BCE or mask-classification loss, which needs the network's internal outputs);
/// a caller-supplied loss replaces it and is applied to Predict's output instead. It survives cloning with the model's
/// loss function, which a flag set from a null constructor argument would not.
/// </summary>
/// <remarks>
/// Applied directly to Predict's output it scores each class's map by binary cross-entropy against the one-hot target
/// (pixels labelled with the ignore index have an all-zero row): on logits (CAT-Seg, SED) this is their paper loss of
/// the final prediction. The mask-classification scores of SAN and Mask-Adapter are not logits (SAN's sum over queries
/// can exceed 1), so they are scored by the squared error against the one-hot target, a proper scoring rule that is
/// differentiable everywhere.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class OpenVocabularyPaperLoss<T> : LossFunctionBase<T>
{
    internal OpenVocabularyPaperLoss(int numClasses, int? ignoreIndex, bool outputsScores)
    {
        // The options validator reports a non-positive class count; the loss is built before it runs.
        NumClasses = Math.Max(1, numClasses);
        IgnoreIndex = ignoreIndex;
        OutputsScores = outputsScores;
    }

    internal int NumClasses { get; }

    internal int? IgnoreIndex { get; }

    internal bool OutputsScores { get; }

    /// <inheritdoc />
    /// <remarks>The vectors are one image's flattened <c>[K, N]</c> output and <c>[K, N]</c> class scores.</remarks>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        if (predicted.Length == 0 || predicted.Length % NumClasses != 0)
            throw new ArgumentException($"The length {predicted.Length} is not a positive multiple of {NumClasses} classes.", nameof(predicted));
        var shape = new[] { 1, NumClasses, predicted.Length / NumClasses, 1 };
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return ComputeTapeLoss(new Tensor<T>(shape, predicted), new Tensor<T>(shape, actual)).ToArray()[0];
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        var engine = Engine;
        var batched = predicted.Rank == 4 ? predicted : engine.Reshape(predicted, new[] { 1 }.Concat(predicted.Shape.ToArray()).ToArray());
        // The labels are read on the host, so a compiled plan has to read them again from every batch's target. The
        // functions below hold plain numbers only: a plan is refused when it holds an object it cannot compare.
        if (target.Rank < 2) throw new ArgumentException("The target must be a class-index map or class scores.", nameof(target));
        int batch = batched.Shape[0], classes = NumClasses;
        if (target.Rank == 2 && batch != 1)
            throw new ArgumentException($"An [H, W] target labels one image, but the predictions contain {batch}. Supply [B, H, W] labels.", nameof(target));
        int? ignoreIndex = IgnoreIndex;
        var shape = new[] { batch, classes, target.Shape[target.Rank - 2], target.Shape[target.Rank - 1] };
        var oneHot = Training.CompiledStepHostValue<T>.Compute("OneHotLabels", new[] { target }, shape,
            (values, result) => OpenVocabOps.OneHot(OpenVocabOps.ClassIndexMap(values[0], batch, classes), classes, ignoreIndex)
                .AsSpan().CopyTo(result.AsWritableSpan()));
        if (!OutputsScores) return OpenVocabOps.BinaryCrossEntropy(batched, oneHot);
        var p = OpenVocabOps.Resize(batched, shape[2], shape[3]);
        var error = engine.TensorSubtract(p, oneHot);
        // An ignored pixel has no target: its scores are left out rather than pulled to zero.
        var valid = Training.CompiledStepHostValue<T>.Compute("ValidPixels", new[] { target }, shape,
            (values, result) => OpenVocabOps.ValidPixels(OpenVocabOps.ClassIndexMap(values[0], batch, classes), classes, ignoreIndex)
                .AsSpan().CopyTo(result.AsWritableSpan()));
        var squared = engine.TensorMultiply(engine.TensorMultiply(error, error), valid);
        return engine.ReduceMean(squared, new[] { 0, 1, 2, 3 }, false);
    }
}

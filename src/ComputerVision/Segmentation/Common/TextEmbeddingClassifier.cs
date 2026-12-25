using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// Classifies dense pixel embeddings against text embeddings from a CLIP-style text encoder, the way
/// open-vocabulary and referring segmentation models compare the two modalities.
/// </summary>
/// <remarks>
/// <para>
/// Both sides are L2-normalized and compared by dot product, so each logit is a cosine similarity
/// divided by a temperature: <c>logit[k, p] = cos(e_p, t_k) / tau</c>. CLIP (Radford et al. 2021)
/// learns <c>1 / tau</c> as its logit scale and clips it at 100; CAT-Seg, SAN, SED, Mask-Adapter and
/// Open-Vocabulary SAM all reuse that CLIP scale, so <c>tau = 0.01</c> is the default the options carry.
/// </para>
/// <para>
/// The norm is <c>sqrt(sum(x^2) + eps^2)</c> rather than <c>max(||x||, eps)</c>: the two agree whenever
/// <c>||x|| &gt;&gt; eps</c>, and the smooth form keeps the gradient finite for an all-zero embedding.
/// </para>
/// </remarks>
internal static class TextEmbeddingClassifier
{
    /// <summary>Squared epsilon added under the square root of every L2 norm.</summary>
    private const double NormEpsilonSquared = 1e-24;

    /// <summary>The epsilon itself: the floor on the per-slice scale, so an all-zero slice is not divided by zero.</summary>
    private const double NormEpsilon = 1e-12;

    /// <summary>Half's smallest positive normal value, the floor for an epsilon Half would flush to zero.</summary>
    private const double SmallestHalfNormal = 6.103515625e-05;

    /// <summary>
    /// The logit scale <c>1 / temperature</c> converted to T, rejected when it is not finite in T: the options
    /// validator is not generic, so a temperature like 1e-6 passes it yet its reciprocal overflows Half, and every
    /// logit would then be infinite or NaN.
    /// </summary>
    /// <exception cref="ArgumentException">The reciprocal of <paramref name="temperature"/> is not finite in T.</exception>
    internal static T LogitScale<T>(double temperature)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var scale = numOps.FromDouble(1.0 / temperature);
        if (numOps.IsNaN(scale) || numOps.IsInfinity(scale))
            throw new ArgumentException(
                $"The temperature {temperature} gives a logit scale that is not finite in {typeof(T).Name}.",
                nameof(temperature));
        return scale;
    }

    /// <summary>
    /// Encodes each text with <paramref name="encoder"/> and returns the L2-normalized embeddings as
    /// rows of a <c>[K, D]</c> tensor.
    /// </summary>
    /// <exception cref="ArgumentException">An embedding's length is not the encoder's declared dimension.</exception>
    internal static Tensor<T> EncodeNormalized<T>(ITextEncoder<T> encoder, IReadOnlyList<string> texts)
    {
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        return NormalizeRows(Encode(encoder, texts));
    }

    /// <summary>
    /// Encodes each text with <paramref name="encoder"/> and returns the raw embeddings as rows of a <c>[K, D]</c> tensor
    /// (outside any ambient arena, as model state).
    /// </summary>
    /// <exception cref="ArgumentException">An embedding's length is not the encoder's declared dimension.</exception>
    internal static Tensor<T> Encode<T>(ITextEncoder<T> encoder, IReadOnlyList<string> texts)
    {
        if (encoder is null) throw new ArgumentNullException(nameof(encoder));
        if (texts is null) throw new ArgumentNullException(nameof(texts));
        if (texts.Count == 0) throw new ArgumentException("At least one text is required.", nameof(texts));

        int dim = encoder.TextEmbeddingDimension;
        var encoded = encoder.EncodeTexts(texts.ToArray());
        if (encoded.Length != texts.Count)
            throw new InvalidOperationException(
                $"The text encoder returned {encoded.Length} embeddings for {texts.Count} texts.");

        // The normalized vocabulary is kept for the model's lifetime, so it must not come from an ambient
        // TensorArena: one built inside an arena was recycled by the next Reset, and the training forward then
        // found a reissued buffer where the [K, D] text embeddings had been.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var rows = new Tensor<T>[encoded.Length];
        for (int k = 0; k < encoded.Length; k++)
        {
            var embedding = encoded[k];
            if (embedding is null || embedding.Length != dim)
                throw new ArgumentException(
                    $"The text encoder returned an embedding of length {embedding?.Length ?? 0} for \"{texts[k]}\"; " +
                    $"its declared TextEmbeddingDimension is {dim}.", nameof(encoder));
            rows[k] = embedding.Reshape(new[] { 1, dim });
        }

        return AiDotNetEngine.Current.TensorConcatenate(rows, 0);
    }

    /// <summary>
    /// Scores pixel embeddings <c>[D, H, W]</c> or <c>[B, D, H, W]</c> against normalized text
    /// embeddings <c>[K, D]</c>, returning <c>cos / tau</c> logits <c>[K, H, W]</c> or <c>[B, K, H, W]</c>.
    /// </summary>
    /// <remarks>Built from engine ops only, so a training forward stays on the gradient tape.</remarks>
    internal static Tensor<T> Classify<T>(Tensor<T> pixelEmbeddings, Tensor<T> normalizedText, T logitScale)
    {
        if (pixelEmbeddings is null) throw new ArgumentNullException(nameof(pixelEmbeddings));
        if (normalizedText is null) throw new ArgumentNullException(nameof(normalizedText));
        if (pixelEmbeddings.Rank != 3 && pixelEmbeddings.Rank != 4)
            throw new ArgumentException("Pixel embeddings must be [D, H, W] or [B, D, H, W].", nameof(pixelEmbeddings));
        if (normalizedText.Rank != 2)
            throw new ArgumentException("Text embeddings must be [K, D].", nameof(normalizedText));

        bool batched = pixelEmbeddings.Rank == 4;
        int b = batched ? pixelEmbeddings.Shape[0] : 1;
        int offset = batched ? 1 : 0;
        int d = pixelEmbeddings.Shape[offset], h = pixelEmbeddings.Shape[offset + 1], w = pixelEmbeddings.Shape[offset + 2];
        int k = normalizedText.Shape[0];
        if (normalizedText.Shape[1] != d)
            throw new ArgumentException(
                $"The network produces {d}-dimensional pixel embeddings but the text embeddings are " +
                $"{normalizedText.Shape[1]}-dimensional. The decoder's output width must equal the text " +
                "encoder's TextEmbeddingDimension.", nameof(pixelEmbeddings));

        var engine = AiDotNetEngine.Current;
        var flat = engine.Reshape(pixelEmbeddings, new[] { b, d, h * w });
        var normalized = NormalizeAxis(flat, 1);
        // [B, K, D] x [B, D, HW] -> [B, K, HW]. The text matrix is broadcast over B explicitly: TensorMatMul has
        // no 2-D x 3-D form (it supports 2Dx2D, NDx2D and same-rank NDxND) and throws for [K, D] x [B, D, HW].
        var text = engine.TensorBroadcastTo(engine.Reshape(normalizedText, new[] { 1, k, d }), new[] { b, k, d });
        var cosine = engine.TensorMatMul(text, normalized);
        var logits = engine.TensorMultiplyScalar(cosine, logitScale);
        return batched
            ? engine.Reshape(logits, new[] { b, k, h, w })
            : engine.Reshape(logits, new[] { k, h, w });
    }

    /// <summary>
    /// SAM-style mask logits: the plain dot product of each query <c>[K, D]</c> with every pixel embedding of
    /// <c>[D, H, W]</c> or <c>[B, D, H, W]</c>, returning <c>[K, H, W]</c> or <c>[B, K, H, W]</c>.
    /// </summary>
    internal static Tensor<T> DotProductMasks<T>(Tensor<T> pixelEmbeddings, Tensor<T> queries)
    {
        if (pixelEmbeddings is null) throw new ArgumentNullException(nameof(pixelEmbeddings));
        if (queries is null) throw new ArgumentNullException(nameof(queries));
        if (pixelEmbeddings.Rank != 3 && pixelEmbeddings.Rank != 4)
            throw new ArgumentException("Pixel embeddings must be [D, H, W] or [B, D, H, W].", nameof(pixelEmbeddings));
        if (queries.Rank != 2)
            throw new ArgumentException("Queries must be [K, D].", nameof(queries));

        bool batched = pixelEmbeddings.Rank == 4;
        int b = batched ? pixelEmbeddings.Shape[0] : 1;
        int offset = batched ? 1 : 0;
        int d = pixelEmbeddings.Shape[offset], h = pixelEmbeddings.Shape[offset + 1], w = pixelEmbeddings.Shape[offset + 2];
        int k = queries.Shape[0];
        if (queries.Shape[1] != d)
            throw new ArgumentException(
                $"The network produces {d}-dimensional pixel embeddings but the queries are {queries.Shape[1]}-dimensional. " +
                "The decoder's output width must equal the text encoder's TextEmbeddingDimension.", nameof(pixelEmbeddings));

        var engine = AiDotNetEngine.Current;
        var flat = engine.Reshape(pixelEmbeddings, new[] { b, d, h * w });
        var broadcast = engine.TensorBroadcastTo(engine.Reshape(queries, new[] { 1, k, d }), new[] { b, k, d });
        var logits = engine.TensorMatMul(broadcast, flat);
        return batched
            ? engine.Reshape(logits, new[] { b, k, h, w })
            : engine.Reshape(logits, new[] { k, h, w });
    }

    /// <summary>
    /// The class embeddings of a text-space classifier as unit columns <c>[E, C]</c>: with a text encoder, its normalized
    /// embeddings of <paramref name="template"/> filled with each class name (or "class i" when no names are given),
    /// followed by the embedding of <paramref name="background"/> when one is named; without an encoder, a fixed set of
    /// <c>C</c> unit columns, orthonormal while the space has room.
    /// </summary>
    /// <param name="encoder">The frozen text encoder, or null for the fixed table.</param>
    /// <param name="names">One name per class, or null.</param>
    /// <param name="classes">The number of classes.</param>
    /// <param name="template">A format string the class name fills as <c>{0}</c>.</param>
    /// <param name="background">The no-object text embedded as the last column, or null for none.</param>
    /// <param name="textDim">The text space's width <c>E</c>.</param>
    /// <param name="random">The source of the fixed table.</param>
    /// <param name="stripDatasetSuffixes">Whether to remove COCO's <c>-other</c>, <c>-merged</c> and <c>-stuff</c> from the
    /// names first, as X-Decoder does; false embeds each name as given.</param>
    internal static Tensor<T> ClassEmbeddingColumns<T>(ITextEncoder<T>? encoder, IReadOnlyList<string>? names, int classes,
        string template, string? background, int textDim, Random random, bool stripDatasetSuffixes)
    {
        if (classes <= 0) throw new ArgumentOutOfRangeException(nameof(classes), "At least one class is required.");
        int columns = classes + (background is null ? 0 : 1);
        if (encoder is null) return FixedUnitColumns<T>(columns, textDim, random);
        if (encoder.TextEmbeddingDimension != textDim)
            throw new ArgumentException(
                $"The text encoder's TextEmbeddingDimension is {encoder.TextEmbeddingDimension}; the classifier's text space is {textDim}.",
                nameof(encoder));
        var labels = names ?? Enumerable.Range(0, classes).Select(i => $"class {i}").ToArray();
        if (labels.Count != classes)
            throw new ArgumentException($"ClassNames has {labels.Count} names but NumClasses is {classes}.", nameof(names));
        var texts = labels.Select(name => string.Format(System.Globalization.CultureInfo.InvariantCulture, template,
            stripDatasetSuffixes ? CleanClassName(name) : name)).ToList();
        if (background is not null) texts.Add(background);
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        return AiDotNetEngine.Current.TensorTranspose(EncodeNormalized(encoder, texts));
    }

    /// <summary>The dataset suffixes X-Decoder strips from a class name before prompting (<c>-other</c>, <c>-merged</c>, <c>-stuff</c>).</summary>
    private static string CleanClassName(string name)
        => (name ?? string.Empty).Replace("-other", string.Empty).Replace("-merged", string.Empty).Replace("-stuff", string.Empty);

    /// <summary>
    /// <paramref name="columns"/> unit columns <c>[E, columns]</c> of Gaussian draws, Gram-Schmidt orthonormalized while
    /// the space has room: the fixed class table text-space classifiers use without a text encoder.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("One-time host construction of a fixed class table from random draws.")]
    internal static Tensor<T> FixedUnitColumns<T>(int columns, int dim, Random random)
    {
        var rows = new double[columns][];
        for (int k = 0; k < columns; k++)
        {
            var v = new double[dim];
            for (int i = 0; i < dim; i++)
            {
                double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
                v[i] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
            }
            for (int j = 0; j < (k < dim ? k : 0); j++)
            {
                double dot = 0;
                for (int i = 0; i < dim; i++) dot += v[i] * rows[j][i];
                for (int i = 0; i < dim; i++) v[i] -= dot * rows[j][i];
            }
            double norm = Math.Sqrt(v.Sum(x => x * x));
            for (int i = 0; i < dim; i++) v[i] /= norm;
            rows[k] = v;
        }
        var table = new double[dim * columns];
        for (int k = 0; k < columns; k++)
            for (int i = 0; i < dim; i++) table[i * columns + k] = rows[k][i];
        return new Tensor<double>(new[] { dim, columns }, new Vector<double>(table)).Cast<T>();
    }

    /// <summary>The parameter count of a <see cref="TextSpaceClassifierHead{T}"/>: the bias-free <c>[D, E]</c> projection and the logit scale.</summary>
    internal static long TextSpaceHeadParameterCount(int inputDim, int textDim) => (long)inputDim * textDim + 1;

    /// <summary>L2-normalizes each row of a <c>[K, D]</c> tensor.</summary>
    internal static Tensor<T> NormalizeRows<T>(Tensor<T> rows) => NormalizeAxis(rows, 1);

    /// <remarks>
    /// Each slice along <paramref name="axis"/> is first divided by its largest |entry| -- the normalized
    /// result does not depend on that factor, so it carries no gradient -- which bounds every square by 1:
    /// in Half an entry above 256 squared overflowed to infinity. The epsilon terms are raised to Half's
    /// smallest normal value where Half would flush them to zero (1e-24 is 0 in Half, making an all-zero
    /// embedding 0 / 0 = NaN).
    /// </remarks>
    private static Tensor<T> NormalizeAxis<T>(Tensor<T> x, int axis)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        var largest = engine.StopGradient(engine.TensorClampMin(
            engine.ReduceMax(engine.TensorAbs(x), new[] { axis }, true), RepresentableEpsilon(numOps, NormEpsilon)));
        var scaled = engine.TensorDivide(x, engine.TensorBroadcastTo(largest, x._shape));
        var sumSquares = engine.ReduceSum(engine.TensorSquare(scaled), new[] { axis }, true);
        var norm = engine.TensorSqrt(engine.TensorAddScalar(sumSquares, RepresentableEpsilon(numOps, NormEpsilonSquared)));
        return engine.TensorDivide(scaled, engine.TensorBroadcastTo(norm, x._shape));
    }

    /// <summary>
    /// <paramref name="epsilon"/> as a <typeparamref name="T"/>, or Half's smallest normal value when
    /// <typeparamref name="T"/> flushes it to zero.
    /// </summary>
    private static T RepresentableEpsilon<T>(INumericOperations<T> numOps, double epsilon)
    {
        T value = numOps.FromDouble(epsilon);
        return numOps.GreaterThan(value, numOps.Zero) ? value : numOps.FromDouble(SmallestHalfNormal);
    }
}

/// <summary>
/// The text-space class head of X-Decoder (Zou et al. 2023) and the open-vocabulary Mask DINO family (OpenSeeD, MQ-Former):
/// a bias-free projection <c>class_embed</c> of the query features into the text space, L2-normalized and scored against
/// the unit class embeddings <c>[E, C]</c>, times <c>exp(logit_scale)</c>, a learned scalar initialized to 1
/// (microsoft/X-Decoder <c>LanguageEncoder.compute_similarity</c>):
/// <c>logit[n, c] = exp(s) * (W q_n / ||W q_n||) . t_c</c>.
/// </summary>
/// <remarks>
/// The class embeddings are model state, not parameters: they are the frozen text encoder's output, so a model saved
/// with them restores them without the encoder.
/// </remarks>
internal sealed class TextSpaceClassifierHead<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private Tensor<T> _classEmbeddings;

    /// <summary>Creates the head over <paramref name="classEmbeddings"/> <c>[E, C]</c>; its two layers are uninitialized
    /// until <see cref="Initialize"/>.</summary>
    internal TextSpaceClassifierHead(IEngine engine, int inputDim, Tensor<T> classEmbeddings)
    {
        _constructionEngine = engine ?? throw new ArgumentNullException(nameof(engine));
        if (classEmbeddings is null) throw new ArgumentNullException(nameof(classEmbeddings));
        if (classEmbeddings.Rank != 2) throw new ArgumentException("The class embeddings must be [E, C].", nameof(classEmbeddings));
        InputDim = inputDim;
        TextDim = classEmbeddings.Shape[0];
        Columns = classEmbeddings.Shape[1];
        _classEmbeddings = classEmbeddings;
        Projection = new DenseLayer<T>(TextDim, biasMode: Enums.BiasMode.Never);
        LogitScale = new DenseLayer<T>(1, biasMode: Enums.BiasMode.Never);
    }

    /// <summary>The query width the projection reads.</summary>
    public int InputDim { get; }

    /// <summary>The text space's width <c>E</c>.</summary>
    public int TextDim { get; }

    /// <summary>The scored columns <c>C</c> (the classes, plus the background column where the model has one).</summary>
    public int Columns { get; }

    /// <summary><c>class_embed</c>: the bias-free <c>[D, E]</c> projection into the text space.</summary>
    public DenseLayer<T> Projection { get; }

    /// <summary><c>logit_scale</c>: one bias-free weight read through a unit input; the logits are scaled by its exponential.</summary>
    public DenseLayer<T> LogitScale { get; }

    /// <summary>The unit class embeddings <c>[E, C]</c>.</summary>
    /// <exception cref="ArgumentException">The new table is not <c>[E, C]</c>.</exception>
    public Tensor<T> ClassEmbeddings
    {
        get => _classEmbeddings;
        set
        {
            if (value is null) throw new ArgumentNullException(nameof(value));
            if (value.Rank != 2 || value.Shape[0] != TextDim || value.Shape[1] != Columns)
                throw new ArgumentException(
                    $"The class embeddings must be [{TextDim}, {Columns}]; got [{string.Join(", ", value.Shape.ToArray())}].", nameof(value));
            _classEmbeddings = value;
        }
    }

    /// <summary>
    /// The reference initialization: <c>trunc_normal_(class_embed, std=0.02)</c> (the +-2 truncation bound is 100 standard
    /// deviations out, so the draw is a plain normal) and <c>logit_scale = 1</c>.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("One-time head initialization from host random draws.")]
    internal void Initialize(Random random)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            Projection.Forward(new Tensor<T>(new[] { 1, InputDim }));
            LogitScale.Forward(new Tensor<T>(new[] { 1, 1 }));
        }
        var weights = Projection.GetWeights();
        AiDotNet.Helpers.SeededNoiseTensors.WriteStandardNormalPairs(weights.AsWritableSpan(), random, 0.02);
        weights.IncrementVersion();
        _engine.InvalidatePersistentTensor(weights);
        LogitScale.SetParameters(new Vector<T>(new[] { ops.One }));
    }

    /// <summary>The class logits <c>[B, N, C]</c> of the query features <c>[B, N, D]</c>.</summary>
    public Tensor<T> Logits(Tensor<T> queries)
    {
        if (queries is null) throw new ArgumentNullException(nameof(queries));
        var embedding = MaskClassificationOps.NormalizeAxis(KMaXTransformerDecoder.Rows(Projection, queries), queries.Rank - 1);
        var similarity = _engine.TensorMatMul(embedding, _classEmbeddings);
        var unit = Tensor<T>.CreateDefault(new[] { 1, 1 }, MathHelper.GetNumericOperations<T>().One);
        var scale = _engine.TensorExp(LogitScale.Forward(unit));
        var shape = similarity.Shape.ToArray();
        var broadcastShape = new int[shape.Length];
        for (int i = 0; i < shape.Length; i++) broadcastShape[i] = 1;
        return _engine.TensorMultiply(similarity, _engine.TensorBroadcastTo(_engine.Reshape(scale, broadcastShape), shape));
    }

    /// <summary>
    /// Declares the class embeddings of the head <paramref name="head"/> resolves as model state under
    /// <paramref name="key"/>, so save/restore and deep copies keep them.
    /// </summary>
    internal static void DeclareState(AiDotNet.Models.ModelStateRegistry<T> state, string key, Func<TextSpaceClassifierHead<T>?> head)
    {
        state.DeclareDoubleVector(key,
            () => head() is { } h ? new Vector<double>(h.ClassEmbeddings.Cast<double>().ToArray()) : null,
            value =>
            {
                if (value is null) return;
                using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
                var h = head() ?? throw new InvalidOperationException("The saved model has a text-space classifier but this instance has none.");
                if (value.Length != (long)h.TextDim * h.Columns)
                    throw new InvalidOperationException(
                        $"The saved class embeddings hold {value.Length} values; this classifier needs [{h.TextDim}, {h.Columns}].");
                h.ClassEmbeddings = new Tensor<double>(new[] { h.TextDim, h.Columns }, new Vector<double>(value.ToArray())).Cast<T>();
            });
    }
}

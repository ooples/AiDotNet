namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>Grounding DINO's predictions for a batch.</summary>
/// <param name="Logits">Per decoder layer, the query-to-token similarities <c>[B, Q, MaxTextLength]</c>; masked tokens and
/// tokens past the prompt hold <see cref="GroundingDinoNetwork{T}.Masked"/>.</param>
/// <param name="Boxes">Per decoder layer, the boxes <c>[B, Q, 4]</c> as (cx, cy, w, h) normalized to the image.</param>
/// <param name="EncoderLogits">The selected encoder tokens' scores against the encoded text <c>[B, Q, MaxTextLength]</c> (the encoder's auxiliary output).</param>
/// <param name="EncoderBoxes">The selected tokens' boxes <c>[B, Q, 4]</c>, on the tape (the encoder's auxiliary output; the decoder starts from them detached).</param>
/// <param name="TokenMask">The prompt tokens the logits score (after truncation to MaxTextLength).</param>
internal sealed record GroundingDinoOutput<T>(Tensor<T>[] Logits, Tensor<T>[] Boxes, Tensor<T> EncoderLogits, Tensor<T> EncoderBoxes, bool[,] TokenMask)
{
    /// <summary>The last decoder layer's normalized queries <c>[B, N, Dim]</c>.</summary>
    public Tensor<T>? Queries { get; init; }

    /// <summary>The enhanced image tokens of every level <c>[B, S, Dim]</c>, with each level's size and first token.</summary>
    public Tensor<T>? Memory { get; init; }

    public (int H, int W)[] LevelShapes { get; init; } = Array.Empty<(int, int)>();

    public int[] LevelStarts { get; init; } = Array.Empty<int>();
}

internal sealed partial class GroundingDinoNetwork<T>
{
    /// <summary>The logit of a token a query cannot match (the reference's −inf, finite so losses stay defined).</summary>
    public const double Masked = -1e9;

    // An invalid proposal's coordinate logit (the reference's +inf; its sigmoid is exactly 1 either way).
    private const double InvalidProposal = 1e30;

    // BERT's [CLS], [SEP], "." and "?": each phrase of a prompt attends only within itself.
    private static readonly int[] SpecialTokens = { 101, 102, 1012, 1029 };

    /// <summary>
    /// The reference's <c>generate_masks_with_special_tokens_and_transfer_map</c>: tokens attend within their phrase
    /// (the span ending at the next special token, except the leading [CLS] and trailing [SEP] spans), and each phrase's
    /// positions restart at 0.
    /// </summary>
    internal static (bool[,,] SelfMask, int[,] Positions) PhraseMasks(int[,] ids, bool includeDelimiterPosition = false)
    {
        int b = ids.GetLength(0), l = ids.GetLength(1);
        var mask = new bool[b, l, l];
        var positions = new int[b, l];
        for (int i = 0; i < b; i++)
        {
            var previous = new int[l];
            var next = new int[l];
            int last = -1;
            for (int j = 0; j < l; j++)
            {
                // The Edge reference counts closing punctuation as the last token of the phrase.
                // The original reference resets the position on the delimiter itself.
                previous[j] = last;
                if (Array.IndexOf(SpecialTokens, ids[i, j]) >= 0) last = j;
                if (!includeDelimiterPosition) previous[j] = last;
            }
            int following = l;
            for (int j = l - 1; j >= 0; j--)
            {
                if (Array.IndexOf(SpecialTokens, ids[i, j]) >= 0) following = j;
                next[j] = following;
            }
            for (int q = 0; q < l; q++)
            {
                bool valid = next[q] != 0 && next[q] != l - 1 && next[q] != l;
                positions[i, q] = valid ? Math.Max(0, q - previous[q] - 1) : 0;
                for (int k = 0; k < l; k++)
                {
                    bool validKey = next[k] != 0 && next[k] != l - 1 && next[k] != l;
                    mask[i, q, k] = q == k || (next[q] == next[k] && validKey);
                }
            }
        }
        return (mask, positions);
    }

    internal Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    internal Tensor<T> Value(BiasFreeLinearLayer<T> holder)
        => holder.Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One })));

    internal Tensor<T> Mlp(DenseLayer<T>[] layers, Tensor<T> x)
    {
        for (int i = 0; i < layers.Length; i++)
        {
            x = Rows(layers[i], x);
            if (i < layers.Length - 1) x = _engine.ReLU(x);
        }
        return x;
    }

    private Tensor<T> Dropout(Tensor<T> x, double rate)
    {
        if (!Training || rate <= 0) return x;
        // A per-step draw: a compiled training plan refills the mask before every replay.
        return _engine.TensorMultiply(x, AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask(x.Shape.ToArray(), _dropRandom, rate));
    }

    private Tensor<T> DropPath(Tensor<T> x, double rate)
    {
        if (!Training || rate <= 0) return x;
        int b = x.Shape[0];
        // A per-step draw: a compiled training plan refills the per-sample keep mask before every replay.
        var keepValue = NumOps.FromDouble(1.0 / (1 - rate));
        var keep = AiDotNet.Training.CompiledStepRandom<T>.Draw(new[] { b, 1, 1 }, m =>
        {
            var span = m.AsWritableSpan();
            for (int i = 0; i < span.Length; i++) span[i] = _dropRandom.NextDouble() < 1 - rate ? keepValue : NumOps.Zero;
        });
        return _engine.TensorMultiply(x, _engine.TensorBroadcastTo(keep, x.Shape.ToArray()));
    }

    /// <summary>The reference's <c>encode_sinusoidal_position_embedding</c> of <c>[..., coords]</c> values: per coordinate,
    /// <paramref name="features"/> interleaved sin/cos of value·2π/10000^(2⌊i/2⌋/features); x and y swap places.</summary>
    internal static double[] SineFeatures(double[] coordinates, int features)
    {
        int n = coordinates.Length;
        var output = new double[n * features];
        var order = Enumerable.Range(0, n).ToArray();
        if (n >= 2) (order[0], order[1]) = (1, 0);
        for (int slot = 0; slot < n; slot++)
        {
            double v = coordinates[order[slot]] * 2 * Math.PI;
            for (int i = 0; i < features; i++)
            {
                int pair = i / 2;   // sin and cos of one frequency share an index
                double a = v / Math.Pow(10000, 2.0 * pair / features);
                output[slot * features + i] = i % 2 == 0 ? Math.Sin(a) : Math.Cos(a);
            }
        }
        return output;
    }

    /// <summary>
    /// <see cref="SineFeatures(double[], int)"/> of every box of <c>[B, Q, n]</c> on the engine, <c>[B, Q, n·features]</c>:
    /// the same slot order (the first two coordinates swapped) and the same arithmetic, angle = (v·2π) / 10000^(2·pair/features).
    /// </summary>
    internal Tensor<T> SineFeatures(Tensor<T> boxes, int features)
    {
        int b = boxes.Shape[0], q = boxes.Shape[1], n = boxes.Shape[2];
        var order = Enumerable.Range(0, n).ToArray();
        if (n >= 2) (order[0], order[1]) = (1, 0);
        var slots = _engine.TensorIndexSelect(boxes, new Tensor<int>(new[] { n }, new Vector<int>(order)), 2);
        var shape = new[] { b, q, n, features };
        var scaled = _engine.TensorBroadcastTo(_engine.Reshape(_engine.TensorMultiplyScalar(slots, NumOps.FromDouble(2 * Math.PI)),
            new[] { b, q, n, 1 }), shape);
        var divisors = new double[features];
        var even = new double[features];
        var odd = new double[features];
        for (int i = 0; i < features; i++)
        {
            // Features come in sine/cosine pairs that share a frequency: pair index = floor(i / 2).
            int pair = i >> 1;
            divisors[i] = Math.Pow(10000, 2.0 * pair / features);
            even[i] = i % 2 == 0 ? 1 : 0;
            odd[i] = 1 - even[i];
        }
        Tensor<T> Broadcast(double[] values) => _engine.TensorBroadcastTo(
            new Tensor<double>(new[] { 1, 1, 1, features }, new Vector<double>(values)).Cast<T>(), shape);
        var angle = _engine.TensorDivide(scaled, Broadcast(divisors));
        var mixed = _engine.TensorAdd(_engine.TensorMultiply(_engine.TensorSin(angle), Broadcast(even)),
            _engine.TensorMultiply(_engine.TensorCos(angle), Broadcast(odd)));
        return _engine.Reshape(mixed, new[] { b, q, n * features });
    }

    /// <summary>The sine position embedding of an unpadded <c>h × w</c> level, <c>[D, h, w]</c> (y features, then x).</summary>
    private double[,,] LevelPositions(int h, int w)
    {
        int half = Configuration.Dim / 2;
        double temperature = Configuration.PositionTemperature, scale = 2 * Math.PI;
        var pos = new double[Configuration.Dim, h, w];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                double ye = (y + 1) / (h + 1e-6) * scale, xe = (x + 1) / (w + 1e-6) * scale;
                for (int i = 0; i < half; i++)
                {
                    int pair = i / 2;   // sin and cos of one frequency share an index
                    double t = Math.Pow(temperature, 2.0 * pair / half);
                    pos[i, y, x] = i % 2 == 0 ? Math.Sin(ye / t) : Math.Cos(ye / t);
                    pos[half + i, y, x] = i % 2 == 0 ? Math.Sin(xe / t) : Math.Cos(xe / t);
                }
            }
        return pos;
    }

    /// <summary>Multi-head attention <c>softmax(QKᵀ/√d + mask)V</c> over <c>[B, N, D]</c> queries and <c>[B, M, D]</c> keys.</summary>
    internal Tensor<T> Attend(Attention a, Tensor<T> queries, Tensor<T> keys, Tensor<T> values, Tensor<T>? mask)
    {
        int b = queries.Shape[0], n = queries.Shape[1], m = keys.Shape[1], d = queries.Shape[2], heads = a.Heads, hd = d / heads;
        Tensor<T> Heads(DenseLayer<T> projection, Tensor<T> x, int len) => _engine.Reshape(
            _engine.TensorPermute(_engine.Reshape(Rows(projection, x), new[] { b, len, heads, hd }), new[] { 0, 2, 1, 3 }),
            new[] { b * heads, len, hd });
        var scores = _engine.TensorMultiplyScalar(_engine.BatchMatMul(Heads(a.Query, queries, n), _engine.TensorPermute(Heads(a.Key, keys, m), new[] { 0, 2, 1 })),
            NumOps.FromDouble(1.0 / Math.Sqrt(hd)));
        if (mask is not null) scores = _engine.TensorAdd(scores, mask);
        var context = _engine.BatchMatMul(_engine.Softmax(scores, axis: 2), Heads(a.Value, values, m));
        return Rows(a.Output, _engine.Reshape(_engine.TensorPermute(_engine.Reshape(context, new[] { b, heads, n, hd }), new[] { 0, 2, 1, 3 }), new[] { b, n, d }));
    }

    /// <summary>A per-key additive mask <c>[B·heads, N, M]</c>: <paramref name="blocked"/> where a key may not be attended.</summary>
    private Tensor<T> KeyMask(bool[,] allowed, int heads, int n, double blocked)
    {
        int b = allowed.GetLength(0), m = allowed.GetLength(1);
        var maskValues = new T[b * heads * n * m];
        var value = NumOps.FromDouble(blocked);
        for (int i = 0; i < b; i++)
            for (int k = 0; k < m; k++)
                if (!allowed[i, k])
                    for (int h = 0; h < heads; h++)
                        for (int q = 0; q < n; q++) maskValues[((i * heads + h) * n + q) * m + k] = value;
        return new Tensor<T>(maskValues, new[] { b * heads, n, m });
    }

    private static double Finfo => typeof(T) == typeof(float) ? float.MinValue : double.MinValue;

    /// <summary>
    /// Multi-scale deformable attention (Zhu et al. 2021) over the flattened levels <paramref name="memory"/>
    /// <c>[B, S, D]</c>: per head, level and point, an offset from the reference (scaled by the level size for 2-D
    /// references, by half the box over the point count for boxes) and a softmax weight, sampled bilinearly
    /// (zero padding, align_corners false).
    /// </summary>
    internal Tensor<T> Sample(Deformable a, Tensor<T> queries, Tensor<T> memory, Tensor<T> reference, (int H, int W)[] shapes, int[] starts)
    {
        var c = Configuration;
        int b = queries.Shape[0], n = queries.Shape[1], s = memory.Shape[1], heads = a.Heads, levels = c.Levels, points = a.Points, hd = c.Dim / heads;
        var value = _engine.Reshape(Rows(a.Value, memory), new[] { b, s, heads, hd });
        var offsets = _engine.Reshape(Rows(a.Offsets, queries), new[] { b, n, heads, levels, points, 2 });
        var weights = _engine.Reshape(_engine.Softmax(_engine.Reshape(Rows(a.Weights, queries), new[] { b, n, heads, levels * points }), 3),
            new[] { b, n, heads, levels, points });
        var locationShape = new[] { b, n, heads, levels, points, 2 };
        Tensor<T> locations;
        if (reference.Shape[3] == 2)
        {
            var normalizerValues = new double[levels * 2];
            for (int l = 0; l < levels; l++)
            {
                normalizerValues[l * 2] = 1.0 / shapes[l].W;
                normalizerValues[l * 2 + 1] = 1.0 / shapes[l].H;
            }
            var normalizer = new Tensor<T>(ConversionsHelper.FromDoubles<T>(normalizerValues), new[] { 1, 1, 1, levels, 1, 2 });
            locations = _engine.TensorAdd(_engine.TensorBroadcastTo(_engine.Reshape(reference, new[] { b, n, 1, levels, 1, 2 }), locationShape),
                _engine.TensorMultiply(offsets, _engine.TensorBroadcastTo(normalizer, locationShape)));
        }
        else
        {
            var centers = _engine.TensorSlice(reference, new[] { 0, 0, 0, 0 }, new[] { b, n, levels, 2 });
            var sizes = _engine.TensorSlice(reference, new[] { 0, 0, 0, 2 }, new[] { b, n, levels, 2 });
            locations = _engine.TensorAdd(_engine.TensorBroadcastTo(_engine.Reshape(centers, new[] { b, n, 1, levels, 1, 2 }), locationShape),
                _engine.TensorMultiply(offsets, _engine.TensorMultiplyScalar(
                    _engine.TensorBroadcastTo(_engine.Reshape(sizes, new[] { b, n, 1, levels, 1, 2 }), locationShape), NumOps.FromDouble(0.5 / points))));
        }
        var grids = _engine.TensorAddScalar(_engine.TensorMultiplyScalar(locations, NumOps.FromDouble(2.0)), NumOps.FromDouble(-1.0));
        var sampled = new Tensor<T>[levels];
        for (int l = 0; l < levels; l++)
        {
            int h = shapes[l].H, w = shapes[l].W;
            var levelValue = _engine.TensorSlice(value, new[] { 0, starts[l], 0, 0 }, new[] { b, h * w, heads, hd });
            levelValue = _engine.Reshape(_engine.TensorPermute(levelValue, new[] { 0, 2, 3, 1 }), new[] { b * heads, hd, h, w });
            var levelGrid = _engine.TensorSlice(grids, new[] { 0, 0, 0, l, 0, 0 }, new[] { b, n, heads, 1, points, 2 });
            levelGrid = _engine.Reshape(_engine.TensorPermute(_engine.Reshape(levelGrid, new[] { b, n, heads, points, 2 }), new[] { 0, 2, 1, 3, 4 }),
                new[] { b * heads, n, points, 2 });
            sampled[l] = _engine.GridSample(levelValue, levelGrid);                                            // [B·h, hd, N, P]
        }
        var stacked = _engine.Reshape(_engine.TensorStack(sampled, 3), new[] { b * heads, hd, n, levels * points });
        var w8 = _engine.Reshape(_engine.TensorPermute(weights, new[] { 0, 2, 1, 3, 4 }), new[] { b * heads, 1, n, levels * points });
        var summed = _engine.ReduceSum(_engine.TensorMultiply(stacked, _engine.TensorBroadcastTo(w8, stacked._shape)), new[] { 3 }, keepDims: false);
        return Rows(a.Output, _engine.TensorPermute(_engine.Reshape(summed, new[] { b, heads * hd, n }), new[] { 0, 2, 1 }));
    }

    /// <summary>The contrastive head: query·token similarities, <see cref="Masked"/> for masked tokens, padded to
    /// MaxTextLength.</summary>
    private Tensor<T> Contrast(Tensor<T> queries, Tensor<T> text, bool[,] tokenMask)
    {
        int b = queries.Shape[0], n = queries.Shape[1], l = text.Shape[1], max = Configuration.MaxTextLength;
        var scores = _engine.BatchMatMul(queries, _engine.TensorPermute(text, new[] { 0, 2, 1 }));                 // [B, N, L]
        T masked = NumOps.FromDouble(Masked), one = NumOps.One, zero = NumOps.Zero;
        var biasValues = new T[b * n * l];
        // A masked token's score is the constant alone (masked_fill), not the similarity plus it.
        var keepValues = new T[b * n * l];
        for (int i = 0; i < b; i++)
            for (int k = 0; k < l; k++)
                for (int q = 0; q < n; q++)
                {
                    int at = (i * n + q) * l + k;
                    keepValues[at] = tokenMask[i, k] ? one : zero;
                    if (!tokenMask[i, k]) biasValues[at] = masked;
                }
        var bias = new Tensor<T>(biasValues, new[] { b, n, l });
        var keep = new Tensor<T>(keepValues, new[] { b, n, l });
        scores = _engine.TensorAdd(_engine.TensorMultiply(scores, keep), bias);
        if (l == max) return scores;
        var pad = new Tensor<T>(new[] { b, n, max - l });
        pad.AsWritableSpan().Fill(NumOps.FromDouble(Masked));
        return _engine.TensorConcatenate(new[] { scores, pad }, 2);
    }

    internal static Tensor<T> Logit(IEngine engine, Tensor<T> p)
    {
        // torch.special.logit(x, eps=1e-5): x clamped to [eps, 1 - eps], then log(x / (1 - x)).
        var clamped = engine.TensorClamp(p, NumOps.FromDouble(1e-5), NumOps.FromDouble(1 - 1e-5));
        return engine.TensorLog(engine.TensorDivide(clamped, engine.ScalarMinusTensor(NumOps.One, clamped)));
    }
}

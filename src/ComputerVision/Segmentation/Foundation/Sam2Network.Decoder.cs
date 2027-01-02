using AiDotNet.ModelLoading;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

internal sealed partial class Sam2Network<T>
{
    /// <summary>The prompt position encoding of (x, y) in [0, 1]: sin and cos of 2π·(2·xy − 1)·G.</summary>
    private double[] Fourier(double x, double y)
    {
        int half = Configuration.Dim / 2;
        var f = new double[2 * half];
        for (int j = 0; j < half; j++)
        {
            double v = 2 * Math.PI * ((2 * x - 1) * _gaussian[0, j] + (2 * y - 1) * _gaussian[1, j]);
            f[j] = Math.Sin(v);
            f[half + j] = Math.Cos(v);
        }
        return f;
    }

    /// <summary>The dense position encoding <c>[1, Dim, Grid, Grid]</c> of the image embedding's cell centres.</summary>
    public Tensor<T> DensePositional()
    {
        int g = Configuration.Grid, p = Configuration.Dim;
        var peDouble = new Tensor<double>(new[] { 1, p, g, g });
        var span = peDouble.AsWritableSpan();
        for (int i = 0; i < g; i++)
            for (int j = 0; j < g; j++)
            {
                var f = Fourier((j + 0.5) / g, (i + 0.5) / g);
                for (int k = 0; k < p; k++) span[(k * g + i) * g + j] = f[k];
            }
        var pe = new Tensor<T>(new[] { 1, p, g, g });
        ConversionsHelper.FromDoubles<T>(peDouble.AsSpan(), pe.AsWritableSpan());
        pe.MarkModified();
        return pe;
    }

    /// <summary>
    /// The sparse prompt embeddings <c>[N, tokens, Dim]</c> and dense ones <c>[N, Dim, Grid, Grid]</c> for N prompts:
    /// points <c>[N, k, 2]</c> (x, y in the ImageSize frame) with labels <c>[N, k]</c> (1 positive, 0 negative,
    /// −1 padding, 2 and 3 a box's top-left and bottom-right corners given as points), boxes <c>[N, 4]</c> (x0, y0, x1, y1), and low-resolution mask logits <c>[N, 1, 4·Grid, 4·Grid]</c>.
    /// </summary>
    public (Tensor<T> Sparse, Tensor<T> Dense) EncodePrompts(Tensor<T>? points, Tensor<T>? labels, Tensor<T>? boxes, Tensor<T>? masks)
    {
        var c = Configuration;
        int p = c.Dim, g = c.Grid;
        int n = points?.Shape[0] ?? boxes?.Shape[0] ?? masks?.Shape[0] ?? 1;
        var parts = new List<Tensor<T>>();
        if (points is null && boxes is null)
        {
            // The model's no-prompt input: one padding point.
            points = new Tensor<T>(new[] { n, 1, 2 });
            labels = new Tensor<T>(new[] { n, 1 });
            labels.AsWritableSpan().Fill(NumOps.FromDouble(-1));
            labels.MarkModified();
        }
        Tensor<T>? gauss = null;
        if ((points is not null && labels is not null) || boxes is not null)
        {
            int half = p / 2;
            var gaussData = new double[2 * half];
            for (int j = 0; j < half; j++)
            {
                gaussData[j] = 2 * Math.PI * _gaussian[0, j];
                gaussData[half + j] = 2 * Math.PI * _gaussian[1, j];
            }
            gauss = new Tensor<T>(ConversionsHelper.FromDoubles<T>(gaussData), new[] { 2, half });
        }
        if (points is not null && labels is not null && gauss is not null)
        {
            int k = points.Shape[1];
            bool pad = boxes is null;
            int count = k + (pad ? 1 : 0);
            if (labels.LazySource is null)
            {
                var labelValues = ConversionsHelper.ToDoubles<T>((labels.IsContiguous ? labels : labels.Contiguous()).AsSpan());
                for (int idx = 0; idx < labelValues.Length; idx++)
                {
                    int label = (int)Math.Round(labelValues[idx]);
                    if (label != -1 && label is < 0 or > 3)
                        throw new ArgumentException($"Point label {label} is not -1, 0, 1, 2 or 3.", nameof(labels));
                }
            }
            // Use the same engine-op path for both eager and traced inputs so eager and compiled
            // runs compute identical Fourier features with zero rounding drift.
            Tensor<T> pts = points;
            Tensor<T> lbls = labels;
            if (pad)
            {
                var padPts = new Tensor<T>(new[] { n, 1, 2 });
                var padLbls = new Tensor<T>(new[] { n, 1 });
                padLbls.AsWritableSpan().Fill(NumOps.FromDouble(-1));
                padLbls.MarkModified();
                pts = _engine.TensorConcatenate(new[] { pts, padPts }, 1);
                lbls = _engine.TensorConcatenate(new[] { lbls, padLbls }, 1);
            }
            var norm = _engine.TensorSubtract(
                _engine.TensorMultiplyScalar(
                    _engine.TensorAddScalar(pts, NumOps.FromDouble(0.5)),
                    NumOps.FromDouble(2.0 / c.ImageSize)),
                _engine.TensorFullLike(pts, NumOps.One));
            var angles = _engine.TensorMatMul(_engine.Reshape(norm, new[] { n * count, 2 }), gauss);
            var sinCos = _engine.TensorConcatenate(new[] { _engine.TensorSin(angles), _engine.TensorCos(angles) }, 1);
            var lbls3d = _engine.Reshape(lbls, new[] { n, count, 1 });
            var kinds = new Tensor<T>[5];
            kinds[0] = _engine.TensorEquals(lbls3d, NumOps.FromDouble(-1));
            for (int kind = 1; kind < 5; kind++)
                kinds[kind] = _engine.TensorEquals(lbls3d, NumOps.FromDouble(kind - 1));
            var notPad = _engine.ScalarMinusTensor(NumOps.One, kinds[0]);
            var fourier = _engine.TensorMultiply(
                _engine.Reshape(sinCos, new[] { n, count, p }),
                _engine.TensorBroadcastTo(notPad, new[] { n, count, p }));
            var shape = new[] { n, count, p };
            Tensor<T> Kind(Tensor<T> mask, BiasFreeLinearLayer<T> embedding) => _engine.TensorMultiply(
                _engine.TensorBroadcastTo(mask, shape), _engine.TensorBroadcastTo(_engine.Reshape(Value(embedding), new[] { 1, 1, p }), shape));
            var embedded = _engine.TensorAdd(fourier, Kind(kinds[0], NotAPoint));
            for (int kind = 1; kind < kinds.Length; kind++)
                embedded = _engine.TensorAdd(embedded, Kind(kinds[kind], PointEmbeddings[kind - 1]));
            parts.Add(embedded);
        }
        if (boxes is not null && gauss is not null)
        {
            // Two corner tokens (with the corner embeddings) and SAM 2's third, padding token.
            var boxesContig = boxes.IsContiguous ? boxes : boxes.Contiguous();
            var boxPts = _engine.Reshape(boxesContig, new[] { n * 2, 2 });
            var boxNorm = _engine.TensorSubtract(
                _engine.TensorMultiplyScalar(
                    _engine.TensorAddScalar(boxPts, NumOps.FromDouble(0.5)),
                    NumOps.FromDouble(2.0 / c.ImageSize)),
                _engine.TensorFullLike(boxPts, NumOps.One));
            var boxAngles = _engine.TensorMatMul(boxNorm, gauss);
            var boxSinCos = _engine.TensorConcatenate(new[] { _engine.TensorSin(boxAngles), _engine.TensorCos(boxAngles) }, 1);
            var corners = _engine.Reshape(boxSinCos, new[] { n, 2, p });
            var cornerEmbeddings = _engine.TensorConcatenate(new[]
            {
                _engine.Reshape(Value(PointEmbeddings[2]), new[] { 1, 1, p }), _engine.Reshape(Value(PointEmbeddings[3]), new[] { 1, 1, p }),
            }, 1);
            parts.Add(_engine.TensorAdd(corners, _engine.TensorBroadcastTo(cornerEmbeddings, new[] { n, 2, p })));
            parts.Add(_engine.TensorBroadcastTo(_engine.Reshape(Value(NotAPoint), new[] { 1, 1, p }), new[] { n, 1, p }));
        }
        var sparse = parts.Count == 1 ? parts[0] : _engine.TensorConcatenate(parts.ToArray(), 1);
        Tensor<T> dense;
        if (masks is not null)
        {
            var m = Gelu(ChannelNorm(MaskNorm1, Convolve(MaskConv1, masks, 2, 2, 0)));
            m = Gelu(ChannelNorm(MaskNorm2, Convolve(MaskConv2, m, 2, 2, 0)));
            dense = Convolve(MaskConv3, m, 1, 1, 0);
        }
        else
        {
            dense = _engine.TensorBroadcastTo(_engine.Reshape(Value(NoMask), new[] { 1, p, 1, 1 }), new[] { n, p, g, g });
        }
        return (sparse, dense);
    }

    private Tensor<T> Attend(Attention attention, Tensor<T> q, Tensor<T> k, Tensor<T> v)
    {
        int n = q.Shape[0], tq = q.Shape[1], tk = k.Shape[1];
        var qp = Rows(attention.Query, q);
        int inner = qp.Shape[2], heads = attention.Heads, hd = inner / heads;
        Tensor<T> Heads(Tensor<T> x, int t) => _engine.Reshape(_engine.TensorPermute(_engine.Reshape(x, new[] { n, t, heads, hd }), new[] { 0, 2, 1, 3 }),
            new[] { n * heads, t, hd });
        var scores = _engine.TensorMultiplyScalar(_engine.BatchMatMul(Heads(qp, tq), _engine.TensorPermute(Heads(Rows(attention.Key, k), tk), new[] { 0, 2, 1 })),
            NumOps.FromDouble(1.0 / Math.Sqrt(hd)));
        var context = _engine.BatchMatMul(_engine.Softmax(scores, axis: 2), Heads(Rows(attention.Value, v), tk));
        context = _engine.Reshape(_engine.TensorPermute(_engine.Reshape(context, new[] { n, heads, tq, hd }), new[] { 0, 2, 1, 3 }), new[] { n, tq, inner });
        return Rows(attention.Output, context);
    }

    private Tensor<T> Mlp(DenseLayer<T>[] layers, Tensor<T> x)
    {
        for (int i = 0; i < layers.Length; i++)
        {
            x = layers[i].Forward(x);
            if (i < layers.Length - 1) x = _engine.ReLU(x);
        }
        return x;
    }

    /// <summary>
    /// The mask logits <c>[N, masks, 4·Grid, 4·Grid]</c>, IoU predictions <c>[N, masks]</c> and object-score logits
    /// <c>[N, 1]</c> for N prompts on one image's features: the three ambiguity-aware masks with
    /// <paramref name="multimask"/>; otherwise one mask, chosen as the image predictor does when not training (the
    /// single-mask output if it is stable, else the best of the three).
    /// </summary>
    public (Tensor<T> Logits, Tensor<T> Iou, Tensor<T> ObjectScore) DecodeMasks(Tensor<T> embedding, Tensor<T>? highRes0, Tensor<T>? highRes1,
        Tensor<T> positional, Tensor<T> sparse, Tensor<T> dense, bool multimask, bool primaryOnly = false)
    {
        var (masks, iou, _, objectScore) = DecodeAll(embedding, highRes0, highRes1, positional, sparse, dense);
        var (logits, chosenIou, _) = primaryOnly ? PrimaryMask(masks, iou) : SelectOutputs(masks, iou, multimask);
        return (logits, chosenIou, objectScore);
    }

    // Only the primary mask receives automatic foreground supervision.
    internal (Tensor<T> Logits, Tensor<T> Iou, int Token) PrimaryMask(Tensor<T> masks, Tensor<T> iou)
    {
        int n = masks.Shape[0], side = masks.Shape[2];
        return (_engine.TensorSlice(masks, new[] { 0, 0, 0, 0 }, new[] { n, 1, side, side }),
            _engine.TensorSlice(iou, new[] { 0, 0 }, new[] { n, 1 }), 0);
    }

    /// <summary>
    /// The decoder's outputs selected as the official one returns them: the three ambiguity-aware masks with
    /// <paramref name="multimask"/>; otherwise one mask (when not training, the single-mask output if it is stable,
    /// else the best of the three by predicted IoU). <c>Token</c> is the index of the first output token whose mask
    /// slice is returned (1 for the multimask outputs, 0 otherwise, even when the stability rule picked a multimask
    /// output, as the official decoder does).
    /// </summary>
    public (Tensor<T> Logits, Tensor<T> Iou, int Token) SelectOutputs(Tensor<T> masks, Tensor<T> iou, bool multimask)
    {
        var c = Configuration;
        int n = masks.Shape[0], m = masks.Shape[1], side = masks.Shape[2];
        if (multimask)
            return (_engine.TensorSlice(masks, new[] { 0, 1, 0, 0 }, new[] { n, m - 1, side, side }),
                _engine.TensorSlice(iou, new[] { 0, 1 }, new[] { n, m - 1 }), 1);
        if (Training)
            return PrimaryMask(masks, iou);

        // Dynamic multimask via stability: keep the single-mask output where its stability (the area above +δ over the
        // area above −δ) reaches the threshold, else the multimask output with the highest predicted IoU.
        // A captured program must choose again on every invocation. Keep the comparisons,
        // the strict IoU tie break and the per-image choices in the tensor graph.
        var (primary, primaryScore, _) = PrimaryMask(masks, iou);
        if (m < 2) return (primary, primaryScore, 0);
        var axes = new[] { 2, 3 };
        var above = _engine.ReduceSum(_engine.TensorGreaterThan(primary, NumOps.FromDouble(c.StabilityDelta)), axes, false);
        var within = _engine.ReduceSum(_engine.TensorGreaterThan(primary, NumOps.FromDouble(-c.StabilityDelta)), axes, false);
        // Zero area is stable. Compare areas directly to avoid division by zero.
        var unstable = _engine.TensorLessThan(above, _engine.TensorMultiplyScalar(within, NumOps.FromDouble(c.StabilityThreshold)));
        var chosen = primary;
        var score = primaryScore;
        for (int k = 1; k < m; k++)
        {
            var candidate = _engine.TensorSlice(iou, new[] { 0, k }, new[] { n, 1 });
            var use = k == 1 ? unstable : _engine.TensorMultiply(unstable, _engine.TensorGreaterThan(candidate, score));
            var logits = _engine.TensorSlice(masks, new[] { 0, k, 0, 0 }, new[] { n, 1, side, side });
            chosen = _engine.TensorWhere(_engine.TensorBroadcastTo(_engine.Reshape(use, new[] { n, 1, 1, 1 }),
                primary.Shape.ToArray()), logits, chosen);
            score = _engine.TensorWhere(use, candidate, score);
        }
        return (chosen, score, 0);
    }

    /// <summary>
    /// Every output of the mask decoder for N prompts: the mask logits <c>[N, MaskTokens, 4·Grid, 4·Grid]</c>, the IoU
    /// predictions <c>[N, MaskTokens]</c>, the mask tokens after the two-way transformer <c>[N, MaskTokens, Dim]</c> (the
    /// video model's object pointers come from them) and the object-score logits <c>[N, 1]</c>.
    /// </summary>
    public (Tensor<T> Masks, Tensor<T> Iou, Tensor<T> Tokens, Tensor<T> ObjectScore) DecodeAll(Tensor<T> embedding, Tensor<T>? highRes0, Tensor<T>? highRes1,
        Tensor<T> positional, Tensor<T> sparse, Tensor<T> dense)
    {
        var c = Configuration;
        int n = sparse.Shape[0], p = c.Dim, g = c.Grid, hw = g * g, m = c.MaskTokens;
        var output = _engine.TensorConcatenate(new[]
        {
            _engine.Reshape(Value(ObjectToken), new[] { 1, 1, p }), _engine.Reshape(Value(IouToken), new[] { 1, 1, p }), _engine.Reshape(Value(MaskTokenTable), new[] { 1, m, p }),
        }, 1);
        var tokens = _engine.TensorConcatenate(new[] { _engine.TensorBroadcastTo(output, new[] { n, 2 + m, p }), sparse }, 1);
        var src = _engine.TensorAdd(_engine.TensorBroadcastTo(embedding, new[] { n, p, g, g }), dense);
        Tensor<T> Sequence(Tensor<T> x) => _engine.TensorPermute(_engine.Reshape(x, new[] { x.Shape[0], p, hw }), new[] { 0, 2, 1 });
        var keys = Sequence(src);
        var keyPositional = Sequence(_engine.TensorBroadcastTo(positional, new[] { n, p, g, g }));
        var queries = tokens;
        var queryPositional = tokens;
        foreach (var block in TwoWayBlocks)
        {
            if (block.SkipFirstPositional)
            {
                queries = Attend(block.SelfAttention, queries, queries, queries);
            }
            else
            {
                var qp = _engine.TensorAdd(queries, queryPositional);
                queries = _engine.TensorAdd(queries, Attend(block.SelfAttention, qp, qp, queries));
            }
            queries = Rows(block.Norm1, queries);
            queries = Rows(block.Norm2, _engine.TensorAdd(queries,
                Attend(block.TokenToImage, _engine.TensorAdd(queries, queryPositional), _engine.TensorAdd(keys, keyPositional), keys)));
            queries = Rows(block.Norm3, _engine.TensorAdd(queries, Rows(block.Mlp2, _engine.ReLU(Rows(block.Mlp1, queries)))));
            keys = Rows(block.Norm4, _engine.TensorAdd(keys,
                Attend(block.ImageToToken, _engine.TensorAdd(keys, keyPositional), _engine.TensorAdd(queries, queryPositional), queries)));
        }
        queries = Rows(FinalNorm, _engine.TensorAdd(queries,
            Attend(FinalAttention, _engine.TensorAdd(queries, queryPositional), _engine.TensorAdd(keys, keyPositional), keys)));

        var image = _engine.Reshape(_engine.TensorPermute(keys, new[] { 0, 2, 1 }), new[] { n, p, g, g });
        // The transposed convolutions resolve their engine through the active model lease.
        // Carry the bound device's recorder into both pixel shuffles so their inputs
        // remain live when the compiled program receives a different image.
        using var recordingLease = _engine is AiDotNet.Tensors.Engines.Export.TracingEngine recorder
            && !ReferenceEquals(AiDotNet.Engines.ModelEngineLease.Current?.Engine, recorder)
            ? AiDotNet.Engines.ModelEngineLease.Create(recorder, ownsEngine: false,
                options: AiDotNet.Engines.ModelEngineLease.CurrentOptions)
            : null;
        using var recordingScope = recordingLease?.Enter();
        Tensor<T> up;
        if (highRes0 is null || highRes1 is null)
        {
            // Without high-resolution features (EfficientTAM): the two transposed convolutions alone.
            up = Gelu(ChannelNorm(UpscaleNorm, Upscale1.Forward(image)));
            up = Gelu(Upscale2.Forward(up));
        }
        else
        {
            var s1 = _engine.TensorBroadcastTo(highRes1, new[] { n, highRes1.Shape[1], highRes1.Shape[2], highRes1.Shape[3] });
            var s0 = _engine.TensorBroadcastTo(highRes0, new[] { n, highRes0.Shape[1], highRes0.Shape[2], highRes0.Shape[3] });
            up = Gelu(ChannelNorm(UpscaleNorm, _engine.TensorAdd(Upscale1.Forward(image), s1)));
            up = Gelu(_engine.TensorAdd(Upscale2.Forward(up), s0));                                        // [N, p/8, 4g, 4g]
        }
        int side = 4 * g, low = p / 8;
        Tensor<T> Token(int index) => _engine.Reshape(_engine.TensorSlice(queries, new[] { 0, index, 0 }, new[] { n, 1, p }), new[] { n, p });
        var weights = new Tensor<T>[m];
        for (int i = 0; i < m; i++) weights[i] = _engine.Reshape(Mlp(Hypernetworks[i], Token(2 + i)), new[] { n, 1, low });
        var masks = _engine.Reshape(_engine.BatchMatMul(_engine.TensorConcatenate(weights, 1), _engine.Reshape(up, new[] { n, low, side * side })),
            new[] { n, m, side, side });
        var iou = _engine.Sigmoid(Mlp(IouHead, Token(1)));
        var objectScore = Mlp(ObjectHead, Token(0));
        var maskTokens = _engine.TensorSlice(queries, new[] { 0, 2, 0 }, new[] { n, m, p });
        return (masks, iou, maskTokens, objectScore);
    }

    /// <summary>The image predictor's postprocessing: low-resolution logits bilinearly resized (align_corners false) to
    /// the original image size.</summary>
    public Tensor<T> Postprocess(Tensor<T> logits, int originalHeight, int originalWidth)
        => SpatialResampling.Resize(_engine, logits, originalHeight, originalWidth);

    /// <summary>The official preprocessing of images <c>[B, 3, ImageSize, ImageSize]</c> in [0, 1]: normalized by the
    /// ImageNet mean and std.</summary>
    public Tensor<T> Normalize(Tensor<T> images)
    {
        var c = Configuration;
        var mean = new Tensor<T>(new[] { 1, 3, 1, 1 }, new Vector<T>(c.PixelMean.Select(NumOps.FromDouble).ToArray()));
        var inverse = new Tensor<T>(new[] { 1, 3, 1, 1 }, new Vector<T>(c.PixelStd.Select(s => NumOps.FromDouble(1 / s)).ToArray()));
        var shape = images.Shape.ToArray();
        return _engine.TensorMultiply(_engine.TensorSubtract(images, _engine.TensorBroadcastTo(mean, shape)), _engine.TensorBroadcastTo(inverse, shape));
    }

    /// <summary>
    /// The reference initialization (Hugging Face <c>Sam2PreTrainedModel._init_weights</c>): linear and convolution
    /// weights and embeddings N(0, 0.02²) with zero biases, layer norms unit, the Hiera position embeddings zero, and the
    /// prompt encoder's random Fourier matrix N(0, 1) (scale 1), shared with the image positional encoding. The video
    /// modules' learned tokens (no-object pointer, memory slot and occlusion encodings) start at zero, and the fuser's
    /// layer scales at the official 1e-6 (Hugging Face's port zeroes them, which would leave the fuser untrainable).
    /// </summary>
    public void InitializeLikeReference(Random random)
    {
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        double[]? fourier = null;
        LoadTorchWeights((name, shape) =>
        {
            int count = shape.Aggregate(1, (a, s) => a * s);
            var values = new double[count];
            if (name.EndsWith("positional_embedding", StringComparison.Ordinal))
                return (double[])(fourier ??= Enumerable.Range(0, count).Select(_ => Normal()).ToArray()).Clone();
            if (name == "vision_encoder.backbone.pos_embed" && Configuration.PlainVit)
            {
                // ViTDet's absolute position table starts from trunc_normal(std 0.02).
                for (int i = 0; i < count; i++) values[i] = 0.02 * Math.Max(-2.0, Math.Min(2.0, Normal()));
                return values;
            }
            if (name.Contains("pos_embed") || name == "no_memory_embedding") return values;
            if (name.EndsWith(".scale", StringComparison.Ordinal))
            {
                for (int i = 0; i < count; i++) values[i] = Configuration.Memory!.LayerScale;
                return values;
            }
            bool weight = name.EndsWith(".weight", StringComparison.Ordinal);
            if (name.Contains("layer_norm"))
            {
                if (weight) for (int i = 0; i < count; i++) values[i] = 1.0;
                return values;
            }
            if (weight) for (int i = 0; i < count; i++) values[i] = 0.02 * Normal();
            return values;
        });
    }

    /// <summary>Loads a Hugging Face <c>Sam2Model</c> state dict (as converted from the official checkpoints).</summary>
    public void LoadTorchWeights(Func<string, int[], double[]> read) => LoadTorchWeights(TorchTensorSource.From(read));

    /// <summary>Loads a Hugging Face <c>Sam2Model</c> state dict straight from <paramref name="source"/> into the layers.</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        var c = Configuration;
        int p = c.Dim, d0 = c.EmbedDims[0];
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs)
            => TorchParameters.Linear(_engine, layer, inputs, outputs, source, $"{name}.weight", $"{name}.bias");
        void Conv(DenseLayer<T> layer, string name, int inputs, int outputs, int kernel)
            => TorchParameters.Linear(_engine, layer, inputs * kernel * kernel, outputs, source, $"{name}.weight", $"{name}.bias",
                new[] { outputs, inputs, kernel, kernel });
        void Norm(LayerNormalizationLayer<T> norm, string name, int dim)
            => TorchParameters.LayerNorm(_engine, norm, source, $"{name}.weight", $"{name}.bias");
        void Values(BiasFreeLinearLayer<T> holder, string name, int[] shape)
            => TorchParameters.Linear(holder, 1, shape.Aggregate(1, (a, b) => a * b), source, name, shape);
        void Attention(Attention a, string name, int inner)
        {
            Linear(a.Query, $"{name}.q_proj", p, inner);
            Linear(a.Key, $"{name}.k_proj", p, inner);
            Linear(a.Value, $"{name}.v_proj", p, inner);
            Linear(a.Output, $"{name}.o_proj", inner, p);
        }
        void FeedForward(DenseLayer<T>[] layers, string name, int inputs, int hidden, int outputs)
        {
            Linear(layers[0], $"{name}.proj_in", inputs, hidden);
            for (int i = 1; i < layers.Length - 1; i++) Linear(layers[i], $"{name}.layers.{i - 1}", hidden, hidden);
            Linear(layers[^1], $"{name}.proj_out", hidden, outputs);
        }

        const string backbone = "vision_encoder.backbone";
        Conv(PatchProjection, $"{backbone}.patch_embed.projection", c.Channels, d0, c.PatchKernel);
        if (c.PlainVit)
        {
            Values(VitPosition!, $"{backbone}.pos_embed", new[] { 1, c.VitPositionGrid * c.VitPositionGrid + 1, d0 });
            TorchParameters.Linear(VitNeckConv1!, d0, p, source, "vision_encoder.neck.convs.0.conv_1x1.weight", new[] { p, d0, 1, 1 });
            Norm(VitNeckNorm1!, "vision_encoder.neck.convs.0.layer_norm_0", p);
            TorchParameters.Linear(VitNeckConv2!, 9 * p, p, source, "vision_encoder.neck.convs.0.conv_3x3.weight", new[] { p, p, 3, 3 });
            Norm(VitNeckNorm2!, "vision_encoder.neck.convs.0.layer_norm_1", p);
        }
        else
        {
            Values(BackgroundPosition!, $"{backbone}.pos_embed", new[] { 1, d0, c.BackgroundPositionSize, c.BackgroundPositionSize });
            Values(WindowPosition!, $"{backbone}.pos_embed_window", new[] { 1, d0, c.WindowSizes[0], c.WindowSizes[0] });
        }
        for (int i = 0; i < Blocks.Count; i++)
        {
            var b = Blocks[i];
            string n = $"{backbone}.blocks.{i}";
            Norm(b.Norm1, $"{n}.layer_norm1", b.Dim);
            Linear(b.Qkv, $"{n}.attn.qkv", b.Dim, 3 * b.DimOut);
            Linear(b.Projection, $"{n}.attn.proj", b.DimOut, b.DimOut);
            if (b.Shortcut is not null) Linear(b.Shortcut, $"{n}.proj", b.Dim, b.DimOut);
            Norm(b.Norm2, $"{n}.layer_norm2", b.DimOut);
            Linear(b.Mlp1, $"{n}.mlp.proj_in", b.DimOut, (int)(b.DimOut * c.MlpRatio));
            Linear(b.Mlp2, $"{n}.mlp.proj_out", (int)(b.DimOut * c.MlpRatio), b.DimOut);
        }
        for (int i = 0; i < NeckConvs.Count; i++)
            Conv(NeckConvs[i], $"vision_encoder.neck.convs.{i}", c.EmbedDims[c.EmbedDims.Length - 1 - i], p, 1);
        if (HighRes0 is not null) Conv(HighRes0, "mask_decoder.conv_s0", p, p / 8, 1);
        if (HighRes1 is not null) Conv(HighRes1, "mask_decoder.conv_s1", p, p / 4, 1);
        Values(NoMemory, "no_memory_embedding", new[] { 1, 1, p });

        var gaussian = source.Read("prompt_encoder.shared_embedding.positional_embedding", new[] { 2, p / 2 });
        for (int i = 0; i < 2; i++) for (int j = 0; j < p / 2; j++) _gaussian[i, j] = gaussian[i * (p / 2) + j];
        if (source.Contains("prompt_encoder.point_embed.weight"))
        {
            var points = source.Read("prompt_encoder.point_embed.weight", new[] { 4, p });
            for (int i = 0; i < 4; i++) TorchParameters.Linear(PointEmbeddings[i], 1, p, points.Skip(i * p).Take(p).ToArray());
        }
        else
        {
            // The official checkpoints keep one table per point label.
            for (int i = 0; i < 4; i++) Values(PointEmbeddings[i], $"prompt_encoder.point_embed.{i}.weight", new[] { 1, p });
        }
        Values(NotAPoint, "prompt_encoder.not_a_point_embed.weight", new[] { 1, p });
        Values(NoMask, "prompt_encoder.no_mask_embed.weight", new[] { 1, p });
        Conv(MaskConv1, "prompt_encoder.mask_embed.conv1", 1, c.MaskInChannels / 4, 2);
        Norm(MaskNorm1, "prompt_encoder.mask_embed.layer_norm1", c.MaskInChannels / 4);
        Conv(MaskConv2, "prompt_encoder.mask_embed.conv2", c.MaskInChannels / 4, c.MaskInChannels, 2);
        Norm(MaskNorm2, "prompt_encoder.mask_embed.layer_norm2", c.MaskInChannels);
        Conv(MaskConv3, "prompt_encoder.mask_embed.conv3", c.MaskInChannels, p, 1);

        Values(ObjectToken, "mask_decoder.obj_score_token.weight", new[] { 1, p });
        Values(IouToken, "mask_decoder.iou_token.weight", new[] { 1, p });
        Values(MaskTokenTable, "mask_decoder.mask_tokens.weight", new[] { c.MaskTokens, p });
        int inner = p / c.AttentionDownsample;
        for (int i = 0; i < TwoWayBlocks.Count; i++)
        {
            var b = TwoWayBlocks[i];
            string n = $"mask_decoder.transformer.layers.{i}";
            Attention(b.SelfAttention, $"{n}.self_attn", p);
            Norm(b.Norm1, $"{n}.layer_norm1", p);
            Attention(b.TokenToImage, $"{n}.cross_attn_token_to_image", inner);
            Norm(b.Norm2, $"{n}.layer_norm2", p);
            Linear(b.Mlp1, $"{n}.mlp.proj_in", p, c.DecoderMlp);
            Linear(b.Mlp2, $"{n}.mlp.proj_out", c.DecoderMlp, p);
            Norm(b.Norm3, $"{n}.layer_norm3", p);
            Norm(b.Norm4, $"{n}.layer_norm4", p);
            Attention(b.ImageToToken, $"{n}.cross_attn_image_to_token", inner);
        }
        Attention(FinalAttention, "mask_decoder.transformer.final_attn_token_to_image", inner);
        Norm(FinalNorm, "mask_decoder.transformer.layer_norm_final_attn", p);
        Upscale1.Load(source, "mask_decoder.upscale_conv1.weight", "mask_decoder.upscale_conv1.bias");
        Norm(UpscaleNorm, "mask_decoder.upscale_layer_norm", p / 4);
        Upscale2.Load(source, "mask_decoder.upscale_conv2.weight", "mask_decoder.upscale_conv2.bias");
        for (int i = 0; i < Hypernetworks.Count; i++)
            FeedForward(Hypernetworks[i], $"mask_decoder.output_hypernetworks_mlps.{i}", p, p, p / 8);
        FeedForward(IouHead, "mask_decoder.iou_prediction_head", p, c.IouHidden, c.MaskTokens);
        FeedForward(ObjectHead, "mask_decoder.pred_obj_score_head", p, p, 1);
        if (c.Memory is not null) LoadMemoryWeights(source);
    }
}

namespace AiDotNet.ComputerVision.Segmentation.Efficient;

/// <summary>
/// PIDNet's training objective, as the official <c>FullModel</c> (utils/utils.py) and <c>utils/criterion.py</c> compute it
/// with the Cityscapes configurations: every output is resized to the labels (bilinear), then
/// <c>loss_s</c> = 0.4 · CE(P head) + 1.0 · OHEM-CE(main) (<c>BALANCE_WEIGHTS</c> [0.4, 1.0]),
/// <c>loss_b</c> = 20 · class-balanced BCE(boundary head, boundary labels) (<c>BondaryLoss</c>), and
/// <c>loss_sb</c> = OHEM-CE(main) over the pixels whose boundary probability exceeds 0.8 (<c>SB_WEIGHTS</c> 1.0); the
/// sum is the loss. OHEM keeps the pixels whose target-class probability is below max(0.9, the 131072nd smallest).
/// </summary>
/// <remarks>
/// <para>The selections (OHEM's hard pixels, the boundary-attention pixels, the boundary labels and their class
/// balance) are read from the step's values on the host, as the reference does with <c>sort</c> and boolean
/// indexing, and the gradient flows through the selected terms only. The two selections that read predictions are
/// declared through <see cref="Training.CompiledStepHostValue{T}"/>, so a compiled plan selects again every step.</para>
/// <para>Boundary labels: the reference runs OpenCV's Canny on the label map, clears a 6-pixel border and dilates with
/// a 4x4 kernel. On a piecewise-constant label map Canny marks the label transitions; this marks a pixel whose label
/// differs from its right or lower neighbour, then applies the same border and the same 4x4 dilation (anchor 2, 2).</para>
/// <para>Soft or one-hot channel targets are accepted: the cross-entropy is −Σ y·log p, and the class OHEM ranks by
/// and the label the boundaries are drawn from is the target's largest channel. A pixel with no target mass (or the
/// ignored label) is ignored, as the reference ignores label 255.</para>
/// </remarks>
internal static class PIDNetObjective<T>
{
    internal const double AuxiliaryWeight = 0.4;
    internal const double OhemThreshold = 0.9;
    internal const int OhemMinKept = 131072;
    internal const double BoundaryWeight = 20.0;
    internal const double BoundaryAttention = 0.8;
    internal const int EdgeBorder = 6;
    internal const int EdgeDilation = 4;

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>The objective for the network's outputs at 1/8 and a target <c>[B, K, H, W]</c> (one-hot or soft, zero
    /// at ignored pixels) with its optional mask of scored pixels <c>[B, 1, H, W]</c>.</summary>
    internal static Tensor<T> Compute(IEngine engine, Tensor<T> main, Tensor<T> detail, Tensor<T> boundary, Tensor<T> target, Tensor<T>? valid)
    {
        int batch = target.Shape[0], classes = target.Shape[1], height = target.Shape[2], width = target.Shape[3];
        Tensor<T> Fit(Tensor<T> x) => x.Shape[2] == height && x.Shape[3] == width ? x : SpatialResampling.Resize(engine, x, height, width);
        main = Fit(main);
        detail = Fit(detail);
        boundary = Fit(boundary);

        var labels = Labels(target, valid, batch, classes, height, width);
        var scored = labels.Select(l => l >= 0).ToArray();
        int scoredCount = scored.Count(s => s);

        var pixelLossMain = PixelCrossEntropy(engine, main, target);
        var detailLoss = MaskedMean(engine, PixelCrossEntropy(engine, detail, target), scored, scoredCount, batch, height, width);
        // Each selection's pixel weights: 1 / count on its pixels, 0 elsewhere.
        var labelMap = new Tensor<double>(labels.Select(l => (double)l).ToArray(), new[] { batch, height, width }).Cast<T>();
        var selections = Training.CompiledStepHostValue<T>.Compute("PIDNetPixelSelections",
            new[] { main, boundary, labelMap }, new[] { 2, batch, height, width },
            (inputs, output) => FillSelections(inputs[0], inputs[1], inputs[2], classes, height, width, output));
        Tensor<T> Selected(int row) => engine.ReduceSum(engine.TensorMultiply(pixelLossMain, engine.Reshape(
            engine.TensorNarrow(selections, 0, row, 1), new[] { batch, height, width })), new[] { 0, 1, 2 }, false);
        var ohem = Selected(0);

        var edges = BoundaryLabels(labels, batch, height, width);
        var boundaryLoss = BalancedBce(engine, boundary, edges);

        var boundaryOhem = Selected(1);

        var total = engine.TensorAdd(engine.TensorMultiplyScalar(detailLoss, NumOps.FromDouble(AuxiliaryWeight)), ohem);
        total = engine.TensorAdd(total, engine.TensorMultiplyScalar(boundaryLoss, NumOps.FromDouble(BoundaryWeight)));
        return engine.TensorAdd(total, boundaryOhem);
    }

    // The weights of OHEM over the scored pixels (row 0) and over the boundary-attention pixels (row 1).
    private static void FillSelections(Tensor<T> main, Tensor<T> boundary, Tensor<T> labelMap, int classes, int height, int width,
        Tensor<T> output)
    {
        var labels = labelMap.Contiguous().Cast<double>().ToArray().Select(l => (int)Math.Round(l)).ToArray();
        var probabilities = TargetProbabilities(main, labels, classes, height, width);
        var scored = labels.Select(l => l >= 0).ToArray();
        var boundaryValues = boundary.Contiguous().Cast<double>().ToArray();
        var attended = scored.Select((s, i) => s && 1.0 / (1.0 + Math.Exp(-boundaryValues[i])) > BoundaryAttention).ToArray();
        var weights = Weights(Ohem(probabilities, scored)).Concat(Weights(Ohem(probabilities, attended))).ToArray();
        new Tensor<double>(weights, new[] { weights.Length }).Cast<T>().AsSpan().CopyTo(output.AsWritableSpan());
    }

    private static IEnumerable<double> Weights(bool[] mask)
    {
        int count = mask.Count(m => m);
        double weight = count > 0 ? 1.0 / count : 0.0;
        return mask.Select(m => m ? weight : 0.0);
    }

    // The class of each pixel (the target's largest channel), or -1 where it is ignored.
    internal static int[] Labels(Tensor<T> target, Tensor<T>? valid, int batch, int classes, int height, int width)
    {
        var t = target.Contiguous().Cast<double>().ToArray();
        var v = valid?.Contiguous().Cast<double>().ToArray();
        int plane = height * width;
        var labels = new int[batch * plane];
        for (int b = 0; b < batch; b++)
            for (int i = 0; i < plane; i++)
            {
                int best = -1;
                double bestValue = 0, mass = 0;
                for (int k = 0; k < classes; k++)
                {
                    double value = t[(b * classes + k) * plane + i];
                    mass += value;
                    if (best < 0 || value > bestValue)
                    {
                        best = k;
                        bestValue = value;
                    }
                }
                bool kept = mass > 0 && (v is null || v[b * plane + i] > 0);
                labels[b * plane + i] = kept ? best : -1;
            }
        return labels;
    }

    // −Σ_k y_k log softmax(x)_k per pixel, [B, H, W].
    private static Tensor<T> PixelCrossEntropy(IEngine engine, Tensor<T> logits, Tensor<T> target)
        => engine.TensorNegate(engine.ReduceSum(engine.TensorMultiply(target, engine.TensorLogSoftmax(logits, axis: 1)), new[] { 1 }, false));

    // softmax(logits) at each scored pixel's class (0 elsewhere), read on the host.
    private static double[] TargetProbabilities(Tensor<T> logits, int[] labels, int classes, int height, int width)
    {
        var x = logits.Contiguous().Cast<double>().ToArray();
        int plane = height * width;
        var p = new double[labels.Length];
        for (int n = 0; n < labels.Length; n++)
        {
            if (labels[n] < 0) continue;
            int b = n / plane, i = n % plane;
            double max = double.NegativeInfinity;
            for (int k = 0; k < classes; k++) max = Math.Max(max, x[(b * classes + k) * plane + i]);
            double sum = 0;
            for (int k = 0; k < classes; k++) sum += Math.Exp(x[(b * classes + k) * plane + i] - max);
            p[n] = Math.Exp(x[(b * classes + labels[n]) * plane + i] - max) / sum;
        }
        return p;
    }

    // OhemCrossEntropy._ohem_forward's selection among the candidate pixels.
    internal static bool[] Ohem(double[] probabilities, bool[] candidates)
    {
        var sorted = probabilities.Where((_, i) => candidates[i]).OrderBy(v => v).ToArray();
        var kept = new bool[probabilities.Length];
        if (sorted.Length == 0) return kept;
        double threshold = Math.Max(sorted[Math.Min(OhemMinKept, sorted.Length - 1)], OhemThreshold);
        for (int i = 0; i < kept.Length; i++) kept[i] = candidates[i] && probabilities[i] < threshold;
        return kept;
    }

    // The mean of the masked pixel losses; 0 (still on the tape) when no pixel is selected, where the reference's mean
    // of an empty selection is NaN.
    private static Tensor<T> MaskedMean(IEngine engine, Tensor<T> pixelLoss, bool[] mask, int count, int batch, int height, int width)
    {
        double w = count > 0 ? 1.0 / count : 0.0;
        var weights = new Tensor<double>(mask.Select(m => m ? w : 0.0).ToArray(), new[] { batch, height, width }).Cast<T>();
        var weighted = engine.TensorMultiply(pixelLoss, weights);
        return engine.ReduceSum(weighted, new[] { 0, 1, 2 }, false);
    }

    // Label transitions, cleared within the border, dilated with a 4x4 kernel (the reference's Canny, edge_pad and
    // cv2.dilate). Ignored pixels count as their own label, as the reference's 255 does.
    internal static bool[] BoundaryLabels(int[] labels, int batch, int height, int width)
    {
        int plane = height * width;
        var edges = new bool[labels.Length];
        var transitions = new bool[plane];
        for (int b = 0; b < batch; b++)
        {
            Array.Clear(transitions, 0, plane);
            for (int y = EdgeBorder; y < height - EdgeBorder; y++)
                for (int x = EdgeBorder; x < width - EdgeBorder; x++)
                {
                    int l = labels[b * plane + y * width + x];
                    transitions[y * width + x] = (x + 1 < width && labels[b * plane + y * width + x + 1] != l)
                        || (y + 1 < height && labels[b * plane + (y + 1) * width + x] != l);
                }
            int anchor = EdgeDilation / 2;
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                {
                    bool on = false;
                    for (int dy = -anchor; dy < EdgeDilation - anchor && !on; dy++)
                        for (int dx = -anchor; dx < EdgeDilation - anchor && !on; dx++)
                        {
                            int yy = y + dy, xx = x + dx;
                            on = yy >= 0 && yy < height && xx >= 0 && xx < width && transitions[yy * width + xx];
                        }
                    edges[b * plane + y * width + x] = on;
                }
        }
        return edges;
    }

    // weighted_bce: binary cross-entropy with logits, each boundary pixel weighted by the fraction of non-boundary
    // pixels and each other pixel by the fraction of boundary pixels, averaged over all pixels.
    private static Tensor<T> BalancedBce(IEngine engine, Tensor<T> logits, bool[] edges)
    {
        int n = edges.Length, positives = edges.Count(e => e);
        double positiveWeight = (double)(n - positives) / n, negativeWeight = (double)positives / n;
        var shape = logits.Shape.ToArray();
        var targets = new Tensor<double>(edges.Select(e => e ? 1.0 : 0.0).ToArray(), shape).Cast<T>();
        var weights = new Tensor<double>(edges.Select(e => (e ? positiveWeight : negativeWeight) / n).ToArray(), shape).Cast<T>();
        // max(x, 0) − x·y + log(1 + exp(−|x|)), as binary_cross_entropy_with_logits.
        var stable = engine.TensorAdd(engine.ReLU(logits),
            engine.TensorLog(engine.TensorAddScalar(engine.TensorExp(engine.TensorNegate(engine.TensorAbs(logits))), NumOps.One)));
        var bce = engine.TensorSubtract(stable, engine.TensorMultiply(logits, targets));
        return engine.ReduceSum(engine.TensorMultiply(bce, weights), Enumerable.Range(0, shape.Length).ToArray(), false);
    }
}

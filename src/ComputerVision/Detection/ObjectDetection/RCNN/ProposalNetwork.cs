using System.IO;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.Losses;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors.Engines;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;

/// <summary>
/// The region proposal network of torchvision's Faster and Mask R-CNN (<c>RegionProposalNetwork</c>): a 3x3 convolution
/// shared by the pyramid levels, one objectness logit and four deltas per anchor, for a batch of images.
/// </summary>
internal sealed class ProposalNetwork<T> : CvParameterModule<T>
{
    private static readonly double[] UnitWeights = { 1, 1, 1, 1 };

    private readonly RcnnSettings _settings;
    private readonly int _channels;
    private readonly Conv2D<T> _conv;
    private readonly Conv2D<T> _objectness;
    private readonly Conv2D<T> _deltas;

    internal ProposalNetwork(int channels, RcnnSettings settings)
    {
        _settings = settings;
        int anchors = settings.AspectRatios.Length;
        _channels = channels;
        _conv = new Conv2D<T>(channels, channels, kernelSize: 3, padding: 1);
        _objectness = new Conv2D<T>(channels, anchors, kernelSize: 1);
        _deltas = new Conv2D<T>(channels, 4 * anchors, kernelSize: 1);
        foreach (var layer in new[] { _conv, _objectness, _deltas }) layer.Layer.ResolveFromShape(new[] { 1, channels, 8, 8 });
    }

    /// <inheritdoc/>
    protected override IEnumerable<IParameterSource<T>?> ParameterChildren() => new IParameterSource<T>?[] { _conv, _objectness, _deltas };

    /// <summary>What one forward pass predicts.</summary>
    /// <param name="Objectness">Logits <c>[batch, anchors, 1]</c>.</param>
    /// <param name="Deltas">Box deltas <c>[batch, anchors, 4]</c>.</param>
    /// <param name="Anchors">The anchors, shared by the images.</param>
    /// <param name="LevelCounts">The anchors of each pyramid level.</param>
    internal sealed record Output(Tensor<T> Objectness, Tensor<T> Deltas, double[] Anchors, int[] LevelCounts);

    /// <summary>Runs the head on P2 to P5 and on P6, which is P5 subsampled by two.</summary>
    internal Output Forward(IReadOnlyList<Tensor<T>> pyramid, int inputHeight, int inputWidth)
    {
        var levels = new List<Tensor<T>>(pyramid) { CvTensorOps<T>.MaxPoolPadded(pyramid[pyramid.Count - 1], 1, 2, 0) };
        var engine = AiDotNetEngine.Current;
        var objectness = new Tensor<T>[levels.Count];
        var deltas = new Tensor<T>[levels.Count];
        var counts = new int[levels.Count];
        for (int l = 0; l < levels.Count; l++)
        {
            int batch = levels[l].Shape[0], height = levels[l].Shape[2], width = levels[l].Shape[3];
            var x = engine.ReLU(_conv.Forward(levels[l]));
            objectness[l] = RPN<T>.ReshapeRPNOutput(_objectness.Forward(x), batch, height, width, 1);
            deltas[l] = RPN<T>.ReshapeRPNOutput(_deltas.Forward(x), batch, height, width, 4);
            counts[l] = height * width * _settings.AspectRatios.Length;
        }
        return new Output(engine.TensorConcatenate(objectness, 1), engine.TensorConcatenate(deltas, 1),
            RcnnBoxes.Anchors(levels.Select(l => (l.Shape[2], l.Shape[3])).ToArray(), _settings.AnchorSizes, _settings.AspectRatios,
                inputHeight, inputWidth, _settings.TorchvisionAnchors), counts);
    }

    /// <summary>
    /// <c>filter_proposals</c>: of each image the best <paramref name="candidates"/> anchors per level, decoded, clipped to the
    /// image, suppressed within their level and cut to the best <paramref name="limit"/> over all levels, best first.
    /// </summary>
    internal List<double[]> Proposals(Output output, RcnnBoxes.Frame frame, int candidates, int limit)
    {
        var logits = output.Objectness.Contiguous().Cast<double>().ToArray();
        var deltas = output.Deltas.Contiguous().Cast<double>().ToArray();
        int batch = output.Objectness.Shape[0], anchors = output.Objectness.Shape[1];
        var images = new double[batch][];
        System.Threading.Tasks.Parallel.For(0, batch, b =>
        {
            var boxes = new List<(double Score, double X1, double Y1, double X2, double Y2)>();
            int start = 0;
            foreach (int count in output.LevelCounts)
            {
                var keys = new double[count];
                var order = new int[count];
                for (int i = 0; i < count; i++)
                {
                    keys[i] = -logits[(b * anchors) + start + i];
                    order[i] = start + i;
                }
                Array.Sort(keys, order);
                // Equal scores keep the anchors' order, which the unstable sort leaves open.
                for (int i = 0; i < count;)
                {
                    int next = i + 1;
                    while (next < count && keys[next] == keys[i]) next++;
                    if (next - i > 1) Array.Sort(order, i, next - i);
                    i = next;
                }

                var level = new double[4 * Math.Min(count, candidates)];
                var scores = new double[level.Length / 4];
                int kept = 0;
                for (int i = 0; i < scores.Length; i++)
                {
                    RcnnBoxes.Decode(output.Anchors, 4 * order[i], deltas, 4 * ((b * anchors) + order[i]), UnitWeights, level, 4 * kept,
                        _settings.LowestDelta);
                    RcnnBoxes.Clip(level, 4 * kept, frame);
                    if (!(level[(4 * kept) + 2] - level[4 * kept] >= _settings.MinimumProposalSide)
                        || !(level[(4 * kept) + 3] - level[(4 * kept) + 1] >= _settings.MinimumProposalSide)) continue;
                    scores[kept++] = -keys[i];
                }
                foreach (int k in RcnnBoxes.Suppress(level, kept, _settings.NmsThreshold, limit))
                    boxes.Add((scores[k], level[4 * k], level[(4 * k) + 1], level[(4 * k) + 2], level[(4 * k) + 3]));
                start += count;
            }
            // OrderByDescending is stable, as torch's sort of the merged levels is on the CPU.
            images[b] = boxes.OrderByDescending(box => box.Score).Take(limit)
                .SelectMany(box => new[] { box.X1, box.Y1, box.X2, box.Y2 }).ToArray();
        });
        return images.ToList();
    }

    /// <summary>
    /// The proposal loss: binary cross-entropy averaged over the anchors sampled from every image, plus the smooth L1
    /// of the matched anchors' deltas divided by the same number (Detectron2: by the number asked for).
    /// </summary>
    internal Tensor<T> Loss(Output output, IReadOnlyList<IReadOnlyList<double[]>> gold, RcnnBoxes.Frame frame,
        TwoStageDetectionLossOptions options, Random random)
    {
        int anchors = output.Objectness.Shape[1];
        var positive = new List<int>();
        var negative = new List<int>();
        var targets = new List<double>();
        for (int b = 0; b < gold.Count; b++)
        {
            var matches = Match(output.Anchors, gold[b], frame, options);
            var (drawnPositive, drawnNegative) = RcnnBoxes.Sample(matches, options.RpnBatchSizePerImage, options.RpnPositiveFraction, random);
            foreach (int a in drawnPositive)
            {
                positive.Add((b * anchors) + a);
                var delta = new double[4];
                RcnnBoxes.Encode(output.Anchors, 4 * a, gold[b][matches[a]], UnitWeights, delta, 0);
                targets.AddRange(delta);
            }
            foreach (int a in drawnNegative) negative.Add((b * anchors) + a);
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var logits = engine.Reshape(output.Objectness, new[] { output.Objectness.Length });
        // -log sigmoid(x) = softplus(-x) for objects and -log(1 - sigmoid(x)) = softplus(x) for background.
        var terms = new List<Tensor<T>>();
        if (positive.Count > 0)
            terms.Add(engine.ReduceSum(engine.Softplus(engine.TensorNegate(CvTensorOps<T>.Select(logits, positive.ToArray(), 0))), null));
        if (negative.Count > 0)
            terms.Add(engine.ReduceSum(engine.Softplus(CvTensorOps<T>.Select(logits, negative.ToArray(), 0)), null));
        var rows = engine.Reshape(output.Deltas, new[] { output.Deltas.Length / 4, 4 });
        terms.Add(positive.Count > 0
            ? engine.TensorMultiplyScalar(
                RcnnBoxLoss<T>.SmoothL1Sum(CvTensorOps<T>.Select(rows, positive.ToArray(), 0), targets.ToArray(), _settings.ProposalBeta),
                ops.FromDouble(options.RpnRegressionWeight))
            : engine.TensorMultiplyScalar(engine.ReduceSum(rows, null), ops.Zero));
        var sum = terms.Aggregate((a, b) => engine.TensorAdd(a, b));
        double divisor = _settings.Preset == RcnnPreset.Detectron2
            ? (double)options.RpnBatchSizePerImage * gold.Count
            : Math.Max(positive.Count + negative.Count, 1);
        return engine.TensorMultiplyScalar(sum, ops.FromDouble(1.0 / divisor));
    }

    private int[] Match(double[] anchors, IReadOnlyList<double[]> gold, RcnnBoxes.Frame frame, TwoStageDetectionLossOptions options)
    {
        // MMDetection's min_pos_iou of the proposal network.
        double? assignFrom = _settings.AssignsBestToItsObject ? 0.3 : null;
        if (!_settings.IgnoreAnchorsOutsideImage)
            return RcnnBoxes.Match(anchors, gold, options.RpnNegativeIoU, options.RpnPositiveIoU, keepBestOfEachObject: true, assignFrom);

        // anchor_inside_flags: the anchors left out are neither objects nor background, nor any object's best.
        var inside = Enumerable.Range(0, anchors.Length / 4).Where(a => anchors[4 * a] >= frame.Left && anchors[(4 * a) + 1] >= frame.Top
            && anchors[(4 * a) + 2] < frame.Right && anchors[(4 * a) + 3] < frame.Bottom).ToArray();
        var kept = inside.SelectMany(a => new[] { anchors[4 * a], anchors[(4 * a) + 1], anchors[(4 * a) + 2], anchors[(4 * a) + 3] }).ToArray();
        var found = RcnnBoxes.Match(kept, gold, options.RpnNegativeIoU, options.RpnPositiveIoU, keepBestOfEachObject: true, assignFrom);
        var matches = Enumerable.Repeat(-2, anchors.Length / 4).ToArray();
        for (int i = 0; i < inside.Length; i++) matches[inside[i]] = found[i];
        return matches;
    }

    /// <summary>
    /// Loads torchvision's <c>rpn.head</c>. Checkpoints written before torchvision 0.13 name the shared convolution
    /// <c>conv</c> instead of <c>conv.0.0</c>.
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        string conv = source.Contains("rpn.head.conv.0.0.weight") ? "rpn.head.conv.0.0" : "rpn.head.conv";
        foreach (var (layer, name, outputs, kernel) in new[]
                 {
                     (_conv, conv, _channels, 3), (_objectness, "rpn.head.cls_logits", _settings.AspectRatios.Length, 1),
                     (_deltas, "rpn.head.bbox_pred", 4 * _settings.AspectRatios.Length, 1),
                 })
            TorchParameters.Conv2d(layer.Layer, source, name + ".weight", new[] { outputs, _channels, kernel, kernel }, name + ".bias");
    }

    internal void WriteParameters(BinaryWriter writer)
    {
        _conv.WriteParameters(writer);
        _objectness.WriteParameters(writer);
        _deltas.WriteParameters(writer);
    }

    internal void ReadParameters(BinaryReader reader)
    {
        _conv.ReadParameters(reader);
        _objectness.ReadParameters(reader);
        _deltas.ReadParameters(reader);
    }
}

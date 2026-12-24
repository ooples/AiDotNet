using System.IO;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.Losses;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors.Engines;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;

/// <summary>The smooth L1 loss torchvision's two-stage detectors use for their boxes.</summary>
internal static class RcnnBoxLoss<T>
{
    /// <summary>
    /// The sum of <c>smooth_l1_loss</c>: 0.5 x^2 / beta below beta, |x| - 0.5 beta above, written as
    /// 0.5 m^2 / beta + |x| - m with m = min(|x|, beta); |x| for a beta of zero.
    /// </summary>
    internal static Tensor<T> SmoothL1Sum(Tensor<T> predicted, double[] target, double beta)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var goal = new Tensor<double>(target, predicted.Shape.ToArray()).Cast<T>();
        var magnitude = engine.TensorAbs(engine.TensorSubtract(predicted, goal));
        if (beta == 0) return engine.ReduceSum(magnitude, null);
        var quadratic = engine.TensorClamp(magnitude, ops.Zero, ops.FromDouble(beta));
        var square = engine.TensorMultiplyScalar(engine.TensorMultiply(quadratic, quadratic), ops.FromDouble(0.5 / beta));
        return engine.ReduceSum(engine.TensorAdd(square, engine.TensorSubtract(magnitude, quadratic)), null);
    }
}

/// <summary>
/// The box branch of torchvision's Faster and Mask R-CNN (<c>TwoMLPHead</c> and <c>FastRCNNPredictor</c>): 7x7 RoIAlign
/// features through two 1024-wide layers into class logits and one box per class.
/// </summary>
internal sealed class RcnnBoxHead<T> : CvParameterModule<T>
{
    /// <summary>The width of the two hidden layers (Lin et al. 2017, Sec. 4.2).</summary>
    internal const int Width = 1024;

    private const int RoiSize = 7;

    private readonly int _channels;
    private readonly int _outputs;
    private readonly RcnnSettings _settings;
    private readonly int _boxOutputs;
    private readonly RoIAlign<T> _align;
    private readonly Dense<T> _fc6;
    private readonly Dense<T> _fc7;
    private readonly Dense<T> _classes;
    private readonly Dense<T> _boxes;

    internal RcnnBoxHead(int channels, int foregroundClasses, RcnnSettings settings)
    {
        _settings = settings;
        _align = new RoIAlign<T>(RoiSize, settings.SamplingRatio, settings.AlignedPooling);
        _channels = channels;
        _outputs = foregroundClasses + 1;
        _boxOutputs = settings.PredictsBackgroundShapes ? _outputs : foregroundClasses;
        _fc6 = new Dense<T>(channels * RoiSize * RoiSize, Width);
        _fc7 = new Dense<T>(Width, Width);
        _classes = new Dense<T>(Width, _outputs);
        _boxes = new Dense<T>(Width, 4 * _boxOutputs);
    }

    /// <inheritdoc/>
    protected override IEnumerable<IParameterSource<T>?> ParameterChildren() => new IParameterSource<T>?[] { _fc6, _fc7, _classes, _boxes };

    /// <summary>The proposals of a batch in one table, with the image each belongs to.</summary>
    internal static (double[] Boxes, int[] Images) Join(IReadOnlyList<double[]> proposals)
        => (proposals.SelectMany(p => p).ToArray(), proposals.SelectMany((p, b) => Enumerable.Repeat(b, p.Length / 4)).ToArray());

    /// <summary>Class logits <c>[rois, classes + 1]</c> (background first) and four deltas per class; torchvision's
    /// start with four for the background.</summary>
    internal (Tensor<T> Logits, Tensor<T> Deltas) Forward(IReadOnlyList<Tensor<T>> pyramid, IReadOnlyList<int> strides, double[] boxes, int[] images)
    {
        if (images.Length == 0) return (new Tensor<T>(new[] { 0, _outputs }), new Tensor<T>(new[] { 0, 4 * _boxOutputs }));
        var rois = new Tensor<double>(boxes, new[] { images.Length, 4 }).Cast<T>();
        var pooled = FpnRoIPooler<T>.Pool(_align, pyramid, strides, rois, images, _settings.Preset);
        var engine = AiDotNetEngine.Current;
        var hidden = engine.ReLU(_fc6.Forward(engine.Reshape(pooled, new[] { images.Length, _fc6.InputSize })));
        hidden = engine.ReLU(_fc7.Forward(hidden));
        return (_classes.Forward(hidden), _boxes.Forward(hidden));
    }

    /// <summary>One image's sampled regions, and per region its class (0 is background) and its object's index.</summary>
    internal sealed record Regions(double[] Boxes, int[] Classes, int[] Objects);

    /// <summary>
    /// <c>select_training_samples</c>: adds the objects to an image's proposals, matches them and draws the balanced sample
    /// the head trains on.
    /// </summary>
    /// <param name="proposals">The image's proposals.</param>
    /// <param name="gold">Its objects.</param>
    /// <param name="goldClasses">The objects' classes.</param>
    /// <param name="options">Thresholds and sample size.</param>
    /// <param name="random">Draws the sample.</param>
    /// <param name="matchLowQuality">With a value, MMDetection's assignment, in which every added object is its own; the value is its
    /// <c>match_low_quality</c>: whether an object takes the proposals that overlap it the most from another object.</param>
    internal static Regions Sample(double[] proposals, IReadOnlyList<double[]> gold, IReadOnlyList<int> goldClasses,
        TwoStageDetectionLossOptions options, Random random, bool? matchLowQuality = null)
    {
        var boxes = proposals.Concat(gold.SelectMany(g => g)).ToArray();
        double threshold = options.StageForegroundIoU[0];
        var matches = matchLowQuality is { } keepBest
            // MMDetection matches the proposals alone, and every added object is its own.
            ? RcnnBoxes.Match(proposals, gold, threshold, threshold, keepBestOfEachObject: keepBest, assignFrom: threshold)
                .Concat(Enumerable.Range(0, gold.Count)).ToArray()
            : RcnnBoxes.Match(boxes, gold, threshold, threshold, keepBestOfEachObject: false);
        if (gold.Count > 0 && options.RoiBackgroundIoULow > 0)
        {
            // Proposals that overlap no object by at least the lower bound are left out rather than used as background.
            var background = RcnnBoxes.Match(boxes, gold, options.RoiBackgroundIoULow, options.RoiBackgroundIoULow, keepBestOfEachObject: false);
            for (int i = 0; i < matches.Length; i++)
                if (matches[i] == -1 && background[i] == -1) matches[i] = -2;
        }
        var (positive, negative) = RcnnBoxes.Sample(matches, options.RoiBatchSizePerImage, options.RoiForegroundFraction, random);
        var rows = positive.Concat(negative).OrderBy(i => i).ToArray();
        return new Regions(rows.SelectMany(i => new[] { boxes[4 * i], boxes[(4 * i) + 1], boxes[(4 * i) + 2], boxes[(4 * i) + 3] }).ToArray(),
            rows.Select(i => matches[i] < 0 ? 0 : goldClasses[matches[i]] + 1).ToArray(), rows.Select(i => matches[i]).ToArray());
    }

    /// <summary>
    /// <c>fastrcnn_loss</c>: cross-entropy averaged over the batch's regions, plus the smooth L1 of the
    /// foreground regions' own-class deltas divided by the number of regions.
    /// </summary>
    internal Tensor<T> Loss(Tensor<T> logits, Tensor<T> deltas, IReadOnlyList<Regions> regions,
        IReadOnlyList<IReadOnlyList<double[]>> gold, TwoStageDetectionLossOptions options)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int width = logits.Shape[1], count = logits.Shape[0];
        if (count == 0)
            return new Tensor<T>(new[] { 1 });

        var weights = options.BoxRegressionWeights(0);
        var entries = new int[count];
        var columns = new List<int>();
        var targets = new List<double>();
        int row = 0;
        for (int b = 0; b < regions.Count; b++)
            for (int i = 0; i < regions[b].Classes.Length; i++, row++)
            {
                int label = regions[b].Classes[i];
                entries[row] = (row * width) + label;
                if (label == 0) continue;
                var delta = new double[4];
                RcnnBoxes.Encode(regions[b].Boxes, 4 * i, gold[b][regions[b].Objects[i]], weights, delta, 0);
                targets.AddRange(delta);
                for (int k = 0; k < 4; k++) columns.Add((BoxColumn(row, label) * 4) + k);
            }

        var logProbabilities = engine.Reshape(engine.TensorLogSoftmax(logits, 1), new[] { logits.Length });
        var loss = engine.TensorNegate(engine.ReduceSum(CvTensorOps<T>.Select(logProbabilities, entries, 0), null));
        var flat = engine.Reshape(deltas, new[] { deltas.Length });
        loss = engine.TensorAdd(loss, columns.Count > 0
            ? engine.TensorMultiplyScalar(RcnnBoxLoss<T>.SmoothL1Sum(CvTensorOps<T>.Select(flat, columns.ToArray(), 0), targets.ToArray(), _settings.BoxBeta),
                ops.FromDouble(options.RoiRegressionWeight))
            : engine.TensorMultiplyScalar(engine.ReduceSum(flat, null), ops.Zero));
        return engine.TensorMultiplyScalar(loss, ops.FromDouble(options.StageLossWeights[0] / count));
    }

    // The four deltas of a class; without background deltas the first belong to class 1.
    private int BoxColumn(int row, int label) => (row * _boxOutputs) + label - (_outputs - _boxOutputs);

    /// <summary>
    /// The candidates of <c>postprocess_detections</c> before suppression: every class of every region above the score
    /// threshold, decoded with that class's deltas, clipped to the image and with torchvision at least 0.01 pixels wide and high.
    /// </summary>
    internal List<(int Class, double Score, double X1, double Y1, double X2, double Y2)> Candidates(
        double[] logits, double[] deltas, double[] proposals, double[] weights, RcnnBoxes.Frame frame, double scoreThreshold)
    {
        var candidates = new List<(int, double, double, double, double, double)>();
        int outputs = _outputs;
        double minimum = _settings.MinimumDetectionSide;
        var probabilities = new double[outputs];
        var box = new double[4];
        for (int r = 0; r < proposals.Length / 4; r++)
        {
            int row = r * outputs;
            double largest = double.NegativeInfinity, sum = 0;
            for (int c = 0; c < outputs; c++) largest = Math.Max(largest, logits[row + c]);
            for (int c = 0; c < outputs; c++) sum += probabilities[c] = Math.Exp(logits[row + c] - largest);
            for (int c = 1; c < outputs; c++)
            {
                double score = probabilities[c] / sum;
                if (!(score > scoreThreshold)) continue;
                RcnnBoxes.Decode(proposals, 4 * r, deltas, 4 * BoxColumn(r, c), weights, box, 0, _settings.LowestDelta);
                RcnnBoxes.Clip(box, 0, frame);
                if (box[2] - box[0] >= minimum && box[3] - box[1] >= minimum)
                    candidates.Add((c - 1, score, box[0], box[1], box[2], box[3]));
            }
        }
        return candidates;
    }

    /// <summary>
    /// Loads torchvision's <c>roi_heads.box_head</c> and <c>roi_heads.box_predictor</c>. MMDetection and Detectron2 store the
    /// background as the last class, which this head has first.
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        var classes = _settings.PredictsBackgroundShapes ? source : TorchTensorSource.From((name, shape) =>
        {
            var stored = source.Read(name, shape);
            int row = stored.Length / _outputs, foreground = stored.Length - row;
            var values = new double[stored.Length];
            Array.Copy(stored, foreground, values, 0, row);
            Array.Copy(stored, 0, values, row, foreground);
            return values;
        });
        foreach (var (layer, name) in new[]
                 {
                     (_fc6, "roi_heads.box_head.fc6"), (_fc7, "roi_heads.box_head.fc7"),
                     (_classes, "roi_heads.box_predictor.cls_score"), (_boxes, "roi_heads.box_predictor.bbox_pred"),
                 })
            TorchParameters.Linear(AiDotNetEngine.Current, layer.Layer, layer.InputSize, layer.OutputSize, layer == _classes ? classes : source, name + ".weight", name + ".bias");
    }

    internal void WriteParameters(BinaryWriter writer)
    {
        foreach (var layer in new[] { _fc6, _fc7, _classes, _boxes }) layer.WriteParameters(writer);
    }

    internal void ReadParameters(BinaryReader reader)
    {
        foreach (var layer in new[] { _fc6, _fc7, _classes, _boxes }) layer.ReadParameters(reader);
    }
}

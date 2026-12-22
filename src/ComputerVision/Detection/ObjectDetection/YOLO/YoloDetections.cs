using System.Linq;
using AiDotNet.Augmentation.Image;
using AiDotNet.ModelLoading;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;

/// <summary>Turns the anchor-free YOLO heads' raw outputs into detections, and loads their published checkpoints.</summary>
internal static class YoloDetections
{
    // ultralytics non_max_suppression(max_nms=30000).
    private const int MaxSuppressionCandidates = 30000;

    /// <summary>
    /// The candidates of a head whose duplicates are suppressed afterwards: each anchor's best class, when its score
    /// exceeds the threshold, in descending score order. Boxes are in network-input pixels.
    /// </summary>
    internal static List<Detection<T>> BestClassPerAnchor<T>(List<Tensor<T>> outputs, int[] strides, double confidenceThreshold, string[] classNames)
        => Strongest(Candidates(outputs, strides, confidenceThreshold, classNames, 0, strides.Length));

    /// <summary>
    /// The candidates of ultralytics' test-time augmentation (<c>DetectionModel._predict_augment</c>): the normalized
    /// input as it is, mirrored at 0.83 and at 0.67 of its size. The full-size pass leaves out its coarsest level and the
    /// smallest pass its finest (<c>_clip_augmented</c>).
    /// </summary>
    internal static List<Detection<T>> MultiScale<T>(Tensor<T> input, Func<Tensor<T>, List<Tensor<T>>> forward, int[] strides,
        double confidenceThreshold, string[] classNames)
    {
        int width = input.Shape[3], levels = strides.Length;
        var candidates = Candidates(forward(input), strides, confidenceThreshold, classNames, 0, levels - 1);

        const double MirroredScale = 0.83, SmallScale = 0.67;
        var mirrored = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorFlip(input, new[] { 3 });
        candidates.AddRange(Candidates(forward(Rescale(mirrored, MirroredScale)), strides, confidenceThreshold, classNames, 0, levels)
            .Select(d => Transformed(d, (x1, y1, x2, y2) =>
                (width - (x2 / MirroredScale), y1 / MirroredScale, width - (x1 / MirroredScale), y2 / MirroredScale))));
        candidates.AddRange(Candidates(forward(Rescale(input, SmallScale)), strides, confidenceThreshold, classNames, 1, levels)
            .Select(d => Transformed(d, (x1, y1, x2, y2) => (x1 / SmallScale, y1 / SmallScale, x2 / SmallScale, y2 / SmallScale))));
        return Strongest(candidates);
    }

    // ultralytics scale_img: resize, then pad the right and bottom to a multiple of the largest stride.
    private static Tensor<T> Rescale<T>(Tensor<T> image, double ratio)
    {
        const int GridSize = 32;
        const double Padding = 0.447;
        int height = image.Shape[2], width = image.Shape[3];
        int newHeight = (int)(height * ratio), newWidth = (int)(width * ratio);
        int paddedHeight = (int)Math.Ceiling(height * ratio / GridSize) * GridSize;
        int paddedWidth = (int)Math.Ceiling(width * ratio / GridSize) * GridSize;
        return CvTensorOps<T>.PadConstant(CvTensorOps<T>.ResizeBilinearHalfPixel(image, newHeight, newWidth),
            0, paddedHeight - newHeight, 0, paddedWidth - newWidth, Padding);
    }

    private static Detection<T> Transformed<T>(Detection<T> detection,
        Func<double, double, double, double, (double X1, double Y1, double X2, double Y2)> map)
    {
        var (left, top, right, bottom) = detection.Box.ToXYXY();
        var (x1, y1, x2, y2) = map(left, top, right, bottom);
        return new Detection<T>(Box<T>(x1, y1, x2, y2), detection.ClassId, detection.Confidence, detection.ClassName);
    }

    // OrderByDescending is stable, so equal scores keep the anchors' order.
    private static List<Detection<T>> Strongest<T>(List<Detection<T>> candidates)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        return candidates.OrderByDescending(d => ops.ToDouble(d.Confidence)).Take(MaxSuppressionCandidates).ToList();
    }

    private static List<Detection<T>> Candidates<T>(List<Tensor<T>> outputs, int[] strides, double confidenceThreshold,
        string[] classNames, int firstLevel, int endLevel)
    {
        var head = new HostHead<T>(outputs, strides);
        var candidates = new List<Detection<T>>();
        for (int a = head.FirstAnchor(firstLevel); a < head.FirstAnchor(endLevel); a++)
        {
            var (cls, score) = head.Best(a);
            if (score > confidenceThreshold) candidates.Add(head.Detection(a, cls, score, classNames));
        }
        return candidates;
    }

    /// <summary>
    /// The detections of a one-to-one head, which need no suppression (ultralytics <c>Detect.postprocess</c>): the
    /// <paramref name="maxDetections"/> anchors with the best scores, then the best (anchor, class) pairs among them, so
    /// one box can be returned with two classes. With <paramref name="agnostic"/> each anchor gives its best class only.
    /// </summary>
    internal static List<Detection<T>> TopPairs<T>(List<Tensor<T>> outputs, int[] strides, double confidenceThreshold,
        int maxDetections, bool agnostic, string[] classNames)
    {
        var head = new HostHead<T>(outputs, strides);
        if (maxDetections <= 0) return new List<Detection<T>>();
        // OrderByDescending is stable: equal scores keep anchor, then class, order.
        var anchors = Enumerable.Range(0, head.Anchors).Select(a => (Anchor: a, Best: head.Best(a)))
            .OrderByDescending(p => p.Best.Score).Take(maxDetections).ToList();
        var pairs = agnostic
            ? anchors.Select(p => (p.Anchor, p.Best.Class, p.Best.Score))
            : anchors.SelectMany(p => Enumerable.Range(0, head.Classes).Select(c => (p.Anchor, Class: c, Score: head.Score(p.Anchor, c))))
                .OrderByDescending(p => p.Score).Take(maxDetections);
        return pairs.Where(p => p.Score > confidenceThreshold)
            .Select(p => head.Detection(p.Anchor, p.Class, p.Score, classNames)).ToList();
    }

    private static BoundingBox<T> Box<T>(double x1, double y1, double x2, double y2)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        return new BoundingBox<T>(ops.FromDouble(x1), ops.FromDouble(y1), ops.FromDouble(x2), ops.FromDouble(y2));
    }

    /// <summary>Loads an ultralytics checkpoint of the named model through <paramref name="load"/>.</summary>
    internal static void LoadCheckpoint(string path, string model, Action<TorchTensorSource> load)
        // Every size has the first stage's convolution at module 0, or 1 where module 0 is nn.Identity (yolov9e). DFL's
        // convolution holds the fixed bin values 0..15.
        => DetectorCheckpoint.Load(path, model, "model.1.conv.weight", load,
            name => name.EndsWith(".num_batches_tracked", StringComparison.Ordinal) || name.EndsWith(".dfl.conv.weight", StringComparison.Ordinal));

    /// <summary>One image's class logits and box distributions, levels concatenated in order, as host values.</summary>
    private sealed class HostHead<T>
    {
        private readonly double[][] _logits;
        private readonly double[][] _distributions;
        private readonly int[] _strides;
        private readonly int[] _widths;
        private readonly int[] _cells;
        private readonly int _bins;

        internal int Anchors { get; }

        internal int Classes { get; }

        internal HostHead(List<Tensor<T>> outputs, int[] strides)
        {
            int levels = outputs.Count / 2;
            if (levels == 0 || outputs.Count % 2 != 0 || strides.Length != levels)
                throw new ArgumentException($"A YOLO head gives one class and one distribution output per level; got {outputs.Count} outputs for {strides.Length} strides.", nameof(outputs));
            _strides = strides;
            _logits = outputs.Take(levels).Select(Host).ToArray();
            _distributions = outputs.Skip(levels).Select(Host).ToArray();
            _widths = outputs.Take(levels).Select(o => o.Shape[3]).ToArray();
            _cells = outputs.Take(levels).Select(o => o.Shape[2] * o.Shape[3]).ToArray();
            Classes = outputs[0].Shape[1];
            _bins = outputs[levels].Shape[1] / 4;
            Anchors = _cells.Sum();
        }

        internal int FirstAnchor(int level) => _cells.Take(level).Sum();

        private static double[] Host(Tensor<T> x) => x.Contiguous().Cast<double>().ToArray();

        private (int Level, int Cell) Locate(int anchor)
        {
            int level = 0;
            while (anchor >= _cells[level]) anchor -= _cells[level++];
            return (level, anchor);
        }

        private static double Sigmoid(double x) => 1.0 / (1.0 + Math.Exp(-x));

        internal double Score(int anchor, int cls)
        {
            var (level, cell) = Locate(anchor);
            return Sigmoid(_logits[level][(cls * _cells[level]) + cell]);
        }

        internal (int Class, double Score) Best(int anchor)
        {
            var (level, cell) = Locate(anchor);
            var logits = _logits[level];
            int best = 0;
            for (int c = 1; c < Classes; c++)
                if (logits[(c * _cells[level]) + cell] > logits[(best * _cells[level]) + cell]) best = c;
            return (best, Sigmoid(logits[(best * _cells[level]) + cell]));
        }

        internal Detection<T> Detection(int anchor, int cls, double score, string[] classNames)
        {
            var (level, cell) = Locate(anchor);
            int stride = _strides[level];
            double x = (cell % _widths[level]) + 0.5, y = (cell / _widths[level]) + 0.5;
            var box = Box<T>((x - Distance(level, cell, 0)) * stride, (y - Distance(level, cell, 1)) * stride,
                (x + Distance(level, cell, 2)) * stride, (y + Distance(level, cell, 3)) * stride);
            return new Detection<T>(box, cls, MathHelper.GetNumericOperations<T>().FromDouble(score),
                cls < classNames.Length ? classNames[cls] : null);
        }

        // Distribution focal loss's integral: the expected bin of the softmax over one side's bins.
        private double Distance(int level, int cell, int side)
        {
            var values = _distributions[level];
            int cells = _cells[level], first = (side * _bins * cells) + cell;
            double max = double.NegativeInfinity;
            for (int i = 0; i < _bins; i++) max = Math.Max(max, values[first + (i * cells)]);
            double sum = 0, weighted = 0;
            for (int i = 0; i < _bins; i++)
            {
                double p = Math.Exp(values[first + (i * cells)] - max);
                sum += p;
                weighted += p * i;
            }
            return weighted / sum;
        }
    }
}

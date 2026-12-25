using AiDotNet.Helpers;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>How a SAM-family model brings an image to its encoder square and its masks back.</summary>
internal enum SamImageTransform
{
    /// <summary>SAM's predictor (<c>ResizeLongestSide</c>, <c>Sam.preprocess</c>, <c>Sam.postprocess_masks</c>): the longer
    /// side resized to the encoder size, the other scaled with it, the rest zero-padded; masks upscaled to the square,
    /// cropped to the resized image and resized to the original. SAM, MobileSAM, EdgeSAM and SlimSAM.</summary>
    LongestSide,

    /// <summary>EfficientSAM's (<c>EfficientSam.preprocess</c> and <c>predict_masks</c>): the image bilinearly resized to the
    /// square, masks bicubically resized from low resolution straight to the original size.</summary>
    SquareBilinear,

    /// <summary>MedSAM's inference (<c>MedSAM_Inference.py</c>): the image resized to the square as
    /// <c>skimage.transform.resize(order=3, anti_aliasing=True, preserve_range=True)</c> resizes it, and min-max
    /// normalized to [0, 1] (no mean and std), masks bilinearly resized from low resolution straight to the original size.</summary>
    SquareMinMax,
}

/// <summary>
/// The promptable inference every model built on <see cref="SamNetwork{T}"/> shares: setting an image (encoded once),
/// prompting it with points, a box or a mask, the automatic mask generator, and the prompt-free forward pass. Only the
/// image transform differs between the models (<see cref="SamImageTransform"/>).
/// </summary>
internal sealed class SamPredictor<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly SamImageTransform _transform;
    private int _originalHeight, _originalWidth, _inputHeight, _inputWidth;

    /// <param name="engine">The engine.</param>
    /// <param name="network">The SAM network.</param>
    /// <param name="transform">How images reach the encoder square.</param>
    /// <param name="model">The model whose layers the network uses, switched to evaluation mode while an image is encoded
    /// for prompting; null leaves the mode alone.</param>
    public SamPredictor(IEngine engine, SamNetwork<T> network, SamImageTransform transform,
        NeuralNetworks.NeuralNetworkBase<T>? model = null)
    {
        _constructionEngine = engine;
        Network = network;
        _transform = transform;
        _model = model;
    }

    private readonly NeuralNetworks.NeuralNetworkBase<T>? _model;

    public SamNetwork<T> Network { get; }

    /// <summary>The embedding of the image set by <see cref="SetImage"/>, or null.</summary>
    public Tensor<T>? Embedding { get; private set; }

    internal bool Square => _transform != SamImageTransform.LongestSide;

    // ------------------------------------------------------------------ image

    /// <summary>One image as a batch of one: <c>[C, H, W]</c> or <c>[1, C, H, W]</c>.</summary>
    public static Tensor<T> Batched(IEngine engine, Tensor<T> image)
    {
        if (image.Rank == 3) return engine.Reshape(image, new[] { 1, image.Shape[0], image.Shape[1], image.Shape[2] });
        if (image.Rank != 4 || image.Shape[0] != 1) throw new ArgumentException("The model takes one image [C,H,W] or [1,C,H,W].", nameof(image));
        return image;
    }

    /// <summary>Images as a batch: <c>[C, H, W]</c> as a batch of one, or <c>[B, C, H, W]</c>.</summary>
    public static Tensor<T> Batch(IEngine engine, Tensor<T> images)
    {
        if (images.Rank == 3) return engine.Reshape(images, new[] { 1, images.Shape[0], images.Shape[1], images.Shape[2] });
        if (images.Rank != 4 || images.Shape[0] < 1) throw new ArgumentException("The model trains on images [C,H,W] or [B,C,H,W].", nameof(images));
        return images;
    }

    /// <summary>The size the encoder sees an image of the given size at, before padding (the official
    /// <c>ResizeLongestSide</c>, or the whole square).</summary>
    public (int Height, int Width) ResizedSize(int height, int width)
    {
        int size = Network.Configuration.ImageSize;
        if (Square) return (size, size);
        double scale = (double)size / Math.Max(height, width);
        return ((int)(height * scale + 0.5), (int)(width * scale + 0.5));
    }

    /// <summary>A batch <c>[B, C, h, w]</c> brought to the encoder's input (resized, normalized and padded).</summary>
    public Tensor<T> Prepare(Tensor<T> x)
    {
        int h = x.Shape[2], w = x.Shape[3];
        var (rh, rw) = ResizedSize(h, w);
        if (rh != h || rw != w)
        {
            x = _transform switch
            {
                SamImageTransform.SquareBilinear => SpatialResampling.Resize(_engine, x, rh, rw),
                SamImageTransform.SquareMinMax => SpatialResampling.ResizeSkimageCubic(_engine, x, rh, rw),
                _ => SpatialResampling.ResizeAntialias(_engine, x, rh, rw),
            };
        }
        if (_transform == SamImageTransform.SquareMinMax) x = MinMax(x);
        return Network.Preprocess(x);
    }

    /// <summary>MedSAM's normalization of each image to [0, 1]: (x − min) / max(max − min, 1e-8).</summary>
    private Tensor<T> MinMax(Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        var axes = new[] { 1, 2, 3 };
        var low = _engine.TensorBroadcastTo(_engine.TensorNegate(_engine.ReduceMax(_engine.TensorNegate(x), axes, true)), shape);
        var range = _engine.TensorSubtract(_engine.TensorBroadcastTo(_engine.ReduceMax(x, axes, true), shape), low);
        return _engine.TensorDivide(_engine.TensorSubtract(x, low), _engine.TensorClampMin(range, NumOps.FromDouble(1e-8)));
    }

    /// <summary>The embedding of an image <c>[C, H, W]</c> or <c>[1, C, H, W]</c>.</summary>
    public Tensor<T> Encode(Tensor<T> image) => Network.EncodeImage(Prepare(Batched(_engine, image)));

    /// <summary>Encodes an image once for the prompts that follow (SamPredictor.set_image).</summary>
    /// <param name="image">The image <c>[C, H, W]</c> or <c>[1, C, H, W]</c>.</param>
    /// <param name="encode">Encodes the batched image <c>[1, C, H, W]</c> (a model's own <c>EncodeImage</c>, which a
    /// subclass may override), or null to prepare and encode it here.</param>
    /// <remarks>The encoder runs without gradients and in evaluation mode (batch norms read their running statistics and
    /// leave them unchanged); the model's mode is restored afterwards. The image's size and its embedding are published
    /// together once encoding succeeded, so a failed encoding leaves the previous image set as it was.</remarks>
    public Tensor<T> SetImage(Tensor<T> image, Func<Tensor<T>, Tensor<T>>? encode = null)
    {
        var x = Batched(_engine, image);
        int originalHeight = x.Shape[2], originalWidth = x.Shape[3];
        var (inputHeight, inputWidth) = ResizedSize(originalHeight, originalWidth);
        bool wasTraining = _model?.IsTrainingMode ?? false;
        if (wasTraining) _model!.SetTrainingMode(false);
        Tensor<T> embedding;
        try
        {
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                embedding = encode is null ? Network.EncodeImage(Prepare(x)) : encode(x);
        }
        finally
        {
            if (wasTraining) _model!.SetTrainingMode(true);
        }
        _originalHeight = originalHeight;
        _originalWidth = originalWidth;
        (_inputHeight, _inputWidth) = (inputHeight, inputWidth);
        Embedding = embedding;
        return embedding;
    }

    private Tensor<T> EnsureEmbedding() => Embedding ?? throw new InvalidOperationException("Call SetImage before prompting.");

    /// <summary>An original-image coordinate in the encoder's frame (the official <c>apply_coords</c>).</summary>
    private double Scale(double coordinate, bool horizontal)
        => coordinate * (horizontal ? (double)_inputWidth / _originalWidth : (double)_inputHeight / _originalHeight);

    /// <summary>A tensor's values as doubles, read once.</summary>
    private static double[] Doubles(Tensor<T> t) => t.Contiguous().Cast<double>().ToArray();

    /// <summary>A tensor of <paramref name="shape"/> holding <paramref name="values"/>.</summary>
    private static Tensor<T> FromDoubles(double[] values, int[] shape) => new Tensor<double>(values, shape).Cast<T>();

    /// <summary>Image coordinates <c>[..., 2·k]</c> (x, y pairs, flattened) scaled to the encoder frame.</summary>
    private double[] ScaledCoordinates(Tensor<T> coordinates)
    {
        var values = Doubles(coordinates);
        for (int i = 0; i < values.Length; i++) values[i] = Scale(values[i], i % 2 == 0);
        return values;
    }

    /// <summary>Low-resolution logits brought to an image of the given size and its encoder input size.</summary>
    public Tensor<T> Postprocess(Tensor<T> logits, int inputHeight, int inputWidth, int originalHeight, int originalWidth)
        => _transform switch
        {
            SamImageTransform.SquareBilinear => Network.PostprocessSquare(logits, originalHeight, originalWidth, bicubic: true),
            SamImageTransform.SquareMinMax => Network.PostprocessSquare(logits, originalHeight, originalWidth, bicubic: false),
            _ => Network.Postprocess(logits, inputHeight, inputWidth, originalHeight, originalWidth),
        };

    // ------------------------------------------------------------------ prompts

    /// <summary>The official stability score: the IoU of the masks thresholded at ±offset around the mask threshold.</summary>
    private static double StabilityScore(double[] logits, double offset)
    {
        int high = 0, low = 0;
        foreach (double v in logits)
        {
            if (v > offset) high++;
            if (v > -offset) low++;
        }
        return low == 0 ? 0.0 : (double)high / low;
    }

    /// <summary>Runs the decoder for prompts in the encoder frame: the IoU predictions and the low-resolution logits.</summary>
    private (Tensor<T> Iou, Tensor<T> LowRes) DecodeLowRes(Tensor<T>? points, Tensor<T>? labels, bool multimask)
    {
        var embedding = EnsureEmbedding();
        var net = Network;
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var (sparse, dense) = net.EncodePrompts(points, labels, null, null);
        var (low, iou) = net.DecodeMasks(embedding, net.DensePositional(), sparse, dense, multimask);
        return (iou, low);
    }

    /// <summary>Runs the decoder for prompts in the encoder frame and returns the masks at the original size.</summary>
    private (Tensor<T> Logits, Tensor<T> Iou, Tensor<T> LowRes) Predict(Tensor<T>? points, Tensor<T>? labels, Tensor<T>? boxes, Tensor<T>? masks, bool multimask)
    {
        var embedding = EnsureEmbedding();
        var net = Network;
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var (sparse, dense) = net.EncodePrompts(points, labels, boxes, masks);
        var (low, iou) = net.DecodeMasks(embedding, net.DensePositional(), sparse, dense, multimask);
        return (Postprocess(low, _inputHeight, _inputWidth, _originalHeight, _originalWidth), iou, low);
    }

    private PromptedSegmentationResult<T> Result(Tensor<T> logits, Tensor<T> iou, Tensor<T> low)
    {
        int count = logits.Shape[1], h = logits.Shape[2], w = logits.Shape[3];
        var values = Doubles(logits);
        var binary = new double[values.Length];
        for (int i = 0; i < values.Length; i++) binary[i] = values[i] > 0 ? 1.0 : 0.0;
        var ious = Doubles(iou);
        var scores = new double[count];
        var stability = new double[count];
        for (int m = 0; m < count; m++)
        {
            var plane = new double[h * w];
            Array.Copy(values, m * h * w, plane, 0, h * w);
            scores[m] = ious[m];
            stability[m] = StabilityScore(plane, 1.0);
        }
        var masks = FromDoubles(binary, new[] { count, h, w });
        return new PromptedSegmentationResult<T> { Masks = masks, Scores = scores, StabilityScores = stability, LowResLogits = low };
    }

    /// <summary>The three ambiguity-aware masks for points <c>[k, 2]</c> (x, y in the image) with labels <c>[k]</c>
    /// (1 foreground, 0 background), as SamPredictor gives them with multimask output.</summary>
    public PromptedSegmentationResult<T> SegmentFromPoints(Tensor<T> points, Tensor<T> labels)
    {
        EnsureEmbedding();
        int k = points.Shape[0];
        var p = FromDoubles(ScaledCoordinates(points), new[] { 1, k, 2 });
        var l = _engine.Reshape(labels, new[] { 1, k });
        var (logits, iou, low) = Predict(p, l, null, null, multimask: true);
        return Result(logits, iou, low);
    }

    /// <summary>The mask for a box <c>[4]</c> (x0, y0, x1, y1 in the image): a single unambiguous mask.</summary>
    public PromptedSegmentationResult<T> SegmentFromBox(Tensor<T> box)
    {
        EnsureEmbedding();
        var b = FromDoubles(ScaledCoordinates(box), new[] { 1, 4 });
        var (logits, iou, low) = Predict(null, null, b, null, multimask: false);
        return Result(logits, iou, low);
    }

    /// <summary>
    /// The mask for a mask prompt of logits: either low-resolution logits <c>[4·g, 4·g]</c> (a previous result's
    /// <see cref="PromptedSegmentationResult{T}.LowResLogits"/> plane, SamPredictor's <c>mask_input</c>), or a map of the
    /// image's size <c>[H, W]</c>, which is brought to the prompt resolution the way the image reaches the encoder
    /// (resized, padded to a square) and then downscaled 4×. The two are told apart by the plane's last two dimensions
    /// (any leading ones are 1), not its value count; a plane that is both (an image of 4·g × 4·g pixels) is taken as
    /// low-resolution logits.
    /// </summary>
    public PromptedSegmentationResult<T> SegmentFromMask(Tensor<T> mask)
    {
        EnsureEmbedding();
        if (!Network.AcceptsMaskPrompts)
            throw new NotSupportedException("This model's prompt encoder takes points and boxes only; it has no mask prompt.");
        int side = 4 * Network.Configuration.Grid, size = Network.Configuration.ImageSize;
        // The layout is read from the spatial shape (leading singleton axes aside), not the element count: a [128, 512]
        // map of the image and a [256, 256] logits plane hold the same number of values.
        var dims = mask.Shape.ToArray();
        int lead = 0;
        while (dims.Length - lead > 2 && dims[lead] == 1) lead++;
        if (dims.Length - lead > 2)
            throw new ArgumentException($"A mask prompt is one plane [H, W]; got shape [{string.Join(", ", dims)}].", nameof(mask));
        bool lowRes, imageMap;
        if (dims.Length - lead == 2)
        {
            lowRes = dims[lead] == side && dims[lead + 1] == side;
            imageMap = dims[lead] == _originalHeight && dims[lead + 1] == _originalWidth;
            // An image the size of the logits plane is that plane: the encoder frame's own mask_input.
            if (lowRes) imageMap = false;
        }
        else
        {
            lowRes = mask.Length == side * side;
            imageMap = mask.Length == _originalHeight * _originalWidth;
            if (lowRes && imageMap && (_originalHeight != side || _originalWidth != side))
                throw new ArgumentException(
                    $"A flat mask prompt of {mask.Length} values is both a {side}x{side} logits plane and a "
                    + $"{_originalHeight}x{_originalWidth} map of the image; pass it as [H, W] to say which.", nameof(mask));
        }
        Tensor<T> m;
        if (lowRes)
        {
            m = _engine.Reshape(mask, new[] { 1, 1, side, side });
        }
        else if (imageMap)
        {
            m = _engine.Reshape(mask, new[] { 1, 1, _originalHeight, _originalWidth });
            if (_inputHeight != _originalHeight || _inputWidth != _originalWidth)
                m = SpatialResampling.ResizeAntialias(_engine, m, _inputHeight, _inputWidth);
            if (_inputWidth < size) m = _engine.TensorConcatenate(new[] { m, new Tensor<T>(new[] { 1, 1, _inputHeight, size - _inputWidth }) }, 3);
            if (_inputHeight < size) m = _engine.TensorConcatenate(new[] { m, new Tensor<T>(new[] { 1, 1, size - _inputHeight, size }) }, 2);
            m = SpatialResampling.ResizeAntialias(_engine, m, side, side);
        }
        else
        {
            throw new ArgumentException(
                $"A mask prompt is a {side}x{side} plane of low-resolution logits or a {_originalHeight}x{_originalWidth} map of the image.", nameof(mask));
        }
        var (logits, iou, low) = Predict(null, null, null, m, multimask: false);
        return Result(logits, iou, low);
    }

    /// <summary>
    /// The official automatic mask generator with its default settings: a 32×32 grid of foreground points, three masks
    /// per point, kept when the predicted IoU exceeds 0.88 and the stability score (offset 1.0) reaches 0.95, then box
    /// non-maximum suppression at IoU 0.7, highest predicted IoU first.
    /// </summary>
    public List<PromptedSegmentationResult<T>> SegmentEverything()
    {
        EnsureEmbedding();
        const int perSide = 32, perBatch = 64;
        const double iouThreshold = 0.88, stabilityThreshold = 0.95, nmsThreshold = 0.7;
        var candidates = new List<(double Iou, double Stability, double[] Box, Tensor<T> Mask, Tensor<T> Low)>();
        var grid = new List<(double X, double Y)>();
        for (int i = 0; i < perSide; i++)
            for (int j = 0; j < perSide; j++)
            {
                double offset = 1.0 / (2 * perSide), step = (1 - 2 * offset) / (perSide - 1);
                grid.Add(((offset + j * step) * _originalWidth, (offset + i * step) * _originalHeight));
            }
        for (int start = 0; start < grid.Count; start += perBatch)
        {
            int n = Math.Min(perBatch, grid.Count - start);
            var coordinates = new double[2 * n];
            var ones = new double[n];
            for (int i = 0; i < n; i++)
            {
                coordinates[2 * i] = Scale(grid[start + i].X, true);
                coordinates[2 * i + 1] = Scale(grid[start + i].Y, false);
                ones[i] = 1.0;
            }
            var points = FromDoubles(coordinates, new[] { n, 1, 2 });
            var labels = FromDoubles(ones, new[] { n, 1 });
            // Low-resolution logits and IoU predictions for the whole batch; only the masks that pass the IoU threshold
            // are brought to the image's size, one at a time, so a large image never holds the batch at full resolution.
            var (iou, low) = DecodeLowRes(points, labels, multimask: true);
            int masks = low.Shape[1];
            var ious = Doubles(iou);
            for (int b = 0; b < n; b++)
                for (int m = 0; m < masks; m++)
                {
                    double predicted = ious[b * masks + m];
                    if (predicted <= iouThreshold) continue;
                    var candidateLow = _engine.TensorSlice(low, new[] { b, m, 0, 0 }, new[] { 1, 1, low.Shape[2], low.Shape[3] });
                    Tensor<T> full;
                    using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                        full = Postprocess(candidateLow, _inputHeight, _inputWidth, _originalHeight, _originalWidth);
                    int h = full.Shape[2], w = full.Shape[3];
                    var plane = Doubles(full);
                    double stability = StabilityScore(plane, 1.0);
                    if (stability < stabilityThreshold) continue;
                    var binary = new double[h * w];
                    int x0 = int.MaxValue, y0 = int.MaxValue, x1 = -1, y1 = -1;
                    for (int y = 0; y < h; y++)
                        for (int x = 0; x < w; x++)
                        {
                            if (plane[y * w + x] <= 0) continue;
                            binary[y * w + x] = 1.0;
                            x0 = Math.Min(x0, x); y0 = Math.Min(y0, y); x1 = Math.Max(x1, x); y1 = Math.Max(y1, y);
                        }
                    var mask = FromDoubles(binary, new[] { 1, h, w });
                    // An empty mask's box is [0, 0, 0, 0], as batched_mask_to_box gives it.
                    var box = x1 < 0 ? new double[4] : new double[] { x0, y0, x1, y1 };
                    var lowPlane = _engine.Reshape(_engine.TensorSlice(low, new[] { b, m, 0, 0 }, new[] { 1, 1, low.Shape[2], low.Shape[3] }),
                        new[] { low.Shape[2], low.Shape[3] });
                    candidates.Add((predicted, stability, box, mask, lowPlane));
                }
        }
        // torchvision's batched_nms with one category: highest score first, drop boxes overlapping a kept one above the
        // threshold (areas without +1, as torchvision computes them).
        var order = Enumerable.Range(0, candidates.Count).OrderByDescending(i => candidates[i].Iou).ToList();
        var kept = new List<int>();
        foreach (int i in order)
        {
            var a = candidates[i].Box;
            bool suppressed = kept.Any(j =>
            {
                var b = candidates[j].Box;
                double iw = Math.Max(0, Math.Min(a[2], b[2]) - Math.Max(a[0], b[0]));
                double ih = Math.Max(0, Math.Min(a[3], b[3]) - Math.Max(a[1], b[1]));
                double inter = iw * ih;
                double union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
                return union > 0 && inter / union > nmsThreshold;
            });
            if (!suppressed) kept.Add(i);
        }
        return kept.Select(i => new PromptedSegmentationResult<T>
        {
            Masks = candidates[i].Mask,
            Scores = new[] { candidates[i].Iou },
            StabilityScores = new[] { candidates[i].Stability },
            LowResLogits = candidates[i].Low,
        }).ToList();
    }

    // ------------------------------------------------------------------ prompt-free pass

    /// <summary>
    /// A training batch <c>[B, C, H, W]</c> brought to the encoder's input: SAM's <c>Sam.forward</c> takes images already
    /// at most the encoder size (normalized and padded only); the square transforms resize as at inference.
    /// </summary>
    public Tensor<T> PrepareTraining(Tensor<T> x) => Square ? Prepare(x) : Network.Preprocess(x);

    /// <summary>Low-resolution logits of a training batch brought back to its <paramref name="height"/>×<paramref name="width"/>.</summary>
    public Tensor<T> PostprocessTraining(Tensor<T> logits, int height, int width) => Postprocess(logits, height, width, height, width);

    /// <summary>
    /// The single-mask logits <c>[B, 1, H, W]</c> of a batch <c>[B, C, H, W]</c> with no prompt, or with
    /// <paramref name="boxes"/> <c>[B, 4]</c> (one box per image, in its pixels; MedSAM's prompt): each image encoded and
    /// decoded on its own, the logits brought back to the image's size. With <paramref name="probabilities"/> the
    /// low-resolution logits pass through the sigmoid before they are resized (MedSAM's <c>medsam_inference</c>).
    /// </summary>
    public Tensor<T> Forward(Tensor<T> input, Tensor<T>? boxes = null, bool probabilities = false)
    {
        var net = Network;
        int b = input.Shape[0], h = input.Shape[2], w = input.Shape[3], size = net.Configuration.ImageSize;
        // An image that fits the encoder square is normalized and padded (SAM's Sam.forward); a larger one is resized
        // to the encoder's longest side first, as SetImage does, and its mask is cropped and brought back to its size.
        bool resize = Square || h > size || w > size;
        var (rh, rw) = resize ? ResizedSize(h, w) : (h, w);
        var embedding = net.EncodeImage(resize ? Prepare(input) : net.Preprocess(input));
        var positional = net.DensePositional();
        Tensor<T>? scaledBoxes = null;
        if (boxes is not null)
        {
            var corners = Doubles(boxes);
            for (int k = 0; k < corners.Length; k++) corners[k] *= k % 2 == 0 ? (double)rw / w : (double)rh / h;
            scaledBoxes = FromDoubles(corners, new[] { b, 4 });
        }
        var outputs = new Tensor<T>[b];
        for (int i = 0; i < b; i++)
        {
            var one = _engine.TensorSlice(embedding, new[] { i, 0, 0, 0 }, new[] { 1, embedding.Shape[1], embedding.Shape[2], embedding.Shape[3] });
            var box = scaledBoxes is null ? null : _engine.TensorSlice(scaledBoxes, new[] { i, 0 }, new[] { 1, 4 });
            var (sparse, dense) = net.EncodePrompts(null, null, box, null);
            var low = net.DecodeMasks(one, positional, sparse, dense, multimask: false).Logits;
            outputs[i] = Postprocess(probabilities ? _engine.TensorSigmoid(low) : low, rh, rw, h, w);
        }
        return b == 1 ? outputs[0] : _engine.TensorConcatenate(outputs, 0);
    }
}

/// <summary>
/// Prompting for a SAM-family model built from an ONNX file, whose session maps an image to a feature map
/// <c>[C, h, w]</c> (the embedding <see cref="Common.PromptableSegmentationBase{T}.SetImage"/> keeps): the prompt gates
/// the per-pixel channel mean of the features and the gated scores are thresholded into masks. The native network's
/// prompt encoder and mask decoder are not in the session, so this is the generic promptable path.
/// </summary>
internal static class SamFeatureMapPrompts
{
    /// <summary>The masks for points <c>[k, 2]</c> with labels <c>[k]</c>: a Gaussian attention around each point.</summary>
    public static PromptedSegmentationResult<T> FromPoints<T>(Tensor<T> embedding, Tensor<T> points, Tensor<T> labels)
    {
        var features = Common.SegmentationPostProcessing.PromptFeatures(embedding);
        int h = features.Shape[1], w = features.Shape[2];
        var attention = Common.SegmentationPostProcessing.PointAttention(points, labels, h, w, sigma: Math.Max(h, w) / 10.0);
        var scores = Common.SegmentationPostProcessing.GatedChannelMean(features, Common.SegmentationTensorOps.Sigmoid(attention));
        return Common.SegmentationPostProcessing.PromptMasksFromScores(scores, h, w);
    }

    /// <summary>The masks for a box <c>[4]</c> (x0, y0, x1, y1 on the feature grid).</summary>
    public static PromptedSegmentationResult<T> FromBox<T>(Tensor<T> embedding, Tensor<T> box)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var features = Common.SegmentationPostProcessing.PromptFeatures(embedding);
        int h = features.Shape[1], w = features.Shape[2];
        var gate = Common.SegmentationTensorOps.BoxMask<T>(h, w,
            (int)numOps.ToDouble(box[0]), (int)numOps.ToDouble(box[1]), (int)numOps.ToDouble(box[2]), (int)numOps.ToDouble(box[3]));
        return Common.SegmentationPostProcessing.PromptMasksFromScores(
            Common.SegmentationPostProcessing.GatedChannelMean(features, gate), h, w);
    }

    /// <summary>The masks for a mask prompt <c>[H, W]</c>: its positive pixels gate the features.</summary>
    public static PromptedSegmentationResult<T> FromMask<T>(Tensor<T> embedding, Tensor<T> mask)
    {
        var features = Common.SegmentationPostProcessing.PromptFeatures(embedding);
        int h = features.Shape[1], w = features.Shape[2];
        return Common.SegmentationPostProcessing.PromptMasksFromScores(Common.SegmentationPostProcessing.GatedChannelMean(
            features, Common.SegmentationPostProcessing.PositiveMaskGate(mask, h, w)), h, w);
    }

    /// <summary>One mask per class of the feature map.</summary>
    public static List<PromptedSegmentationResult<T>> Everything<T>(Tensor<T> embedding)
    {
        var features = Common.SegmentationPostProcessing.PromptFeatures(embedding);
        return Common.SegmentationPostProcessing.SegmentEveryClass(features, Common.SegmentationTensorOps.SoftmaxAlongClassDim(features));
    }
}

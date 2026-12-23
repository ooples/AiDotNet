using AiDotNet.ComputerVision.Detection;

namespace AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;

/// <summary>
/// One training batch in the layout ultralytics' segmentation losses read: per image, each object's class and pixel
/// <c>xyxy</c> box, and one overlap index mask at the prototype resolution (<c>overlap_mask=True</c>: 0 is background
/// and <c>k</c> marks the image's <c>k</c>-th object).
/// </summary>
internal sealed class YoloSegmentationTargets
{
    /// <summary>ultralytics' <c>mask_ratio</c>: training masks are a quarter of the image's size, the prototypes' size.</summary>
    internal const int MaskRatio = 4;

    /// <summary>Creates a batch from per-image arrays.</summary>
    /// <param name="imageHeight">Input height in pixels.</param>
    /// <param name="imageWidth">Input width in pixels.</param>
    /// <param name="maskHeight">Height of the index masks.</param>
    /// <param name="maskWidth">Width of the index masks.</param>
    /// <param name="classes">Per image, each object's class.</param>
    /// <param name="boxes">Per image, four pixel corners (<c>x1, y1, x2, y2</c>) per object.</param>
    /// <param name="masks">Per image, the overlap index mask (<c>maskHeight · maskWidth</c> values, 0 to the object count).</param>
    internal YoloSegmentationTargets(int imageHeight, int imageWidth, int maskHeight, int maskWidth,
        int[][] classes, double[][] boxes, int[][] masks)
    {
        if (classes is null) throw new ArgumentNullException(nameof(classes));
        if (boxes is null) throw new ArgumentNullException(nameof(boxes));
        if (masks is null) throw new ArgumentNullException(nameof(masks));
        if (classes.Length == 0 || boxes.Length != classes.Length || masks.Length != classes.Length)
            throw new ArgumentException("Every image needs its classes, boxes and mask.");
        for (int b = 0; b < classes.Length; b++)
        {
            if (boxes[b].Length != 4 * classes[b].Length)
                throw new ArgumentException($"Image {b} has {classes[b].Length} classes but {boxes[b].Length / 4} boxes.", nameof(boxes));
            if (masks[b].Length != maskHeight * maskWidth)
                throw new ArgumentException($"Image {b}'s mask has {masks[b].Length} values, not {maskHeight}x{maskWidth}.", nameof(masks));
            foreach (int id in masks[b])
                if (id < 0 || id > classes[b].Length)
                    throw new ArgumentException($"Image {b}'s mask names object {id}, but the image has {classes[b].Length}.", nameof(masks));
        }
        ImageHeight = imageHeight;
        ImageWidth = imageWidth;
        MaskHeight = maskHeight;
        MaskWidth = maskWidth;
        Classes = classes;
        Boxes = boxes;
        Masks = masks;
    }

    internal int ImageHeight { get; }
    internal int ImageWidth { get; }
    internal int MaskHeight { get; }
    internal int MaskWidth { get; }
    internal int[][] Classes { get; }
    internal double[][] Boxes { get; }
    internal int[][] Masks { get; }
    internal int ImageCount => Classes.Length;

    /// <summary>
    /// Builds the batch the ultralytics data pipeline would hand the loss for these objects
    /// (<c>polygons2masks_overlap</c> with <c>mask_ratio</c> 4): each binary mask is reduced to a quarter of the image as
    /// OpenCV's bilinear <c>cv2.resize</c> reduces a 0/1 image (a reduced pixel is set when at least two of the four
    /// source pixels at its centre are), the objects are ordered by reduced area, largest first (ties keep their input
    /// order), and drawn in that order so a smaller object covers a larger one. Boxes are the targets' normalized
    /// centre-size boxes in pixels.
    /// </summary>
    internal static YoloSegmentationTargets FromInstances<T>(
        IReadOnlyList<IReadOnlyList<InstanceSegmentationTrainingTarget<T>>> targets, int imageHeight, int imageWidth, int numClasses)
    {
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (imageHeight % MaskRatio != 0 || imageWidth % MaskRatio != 0)
            throw new ArgumentException($"The image sides must be multiples of {MaskRatio}.");
        int mh = imageHeight / MaskRatio, mw = imageWidth / MaskRatio;
        var classes = new int[targets.Count][];
        var boxes = new double[targets.Count][];
        var masks = new int[targets.Count][];
        for (int b = 0; b < targets.Count; b++)
        {
            var objects = targets[b] ?? throw new ArgumentException($"Image {b} has no target list; pass an empty one.", nameof(targets));
            int n = objects.Count;
            var reduced = new bool[n][];
            var area = new int[n];
            var objectClasses = new int[n];
            var objectBoxes = new double[4 * n];
            for (int i = 0; i < n; i++)
            {
                var target = objects[i] ?? throw new ArgumentException($"Image {b} has a null target.", nameof(targets));
                if (target.ClassId < 0 || target.ClassId >= numClasses)
                    throw new ArgumentException($"Class {target.ClassId} is outside the model's {numClasses} classes.", nameof(targets));
                if (target.Mask.Shape[0] != imageHeight || target.Mask.Shape[1] != imageWidth)
                    throw new ArgumentException($"Each mask must be [{imageHeight}, {imageWidth}], the input's size.", nameof(targets));
                objectClasses[i] = target.ClassId;
                var box = DetectionBox(target.Box);
                double cx = box[0] * imageWidth, cy = box[1] * imageHeight, w = box[2] * imageWidth, h = box[3] * imageHeight;
                objectBoxes[4 * i] = cx - w / 2;
                objectBoxes[4 * i + 1] = cy - h / 2;
                objectBoxes[4 * i + 2] = cx + w / 2;
                objectBoxes[4 * i + 3] = cy + h / 2;
                (reduced[i], area[i]) = Reduce(target.Mask.Contiguous().Cast<double>().ToArray(), imageWidth, mh, mw);
            }
            var order = Enumerable.Range(0, n).OrderByDescending(i => area[i]).ThenBy(i => i).ToArray();
            var map = new int[mh * mw];
            classes[b] = new int[n];
            boxes[b] = new double[4 * n];
            for (int k = 0; k < n; k++)
            {
                int i = order[k];
                classes[b][k] = objectClasses[i];
                Array.Copy(objectBoxes, 4 * i, boxes[b], 4 * k, 4);
                for (int p = 0; p < map.Length; p++)
                    if (reduced[i][p]) map[p] = k + 1;
            }
            masks[b] = map;
        }
        return new YoloSegmentationTargets(imageHeight, imageWidth, mh, mw, classes, boxes, masks);
    }

    /// <summary>
    /// The targets as tensors a compiled plan can rebind: the sizes, each image's object count and every object's class
    /// and box, and the masks <c>[B, H, W]</c>. The object list is padded (never cut) to a power of two, so batches
    /// with similar numbers of objects share one plan; the counts say which entries are real.
    /// </summary>
    internal (Tensor<T> Objects, Tensor<T> Masks) ToTensors<T>()
    {
        var values = new List<double> { ImageHeight, ImageWidth };
        values.AddRange(Classes.Select(c => (double)c.Length));
        int header = values.Count, objects = Classes.Sum(c => c.Length), capacity = 1;
        for (int b = 0; b < ImageCount; b++)
            for (int i = 0; i < Classes[b].Length; i++)
            {
                values.Add(Classes[b][i]);
                for (int side = 0; side < 4; side++) values.Add(Boxes[b][4 * i + side]);
            }
        while (capacity < objects) capacity *= 2;
        values.AddRange(new double[header + 5 * capacity - values.Count]);
        // Packed as well: a narrow T has no value for every object number (Half has none for 2049).
        var ids = Training.CompiledStepHostObjective<T>.Pack(Masks.SelectMany(m => m.Select(id => (double)id)).ToArray());
        var masks = new Tensor<T>(new[] { ids.Shape[0], ImageCount, MaskHeight, MaskWidth }, new Vector<T>(ids.ToArray()));
        return (Training.CompiledStepHostObjective<T>.Pack(values), masks);
    }

    /// <summary>The targets <see cref="ToTensors{T}"/> wrote.</summary>
    internal static YoloSegmentationTargets FromTensors<T>(Tensor<T> objects, Tensor<T> masks)
    {
        if (objects is null) throw new ArgumentNullException(nameof(objects));
        if (masks is null) throw new ArgumentNullException(nameof(masks));
        var values = Training.CompiledStepHostObjective<T>.Unpack(objects);
        int images = masks.Shape[1], cells = masks.Shape[2] * masks.Shape[3], next = 2 + images;
        var ids = Training.CompiledStepHostObjective<T>.Unpack(
            new Tensor<T>(new[] { masks.Shape[0], images * cells }, new Vector<T>(masks.ToArray())));
        var classes = new int[images][];
        var boxes = new double[images][];
        var maps = new int[images][];
        for (int b = 0; b < images; b++)
        {
            int count = (int)Math.Round(values[2 + b]);
            classes[b] = new int[count];
            boxes[b] = new double[4 * count];
            for (int i = 0; i < count; i++, next += 5)
            {
                classes[b][i] = (int)Math.Round(values[next]);
                Array.Copy(values, next + 1, boxes[b], 4 * i, 4);
            }
            maps[b] = new int[cells];
            for (int p = 0; p < cells; p++) maps[b][p] = (int)Math.Round(ids[b * cells + p]);
        }
        return new YoloSegmentationTargets((int)Math.Round(values[0]), (int)Math.Round(values[1]),
            masks.Shape[2], masks.Shape[3], classes, boxes, maps);
    }

    private static double[] DetectionBox<T>(DetectionTrainingTarget<T> box)
        => new Tensor<T>(new[] { 4 }, new Vector<T>(new[] { box.CenterX, box.CenterY, box.Width, box.Height })).Cast<double>().ToArray();

    // cv2.resize(INTER_LINEAR) of a 0/1 image by 1/4: the sample at (4y + 1.5, 4x + 1.5) averages the four pixels
    // around it with equal weights and rounds half up.
    private static (bool[] Mask, int Area) Reduce(double[] full, int width, int mh, int mw)
    {
        var reduced = new bool[mh * mw];
        int area = 0;
        for (int y = 0; y < mh; y++)
            for (int x = 0; x < mw; x++)
            {
                int set = 0;
                for (int dy = 1; dy <= 2; dy++)
                    for (int dx = 1; dx <= 2; dx++)
                        if (full[(MaskRatio * y + dy) * width + MaskRatio * x + dx] >= 0.5) set++;
                if (set >= 2)
                {
                    reduced[y * mw + x] = true;
                    area++;
                }
            }
        return (reduced, area);
    }
}

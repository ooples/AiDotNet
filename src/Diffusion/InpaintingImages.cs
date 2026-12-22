using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Diffusion;

/// <summary>
/// The image work around inpainting, as diffusers' <c>VaeImageProcessor</c> does it with Pillow, without rounding to 8 bits.
/// Images are [batch, channels, height, width].
/// </summary>
internal static class InpaintingImages<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>A rectangle of an image: the first row and column, and the size.</summary>
    internal readonly record struct Region(int Top, int Left, int Height, int Width);

    /// <summary>One channel of mask per image, at the image's size.</summary>
    internal static Tensor<T> FitMask(Tensor<T> mask, int batch, int height, int width)
    {
        if (mask is null) throw new ArgumentNullException(nameof(mask));
        if (mask.Rank != 4)
            throw new ArgumentException($"The mask must be [batch, 1, height, width]; got {mask.Rank} dimensions.", nameof(mask));
        int count = mask.Shape[0], maskHeight = mask.Shape[2], maskWidth = mask.Shape[3];
        if (count != 1 && count != batch)
            throw new ArgumentException($"There must be one mask, or one for each of the {batch} images; got {count}.", nameof(mask));
        if ((long)maskHeight * width != (long)maskWidth * height)
            throw new ArgumentException(
                $"The mask is {maskHeight} x {maskWidth} and the image {height} x {width} (height x width). Their proportions must match.",
                nameof(mask));

        var fitted = Engine.TensorNarrow(mask, 1, 0, 1);
        if (maskHeight != height || maskWidth != width)
        {
            fitted = Pick(fitted, 2, height, row => (int)((long)row * maskHeight / height));
            fitted = Pick(fitted, 3, width, column => (int)((long)column * maskWidth / width));
        }

        return count == batch ? fitted : Engine.TensorBroadcastTo(fitted, new[] { batch, 1, height, width }).Clone();
    }

    /// <summary>1 where the mask reaches the threshold, else 0.</summary>
    internal static Tensor<T> Binarize(Tensor<T> mask, double threshold)
    {
        var values = Doubles(mask);
        for (int i = 0; i < values.Length; i++) values[i] = values[i] >= threshold ? 1.0 : 0.0;
        return FromDoubles(values, mask._shape);
    }

    /// <summary>The original where the mask is 0, the generated image where it is 1.</summary>
    internal static Tensor<T> Overlay(Tensor<T> original, Tensor<T> generated, Tensor<T> mask)
    {
        if (!original._shape.SequenceEqual(generated._shape))
            throw new InvalidOperationException(
                $"The original image is [{string.Join(", ", original._shape)}] and the generated one [{string.Join(", ", generated._shape)}], "
                + "so the original's pixels can't be put back. Use an image size the model can reproduce.");
        var weights = Engine.TensorBroadcastTo(mask, original._shape);
        return Engine.TensorAdd(
            Engine.TensorMultiply(original, Engine.ScalarMinusTensor(Ops.One, weights)),
            Engine.TensorMultiply(generated, weights));
    }

    /// <summary>Pillow's <c>GaussianBlur</c>: three box blurs with fractional ends along each axis, edges repeated.</summary>
    internal static Tensor<T> Blur(Tensor<T> image, double radius)
    {
        if (radius == 0.0) return image;
        int height = image.Shape[2], width = image.Shape[3];
        return Transform(image, BlurWeights(height, radius), height, BlurWeights(width, radius), width);
    }

    /// <summary>
    /// diffusers' <c>get_crop_region</c>: the smallest rectangle around image <paramref name="index"/>'s mask, plus
    /// <paramref name="padding"/>, widened to the proportions it is generated at and moved back into the image.
    /// </summary>
    internal static Region CropRegion(Tensor<T> mask, int index, int padding, int generationHeight, int generationWidth)
    {
        int height = mask.Shape[2], width = mask.Shape[3];
        var values = Doubles(Engine.TensorNarrow(mask, 0, index, 1));
        int left = width, top = height, right = 0, bottom = 0;
        for (int i = 0; i < values.Length; i++)
        {
            // Pillow's masks have 8 bits, so what rounds to 0 there does not count.
            if (values[i] < 0.5 / 255.0) continue;
            int row = i / width, column = i % width;
            left = Math.Min(left, column);
            right = Math.Max(right, column + 1);
            top = Math.Min(top, row);
            bottom = Math.Max(bottom, row + 1);
        }

        if (right == 0)
            throw new ArgumentException($"The mask of image {index} is empty, so there is no area to crop.", nameof(mask));

        left = Math.Max(left - padding, 0);
        top = Math.Max(top - padding, 0);
        right = Math.Min(right + padding, width);
        bottom = Math.Min(bottom + padding, height);

        double proportions = (double)generationWidth / generationHeight;
        if ((double)(right - left) / (bottom - top) > proportions)
            Widen(ref top, ref bottom, (right - left) / proportions, height);
        else
            Widen(ref left, ref right, (bottom - top) * proportions, width);
        return new Region(top, left, bottom - top, right - left);
    }

    /// <summary>Cuts the region out and enlarges it to the size it is generated at; missing borders repeat the edge.</summary>
    internal static Tensor<T> CutOut(Tensor<T> image, Region region, int height, int width)
    {
        var part = Engine.TensorNarrow(Engine.TensorNarrow(image, 2, region.Top, region.Height), 3, region.Left, region.Width).Clone();
        bool wider = (double)width / height < (double)region.Width / region.Height;
        return ResizeCentered(part, height, width,
            wider ? region.Height * width / region.Width : height,
            wider ? width : region.Width * height / region.Height);
    }

    /// <summary>Reduces a generated region to its place in an otherwise empty image; what sticks out is cut off.</summary>
    internal static Tensor<T> PutBack(Tensor<T> generated, Region region, int height, int width)
    {
        int fromHeight = generated.Shape[2], fromWidth = generated.Shape[3];
        bool wider = (double)region.Width / region.Height > (double)fromWidth / fromHeight;
        var part = ResizeCentered(generated, region.Height, region.Width,
            wider ? fromHeight * region.Width / fromWidth : region.Height,
            wider ? region.Width : fromWidth * region.Height / fromHeight);
        var place = Transform(part, Shift(height, region.Top, region.Height), height, Shift(width, region.Left, region.Width), width);
        return place;
    }

    private static void Widen(ref int start, ref int end, double desired, int limit)
    {
        int difference = (int)(desired - (end - start));
        start -= difference / 2;
        end += difference - difference / 2;
        if (end >= limit)
        {
            start -= end - limit;
            end = limit;
        }

        if (start < 0)
        {
            end -= start;
            start = 0;
        }

        end = Math.Min(end, limit);
    }

    private static Tensor<T> ResizeCentered(Tensor<T> image, int height, int width, int resizedHeight, int resizedWidth)
    {
        resizedHeight = Math.Max(1, resizedHeight);
        resizedWidth = Math.Max(1, resizedWidth);
        int fromHeight = image.Shape[2], fromWidth = image.Shape[3];
        if (resizedHeight != fromHeight || resizedWidth != fromWidth)
        {
            // Lanczos overshoots at edges; Pillow cuts that off at the ends of the 8-bit range.
            var source = Doubles(image);
            double low = source.Min(), high = source.Max();
            image = Transform(image, LanczosWeights(fromHeight, resizedHeight), resizedHeight,
                LanczosWeights(fromWidth, resizedWidth), resizedWidth, low, high);
        }

        int top = height / 2 - resizedHeight / 2, left = width / 2 - resizedWidth / 2;
        if (resizedHeight != height)
            image = Pick(image, 2, height, row => Math.Min(Math.Max(row - top, 0), resizedHeight - 1));
        if (resizedWidth != width)
            image = Pick(image, 3, width, column => Math.Min(Math.Max(column - left, 0), resizedWidth - 1));
        return image;
    }

    private static Tensor<T> Pick(Tensor<T> image, int axis, int size, Func<int, int> source) =>
        Engine.TensorIndexSelect(image, new Tensor<int>(new[] { size }, new Vector<int>(Enumerable.Range(0, size).Select(source).ToArray())), axis);

    /// <summary>Applies a weight matrix [new size, old size] along the width and then along the height, as Pillow orders them.</summary>
    private static Tensor<T> Transform(
        Tensor<T> image, double[] vertical, int height, double[] horizontal, int width, double? low = null, double? high = null)
    {
        int planes = image.Shape[0] * image.Shape[1], fromHeight = image.Shape[2], fromWidth = image.Shape[3];
        Tensor<T> Clamp(Tensor<T> x) => low is double l && high is double h ? Engine.TensorClamp(x, Ops.FromDouble(l), Ops.FromDouble(h)) : x;

        var across = Engine.TensorPermute(FromDoubles(horizontal, new[] { width, fromWidth }), new[] { 1, 0 }).Contiguous();
        var rows = Clamp(Engine.TensorMatMul(Engine.Reshape(image.Contiguous(), new[] { planes * fromHeight, fromWidth }), across));
        var columns = Engine.TensorPermute(Engine.Reshape(rows, new[] { planes, fromHeight, width }), new[] { 0, 2, 1 }).Contiguous();
        var down = Engine.TensorPermute(FromDoubles(vertical, new[] { height, fromHeight }), new[] { 1, 0 }).Contiguous();
        var result = Clamp(Engine.TensorMatMul(Engine.Reshape(columns, new[] { planes * width, fromHeight }), down));
        return Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(result, new[] { planes, width, height }), new[] { 0, 2, 1 }).Contiguous(),
            new[] { image.Shape[0], image.Shape[1], height, width });
    }

    private static double[] Shift(int size, int start, int length)
    {
        var weights = new double[size * length];
        for (int i = 0; i < length; i++) weights[(start + i) * length + i] = 1.0;
        return weights;
    }

    /// <summary>Pillow's Lanczos filter (three lobes, widened when reducing).</summary>
    private static double[] LanczosWeights(int from, int to)
    {
        static double Sinc(double x) => x == 0.0 ? 1.0 : Math.Sin(Math.PI * x) / (Math.PI * x);
        double scale = (double)from / to, filterScale = Math.Max(scale, 1.0), support = 3.0 * filterScale;
        var weights = new double[to * from];
        for (int i = 0; i < to; i++)
        {
            double center = (i + 0.5) * scale;
            int first = Math.Max((int)(center - support + 0.5), 0), end = Math.Min((int)(center + support + 0.5), from);
            double sum = 0.0;
            for (int j = first; j < end; j++)
            {
                double x = (j + 0.5 - center) / filterScale;
                double weight = x >= -3.0 && x < 3.0 ? Sinc(x) * Sinc(x / 3.0) : 0.0;
                weights[i * from + j] = weight;
                sum += weight;
            }

            for (int j = first; j < end; j++) weights[i * from + j] /= sum;
        }

        return weights;
    }

    private static double[] BlurWeights(int size, double radius)
    {
        const int passes = 3;
        double variance = radius * radius / passes;
        double whole = Math.Floor((Math.Sqrt(12.0 * variance + 1.0) - 1.0) / 2.0);
        double part = (2.0 * whole + 1.0) * (whole * (whole + 1.0) - 3.0 * variance)
            / (6.0 * (variance - (whole + 1.0) * (whole + 1.0)));
        int reach = (int)whole;
        double inner = 1.0 / (2.0 * (whole + part) + 1.0), outer = inner * part;

        var weights = new double[size * size];
        for (int i = 0; i < size; i++) weights[i * size + i] = 1.0;
        for (int pass = 0; pass < passes; pass++)
        {
            var next = new double[size * size];
            for (int i = 0; i < size; i++)
            {
                for (int offset = -reach - 1; offset <= reach + 1; offset++)
                {
                    double weight = Math.Abs(offset) > reach ? outer : inner;
                    int row = Math.Min(Math.Max(i + offset, 0), size - 1) * size;
                    for (int j = 0; j < size; j++) next[i * size + j] += weight * weights[row + j];
                }
            }

            weights = next;
        }

        return weights;
    }

    private static double[] Doubles(Tensor<T> tensor) => tensor.ToArray().Select(value => Ops.ToDouble(value)).ToArray();

    private static Tensor<T> FromDoubles(double[] values, int[] shape) =>
        new(shape, new Vector<T>(values.Select(value => Ops.FromDouble(value)).ToArray()));
}

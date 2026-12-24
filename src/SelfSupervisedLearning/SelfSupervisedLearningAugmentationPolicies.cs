using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// Makes the views of the self-supervised methods from a batch of images, following the published mixtures of random changes.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Every image gets its own crop, flip, colours and blur. Use <see cref="Apply"/> with a
/// <see cref="ViewAugmentation"/> of your own, or one of the published pairs below.</para>
/// </remarks>
public class SelfSupervisedLearningAugmentationPolicies<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static IEngine Engine => AiDotNetEngine.Current;
    private readonly Random _random;

    /// <summary>Creates the policies.</summary>
    /// <param name="seed">The seed of all random choices; null for random ones.</param>
    public SelfSupervisedLearningAugmentationPolicies(int? seed = null)
        : this(seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom())
    {
    }

    internal SelfSupervisedLearningAugmentationPolicies(Random random) => _random = random;

    // The published settings. SimCLR's colour strength is 1 on ImageNet: 0.8 for brightness, contrast and saturation, 0.2 for hue.
    internal static ViewAugmentation SimCLR => new() { Brightness = 0.8, Contrast = 0.8, Saturation = 0.8, Hue = 0.2 };
    internal static ViewAugmentation BYOLFirst => new() { BlurProbability = 1 };
    internal static ViewAugmentation BYOLSecond => new() { BlurProbability = 0.1, SolarizeProbability = 0.2 };
    internal static ViewAugmentation MoCo => new()
    {
        MinimumCropArea = 0.2, Interpolation = CropInterpolation.Bilinear, ColorJitterProbability = 1, Saturation = 0.4, Hue = 0.4,
        BlurProbability = 0,
    };
    internal static ViewAugmentation MoCoV2 => new() { MinimumCropArea = 0.2, Interpolation = CropInterpolation.Bilinear, Saturation = 0.4 };
    internal static ViewAugmentation DINOFirst => new() { MinimumCropArea = 0.4, BlurProbability = 1 };
    internal static ViewAugmentation DINOSecond => new() { MinimumCropArea = 0.4, BlurProbability = 0.1, SolarizeProbability = 0.2 };
    internal static ViewAugmentation DINOLocal => new() { MinimumCropArea = 0.05, MaximumCropArea = 0.4 };
    internal static ViewAugmentation MAE => new()
    {
        MinimumCropArea = 0.2, ColorJitterProbability = 0, GrayscaleProbability = 0, BlurProbability = 0, FeatureCorruption = 0,
    };

    /// <summary>Makes the two views of SimCLR.</summary>
    /// <param name="image">The images, <c>[B, C, H, W]</c> with values from 0 to 1.</param>
    public (Tensor<T> view1, Tensor<T> view2) ApplySimCLR(Tensor<T> image) => (Apply(image, SimCLR), Apply(image, SimCLR));

    /// <summary>Makes the two views of BYOL, which Barlow Twins and MoCo v3 use as well.</summary>
    /// <param name="image">The images, <c>[B, C, H, W]</c> with values from 0 to 1.</param>
    public (Tensor<T> view1, Tensor<T> view2) ApplyBYOL(Tensor<T> image) => (Apply(image, BYOLFirst), Apply(image, BYOLSecond));

    /// <summary>Makes the query and the key of the first version of MoCo.</summary>
    /// <param name="image">The images, <c>[B, C, H, W]</c> with values from 0 to 1.</param>
    public (Tensor<T> query, Tensor<T> key) ApplyMoCo(Tensor<T> image) => (Apply(image, MoCo), Apply(image, MoCo));

    /// <summary>Makes the query and the key of MoCo v2, which SimSiam uses as well.</summary>
    /// <param name="image">The images, <c>[B, C, H, W]</c> with values from 0 to 1.</param>
    public (Tensor<T> query, Tensor<T> key) ApplyMoCoV2(Tensor<T> image) => (Apply(image, MoCoV2), Apply(image, MoCoV2));

    /// <summary>Makes the large and small crops of DINO.</summary>
    /// <param name="image">The images, <c>[B, C, H, W]</c> with values from 0 to 1.</param>
    /// <param name="numGlobalCrops">Number of large crops. The first gets DINO's first mixture, the others the second.</param>
    /// <param name="numLocalCrops">Number of small crops.</param>
    /// <param name="localCropSize">Height and width of the small crops; null for the size of the image.</param>
    public (Tensor<T>[] globalViews, Tensor<T>[] localViews) ApplyDINO(
        Tensor<T> image, int numGlobalCrops = 2, int numLocalCrops = 8, int? localCropSize = null)
    {
        var local = DINOLocal;
        local.OutputSize = localCropSize;
        return (Enumerable.Range(0, numGlobalCrops).Select(i => Apply(image, i == 0 ? DINOFirst : DINOSecond)).ToArray(),
            Enumerable.Range(0, numLocalCrops).Select(_ => Apply(image, local)).ToArray());
    }

    /// <summary>Mirrors every image with probability 0.5 and changes nothing else.</summary>
    /// <param name="image">The images, <c>[B, C, H, W]</c>.</param>
    public Tensor<T> ApplyMinimal(Tensor<T> image)
    {
        Guard.NotNull(image);
        if (image.Rank != 4) return image;
        return PerImage(image, one => _random.NextDouble() < 0.5 ? Mirror(one) : one);
    }

    /// <summary>Makes one view of every image.</summary>
    /// <param name="image">The images, <c>[B, C, H, W]</c> with values from 0 to 1, or samples of any other shape.</param>
    /// <param name="augmentation">The mixture of changes.</param>
    public Tensor<T> Apply(Tensor<T> image, ViewAugmentation augmentation)
    {
        Guard.NotNull(image);
        Guard.NotNull(augmentation);
        augmentation.Validate();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return image.Rank == 4
            ? PerImage(image, one => ViewOf(one, augmentation))
            : Corrupt(image, augmentation.FeatureCorruption);
    }

    private static Tensor<T> PerImage(Tensor<T> images, Func<Tensor<T>, Tensor<T>> change)
    {
        int batch = images.Shape[0], channels = images.Shape[1], height = images.Shape[2], width = images.Shape[3];
        if (images.Length == 0) throw new ArgumentException("There are no images to augment.", nameof(images));
        var views = new Tensor<T>[batch];
        for (int i = 0; i < batch; i++)
            views[i] = change(Engine.TensorSlice(images, new[] { i, 0, 0, 0 }, new[] { 1, channels, height, width })).Contiguous();
        return batch == 1 ? views[0] : Engine.TensorConcatenate(views, 0);
    }

    private Tensor<T> ViewOf(Tensor<T> image, ViewAugmentation settings)
    {
        int height = image.Shape[2], width = image.Shape[3];
        var (top, left, cropHeight, cropWidth) = DrawCrop(height, width, settings);
        var view = Separable(image,
            ResizeWeights(height, top, cropHeight, settings.OutputSize ?? height, settings.Interpolation),
            ResizeWeights(width, left, cropWidth, settings.OutputSize ?? width, settings.Interpolation));
        if (settings.Interpolation == CropInterpolation.Bicubic) view = Clamp(view);
        if (_random.NextDouble() < settings.FlipProbability) view = Mirror(view);
        if (_random.NextDouble() < settings.ColorJitterProbability) view = Jitter(view, settings);
        if (_random.NextDouble() < settings.GrayscaleProbability) view = Grayscale(view);
        if (_random.NextDouble() < settings.BlurProbability)
            view = Blur(view, settings.MinimumBlur + _random.NextDouble() * (settings.MaximumBlur - settings.MinimumBlur));
        if (_random.NextDouble() < settings.SolarizeProbability) view = Solarize(view, settings.SolarizeThreshold);
        return view;
    }

    // torchvision's RandomResizedCrop: ten tries, then the largest centred crop with an allowed aspect ratio.
    private (int Top, int Left, int Height, int Width) DrawCrop(int height, int width, ViewAugmentation settings)
    {
        double lowest = Math.Log(settings.MinimumAspectRatio), highest = Math.Log(settings.MaximumAspectRatio);
        for (int attempt = 0; attempt < 10; attempt++)
        {
            double area = height * width * (settings.MinimumCropArea + _random.NextDouble() * (settings.MaximumCropArea - settings.MinimumCropArea));
            double aspect = Math.Exp(lowest + _random.NextDouble() * (highest - lowest));
            int w = (int)Math.Round(Math.Sqrt(area * aspect)), h = (int)Math.Round(Math.Sqrt(area / aspect));
            if (w > 0 && w <= width && h > 0 && h <= height)
                return (_random.Next(height - h + 1), _random.Next(width - w + 1), h, w);
        }

        double ratio = (double)width / height;
        int cutWidth = ratio > settings.MaximumAspectRatio ? Math.Max(1, (int)Math.Round(height * settings.MaximumAspectRatio)) : width;
        int cutHeight = ratio < settings.MinimumAspectRatio ? Math.Max(1, (int)Math.Round(width / settings.MinimumAspectRatio)) : height;
        return ((height - cutHeight) / 2, (width - cutWidth) / 2, cutHeight, cutWidth);
    }

    /// <summary>
    /// The matrix <c>[output, input]</c> that cuts <paramref name="crop"/> pixels out and resizes them as Pillow does, averaging over
    /// all source pixels when the crop shrinks.
    /// </summary>
    internal static Tensor<T> ResizeWeights(int input, int offset, int crop, int output, CropInterpolation interpolation)
    {
        double scale = (double)crop / output, width = Math.Max(scale, 1);
        double support = (interpolation == CropInterpolation.Bicubic ? 2 : 1) * width;
        var matrix = new Tensor<T>(new[] { output, input });
        var values = matrix.AsWritableSpan();
        var row = new double[crop];
        for (int i = 0; i < output; i++)
        {
            double centre = (i + 0.5) * scale, sum = 0;
            int first = Math.Max(0, (int)(centre - support + 0.5)), last = Math.Min(crop, (int)(centre + support + 0.5));
            for (int j = first; j < last; j++)
            {
                double x = (j + 0.5 - centre) / width;
                row[j] = interpolation == CropInterpolation.Bicubic ? ImagePatches.Cubic(x, -0.5) : Math.Max(0, 1 - Math.Abs(x));
                sum += row[j];
            }

            for (int j = first; j < last; j++) values[i * input + offset + j] = NumOps.FromDouble(row[j] / sum);
        }

        return matrix;
    }

    // Applies one matrix along the height and one along the width of [1, C, H, W].
    internal static Tensor<T> Separable(Tensor<T> image, Tensor<T> alongHeight, Tensor<T> alongWidth)
    {
        int channels = image.Shape[1], height = image.Shape[2], width = image.Shape[3];
        int newHeight = alongHeight.Shape[0], newWidth = alongWidth.Shape[0];
        var wide = Engine.Reshape(Engine.TensorMatMul(
            Engine.Reshape(image.Contiguous(), new[] { channels * height, width }), Engine.TensorTranspose(alongWidth)),
            new[] { channels, height, newWidth });
        var turned = Engine.Reshape(Engine.TensorPermute(wide, new[] { 0, 2, 1 }).Contiguous(), new[] { channels * newWidth, height });
        var tall = Engine.Reshape(Engine.TensorMatMul(turned, Engine.TensorTranspose(alongHeight)), new[] { channels, newWidth, newHeight });
        return Engine.Reshape(Engine.TensorPermute(tall, new[] { 0, 2, 1 }).Contiguous(), new[] { 1, channels, newHeight, newWidth });
    }

    private static Tensor<T> Mirror(Tensor<T> image)
    {
        int width = image.Shape[3];
        var order = Enumerable.Range(0, width).Select(i => width - 1 - i).ToArray();
        return Engine.TensorIndexSelect(image, new Tensor<int>(order, new[] { width }), 3);
    }

    // torchvision's ColorJitter: the four changes in a random order, each clamped to the range of a pixel.
    private Tensor<T> Jitter(Tensor<T> image, ViewAugmentation settings)
    {
        double Factor(double strength)
        {
            double lowest = Math.Max(0, 1 - strength);
            return lowest + _random.NextDouble() * (1 + strength - lowest);
        }

        double brightness = Factor(settings.Brightness), contrast = Factor(settings.Contrast), saturation = Factor(settings.Saturation);
        double hue = (2 * _random.NextDouble() - 1) * settings.Hue;
        foreach (int change in Enumerable.Range(0, 4).OrderBy(_ => _random.Next()).ToArray())
        {
            image = change switch
            {
                0 => AdjustBrightness(image, brightness),
                1 => AdjustContrast(image, contrast),
                2 => AdjustSaturation(image, saturation),
                _ => AdjustHue(image, hue),
            };
        }

        return image;
    }

    internal static Tensor<T> AdjustBrightness(Tensor<T> image, double factor)
        => Clamp(Engine.TensorMultiplyScalar(image, NumOps.FromDouble(factor)));

    internal static Tensor<T> AdjustContrast(Tensor<T> image, double factor)
    {
        double mean = NumOps.ToDouble(Engine.TensorMean(Luminance(image)));
        return Clamp(Engine.TensorAddScalar(
            Engine.TensorMultiplyScalar(image, NumOps.FromDouble(factor)), NumOps.FromDouble((1 - factor) * mean)));
    }

    internal static Tensor<T> AdjustSaturation(Tensor<T> image, double factor)
        => image.Shape[1] != 3
            ? image
            : Clamp(Engine.TensorAdd(
                Engine.TensorMultiplyScalar(image, NumOps.FromDouble(factor)),
                Engine.TensorMultiplyScalar(Grayscale(image), NumOps.FromDouble(1 - factor))));

    /// <summary>Turns the hue by a share of the colour circle, through hue, saturation and value.</summary>
    internal static Tensor<T> AdjustHue(Tensor<T> image, double shift)
    {
        if (image.Shape[1] != 3 || shift == 0) return image;
        int pixels = image.Shape[2] * image.Shape[3];
        var source = image.Contiguous().AsSpan();
        var result = new Tensor<T>(image.Shape.ToArray());
        var target = result.AsWritableSpan();
        for (int i = 0; i < pixels; i++)
        {
            double r = NumOps.ToDouble(source[i]), g = NumOps.ToDouble(source[pixels + i]), b = NumOps.ToDouble(source[2 * pixels + i]);
            double value = Math.Max(r, Math.Max(g, b)), range = value - Math.Min(r, Math.Min(g, b));
            if (range > 0)
            {
                double hue = value == r ? (g - b) / range : value == g ? 2 + (b - r) / range : 4 + (r - g) / range;
                hue = (hue / 6 + shift + 2) % 1 * 6;
                double Channel(double n)
                {
                    double k = (n + hue) % 6;
                    return value - range * Math.Max(0, Math.Min(Math.Min(k, 4 - k), 1));
                }

                (r, g, b) = (Channel(5), Channel(3), Channel(1));
            }

            target[i] = NumOps.FromDouble(r);
            target[pixels + i] = NumOps.FromDouble(g);
            target[2 * pixels + i] = NumOps.FromDouble(b);
        }

        return result;
    }

    // The luminance of ITU-R BT.601; one channel when the image has no colours.
    private static Tensor<T> Luminance(Tensor<T> image)
    {
        if (image.Shape[1] != 3) return image;
        int height = image.Shape[2], width = image.Shape[3];
        var weights = new Tensor<T>(new[] { 1, 3 });
        weights[0, 0] = NumOps.FromDouble(0.299);
        weights[0, 1] = NumOps.FromDouble(0.587);
        weights[0, 2] = NumOps.FromDouble(0.114);
        return Engine.Reshape(
            Engine.TensorMatMul(weights, Engine.Reshape(image.Contiguous(), new[] { 3, height * width })), new[] { 1, 1, height, width });
    }

    internal static Tensor<T> Grayscale(Tensor<T> image)
        => image.Shape[1] == 3 ? Engine.TensorTile(Luminance(image), new[] { 1, 3, 1, 1 }) : image;

    /// <summary>Blurs with a Gaussian of a tenth of the image's size (an odd number of pixels), repeating the pixels at the edge.</summary>
    internal static Tensor<T> Blur(Tensor<T> image, double deviation)
        => Separable(image, BlurWeights(image.Shape[2], deviation), BlurWeights(image.Shape[3], deviation));

    private static Tensor<T> BlurWeights(int size, double deviation)
    {
        int radius = Math.Max(1, size / 20);
        var kernel = Enumerable.Range(-radius, 2 * radius + 1).Select(x => Math.Exp(-0.5 * x * x / (deviation * deviation))).ToArray();
        double sum = kernel.Sum();
        var rows = new double[size * size];
        for (int i = 0; i < size; i++)
            for (int k = 0; k < kernel.Length; k++)
                rows[i * size + Math.Min(size - 1, Math.Max(0, i + k - radius))] += kernel[k] / sum;
        var matrix = new Tensor<T>(new[] { size, size });
        ConversionsHelper.FromDoubles<T>(rows, matrix.AsWritableSpan());
        return matrix;
    }

    internal static Tensor<T> Solarize(Tensor<T> image, double threshold)
        => Engine.TensorWhere(Engine.TensorLessThan(image, NumOps.FromDouble(threshold)), image, Engine.ScalarMinusTensor(NumOps.One, image));

    private static Tensor<T> Clamp(Tensor<T> image) => Engine.TensorClamp(image, NumOps.Zero, NumOps.One);

    // SCARF: a fixed number of features per sample, drawn anew, takes the value of a random sample of the batch.
    private Tensor<T> Corrupt(Tensor<T> samples, double share)
    {
        if (samples.Rank < 2 || share <= 0) return samples;
        int batch = samples.Shape[0], features = samples.Length / batch, changed = (int)(share * features);
        var source = samples.Contiguous();
        var result = source.Clone();
        var from = source.AsSpan();
        var to = result.AsWritableSpan();
        for (int i = 0; i < batch; i++)
            foreach (int feature in Enumerable.Range(0, features).OrderBy(_ => _random.Next()).Take(changed))
                to[i * features + feature] = from[_random.Next(batch) * features + feature];
        return result;
    }
}

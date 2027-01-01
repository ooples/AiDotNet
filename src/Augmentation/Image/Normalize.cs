using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace AiDotNet.Augmentation.Image;

/// <summary>
/// Normalizes an image tensor with per-channel mean and standard deviation.
/// </summary>
/// <remarks>
/// <para>
/// Normalization transforms pixel values using: <c>output = (input - mean) / std</c> for each
/// channel. This centers the data around zero and scales it to unit variance, which helps
/// neural networks train faster and converge more reliably.
/// </para>
/// <para><b>For Beginners:</b> Neural networks work better when input values are small numbers
/// centered around zero. Raw images have pixel values from 0 to 255 (or 0 to 1). Normalization
/// adjusts these values so they have a mean of 0 and standard deviation of 1, which makes
/// training more stable.</para>
/// <para><b>Common normalization values:</b>
/// <list type="bullet">
/// <item><b>ImageNet</b>: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]</item>
/// <item><b>CLIP</b>: mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]</item>
/// <item><b>Simple</b>: mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5] (maps [0,1] to [-1,1])</item>
/// </list>
/// </para>
/// <para><b>When to use:</b>
/// <list type="bullet">
/// <item>As the last step in preprocessing before model input</item>
/// <item>When using pretrained models (must match training normalization)</item>
/// </list>
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public class Normalize<T> : ImageAugmenterBase<T>
{
    /// <summary>
    /// Gets the per-channel mean values.
    /// </summary>
    public double[] Mean { get; }

    /// <summary>
    /// Gets the per-channel standard deviation values.
    /// </summary>
    public double[] Std { get; }

    private readonly T[] _meanValues;
    private readonly T[] _stdValues;

    /// <summary>
    /// Creates a new normalization augmentation with per-channel mean and std.
    /// </summary>
    /// <param name="mean">Per-channel mean values. Must have one value per channel.</param>
    /// <param name="std">Per-channel standard deviation values. Must have one value per channel. All values must be non-zero.</param>
    /// <param name="probability">The probability of applying this augmentation. Default is 1.0.</param>
    public Normalize(double[] mean, double[] std, double probability = 1.0)
        : base(probability)
    {
        if (mean == null || mean.Length == 0)
            throw new ArgumentException("Mean array must not be null or empty.", nameof(mean));
        if (std == null || std.Length == 0)
            throw new ArgumentException("Std array must not be null or empty.", nameof(std));
        if (mean.Length != std.Length)
            throw new ArgumentException("Mean and std arrays must have the same length.");

        for (int i = 0; i < std.Length; i++)
        {
            if (Math.Abs(std[i]) < 1e-10)
                throw new ArgumentException($"Std value at index {i} must be non-zero.", nameof(std));
        }

        Mean = (double[])mean.Clone();
        Std = (double[])std.Clone();
        _meanValues = Array.ConvertAll(Mean, m => NumOps.FromDouble(m));
        _stdValues = Array.ConvertAll(Std, s => NumOps.FromDouble(s));
    }

    /// <summary>
    /// Creates a normalization with ImageNet statistics.
    /// </summary>
    /// <param name="probability">The probability of applying this augmentation.</param>
    /// <returns>A Normalize instance with ImageNet mean and std.</returns>
    public static Normalize<T> ImageNet(double probability = 1.0) =>
        new([0.485, 0.456, 0.406], [0.229, 0.224, 0.225], probability);

    /// <summary>
    /// Creates a normalization with CLIP statistics.
    /// </summary>
    /// <param name="probability">The probability of applying this augmentation.</param>
    /// <returns>A Normalize instance with CLIP mean and std.</returns>
    public static Normalize<T> Clip(double probability = 1.0) =>
        new([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711], probability);

    /// <summary>
    /// Creates a normalization that maps [0,1] to [-1,1].
    /// </summary>
    /// <param name="channels">The number of channels. Default is 3.</param>
    /// <param name="probability">The probability of applying this augmentation.</param>
    /// <returns>A Normalize instance that maps to [-1,1] range.</returns>
    public static Normalize<T> NegativeOneToOne(int channels = 3, double probability = 1.0)
    {
        var mean = new double[channels];
        var std = new double[channels];
        for (int i = 0; i < channels; i++)
        {
            mean[i] = 0.5;
            std[i] = 0.5;
        }
        return new Normalize<T>(mean, std, probability);
    }

    /// <summary>
    /// Applies normalization: output = (input - mean) / std.
    /// </summary>
    protected override ImageTensor<T> ApplyAugmentation(ImageTensor<T> data, AugmentationContext<T> context)
    {
        var result = data.CreateEmptyLike();
        int height = data.Height;
        int width = data.Width;
        int channels = data.Channels;
        int planeSize = height * width;
        int totalElements = channels * planeSize;
        bool channelsLast = data.ChannelOrder == ChannelOrder.HWC || data.ChannelOrder == ChannelOrder.BHWC;

        var src = data.Data.Contiguous().AsSpan();
        var dst = result.Data.AsWritableSpan();

        if (typeof(T) == typeof(float))
        {
            ref float s = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src));
            ref float d = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst));
            if (!channelsLast)
            {
                for (int c = 0; c < channels; c++)
                {
                    float mean = (float)Mean[c % Mean.Length];
                    float std = (float)Std[c % Std.Length];
                    int start = c * planeSize;
                    int end = start + planeSize;
                    for (int i = start; i < end; i++)
                    {
                        Unsafe.Add(ref d, i) = (Unsafe.Add(ref s, i) - mean) / std;
                    }
                }
            }
            else
            {
                var means = new float[channels];
                var stds = new float[channels];
                for (int c = 0; c < channels; c++)
                {
                    means[c] = (float)Mean[c % Mean.Length];
                    stds[c] = (float)Std[c % Std.Length];
                }
                for (int i = 0; i < totalElements; i += channels)
                {
                    for (int c = 0; c < channels; c++)
                    {
                        Unsafe.Add(ref d, i + c) = (Unsafe.Add(ref s, i + c) - means[c]) / stds[c];
                    }
                }
            }
        }
        else if (typeof(T) == typeof(double))
        {
            ref double s = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src));
            ref double d = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dst));
            if (!channelsLast)
            {
                for (int c = 0; c < channels; c++)
                {
                    double mean = Mean[c % Mean.Length];
                    double std = Std[c % Std.Length];
                    int start = c * planeSize;
                    int end = start + planeSize;
                    for (int i = start; i < end; i++)
                    {
                        Unsafe.Add(ref d, i) = (Unsafe.Add(ref s, i) - mean) / std;
                    }
                }
            }
            else
            {
                var means = new double[channels];
                var stds = new double[channels];
                for (int c = 0; c < channels; c++)
                {
                    means[c] = Mean[c % Mean.Length];
                    stds[c] = Std[c % Std.Length];
                }
                for (int i = 0; i < totalElements; i += channels)
                {
                    for (int c = 0; c < channels; c++)
                    {
                        Unsafe.Add(ref d, i + c) = (Unsafe.Add(ref s, i + c) - means[c]) / stds[c];
                    }
                }
            }
        }
        else
        {
            var engine = Engine;
            var mean = ChannelParameters(engine, _meanValues, channels);
            var std = ChannelParameters(engine, _stdValues, channels);
            result.SetFromPlanarTensor(engine.TensorDivide(engine.TensorSubtract(data.ToPlanarTensor(), mean), std));
        }

        // Track normalization state
        result.IsNormalized = true;
        result.NormalizationMean = (T[])_meanValues.Clone();
        result.NormalizationStd = (T[])_stdValues.Clone();

        return result;
    }

    /// <summary>
    /// Repeats per-channel parameters cyclically to a [channels, 1, 1] tensor.
    /// </summary>
    private static Tensor<T> ChannelParameters(IEngine engine, T[] values, int channels)
    {
        var source = new Tensor<T>((T[])values.Clone(), [values.Length]);
        int repeats = (channels + values.Length - 1) / values.Length;
        var tiled = engine.TensorSlice(engine.TensorTile(source, [repeats]), [0], [channels]);
        return engine.Reshape(tiled, [channels, 1, 1]);
    }

    /// <inheritdoc />
    public override IDictionary<string, object> GetParameters()
    {
        var parameters = base.GetParameters();
        parameters["mean"] = Mean;
        parameters["std"] = Std;
        return parameters;
    }
}

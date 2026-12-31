using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.LossFunctions;

/// <summary>
/// The Dice loss computed per channel and summed (or averaged) over the channels, as torch_em's <c>DiceLoss</c>
/// (the loss ViM-UNet and other torch_em models train with).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// For a prediction <c>x</c> and target <c>y</c> of shape <c>[B, C, ...]</c>, each channel c gets
/// <c>1 − 2 Σ x·y / max(Σ x² + Σ y², ε)</c>, the sums running over the batch and every spatial position; the loss is
/// the sum of the channel terms (torch_em's default) or their mean. Axis 1 is the channel axis and a rank-1 input is one
/// channel, which is also how <see cref="CalculateLoss"/> reads its vectors. When the number of spatial dimensions is
/// given, an input with exactly that many axes after the channel axis is read as one unbatched sample <c>[C, ...]</c>.
/// </para>
/// <para>
/// The target may also be class labels (<c>[B, ...]</c> or <c>[B, 1, ...]</c>, or the sample's <c>[...]</c> for an
/// unbatched prediction), which are one-hot encoded over the prediction's channels; each label must name a channel.
/// With an ignore index, the pixels labeled with it are left out as MONAI's masked Dice leaves them out: the prediction
/// and the one-hot target are both zeroed there before the sums.
/// </para>
/// <para>
/// <b>For Beginners:</b> Dice loss measures how much a predicted mask overlaps the true mask (0 is perfect overlap).
/// Computing it per channel gives every channel (for example "foreground" and "boundary") the same weight, however
/// many pixels it covers. The prediction should be probabilities, such as a sigmoid output.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Segmentation)]
[LossTask(LossTask.SemanticSegmentation)]
[LossTask(LossTask.InstanceSegmentation)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, HandlesImbalancedData = true, RequiresProbabilityInputs = true, TestInputFormat = LossTestInputFormat.SegmentationMask, ExpectedOutput = OutputType.Probabilities)]
public class ChannelwiseDiceLoss<T> : LossFunctionBase<T>, AiDotNet.ComputerVision.Segmentation.Common.IIgnoreIndexLoss
{
    private readonly double _epsilon;
    private readonly bool _averageChannels;
    private readonly int? _spatialDimensions;
    private readonly int? _ignoreIndex;

    /// <summary>Creates the loss.</summary>
    /// <param name="epsilon">The floor of each channel's denominator (torch_em's <c>eps</c>, 1e-7).</param>
    /// <param name="averageChannels">Average the channel terms instead of summing them (torch_em's
    /// <c>reduce_channel="mean"</c>; the default sums, as torch_em does).</param>
    /// <param name="spatialDimensions">The number of spatial axes of one sample (2 for images, 3 for volumes), so an
    /// unbatched <c>[C, ...]</c> input is read with axis 0 as the channel axis; null always reads axis 1 as the channel
    /// axis, as torch_em does.</param>
    /// <param name="ignoreIndex">The class label whose pixels a class-label target leaves out of the loss (the
    /// prediction and the target are zeroed there, as MONAI's masked Dice does); null scores every pixel.</param>
    public ChannelwiseDiceLoss(double epsilon = 1e-7, bool averageChannels = false, int? spatialDimensions = null, int? ignoreIndex = null)
    {
        if (double.IsNaN(epsilon) || double.IsInfinity(epsilon) || epsilon <= 0)
            throw new ArgumentOutOfRangeException(nameof(epsilon), "The epsilon must be finite and positive.");
        if (spatialDimensions is int dims && dims < 1)
            throw new ArgumentOutOfRangeException(nameof(spatialDimensions), "The number of spatial dimensions must be positive.");
        _spatialDimensions = spatialDimensions;
        _epsilon = epsilon;
        _averageChannels = averageChannels;
        _ignoreIndex = ignoreIndex;
    }

    /// <summary>The class label whose pixels a class-label target leaves out, or null.</summary>
    int? AiDotNet.ComputerVision.Segmentation.Common.IIgnoreIndexLoss.IgnoreIndex => _ignoreIndex;

    internal int? IgnoreIndex => _ignoreIndex;

    /// <inheritdoc />
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeSingleChannelDirectCpu(predicted.AsSpan(), actual.AsSpan(), _epsilon);
        }

        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return ComputeTapeLoss(new Tensor<T>(new[] { predicted.Length }, predicted), new Tensor<T>(new[] { actual.Length }, actual))
            .ToArray()[0];
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        bool sameShape = predicted._shape.AsSpan().SequenceEqual(target._shape.AsSpan());
        if (sameShape
            && CanUseDirectCpu()
            && predicted.Length > 0
            && predicted is not SparseTensor<T>
            && target is not SparseTensor<T>
            && predicted.IsContiguous
            && target.IsContiguous
            && !predicted.HasPendingGpuData
            && !target.HasPendingGpuData)
        {
            T val = ComputeMultiChannelDirectCpu(predicted.AsSpan(), target.AsSpan(), predicted._shape);
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        if (!sameShape)
            (predicted, target) = FromClassLabels(predicted, target);

        int rank = predicted.Rank;
        int channelAxis = rank == 1 ? -1 : _spatialDimensions is int dims && rank == dims + 1 ? 0 : 1;
        var axes = Enumerable.Range(0, rank).Where(a => a != channelAxis).ToArray();
        var numerator = Engine.ReduceSum(Engine.TensorMultiply(predicted, target), axes, keepDims: false);
        var denominator = Engine.TensorAdd(
            Engine.ReduceSum(Engine.TensorMultiply(predicted, predicted), axes, keepDims: false),
            Engine.ReduceSum(Engine.TensorMultiply(target, target), axes, keepDims: false));
        var score = Engine.TensorMultiplyScalar(
            Engine.TensorDivide(numerator, Engine.TensorClampMin(denominator, NumOps.FromDouble(_epsilon))), NumOps.FromDouble(2.0));
        var error = Engine.ScalarMinusTensor(NumOps.One, score);
        if (error.Rank == 0)
            return error;
        var total = Engine.ReduceSum(error, Enumerable.Range(0, error.Rank).ToArray(), keepDims: false);
        return _averageChannels ? Engine.TensorMultiplyScalar(total, NumOps.FromDouble(1.0 / error.Length)) : total;
    }

    // A class-label target one-hot encoded over the prediction's channels, and the prediction zeroed at ignored pixels.
    // An unbatched sample [C, ...] and its labels [...] gain the batch axis first; the sums are unchanged by it.
    private (Tensor<T> Predicted, Tensor<T> Target) FromClassLabels(Tensor<T> predicted, Tensor<T> target)
    {
        if (_spatialDimensions is int dims && predicted.Rank == dims + 1)
        {
            predicted = Engine.Reshape(predicted, new[] { 1 }.Concat(predicted.Shape.ToArray()).ToArray());
            target = Engine.Reshape(target, new[] { 1 }.Concat(target.Shape.ToArray()).ToArray());
        }
        if (predicted.Rank < 2)
            throw new ArgumentException("The prediction and the target must have the same shape.", nameof(target));
        // Each label must name a channel or be the ignored label; one-hot encoding would turn any other value into an
        // all-zero target. The check only rejects, it feeds nothing into the sums.
        int channels = predicted.Shape[1];
        if (AiDotNet.ComputerVision.Segmentation.Common.SegmentationTargets.IsClassLabels(target, predicted.Rank - 2, channels))
            AiDotNet.ComputerVision.Segmentation.Common.SegmentationTargets.ValidateClassLabels(target, channels, nameof(target), _ignoreIndex);
        var (oneHot, valid) = AiDotNet.ComputerVision.Segmentation.Common.SegmentationTargets.MaskedOneHot(
            Engine, predicted.Shape.ToArray(), target, _ignoreIndex);
        return (AiDotNet.ComputerVision.Segmentation.Common.SegmentationTargets.MaskPixels(Engine, predicted, valid), oneHot);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static void AccumulateSlice(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> tSpan, int offset, int count, ref double inter, ref double pSq, ref double tSq)
    {
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.Add(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan)), offset);
            ref double tRef = ref Unsafe.Add(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tSpan)), offset);
            int i = 0;
            int width = System.Numerics.Vector<double>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && count >= width)
            {
                var vInter = System.Numerics.Vector<double>.Zero;
                var vPSq = System.Numerics.Vector<double>.Zero;
                var vTSq = System.Numerics.Vector<double>.Zero;
                int limit = count - width;
                for (; i <= limit; i += width)
                {
                    var vP = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref pRef, i)));
                    var vT = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref tRef, i)));
                    vInter += vP * vT;
                    vPSq += vP * vP;
                    vTSq += vT * vT;
                }

                for (int k = 0; k < width; k++)
                {
                    inter += vInter[k];
                    pSq += vPSq[k];
                    tSq += vTSq[k];
                }
            }

            for (; i < count; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                double t = Unsafe.Add(ref tRef, i);
                inter += p * t;
                pSq += p * p;
                tSq += t * t;
            }
        }
        else
        {
            ref float pRef = ref Unsafe.Add(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan)), offset);
            ref float tRef = ref Unsafe.Add(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tSpan)), offset);
            int i = 0;
            int width = System.Numerics.Vector<float>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && count >= width)
            {
                var vInter = System.Numerics.Vector<float>.Zero;
                var vPSq = System.Numerics.Vector<float>.Zero;
                var vTSq = System.Numerics.Vector<float>.Zero;
                int limit = count - width;
                for (; i <= limit; i += width)
                {
                    var vP = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref pRef, i)));
                    var vT = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref tRef, i)));
                    vInter += vP * vT;
                    vPSq += vP * vP;
                    vTSq += vT * vT;
                }

                for (int k = 0; k < width; k++)
                {
                    inter += vInter[k];
                    pSq += vPSq[k];
                    tSq += vTSq[k];
                }
            }

            for (; i < count; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                double t = Unsafe.Add(ref tRef, i);
                inter += p * t;
                pSq += p * p;
                tSq += t * t;
            }
        }
    }

    private static T ComputeSingleChannelDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> tSpan, double epsilon)
    {
        double inter = 0.0, pSq = 0.0, tSq = 0.0;
        AccumulateSlice(pSpan, tSpan, 0, pSpan.Length, ref inter, ref pSq, ref tSq);
        double denom = pSq + tSq;
        if (denom < epsilon) denom = epsilon;
        double val = 1.0 - 2.0 * (inter / denom);
        if (typeof(T) == typeof(double))
        {
            return Unsafe.As<double, T>(ref val);
        }

        float fVal = (float)val;
        return Unsafe.As<float, T>(ref fVal);
    }

    private T ComputeMultiChannelDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> tSpan, int[] shape)
    {
        int rank = shape.Length;
        int channelAxis = rank == 1 ? -1 : _spatialDimensions is int dims && rank == dims + 1 ? 0 : 1;
        if (channelAxis == -1)
        {
            return ComputeSingleChannelDirectCpu(pSpan, tSpan, _epsilon);
        }

        int outerSize = 1;
        for (int a = 0; a < channelAxis; a++) outerSize *= shape[a];
        int channels = shape[channelAxis];
        int innerSize = 1;
        for (int a = channelAxis + 1; a < rank; a++) innerSize *= shape[a];

        Span<double> inter = channels <= 256 ? stackalloc double[channels] : new double[channels];
        Span<double> pSq = channels <= 256 ? stackalloc double[channels] : new double[channels];
        Span<double> tSq = channels <= 256 ? stackalloc double[channels] : new double[channels];
        inter.Clear();
        pSq.Clear();
        tSq.Clear();

        int channelStride = channels * innerSize;
        for (int o = 0; o < outerSize; o++)
        {
            int oBase = o * channelStride;
            for (int c = 0; c < channels; c++)
            {
                AccumulateSlice(pSpan, tSpan, oBase + c * innerSize, innerSize, ref inter[c], ref pSq[c], ref tSq[c]);
            }
        }

        double total = 0.0;
        for (int c = 0; c < channels; c++)
        {
            double denom = pSq[c] + tSq[c];
            if (denom < _epsilon) denom = _epsilon;
            total += 1.0 - 2.0 * (inter[c] / denom);
        }

        if (_averageChannels && channels > 0)
        {
            total /= channels;
        }

        if (typeof(T) == typeof(double))
        {
            return Unsafe.As<double, T>(ref total);
        }

        float fVal = (float)total;
        return Unsafe.As<float, T>(ref fVal);
    }
}

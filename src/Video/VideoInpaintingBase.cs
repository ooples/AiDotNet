using System.Collections.Generic;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Training;
using AiDotNet.Video.Inpainting;

namespace AiDotNet.Video;

/// <summary>
/// Base class for video inpainting models that fill in missing or masked regions in video sequences.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Video inpainting fills in missing, damaged, or unwanted regions in video while maintaining
/// temporal consistency. This base class provides:
///
/// - Binary mask handling for specifying regions to inpaint
/// - Temporal propagation utilities for consistent fills across frames
/// - Completion quality metrics (PSNR, SSIM within masked regions)
///
/// Derived classes implement specific architectures like STTN, FuseFormer, ProPainter, etc.
/// </para>
/// <para>
/// <b>For Beginners:</b> Video inpainting is like a smart "eraser" for video. You can mark
/// areas you want to remove (like a watermark, a person, or damage), and the model fills
/// those areas with realistic content that matches the surrounding video. It uses information
/// from other frames to figure out what should be there, making the result look natural and
/// consistent across the whole video.
/// </para>
/// </remarks>
[TensorLayout(TensorAxis.Frames, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Frames, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
public abstract partial class VideoInpaintingBase<T> : VideoNeuralNetworkBase<T>, IShapeContract
{
    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank == 4
            ?
            [
                new OutputAxisContract(TensorAxis.Frames, AxisRelation.Same(TensorAxis.Frames)),
                new OutputAxisContract(TensorAxis.Channels, AxisRelation.Same(TensorAxis.Channels)),
                new OutputAxisContract(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
                new OutputAxisContract(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
            ]
            : null;

    /// <summary>
    /// Gets whether this model supports temporal propagation for inpainting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Temporal propagation fills regions using information from neighboring frames,
    /// producing more consistent results than frame-by-frame inpainting.
    /// </para>
    /// </remarks>
    public bool SupportsTemporalPropagation { get; protected set; } = true;

    /// <summary>
    /// Gets the maximum supported mask ratio (fraction of frame that can be masked).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Most models work well up to 30-50% mask coverage. Beyond that, quality degrades
    /// as there is insufficient context for reasonable fill-in.
    /// </para>
    /// </remarks>
    public double MaxMaskRatio { get; protected set; } = 0.5;

    /// <summary>
    /// Initializes a new instance of the VideoInpaintingBase class.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="lossFunction">The loss function to use. If null, MSE loss is used.</param>
    /// <param name="maxGradNorm">Maximum gradient norm for gradient clipping.</param>
    protected VideoInpaintingBase(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T>? lossFunction = null,
        double maxGradNorm = 1.0)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm)
    {
    }

    /// <summary>
    /// Inpaints masked regions in a video sequence.
    /// </summary>
    /// <param name="frames">Input video frames [numFrames, channels, height, width].</param>
    /// <param name="masks">Binary masks [numFrames, 1, height, width] where 1 indicates regions to inpaint.</param>
    /// <returns>Inpainted video frames [numFrames, channels, height, width].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pass in your video and a mask showing what to remove.
    /// The mask is a black and white image where white (1) marks the areas to fill in.
    /// The model will replace those areas with realistic content.
    /// </para>
    /// </remarks>
    public abstract Tensor<T> Inpaint(Tensor<T> frames, Tensor<T> masks);

    /// <summary>
    /// Runs a frame-list inpainting graph on a clip tensor: <paramref name="frames"/> <c>[N, C, H, W]</c> and
    /// <paramref name="masks"/> <c>[N, 1, H, W]</c> (or <c>[N, H, W]</c>) are split into per-frame <c>[C, H, W]</c> /
    /// <c>[1, H, W]</c> tensors, inpainted by <paramref name="inpaintList"/>, and stacked back to <c>[N, C, H, W]</c>.
    /// Models whose real graph is the per-frame list path route their tensor overload through this, so both overloads
    /// run the same propagation.
    /// </summary>
    protected Tensor<T> InpaintClipThroughFrameList(Tensor<T> frames, Tensor<T> masks,
        Func<List<Tensor<T>>, List<Tensor<T>>, List<Tensor<T>>> inpaintList)
    {
        if (frames is null) throw new ArgumentNullException(nameof(frames));
        if (masks is null) throw new ArgumentNullException(nameof(masks));
        if (inpaintList is null) throw new ArgumentNullException(nameof(inpaintList));
        if (frames.Rank != 4)
            throw new ArgumentException($"Frames must be [numFrames, channels, height, width]; got rank {frames.Rank}.", nameof(frames));

        int n = frames.Shape[0], c = frames.Shape[1], h = frames.Shape[2], w = frames.Shape[3];
        if (masks.Rank == 3) masks = Engine.Reshape(masks, new[] { masks.Shape[0], 1, masks.Shape[1], masks.Shape[2] });
        if (masks.Rank != 4 || masks.Shape[0] != n || masks.Shape[1] != 1 || masks.Shape[2] != h || masks.Shape[3] != w)
            throw new ArgumentException(
                $"Masks must be [{n}, 1, {h}, {w}]; got [{string.Join(", ", masks.Shape.ToArray())}].", nameof(masks));

        var frameList = new List<Tensor<T>>(n);
        var maskList = new List<Tensor<T>>(n);
        for (int i = 0; i < n; i++)
        {
            frameList.Add(Engine.Reshape(Engine.TensorNarrow(frames, 0, i, 1), new[] { c, h, w }));
            maskList.Add(Engine.Reshape(Engine.TensorNarrow(masks, 0, i, 1), new[] { 1, h, w }));
        }

        var outputs = inpaintList(frameList, maskList);
        var stacked = new Tensor<T>[outputs.Count];
        for (int i = 0; i < outputs.Count; i++)
        {
            var frame = outputs[i];
            stacked[i] = frame.Rank == 4 ? frame : Engine.Reshape(frame, new[] { 1, frame.Shape[0], frame.Shape[1], frame.Shape[2] });
        }

        return Engine.TensorConcatenate(stacked, axis: 0);
    }

    /// <summary>
    /// Propagates known pixel values from neighboring frames to fill masked regions.
    /// </summary>
    /// <param name="frames">Input frames with masked regions.</param>
    /// <param name="masks">Binary masks indicating regions to fill.</param>
    /// <param name="flows">Optical flow fields between consecutive frames.</param>
    /// <returns>Frames with propagated content in previously masked regions.</returns>
    protected virtual Tensor<T> PropagateTemporally(
        Tensor<T> frames,
        Tensor<T> masks,
        List<Tensor<T>> flows)
    {
        int numFrames = frames.Shape[0];
        int channels = frames.Shape[1];
        int height = frames.Shape[2];
        int width = frames.Shape[3];

        int pixels = height * width;
        var maskFrames = MaskPlanes(masks, numFrames, height, width);
        var current = new List<Tensor<T>>(numFrames);
        for (int f = 0; f < numFrames; f++)
        {
            current.Add(Engine.TensorNarrow(frames, 0, f, 1));
        }

        // Forward propagation: fill masked regions using previous frames (already filled ones included)
        for (int f = 1; f < numFrames; f++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            if (f - 1 < flows.Count)
            {
                var prevFrame = Engine.Reshape(current[f - 1], [channels, height, width]);
                var warped = Engine.Reshape(WarpFeature(prevFrame, flows[f - 1]), [1, channels, height, width]);
                var masked = Engine.TensorBroadcastTo(
                    Engine.TensorGreaterThan(Engine.TensorNarrow(maskFrames, 0, f, 1), NumOps.FromDouble(0.5)),
                    [1, channels, height, width]);
                current[f] = Engine.TensorWhere(masked, warped, current[f]);
            }
        }

        return Engine.TensorConcatenate(current.ToArray(), 0);
    }

    /// <summary>
    /// The per-frame masks as <c>[numFrames, 1, height, width]</c>: the first <c>numFrames x height x width</c>
    /// values of <paramref name="masks"/>, one plane per frame.
    /// </summary>
    private Tensor<T> MaskPlanes(Tensor<T> masks, int numFrames, int height, int width)
    {
        int size = numFrames * height * width;
        return Engine.Reshape(
            Engine.TensorNarrow(Engine.Reshape(masks, [masks.Length]), 0, 0, size), [numFrames, 1, height, width]);
    }

    /// <summary>
    /// Computes PSNR only within masked regions for inpainting quality assessment.
    /// </summary>
    /// <param name="inpainted">Inpainted result.</param>
    /// <param name="groundTruth">Ground truth.</param>
    /// <param name="masks">Binary masks indicating inpainted regions.</param>
    /// <returns>PSNR value in decibels for masked regions only.</returns>
    public double ComputeMaskedPSNR(Tensor<T> inpainted, Tensor<T> groundTruth, Tensor<T> masks)
    {
        int numFrames = inpainted.Shape[0];
        int channels = inpainted.Shape[1];
        int height = inpainted.Shape[2];
        int width = inpainted.Shape[3];

        // Every channel of a pixel whose mask exceeds 0.5 counts
        var masked = Engine.TensorBroadcastTo(
            Engine.TensorGreaterThan(MaskPlanes(masks, numFrames, height, width), NumOps.FromDouble(0.5)),
            [numFrames, channels, height, width]);
        int maskedPixelCount = Engine.TensorCountNonzero(masked);
        if (maskedPixelCount == 0) return double.PositiveInfinity;

        // In double, as the per-element loop was: a float difference such as 3e38 - (-3e38) overflows T
        int size = numFrames * channels * height * width;
        Tensor<double> Leading(Tensor<T> source) => TensorCopyHelper.CastLogical<T, double>(Engine.Reshape(
            Engine.TensorNarrow(Engine.Reshape(source, [source.Length]), 0, 0, size), masked._shape));
        var diff = Engine.TensorSubtract(Leading(inpainted), Leading(groundTruth));
        var maskedDiff = Engine.TensorWhere(
            TensorCopyHelper.CastLogical<T, double>(masked), diff, Engine.TensorZerosLike(diff));

        // Sum of squares scaled by the largest error so it cannot overflow
        double scale = Engine.TensorMaxValue(Engine.TensorAbs(maskedDiff));
        double mse = double.IsNaN(scale) || double.IsInfinity(scale) ? scale : 0;
        if (scale > 0 && !double.IsInfinity(scale))
        {
            var scaled = Engine.TensorMultiplyScalar(maskedDiff, 1.0 / scale);
            mse = Engine.TensorSum(Engine.TensorMultiply(scaled, scaled)) * scale * scale / maskedPixelCount;
        }

        if (mse < 1e-10) return 100.0;

        return 10.0 * Math.Log10(1.0 / mse);
    }

    /// <summary>The frames <c>[N, C, H, W]</c> with their hole masks <c>[N, 1, H, W]</c> as one more channel.</summary>
    /// <param name="frames">The frames.</param>
    /// <param name="masks">The masks, 1 in the hole.</param>
    /// <param name="blankHoles">Whether the frames are zero in the hole, as the releases that show the network no hidden pixel do.</param>
    /// <remarks>
    /// The encoder takes its input depth from the first call, so a mask with more channels would shape the weights for an
    /// input that no later call has.
    /// </remarks>
    private protected Tensor<T> ConcatFramesAndMasks(Tensor<T> frames, Tensor<T> masks, bool blankHoles = false)
    {
        if (frames.Rank != 4)
            throw new ArgumentException($"Frames must be rank 4 [N, C, H, W], got rank {frames.Rank}.", nameof(frames));
        if (masks.Rank != 4)
            throw new ArgumentException($"Masks must be rank 4 [N, 1, H, W], got rank {masks.Rank}.", nameof(masks));
        if (masks.Shape[1] != 1)
            throw new ArgumentException($"Masks must have exactly 1 channel, got {masks.Shape[1]}.", nameof(masks));
        if (masks.Shape[0] != frames.Shape[0] || masks.Shape[2] != frames.Shape[2] || masks.Shape[3] != frames.Shape[3])
            throw new ArgumentException(
                $"Masks must match the frames in count, height and width. Frames: [{string.Join(",", frames.Shape.ToArray())}], "
                + $"Masks: [{string.Join(",", masks.Shape.ToArray())}].", nameof(masks));
        // Through the engine: a host copy is a constant to compiled training, which then repeats the first clip and mask.
        return Engine.TensorConcatenate(new[] { blankHoles ? BlankHoles(frames, masks) : frames, masks }, 1);
    }

    // Resolve the same seed as the network's layers, including options and builder seeds.
    // Keep the stream across steps so reproducible training still draws a new mask each time.
    private Random? _trainingMaskRng;

    private Random TrainingMaskRng =>
        _trainingMaskRng ??= UsedSeed is int seed
            ? RandomHelper.CreateSeededRandom(seed)
            : RandomHelper.CreateSecureRandom();

    /// <summary>
    /// Builds a fresh, RANDOM single-channel hole mask <c>[n, 1, h, w]</c> for one training step — a
    /// randomly sized and positioned rectangular hole (1 = hole, 0 = keep) re-drawn on every call. This
    /// is the PyTorch video-inpainting training recipe (STTN / FuseFormer / E2FGVI / ProPainter train
    /// on random per-sample synthetic masks): because the mask varies every step the model cannot treat
    /// it as a constant shortcut and zero out its frame-channel weights, so training keeps using the
    /// frame content (the encoder's mask-channel weights are exercised with real gradient, and the model
    /// stays input-sensitive). Reproducible under a seeded model (see <see cref="TrainingMaskRng"/>).
    /// Inference uses the deterministic <see cref="CreateDefaultInpaintingMask"/> instead.
    /// </summary>
    /// <param name="n">Batch / frame count.</param>
    /// <param name="h">Frame height.</param>
    /// <param name="w">Frame width.</param>
    protected Tensor<T> CreateTrainingMask(int n, int h, int w)
        => Training.CompiledStepRandom<T>.Draw([n, 1, h, w], FillTrainingMask);

    // A compiled plan calls this again before every replay, on the tensor that still holds the previous step's holes.
    private void FillTrainingMask(Tensor<T> mask)
    {
        int n = mask.Shape[0], h = mask.Shape[2], w = mask.Shape[3];
        double ratio = MaxMaskRatio;
        if (ratio < 0.0) ratio = 0.0;
        if (ratio > 1.0) ratio = 1.0;
        double maxSide = Math.Sqrt(ratio);
        var rng = TrainingMaskRng;
        var span = mask.AsWritableSpan();
        span.Clear();
        var one = NumOps.One;
        int plane = h * w;
        for (int b = 0; b < n; b++)
        {
            // Random box: 50-100% of the max side, at a random position — varies every training step.
            double side = maxSide * (0.5 + 0.5 * rng.NextDouble());
            int holeH = Math.Max(1, (int)(h * side));
            int holeW = Math.Max(1, (int)(w * side));
            if (holeH > h) holeH = h;
            if (holeW > w) holeW = w;
            int top = h > holeH ? rng.Next(h - holeH + 1) : 0;
            int left = w > holeW ? rng.Next(w - holeW + 1) : 0;
            int baseOffset = b * plane;
            for (int y = top; y < top + holeH; y++)
            {
                int rowOffset = baseOffset + y * w;
                for (int x = left; x < left + holeW; x++)
                    span[rowOffset + x] = one;
            }
        }
    }

    /// <summary>
    /// Builds the deterministic single-channel hole mask <c>[n, 1, h, w]</c> used by the generic
    /// inference path (<see cref="PredictCore"/>) when no explicit mask is supplied: a centred
    /// rectangular hole covering roughly <see cref="MaxMaskRatio"/> of the frame area (1 = hole to fill,
    /// 0 = keep). It is deterministic (no per-call RNG) so inference is reproducible for the
    /// Clone/determinism invariants. Training uses the RANDOM <see cref="CreateTrainingMask"/> instead;
    /// callers that have a real mask supply it directly through <see cref="Inpaint(Tensor{T}, Tensor{T})"/>.
    /// </summary>
    /// <param name="n">Batch / frame count.</param>
    /// <param name="h">Frame height.</param>
    /// <param name="w">Frame width.</param>
    protected Tensor<T> CreateDefaultInpaintingMask(int n, int h, int w)
    {
        var mask = new Tensor<T>([n, 1, h, w]);
        // side = sqrt(ratio) so a centred square hole covers ~MaxMaskRatio of the area. Clamp the
        // ratio to [0, 1] by hand (no Math.Clamp — net471) and guarantee at least a 1px hole.
        double ratio = MaxMaskRatio;
        if (ratio < 0.0) ratio = 0.0;
        if (ratio > 1.0) ratio = 1.0;
        double side = Math.Sqrt(ratio);
        int holeH = Math.Max(1, (int)(h * side));
        int holeW = Math.Max(1, (int)(w * side));
        int top = (h - holeH) / 2;
        int left = (w - holeW) / 2;
        var span = mask.Data.Span;
        var one = NumOps.One;
        int plane = h * w;
        for (int b = 0; b < n; b++)
        {
            int baseOffset = b * plane;
            for (int y = top; y < top + holeH; y++)
            {
                int rowOffset = baseOffset + y * w;
                for (int x = left; x < left + holeW; x++)
                    span[rowOffset + x] = one;
            }
        }
        return mask;
    }

    // Frame-normalization scale last chosen by NormalizeInpaintFrames, so DenormalizeInpaintFrames
    // inverts the SAME mapping within a single forward. Defaults to 255 for a denormalize with no prior
    // normalize. Only ever set/read on the sequential normalize -> forward -> denormalize path.
    private double _frameNormalizationScale = 255.0;

    /// <summary>
    /// Scale-adaptive frame normalization for these mask-conditioned models. Divides [0, 255] pixel
    /// frames by 255, but passes frames that are already in [0, 1] through unchanged — so the frame
    /// signal stays on the same scale as the concatenated single-channel 0/1 mask. Dividing an already
    /// normalized frame by 255 drives it to ~0.004, which the 0/1 mask channel (~1.0) then numerically
    /// swamps through the network, collapsing the model to input-independent output. Records the applied
    /// scale so <see cref="DenormalizeInpaintFrames"/> applies the exact inverse.
    /// </summary>
    protected Tensor<T> NormalizeInpaintFrames(Tensor<T> frames)
    {
        _frameNormalizationScale = InferFrameScale(frames);
        return ToNetworkScale(frames);
    }

    /// <summary>
    /// Chooses one scale for a whole list of frames, so a dark frame of a [0, 255] clip is not taken for a [0, 1] one.
    /// </summary>
    private protected void ChooseFrameScale(IReadOnlyList<Tensor<T>> frames)
        => _frameNormalizationScale = frames.Any(frame => InferFrameScale(frame) != 1.0) ? 255.0 : 1.0;

    /// <summary>
    /// <see cref="NormalizeInpaintFrames"/> for frames <c>[N, C, H, W]</c> with holes: only the visible pixels choose the
    /// scale, so what a hole hides cannot change what the network sees around it.
    /// </summary>
    private protected Tensor<T> NormalizeVisibleFrames(Tensor<T> frames, Tensor<T> masks)
    {
        // Masks of another shape are refused where they are joined to the frames.
        bool fits = frames.Rank == 4 && masks.Rank == 4 && masks.Shape[0] == frames.Shape[0] && masks.Shape[1] == 1
            && masks.Shape[2] == frames.Shape[2] && masks.Shape[3] == frames.Shape[3];
        ChooseFrameScale([fits ? BlankHoles(frames, masks) : frames]);
        return ToNetworkScale(frames);
    }

    /// <summary>
    /// Whether the network reads and writes frames in [-1, 1], with a zero (mid-gray) hole, instead of [0, 1].
    /// </summary>
    private protected virtual bool UsesSignedFrames => false;

    /// <summary>Whether the loss compares output and target on the network's scale instead of in pixels.</summary>
    private protected virtual bool TrainsOnNetworkScale => false;

    /// <summary>
    /// Chooses one pixel scale for the whole pair, so a dark target of [0, 255] frames is not taken for a [0, 1] one, nor
    /// dark frames with a bright target. The input is returned in [0, 1], which the forward pass leaves as it is.
    /// </summary>
    private protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingFrames(Tensor<T> input, Tensor<T> target)
    {
        // The flattened frames no longer show where a clip ends. Every step that trains on a pair comes through here.
        _trainingClips = input.Rank == 5 ? (input.Shape[0], input.Shape[1]) : (1, 0);
        input = AsFrameBatch(input);
        target = AsFrameBatch(target);
        if (!TrainsOnNetworkScale) return base.PrepareTrainingFrames(input, target);
        ChooseFrameScale([input, target]);
        return (ToUnitScale(input), PrepareTrainingTarget(target));
    }

    /// <summary>
    /// Puts frames on the network's scale, by the pixel scale chosen last; <see cref="DenormalizeInpaintFrames"/> is
    /// the inverse. Blank a hole after this call: zero is black before it and mid-gray after it.
    /// </summary>
    private protected Tensor<T> ToNetworkScale(Tensor<T> frames)
    {
        var unit = ToUnitScale(frames);
        return UsesSignedFrames
            ? Engine.TensorAddScalar(Engine.TensorMultiplyScalar(unit, NumOps.FromDouble(2.0)), NumOps.FromDouble(-1.0))
            : unit;
    }

    /// <summary>Frames <c>[N, C, H, W]</c> with zeros where the mask <c>[N, 1, H, W]</c> is 1.</summary>
    private protected Tensor<T> BlankHoles(Tensor<T> frames, Tensor<T> masks)
    {
        var holes = Engine.TensorBroadcastTo(masks, frames.Shape.ToArray());
        return Engine.TensorMultiply(frames, Engine.TensorSubtract(Engine.TensorOnesLike(holes), holes)).Contiguous();
    }

    /// <summary>
    /// Cuts the network's output to the size of its frames. The halvings of the encoder round up, so the decoder returns
    /// more rows or columns than a frame whose side they do not divide; the extra ones lie past its bottom and right edge.
    /// </summary>
    private protected Tensor<T> CropToFrames(Tensor<T> output, Tensor<T> frames)
    {
        if (output.Rank != 4 || frames.Rank != 4) return output;
        for (int axis = 2; axis < 4; axis++)
            if (output.Shape[axis] > frames.Shape[axis])
                output = Engine.TensorNarrow(output, axis, 0, frames.Shape[axis]);
        return output;
    }

    /// <summary>Puts frames in [0, 1], by the pixel scale chosen last.</summary>
    private protected Tensor<T> ToUnitScale(Tensor<T> frames)
        => _frameNormalizationScale == 1.0
            ? frames
            : Engine.TensorDivideScalar(frames, NumOps.FromDouble(_frameNormalizationScale));

    /// <summary>
    /// Inverse of <see cref="NormalizeInpaintFrames"/>: rescales the model output by the scale the
    /// matching normalize used and clamps to that scale's valid pixel range ([0, 1] or [0, 255]).
    /// </summary>
    protected Tensor<T> DenormalizeInpaintFrames(Tensor<T> frames)
    {
        double scale = _frameNormalizationScale;
        if (UsesSignedFrames)
            frames = Engine.TensorMultiplyScalar(Engine.TensorAddScalar(frames, NumOps.One), NumOps.FromDouble(0.5));
        var restored = scale == 1.0
            ? frames
            : Engine.TensorMultiplyScalar(frames, NumOps.FromDouble(scale));

        // The pixel-range clamp is an INFERENCE-only step. Engine.TensorClamp is a hard clamp with ZERO
        // gradient outside [0, scale], so applying it on the training forward path (PostprocessOutput is
        // called inside ForwardForTraining in AVID/FlowLens/FuseFormer/STTN) would stop the loss from
        // correcting any pixel the model pushed past the valid range — the reconstruction gradient for
        // over/undershoot pixels vanishes. During training, return the raw continuous denormalized frames
        // so those gradients flow; only clamp for inference output that must be valid pixels.
        if (IsTrainingMode)
            return restored;

        return Engine.TensorClamp(restored, NumOps.Zero, NumOps.FromDouble(scale));
    }

    // Picks the normalization scale from the data: a max value clearly above [0, 1] means the frames are
    // in [0, 255] pixel space (scale 255); otherwise they are already normalized (scale 1, no-op). Only
    // selects a scalar — the actual divide/multiply stays a differentiable Engine op. Uses the vectorized
    // tensor max rather than a per-element scan so it stays negligible on the per-forward training path.
    private double InferFrameScale(Tensor<T> frames)
    {
        if (frames.Length == 0) return 1.0;
        return NumOps.ToDouble(frames.Max().maxVal) > 1.5 ? 255.0 : 1.0;
    }

    private bool _shapesProbed;

    /// <summary>
    /// Resolves lazy layer shapes for these mask-conditioned models. Their inference path
    /// (<see cref="PredictCore"/> -> <see cref="Inpaint(Tensor{T}, Tensor{T})"/>) concatenates a
    /// 1-channel mask before the encoder, so the lazy first conv must resolve to <c>InputDepth + 1</c> —
    /// not the <c>InputDepth</c> the base linear shape-walk infers from the architecture input shape.
    /// Probe the real inference forward once on a tiny dummy frame so callers that run before any real
    /// forward (GetParameters, serialization, Clone) resolve the encoder to the same depth training and
    /// inference feed it. The probe dispatches through the virtual <see cref="PredictCore"/>, so a model
    /// with its own PredictCore override is probed through its own path.
    /// </summary>
    protected override void ResolveLazyLayerShapes()
    {
        if (_shapesProbed || Layers.Count == 0) return;
        _shapesProbed = true;
        int c = Architecture.InputDepth > 0 ? Architecture.InputDepth : 3;

        // Best-effort, because this runs underneath ParameterCount, which is a READ. A model whose
        // PredictCore cannot accept this particular probe is a model whose layers stay lazy -- that
        // is a smaller and more honest outcome than making every count, every serialization and
        // every clone throw. E2FGVI is the case in point: its encoder wants RGB plus a one-channel
        // hole mask, and it only synthesizes that mask when the input arrives with exactly
        // _channels channels, so a probe at any other depth reached BlendKnownPixels with too few
        // channels and threw "Index 3 is out of range" out of a plain ParameterCount read.
        try
        {
            _ = PredictCore(new Tensor<T>([1, c, 32, 32]));

            // 32x32 is the probe's size, not the caller's. Without this the upsampling layers keep declaring it, and
            // the first training step at any other frame size is refused.
            foreach (var layer in Layers)
                if (layer is LayerBase<T> resolved) resolved.RelaxPropagatedSpatialAxes();
        }
        catch (Exception)
        {
            // Layers stay lazy; callers that need them resolved will drive a real forward.
        }
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // Use the same default hole mask the training forward sees (CreateDefaultInpaintingMask) so
        // inference measures the model in the value space it was trained in. Callers with a real mask
        // use Inpaint directly. Flatten batched 5D clips [B, T, C, H, W] to 4D [B*T, C, H, W] and
        // restore the 5D batch axis on return so AiModelBuilder batched prediction works uniformly.
        bool batched = input.Rank == 5;
        if (batched && AttendsAcrossFrames && input.Shape[0] > 1)
        {
            var clip = input.Shape.ToArray();
            clip[0] = 1;
            return Engine.TensorConcatenate(Enumerable.Range(0, input.Shape[0])
                .Select(i => PredictCore(Engine.Reshape(Engine.TensorNarrow(input, 0, i, 1).Contiguous(), clip))).ToArray(), 0);
        }

        var frames = batched
            ? Engine.Reshape(input, new[] { input.Shape[0] * input.Shape[1], input.Shape[2], input.Shape[3], input.Shape[4] })
            : input;
        var mask = CreateDefaultInpaintingMask(frames.Shape[0], frames.Shape[2], frames.Shape[3]);
        var output = Inpaint(frames, mask);
        return batched
            ? Engine.Reshape(output, new[] { input.Shape[0], input.Shape[1], output.Shape[1], output.Shape[2], output.Shape[3] })
            : output;
    }

    #region Released training step

    // Generator first: ResolveTrainingOptimizer takes the first of a network's optimizers as the one that trains it.
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _releaseOptimizer;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _discriminatorOptimizer;
    private InpaintingAdversary<T>? _adversary;

    /// <summary>
    /// The release's GAN step for a model that trains with one, or null to train the prediction against the target.
    /// </summary>
    private protected virtual InpaintingAdversary<T>? CreateAdversary() => null;

    /// <summary>The discriminator and losses of <see cref="CreateAdversary"/>.</summary>
    internal InpaintingAdversary<T>? Adversary => _adversary ??= CreateTrainingNetwork("Discriminator", CreateAdversary);

    /// <summary>The network on frames [N, C, H, W] in pixels or 0 to 1 with the holes of a mask [N, 1, H, W], on its own scale.</summary>
    private protected virtual Tensor<T> ReconstructMasked(Tensor<T> frames, Tensor<T> mask)
        => throw new NotSupportedException($"{GetType().Name} trains with a discriminator but does not say how it reconstructs.");

    /// <summary>A further loss term from frames in 0 to 1, complete frames on the network's scale and mask, or null for none.</summary>
    private protected virtual Func<Tensor<T>, Tensor<T>, Tensor<T>, Tensor<T>>? ExtraTrainingLoss() => null;

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // The discriminator only exists for training, so it is not among the parameters.
        DeclareTrainingNetwork(state, "VideoInpainting.Discriminator", () => _adversary?.State,
            saved =>
            {
                if (Adversary is { } adversary) adversary.State = saved;
            },
            () =>
            {
                _adversary = null;
                _discriminatorOptimizer = null;
                // The masks start over too, from the seed of the file.
                _trainingMaskRng = null;
            });
    }

    /// <inheritdoc/>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
        => TrainingOptimizer is null && Adversary is { } adversary
            ? _releaseOptimizer ??= adversary.ReleaseAdam(this)
            : base.GetOrCreateBaseOptimizer();

    /// <inheritdoc/>
    protected override IReadOnlyList<TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (Adversary is not { } adversary) return null;
        // The step gets the caller's pair, before PrepareTrainingPair.
        var (frames, complete) = PrepareReleasePair(input, target);
        var mask = CreateTrainingMask(frames.Shape[0], frames.Shape[2], frames.Shape[3]);
        // The generator's first: a network adopts the first optimizer built for it as its own.
        var generatorOptimizer = TrainingOptimizer ?? GetOrCreateBaseOptimizer();
        _discriminatorOptimizer ??= adversary.ReleaseAdam(this);
        return adversary.Objectives(frames, complete, mask, ReconstructMasked,
            () => TapeTrainingStep<T>.CollectParameters(Layers), generatorOptimizer, _discriminatorOptimizer,
            ExtraTrainingLoss(), loss => LastLoss = loss);
    }

    /// <summary>
    /// Whether the network mixes the frames it is given. The clips of a batch <c>[B, T, C, H, W]</c> then run one by one, so
    /// that none sees the frames of another.
    /// </summary>
    private protected virtual bool AttendsAcrossFrames => false;

    // The clips in the batch being trained on and the frames of each. One clip needs no frame count. It holds only for
    // the step that set it: a later direct forward pass must not be split at that batch's clip boundaries.
    private (int Count, int Frames) _trainingClips = (1, 0);

    private protected override void OnTrainingStepStateCleared()
    {
        _trainingClips = (1, 0);
        base.OnTrainingStepStateCleared();
    }

    /// <summary>Runs <paramref name="reconstruct"/> on the frames and masks of each clip of the training batch.</summary>
    private protected Tensor<T> PerTrainingClip(Tensor<T> frames, Tensor<T> mask, Func<Tensor<T>, Tensor<T>, Tensor<T>> reconstruct)
    {
        var (count, length) = _trainingClips;
        if (count == 1 || count * length != frames.Shape[0]) return reconstruct(frames, mask);
        return Engine.TensorConcatenate(Enumerable.Range(0, count).Select(i => reconstruct(
            Engine.TensorNarrow(frames, 0, i * length, length).Contiguous(),
            Engine.TensorNarrow(mask, 0, i * length, length).Contiguous())).ToArray(), 0);
    }

    private (Tensor<T> Frames, Tensor<T> Complete) PrepareReleasePair(Tensor<T> input, Tensor<T> target)
    {
        var (frames, complete) = PrepareTrainingFrames(input, target);
        return (frames, complete ?? throw new InvalidOperationException($"{GetType().Name} trains without complete frames."));
    }

    private Tensor<T> AsFrameBatch(Tensor<T> frames)
        => frames.Rank == 3
            ? Engine.Reshape(frames, new[] { 1, frames.Shape[0], frames.Shape[1], frames.Shape[2] })
            : FlattenClipBatchIfRank5(frames);

    /// <summary>
    /// The reconstruction terms of the release's loss under the fixed centre hole, so that two calls can be compared.
    /// </summary>
    private protected T EvaluateReconstruction(Tensor<T> input, Tensor<T> target)
    {
        using var noGrad = new NoGradScope<T>();
        if (Adversary is null) return LossFunction.ComputeTapeLoss(Predict(input), target)[0];
        var (frames, complete) = PrepareReleasePair(input, target);
        var mask = CreateDefaultInpaintingMask(frames.Shape[0], frames.Shape[2], frames.Shape[3]);
        return InpaintingAdversary<T>.ReconstructionLoss(
            ReconstructMasked(frames, mask), complete, mask)[0];
    }

    #endregion
}

using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// The weights of a DINO-style mask set-prediction loss: the matching costs and the loss terms (class focal loss, mask
/// loss, Dice, box L1 and GIoU), each normalized by the number of ground-truth segments in the batch.
/// </summary>
/// <param name="ClassWeight">Weight of the sigmoid focal class loss.</param>
/// <param name="MaskWeight">Weight of the per-pixel mask loss (BCE, or sigmoid focal when <paramref name="FocalMaskLoss"/>).</param>
/// <param name="DiceWeight">Weight of the Dice loss.</param>
/// <param name="BoxWeight">Weight of the box L1 loss.</param>
/// <param name="GIoUWeight">Weight of the box GIoU loss.</param>
/// <param name="FocalMaskLoss">Whether the mask loss is a per-pixel sigmoid focal loss rather than BCE.</param>
/// <param name="CostClass">Matching weight of the focal class cost.</param>
/// <param name="CostMask">Matching weight of the mask BCE cost.</param>
/// <param name="CostDice">Matching weight of the Dice cost.</param>
/// <param name="CostBox">Matching weight of the box L1 cost.</param>
/// <param name="CostGIoU">Matching weight of the negative-GIoU cost.</param>
/// <param name="Points">The point sampling of the mask terms (uniform shared points for the matching cost, importance-
/// sampled points for the loss), or null for every pixel at the mask-logit resolution.</param>
/// <param name="SimOta">UNINEXT's <c>MODEL.OTA</c>: the decoder layers are matched by SimOTA's dynamic-k assignment
/// (<see cref="SimOtaMatcher"/>) instead of the Hungarian matcher (the class-agnostic encoder output keeps the
/// Hungarian matcher), and every term is normalized by the prediction's number of matched pairs.</param>
/// <param name="IouWeight">Weight of the IoU branch's loss (BCE of each matched query's IoU logit against its detached box
/// IoU, averaged over the matched pairs); UNINEXT's <c>loss_boxiou</c> is outside the weight dict, so 1.</param>
internal sealed record MaskDinoLossWeights(
    double ClassWeight, double MaskWeight, double DiceWeight, double BoxWeight, double GIoUWeight, bool FocalMaskLoss,
    double CostClass, double CostMask, double CostDice, double CostBox, double CostGIoU, MaskPointSamplingSettings? Points = null,
    bool SimOta = false, double IouWeight = 0)
{
    /// <summary>
    /// Mask DINO's (IDEA-Research/MaskDINO <c>maskdino/config.py</c>: CLASS_WEIGHT 4.0, MASK_WEIGHT 5.0, DICE_WEIGHT 5.0,
    /// BOX_WEIGHT 5.0, GIOU_WEIGHT 2.0; the matcher uses the same weights for class, mask, Dice, box and GIoU costs).
    /// The mask terms read 12544 points (TRAIN_NUM_POINTS, OVERSAMPLE_RATIO 3.0, IMPORTANCE_SAMPLE_RATIO 0.75). MQ-Former
    /// keeps Mask DINO's criterion.
    /// </summary>
    internal static MaskDinoLossWeights MaskDino { get; } = new(4.0, 5.0, 5.0, 5.0, 2.0, false, 4.0, 5.0, 5.0, 5.0, 2.0,
        MaskPointSamplingSettings.Mask2Former);

    /// <summary>
    /// UNINEXT's (MasterBin-IIAU/UNINEXT <c>projects/UNINEXT/uninext/config.py</c>: CLASS_WEIGHT 2.0, MASK_WEIGHT 2.0
    /// with a sigmoid focal mask loss, DICE_WEIGHT 5.0, L1_WEIGHT 5.0, GIOU_WEIGHT 2.0; the Hungarian costs class 2, box 5,
    /// GIoU 2 and no mask cost for the encoder output) with image_joint_r50.yaml's <c>OTA</c> matching of the decoder
    /// layers and <c>USE_IOU_BRANCH</c>'s IoU loss.
    /// </summary>
    internal static MaskDinoLossWeights Uninext { get; } = new(2.0, 2.0, 5.0, 5.0, 2.0, true, 2.0, 0.0, 0.0, 5.0, 2.0,
        SimOta: true, IouWeight: 1.0);
}

/// <summary>
/// The Hungarian set-prediction loss of Mask DINO (Li et al., CVPR 2023, <c>maskdino/modeling/criterion.py</c> and
/// <c>matcher.py</c>) on semantic targets: each class present in an image is one segment whose box is its mask's bounding
/// box. Every prediction (the two-stage encoder output, the initial queries and each decoder layer) is matched to the
/// segments by the focal class, mask BCE, Dice, box L1 and negative-GIoU costs, and the matched pairs are supervised with
/// the sigmoid focal class loss (alpha 0.25, gamma 2, summed over queries and classes), the mask BCE and Dice and the
/// box L1 and GIoU losses, all divided by the number of segments. With denoising (<c>DN: "seg"</c>), every decoder-stage
/// prediction's denoising part is supervised by the same losses against the segments its copies were built from, without
/// matching, divided by the number of segments times the number of groups.
/// </summary>
/// <remarks>
/// <para>
/// The mask terms follow <c>HungarianMatcher</c> and <c>loss_masks</c>: the matching cost reads every mask at one set of
/// uniform points per image, and the loss reads each matched pair at PointRend's importance-sampled points (the most
/// uncertain of the oversampled candidates of the detached prediction, plus uniform ones), both by bilinear
/// <c>point_sample</c> of the prediction (at the mask-feature resolution) and of the ground truth (at the target's
/// resolution). The points are drawn from the given generator in the reference's order per prediction: the matcher's per
/// image, then the loss's candidates and uniform points over the batch's matched pairs. With no point sampling
/// (<see cref="MaskDinoLossWeights.Points"/> null, UNINEXT's dense mask loss) every pixel at the mask-logit resolution is
/// used.
/// </para>
/// </remarks>
internal static class MaskDinoSetLoss
{
    private const double FocalAlpha = 0.25;

    /// <summary>UNINEXT's <c>BOX_NOISE_SCALE</c>.</summary>
    private const double UninextBoxNoiseScale = 1.0;

    /// <summary>
    /// The training loss of <paramref name="network"/> on <paramref name="image"/>: the denoising groups (when the
    /// network has a denoising budget) and the sampled mask points are drawn from
    /// <see cref="MaskDinoNetwork{T}.TrainingRandom"/>, and the decoder runs with the encoder output and the denoising
    /// queries. UNINEXT's network retrieves by <paramref name="prompts"/> <c>[B, L, Dl]</c> (one per class, or the tokens of
    /// the class-name caption laid out by <paramref name="layout"/>), fused with the image first. With
    /// <paramref name="training"/>, the encoder and decoder layers apply the configuration's dropout, each dropout layer
    /// drawing its masks from its own construction seed; it is off again when the loss returns.
    /// </summary>
    internal static Tensor<T> Loss<T>(MaskDinoNetwork<T> network, Tensor<T> image, Tensor<T> target, int classes, int? ignoreIndex,
        MaskDinoLossWeights weights, Tensor<T>? prompts = null, PromptTokens<T>? layout = null, bool training = false)
        => Shares(network, new[] { (image, target) }, classes, ignoreIndex, weights, _ => prompts, _ => layout, () => training)(0);

    /// <summary>
    /// The training loss of <paramref name="network"/> on a batch split into <paramref name="parts"/> (each
    /// <c>[b, C, H, W]</c> images with their targets), as each part's share: its images' terms, normalized over the whole
    /// batch (the segments of every part; with SimOTA, each prediction's matched pairs over every part), with the
    /// denoising slots sized by the whole batch's largest image. The shares sum to the loss of the whole batch in one
    /// part, so accumulating their gradients gives that loss's gradient.
    /// </summary>
    /// <remarks>
    /// Each image draws its denoising noise and sampled points from a generator of its own, seeded from
    /// <see cref="MaskDinoNetwork{T}.TrainingRandom"/> once per image when this is called; its draws are then the same
    /// however the batch is split. With SimOTA the matched pairs of every part are counted by a no-gradient pass over the
    /// parts before the first share, inside <paramref name="isolate"/> (which puts back the random state that pass
    /// advances). <paramref name="prompts"/> and <paramref name="layout"/> give a part's prompts by its image count.
    /// </remarks>
    internal static Func<int, Tensor<T>> Shares<T>(MaskDinoNetwork<T> network, IReadOnlyList<(Tensor<T> Image, Tensor<T> Target)> parts,
        int classes, int? ignoreIndex, MaskDinoLossWeights weights, Func<int, Tensor<T>?> prompts, Func<int, PromptTokens<T>?> layout,
        Func<bool> training, Func<IDisposable>? isolate = null)
    {
        if (parts is null || parts.Count == 0) throw new ArgumentException("The batch has no part.", nameof(parts));
        var random = network.TrainingRandom;
        var offsets = new int[parts.Count + 1];
        for (int k = 0; k < parts.Count; k++) offsets[k + 1] = offsets[k] + parts[k].Image.Shape[0];
        long segments = 0, largest = 0;
        foreach (var (image, target) in parts)
            foreach (int count in SegmentCounts(target, classes, image.Shape[0], ignoreIndex))
            {
                segments += count;
                largest = Math.Max(largest, count);
            }

        // The segments of every part on every process (detectron2's all-reduced num_masks), the largest image of all of
        // them, and this process's first image among them; in one process this process's own.
        var reduced = DistributedTraining.ObjectiveNormalizerScope<T>.Reduce(new[] { segments }, new[] { largest }, offsets[parts.Count]);
        // One seed per image of the whole step, drawn on every process, so an image draws the same values however the
        // batch is split over parts and processes, and every process's generator moves on alike.
        var seeds = Seeds(random, reduced);
        var whole = new Normalizers(reduced.Divisor(0), checked((int)reduced.Max(0)), reduced.Processes);
        bool pairs = CountsPairs(weights);
        bool countPairs = parts.Count > 1 && pairs;
        // A single part across processes counts its pairs from the training pass itself and sums them before scaling.
        whole.DefersPairs = !countPairs && pairs && DistributedTraining.ObjectiveNormalizerScope<T>.AcrossProcesses;
        Tensor<T> Part(int k, Normalizers normalizers)
        {
            var (image, target) = parts[k];
            int b = image.Shape[0];
            var draws = Draws.PerImage(Enumerable.Range(offsets[k], b).Select(i => AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seeds[i])).ToArray());
            return PartLoss(network, image, target, classes, ignoreIndex, weights, prompts(b), layout(b), training(), draws, normalizers);
        }

        return k =>
        {
            if (k < 0 || k >= parts.Count) throw new ArgumentOutOfRangeException(nameof(k));
            if (countPairs && whole.PairTotals is null)
            {
                // Each prediction's matched pairs over the whole batch, counted before any share is taken.
                var totals = new List<int>();
                using (isolate?.Invoke())
                using (new NoGradScope<T>())
                {
                    for (int p = 0; p < parts.Count; p++)
                    {
                        var recorder = new Normalizers(whole.Segments, whole.LargestImage, whole.Processes) { Recorded = new List<int>() };
                        Part(p, recorder);
                        var recorded = recorder.Recorded ?? throw new InvalidOperationException("The pass recorded no pairs.");
                        if (p > 0 && recorded.Count != totals.Count)
                            throw new InvalidOperationException("The parts of the batch produced different numbers of predictions.");
                        for (int j = 0; j < recorded.Count; j++)
                        {
                            if (p == 0) totals.Add(0);
                            totals[j] += recorded[j];
                        }
                    }
                }

                // Summed over every process (each process's parts give the same predictions).
                var summed = DistributedTraining.ObjectiveNormalizerScope<T>.Reduce(totals.Select(t => (long)t).ToArray(), Array.Empty<long>(), 0);
                whole.PairTotals = Enumerable.Range(0, summed.SumCount).Select(j => summed.Sum(j) == 0 ? 0.0 : summed.Divisor(j)).ToArray();
            }

            return Part(k, whole.Restart());
        };
    }

    // Whether the loss divides terms by each prediction's matched pairs (UNINEXT's OTA, or an IoU-score term).
    private static bool CountsPairs(MaskDinoLossWeights weights) => weights.SimOta || weights.IouWeight != 0;

    // The seeds of the whole step's images, this process's first; every process draws all of them.
    private static int[] Seeds(Random random, DistributedTraining.ObjectiveNormalizers reduced)
    {
        var all = new int[checked((int)reduced.Examples)];
        for (int i = 0; i < all.Length; i++) all[i] = random.Next();
        int offset = checked((int)reduced.ExampleOffset);
        if (offset == 0) return all;
        var own = new int[all.Length - offset];
        Array.Copy(all, offset, own, 0, own.Length);
        return own;
    }

    /// <summary>
    /// The part of a distributed step a process with no rows takes in <see cref="Shares"/>: it sums empty counts with
    /// the other processes (as many times, in the same order) and draws the step's seeds, so its generator moves on as
    /// theirs do. Every process with rows evaluates <see cref="Shares"/> once in that step.
    /// </summary>
    internal static void JoinWithoutRows<T>(MaskDinoNetwork<T> network, MaskDinoLossWeights weights)
    {
        var reduced = DistributedTraining.ObjectiveNormalizerScope<T>.Reduce(Array.Empty<long>(), Array.Empty<long>(), 0);
        Seeds(network.TrainingRandom, reduced);
        if (CountsPairs(weights))
            DistributedTraining.ObjectiveNormalizerScope<T>.Reduce(Array.Empty<long>(), Array.Empty<long>(), 0);
    }

    /// <summary>A training pair with its batch axis: an unbatched image <c>[C, H, W]</c> and its target get one.</summary>
    internal static (Tensor<T> Image, Tensor<T> Target) Batched<T>((Tensor<T> Input, Tensor<T> Target) pair)
    {
        if (pair.Input.Rank == 4) return (pair.Input, pair.Target);
        var engine = AiDotNetEngine.Current;
        return (engine.Reshape(pair.Input, new[] { 1 }.Concat(pair.Input.Shape.ToArray()).ToArray()),
            engine.Reshape(pair.Target, new[] { 1 }.Concat(pair.Target.Shape.ToArray()).ToArray()));
    }

    // The segment count of every image of a semantic target (each class present is one segment).
    private static IEnumerable<int> SegmentCounts<T>(Tensor<T> target, int classes, int batch, int? ignoreIndex)
    {
        if (target.Rank < 3) throw new ArgumentException("The target must be batched [B, K, H, W] or [B, H, W].", nameof(target));
        int height = target.Shape[target.Rank - 2], width = target.Shape[target.Rank - 1];
        return Mask2FormerNetwork<T>.SemanticSegments(target, classes, batch, height, width, ignoreIndex).Select(s => s.Classes.Length);
    }

    private static Tensor<T> PartLoss<T>(MaskDinoNetwork<T> network, Tensor<T> image, Tensor<T> target, int classes, int? ignoreIndex,
        MaskDinoLossWeights weights, Tensor<T>? prompts, PromptTokens<T>? layout, bool training, Draws draws, Normalizers whole)
    {
        var random = network.TrainingRandom;
        network.SetDropoutTraining(training);
        try
        {
            // Training reads the token logits (the class map scores classes in inference only): loss_labelsVL's
            // token_sigmoid_binary_focal_loss against the positive map (uninext/models/deformable_detr/deformable_detr.py
            // loss_labelsVL, segmentation.py token_sigmoid_binary_focal_loss).
            var tokenLayout = layout is { ClassMap: not null } ? TokenTargets.Create(layout) : null;
            var decodeLayout = tokenLayout is null ? layout : new PromptTokens<T>(layout?.Mask ?? throw new InvalidOperationException(), null);
            var (maskFeatures, levels, fused) = network.Encode(image, prompts, training ? random : null, decodeLayout);
            var (maskHeight, maskWidth) = network.MaskLogitSize(maskFeatures);
            var truth = Targets<T>.Create(target, classes, maskFeatures.Shape[0], maskHeight, maskWidth, ignoreIndex, weights);
            var c = network.Configuration;
            var labels = truth.Segments.Select(s => s.Classes).ToArray();
            var denoising = c.DenoisingQueries <= 0 ? null
                : c.Uninext is not null
                    ? MaskDinoDenoising.CreateContrastive(labels, truth.Boxes, c.DenoisingQueries, UninextBoxNoiseScale, draws.Of, draws.IntegerOf,
                        whole.LargestImage)
                    : MaskDinoDenoising.Create(labels, truth.Boxes, c.Classes, c.DenoisingQueries, MaskDinoDenoising.DefaultNoiseScale,
                        draws.Of, draws.IntegerOf, whole.LargestImage);
            return Loss(network.Decode(maskFeatures, levels, encoderOutput: true, denoising, fused, image.Shape[2], image.Shape[3], prompts, decodeLayout), truth,
                weights, denoising, draws, tokenLayout, whole);
        }
        finally
        {
            network.SetDropoutTraining(false);
        }
    }

    /// <summary>The random draws of the loss: one stream for the batch (the reference's order), or one per image.</summary>
    private sealed class Draws
    {
        private readonly Func<double>? _shared;
        private readonly Random[]? _images;

        private Draws(Func<double>? shared, Random[]? images)
        {
            _shared = shared;
            _images = images;
        }

        internal static Draws? Shared(Func<double>? uniform) => uniform is null ? null : new Draws(uniform, null);

        internal static Draws PerImage(Random[] images) => new(null, images);

        internal bool IsPerImage => _images is not null;

        internal Func<double> Of(int image)
            => _images is { } images ? images[image].NextDouble
                : _shared ?? throw new InvalidOperationException("The draws have no generator.");

        internal Func<int, int> IntegerOf(int image)
            => _images is { } images ? images[image].Next
                : throw new InvalidOperationException("Shared draws have no integer generator.");
    }

    /// <summary>The normalizers of a loss over a whole batch, which a part of it divides by instead of its own.</summary>
    private sealed class Normalizers
    {
        private int _call;

        private List<int>? _deferredPairs;
        private List<object?>? _deferredTerms;

        internal Normalizers(double segments, int largestImage, int processes)
        {
            Segments = segments;
            LargestImage = largestImage;
            Processes = processes;
        }

        /// <summary>What the whole batch's segments divide by: <c>max(segments / processes, 1)</c>.</summary>
        internal double Segments { get; }

        /// <summary>The processes the counts were summed over.</summary>
        internal int Processes { get; }

        /// <summary>
        /// Whether the pair-normalized terms are handed to <see cref="Defer{T}"/> and scaled by
        /// <see cref="ResolveDeferred{T}"/> once every process's pairs are summed (one part across processes).
        /// </summary>
        internal bool DefersPairs { get; set; }

        /// <summary>The largest segment count of an image of the whole batch (the denoising groups' slots).</summary>
        internal int LargestImage { get; }

        /// <summary>
        /// What each prediction's pair-normalized terms divide by over the whole batch, in the order the loss scores
        /// them: 0 when no pair matched, else <c>max(pairs / processes, 1)</c>.
        /// </summary>
        internal double[]? PairTotals { get; set; }

        /// <summary>Set to collect the part's own matched pairs of each prediction instead.</summary>
        internal List<int>? Recorded { get; set; }

        internal Normalizers Restart()
        {
            _call = 0;
            _deferredPairs = null;
            _deferredTerms = null;
            return this;
        }

        // The matched pairs a prediction divides by: the whole batch's when counted, the part's own otherwise.
        internal double Pairs(int own)
        {
            Recorded?.Add(own);
            if (PairTotals is not { } totals) return own;
            if (_call >= totals.Length) throw new InvalidOperationException("The part scored more predictions than the batch.");
            return totals[_call++];
        }

        // A prediction's own matched pairs and its terms that divide by the pairs (null: none), scaled later.
        internal void Defer<T>(int own, Tensor<T>? perPair)
        {
            (_deferredPairs ??= new List<int>()).Add(own);
            (_deferredTerms ??= new List<object?>()).Add(perPair);
        }

        // The deferred terms, each divided by its prediction's pairs summed over every process (zero when none matched).
        internal Tensor<T>? ResolveDeferred<T>(IEngine engine)
        {
            var own = _deferredPairs ?? new List<int>();
            var terms = _deferredTerms ?? new List<object?>();
            var summed = DistributedTraining.ObjectiveNormalizerScope<T>.Reduce(own.Select(p => (long)p).ToArray(), Array.Empty<long>(), 0);
            var ops = MathHelper.GetNumericOperations<T>();
            Tensor<T>? total = null;
            for (int j = 0; j < terms.Count; j++)
            {
                if (terms[j] is not Tensor<T> term) continue;
                double scale = summed.Sum(j) == 0 ? 0.0 : 1.0 / summed.Divisor(j);
                total = Add(engine, total, engine.TensorMultiplyScalar(term, ops.FromDouble(scale)));
            }

            return total;
        }
    }

    /// <summary>The summed loss over <paramref name="predictions"/> against a semantic <paramref name="target"/>; the
    /// predictions' denoising parts are supervised against <paramref name="denoising"/>'s groups, and the sampled mask
    /// points are drawn from <paramref name="uniform"/> (required when <see cref="MaskDinoLossWeights.Points"/> is set).</summary>
    internal static Tensor<T> Loss<T>(IReadOnlyList<MaskDinoPrediction<T>> predictions, Tensor<T> target, int classes, int? ignoreIndex,
        MaskDinoLossWeights weights, MaskDinoDenoising? denoising = null, Func<double>? uniform = null)
    {
        if (predictions is null || predictions.Count == 0) throw new ArgumentException("The decoder produced no prediction.", nameof(predictions));
        var final = predictions[predictions.Count - 1];
        var truth = Targets<T>.Create(target, classes, final.MaskLogits.Shape[0], final.Height, final.Width, ignoreIndex, weights);
        return Loss(predictions, truth, weights, denoising, Draws.Shared(uniform));
    }

    private static Tensor<T> Loss<T>(IReadOnlyList<MaskDinoPrediction<T>> predictions, Targets<T> truth, MaskDinoLossWeights weights,
        MaskDinoDenoising? denoising, Draws? draws, TokenTargets? tokens = null, Normalizers? whole = null)
    {
        if (weights.Points is not null && draws is null)
            throw new ArgumentException("Point-sampled mask terms need a generator.", nameof(draws));
        var engine = AiDotNetEngine.Current;
        double count = whole?.Segments ?? Math.Max(1, truth.Segments.Sum(s => s.Classes.Length));
        Tensor<T>? total = null;
        foreach (var prediction in predictions)
        {
            total = Add(engine, total, PredictionLoss(engine, prediction, truth, count, weights, null, draws, tokens, whole));
            if (prediction.Denoising is { } known && denoising is not null)
                total = Add(engine, total, PredictionLoss(engine, known, truth, count * denoising.Groups, weights, denoising.Pairs, draws, tokens, whole));
        }

        if (total is not null && whole is { DefersPairs: true } && whole.ResolveDeferred<T>(engine) is { } perPair)
            total = engine.TensorAdd(total, perPair);
        return total ?? throw new InvalidOperationException("The decoder produced no prediction.");
    }

    /// <summary>The ground truth of a batch: each image's segments and their boxes, both read from the target at its own
    /// resolution. Without point sampling the segments' masks are then subsampled to the mask-logit resolution, so a class
    /// too thin for that grid keeps its class and box terms.</summary>
    private sealed class Targets<T>
    {
        private Targets(MaskSetPredictionLoss.Segments<T>[] segments, int height, int width, double[][] boxes)
        {
            Segments = segments;
            Height = height;
            Width = width;
            Boxes = boxes;
            Hosts = segments.Select(s => s.Masks.Cast<double>().ToArray()).ToArray();
        }

        internal MaskSetPredictionLoss.Segments<T>[] Segments { get; }
        internal int Height { get; }
        internal int Width { get; }
        internal double[][] Boxes { get; }
        internal double[][] Hosts { get; }

        internal static Targets<T> Create(Tensor<T> target, int classes, int batch, int maskHeight, int maskWidth, int? ignoreIndex,
            MaskDinoLossWeights weights)
        {
            int height = maskHeight, width = maskWidth;
            if (target.Rank >= 3)
            {
                height = target.Shape[target.Rank - 2];
                width = target.Shape[target.Rank - 1];
            }

            var segments = Mask2FormerNetwork<T>.SemanticSegments(target, classes, batch, height, width, ignoreIndex);
            var boxes = segments.Select(s => MaskBoxes(s.Masks, height, width)).ToArray();
            if (weights.Points is null && (height != maskHeight || width != maskWidth))
            {
                segments = segments.Select(s => Subsampled(s, height, width, maskHeight, maskWidth)).ToArray();
                (height, width) = (maskHeight, maskWidth);
            }

            return new Targets<T>(segments, height, width, boxes);
        }

        // UNINEXT's criterion reads the ground truth at start::stride, start = stride / 2 (deformable_detr.py loss_masks'
        // target preparation): the pixel at each mask cell's centre.
        [AiDotNet.Attributes.ScalarKernel("Host subsampling of the constant ground-truth masks; no gradient flows through it.")]
        private static MaskSetPredictionLoss.Segments<T> Subsampled(MaskSetPredictionLoss.Segments<T> segments, int height, int width,
            int maskHeight, int maskWidth)
        {
            int count = segments.Classes.Length;
            var source = segments.Masks.Cast<double>().ToArray();
            var values = new double[count * maskHeight * maskWidth];
            for (int s = 0; s < count; s++)
                for (int y = 0; y < maskHeight; y++)
                {
                    int row = Math.Min(height - 1, (int)((y + 0.5) * height / maskHeight));
                    for (int x = 0; x < maskWidth; x++)
                    {
                        int column = Math.Min(width - 1, (int)((x + 0.5) * width / maskWidth));
                        values[(s * maskHeight + y) * maskWidth + x] = source[(s * height + row) * width + column];
                    }
                }
            var masks = new Tensor<double>(new[] { count, maskHeight * maskWidth }, new Vector<double>(values)).Cast<T>();
            return new MaskSetPredictionLoss.Segments<T>(masks, segments.Classes);
        }
    }

    /// <summary>
    /// The token layout of a class-name caption on the host: the class map <c>[L, K]</c> (<c>1 / n_k</c> on class
    /// <c>k</c>'s tokens), the positive-map targets <c>[K, L]</c> (<c>positive_map / (positive_map.sum(-1) + 1e-6)</c>,
    /// <c>coco_dataset_mapper.create_positive_map</c>) and each image's valid-token mask <c>[B, L]</c>.
    /// </summary>
    private sealed class TokenTargets
    {
        private TokenTargets(double[] map, double[] positive, double[] mask, int tokens, int classes)
        {
            Map = map;
            Positive = positive;
            Mask = mask;
            Tokens = tokens;
            Classes = classes;
        }

        internal double[] Map { get; }
        internal double[] Positive { get; }
        internal double[] Mask { get; }
        internal int Tokens { get; }
        internal int Classes { get; }

        internal static TokenTargets Create<T>(PromptTokens<T> layout)
        {
            var classMap = layout.ClassMap ?? throw new ArgumentException("The layout has no class map.", nameof(layout));
            int l = classMap.Shape[0], k = classMap.Shape[1];
            var map = classMap.Cast<double>().ToArray();
            var positive = new double[k * l];
            for (int c = 0; c < k; c++)
            {
                int pieces = 0;
                for (int j = 0; j < l; j++) if (map[j * k + c] > 0) pieces++;
                for (int j = 0; j < l; j++) if (map[j * k + c] > 0) positive[c * l + j] = 1.0 / (pieces + 1e-6);
            }
            return new TokenTargets(map, positive, layout.Mask.Cast<double>().ToArray(), l, k);
        }
    }

    private static Tensor<T> PredictionLoss<T>(IEngine engine, MaskDinoPrediction<T> prediction, Targets<T> truth, double count,
        MaskDinoLossWeights w, Func<int, (int[] Segment, int[] Prediction)>? fixedPairs, Draws? draws, TokenTargets? tokens = null,
        Normalizers? whole = null)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var segments = truth.Segments;
        int b = prediction.ClassLogits.Shape[0], n = prediction.ClassLogits.Shape[1], k = prediction.ClassLogits.Shape[2];
        // UNINEXT's encoder output has no masks (its criterion skips them there) and one object score per token.
        bool hasMasks = prediction.HasMasks;
        int hw = hasMasks ? prediction.MaskLogits.Shape[2] : 0;
        var points = hasMasks ? w.Points : null;
        // Token logits [B, N, L] scored against the caption's positive map (the class-agnostic encoder output excepted).
        var tokenTargets = prediction.ClassAgnostic ? null : tokens;
        if (tokenTargets is not null && k != tokenTargets.Tokens)
            throw new ArgumentException($"The prediction scores {k} tokens; the caption has {tokenTargets.Tokens}.", nameof(prediction));
        Tensor<T>? classLoss = null, maskLoss = null, diceLoss = null, l1Loss = null, giouLoss = null, iouLoss = null;
        int pairTotal = 0;
        var sampledRows = new List<Tensor<T>>();
        var sampledTruth = new List<(int Image, int Segment)>();
        for (int i = 0; i < b; i++)
        {
            var cls = engine.Reshape(engine.TensorSlice(prediction.ClassLogits, new[] { i, 0, 0 }, new[] { 1, n, k }), new[] { n, k });
            var masks = hasMasks
                ? engine.Reshape(engine.TensorSlice(prediction.MaskLogits, new[] { i, 0, 0 }, new[] { 1, n, hw }), new[] { n, hw })
                : null;
            var classes = prediction.ClassAgnostic ? new int[segments[i].Classes.Length] : segments[i].Classes;
            var box = engine.Reshape(engine.TensorSlice(prediction.Boxes, new[] { i, 0, 0 }, new[] { 1, n, 4 }), new[] { n, 4 });
            int m = segments[i].Classes.Length;
            int[] segment = Array.Empty<int>(), matched = Array.Empty<int>();
            if (fixedPairs is not null)
            {
                (segment, matched) = fixedPairs(i);
            }
            else
            {
                // The matcher draws its shared uniform points for every image (torch.rand(1, num_points, 2)).
                var shared = points is null ? null : MaskPointSampling.UniformCoordinates(points.Points, Uniform(draws, i));
                if (m > 0 && w.SimOta && !prediction.ClassAgnostic)
                {
                    // HungarianMatcherVL.forward_ota (the class-agnostic encoder output keeps the Hungarian matcher).
                    (matched, segment) = SimOtaMatcher.Match(cls.Cast<double>().ToArray(), k, box.Cast<double>().ToArray(), classes, truth.Boxes[i],
                        tokenTargets?.Map);
                }
                else if (m > 0)
                {
                    Tensor<T> cost;
                    using (new NoGradScope<T>())
                    {
                        cost = MatchingCost(engine, cls, masks is null ? null : MatchingMasks(masks, prediction.Height, prediction.Width, shared, points),
                            masks is null ? null : MatchingTruth(truth, i, shared, points), box, classes, truth.Boxes[i], w, tokenTargets?.Map);
                    }

                    (segment, matched) = MaskSetPredictionLoss.Match(cost);
                    // linear_sum_assignment over [queries, segments] lists the pairs by query.
                    var byQuery = Enumerable.Range(0, matched.Length).OrderBy(p => matched[p]).ToArray();
                    segment = byQuery.Select(p => segment[p]).ToArray();
                    matched = byQuery.Select(p => matched[p]).ToArray();
                }
            }

            // Sigmoid focal class loss over every query and class; matched queries target their segment's class. With token
            // logits: every query and valid token, a matched query targeting its class's positive-map row.
            var oneHot = new double[n * k];
            if (tokenTargets is null)
            {
                for (int p = 0; p < segment.Length; p++) oneHot[matched[p] * k + classes[segment[p]]] = 1;
                classLoss = Add(engine, classLoss, engine.ReduceSum(SigmoidFocal(engine, cls, new Tensor<double>(oneHot, new[] { n, k }).Cast<T>()), null));
            }
            else
            {
                for (int p = 0; p < segment.Length; p++)
                    Array.Copy(tokenTargets.Positive, classes[segment[p]] * k, oneHot, matched[p] * k, k);
                var valid = new double[n * k];
                for (int q = 0; q < n; q++) Array.Copy(tokenTargets.Mask, i * k, valid, q * k, k);
                var focal = SigmoidFocal(engine, cls, new Tensor<double>(oneHot, new[] { n, k }).Cast<T>());
                classLoss = Add(engine, classLoss, engine.ReduceSum(engine.TensorMultiply(focal, new Tensor<double>(valid, new[] { n, k }).Cast<T>()), null));
            }
            if (segment.Length == 0) continue;

            int pairs = segment.Length;
            pairTotal += pairs;
            // A matched query can occur more than once. Backpropagation scatters and adds its rows.
            var queryIndices = new Tensor<int>(matched, new[] { pairs });
            if (masks is not null && points is not null)
            {
                sampledRows.Add(engine.TensorIndexSelectDiff(masks, queryIndices, 0));            // [P, HW]
                foreach (int s in segment) sampledTruth.Add((i, s));
            }
            else if (masks is not null)
            {
                var targetIndices = new Tensor<int>(segment, new[] { pairs });
                var (mask, dice) = MaskTerms(engine, engine.TensorIndexSelectDiff(masks, queryIndices, 0),
                    engine.TensorIndexSelect(segments[i].Masks, targetIndices, 0), hw, w.FocalMaskLoss);
                maskLoss = Add(engine, maskLoss, mask);
                diceLoss = Add(engine, diceLoss, dice);
            }

            var predictedBoxes = engine.TensorIndexSelectDiff(box, queryIndices, 0);              // [P, 4]
            var truthBoxes = new double[pairs * 4];
            for (int p = 0; p < pairs; p++) Array.Copy(truth.Boxes[i], segment[p] * 4, truthBoxes, p * 4, 4);
            var truthTensor = new Tensor<double>(truthBoxes, new[] { pairs, 4 }).Cast<T>();
            l1Loss = Add(engine, l1Loss, engine.ReduceSum(engine.TensorAbs(engine.TensorSubtract(predictedBoxes, truthTensor)), null));
            giouLoss = Add(engine, giouLoss, engine.ReduceSum(MatchedGIoULoss(engine, predictedBoxes, truthTensor), null));
            if (w.IouWeight != 0 && prediction.IouLogits is { } iouLogits)
            {
                // loss_boxes' loss_boxiou: BCE of the matched IoU logits against the detached matched-box IoUs.
                var iou = engine.Reshape(engine.TensorSlice(iouLogits, new[] { i, 0, 0 }, new[] { 1, n, 1 }), new[] { n, 1 });
                var logits = engine.TensorIndexSelectDiff(iou, queryIndices, 0);                 // [P, 1]
                var iouTargets = new Tensor<double>(BoxIous(predictedBoxes.Cast<double>().ToArray(), truthBoxes, pairs), new[] { pairs, 1 }).Cast<T>();
                iouLoss = Add(engine, iouLoss, engine.ReduceSum(engine.TensorSubtract(engine.Softplus(logits), engine.TensorMultiply(logits, iouTargets)), null));
            }
        }

        if (points is not null && sampledRows.Count > 0)
        {
            // loss_masks over the batch's matched pairs at once: importance-sampled points of the detached predictions.
            var rows = sampledRows.Count == 1 ? sampledRows[0] : engine.TensorConcatenate(sampledRows.ToArray(), 0);
            int r = rows.Shape[0];
            var hostRows = rows.Cast<double>().ToArray();
            double[] coords;
            if (draws is { IsPerImage: true })
            {
                // Each image's rows (contiguous, in image order) at points from that image's own draws.
                int columns = prediction.Height * prediction.Width;
                coords = new double[r * points.Points * 2];
                for (int start = 0; start < r;)
                {
                    int image = sampledTruth[start].Image, end = start;
                    while (end < r && sampledTruth[end].Image == image) end++;
                    var own = new double[(end - start) * columns];
                    Array.Copy(hostRows, start * columns, own, 0, own.Length);
                    var imageCoords = MaskPointSampling.UncertainCoordinates(own, end - start, prediction.Height, prediction.Width,
                        points, Uniform(draws, image));
                    Array.Copy(imageCoords, 0, coords, start * points.Points * 2, imageCoords.Length);
                    start = end;
                }
            }
            else
            {
                coords = MaskPointSampling.UncertainCoordinates(hostRows, r, prediction.Height, prediction.Width, points, Uniform(draws, 0));
            }
            var x = MaskPointSampling.Sample(rows, prediction.Height, prediction.Width, coords, points.Points, false);
            var y = new Tensor<double>(MaskPointSampling.SampleMatched(truth.Hosts, sampledTruth, truth.Height, truth.Width, coords, points.Points),
                new[] { r, points.Points }).Cast<T>();
            (maskLoss, diceLoss) = MaskTerms(engine, x, y, points.Points, w.FocalMaskLoss);
        }

        if (classLoss is null) throw new ArgumentException("The prediction has no image.", nameof(prediction));
        if (whole is { DefersPairs: true })
            return DeferPairTerms(engine, ops, w, count, pairTotal, classLoss, iouLoss, maskLoss, diceLoss, l1Loss, giouLoss, whole);
        // The matched pairs over the whole batch when this is a part of one (its own otherwise).
        double pairNorm = whole?.Pairs(pairTotal) ?? pairTotal;
        if (w.SimOta)
        {
            // With OTA every term divides by the prediction's matched pairs (len(idx[0])); none matched gives a zero loss.
            if (pairNorm == 0) return engine.TensorMultiplyScalar(classLoss, ops.Zero);
            count = pairNorm;
        }

        var total = engine.TensorMultiplyScalar(classLoss, ops.FromDouble(w.ClassWeight / count));
        if (iouLoss is not null)
            total = engine.TensorAdd(total, engine.TensorMultiplyScalar(iouLoss, ops.FromDouble(w.IouWeight / pairNorm)));
        if (maskLoss is not null && diceLoss is not null)
        {
            total = engine.TensorAdd(total, engine.TensorMultiplyScalar(maskLoss, ops.FromDouble(w.MaskWeight / count)));
            total = engine.TensorAdd(total, engine.TensorMultiplyScalar(diceLoss, ops.FromDouble(w.DiceWeight / count)));
        }

        if (l1Loss is not null && giouLoss is not null)
        {
            total = engine.TensorAdd(total, engine.TensorMultiplyScalar(l1Loss, ops.FromDouble(w.BoxWeight / count)));
            total = engine.TensorAdd(total, engine.TensorMultiplyScalar(giouLoss, ops.FromDouble(w.GIoUWeight / count)));
        }

        return total;
    }

    // PredictionLoss's terms when the pairs are summed over every process after the pass: the terms that divide by the
    // segments are returned, those that divide by the pairs are handed to whole (all of them with OTA, else the IoU term).
    private static Tensor<T> DeferPairTerms<T>(IEngine engine, INumericOperations<T> ops, MaskDinoLossWeights w, double count, int pairTotal,
        Tensor<T> classLoss, Tensor<T>? iouLoss, Tensor<T>? maskLoss, Tensor<T>? diceLoss, Tensor<T>? l1Loss, Tensor<T>? giouLoss, Normalizers whole)
    {
        Tensor<T> Weighted(Tensor<T> term, double weight, double divisor) => engine.TensorMultiplyScalar(term, ops.FromDouble(weight / divisor));
        Tensor<T> Sum(double divisor, bool withIou)
        {
            var total = Weighted(classLoss, w.ClassWeight, divisor);
            if (withIou && iouLoss is not null) total = engine.TensorAdd(total, Weighted(iouLoss, w.IouWeight, 1.0));
            if (maskLoss is not null && diceLoss is not null)
            {
                total = engine.TensorAdd(total, Weighted(maskLoss, w.MaskWeight, divisor));
                total = engine.TensorAdd(total, Weighted(diceLoss, w.DiceWeight, divisor));
            }

            if (l1Loss is not null && giouLoss is not null)
            {
                total = engine.TensorAdd(total, Weighted(l1Loss, w.BoxWeight, divisor));
                total = engine.TensorAdd(total, Weighted(giouLoss, w.GIoUWeight, divisor));
            }

            return total;
        }

        if (w.SimOta)
        {
            // With OTA every term divides by the prediction's matched pairs.
            whole.Defer(pairTotal, Sum(1.0, withIou: true));
            return engine.TensorMultiplyScalar(classLoss, ops.Zero);
        }

        whole.Defer(pairTotal, iouLoss is null ? null : Weighted(iouLoss, w.IouWeight, 1.0));
        return Sum(count, withIou: false);
    }

    private static Func<double> Uniform(Draws? draws, int image)
        => draws?.Of(image) ?? throw new ArgumentException("Point-sampled mask terms need a generator.", nameof(draws));

    /// <summary>The summed per-row mean mask loss (BCE or sigmoid focal) and the summed Dice loss of logits
    /// <paramref name="x"/> <c>[P, C]</c> against (possibly soft) targets <paramref name="y"/> over <paramref name="columns"/>
    /// points or pixels.</summary>
    private static (Tensor<T> Mask, Tensor<T> Dice) MaskTerms<T>(IEngine engine, Tensor<T> x, Tensor<T> y, int columns, bool focal)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var perPixel = focal
            ? SigmoidFocal(engine, x, y)
            : engine.TensorSubtract(engine.Softplus(x), engine.TensorMultiply(x, y));
        var mask = engine.TensorMultiplyScalar(engine.ReduceSum(perPixel, null), ops.FromDouble(1.0 / columns));
        var sigmoid = engine.TensorSigmoid(x);
        var dice = engine.ScalarMinusTensor(ops.One, engine.TensorDivide(
            engine.TensorAddScalar(engine.TensorMultiplyScalar(engine.ReduceSum(engine.TensorMultiply(sigmoid, y), new[] { 1 }, false), ops.FromDouble(2.0)), ops.One),
            engine.TensorAddScalar(engine.TensorAdd(engine.ReduceSum(sigmoid, new[] { 1 }, false), engine.ReduceSum(y, new[] { 1 }, false)), ops.One)));
        return (mask, engine.ReduceSum(dice, null));
    }

    /// <summary>The matcher's prediction masks <c>[N, C]</c> in double: sampled at the shared points, or every pixel.</summary>
    private static Tensor<double> MatchingMasks<T>(Tensor<T> masks, int height, int width, double[]? shared, MaskPointSamplingSettings? points)
    {
        int n = masks.Shape[0];
        if (shared is null || points is null) return masks.Cast<double>();
        return new Tensor<double>(MaskPointSampling.Sample(masks.Cast<double>().ToArray(), n, height, width, shared, points.Points, true),
            new[] { n, points.Points });
    }

    /// <summary>The matcher's ground-truth masks <c>[M, C]</c>: sampled at the shared points, or every pixel.</summary>
    private static Tensor<double> MatchingTruth<T>(Targets<T> truth, int image, double[]? shared, MaskPointSamplingSettings? points)
    {
        int m = truth.Segments[image].Classes.Length;
        if (shared is null || points is null) return truth.Segments[image].Masks.Cast<double>();
        return new Tensor<double>(MaskPointSampling.Sample(truth.Hosts[image], m, truth.Height, truth.Width, shared, points.Points, true),
            new[] { m, points.Points });
    }

    /// <summary>
    /// The per-element sigmoid focal loss <c>-alpha_t (1 - p_t)^gamma log(p_t)</c> (Lin et al. 2017) of logits against
    /// binary targets, with <c>log(p) = -softplus(-x)</c> and <c>log(1 - p) = -softplus(x)</c>.
    /// </summary>
    private static Tensor<T> SigmoidFocal<T>(IEngine engine, Tensor<T> logits, Tensor<T> targets)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var crossEntropy = engine.TensorSubtract(engine.Softplus(logits), engine.TensorMultiply(logits, targets));
        var p = engine.TensorSigmoid(logits);
        // 1 - p_t = p + t - 2 p t; alpha_t = (1 - alpha) + (2 alpha - 1) t.
        var oneMinusPt = engine.TensorSubtract(engine.TensorAdd(p, targets),
            engine.TensorMultiplyScalar(engine.TensorMultiply(p, targets), ops.FromDouble(2.0)));
        var alphaT = engine.TensorAddScalar(engine.TensorMultiplyScalar(targets, ops.FromDouble(2 * FocalAlpha - 1)), ops.FromDouble(1 - FocalAlpha));
        var modulation = engine.TensorMultiply(oneMinusPt, oneMinusPt); // gamma = 2
        return engine.TensorMultiply(engine.TensorMultiply(alphaT, modulation), crossEntropy);
    }

    /// <summary>One minus generalized IoU for each matched pair of (cx, cy, w, h) boxes.</summary>
    /// <remarks>
    /// Mask DINO uses the diagonal of generalized_box_iou. Compute those pairs directly in linear
    /// space. Each target covers at least one pixel of the original mask, so the union and enclosing
    /// area are positive. Adding a fixed epsilon to both changes the loss and gradients of small boxes.
    /// </remarks>
    private static Tensor<T> MatchedGIoULoss<T>(IEngine engine, Tensor<T> predicted, Tensor<T> target)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int pairs = predicted.Shape[0];
        (Tensor<T> Start, Tensor<T> End) Corners(Tensor<T> boxes)
        {
            var centre = engine.TensorSlice(boxes, new[] { 0, 0 }, new[] { pairs, 2 });
            var half = engine.TensorMultiplyScalar(engine.TensorSlice(boxes, new[] { 0, 2 }, new[] { pairs, 2 }), ops.FromDouble(0.5));
            return (engine.TensorSubtract(centre, half), engine.TensorAdd(centre, half));
        }

        Tensor<T> Area(Tensor<T> start, Tensor<T> end)
        {
            var size = engine.ReLU(engine.TensorSubtract(end, start));
            return engine.TensorMultiply(engine.TensorSlice(size, new[] { 0, 0 }, new[] { pairs, 1 }),
                engine.TensorSlice(size, new[] { 0, 1 }, new[] { pairs, 1 }));
        }

        var a = Corners(predicted);
        var b = Corners(target);
        var intersection = Area(engine.TensorMax(a.Start, b.Start), engine.TensorMin(a.End, b.End));
        var union = engine.TensorSubtract(engine.TensorAdd(Area(a.Start, a.End), Area(b.Start, b.End)), intersection);
        var hull = Area(engine.TensorMin(a.Start, b.Start), engine.TensorMax(a.End, b.End));
        var giou = engine.TensorSubtract(engine.TensorDivide(intersection, union),
            engine.TensorDivide(engine.TensorSubtract(hull, union), hull));
        return engine.ScalarMinusTensor(ops.One, giou);
    }

    /// <summary>
    /// The matching cost <c>[M, N]</c> of one image (<c>HungarianMatcher.memory_efficient_forward</c>): the focal class
    /// cost <c>alpha (1 - p)^gamma (-log p) - (1 - alpha) p^gamma (-log(1 - p))</c> at the segment's class, the box L1
    /// distance, the negative GIoU, the mean mask BCE and the Dice cost.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Host Hungarian-matching cost of one image; no gradient flows through it.")]
    private static Tensor<T> MatchingCost<T>(IEngine engine, Tensor<T> classLogits, Tensor<double>? maskLogits, Tensor<double>? truthMasks,
        Tensor<T> boxes, int[] classes, double[] targetBoxes, MaskDinoLossWeights w, double[]? classMap = null)
    {
        int n = classLogits.Shape[0], k = classLogits.Shape[1], m = classes.Length;
        var logits = classLogits.Cast<double>().ToArray();
        var box = boxes.Cast<double>().ToArray();
        var cost = new double[m * n];
        for (int s = 0; s < m; s++)
        {
            int c = classes[s];
            for (int q = 0; q < n; q++)
            {
                double l1 = 0;
                for (int j = 0; j < 4; j++) l1 += Math.Abs(box[q * 4 + j] - targetBoxes[s * 4 + j]);
                cost[s * n + q] = w.CostClass * SimOtaMatcher.FocalClassCost(logits, k, q, c, classMap) + w.CostBox * l1
                    - w.CostGIoU * GeneralizedIoU(box, q * 4, targetBoxes, s * 4);
            }
        }

        if ((w.CostMask != 0 || w.CostDice != 0) && maskLogits is not null && truthMasks is not null)
        {
            int hw = maskLogits.Shape[1];
            var x = maskLogits;
            var y = truthMasks;
            var softplusSum = engine.ReduceSum(engine.Softplus(x), new[] { 1 }, false).ToArray();          // [N]
            var dot = engine.TensorMatMul(y, engine.TensorTranspose(x)).ToArray();                         // [M, N]
            var sigmoid = engine.TensorSigmoid(x);
            var overlap = engine.TensorMatMul(y, engine.TensorTranspose(sigmoid)).ToArray();               // [M, N]
            var sigmoidSum = engine.ReduceSum(sigmoid, new[] { 1 }, false).ToArray();
            var area = engine.ReduceSum(y, new[] { 1 }, false).ToArray();
            for (int s = 0; s < m; s++)
            {
                for (int q = 0; q < n; q++)
                {
                    double bce = (softplusSum[q] - dot[s * n + q]) / hw;
                    double dice = 1 - (2 * overlap[s * n + q] + 1) / (sigmoidSum[q] + area[s] + 1);
                    cost[s * n + q] += w.CostMask * bce + w.CostDice * dice;
                }
            }
        }

        return new Tensor<double>(cost, new[] { m, n }).Cast<T>();
    }

    /// <summary>The IoU of each predicted box with its matched target (<c>compute_box_iou</c>'s diagonal), <c>[P]</c>.</summary>
    [AiDotNet.Attributes.ScalarKernel("Host IoU targets of the matched boxes; no gradient flows through them.")]
    private static double[] BoxIous(double[] predicted, double[] targets, int pairs)
    {
        var result = new double[pairs];
        for (int p = 0; p < pairs; p++) result[p] = SimOtaMatcher.Iou(predicted, p * 4, targets, p * 4);
        return result;
    }

    [AiDotNet.Attributes.ScalarKernel("Host GIoU of two (cx, cy, w, h) boxes for the matching cost.")]
    internal static double GeneralizedIoU(double[] a, int ai, double[] b, int bi)
    {
        double ax1 = a[ai] - a[ai + 2] / 2, ay1 = a[ai + 1] - a[ai + 3] / 2, ax2 = a[ai] + a[ai + 2] / 2, ay2 = a[ai + 1] + a[ai + 3] / 2;
        double bx1 = b[bi] - b[bi + 2] / 2, by1 = b[bi + 1] - b[bi + 3] / 2, bx2 = b[bi] + b[bi + 2] / 2, by2 = b[bi + 1] + b[bi + 3] / 2;
        double areaA = Math.Max(0, ax2 - ax1) * Math.Max(0, ay2 - ay1), areaB = Math.Max(0, bx2 - bx1) * Math.Max(0, by2 - by1);
        double inter = Math.Max(0, Math.Min(ax2, bx2) - Math.Max(ax1, bx1)) * Math.Max(0, Math.Min(ay2, by2) - Math.Max(ay1, by1));
        double union = areaA + areaB - inter;
        double hull = (Math.Max(ax2, bx2) - Math.Min(ax1, bx1)) * (Math.Max(ay2, by2) - Math.Min(ay1, by1));
        double iou = union > 0 ? inter / union : 0;
        return hull > 0 ? iou - (hull - union) / hull : iou;
    }

    /// <summary>
    /// Each segment's bounding box as normalized (cx, cy, w, h), <c>[M * 4]</c>: Mask DINO's dataset mappers set
    /// <c>gt_boxes = BitMasks.get_bounding_boxes()</c> (x1 = first, x2 = last foreground column + 1, likewise rows) and
    /// <c>prepare_targets</c> converts them with box_xyxy_to_cxcywh over the image size.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Host bounding boxes of the ground-truth masks.")]
    private static double[] MaskBoxes<T>(Tensor<T> masks, int height, int width)
    {
        int m = masks.Shape[0];
        var data = masks.Cast<double>().ToArray();
        var result = new double[m * 4];
        for (int s = 0; s < m; s++)
        {
            int x1 = width, y1 = height, x2 = -1, y2 = -1;
            for (int yy = 0; yy < height; yy++)
            {
                for (int xx = 0; xx < width; xx++)
                {
                    if (data[s * height * width + yy * width + xx] <= 0.5) continue;
                    if (xx < x1) x1 = xx;
                    if (xx > x2) x2 = xx;
                    if (yy < y1) y1 = yy;
                    if (yy > y2) y2 = yy;
                }
            }

            if (x2 < 0) continue;
            // BitMasks.get_bounding_boxes: (x1, y1, x2 + 1, y2 + 1) of the foreground pixel indices.
            result[s * 4] = (x1 + x2 + 1) / 2.0 / width;
            result[s * 4 + 1] = (y1 + y2 + 1) / 2.0 / height;
            result[s * 4 + 2] = (x2 + 1 - x1) / (double)width;
            result[s * 4 + 3] = (y2 + 1 - y1) / (double)height;
        }

        return result;
    }

    private static Tensor<T> Add<T>(IEngine engine, Tensor<T>? sum, Tensor<T> term) => sum is null ? term : engine.TensorAdd(sum, term);
}

/// <summary>
/// UNINEXT's SimOTA matcher (<c>HungarianMatcherVL.forward_ota</c>, MasterBin-IIAU/UNINEXT
/// <c>uninext/models/deformable_detr/matcher.py</c>, after YOLOX): each object takes its <c>k</c> cheapest queries, with
/// <c>k</c> the integer part (at least 1) of the sum of its ten largest box IoUs, so one object can supervise several
/// queries. The cost of query <c>q</c> for object <c>g</c> is the focal class cost
/// <c>alpha (1 - p)^2 (-log p) - (1 - alpha) p^2 (-log(1 - p))</c> plus <c>3 (-GIoU)</c> plus 100 unless the query's box
/// centre lies both inside the object's box and within 2.5 / 32 of its centre, plus 10000 for a query whose centre lies
/// in no object's box or centre region. A query taken by several objects keeps its cheapest; an object left without a
/// query takes its cheapest still-free query (the reference's repair loop, reproduced with its quirks).
/// </summary>
internal static class SimOtaMatcher
{
    private const double Alpha = 0.25;
    private const double CenterRadius = 2.5;
    private const double ExpandedStride = 32;

    /// <summary>The matched pairs of one image, ordered by query: the selected queries and their objects.</summary>
    /// <param name="logits">The class logits <c>[N * K]</c>.</param>
    /// <param name="classCount">K.</param>
    /// <param name="boxes">The predicted (cx, cy, w, h) boxes <c>[N * 4]</c>.</param>
    /// <param name="classes">Each object's class.</param>
    /// <param name="targets">Each object's (cx, cy, w, h) box <c>[M * 4]</c>.</param>
    [AiDotNet.Attributes.ScalarKernel("Host dynamic-k assignment of one image; no gradient flows through it.")]
    /// <param name="classMap">With token logits (<paramref name="classCount"/> tokens), the caption's class map
    /// <c>[L, K]</c>: the class cost is the mean of its tokens' costs (<c>compute_cost</c>'s <c>.mean(-1)</c>).</param>
    internal static (int[] Query, int[] Segment) Match(double[] logits, int classCount, double[] boxes, int[] classes, double[] targets,
        double[]? classMap = null)
    {
        int n = boxes.Length / 4, m = classes.Length;
        if (m == 0 || n == 0) return (Array.Empty<int>(), Array.Empty<int>());
        var cost = new double[n * m];
        var ious = new double[n * m];
        var fg = new bool[n];
        double radius = CenterRadius / ExpandedStride;
        for (int q = 0; q < n; q++)
        {
            double cx = boxes[q * 4], cy = boxes[q * 4 + 1];
            var inBoxes = new bool[m];
            var inCenters = new bool[m];
            for (int g = 0; g < m; g++)
            {
                double gx = targets[g * 4], gy = targets[g * 4 + 1], gw = targets[g * 4 + 2], gh = targets[g * 4 + 3];
                inBoxes[g] = cx > gx - gw / 2 && cx < gx + gw / 2 && cy > gy - gh / 2 && cy < gy + gh / 2;
                inCenters[g] = cx > gx - radius && cx < gx + radius && cy > gy - radius && cy < gy + radius;
                fg[q] |= inBoxes[g] || inCenters[g];
            }

            for (int g = 0; g < m; g++)
            {
                ious[q * m + g] = Iou(boxes, q * 4, targets, g * 4);
                cost[q * m + g] = FocalClassCost(logits, classCount, q, classes[g], classMap) - 3.0 * MaskDinoSetLoss.GeneralizedIoU(boxes, q * 4, targets, g * 4)
                    + (inBoxes[g] && inCenters[g] ? 0 : 100.0);
            }

            if (!fg[q])
                for (int g = 0; g < m; g++) cost[q * m + g] += 10000.0;
        }

        return DynamicK(cost, ious, n, m);
    }

    /// <summary>
    /// The focal class cost <c>alpha (1 - p)^2 (-log p) - (1 - alpha) p^2 (-log(1 - p))</c> of query <paramref name="q"/>
    /// for class <paramref name="c"/> from logits <c>[N, width]</c>: at the class's logit, or, with a class map
    /// <c>[width, K]</c> over token logits, its weighted sum over the class's tokens (their mean for a map of
    /// <c>1 / n_k</c>).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Host matching cost of one query and class; no gradient flows through it.")]
    internal static double FocalClassCost(double[] logits, int width, int q, int c, double[]? classMap)
    {
        double Cost(double logit)
        {
            double p = 1 / (1 + Math.Exp(-logit));
            // The reference's evaluation order, alpha * ((1 - p) ** 2) * -log(p + eps): squaring first rounds like torch,
            // so near-tied costs order the same and the Hungarian matcher picks the reference's pairs.
            return Alpha * ((1 - p) * (1 - p)) * -Math.Log(p + 1e-8) - (1 - Alpha) * (p * p) * -Math.Log(1 - p + 1e-8);
        }

        if (classMap is null) return Cost(logits[q * width + c]);
        int k = classMap.Length / width;
        double sum = 0;
        for (int t = 0; t < width; t++)
        {
            double weight = classMap[t * k + c];
            if (weight != 0) sum += weight * Cost(logits[q * width + t]);
        }
        return sum;
    }

    /// <summary><c>dynamic_k_matching</c> on the cost and IoU matrices <c>[N, M]</c> (the cost is modified).</summary>
    internal static (int[] Query, int[] Segment) DynamicK(double[] cost, double[] ious, int n, int m)
    {
        var matching = new bool[n * m];
        int candidates = Math.Min(n, 10);
        for (int g = 0; g < m; g++)
        {
            var column = Enumerable.Range(0, n).Select(q => ious[q * m + g]).OrderByDescending(v => v).Take(candidates).Sum();
            int k = Math.Max(1, (int)column);
            foreach (int q in Enumerable.Range(0, n).OrderBy(q => cost[q * m + g]).ThenBy(q => q).Take(Math.Min(k, n)))
                matching[q * m + g] = true;
        }

        int RowSum(int q) => Enumerable.Range(0, m).Count(g => matching[q * m + g]);
        bool ColumnEmpty(int g) => Enumerable.Range(0, n).All(q => !matching[q * m + g]);
        // anchor_matching_gt is computed once; the repair loop reuses it (as the reference does).
        var multiple = Enumerable.Range(0, n).Where(q => RowSum(q) > 1).ToArray();
        void KeepCheapest()
        {
            foreach (int q in multiple)
            {
                int best = 0;
                for (int g = 1; g < m; g++) if (cost[q * m + g] < cost[q * m + best]) best = g;
                for (int g = 0; g < m; g++) matching[q * m + g] = g == best;
            }
        }

        KeepCheapest();
        // The reference loops until every object has a query; it cannot end when there are fewer queries than objects.
        for (int round = 0; round <= n * m && Enumerable.Range(0, m).Any(ColumnEmpty); round++)
        {
            for (int q = 0; q < n; q++)
                if (RowSum(q) > 0)
                    for (int g = 0; g < m; g++) cost[q * m + g] += 100000.0;
            foreach (int g in Enumerable.Range(0, m).Where(ColumnEmpty).ToArray())
            {
                int best = 0;
                for (int q = 1; q < n; q++) if (cost[q * m + g] < cost[best * m + g]) best = q;
                matching[best * m + g] = true;
            }

            if (Enumerable.Range(0, n).Any(q => RowSum(q) > 1)) KeepCheapest();
        }

        var queries = new List<int>();
        var segments = new List<int>();
        for (int q = 0; q < n; q++)
        {
            if (RowSum(q) == 0) continue;
            queries.Add(q);
            segments.Add(Enumerable.Range(0, m).First(g => matching[q * m + g]));
        }

        return (queries.ToArray(), segments.ToArray());
    }

    /// <summary>The IoU of two (cx, cy, w, h) boxes (torchvision's <c>box_iou</c>).</summary>
    internal static double Iou(double[] a, int ai, double[] b, int bi)
    {
        double ax1 = a[ai] - a[ai + 2] / 2, ay1 = a[ai + 1] - a[ai + 3] / 2, ax2 = a[ai] + a[ai + 2] / 2, ay2 = a[ai + 1] + a[ai + 3] / 2;
        double bx1 = b[bi] - b[bi + 2] / 2, by1 = b[bi + 1] - b[bi + 3] / 2, bx2 = b[bi] + b[bi + 2] / 2, by2 = b[bi + 1] + b[bi + 3] / 2;
        double inter = Math.Max(0, Math.Min(ax2, bx2) - Math.Max(ax1, bx1)) * Math.Max(0, Math.Min(ay2, by2) - Math.Max(ay1, by1));
        double union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter;
        return union > 0 ? inter / union : 0;
    }
}

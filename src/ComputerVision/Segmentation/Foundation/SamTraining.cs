using AiDotNet.Helpers;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// SAM's training objective (Kirillov et al. 2023, Appendix A, "Training algorithm"), shared by every model built on
/// <see cref="SamNetwork{T}"/>.
/// </summary>
/// <remarks>
/// <para>For an image and one ground-truth mask, the image is encoded once and the mask decoder run 11 times. The first
/// prompt is a foreground point drawn uniformly from the mask or, with equal probability, the mask's box with noise
/// (each coordinate moved by N(0, (0.1·side)²), at most 20 pixels). Each of the next 8 rounds adds a point drawn
/// uniformly from the error region of the previous prediction (foreground where it missed the mask, background where it
/// spilled over it); 2 more rounds add no point (one at a random place among those 8, one at the end). Every round after
/// the first also receives the previous round's unthresholded low-resolution logits as its mask prompt.</para>
/// <para>A single-point prompt is ambiguous, so it gets the three masks and only the lowest loss back-propagates. A
/// round's loss is focal:dice at 20:1 (the sigmoid focal loss of Lin et al. with α 0.25 and γ 2, and the dice loss) plus
/// the mean squared error between the predicted IoU and the IoU of the predicted mask with the ground truth. The
/// objective is the mean over the 11 rounds.</para>
/// <para>HQ-SAM's decoder trains as sam-hq does (SysCV/sam-hq train/train.py): SAM's image and prompt encoders run
/// without gradients (train.py:434-435, <c>torch.no_grad()</c>) and SAM's decoder is frozen (train.py:88-89,
/// <c>requires_grad = False</c>), so only the HQ token, its MLP and the fusion layers learn. Each image gets one prompt, a
/// uniform choice (train.py:405-428) of its mask's box (<c>masks_to_boxes</c>), ten foreground points
/// (<c>masks_sample_points</c>, k = 10; the choice is dropped below ten foreground pixels) or the mask at the prompt
/// resolution with Gaussian noise on its boundary (<c>masks_noise</c>), and one decoder pass returns the HQ token's mask
/// alone (train.py:443-450, <c>multimask_output=False, hq_token_only=True</c>). Its loss is binary cross-entropy plus dice
/// (train.py:453-454, <c>loss_masks</c>) on 112·112 = 12,544 points of the mask (train/utils/loss_mask.py:159-196): 3·12,544
/// uniform candidates, the 75% of points whose detached logits are nearest 0 (<c>calculate_uncertainty</c>, lines 143-157,
/// and PointRend's <c>get_uncertain_point_coords_with_randomness</c>, lines 38-89) and the rest uniform, the logits and the
/// ground truth in the encoder frame read there bilinearly (<c>point_sample</c>, <c>align_corners=False</c>, lines 6-28);
/// the points are drawn from the training generator. There is no IoU loss.</para>
/// </remarks>
internal sealed class SamTraining<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly SamNetwork<T> _network;
    private readonly double _focalWeight, _diceWeight, _gamma, _alpha;
    private readonly SamPredictor<T>? _predictor;

    /// <summary>The objective for <paramref name="network"/>; <paramref name="predictor"/>, when given, brings images to the
    /// encoder and masks back the model's way (SAM's preprocessing and postprocessing otherwise). A prompt encoder without
    /// mask prompts (EfficientSAM's) does not receive the previous round's logits.</summary>
    public SamTraining(IEngine engine, SamNetwork<T> network, double focalWeight, double diceWeight, double gamma, double alpha,
        SamPredictor<T>? predictor = null)
    {
        _constructionEngine = engine;
        _network = network;
        _predictor = predictor;
        _focalWeight = focalWeight;
        _diceWeight = diceWeight;
        _gamma = gamma;
        _alpha = alpha;
    }

    private const int Rounds = 11;

    // An episode's draws, one row per image: the first point (x, y), the box (x0, y0, x1, y1), whether the episode is a
    // box one, then each round's flag for adding a correction and its uniform draw.
    private const int BoxAt = 2, IsBoxAt = 6, CorrectsAt = 7, DrawAt = CorrectsAt + Rounds, EpisodeLength = DrawAt + Rounds;

    /// <summary>
    /// The training objective of one training call of a SAM-family model: <paramref name="input"/> is one image
    /// <c>[C, H, W]</c> (or <c>[1, C, H, W]</c>) or a batch <c>[B, C, H, W]</c>, and <paramref name="expectedOutput"/>
    /// holds each image's ground-truth mask (<c>B·H·W</c> values, image-major). Each image gets its own prompts
    /// (<paramref name="draw"/>, from its binary mask, called in batch order), and the step minimizes the mean of
    /// <paramref name="loss"/> (image, mask <c>[1, 1, H, W]</c>, prompts <c>[1, n]</c>) over the images, so a batch takes
    /// one optimizer step.
    /// </summary>
    /// <remarks>Declared through <c>DefineTrainingObjectives</c>, the objective runs on both training entry points: a
    /// direct <c>Train</c> call and an optimizer-driven step with the caller's optimizer. The images, masks and prompts
    /// are the step's data, so a compiled plan replays each step on its own.</remarks>
    /// <param name="parameters">The tensors the step trains, or null for the model's whole trainable set.</param>
    internal static Training.TrainingObjective<T> Declare(IEngine engine, Tensor<T> input, Tensor<T> expectedOutput,
        Func<double[], int, int, double[]> draw, Func<Tensor<T>, Tensor<T>, Tensor<T>, Tensor<T>> loss,
        Func<IReadOnlyList<Tensor<T>>>? parameters = null)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (expectedOutput is null) throw new ArgumentNullException(nameof(expectedOutput));
        var images = input.Rank == 3 ? engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] }) : input;
        if (images.Rank != 4)
            throw new ArgumentException("The model trains on images [C,H,W] or a batch [B,C,H,W].", nameof(input));
        int batch = images.Shape[0], channels = images.Shape[1], h = images.Shape[2], w = images.Shape[3];
        if (expectedOutput.Length != batch * h * w)
            throw new ArgumentException($"The ground truth is one {h}x{w} mask per image ({batch} x {h} x {w} values); "
                + $"got {expectedOutput.Length} values.", nameof(expectedOutput));
        var truth = Binary(expectedOutput);
        var drawn = new List<double>();
        for (int b = 0; b < batch; b++) drawn.AddRange(draw(truth.Skip(b * h * w).Take(h * w).ToArray(), h, w));
        int length = drawn.Count / batch;
        var masks = new Tensor<double>(truth, new[] { batch, 1, h, w }).Cast<T>();
        var prompts = new Tensor<double>(drawn.ToArray(), new[] { batch, length }).Cast<T>();
        return new Training.TrainingObjective<T>(new[] { images, masks, prompts }, views =>
        {
            Tensor<T>? total = null;
            for (int b = 0; b < batch; b++)
            {
                var one = batch == 1
                    ? loss(views[0], views[1], views[2])
                    : loss(engine.TensorSlice(views[0], new[] { b, 0, 0, 0 }, new[] { 1, channels, h, w }),
                        engine.TensorSlice(views[1], new[] { b, 0, 0, 0 }, new[] { 1, 1, h, w }),
                        engine.TensorSlice(views[2], new[] { b, 0 }, new[] { 1, length }));
                total = total is null ? one : engine.TensorAdd(total, one);
            }
            if (total is null) throw new ArgumentException("A training batch has at least one image.");
            return batch == 1 ? total : engine.TensorMultiplyScalar(total, NumOps.FromDouble(1.0 / batch));
        })
        { Parameters = parameters };
    }

    /// <summary>The objective of one training call, its prompts drawn from <paramref name="random"/>: SAM's interactive
    /// one, or HQ-SAM's on the HQ decoder's own parameters.</summary>
    internal Training.TrainingObjective<T> Declare(Tensor<T> input, Tensor<T> expectedOutput, Random random)
        => Declare(_engine, input, expectedOutput, (truth, h, w) => Draw(truth, h, w, random),
            (image, truth, episode) => EpisodeLoss(image, truth, episode, random),
            HighQuality ? new Func<IReadOnlyList<Tensor<T>>>(_network.HighQualityParameters) : null);

    private bool HighQuality => _network.HighQuality is not null;

    private double[] Draw(double[] gt, int h, int w, Random random)
        => HighQuality ? DrawHighQualityEpisode(gt, h, w, random) : DrawEpisode(gt, h, w, random);

    private Tensor<T> EpisodeLoss(Tensor<T> image, Tensor<T> truth, Tensor<T> episode, Random random)
        => HighQuality ? HighQualityLoss(image, truth, episode, random) : Loss(image, truth, episode);

    private static double[] Binary(Tensor<T> mask)
    {
        var values = mask.Contiguous().Cast<double>().ToArray();
        for (int i = 0; i < values.Length; i++) values[i] = values[i] > 0.5 ? 1.0 : 0.0;
        return values;
    }

    /// <summary>
    /// The initial prompt and sampling draws are fixed once per training step. Re-evaluating the
    /// objective uses those same draws against the current predictions, without consuming random state.
    /// </summary>
    public Func<Tensor<T>> Objective(Tensor<T> image, Tensor<T> groundTruth, Random random)
    {
        int h = image.Shape[2], w = image.Shape[3];
        if (groundTruth.Length != h * w)
            throw new ArgumentException($"The ground truth is one {h}x{w} mask.", nameof(groundTruth));
        var gt = Binary(groundTruth);
        var truth = new Tensor<double>(gt, new[] { 1, 1, h, w }).Cast<T>();
        var drawn = Draw(gt, h, w, random);
        var episode = new Tensor<double>(drawn, new[] { 1, drawn.Length }).Cast<T>();
        return () => EpisodeLoss(image, truth, episode, random);
    }

    /// <summary>One image's prompts and sampling draws, laid out as the constants above say.</summary>
    private double[] DrawEpisode(double[] gt, int h, int w, Random random)
    {
        var episode = new double[EpisodeLength];
        int noPromptRound = 1 + random.Next(9);
        if (random.NextDouble() >= 0.5 && Sample(gt, w, random, v => v > 0.5) is { } first)
        {
            episode[0] = first.X;
            episode[1] = first.Y;
        }
        else
        {
            NoisyBox(gt, h, w, random).CopyTo(episode, BoxAt);
            episode[IsBoxAt] = 1.0;
        }
        // EfficientSAM's decoder keeps the first MaxPromptPoints tokens, the points before the box's corners: a box
        // episode adds a correction only while both corners still fit, so the decoder never sees a cut box.
        int room = episode[IsBoxAt] > 0.5 && Efficient ? _network.Configuration.MaxPromptPoints - 2 : int.MaxValue;
        for (int round = 1; round < Rounds - 1; round++)
        {
            if (round == noPromptRound) continue;
            episode[DrawAt + round] = random.NextDouble();
            if (room-- > 0) episode[CorrectsAt + round] = 1.0;
        }
        return episode;
    }

    private bool Efficient => _network.Configuration.DecoderStyle == SamDecoderStyle.EfficientSam;

    /// <summary>
    /// The objective for a batch of images <c>[B, C, H, W]</c> and their ground-truth masks (<c>B·H·W</c> values, one
    /// mask per image): each image's <see cref="Objective"/>, drawn in batch order, and their mean, for one optimizer
    /// step. A batch of one is <see cref="Objective"/> itself.
    /// </summary>
    public Func<Tensor<T>> BatchObjective(Tensor<T> images, Tensor<T> groundTruths, Random random)
    {
        if (images.Rank != 4) throw new ArgumentException("The images are a batch [B, C, H, W].", nameof(images));
        int b = images.Shape[0], c = images.Shape[1], h = images.Shape[2], w = images.Shape[3];
        if (b == 1) return Objective(images, groundTruths, random);
        if (groundTruths.Length != b * h * w)
            throw new ArgumentException($"The ground truth is {b} masks of {h}x{w}, one per image.", nameof(groundTruths));
        var masks = _engine.Reshape(groundTruths.Contiguous(), new[] { b, h * w });
        var objectives = new Func<Tensor<T>>[b];
        for (int i = 0; i < b; i++)
        {
            var image = _engine.TensorSlice(images, new[] { i, 0, 0, 0 }, new[] { 1, c, h, w });
            var mask = _engine.TensorSlice(masks, new[] { i, 0 }, new[] { 1, h * w });
            objectives[i] = Objective(image, mask, random);
        }
        return () =>
        {
            Tensor<T>? total = null;
            foreach (var objective in objectives)
            {
                var loss = objective();
                total = total is null ? loss : _engine.TensorAdd(total, loss);
            }
            return _engine.TensorMultiplyScalar(
                total ?? throw new InvalidOperationException("A batch objective has at least one image."), NumOps.FromDouble(1.0 / b));
        };
    }

    /// <summary>
    /// The loss of one image <c>[1, C, H, W]</c> with its mask <c>[1, 1, H, W]</c> and its episode's draws.
    /// </summary>
    /// <remarks>Every episode runs the same operations whatever was drawn, so one compiled plan serves them all: a prompt
    /// the episode does not have keeps its token, which no other token attends to (label −2, or a zero validity), and the
    /// first round decodes every mask and scores the ones its kind of prompt allows.</remarks>
    private Tensor<T> Loss(Tensor<T> image, Tensor<T> truth, Tensor<T> episode)
    {
        var net = _network;
        int h = image.Shape[2], w = image.Shape[3];
        var embedding = net.EncodeImage(_predictor is null ? net.Preprocess(image) : _predictor.PrepareTraining(image));
        var positional = net.DensePositional();
        // The prompts are in the image's pixels; a square transform resizes the image to the encoder square, so the
        // prompts move with it (the predictor's apply_coords). Padding alone leaves them where they are.
        Tensor<T> Drawn(int at, int count) => _engine.TensorSlice(episode, new[] { 0, at }, new[] { 1, count });
        var isBox = Drawn(IsBoxAt, 1);
        var isPoint = _engine.ScalarMinusTensor(NumOps.One, isBox);
        var box = EncoderFramePrompt(Drawn(BoxAt, 4), h, w);
        // One row (x, y, label) per prompt point: the first point, then the corrections.
        var prompts = Row(EncoderFramePrompt(Drawn(0, 2), h, w), LabelWhere(isPoint, isPoint));
        Tensor<T>? previous = null;
        Tensor<T>? total = null;
        for (int round = 0; round < Rounds; round++)
        {
            if (round > 0 && round < Rounds - 1)
            {
                var predicted = _engine.TensorGreaterThan(Postprocess(previous ?? throw new InvalidOperationException("The previous round has no prediction."), h, w), NumOps.Zero);
                var error = _engine.Reshape(_engine.TensorSubtract(truth, predicted), new[] { h * w });
                var sampled = _engine.Reshape(SampleErrorPoint(_engine, error, _engine.Reshape(Drawn(DrawAt + round, 1), new[] { 1 }), w), new[] { 1, 3 });
                var label = LabelWhere(Drawn(CorrectsAt + round, 1), _engine.TensorSlice(sampled, new[] { 0, 2 }, new[] { 1, 1 }));
                prompts = _engine.TensorConcatenate(new[]
                {
                    prompts, Row(EncoderFramePrompt(_engine.TensorSlice(sampled, new[] { 0, 0 }, new[] { 1, 2 }), h, w), label),
                }, 1);
            }
            var (sparse, dense, validity) = Encode(prompts, box, isBox, episode, round, net.AcceptsMaskPrompts ? previous : null);
            var (low, iou) = net.DecodeMasks(embedding, positional, sparse, dense, multimask: false,
                sparseValidity: validity, allMasks: round == 0);
            var full = Postprocess(low, h, w);
            Tensor<T>? best = null, chosen = null;
            for (int m = 0; m < low.Shape[1]; m++)
            {
                var logits = _engine.TensorSlice(full, new[] { 0, m, 0, 0 }, new[] { 1, 1, h, w });
                var predictedIou = _engine.Reshape(_engine.TensorSlice(iou, new[] { 0, m }, new[] { 1, 1 }), new[] { 1 });
                var difference = _engine.TensorSubtract(predictedIou, _engine.StopGradient(ActualIou(_engine, logits, truth)));
                var loss = _engine.TensorAdd(MaskLoss(logits, truth), _engine.TensorMultiply(difference, difference));
                var candidate = _engine.TensorSlice(low, new[] { 0, m, 0, 0 }, new[] { 1, 1, low.Shape[2], low.Shape[3] });
                if (best is null || chosen is null) { best = loss; chosen = candidate; continue; }
                // The first round's masks are the single one, a box's, then the ambiguity-aware ones, of which a point
                // takes the lowest loss. The strict comparison keeps the first minimum, including exact ties, just as argmin.
                var point = _engine.Reshape(isPoint, new[] { 1 });
                var better = m == 1 ? point : _engine.TensorMultiply(_engine.TensorLessThan(loss, best), point);
                best = _engine.TensorWhere(better, loss, best);
                chosen = _engine.TensorWhere(_engine.TensorBroadcastTo(
                    _engine.Reshape(better, new[] { 1, 1, 1, 1 }), candidate.Shape.ToArray()), candidate, chosen);
            }
            if (best is null || chosen is null) throw new InvalidOperationException("The mask decoder returned no mask.");
            total = total is null ? best : _engine.TensorAdd(total, best);
            previous = _engine.StopGradient(chosen);
        }
        return _engine.TensorMultiplyScalar(total ?? throw new InvalidOperationException("An episode has at least one round."),
            NumOps.FromDouble(1.0 / Rounds));
    }

    // HQ-SAM's episode: the prompt kind (0 box, 1 points, 2 noisy mask), the box (x0, y0, x1, y1), the points (x, y) and
    // the noisy mask at the prompt resolution.
    private const int HqKindAt = 0, HqBoxAt = 1, HqPoints = 10, HqPointsAt = 5, HqMaskAt = HqPointsAt + 2 * HqPoints;

    private int PromptSide => 4 * _network.Configuration.Grid;

    /// <summary>One image's sam-hq prompt (train.py:405-428): a uniform choice of the box, ten foreground points (only with
    /// at least ten foreground pixels) or the noisy mask.</summary>
    private double[] DrawHighQualityEpisode(double[] gt, int h, int w, Random random)
    {
        int side = PromptSide;
        var episode = new double[HqMaskAt + side * side];
        var foreground = new List<int>();
        for (int i = 0; i < gt.Length; i++) if (gt[i] > 0.5) foreground.Add(i);
        // random.choice over ['box', 'point', 'noise_mask'], or ['box', 'noise_mask'] below ten foreground pixels.
        int kind = random.Next(foreground.Count >= HqPoints ? 3 : 2);
        if (kind == 1 && foreground.Count < HqPoints) kind = 2;
        episode[HqKindAt] = kind;
        if (foreground.Count > 0)
        {
            // masks_to_boxes: the extreme foreground pixel indices.
            episode[HqBoxAt] = foreground.Min(i => i % w);
            episode[HqBoxAt + 1] = foreground.Min(i => i / w);
            episode[HqBoxAt + 2] = foreground.Max(i => i % w);
            episode[HqBoxAt + 3] = foreground.Max(i => i / w);
        }
        if (kind == 1)
        {
            // masks_sample_points: the first ten of a random permutation of the foreground pixels.
            for (int k = 0; k < HqPoints; k++)
            {
                int j = k + random.Next(foreground.Count - k);
                (foreground[k], foreground[j]) = (foreground[j], foreground[k]);
                episode[HqPointsAt + 2 * k] = foreground[k] % w;
                episode[HqPointsAt + 2 * k + 1] = foreground[k] / w;
            }
        }
        if (kind == 2) NoisyMask(gt, h, w, random).CopyTo(episode, HqMaskAt);
        return episode;
    }

    /// <summary>
    /// sam-hq's <c>masks_noise</c> (train/utils/misc.py): the mask brought to the encoder frame and bilinearly to the prompt
    /// resolution, Gaussian noise of standard deviation 1 added where it differs (by at least 0.01) from itself bilinearly
    /// down- and upsampled 8×, thresholded at 0.5 and scaled to 0 or 255, the values train.py hands the prompt encoder.
    /// </summary>
    private double[] NoisyMask(double[] gt, int h, int w, Random random)
    {
        int size = _network.Configuration.ImageSize, side = PromptSide;
        var mask = Bilinear(EncoderFrameMask(gt, h, w), size, size, side, side);
        int small = Math.Max(1, side / 8);
        var recovered = Bilinear(Bilinear(mask, side, side, small, small), small, small, side, side);
        var noisy = new double[mask.Length];
        for (int i = 0; i < mask.Length; i++)
        {
            double incoherent = Math.Abs(mask[i] - recovered[i]) >= 0.01 ? 1.0 : 0.0;
            // torch.randn over the whole mask, as masks_noise draws it.
            double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
            double noise = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
            noisy[i] = mask[i] + noise * incoherent > 0.5 ? 255.0 : 0.0;
        }
        return noisy;
    }

    /// <summary>An <paramref name="h"/>×<paramref name="w"/> mask in the encoder's square frame, where sam-hq's 1024-pixel
    /// labels live: padded like a training image (or resized with it by a square transform).</summary>
    private double[] EncoderFrameMask(double[] gt, int h, int w)
    {
        int size = _network.Configuration.ImageSize;
        if (PromptScale(h, w) is not null) return Bilinear(gt, h, w, size, size);
        var frame = new double[size * size];
        for (int y = 0; y < Math.Min(h, size); y++)
            for (int x = 0; x < Math.Min(w, size); x++) frame[y * size + x] = gt[y * w + x];
        return frame;
    }

    /// <summary>loss_mask.py's point sampling (lines 166-172): 112·112 points, oversampled 3×, 75% by uncertainty.</summary>
    private static readonly Common.MaskPointSamplingSettings HighQualityLossPoints = new(112 * 112, 3.0, 0.75);

    /// <summary>PyTorch's <c>F.interpolate(mode="bilinear", align_corners=False)</c> of one plane.</summary>
    private static double[] Bilinear(double[] source, int h, int w, int outH, int outW)
    {
        var result = new double[outH * outW];
        (int Low, int High, double Weight) Axis(int o, int input, int output)
        {
            double at = Math.Max(0.0, (o + 0.5) * input / output - 0.5);
            int low = Math.Min((int)at, input - 1);
            return (low, Math.Min(low + 1, input - 1), at - low);
        }
        for (int y = 0; y < outH; y++)
        {
            var (y0, y1, wy) = Axis(y, h, outH);
            for (int x = 0; x < outW; x++)
            {
                var (x0, x1, wx) = Axis(x, w, outW);
                double top = source[y0 * w + x0] * (1 - wx) + source[y0 * w + x1] * wx;
                double bottom = source[y1 * w + x0] * (1 - wx) + source[y1 * w + x1] * wx;
                result[y * outW + x] = top * (1 - wy) + bottom * wy;
            }
        }
        return result;
    }

    /// <summary>
    /// HQ-SAM's loss of one image <c>[1, C, H, W]</c> with its mask <c>[1, 1, H, W]</c> and its sam-hq prompt: SAM's encoders
    /// without gradients, one decoder pass for the HQ token's mask, and the mask loss on its points drawn from
    /// <paramref name="random"/> (loss_mask.py's <c>loss_masks</c>).
    /// </summary>
    /// <remarks>Every prompt kind runs the same operations: the prompts the kind does not use keep their tokens with zero
    /// validity, and the dense embedding is the noisy mask's for a mask prompt and the no-mask embedding otherwise.</remarks>
    private Tensor<T> HighQualityLoss(Tensor<T> image, Tensor<T> truth, Tensor<T> episode, Random random)
    {
        var net = _network;
        int h = image.Shape[2], w = image.Shape[3], side = PromptSide;
        var embedding = _engine.StopGradient(net.EncodeImage(_predictor is null ? net.Preprocess(image) : _predictor.PrepareTraining(image)));
        Tensor<T> Drawn(int at, int count) => _engine.TensorSlice(episode, new[] { 0, at }, new[] { 1, count });
        Tensor<T> Is(int kind) => _engine.TensorEquals(_engine.TensorRound(Drawn(HqKindAt, 1)), NumOps.FromDouble(kind));
        Tensor<T> isBox = Is(0), isPoint = Is(1), isMask = Is(2);
        var box = EncoderFramePrompt(Drawn(HqBoxAt, 4), h, w);
        var points = _engine.Reshape(EncoderFramePrompt(Drawn(HqPointsAt, 2 * HqPoints), h, w)
            ?? throw new InvalidOperationException("The episode has no points."), new[] { 1, HqPoints, 2 });
        var foreground = _engine.TensorBroadcastTo(isPoint, new[] { 1, HqPoints });
        var promptLabels = _engine.Reshape(LabelWhere(foreground, foreground), new[] { 1, HqPoints, 1 });
        var prompts = _engine.TensorConcatenate(new[] { points, promptLabels }, 2);
        var noisy = _engine.Reshape(Drawn(HqMaskAt, side * side), new[] { 1, 1, side, side });
        var (sparse, withMask, validity) = Encode(prompts, box, isBox, episode, 0, noisy, isPoint);
        var (_, withoutMask, _) = Encode(prompts, box, isBox, episode, 0, null, isPoint);
        var dense = _engine.TensorWhere(_engine.TensorBroadcastTo(_engine.Reshape(isMask, new[] { 1, 1, 1, 1 }), withMask.Shape.ToArray()),
            withMask, withoutMask);
        var (low, _) = net.DecodeMasks(embedding, net.DensePositional(), _engine.StopGradient(sparse), _engine.StopGradient(dense),
            multimask: false, sparseValidity: validity, highQualityTokenOnly: true);
        // loss_masks: the points from the detached low-resolution logits (no_grad), the labels and logits read there.
        var sampling = HighQualityLossPoints;
        var coords = Common.MaskPointSampling.UncertainCoordinates(low.Contiguous().Cast<double>().ToArray(), 1, side, side, sampling,
            random.NextDouble);
        int size = net.Configuration.ImageSize;
        var labels = new Tensor<double>(Common.MaskPointSampling.Sample(EncoderFrameMask(truth.Contiguous().Cast<double>().ToArray(), h, w),
            1, size, size, coords, sampling.Points, false), new[] { 1, sampling.Points }).Cast<T>();
        var logits = Common.MaskPointSampling.Sample(_engine.Reshape(low, new[] { 1, side * side }), side, side, coords, sampling.Points, false);
        return MaskLoss(logits, labels);
    }

    // A point's label where the flag is 1, and the absent label -2 where it is 0.
    private Tensor<T> LabelWhere(Tensor<T> flag, Tensor<T> label)
        => _engine.TensorSubtract(_engine.TensorMultiply(flag, label),
            _engine.TensorMultiplyScalar(_engine.ScalarMinusTensor(NumOps.One, flag), NumOps.FromDouble(2)));

    private Tensor<T> Row(Tensor<T>? xy, Tensor<T> label)
        => _engine.Reshape(_engine.TensorConcatenate(new[] { xy ?? throw new ArgumentNullException(nameof(xy)), label }, 1), new[] { 1, 1, 3 });

    // The sparse and dense embeddings of the prompts so far, and which sparse tokens the episode really has. Points are
    // followed by the not-a-point token where isPoint is 1 (by default wherever there is no box).
    private (Tensor<T> Sparse, Tensor<T> Dense, Tensor<T>? Validity) Encode(Tensor<T> prompts, Tensor<T>? box, Tensor<T> isBox,
        Tensor<T> episode, int round, Tensor<T>? masks, Tensor<T>? isPoint = null)
    {
        var net = _network;
        if (box is null) throw new ArgumentNullException(nameof(box));
        if (Efficient)
        {
            // EfficientSAM takes exactly MaxPromptPoints points, a box's corners being two of them.
            int max = net.Configuration.MaxPromptPoints;
            var packed = Training.CompiledStepHostValue<T>.Compute("SamEfficientPromptPoints", new[] { prompts, box, episode },
                new[] { 1, max, 3 }, (inputs, output) => PackEfficientPrompts(inputs[0], inputs[1], inputs[2], round, output));
            var packedLabels = _engine.Reshape(_engine.TensorSlice(packed, new[] { 0, 0, 2 }, new[] { 1, max, 1 }), new[] { 1, max });
            var (points, none) = net.EncodePrompts(_engine.TensorSlice(packed, new[] { 0, 0, 0 }, new[] { 1, max, 2 }), packedLabels, null, masks);
            return (points, none, net.SparsePromptValidity(packedLabels, hasBox: false));
        }
        // Without a box the points are followed by SAM's learned not-a-point token (label -1).
        int count = prompts.Shape[1] + 1;
        isPoint ??= _engine.ScalarMinusTensor(NumOps.One, isBox);
        var padding = Row(new Tensor<T>(new[] { 1, 2 }), LabelWhere(isPoint, _engine.TensorMultiplyScalar(isPoint, NumOps.FromDouble(-1))));
        var all = _engine.TensorConcatenate(new[] { prompts, padding }, 1);
        var labels = _engine.Reshape(_engine.TensorSlice(all, new[] { 0, 0, 2 }, new[] { 1, count, 1 }), new[] { 1, count });
        var (sparse, dense) = net.EncodePrompts(_engine.TensorSlice(all, new[] { 0, 0, 0 }, new[] { 1, count, 2 }), labels, box, masks);
        var valid = _engine.ScalarMinusTensor(NumOps.One, _engine.TensorEquals(_engine.TensorRound(labels), NumOps.FromDouble(-2)));
        return (sparse, dense, _engine.TensorConcatenate(new[] { valid, isBox, isBox }, 1));
    }

    /// <summary>
    /// EfficientSAM's prompt points: the points the episode has added by <paramref name="round"/> and a box's corners
    /// (labels 2 and 3), then the corrections that found no error (label −2), then invalid points (coordinates and label
    /// −1) up to the prompt length, and cut to it.
    /// </summary>
    private static void PackEfficientPrompts(Tensor<T> prompts, Tensor<T> box, Tensor<T> episode, int round, Tensor<T> output)
    {
        var rows = prompts.Contiguous().Cast<double>().ToArray();
        var corners = box.Contiguous().Cast<double>().ToArray();
        var drawn = episode.Contiguous().Cast<double>().ToArray();
        bool hasBox = drawn[IsBoxAt] > 0.5;
        var present = new List<double[]>();
        var absent = new List<double[]>();
        for (int i = 0; i < rows.Length / 3; i++)
        {
            // Row 0 is the first point and row i the correction of round i.
            if (i == 0 ? hasBox : i > round || drawn[CorrectsAt + i] < 0.5) continue;
            bool missing = Math.Round(rows[3 * i + 2]) == -2.0;
            (missing ? absent : present).Add(new[] { rows[3 * i], rows[3 * i + 1], rows[3 * i + 2] });
        }
        if (hasBox)
        {
            present.Add(new[] { corners[0], corners[1], 2.0 });
            present.Add(new[] { corners[2], corners[3], 3.0 });
        }
        present.AddRange(absent);
        int max = output.Shape[1];
        while (present.Count < max) present.Add(new[] { -1.0, -1.0, -1.0 });
        new Tensor<double>(present.Take(max).SelectMany(p => p).ToArray(), new[] { 3 * max }).Cast<T>()
            .AsSpan().CopyTo(output.AsWritableSpan());
    }

    /// <summary>The (x, y) factors from an <paramref name="h"/>×<paramref name="w"/> image's pixels to the encoder
    /// frame, or null where that frame is the image's own (SAM's padding, or an image already at the square).</summary>
    private (double X, double Y)? PromptScale(int h, int w)
    {
        if (_predictor?.Square != true) return null;
        int size = _network.Configuration.ImageSize;
        if (size == h && size == w) return null;
        return ((double)size / w, (double)size / h);
    }

    /// <summary>Training prompt coordinates of an <paramref name="h"/>×<paramref name="w"/> image in the encoder frame, as
    /// the decoder receives them.</summary>
    internal Tensor<T>? EncoderFramePrompt(Tensor<T>? coordinates, int h, int w) => ScalePrompt(coordinates, PromptScale(h, w));

    /// <summary>Coordinates <c>[..., 2·k]</c> (x, y pairs) scaled by <paramref name="scale"/>; the tensor is not changed,
    /// so the next round's prompts scale from the image's pixels again.</summary>
    private Tensor<T>? ScalePrompt(Tensor<T>? coordinates, (double X, double Y)? scale)
    {
        if (coordinates is null || scale is not { } s) return coordinates;
        int last = coordinates.Shape[coordinates.Rank - 1];
        var factors = new double[last];
        for (int i = 0; i < last; i++) factors[i] = i % 2 == 0 ? s.X : s.Y;
        var shape = new int[coordinates.Rank];
        for (int i = 0; i < shape.Length; i++) shape[i] = 1;
        shape[shape.Length - 1] = last;
        var factor = new Tensor<double>(factors, shape).Cast<T>();
        return _engine.TensorMultiply(coordinates, _engine.TensorBroadcastTo(factor, coordinates.Shape.ToArray()));
    }

    private Tensor<T> Postprocess(Tensor<T> logits, int h, int w)
        => _predictor is null ? _network.Postprocess(logits, h, w, h, w) : _predictor.PostprocessTraining(logits, h, w);

    /// <summary>focalWeight·focal + diceWeight·dice on mask logits <c>[1, 1, H, W]</c>, the focal loss averaged over
    /// pixels and the dice loss smoothed by 1.</summary>
    private Tensor<T> MaskLoss(Tensor<T> logits, Tensor<T> truth)
    {
        var shape = logits.Shape.ToArray();
        var axes = Enumerable.Range(0, shape.Length).ToArray();
        var one = new Tensor<T>(shape);
        one.AsWritableSpan().Fill(NumOps.One);
        var p = _engine.TensorSigmoid(logits);
        // Binary cross-entropy with logits: softplus(x) − x·t.
        var ce = _engine.TensorSubtract(_engine.Softplus(logits), _engine.TensorMultiply(logits, truth));
        var pt = _engine.TensorAdd(_engine.TensorMultiply(p, truth), _engine.TensorMultiply(_engine.TensorSubtract(one, p), _engine.TensorSubtract(one, truth)));
        var modulating = _engine.TensorPower(_engine.TensorSubtract(one, pt), NumOps.FromDouble(_gamma));
        var alphaT = _engine.TensorAdd(_engine.TensorMultiplyScalar(truth, NumOps.FromDouble(_alpha)),
            _engine.TensorMultiplyScalar(_engine.TensorSubtract(one, truth), NumOps.FromDouble(1 - _alpha)));
        var focal = _engine.ReduceMean(_engine.TensorMultiply(alphaT, _engine.TensorMultiply(modulating, ce)), axes, false);
        var scalarOne = new Tensor<T>(new[] { 1 }, new Vector<T>(new[] { NumOps.One }));
        var smoothMean = new Tensor<T>(new[] { 1 }, new Vector<T>(new[] { NumOps.FromDouble(1.0 / Math.Max(1, logits.Length)) }));
        var intersectionMean = _engine.ReduceMean(_engine.TensorMultiply(p, truth), axes, false);
        var sumsMean = _engine.TensorAdd(_engine.ReduceMean(p, axes, false), _engine.ReduceMean(truth, axes, false));
        var dice = _engine.TensorSubtract(scalarOne, _engine.TensorDivide(
            _engine.TensorAdd(_engine.TensorMultiplyScalar(intersectionMean, NumOps.FromDouble(2)), smoothMean),
            _engine.TensorAdd(sumsMean, smoothMean)));
        return _engine.TensorAdd(_engine.TensorMultiplyScalar(focal, NumOps.FromDouble(_focalWeight)),
            _engine.TensorMultiplyScalar(dice, NumOps.FromDouble(_diceWeight)));
    }

    internal static Tensor<T> ActualIou(IEngine engine, Tensor<T> logits, Tensor<T> truth)
    {
        var predicted = engine.TensorGreaterThan(logits, NumOps.Zero);
        int pixelCount = Math.Max(1, truth.Length);
        var minPositiveMean = NumOps.FromDouble(0.5 / pixelCount);
        var minDenomMean = NumOps.FromDouble(1.0 / pixelCount);
        var allAxes = Enumerable.Range(0, predicted.Rank).ToArray();
        var intersectionMean = engine.ReduceMean(engine.TensorMultiply(predicted, truth), allAxes, keepDims: false);
        var unionMean = engine.ReduceMean(engine.TensorMax(predicted, truth), allAxes, keepDims: false);
        return engine.TensorWhere(
            engine.TensorGreaterThan(unionMean, minPositiveMean),
            engine.TensorDivide(intersectionMean, engine.TensorClampMin(unionMean, minDenomMean)),
            Tensor<T>.CreateDefault(unionMean.Shape.ToArray(), NumOps.One));
    }

    /// <summary>A discrete, input-bound sampling node. Its output is data, so its derivative is zero.</summary>
    internal static Tensor<T> SampleErrorPoint(IEngine engine, Tensor<T> error, Tensor<T> draw, int width)
    {
        if (error.Rank != 1 || width <= 0 || error.Length % width != 0 || draw.Length != 1)
            throw new ArgumentException("Expected flattened pixel errors, an image width and one uniform draw.");
        if (AiDotNet.Tensors.Engines.Compilation.GraphMode.Current is { } scope)
        {
            scope.BindEngineIfUnset(engine);
            return scope.RecordBinary(AiDotNet.Tensors.Engines.Compilation.LazyNodeType.Custom, "SamErrorPoint",
                error, draw, new[] { 1, 1, 3 },
                (replayEngine, output) => SelectErrorPoint(replayEngine, error, draw, width, output),
                static (_, _, _, _, _, _) => { });
        }
        var result = new Tensor<T>(new[] { 1, 1, 3 });
        SelectErrorPoint(engine, error, draw, width, result);
        return result;
    }

    private static void SelectErrorPoint(IEngine engine, Tensor<T> error, Tensor<T> draw, int width, Tensor<T> output)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        double uniform = NumOps.ToDouble(draw[0]);
        if (double.IsNaN(uniform) || double.IsInfinity(uniform) || uniform < 0.0 || uniform >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(draw), "A sampling draw must be in [0, 1).");
        int count = engine.TensorCountNonzero(error);
        output.AsWritableSpan().Clear();
        if (count == 0) { output[2] = NumOps.FromDouble(-2.0); return; }
        var candidates = engine.TensorNonzero(error);
        int picked = candidates[Math.Min(count - 1, (int)(uniform * count)), 0];
        output[0] = NumOps.FromDouble(picked % width);
        output[1] = NumOps.FromDouble(picked / width);
        output[2] = NumOps.ToDouble(error[picked]) > 0.0 ? NumOps.One : NumOps.Zero;
    }

    /// <summary>A pixel (x, y) drawn uniformly from those satisfying <paramref name="where"/>, or null if none does.</summary>
    private static (double X, double Y)? Sample(double[] map, int w, Random random, Func<double, bool> where)
    {
        var candidates = new List<int>();
        for (int i = 0; i < map.Length; i++) if (where(map[i])) candidates.Add(i);
        if (candidates.Count == 0) return null;
        int pick = candidates[random.Next(candidates.Count)];
        int column = pick % w, row = pick / w;   // the pixel's integer coordinates
        return (column, row);
    }

    /// <summary>The mask's box with noise: each coordinate moved by N(0, (0.1·side)²), at most 20 pixels.</summary>
    private static double[] NoisyBox(double[] gt, int h, int w, Random random)
    {
        int x0 = int.MaxValue, y0 = int.MaxValue, x1 = -1, y1 = -1;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                if (gt[y * w + x] > 0.5) { x0 = Math.Min(x0, x); y0 = Math.Min(y0, y); x1 = Math.Max(x1, x); y1 = Math.Max(y1, y); }
        if (x1 < 0) return new double[] { 0, 0, w - 1, h - 1 };
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        double Noise(double side) => Math.Max(-20.0, Math.Min(20.0, 0.1 * side * Normal()));
        double bw = x1 - x0, bh = y1 - y0;
        return new[]
        {
            Math.Max(0, x0 + Noise(bw)), Math.Max(0, y0 + Noise(bh)), Math.Min(w - 1, x1 + Noise(bw)), Math.Min(h - 1, y1 + Noise(bh)),
        };
    }
}

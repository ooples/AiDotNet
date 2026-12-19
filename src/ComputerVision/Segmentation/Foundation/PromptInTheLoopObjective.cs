using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// The prompt loop of <see cref="PromptInTheLoopDistillationStrategy{T}"/> (EdgeSAM's <c>train.py</c>,
/// <c>train_one_epoch_distill_using_saved_embeddings</c> with <c>ENCODER_ONLY=False</c>) on a SAM-family student and
/// teacher.
/// </summary>
/// <remarks>
/// Each step the teacher encodes the step's images without gradients; the student's image embedding is taken from its
/// own training forward (the <c>image_encoder</c> feature), on the tape. Each image is prompted with the box around its
/// ground-truth mask or a point inside it; both models decode the prompt (the student's prompt encoder frozen), and each
/// further pass adds points sampled where the two thresholded masks disagree (<c>sample_point_in_mask</c>). The loss is
/// the paper's <c>sigmoid_ce_loss</c> and <c>dice_loss</c> against the teacher's masks inside the unpadded region,
/// weighted and divided by the pass count, averaged over the images.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class PromptInTheLoopObjective<T> : IDistillationAuxiliaryObjective<T>
{
    private const string EmbeddingFeature = "image_encoder";

    private readonly ISamFamilyModel<T> _student;
    private readonly ISamFamilyModel<T> _teacher;
    private readonly PromptInTheLoopDistillationOptions _options;
    private readonly Random _random;

    private Tensor<T>? _input;
    private Tensor<T>? _labels;
    private Tensor<T>? _teacherEmbedding;
    private DistillationFeatureTap<T>? _studentTap;

    internal PromptInTheLoopObjective(ISamFamilyModel<T> student, ISamFamilyModel<T> teacher, PromptInTheLoopDistillationOptions options)
    {
        _student = student ?? throw new ArgumentNullException(nameof(student));
        _teacher = teacher ?? throw new ArgumentNullException(nameof(teacher));
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _options.Validate();
        var s = student.SamNetwork.Configuration;
        var t = teacher.SamNetwork.Configuration;
        if (s.ImageSize != t.ImageSize || s.Grid != t.Grid || student.SamPredictor.Square != teacher.SamPredictor.Square)
            throw new NotSupportedException(
                $"Prompt-in-the-loop distillation needs the student and the teacher in one encoder frame: the student encodes "
                + $"{s.ImageSize} pixels on a {s.Grid}-cell grid, the teacher {t.ImageSize} on {t.Grid}, and both must resize "
                + "(or pad) images the same way.");
        if (options.MaskOutputs > 1 && (s.MultimaskOutputs != 3 || t.MultimaskOutputs != 3))
            throw new NotSupportedException("MaskOutputs above 1 needs both decoders to have SAM's three ambiguity-aware masks.");
        _random = Tensors.Helpers.RandomHelper.CreateSeededRandom(options.Seed ?? 42);
    }

    /// <inheritdoc />
    public double MainLossWeight => 0.0;

    /// <inheritdoc />
    public void BeginStep(Tensor<T> input, Tensor<T>? labels)
    {
        EndStep();
        _input = input ?? throw new ArgumentNullException(nameof(input));
        _labels = labels ?? throw new InvalidOperationException(
            "Prompt-in-the-loop distillation places its prompts from ground-truth masks: train on (image, mask) pairs.");
        // The frozen teacher encodes in evaluation mode (a batch norm's running statistics neither normalize the step's
        // images nor move), and inside an isolated capture scope, so its image_encoder feature reaches no student tap
        // that another objective (feature matching) opened before this one.
        _teacherEmbedding = InTeacherEvaluation(() =>
        {
            using (DistillationFeatureTap<T>.Isolated())
            using (new NoGradScope<T>())
                return _teacher.SamNetwork.EncodeImage(_teacher.SamPredictor.PrepareTraining(input));
        });
        _studentTap = new DistillationFeatureTap<T>(copy: false);
    }

    /// <summary>
    /// Runs <paramref name="evaluate"/> with the teacher in evaluation mode and restores its mode afterwards, as the
    /// frozen-teacher path of the distillation loop does: <see cref="NoGradScope{T}"/> stops gradients but not a batch
    /// norm's use and update of batch statistics.
    /// </summary>
    private TResult InTeacherEvaluation<TResult>(Func<TResult> evaluate)
    {
        if (_teacher is not NeuralNetworks.NeuralNetworkBase<T> network || !network.IsTrainingMode)
            return evaluate();
        network.SetTrainingMode(false);
        try
        {
            return evaluate();
        }
        finally
        {
            network.SetTrainingMode(true);
        }
    }

    /// <inheritdoc />
    /// <remarks>The student's image embedding stays in this objective's tap; nothing else is read from the forward.</remarks>
    public void CaptureMainForward()
    {
    }

    /// <inheritdoc />
    public void EndStep()
    {
        _studentTap?.Dispose();
        _studentTap = null;
        _teacherEmbedding = null;
        _input = null;
        _labels = null;
    }

    /// <inheritdoc />
    public Tensor<T>? ComputeTapeLoss(Tensor<T> mainPrediction)
    {
        if (_input is not { } input || _labels is not { } labels || _teacherEmbedding is not { } teacherEmbedding
            || _studentTap is not { } tap)
            return null;
        if (!tap.Features.TryGetValue(EmbeddingFeature, out var studentEmbedding))
            throw new InvalidOperationException("The student's training forward did not encode the image.");

        var engine = AiDotNetEngine.Current;
        int batch = input.Shape[0], height = input.Shape[2], width = input.Shape[3];
        if (labels.Length != batch * height * width)
            throw new InvalidOperationException(
                $"Prompt-in-the-loop distillation needs one ground-truth mask per image ({batch} x {height} x {width}); "
                + $"the targets have {labels.Length} values.");
        var masks = labels.Contiguous().Cast<double>().ToArray();
        Tensor<T>? total = null;
        for (int b = 0; b < batch; b++)
        {
            var mask = new double[height * width];
            Array.Copy(masks, b * height * width, mask, 0, mask.Length);
            var s = Slice(engine, studentEmbedding, b);
            var t = Slice(engine, teacherEmbedding, b);
            var term = ImageLoss(engine, s, t, mask, height, width);
            total = total is null ? term : engine.TensorAdd(total, term);
        }
        if (total is null) return null;
        return engine.TensorMultiplyScalar(total, MathHelper.GetNumericOperations<T>().FromDouble(1.0 / batch));
    }

    private static Tensor<T> Slice(IEngine engine, Tensor<T> embedding, int b)
        => engine.TensorSlice(embedding, new[] { b, 0, 0, 0 }, new[] { 1, embedding.Shape[1], embedding.Shape[2], embedding.Shape[3] });

    private static Tensor<T> FromDoubles(double[] values, params int[] shape) => new Tensor<double>(values, shape).Cast<T>();

    private Tensor<T> ImageLoss(IEngine engine, Tensor<T> studentEmbedding, Tensor<T> teacherEmbedding, double[] mask, int height, int width)
    {
        var o = _options;
        var configuration = _student.SamNetwork.Configuration;
        int size = configuration.ImageSize, side = 4 * configuration.Grid;
        bool square = _student.SamPredictor.Square;
        double sx = square ? (double)size / width : 1.0, sy = square ? (double)size / height : 1.0;
        int validWidth = square ? size : width, validHeight = square ? size : height;

        // The unpadded region at the mask resolution: F.interpolate(valid, bilinear) > 0.5 of a step is the cells whose
        // centre lies inside it.
        var valid = new double[side * side];
        for (int y = 0; y < side; y++)
            for (int x = 0; x < side; x++)
                valid[y * side + x] = (x + 0.5) * size / side < validWidth && (y + 0.5) * size / side < validHeight ? 1.0 : 0.0;

        // The first prompt: the box around the ground-truth mask, or a point inside it.
        int x0 = int.MaxValue, y0 = int.MaxValue, x1 = -1, y1 = -1;
        var inside = new List<int>();
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] <= 0.5) continue;
            int x = i % width, y = i / width;
            inside.Add(i);
            x0 = Math.Min(x0, x); y0 = Math.Min(y0, y); x1 = Math.Max(x1, x); y1 = Math.Max(y1, y);
        }
        bool useBox = o.UseBoxPrompts && (!o.UsePointPrompts || _random.NextDouble() > 0.5);
        int outputs = useBox && !o.MultimaskOnBoxPrompts ? 1 : o.MaskOutputs;
        int passes = useBox && !o.RefineBoxPrompts ? 1 : o.DecodeIterations;
        Tensor<T>? box = null;
        var points = new List<(double X, double Y, double Label)>();
        if (useBox)
        {
            var corners = x1 < 0 ? new double[] { 0, 0, width * sx, height * sy } : new double[] { x0 * sx, y0 * sy, x1 * sx, y1 * sy };
            box = FromDoubles(corners, 1, 4);
        }
        else if (inside.Count == 0)
        {
            points.Add((0, 0, -2));
        }
        else
        {
            int chosen = inside[_random.Next(inside.Count)];
            points.Add(((chosen % width) * sx, (chosen / width) * sy, 1));
        }

        var studentNetwork = _student.SamNetwork;
        var teacherNetwork = _teacher.SamNetwork;
        var validMap = engine.TensorBroadcastTo(FromDoubles(valid, 1, 1, side, side), new[] { 1, outputs, side, side });
        double validCount = valid.Sum();
        var ops = MathHelper.GetNumericOperations<T>();
        Tensor<T>? loss = null;
        double[]? previousStudent = null, previousTeacher = null, previousIou = null;
        for (int pass = 0; pass < passes; pass++)
        {
            if (pass > 0 && previousStudent is not null && previousTeacher is not null && previousIou is not null)
                points.AddRange(DisagreementPoints(previousStudent, previousTeacher, previousIou, valid, outputs, side, size));

            Tensor<T>? pointTensor = null, labelTensor = null;
            if (points.Count > 0)
            {
                pointTensor = FromDoubles(points.SelectMany(p => new[] { p.X, p.Y }).ToArray(), 1, points.Count, 2);
                labelTensor = FromDoubles(points.Select(p => p.Label).ToArray(), 1, points.Count);
            }

            // The student's prompt encoder is frozen (FREEZE_PROMPT_ENCODER); its image encoder and mask decoder learn.
            // Absent prompts (label -2: an empty mask's first point, refinement points where too few cells disagree) are
            // left out of both decoders' attention, as SAM's training leaves them out; a zero embedding would still attend.
            var (sparse, dense) = studentNetwork.EncodePrompts(pointTensor, labelTensor, box, null);
            // Ignored refinement slots (label -2) are left out of the decoder's attention; -1 stays SAM's learned token.
            var (studentLogits, _) = studentNetwork.DecodeMasks(studentEmbedding, engine.StopGradient(studentNetwork.DensePositional()),
                engine.StopGradient(sparse), engine.StopGradient(dense), multimask: outputs == 3,
                sparseValidity: studentNetwork.SparsePromptValidity(labelTensor, box is not null), allMasks: outputs == 4);
            var (teacherLogits, teacherIou) = InTeacherEvaluation(() =>
            {
                using (new NoGradScope<T>())
                {
                    var (teacherSparse, teacherDense) = teacherNetwork.EncodePrompts(pointTensor, labelTensor, box, null);
                    return teacherNetwork.DecodeMasks(teacherEmbedding, teacherNetwork.DensePositional(),
                        teacherSparse, teacherDense, multimask: outputs == 3,
                        sparseValidity: teacherNetwork.SparsePromptValidity(labelTensor, box is not null), allMasks: outputs == 4);
                }
            });

            var temperature = ops.FromDouble(1.0 / o.Temperature);
            var z = engine.TensorMultiplyScalar(studentLogits, temperature);
            Tensor<T> target;
            using (new NoGradScope<T>())
            {
                var scaled = engine.TensorMultiplyScalar(teacherLogits, temperature);
                if (o.UseTeacherProbabilities)
                {
                    target = engine.TensorSigmoid(scaled);
                }
                else
                {
                    var values = scaled.Contiguous().Cast<double>().ToArray();
                    for (int i = 0; i < values.Length; i++) values[i] = values[i] > 0 ? 1.0 : 0.0;
                    target = FromDoubles(values, scaled.Shape.ToArray());
                }
            }

            var all = new[] { 0, 1, 2, 3 };
            // sigmoid_ce_loss: binary cross-entropy of sigmoid(z) (softplus(z) − z·t), summed over the valid cells of every
            // mask and divided by their count.
            var bce = engine.TensorMultiply(engine.TensorSubtract(engine.Softplus(z), engine.TensorMultiply(z, target)), validMap);
            var bceMean = engine.TensorMultiplyScalar(engine.ReduceSum(bce, all, false), ops.FromDouble(1.0 / Math.Max(1.0, validCount * outputs)));
            // dice_loss: per mask, 1 − (2·Σ p·t + 1) / (Σ p + Σ t + 1) over the valid cells, averaged over the masks.
            var probability = engine.TensorMultiply(engine.TensorSigmoid(z), validMap);
            var maskedTarget = engine.TensorMultiply(target, validMap);
            var spatial = new[] { 2, 3 };
            var numerator = engine.TensorAddScalar(engine.TensorMultiplyScalar(
                engine.ReduceSum(engine.TensorMultiply(probability, maskedTarget), spatial, false), ops.FromDouble(2)), ops.One);
            var denominator = engine.TensorAddScalar(engine.TensorAdd(engine.ReduceSum(probability, spatial, false),
                engine.ReduceSum(maskedTarget, spatial, false)), ops.One);
            var dice = engine.ReduceMean(engine.ScalarMinusTensor(ops.One, engine.TensorDivide(numerator, denominator)), new[] { 0, 1 }, false);
            var term = engine.TensorAdd(
                engine.TensorMultiplyScalar(engine.Reshape(bceMean, new[] { 1 }), ops.FromDouble(o.BceWeight / passes)),
                engine.TensorMultiplyScalar(engine.Reshape(dice, new[] { 1 }), ops.FromDouble(o.DiceWeight / passes)));
            loss = loss is null ? term : engine.TensorAdd(loss, term);

            previousStudent = studentLogits.Contiguous().Cast<double>().ToArray();
            previousTeacher = teacherLogits.Contiguous().Cast<double>().ToArray();
            previousIou = teacherIou.Contiguous().Cast<double>().ToArray();
        }
        return loss ?? throw new InvalidOperationException("No decoding pass ran.");
    }

    /// <summary>
    /// <c>sample_point_in_mask</c>: points drawn uniformly from the cells where the student's and the teacher's
    /// thresholded masks (the teacher's highest-IoU mask when there are several) disagree, labelled 1 where only the
    /// teacher's mask is on and 0 where only the student's is; ignored points (label −2) when fewer than ten cells per
    /// point disagree. Coordinates are in the encoder frame.
    /// </summary>
    private IEnumerable<(double X, double Y, double Label)> DisagreementPoints(
        double[] student, double[] teacher, double[] teacherIou, double[] valid, int outputs, int side, int size)
    {
        int plane = 0;
        if (outputs > 1)
            for (int m = 1; m < outputs; m++)
                if (teacherIou[m] > teacherIou[plane]) plane = m;
        int area = side * side, offset = plane * area;
        var disagreement = new List<(int Cell, double Label)>();
        for (int i = 0; i < area; i++)
        {
            bool s = student[offset + i] > 0 && valid[i] > 0, t = teacher[offset + i] > 0 && valid[i] > 0;
            if (s != t) disagreement.Add((i, t ? 1.0 : 0.0));
        }
        int count = _options.PointsPerRefinement;
        var points = new List<(double X, double Y, double Label)>(count);
        if (disagreement.Count < count * 10)
        {
            for (int k = 0; k < count; k++) points.Add((0, 0, -2));
            return points;
        }
        for (int k = 0; k < count; k++)
        {
            var (cell, label) = disagreement[_random.Next(disagreement.Count)];
            points.Add(((double)(cell % side) / side * size, (double)(cell / side) / side * size, label));
        }
        return points;
    }
}

using AiDotNet.Helpers;
using AiDotNet.Solvers.Assignment;
using AiDotNet.Training;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>The objects of one image: boxes (cx, cy, w, h) in 0..1 of the network's input, each with the queries that name it.</summary>
internal sealed record OwlTarget(double[][] Boxes, int[][] Queries);

/// <summary>
/// The loss OWL-ViT and OWLv2 train with, as the official code computes it on one image: each object is matched to one
/// prediction by the Hungarian algorithm; then a sigmoid focal loss over every prediction's scores, divided by the number of
/// names, and the L1 distance of the box corners and one minus the GIoU of the matched boxes, divided by the number of
/// objects. All weights are 1.
/// </summary>
/// <remarks>With an objectness head, its sigmoid learns the best class score of each token by cross-entropy, averaged over the
/// tokens. Minderer et al. 2023 (section 3.2) state the target, not the form of this term.</remarks>
internal static class OwlLoss<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    public static Tensor<T> Compute(IEngine engine, OwlOutput<T> output, OwlTarget target, double alpha, double gamma,
        IDictionary<string, double>? terms = null)
    {
        int tokens = output.Logits.Shape[1], queries = output.Logits.Shape[2], objects = target.Boxes.Length;
        if (output.Logits.Shape[0] != 1) throw new ArgumentException("The loss reads one image.", nameof(output));
        if (objects > tokens) throw new ArgumentException($"The image has {objects} objects; the model predicts {tokens} boxes.", nameof(target));
        var logits = engine.Reshape(output.Logits, new[] { tokens, queries });
        var boxes = engine.Reshape(output.Boxes, new[] { tokens, 4 });

        Tensor<T> labels, total;
        Tensor<T>? l1 = null, giou = null;
        if (objects == 0)
        {
            labels = new Tensor<T>(new[] { tokens, queries });
        }
        else
        {
            // One row per object: its box, then a one for each query that names it.
            int width = 4 + queries;
            var rows = new double[objects * width];
            var gold = new double[objects * 4];
            for (int i = 0; i < objects; i++)
            {
                for (int k = 0; k < 4; k++) rows[i * width + k] = gold[i * 4 + k] = target.Boxes[i][k];
                foreach (int q in target.Queries[i]) rows[i * width + 4 + q] = 1.0;
            }
            var supervision = new Tensor<double>(rows, new[] { objects, width }).Cast<T>();
            var matched = Match(logits, boxes, supervision, tokens, queries, objects, alpha, gamma);
            labels = Labels(matched, supervision, tokens, queries, objects);
            var predicted = GroundingDinoLoss<T>.Corners(engine, engine.TensorEmbeddingLookupFromFloatIndices(boxes, matched));
            var actual = GroundingDinoLoss<T>.Corners(engine, new Tensor<double>(gold, new[] { objects, 4 }).Cast<T>());
            var perObject = NumOps.FromDouble(1.0 / objects);
            l1 = engine.TensorMultiplyScalar(engine.ReduceSum(engine.TensorAbs(engine.TensorSubtract(predicted, actual)), null), perObject);
            giou = engine.TensorMultiplyScalar(engine.ReduceSum(GroundingDinoLoss<T>.OneMinusGeneralizedIoU(engine, predicted, actual), null), perObject);
        }
        int names = target.Queries.Sum(q => q.Length);
        var classLoss = engine.TensorMultiplyScalar(
            engine.ReduceSum(GroundingDinoLoss<T>.SigmoidFocal(engine, logits, labels, alpha, gamma), null), NumOps.FromDouble(1.0 / Math.Max(1, names)));
        total = classLoss;
        if (l1 is not null && giou is not null) total = engine.TensorAdd(total, engine.TensorAdd(l1, giou));

        Tensor<T>? objectnessLoss = null;
        if (output.Objectness is not null)
        {
            var x = engine.Reshape(output.Objectness, new[] { tokens });
            var y = BestScore(logits, tokens, queries);
            // Cross-entropy with logits: softplus(x) - x y.
            objectnessLoss = engine.TensorMultiplyScalar(engine.ReduceSum(
                engine.TensorSubtract(engine.Softplus(x), engine.TensorMultiply(x, y)), null), NumOps.FromDouble(1.0 / tokens));
            total = engine.TensorAdd(total, objectnessLoss);
        }
        if (terms is not null)
        {
            terms["loss_class"] = NumOps.ToDouble(classLoss[0]);
            terms["loss_bbox"] = l1 is null ? 0.0 : NumOps.ToDouble(l1[0]);
            terms["loss_giou"] = giou is null ? 0.0 : NumOps.ToDouble(giou[0]);
            if (objectnessLoss is not null) terms["loss_objectness"] = NumOps.ToDouble(objectnessLoss[0]);
        }
        return total;
    }

    // Each node below recomputes on every replay of a compiled step and holds only sizes.

    /// <summary>The prediction matched to each object, <c>[objects]</c>.</summary>
    private static Tensor<T> Match(Tensor<T> logits, Tensor<T> boxes, Tensor<T> supervision, int tokens, int queries, int objects,
        double alpha, double gamma)
        => CompiledStepHostValue<T>.Compute("OwlMatch", new[] { logits, boxes, supervision }, new[] { objects }, (inputs, destination) =>
        {
            var x = inputs[0].Contiguous().Cast<double>().ToArray();
            var b = inputs[1].Contiguous().Cast<double>().ToArray();
            var s = inputs[2].Contiguous().Cast<double>().ToArray();
            int width = 4 + queries;
            var cost = new Matrix<double>(tokens, objects);
            var values = cost.AsWritableSpan();
            for (int t = 0; t < tokens; t++)
            {
                var box = new[] { b[t * 4], b[t * 4 + 1], b[t * 4 + 2], b[t * 4 + 3] };
                for (int i = 0; i < objects; i++)
                {
                    int row = i * width;
                    var gold = new[] { s[row], s[row + 1], s[row + 2], s[row + 3] };
                    double c = 0;
                    for (int q = 0; q < queries; q++)
                        if (s[row + 4 + q] > 0.5) c += ClassCost(x[t * queries + q], alpha, gamma);
                    for (int k = 0; k < 4; k++) c += Math.Abs(box[k] - gold[k]);
                    c -= GroundingDinoHostMatcher.GeneralizedIoU(box, gold);
                    values[t * objects + i] = double.IsNaN(c) || double.IsInfinity(c) ? double.MaxValue : c;
                }
            }
            var assignment = new LinearAssignmentSolver<double>().Solve(cost).AsSpan();
            var tokenOf = new double[objects];
            for (int t = 0; t < tokens; t++)
                if (assignment[t] >= 0) tokenOf[assignment[t]] = t;
            Write(tokenOf, destination);
        });

    /// <summary>The focal loss of calling the query present less that of calling it absent.</summary>
    private static double ClassCost(double logit, double alpha, double gamma)
    {
        double p = 1.0 / (1.0 + Math.Exp(-logit)), notP = 1.0 / (1.0 + Math.Exp(logit));
        double softplus = Math.Max(logit, 0) + Math.Log(1.0 + Math.Exp(-Math.Abs(logit)));       // -log(1 - p)
        return alpha * Math.Pow(notP, gamma) * (softplus - logit) - (1.0 - alpha) * Math.Pow(p, gamma) * softplus;
    }

    /// <summary>The label of every prediction for every query <c>[tokens, queries]</c>: its object's names, else zeros.</summary>
    private static Tensor<T> Labels(Tensor<T> matched, Tensor<T> supervision, int tokens, int queries, int objects)
        => CompiledStepHostValue<T>.Compute("OwlLabels", new[] { matched, supervision }, new[] { tokens, queries }, (inputs, destination) =>
        {
            var token = inputs[0].Contiguous().Cast<double>().ToArray();
            var s = inputs[1].Contiguous().Cast<double>().ToArray();
            var labels = new double[tokens * queries];
            for (int i = 0; i < objects; i++)
                Array.Copy(s, i * (4 + queries) + 4, labels, (int)token[i] * queries, queries);
            Write(labels, destination);
        });

    /// <summary>The sigmoid of each prediction's best logit, <c>[tokens]</c>, without a gradient.</summary>
    private static Tensor<T> BestScore(Tensor<T> logits, int tokens, int queries)
        => CompiledStepHostValue<T>.Compute("OwlBestScore", new[] { logits }, new[] { tokens }, (inputs, destination) =>
        {
            var x = inputs[0].Contiguous().Cast<double>().ToArray();
            var best = new double[tokens];
            for (int t = 0; t < tokens; t++)
            {
                double max = double.NegativeInfinity;
                for (int q = 0; q < queries; q++) max = Math.Max(max, x[t * queries + q]);
                best[t] = 1.0 / (1.0 + Math.Exp(-max));
            }
            Write(best, destination);
        });

    private static void Write(double[] values, Tensor<T> destination)
        => new Tensor<double>(values, destination.Shape.ToArray()).Cast<T>().AsSpan().CopyTo(destination.AsWritableSpan());
}

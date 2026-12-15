using AiDotNet.Interfaces;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.SelfSupervisedLearning.Losses;

/// <summary>
/// Normalized Temperature-scaled Cross Entropy Loss (NT-Xent) for contrastive learning.
/// </summary>
/// <typeparam name="T">The numeric type used for computations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> NT-Xent is the loss function used in SimCLR. It encourages
/// representations of augmented views of the same image to be similar, while pushing apart
/// representations of different images.</para>
///
/// <para><b>How it works:</b></para>
/// <list type="number">
/// <item>For each image, create two augmented views (positive pair)</item>
/// <item>Compute similarity between all pairs in the batch</item>
/// <item>For each anchor, its positive pair should have highest similarity</item>
/// <item>All other samples in the batch serve as negatives</item>
/// </list>
///
/// <para><b>Loss formula:</b></para>
/// <code>
/// L = -log( exp(sim(z_i, z_j) / τ) / Σ_k exp(sim(z_i, z_k) / τ) )
/// </code>
/// <para>Where τ (tau) is the temperature parameter.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Optimization)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("A Simple Framework for Contrastive Learning of Visual Representations", "https://arxiv.org/abs/2002.05709", Year = 2020, Authors = "Ting Chen, Simon Kornblith, Mohammad Norouzi, Geoffrey Hinton")]
public class NTXentLoss<T> : ContrastiveLossBase<T>
{


    // Engine and NumOps come from ContrastiveLossBase; redeclaring them here shadows the base
    // members rather than adding anything.

    private readonly double _temperature;
    private readonly bool _normalize;

    /// <summary>
    /// Gets the temperature parameter.
    /// </summary>
    public double Temperature => _temperature;

    /// <summary>
    /// Initializes a new instance of the NTXentLoss class.
    /// </summary>
    /// <param name="temperature">Temperature scaling parameter (default: 0.1).</param>
    /// <param name="normalize">Whether to L2-normalize embeddings (default: true).</param>
    public NTXentLoss(double temperature = 0.1, bool normalize = true)
    {
        if (temperature <= 0)
            throw new ArgumentOutOfRangeException(nameof(temperature), "Temperature must be positive");

        _temperature = temperature;
        _normalize = normalize;
    }

    /// <summary>
    /// Computes the NT-Xent loss for a batch of positive pairs.
    /// </summary>
    /// <param name="z1">First view embeddings [batch_size, embedding_dim].</param>
    /// <param name="z2">Second view embeddings [batch_size, embedding_dim].</param>
    /// <returns>The computed loss value.</returns>
    /// <remarks>
    /// Differentiable NT-Xent (Chen et al. 2020). The 2N x 2N similarity matrix is built with
    /// IEngine ops; self-similarities are removed by adding a large negative constant on the
    /// diagonal (masking by indexing would sever the tape), and the positive for anchor i is its
    /// augmented partner at i +/- N.
    /// </remarks>
    public override Tensor<T> ComputeLoss(Tensor<T> z1, Tensor<T> z2)
    {
        // Shapes, not just ranks: the engine broadcasts, so a [8, 1] against a [8, 768] returns a
        // finite loss computed against the wrong target instead of failing.
        ContrastiveTapeOps<T>.RequireMatchingRank2(
            z1, z2, "NT-Xent", nameof(z1), nameof(z2));

        if (z1 is null) throw new ArgumentNullException(nameof(z1));
        if (z2 is null) throw new ArgumentNullException(nameof(z2));

        int n = z1.Shape[0];
        var a = _normalize ? ObjectiveOps.L2NormalizeRows(z1) : z1;
        var b = _normalize ? ObjectiveOps.L2NormalizeRows(z2) : z2;

        var combined = Concatenate(a, b);                             // [2N, D]
        var logits = ObjectiveOps.SimilarityMatrix(combined, combined, _temperature, normalize: false);

        // Remove self-comparisons without indexing: -inf on the diagonal via a constant mask.
        var negInf = ObjectiveOps.Identity<T>(2 * n);
        logits = Engine.TensorAdd(
            logits, Engine.TensorMultiplyScalar(negInf, NumOps.FromDouble(-1e9)));

        var logProbs = ObjectiveOps.LogSoftmax(logits, axis: 1);

        // Positive of anchor i is i+N (and i-N for the second half): a constant permutation mask.
        var positive = PartnerMask(n);

        var picked = Engine.ReduceSum(Engine.TensorMultiply(logProbs, positive), null, keepDims: false);
        return Engine.TensorNegate(
            Engine.TensorDivideScalar(picked, NumOps.FromDouble(2 * n)));
    }

    /// <summary>
    /// Computes the NT-Xent loss and returns gradients.
    /// </summary>
    /// <param name="z1">First view embeddings.</param>
    /// <param name="z2">Second view embeddings.</param>
    /// <returns>Loss value and gradients for both views.</returns>
    public (T loss, Tensor<T> gradZ1, Tensor<T> gradZ2) ComputeLossWithGradients(Tensor<T> z1, Tensor<T> z2)
    {
        var batchSize = z1.Shape[0];
        var dim = z1.Shape[1];

        // Forward pass
        var z1Norm = _normalize ? L2Normalize(z1) : z1;
        var z2Norm = _normalize ? L2Normalize(z2) : z2;

        var combined = Concatenate(z1Norm, z2Norm);
        var similarity = ComputeSimilarityMatrix(combined);
        var tempScaled = ScaleByTemperature(similarity);

        // Compute loss and gradients
        var (loss, gradCombined) = ComputeContrastiveLossWithGrad(tempScaled, batchSize, combined);

        // Split gradients back
        var gradZ1 = Engine.TensorSlice(gradCombined, new[] { 0, 0 }, new[] { batchSize, dim });
        var gradZ2 = Engine.TensorSlice(gradCombined, new[] { batchSize, 0 }, new[] { batchSize, dim });

        // The gradients above are with respect to the normalized embeddings; chain through the L2 normalization
        // so the result is dLoss/dz for the tensors the caller passed.
        if (_normalize)
        {
            gradZ1 = ObjectiveOps.L2NormalizeRowsBackward(z1, gradZ1, 1e-8);
            gradZ2 = ObjectiveOps.L2NormalizeRowsBackward(z2, gradZ2, 1e-8);
        }

        return (loss, gradZ1, gradZ2);
    }

    /// <summary>
    /// Constant [2n, 2n] mask with a one at (i, i + n) and (i + n, i): the augmented partner of each anchor.
    /// </summary>
    private Tensor<T> PartnerMask(int n)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var eye = Engine.TensorEye<T>(n);
        var zeros = new Tensor<T>(new[] { n, n });
        var top = Engine.TensorConcatenate(new[] { zeros, eye }, 1);
        var bottom = Engine.TensorConcatenate(new[] { eye, zeros }, 1);
        return Engine.TensorConcatenate(new[] { top, bottom }, 0);
    }

    private Tensor<T> L2Normalize(Tensor<T> tensor)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        // x / sqrt(sum(x^2) + 1e-8) per row
        var sumSquared = Engine.ReduceSum(Engine.TensorSquare(tensor), new[] { 1 }, keepDims: true);
        var norm = Engine.TensorSqrt(Engine.TensorAddScalar(sumSquared, ObjectiveOps.Epsilon<T>(1e-8)));
        return Engine.TensorDivide(tensor, norm);
    }

    /// <summary>Stacks two <c>[N, D]</c> view embeddings into the <c>[2N, D]</c> batch NT-Xent scores.</summary>
    /// <remarks>
    /// One name for the operation across this file. Both <c>IEngine.Concat</c> and
    /// <c>IEngine.TensorConcatenate</c> are declared and do this, and ComputeLoss used to call the
    /// former while this helper called the latter -- the same op under two names, one of which is the
    /// idiom in the rest of the codebase.
    /// </remarks>
    private Tensor<T> Concatenate(Tensor<T> a, Tensor<T> b)
    {
        return AiDotNetEngine.Current.TensorConcatenate(new[] { a, b }, 0);
    }

    private Tensor<T> ComputeSimilarityMatrix(Tensor<T> embeddings)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        // sim[i, j] = e_i . e_j
        return Engine.TensorMatMul(embeddings, Engine.TensorTranspose(embeddings));
    }

    private Tensor<T> ScaleByTemperature(Tensor<T> similarity)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var invTemp = NumOps.FromDouble(1.0 / _temperature);
        return Engine.TensorMultiplyScalar(similarity, invTemp);
    }

    private (T loss, Tensor<T> grad) ComputeContrastiveLossWithGrad(
        Tensor<T> similarity, int batchSize, Tensor<T> embeddings)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var n = similarity.Shape[0];
        var zeros = new Tensor<T>(new[] { n, n });

        // Self-comparisons (the diagonal) take no part: they are selected to MinValue so they
        // never win the row max, and their softmax weight is selected to zero below.
        var self = Engine.TensorEye<T>(n);
        var positive = PartnerMask(batchSize);
        var others = Engine.TensorWhere(self, Engine.TensorAddScalar(zeros, NumOps.MinValue), similarity);

        // Softmax over j != i, with the row max subtracted for stability
        var maxVal = Engine.ReduceMax(others, new[] { 1 }, keepDims: true);
        var expVals = Engine.TensorWhere(self, zeros, Engine.TensorExp(Engine.TensorSubtract(others, maxVal)));
        var sumExp = Engine.ReduceSum(expVals, new[] { 1 }, keepDims: true);

        // Loss_i = logsumexp_{j != i} - sim[i, positive(i)]
        var logSumExp = Engine.TensorAdd(maxVal, Engine.TensorLog(sumExp));
        var positiveSim = Engine.ReduceSum(
            Engine.TensorWhere(positive, similarity, zeros), new[] { 1 }, keepDims: true);
        T totalLoss = Engine.TensorSum(Engine.TensorSubtract(logSumExp, positiveSim));

        // dL/dS_ij = (p_ij - [j == positive(i)]) / (tau * n) for j != i (the loss is the mean over the n rows).
        // S = E E^T, so every embedding receives the row term AND the column term: dL/dE = (G + G^T) E.
        var prob = Engine.TensorDivide(expVals, sumExp);
        var gradWeight = Engine.TensorWhere(self, zeros, Engine.TensorSubtract(prob, positive));
        var symmetric = Engine.TensorAdd(gradWeight, Engine.TensorTranspose(gradWeight));
        var grad = Engine.TensorMatMul(
            Engine.TensorMultiplyScalar(symmetric, NumOps.FromDouble(1.0 / (_temperature * n))), embeddings);

        return (NumOps.Divide(totalLoss, NumOps.FromDouble(n)), grad);
    }

    /// <summary>Row-wise L2 normalization on the tape.</summary>

    /// <summary>
    /// Constant additive mask that removes each anchor's similarity with itself.
    /// </summary>
    /// <remarks>
    /// Constant DATA, so building it by index costs no gradient. Finite rather than negative
    /// infinity: inf - inf is NaN, which a fully-masked row would produce.
    /// </remarks>

    /// <summary>
    /// Constant one-hot selector picking each anchor's positive partner: row i selects column
    /// <c>i + batchSize</c> for the first view and <c>i - batchSize</c> for the second.
    /// </summary>
}

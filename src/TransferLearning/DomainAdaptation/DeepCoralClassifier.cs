using AiDotNet.AnomalyDetection;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.TransferLearning.DomainAdaptation;

/// <summary>
/// Deep CORAL: a classifier trained with the CORAL loss, which aligns the second-order statistics (covariances) of
/// the source and target activations of its last layer.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Implements Sun and Saenko (2016). The training objective is
/// <c>l = l_class + lambda * l_CORAL</c> with
/// <c>l_CORAL = 1 / (4 d^2) * ||C_S - C_T||_F^2</c>, where C_S and C_T are the covariance matrices of the d-dimensional
/// last-layer activations (the logits) of a source and a target mini-batch,
/// <c>C = 1 / (n - 1) * (D^T D - 1 / n * (1^T D)^T (1^T D))</c>. The gradients are the paper's equations (3) and (4):
/// <c>dl/dD_S = 1 / (d^2 (n_S - 1)) * (D_S - mean(D_S))(C_S - C_T)</c> and the negated target counterpart. The
/// feature extractor uses ReLU units and training uses SGD with momentum.
/// </para>
/// <para>
/// Target-domain samples are supplied with <see cref="DomainAdaptationClassifierBase{T}.TrainWithTargetDomain"/> or
/// <see cref="DomainAdaptationClassifierBase{T}.SetTargetDomainData"/>; see <see cref="IDomainAdaptiveClassifier{T}"/>.
/// </para>
/// <para><b>For Beginners:</b> Besides classifying the labeled examples correctly, the network is asked to make the
/// spread and correlations of its outputs on target data match those on source data, which removes much of the
/// difference between the domains.</para>
/// </remarks>
/// <example>
/// <code>
/// var model = new DeepCoralClassifier&lt;double&gt;(new DeepCoralClassifierOptions&lt;double&gt; { Seed = 1 });
/// model.SetTargetDomainData(unlabeledTargetFeatures);
/// model.Train(sourceFeatures, sourceLabels);
/// Vector&lt;double&gt; targetPredictions = model.Predict(unlabeledTargetFeatures);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Deep CORAL: Correlation Alignment for Deep Domain Adaptation", "https://arxiv.org/abs/1607.01719", Year = 2016,
    Authors = "Baochen Sun, Kate Saenko")]
public partial class DeepCoralClassifier<T> : DomainAdaptationClassifierBase<T>
{
    /// <summary>Creates a Deep CORAL classifier.</summary>
    /// <param name="options">The options; the paper's defaults are used when <c>null</c>.</param>
    public DeepCoralClassifier(DeepCoralClassifierOptions<T>? options = null)
        : base(options ?? new DeepCoralClassifierOptions<T>())
    {
    }

    /// <inheritdoc />
    /// <remarks>The alignment statistic is computed over pairs of rows, so a batch needs at least two.</remarks>
    protected override int MinimumAlignmentSamples => 2;

    /// <inheritdoc/>
    public override string AdaptationMethod => "Deep CORAL (correlation alignment loss)";

    /// <summary>
    /// Computes the CORAL loss 1 / (4 d^2) ||C_S - C_T||_F^2 between the logits of two sample sets.
    /// </summary>
    /// <param name="sourceInputs">Source samples (at least two).</param>
    /// <param name="targetInputs">Target samples (at least two).</param>
    /// <returns>The CORAL loss of the trained network's last layer.</returns>
    public T ComputeCoralLoss(Matrix<T> sourceInputs, Matrix<T> targetInputs)
        => CoralLoss(ComputeLogits(sourceInputs), ComputeLogits(targetInputs));

    /// <inheritdoc/>
    protected override Tensor<T> ActivateHidden(Tensor<T> preActivation) => Engine.TensorReLU(preActivation);

    /// <inheritdoc/>
    protected override Tensor<T> ActivateHiddenDerivative(Tensor<T> preActivation, Tensor<T> activation)
        => Engine.TensorGreaterThan(preActivation, NumOps.Zero);

    /// <inheritdoc/>
    protected override DomainAlignmentGradients<T> ComputeAlignmentGradients(
        Tensor<T> sourceHidden, Tensor<T> sourceOutput, Tensor<T> targetHidden, Tensor<T> targetOutput,
        double progress, double learningRate)
    {
        if (sourceOutput.Shape[0] < 2 || targetOutput.Shape[0] < 2)
        {
            // A covariance needs two samples; a single-sample batch contributes no alignment gradient.
            return new DomainAlignmentGradients<T>(null, null, null, null);
        }

        var engine = Engine;
        T lambda = NumOps.FromDouble(AdaptationOptions.AdaptationWeight);
        var (sourceGrad, targetGrad) = CoralGradients(sourceOutput, targetOutput);
        return new DomainAlignmentGradients<T>(
            null, engine.TensorMultiplyScalar(sourceGrad, lambda), null, engine.TensorMultiplyScalar(targetGrad, lambda));
    }

    /// <summary>The CORAL loss 1 / (4 d^2) ||C_S - C_T||_F^2 of two activation sets (Sun and Saenko 2016, Eq. 1).</summary>
    /// <param name="source">Source activations D_S, one row per sample (at least two).</param>
    /// <param name="target">Target activations D_T, one row per sample (at least two).</param>
    /// <returns>The loss.</returns>
    internal static T CoralLoss(Tensor<T> source, Tensor<T> target)
    {
        if (source.Shape[0] < 2 || target.Shape[0] < 2)
            throw new ArgumentException("The CORAL loss needs at least two samples per domain.");
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        int d = source.Shape[1];
        var difference = engine.TensorSubtract(Covariance(source).Covariance, Covariance(target).Covariance);
        return numOps.Divide(engine.TensorSum(engine.TensorSquare(difference)), numOps.FromDouble(4.0 * d * d));
    }

    /// <summary>
    /// The gradients of <see cref="CoralLoss"/> (Sun and Saenko 2016, Eqs. 3 and 4):
    /// dl/dD_S = 1 / (d^2 (n_S - 1)) (D_S - mean(D_S)) (C_S - C_T) and
    /// dl/dD_T = -1 / (d^2 (n_T - 1)) (D_T - mean(D_T)) (C_S - C_T).
    /// </summary>
    /// <param name="source">Source activations D_S.</param>
    /// <param name="target">Target activations D_T.</param>
    /// <returns>The two gradients, shaped like their inputs.</returns>
    internal static (Tensor<T> Source, Tensor<T> Target) CoralGradients(Tensor<T> source, Tensor<T> target)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        int sourceRows = source.Shape[0];
        int targetRows = target.Shape[0];
        int d = source.Shape[1];
        var (sourceCov, sourceCentered) = Covariance(source);
        var (targetCov, targetCentered) = Covariance(target);
        var difference = engine.TensorSubtract(sourceCov, targetCov);
        var sourceGrad = engine.TensorMultiplyScalar(engine.TensorMatMul(sourceCentered, difference),
            numOps.FromDouble(1.0 / ((double)d * d * (sourceRows - 1))));
        var targetGrad = engine.TensorMultiplyScalar(engine.TensorMatMul(targetCentered, difference),
            numOps.FromDouble(-1.0 / ((double)d * d * (targetRows - 1))));
        return (sourceGrad, targetGrad);
    }

    // C = 1 / (n - 1) (D - mean)^T (D - mean), together with the centered activations.
    private static (Tensor<T> Covariance, Tensor<T> Centered) Covariance(Tensor<T> activations)
    {
        var engine = AiDotNetEngine.Current;
        int rows = activations.Shape[0];
        var mean = engine.ReduceMean(activations, new[] { 0 }, false);
        var centered = AnomalyTensorOps.SubtractRow(activations, mean);
        var covariance = engine.TensorDivideScalar(
            engine.TensorMatMul(engine.TensorTranspose(centered), centered),
            MathHelper.GetNumericOperations<T>().FromDouble(rows - 1));
        return (covariance, centered);
    }
}

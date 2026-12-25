using AiDotNet.AnomalyDetection;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.TransferLearning.DomainAdaptation;

/// <summary>
/// Domain-Adversarial Neural Network (DANN): a classifier whose features are trained, through a gradient reversal
/// layer, to defeat a domain classifier while predicting the source labels.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Implements the shallow DANN of Ganin et al. (2016), Algorithm 1: a sigmoid hidden layer G_f, a softmax label
/// predictor G_y and a logistic domain regressor G_d(h) = sigm(u^T h + z) on the hidden layer. Each step:
/// </para>
/// <list type="number">
/// <item><description>the label predictor and feature extractor descend the source cross-entropy;</description></item>
/// <item><description>the domain regressor descends the domain cross-entropy over the source (domain 0) and target
/// (domain 1) samples, scaled by lambda;</description></item>
/// <item><description>the feature extractor receives the domain gradient multiplied by -lambda (the gradient
/// reversal layer), so it ascends the domain loss and learns domain-invariant features.</description></item>
/// </list>
/// <para>
/// lambda follows lambda_p = 2 / (1 + exp(-gamma p)) - 1 (times <see cref="DomainAdaptationClassifierOptions{T}.AdaptationWeight"/>)
/// and the learning rate follows mu_p = mu_0 / (1 + alpha p)^beta, p rising linearly from 0 to 1 over training.
/// </para>
/// <para>
/// Target-domain samples are supplied with <see cref="DomainAdaptationClassifierBase{T}.TrainWithTargetDomain"/> or
/// <see cref="DomainAdaptationClassifierBase{T}.SetTargetDomainData"/>; see <see cref="IDomainAdaptiveClassifier{T}"/>.
/// </para>
/// <para><b>For Beginners:</b> Two parts of the network play a game. A "domain detector" tries to tell whether a
/// feature vector came from the source or the target data, and the feature extractor is rewarded for fooling it.
/// When the detector can no longer tell, the features look the same in both domains, so the source labels transfer.</para>
/// </remarks>
/// <example>
/// <code>
/// var model = new DomainAdversarialNeuralNetwork&lt;double&gt;(new DomainAdversarialNeuralNetworkOptions&lt;double&gt; { Seed = 1 });
/// model.TrainWithTargetDomain(sourceFeatures, sourceLabels, unlabeledTargetFeatures);
/// Vector&lt;double&gt; targetPredictions = model.Predict(unlabeledTargetFeatures);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Domain-Adversarial Training of Neural Networks", "https://jmlr.org/papers/v17/15-239.html", Year = 2016,
    Authors = "Yaroslav Ganin, Evgeniya Ustinova, Hana Ajakan, Pascal Germain, Hugo Larochelle, Francois Laviolette, Mario Marchand, Victor Lempitsky")]
public partial class DomainAdversarialNeuralNetwork<T> : DomainAdaptationClassifierBase<T>
{
    [FittedParameter]
    private Tensor<T>? _domainWeights;

    [FittedParameter]
    private Tensor<T>? _domainBias;

    [Scratch]
    private Tensor<T>? _domainWeightsVelocity;

    [Scratch]
    private Tensor<T>? _domainBiasVelocity;

    /// <summary>Creates a DANN classifier.</summary>
    /// <param name="options">The options; the paper's defaults are used when <c>null</c>.</param>
    public DomainAdversarialNeuralNetwork(DomainAdversarialNeuralNetworkOptions<T>? options = null)
        : base(options ?? new DomainAdversarialNeuralNetworkOptions<T>())
    {
        var dann = DannOptions;
        if (!(dann.LambdaScheduleGamma >= 0) || double.IsInfinity(dann.LambdaScheduleGamma))
            throw new ArgumentOutOfRangeException(nameof(options), "LambdaScheduleGamma must be a non-negative, finite number.");
        if (!(dann.LearningRateDecayAlpha >= 0) || double.IsInfinity(dann.LearningRateDecayAlpha))
            throw new ArgumentOutOfRangeException(nameof(options), "LearningRateDecayAlpha must be a non-negative, finite number.");
        if (!(dann.LearningRateDecayBeta >= 0) || double.IsInfinity(dann.LearningRateDecayBeta))
            throw new ArgumentOutOfRangeException(nameof(options), "LearningRateDecayBeta must be a non-negative, finite number.");
    }

    private DomainAdversarialNeuralNetworkOptions<T> DannOptions => (DomainAdversarialNeuralNetworkOptions<T>)Options;

    /// <inheritdoc/>
    public override string AdaptationMethod => "DANN (gradient reversal)";

    /// <summary>
    /// Gets the domain regressor's probability that each sample comes from the target domain.
    /// </summary>
    /// <param name="inputs">Samples, one per row.</param>
    /// <returns>One probability per sample.</returns>
    /// <exception cref="InvalidOperationException">The model was not trained with target-domain data.</exception>
    public Vector<T> PredictDomainProbabilities(Matrix<T> inputs)
    {
        // A later source-only Train replaces the feature extractor but keeps the old discriminator, whose weights
        // no longer describe these features (and may not even match their width).
        if (!IsDomainAdapted)
            throw new InvalidOperationException(
                "The domain regressor is only defined after training with target-domain data; this model's last " +
                "training run had none.");
        var hidden = Tensor<T>.FromMatrix(ExtractFeatures(inputs));
        return DomainProbabilities(hidden).ToVector();
    }

    /// <inheritdoc/>
    protected override Tensor<T> ActivateHidden(Tensor<T> preActivation) => Engine.TensorSigmoid(preActivation);

    /// <inheritdoc/>
    protected override Tensor<T> ActivateHiddenDerivative(Tensor<T> preActivation, Tensor<T> activation)
        => Engine.TensorSubtract(activation, Engine.TensorSquare(activation));

    /// <inheritdoc/>
    protected override double LearningRateAt(double progress)
        => AnnealedLearningRate(DannOptions.LearningRate, progress, DannOptions.LearningRateDecayAlpha, DannOptions.LearningRateDecayBeta);

    /// <inheritdoc/>
    protected override void InitializeAuxiliaryParameters(int hiddenUnits, int outputUnits, Random random)
    {
        _domainWeights = GlorotUniform(hiddenUnits, 1, random);
        _domainBias = new Tensor<T>(new[] { 1 });
        _domainWeightsVelocity = new Tensor<T>(new[] { hiddenUnits, 1 });
        _domainBiasVelocity = new Tensor<T>(new[] { 1 });
    }

    /// <inheritdoc/>
    protected override DomainAlignmentGradients<T> ComputeAlignmentGradients(
        Tensor<T> sourceHidden, Tensor<T> sourceOutput, Tensor<T> targetHidden, Tensor<T> targetOutput,
        double progress, double learningRate)
    {
        var domainWeights = _domainWeights ?? throw new InvalidOperationException("Domain regressor not initialized.");
        var domainBias = _domainBias ?? throw new InvalidOperationException("Domain regressor not initialized.");
        var engine = Engine;
        int sourceRows = sourceHidden.Shape[0];
        int targetRows = targetHidden.Shape[0];

        double lambda = DannOptions.AdaptationWeight * AdaptationFactor(progress, DannOptions.LambdaScheduleGamma);

        // Domain labels: 0 for source, 1 for target. The loss is the sum of the mean logistic loss of each domain
        // (Eq. 9), so d/dlogit = (d_hat - d) / n with n the rows of that row's own domain.
        var hidden = engine.TensorConcatenate(new[] { sourceHidden, targetHidden }, 0);
        var predicted = DomainProbabilities(hidden);
        var domainLabels = engine.TensorConcatenate(new[]
        {
            new Tensor<T>(new[] { sourceRows, 1 }),
            engine.TensorAddScalar(new Tensor<T>(new[] { targetRows, 1 }), NumOps.One)
        }, 0);
        var domainRows = engine.TensorConcatenate(new[]
        {
            engine.TensorAddScalar(new Tensor<T>(new[] { sourceRows, 1 }), NumOps.FromDouble(sourceRows)),
            engine.TensorAddScalar(new Tensor<T>(new[] { targetRows, 1 }), NumOps.FromDouble(targetRows))
        }, 0);
        var logitGrad = engine.TensorDivide(engine.TensorSubtract(predicted, domainLabels), domainRows);

        // Gradient reversal: the feature extractor receives -lambda times the domain loss gradient.
        var hiddenGrad = engine.TensorMultiplyScalar(
            engine.TensorMatMul(logitGrad, engine.TensorTranspose(domainWeights)), NumOps.FromDouble(-lambda));

        // The domain regressor descends its own loss with the same momentum as the other layers. The paper uses the
        // lambda schedule only for the feature extractor and a fixed lambda = 1 here, so that this classifier trains
        // as fast as the label predictor (Sec. 5.2.2).
        T momentum = NumOps.FromDouble(DannOptions.Momentum);
        T step = NumOps.FromDouble(learningRate);
        var weightsGrad = engine.TensorMatMul(engine.TensorTranspose(hidden), logitGrad);
        var biasGrad = engine.ReduceSum(logitGrad, new[] { 0 }, false);
        var weightsVelocity = _domainWeightsVelocity ?? throw new InvalidOperationException("Domain regressor not initialized.");
        var biasVelocity = _domainBiasVelocity ?? throw new InvalidOperationException("Domain regressor not initialized.");
        _domainWeightsVelocity = engine.TensorSubtract(
            engine.TensorMultiplyScalar(weightsVelocity, momentum), engine.TensorMultiplyScalar(weightsGrad, step));
        _domainBiasVelocity = engine.TensorSubtract(
            engine.TensorMultiplyScalar(biasVelocity, momentum), engine.TensorMultiplyScalar(biasGrad, step));
        _domainWeights = engine.TensorAdd(domainWeights, _domainWeightsVelocity);
        _domainBias = engine.TensorAdd(domainBias, _domainBiasVelocity);

        int hiddenUnits = sourceHidden.Shape[1];
        var sourceGrad = engine.TensorSlice(hiddenGrad, new[] { 0, 0 }, new[] { sourceRows, hiddenUnits });
        var targetGrad = engine.TensorSlice(hiddenGrad, new[] { sourceRows, 0 }, new[] { targetRows, hiddenUnits });
        return new DomainAlignmentGradients<T>(sourceGrad, null, targetGrad, null);
    }

    /// <summary>The adaptation factor schedule lambda_p = 2 / (1 + exp(-gamma p)) - 1 (Ganin et al. 2016, Sec. 5.2.2).</summary>
    /// <param name="progress">The training progress p in [0, 1].</param>
    /// <param name="gamma">The schedule's gamma.</param>
    /// <returns>lambda_p, rising from 0 at p = 0 toward 1.</returns>
    internal static double AdaptationFactor(double progress, double gamma) => 2.0 / (1.0 + Math.Exp(-gamma * progress)) - 1.0;

    /// <summary>The learning-rate annealing mu_p = mu_0 / (1 + alpha p)^beta (Ganin et al. 2016, Sec. 5.2.2).</summary>
    /// <param name="initial">mu_0.</param>
    /// <param name="progress">The training progress p in [0, 1].</param>
    /// <param name="alpha">The schedule's alpha.</param>
    /// <param name="beta">The schedule's beta.</param>
    /// <returns>mu_p.</returns>
    internal static double AnnealedLearningRate(double initial, double progress, double alpha, double beta)
        => initial / Math.Pow(1.0 + alpha * progress, beta);

    private Tensor<T> DomainProbabilities(Tensor<T> hidden)
    {
        var domainWeights = _domainWeights
            ?? throw new InvalidOperationException("The domain regressor exists only after training with target-domain data.");
        var domainBias = _domainBias
            ?? throw new InvalidOperationException("The domain regressor exists only after training with target-domain data.");
        var engine = Engine;
        var logits = engine.TensorAdd(engine.TensorMatMul(hidden, domainWeights),
            AnomalyTensorOps.BroadcastRow(domainBias, hidden.Shape[0]));
        return engine.TensorSigmoid(logits);
    }
}

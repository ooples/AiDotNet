using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration shared by the domain-adaptive classifiers (DANN, Deep CORAL and DAN).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Every domain-adaptive classifier is a feature extractor (one hidden layer) followed by a softmax label
/// predictor, trained with mini-batch stochastic gradient descent on the source cross-entropy plus a
/// domain-alignment term weighted by <see cref="AdaptationWeight"/>.
/// </para>
/// <para><b>For Beginners:</b> The hidden layer learns features, the output layer turns them into class
/// probabilities, and the adaptation weight controls how strongly training pushes source and target features to
/// look alike.</para>
/// </remarks>
public class DomainAdaptationClassifierOptions<T> : ClassifierOptions<T>
{
    /// <summary>Gets or sets the number of hidden units in the feature extractor.</summary>
    /// <value>Defaults to 32.</value>
    public int HiddenUnits { get; set; } = 32;

    /// <summary>Gets or sets the number of passes over the source training set.</summary>
    /// <value>Defaults to 100.</value>
    public int Epochs { get; set; } = 100;

    /// <summary>Gets or sets the number of source samples (and of target samples) per mini-batch.</summary>
    /// <value>Defaults to 32.</value>
    public int BatchSize { get; set; } = 32;

    /// <summary>Gets or sets the initial stochastic gradient descent step size.</summary>
    /// <value>Defaults to 0.01.</value>
    public double LearningRate { get; set; } = 0.01;

    /// <summary>Gets or sets the momentum coefficient of the gradient descent updates.</summary>
    /// <value>Defaults to 0.9.</value>
    public double Momentum { get; set; } = 0.9;

    /// <summary>Gets or sets the L2 weight decay applied to the weight matrices.</summary>
    /// <value>Defaults to 0.0005, the value used by the Deep CORAL and DAN experiments.</value>
    public double WeightDecay { get; set; } = 5e-4;

    /// <summary>Gets or sets the weight of the domain-alignment term relative to the classification loss.</summary>
    /// <value>Defaults to 1.0.</value>
    public double AdaptationWeight { get; set; } = 1.0;
}

/// <summary>
/// Configuration for <see cref="AiDotNet.TransferLearning.DomainAdaptation.DomainAdversarialNeuralNetwork{T}"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Defaults follow Ganin et al. (2016), "Domain-Adversarial Training of Neural Networks", JMLR 17: SGD with 0.9 momentum, the
/// adaptation factor schedule lambda_p = 2 / (1 + exp(-gamma p)) - 1 with gamma = 10, and the learning-rate
/// annealing mu_p = mu_0 / (1 + alpha p)^beta with alpha = 10 and beta = 0.75, where p goes linearly from 0 to 1
/// over training.
/// </para>
/// </remarks>
[PaperDefault(nameof(Momentum), 0.9, Source = "Ganin et al. 2016, Sec. 5.2.2: stochastic gradient descent with 0.9 momentum")]
public class DomainAdversarialNeuralNetworkOptions<T> : DomainAdaptationClassifierOptions<T>
{
    /// <summary>Creates the options with the paper's defaults.</summary>
    public DomainAdversarialNeuralNetworkOptions()
    {
        Momentum = 0.9;
        WeightDecay = 0.0;
    }

    /// <summary>Gets or sets gamma in the adaptation factor schedule lambda_p = 2 / (1 + exp(-gamma p)) - 1.</summary>
    /// <value>Defaults to 10.</value>
    [PaperDefault(10.0, Source = "Ganin et al. 2016, Sec. 5.2.2: lambda_p = 2 / (1 + exp(-gamma p)) - 1 with gamma = 10")]
    public double LambdaScheduleGamma { get; set; } = 10.0;

    /// <summary>Gets or sets alpha in the learning-rate annealing mu_p = mu_0 / (1 + alpha p)^beta.</summary>
    /// <value>Defaults to 10.</value>
    [PaperDefault(10.0, Source = "Ganin et al. 2016, Sec. 5.2.2: mu_p = mu_0 / (1 + alpha p)^beta with alpha = 10")]
    public double LearningRateDecayAlpha { get; set; } = 10.0;

    /// <summary>Gets or sets beta in the learning-rate annealing mu_p = mu_0 / (1 + alpha p)^beta.</summary>
    /// <value>Defaults to 0.75.</value>
    [PaperDefault(0.75, Source = "Ganin et al. 2016, Sec. 5.2.2: mu_p = mu_0 / (1 + alpha p)^beta with beta = 0.75")]
    public double LearningRateDecayBeta { get; set; } = 0.75;
}

/// <summary>
/// Configuration for <see cref="AiDotNet.TransferLearning.DomainAdaptation.DeepCoralClassifier{T}"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// Defaults follow Sun and Saenko (2016), "Deep CORAL: Correlation Alignment for Deep Domain Adaptation": SGD with
/// momentum 0.9, weight decay 5e-4, and the CORAL loss applied to the last (logit) layer.
/// </remarks>
[PaperDefault(nameof(Momentum), 0.9, Source = "Sun and Saenko 2016, Sec. 4.1: momentum 0.9")]
[PaperDefault(nameof(WeightDecay), 5e-4, Source = "Sun and Saenko 2016, Sec. 4.1: weight decay 5 x 10^-4")]
public class DeepCoralClassifierOptions<T> : DomainAdaptationClassifierOptions<T>
{
}

/// <summary>
/// Configuration for <see cref="AiDotNet.TransferLearning.DomainAdaptation.DeepAdaptationNetwork{T}"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Defaults follow Long et al. (2015), "Learning Transferable Features with Deep Adaptation Networks", ICML: the
/// multi-kernel family is Gaussian kernels whose bandwidths range from 2^-8 gamma to 2^8 gamma with a multiplicative
/// step of 2^(1/2), gamma being the median pairwise squared distance, and the kernel weights are re-estimated by the
/// paper's quadratic program.
/// </para>
/// </remarks>
public class DeepAdaptationNetworkOptions<T> : DomainAdaptationClassifierOptions<T>
{
    /// <summary>Gets or sets the base-2 logarithm of the smallest and largest bandwidth multiplier.</summary>
    /// <value>Defaults to 8, giving bandwidths from 2^-8 gamma to 2^8 gamma.</value>
    [PaperDefault(8.0, Source = "Long et al. 2015, Sec. 4: bandwidths from 2^-8 gamma to 2^8 gamma")]
    public double BandwidthLog2Range { get; set; } = 8.0;

    /// <summary>Gets or sets the base-2 logarithm of the multiplicative step between consecutive bandwidths.</summary>
    /// <value>Defaults to 0.5, a step of 2^(1/2).</value>
    [PaperDefault(0.5, Source = "Long et al. 2015, Sec. 4: multiplicative bandwidth step 2^(1/2)")]
    public double BandwidthLog2Step { get; set; } = 0.5;

    /// <summary>Gets or sets the ridge epsilon added to the kernel-weight quadratic program's covariance.</summary>
    /// <value>Defaults to 0.001.</value>
    public double KernelWeightRegularization { get; set; } = 1e-3;
}

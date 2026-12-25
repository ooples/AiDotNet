using System;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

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
public class DomainAdaptationClassifierOptions<T> : ClassifierOptions<T>, IClassWeightOptions
{
    /// <inheritdoc/>
    public ClassWeightMode ClassWeightMode { get; set; } = ClassWeightMode.None;

    /// <inheritdoc/>
    public Dictionary<double, double>? ClassWeights { get; set; }

    /// <inheritdoc/>
    public void Validate() => TrainingWeights.ValidateOptions(this);

    /// <summary>Creates options with the default settings.</summary>
    public DomainAdaptationClassifierOptions()
    {
    }

    /// <summary>Creates options that copy every setting of <paramref name="other"/>, inherited ones included.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public DomainAdaptationClassifierOptions(DomainAdaptationClassifierOptions<T> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        TaskType = other.TaskType;
        DecisionThreshold = other.DecisionThreshold;
        ClassWeightMode = other.ClassWeightMode;
        ClassWeights = other.ClassWeights is null ? null : new Dictionary<double, double>(other.ClassWeights);
        HiddenUnits = other.HiddenUnits;
        Epochs = other.Epochs;
        BatchSize = other.BatchSize;
        LearningRate = other.LearningRate;
        Momentum = other.Momentum;
        WeightDecay = other.WeightDecay;
        AdaptationWeight = other.AdaptationWeight;
    }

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

    /// <summary>Creates options that copy every setting of <paramref name="other"/>, inherited ones included.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public DomainAdversarialNeuralNetworkOptions(DomainAdversarialNeuralNetworkOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        LambdaScheduleGamma = other.LambdaScheduleGamma;
        LearningRateDecayAlpha = other.LearningRateDecayAlpha;
        LearningRateDecayBeta = other.LearningRateDecayBeta;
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
/// Defaults follow Sun and Saenko (2016), "Deep CORAL: Correlation Alignment for Deep Domain Adaptation", and the authors'
/// Office-31 release: SGD with momentum 0.9 and weight decay 5e-4 on batches of 128 for 91 epochs, 4096 hidden units, the
/// CORAL loss on the last (logit) layer with weight 0.8. The paper chooses that weight so both losses end up about equal,
/// so tune it for your data. The learning rate is 0.01, the paper's rate for a layer trained from scratch.
/// </remarks>
[PaperDefault(nameof(Momentum), 0.9, Source = "Sun and Saenko 2016, Sec. 4: momentum 0.9")]
[PaperDefault(nameof(WeightDecay), 5e-4, Source = "Sun and Saenko 2016, Sec. 4: weight decay 5 x 10^-4")]
[PaperDefault(nameof(LearningRate), 0.01, Source = "Sun and Saenko 2016, Sec. 4: base rate 10^-3, and 10 times that for the layer trained from scratch. Here every layer is.")]
[PaperDefault(nameof(BatchSize), 128, Source = "Sun and Saenko 2016, Sec. 4: batch size 128")]
[PaperDefault(nameof(AdaptationWeight), 0.8, Source = "D-CORAL_Office31 (authors' code), a_w_trainval_coral_fc8_loss_0.8_full_source.prototxt: CORAL loss_weight 0.8")]
[PaperDefault(nameof(HiddenUnits), 4096, Source = "D-CORAL_Office31 (authors' code), a_w_trainval_coral_fc8_loss_0.8_full_source.prototxt: fc7 num_output 4096, the layer below the classifier")]
[PaperDefault(nameof(Epochs), 91, Source = "D-CORAL_Office31 (authors' code), a_w_solver_coral_fc8_loss_0.8_full_source.prototxt: max_iter 2000 at batch size 128 over Amazon's 2817 images, 90.9 epochs")]
[PaperDefault(nameof(TaskType), ClassificationTaskType.MultiClass, Source = "Sun and Saenko 2016, Sec. 4: a softmax over the 31 Office categories")]
[PaperDefault(nameof(DecisionThreshold), 0.5, Source = "D-CORAL_Office31 (authors' code), a_w_trainval prototxt: the Accuracy layer takes the most probable class, which for two classes is a threshold of 0.5")]
[PaperDefault(nameof(ClassWeightMode), ClassWeightMode.None, Source = "D-CORAL_Office31 (authors' code), a_w_trainval prototxt: SoftmaxWithLoss without class weights")]
public class DeepCoralClassifierOptions<T> : DomainAdaptationClassifierOptions<T>
{
    /// <summary>Creates options with the paper's default settings.</summary>
    public DeepCoralClassifierOptions()
    {
        TaskType = ClassificationTaskType.MultiClass;
        HiddenUnits = 4096;
        Epochs = 91;
        BatchSize = 128;
        AdaptationWeight = 0.8;
    }

    /// <summary>Creates options that copy every setting of <paramref name="other"/>, inherited ones included.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public DeepCoralClassifierOptions(DeepCoralClassifierOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
    }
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

    /// <summary>Creates options with the paper's default settings.</summary>
    public DeepAdaptationNetworkOptions()
    {
    }

    /// <summary>Creates options that copy every setting of <paramref name="other"/>, inherited ones included.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public DeepAdaptationNetworkOptions(DeepAdaptationNetworkOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        BandwidthLog2Range = other.BandwidthLog2Range;
        BandwidthLog2Step = other.BandwidthLog2Step;
        KernelWeightRegularization = other.KernelWeightRegularization;
    }
}

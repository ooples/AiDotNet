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
        MaxIterations = other.MaxIterations;
        HiddenDropoutRate = other.HiddenDropoutRate;
        HiddenInitialDeviation = other.HiddenInitialDeviation;
        OutputInitialDeviation = other.OutputInitialDeviation;
        OutputLearningRateMultiplier = other.OutputLearningRateMultiplier;
        BiasLearningRateMultiplier = other.BiasLearningRateMultiplier;
        LearningRateDecayFactor = other.LearningRateDecayFactor;
        LearningRateDecayInterval = other.LearningRateDecayInterval;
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

    /// <summary>Gets or sets the most mini-batch updates a training run makes, or <c>null</c> for no limit.</summary>
    /// <value>Defaults to <c>null</c>: <see cref="Epochs"/> alone ends the training.</value>
    /// <remarks>Training stops at this limit or after <see cref="Epochs"/>, whichever comes first.</remarks>
    public int? MaxIterations { get; set; }

    /// <summary>Gets or sets the share of hidden features dropped in each training step.</summary>
    /// <value>Defaults to 0, no dropout.</value>
    /// <remarks><b>For Beginners:</b> Switching off random features while training keeps the network from relying on
    /// any single one. Predictions always use all of them.</remarks>
    public double HiddenDropoutRate { get; set; }

    /// <summary>Gets or sets the standard deviation of the hidden weights' normal starting values, or <c>null</c> for
    /// Glorot's uniform start, which scales with the layer's size.</summary>
    /// <value>Defaults to <c>null</c>.</value>
    public double? HiddenInitialDeviation { get; set; }

    /// <summary>Gets or sets the standard deviation of the last layer's normal starting values, or <c>null</c> for
    /// Glorot's uniform start, which scales with the layer's size.</summary>
    /// <value>Defaults to <c>null</c>.</value>
    public double? OutputInitialDeviation { get; set; }

    /// <summary>Gets or sets how many times <see cref="LearningRate"/> the last layer learns with.</summary>
    /// <value>Defaults to 1.</value>
    public double OutputLearningRateMultiplier { get; set; } = 1.0;

    /// <summary>Gets or sets how many times its layer's learning rate a bias learns with.</summary>
    /// <value>Defaults to 1.</value>
    public double BiasLearningRateMultiplier { get; set; } = 1.0;

    /// <summary>Gets or sets what the learning rate is multiplied by after every <see cref="LearningRateDecayInterval"/>
    /// updates.</summary>
    /// <value>Defaults to 1, no decay.</value>
    public double LearningRateDecayFactor { get; set; } = 1.0;

    /// <summary>Gets or sets the number of updates between two decays of the learning rate, or <c>null</c> for none.</summary>
    /// <value>Defaults to <c>null</c>.</value>
    public int? LearningRateDecayInterval { get; set; }

    /// <summary>Checks that a model can be trained with these options.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when a value is out of range, or when one half of the learning-rate
    /// decay is set without the other.</exception>
    public void Validate()
    {
        if (Problem() is { } problem) throw new ArgumentOutOfRangeException(null, problem);
    }

    /// <summary>What makes these options impossible to train with, or <c>null</c>.</summary>
    /// <remarks>Comparisons are negated so NaN fails them too: a NaN rate or decay would flow into every update and replace
    /// the learned state with NaN.</remarks>
    internal string? Problem()
    {
        static bool Positive(double value) => value > 0 && !double.IsInfinity(value);
        static bool NotNegative(double value) => value >= 0 && !double.IsInfinity(value);

        if (HiddenUnits <= 0) return "HiddenUnits must be positive.";
        if (Epochs <= 0) return "Epochs must be positive.";
        if (BatchSize <= 0) return "BatchSize must be positive.";
        if (!Positive(LearningRate)) return "LearningRate must be a positive, finite number.";
        if (!NotNegative(WeightDecay)) return "WeightDecay must be a non-negative, finite number.";
        if (!(Momentum >= 0 && Momentum < 1)) return "Momentum must be in [0, 1).";
        if (!NotNegative(AdaptationWeight)) return "AdaptationWeight must be a non-negative, finite number.";
        if (MaxIterations is <= 0) return "MaxIterations must be positive, or null for no limit.";
        if (!(HiddenDropoutRate >= 0 && HiddenDropoutRate < 1)) return "HiddenDropoutRate must be in [0, 1).";
        if (HiddenInitialDeviation is { } hidden && !Positive(hidden))
            return "HiddenInitialDeviation must be a positive, finite number, or null for Glorot's start.";
        if (OutputInitialDeviation is { } output && !Positive(output))
            return "OutputInitialDeviation must be a positive, finite number, or null for Glorot's start.";
        if (!Positive(OutputLearningRateMultiplier)) return "OutputLearningRateMultiplier must be a positive, finite number.";
        if (!Positive(BiasLearningRateMultiplier)) return "BiasLearningRateMultiplier must be a positive, finite number.";
        if (!Positive(LearningRateDecayFactor)) return "LearningRateDecayFactor must be a positive, finite number.";
        if (LearningRateDecayInterval is <= 0) return "LearningRateDecayInterval must be positive, or null for no decay.";
        // Each does nothing without the other, so one alone is a setting that would be ignored.
        if (LearningRateDecayInterval is null && LearningRateDecayFactor != 1.0)
            return "LearningRateDecayFactor needs a LearningRateDecayInterval; set it to 1 for no decay.";
        if (LearningRateDecayInterval is not null && LearningRateDecayFactor == 1.0)
            return "LearningRateDecayInterval needs a LearningRateDecayFactor other than 1; set it to null for no decay.";
        return null;
    }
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
/// Defaults follow Sun and Saenko (2016), "Deep CORAL: Correlation Alignment for Deep Domain Adaptation": SGD with
/// momentum 0.9, weight decay 5e-4, and the CORAL loss applied to the last (logit) layer. Dropout, the
/// stepped decay, the number of iterations, the hidden layer's start and the biases' rate are not in the paper and follow the
/// training configuration its authors published.
/// The paper fine-tunes a network pretrained on ImageNet; here every layer is trained from its start.
/// </remarks>
[PaperDefault(nameof(Momentum), 0.9, Source = "Sun and Saenko 2016, Sec. 4.1: momentum 0.9")]
[PaperDefault(nameof(WeightDecay), 5e-4, Source = "Sun and Saenko 2016, Sec. 4.1: weight decay 5 x 10^-4")]
[PaperDefault(nameof(BatchSize), 128, Source = "Sun and Saenko 2016, Sec. 4.1: batch size 128")]
[PaperDefault(nameof(LearningRate), 1e-3, Source = "Sun and Saenko 2016, Sec. 4.1: base learning rate 10^-3")]
[PaperDefault(nameof(OutputLearningRateMultiplier), 10.0, Source = "Sun and Saenko 2016, Sec. 4.1: fc8 learns at 10 times the other layers' rate")]
[PaperDefault(nameof(OutputInitialDeviation), 0.005, Source = "Sun and Saenko 2016, Sec. 4.1: fc8 initialized with N(0, 0.005)")]
[PaperDefault(nameof(HiddenInitialDeviation), 0.005, Source = "The training configuration the authors published; the paper does not state it")]
[PaperDefault(nameof(BiasLearningRateMultiplier), 2.0, Source = "The training configuration the authors published; the paper does not state it")]
[PaperDefault(nameof(HiddenDropoutRate), 0.5, Source = "The training configuration the authors published; the paper does not state it")]
[PaperDefault(nameof(LearningRateDecayFactor), 0.1, Source = "The training configuration the authors published; the paper does not state it")]
[PaperDefault(nameof(LearningRateDecayInterval), 500, Source = "The training configuration the authors published; the paper does not state it")]
[PaperDefault(nameof(MaxIterations), 2000, Source = "The training configuration the authors published; the paper does not state it")]
public class DeepCoralClassifierOptions<T> : DomainAdaptationClassifierOptions<T>
{
    /// <summary>Creates options with the paper's default settings.</summary>
    /// <remarks>Training runs for <see cref="DomainAdaptationClassifierOptions{T}.MaxIterations"/> updates; the default
    /// <see cref="DomainAdaptationClassifierOptions{T}.Epochs"/> is high enough never to end it earlier.</remarks>
    public DeepCoralClassifierOptions()
    {
        BatchSize = 128;
        LearningRate = 1e-3;
        MaxIterations = 2000;
        Epochs = 2000;                       // an epoch is at least one update
        HiddenDropoutRate = 0.5;
        HiddenInitialDeviation = 0.005;
        OutputInitialDeviation = 0.005;
        OutputLearningRateMultiplier = 10.0;
        BiasLearningRateMultiplier = 2.0;
        LearningRateDecayFactor = 0.1;
        LearningRateDecayInterval = 500;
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

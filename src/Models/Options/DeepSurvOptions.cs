using AiDotNet.Attributes;
using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for DeepSurv survival analysis model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DeepSurv extends the Cox Proportional Hazards model using a deep neural network
/// to learn the relationship between covariates and survival outcomes. It optimizes
/// the negative partial log-likelihood of the Cox model.
/// </para>
/// <para>
/// <b>For Beginners:</b> Survival analysis is used when you want to predict "time until
/// an event happens" - like:
/// - How long until a machine fails?
/// - How long until a customer cancels their subscription?
/// - How long until a patient experiences disease recurrence?
///
/// DeepSurv uses a neural network to learn complex patterns in your data while properly
/// handling this censoring. It outputs a "risk score" - higher values mean higher risk
/// of the event happening sooner.
/// </para>
/// </remarks>
public class DeepSurvOptions<T> : ModelOptions
{
    /// <summary>
    /// Gets or sets the number of hidden layers.
    /// </summary>
    /// <value>Default is 2.</value>
    public int NumHiddenLayers { get; set; } = 2;

    /// <summary>
    /// Gets or sets the number of neurons in each hidden layer.
    /// </summary>
    /// <value>Default is 32.</value>
    public int HiddenLayerSize { get; set; } = 32;

    /// <summary>
    /// Gets or sets the dropout rate for regularization.
    /// </summary>
    /// <value>Default is 0.1.</value>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets the learning rate for optimization.
    /// </summary>
    /// <value>Default is 0.01.</value>
    public double LearningRate { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets the number of training epochs.
    /// </summary>
    /// <value>Default is 100.</value>
    public int Epochs { get; set; } = 100;

    /// <summary>
    /// Gets or sets the batch size for training.
    /// </summary>
    /// <value>Default is 32.</value>
    public int BatchSize { get; set; } = 32;

    /// <summary>
    /// Gets or sets the L2 regularization strength.
    /// </summary>
    /// <value>Default is 0.001.</value>
    /// <remarks>
    /// The loss grows by half this number times the sum of the squared weights of all layers, without the biases. The
    /// authors' code has no half, so its <c>L2_reg</c> is half of this value, and it covers the output layer only.
    /// </remarks>
    public double L2Regularization { get; set; } = 0.001;

    /// <summary>
    /// Gets or sets the L1 regularization strength.
    /// </summary>
    /// <value>Default is 0.</value>
    /// <remarks>
    /// The loss grows by this number times the sum of the absolute weights of all layers, without the biases. The authors'
    /// code covers the output layer only. Training with Adam makes unneeded weights small, but not exactly 0.
    /// <para><b>For Beginners:</b> Raise this strength to push weak connections closer to zero in every layer’s
    /// weight matrix. Biases are excluded.</para>
    /// </remarks>
    public double L1Regularization { get; set; }

    /// <summary>
    /// Gets or sets the activation function for hidden layers.
    /// </summary>
    /// <value>Default is SELU.</value>
    public IActivationFunction<T> Activation { get; set; } = new SELUActivation<T>();

    /// <summary>
    /// Gets or sets whether to use batch normalization.
    /// </summary>
    /// <value>Default is true.</value>
    [PaperDefault(true, Source = "Katzman et al. 2018, Methods: hidden layers with batch normalization")]
    public bool UseBatchNormalization { get; set; } = true;

    /// <summary>
    /// Gets or sets the patience for early stopping.
    /// </summary>
    /// <value>Default is 10. Set to null to disable early stopping.</value>
    public int? EarlyStoppingPatience { get; set; } = 10;

    /// <summary>
    /// Gets or sets the share of the training rows that early stopping watches instead of training on them.
    /// </summary>
    /// <value>Default is 0: no rows are held out, and training stops when the training loss no longer falls.</value>
    /// <remarks>
    /// <para>
    /// At least 0 and below 1. The held-out rows are drawn at random, with events and censored rows in the same proportion
    /// as in the training data, and must contain an event. The network keeps the weights of the epoch with the lowest loss
    /// on them, as in pycox and in the code of Katzman et al. (2018), where the caller supplies those rows.
    /// </para>
    /// <para>
    /// <b>Why the default is 0:</b> holding rows out didn't help on average in our measurement on nine data sets (3 folds
    /// and 3 seeds each). The mean concordance index fell from 0.707 without held-out rows to 0.697 with 0.1 and 0.695
    /// with 0.2. The integrated Brier score, where lower is better, improved by 3% on average with either share, mostly
    /// through two of the sets, so it can be worth trying if the probabilities matter more to you than the ranking.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> A network can learn its training rows by heart. Rows it never trains on show when that starts.
    /// The price is that it learns from fewer rows, which can cost more than it gains on small data sets.
    /// </para>
    /// </remarks>
    public double ValidationFraction { get; set; }
}

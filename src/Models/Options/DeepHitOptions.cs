using AiDotNet.Attributes;
using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for DeepHit survival analysis model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DeepHit is a deep learning approach to survival analysis that directly learns the
/// distribution of survival times without making assumptions like proportional hazards.
/// It can also handle competing risks (multiple possible failure types).
/// </para>
/// <para>
/// <b>For Beginners:</b> While DeepSurv assumes that factors affect hazard rates
/// proportionally (like "smoking doubles your risk at all times"), DeepHit makes no
/// such assumption - it learns the actual probability of an event happening at each
/// specific time point.
///
/// DeepHit is particularly useful when:
/// - The proportional hazards assumption doesn't hold
/// - You have multiple competing risks (e.g., patient could die from disease OR treatment side effects)
/// - You want to predict exact survival probabilities at specific time horizons
/// - You need to handle complex, non-linear relationships in the data
///
/// For example: "What's the probability this patient survives past 1 year? 2 years? 5 years?"
/// DeepHit directly estimates these probabilities.
/// </para>
/// </remarks>
public class DeepHitOptions<T> : ModelOptions
{
    /// <summary>
    /// Gets or sets the number of discrete time bins for survival prediction.
    /// </summary>
    /// <value>Default is 100.</value>
    public int NumTimeBins { get; set; } = 100;

    /// <summary>
    /// Gets or sets the number of hidden layers in the shared sub-network.
    /// </summary>
    /// <value>Default is 2.</value>
    public int NumSharedLayers { get; set; } = 2;

    /// <summary>
    /// Gets or sets the number of hidden layers in each cause-specific sub-network.
    /// </summary>
    /// <value>Default is 2.</value>
    [PaperDefault(2, Source = "Lee et al. 2018, Experiments: 2 fully-connected layers for each cause-specific sub-network")]
    public int NumCauseLayers { get; set; } = 2;

    /// <summary>
    /// Gets or sets the number of neurons in each hidden layer.
    /// </summary>
    /// <value>Default is 64.</value>
    public int HiddenLayerSize { get; set; } = 64;

    /// <summary>
    /// Gets or sets the number of competing risks/causes.
    /// </summary>
    /// <value>Default is 1 (single event type).</value>
    public int NumRisks { get; set; } = 1;

    /// <summary>
    /// Gets or sets the dropout rate for regularization.
    /// </summary>
    /// <value>Default is 0.1.</value>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets the learning rate for optimization.
    /// </summary>
    /// <value>Default is 0.001.</value>
    public double LearningRate { get; set; } = 0.001;

    /// <summary>
    /// Gets or sets the number of training epochs.
    /// </summary>
    /// <value>Default is 100.</value>
    public int Epochs { get; set; } = 100;

    /// <summary>
    /// Gets or sets the batch size for training.
    /// </summary>
    /// <value>Default is 64.</value>
    public int BatchSize { get; set; } = 64;

    /// <summary>
    /// Gets or sets the weight for the ranking loss component.
    /// </summary>
    /// <value>Default is 1.0.</value>
    public double RankingWeight { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the sigma parameter for the ranking loss kernel.
    /// </summary>
    /// <value>Default is 0.1.</value>
    public double RankingSigma { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets the L2 regularization strength.
    /// </summary>
    /// <value>Default is 0.001.</value>
    /// <remarks>
    /// The loss grows by half this number times the sum of the squared weights, without the biases. It covers the output
    /// layer too, unless <see cref="OutputL2Regularization"/> is set.
    /// </remarks>
    public double L2Regularization { get; set; } = 0.001;

    /// <summary>
    /// Gets or sets the L2 regularization strength of the output layer.
    /// </summary>
    /// <value>Default is null: the same as <see cref="L2Regularization"/>.</value>
    /// <remarks>
    /// The authors' code uses 0 here, 1e-4 for <see cref="L2Regularization"/> and 1e-4 for
    /// <see cref="OutputL1Regularization"/>.
    /// <para><b>For Beginners:</b> This affects the final layer only. Leave it null to reuse the general L2
    /// strength or raise it to discourage large output weights.</para>
    /// </remarks>
    public double? OutputL2Regularization { get; set; }

    /// <summary>
    /// Gets or sets the L1 regularization strength of the output layer.
    /// </summary>
    /// <value>Default is 0.</value>
    /// <remarks>
    /// The loss grows by this number times the sum of the absolute output weights. Training with Adam makes unneeded weights
    /// small, but not exactly 0.
    /// <para><b>For Beginners:</b> Raise this to push weak connections in the output layer closer to zero. A value
    /// of zero leaves this penalty off.</para>
    /// </remarks>
    public double OutputL1Regularization { get; set; }

    /// <summary>
    /// Gets or sets the activation function for hidden layers.
    /// </summary>
    /// <value>Default is ReLU.</value>
    /// <remarks>
    /// Uses the standard IActivationFunction interface, which provides SIMD-accelerated
    /// Forward/Backward passes via the Engine. Any activation function that implements
    /// the interface can be used — no need to modify DeepHit itself.
    /// </remarks>
    public IActivationFunction<T> Activation { get; set; } = new ReLUActivation<T>();

    /// <summary>
    /// Gets or sets whether every hidden layer normalizes its outputs over the batch, after the activation as in pycox.
    /// </summary>
    /// <value>Default is false: the network of Lee et al. (2018) has no batch normalization. In pycox it is on.</value>
    public bool UseBatchNormalization { get; set; }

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
    /// on them, as in pycox.
    /// </para>
    /// <para>
    /// The code of Lee et al. (2018) does it differently: it holds out 20%, compares the time-dependent concordance index
    /// on those rows every 1000 steps, and stops after six comparisons in a row without a better one.
    /// </para>
    /// <para>
    /// <b>Why the default is 0:</b> holding rows out didn't help on average in our measurement on nine data sets (3 folds
    /// and 3 seeds each). The mean concordance index fell from 0.680 without held-out rows to 0.673 with 0.1 and 0.672
    /// with 0.2, and the integrated Brier score, where lower is better, rose by 6% and 8%. The concordance index did rise
    /// on 5 and 4 of the nine sets, so it can be worth trying on your data.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> A network can learn its training rows by heart. Rows it never trains on show when that starts.
    /// The price is that it learns from fewer rows, which can cost more than it gains on small data sets.
    /// </para>
    /// </remarks>
    public double ValidationFraction { get; set; }

    /// <summary>
    /// Gets or sets the times at which the concordance index is evaluated, in the unit of the training times.
    /// </summary>
    /// <value>Default is null: one index over all times, from the expected event times.</value>
    /// <remarks>Lee et al. (2018) evaluate at the 25%, 50% and 75% quantiles of the event times.</remarks>
    public double[]? EvaluationHorizons { get; set; }
}

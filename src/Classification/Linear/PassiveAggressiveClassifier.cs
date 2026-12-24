using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.Linear;

/// <summary>
/// Passive-Aggressive classifier for online learning.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// The Passive-Aggressive algorithm is an online learning algorithm that:
/// - Is "passive" when the prediction is correct (no update)
/// - Is "aggressive" when wrong (makes the minimal update to correct the mistake)
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Unlike regular gradient descent, Passive-Aggressive:
/// 1. Only updates when it makes a mistake
/// 2. When it updates, it does the minimum needed to fix the mistake
///
/// It's great for:
/// - Online learning (data arrives one sample at a time)
/// - Streaming data
/// - When you want a balance between learning and stability
///
/// The regularization parameter C controls the aggressiveness:
/// - Higher C: More aggressive updates (may overfit to noise)
/// - Lower C: More passive (may underfit)
/// </para>
/// <para>
/// The intercept counts as a column of ones in the size of a step, as in the paper, so a step without a limit puts the row exactly
/// on the margin. scikit-learn (SGDClassifier with learning_rate "pa1" or "pa2") leaves the intercept out there, so its weights
/// differ when there is an intercept. Without one they are the same.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create passive-aggressive classifier for online learning
/// var options = new PassiveAggressiveOptions&lt;double&gt;();
///
/// // Prepare training data
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 1.1 }, { 1.2, 0.9 }, { 0.8, 1.0 }, { 5.0, 5.1 }, { 5.2, 4.9 }, { 4.8, 5.0 } });
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train with minimal weight updates on correct predictions
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new PassiveAggressiveClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict class for new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 1.1, 1.0 } });
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Online Passive-Aggressive Algorithms", "https://jmlr.org/papers/v7/crammer06a.html", Year = 2006, Authors = "Koby Crammer, Ofer Dekel, Joseph Keshet, Shai Shalev-Shwartz, Yoram Singer")]
public class PassiveAggressiveClassifier<T> : LinearClassifierBase<T>
{
    /// <summary>
    /// Gets the PA classifier specific options.
    /// </summary>
    protected new PassiveAggressiveOptions<T> Options => (PassiveAggressiveOptions<T>)base.Options;

    /// <summary>
    /// Initializes a new instance of the PassiveAggressiveClassifier class.
    /// </summary>
    /// <param name="options">Configuration options for the classifier.</param>
    public PassiveAggressiveClassifier(PassiveAggressiveOptions<T>? options = null)
        : base(options ?? new PassiveAggressiveOptions<T>())
    {
    }

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => true;

    /// <inheritdoc/>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        TrainRowByRow(x, y, sampleWeights, Options, new SampleBySampleSettings
        {
            Loss = LinearLoss.Hinge,
            Step = Options.PAType switch
            {
                PassiveAggressiveType.PA_I => SampleStep.PassiveAggressiveCapped,
                PassiveAggressiveType.PA_II => SampleStep.PassiveAggressiveSoft,
                _ => SampleStep.PassiveAggressive,
            },
            Rate = Options.C ?? 1.0,
            AverageAfter = Options.AverageAfterSamples,
        });
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        if (Options.PAType != PassiveAggressiveType.PA) metadata.AdditionalInfo["C"] = Options.C ?? 1.0;
        metadata.AdditionalInfo["PAType"] = Options.PAType.ToString();
        metadata.AdditionalInfo["MaxIterations"] = Options.MaxIterations;
        return metadata;
    }

    private protected override void AdaptOlderOptions()
    {
        if (Options.PAType == PassiveAggressiveType.PA) Options.C = null;
    }
}

/// <summary>
/// Configuration options for Passive-Aggressive classifier.
/// </summary>
/// <typeparam name="T">The data type used for calculations.</typeparam>
public class PassiveAggressiveOptions<T> : StochasticLinearClassifierOptions<T>
{
    /// <summary>
    /// Gets or sets how strongly a wrongly classified row may move the weights.
    /// </summary>
    /// <value>Positive. Null, the default, means 1. Setting it with <see cref="PassiveAggressiveType.PA"/>, which has no limit, is
    /// an error.</value>
    public double? C { get; set; }

    /// <summary>
    /// Gets or sets the Passive-Aggressive variant type.
    /// </summary>
    /// <value>
    /// The PA variant. Default is PA-I.
    /// </value>
    public PassiveAggressiveType PAType { get; set; } = PassiveAggressiveType.PA_I;

    /// <summary>
    /// Gets or sets after how many training steps the model starts to average its weights.
    /// </summary>
    /// <value>At least 1, which averages from the first step. Null, the default, keeps the last weights.</value>
    public int? AverageAfterSamples { get; set; }

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();
        if (!Enum.IsDefined(typeof(PassiveAggressiveType), PAType)) throw new InvalidOperationException($"Unknown PAType {PAType}.");
        if (C is { } limit)
        {
            if (PAType == PassiveAggressiveType.PA) throw new InvalidOperationException("C has no effect with PAType PA. Leave it null, or use PA_I or PA_II.");
            if (!(limit > 0.0) || double.IsInfinity(limit)) throw new InvalidOperationException($"C must be positive and finite, but is {limit}.");
        }

        ValidateAverage(AverageAfterSamples);
    }
}

/// <summary>
/// Passive-Aggressive algorithm variants.
/// </summary>
public enum PassiveAggressiveType
{
    /// <summary>
    /// Original PA algorithm - no regularization.
    /// </summary>
    PA,

    /// <summary>
    /// PA-I: Limits step size by C.
    /// </summary>
    PA_I,

    /// <summary>
    /// PA-II: Soft margin with C as regularization.
    /// </summary>
    PA_II
}

using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for classification models, which are machine learning methods used to
/// predict categorical outcomes (discrete classes) rather than continuous values.
/// </summary>
/// <typeparam name="T">The data type used in matrix operations for the classifier model.</typeparam>
/// <remarks>
/// <para>
/// Classification is a supervised learning technique where the goal is to predict which category
/// or categories a sample belongs to. This class provides base configuration options for all
/// classification models, with specific classifiers potentially extending these options.
/// </para>
/// <para><b>For Beginners:</b> Classification is about predicting categories, not numbers.
///
/// Think of examples like:
/// - Is this email spam or not? (Binary classification)
/// - What type of animal is in this picture? (Multi-class classification)
/// - What topics does this article cover? (Multi-label classification)
/// - How satisfied is this customer? (Ordinal classification)
///
/// This class lets you configure how the classification model is set up and trained.
/// </para>
/// </remarks>
public class ClassifierOptions<T> : ModelOptions
{
    /// <summary>
    /// Gets or sets the type of classification task.
    /// </summary>
    /// <value>
    /// The classification task type. Default is Binary, which assumes a two-class problem.
    /// The task type will be automatically inferred from training data if not explicitly set.
    /// </value>
    /// <remarks>
    /// <para>
    /// The task type determines how the model interprets targets and outputs predictions.
    /// While this can be set explicitly, most classifiers will automatically detect the
    /// appropriate task type based on the training data.
    /// </para>
    /// <para><b>For Beginners:</b> This tells the model what kind of classification problem you're solving.
    ///
    /// - Binary: Two classes (yes/no, spam/not-spam)
    /// - MultiClass: Multiple exclusive classes (pick exactly one)
    /// - MultiLabel: Multiple non-exclusive labels (pick all that apply)
    /// - Ordinal: Ordered classes (poor/fair/good/excellent)
    ///
    /// Usually, you don't need to set this manually - the model will figure it out
    /// from your training data. But you can set it explicitly if needed.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(ClassificationTaskType.Binary, Source = "Standard binary classification default; automatically inferred from training targets when not explicitly set")]
    [AiDotNet.Attributes.OptionBehaviourExempt("Binary and MultiClass are mathematically the same model here: DANN, Deep CORAL and DAN define only a softmax label predictor for any class count (Ganin et al. 2016, Sec. 4; Sun and Saenko 2016, Sec. 3; Long et al. 2015, Sec. 3), and a two-way softmax is the binary logistic model, so both settings train the identical network. MultiLabel and Ordinal are rejected at construction.", ModelType = typeof(AiDotNet.TransferLearning.DomainAdaptation.DomainAdaptationClassifierBase<>))]
    public ClassificationTaskType TaskType { get; set; } = ClassificationTaskType.Binary;

    /// <summary>
    /// Gets or sets the decision threshold for binary classification.
    /// </summary>
    /// <value>
    /// A value between 0 and 1, defaulting to 0.5. Samples with probability above this
    /// threshold are classified as the positive class.
    /// </value>
    /// <remarks>
    /// <para>
    /// The decision threshold affects the trade-off between precision and recall.
    /// A higher threshold means fewer false positives but more false negatives,
    /// while a lower threshold has the opposite effect.
    /// </para>
    /// <para><b>For Beginners:</b> This sets the "cutoff" for making yes/no decisions in binary classification.
    ///
    /// With the default threshold of 0.5:
    /// - If P(positive) = 0.6 → Predict positive (0.6 > 0.5)
    /// - If P(positive) = 0.4 → Predict negative (0.4 &lt; 0.5)
    ///
    /// When to adjust the threshold:
    /// - Medical diagnosis: Lower threshold (0.3) to catch more potential cases
    ///   (better to have a false alarm than miss a disease)
    /// - Spam filter: Higher threshold (0.8) to avoid false positives
    ///   (better to let some spam through than delete important emails)
    ///
    /// The optimal threshold depends on your specific application and the relative
    /// costs of false positives vs. false negatives.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.5, Source = "Bayes optimal 0-1 loss decision threshold for balanced binary classification (Bishop 2006, Sec. 1.5.1)")]
    public double DecisionThreshold { get; set; } = 0.5;
}

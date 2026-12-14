namespace AiDotNet.TransferLearning.DomainAdaptation;

/// <summary>
/// A classifier trained by unsupervised domain adaptation: labeled source-domain samples plus
/// unlabeled target-domain samples.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Unsupervised domain adaptation learns a classifier for a target domain that has no labels by training on a
/// labeled source domain while aligning the two domains' learned representations. The unlabeled target samples
/// are a training input of their own, so they are supplied through this interface rather than through a hidden
/// convention on the source matrix:
/// </para>
/// <list type="bullet">
/// <item><description><see cref="TrainWithTargetDomain"/> trains in one call from all three inputs.</description></item>
/// <item><description><see cref="SetTargetDomainData"/> attaches the unlabeled target samples once, after which the
/// standard <c>Train(x, y)</c> of <see cref="IFullModel{T, TInput, TOutput}"/> adapts to them. This is the path
/// used by builders, cross-validators and any other code that only knows the IFullModel contract.</description></item>
/// </list>
/// <para>
/// When no target samples have been supplied, <c>Train(x, y)</c> fits the same network on the source domain alone
/// (the "source-only" baseline that the domain adaptation papers compare against), and
/// <see cref="IsDomainAdapted"/> reports <c>false</c>.
/// </para>
/// <para><b>For Beginners:</b> Imagine you trained a model on product photos taken in a studio (labeled), but you
/// need it to work on phone photos (no labels). Domain adaptation shows the model the unlabeled phone photos during
/// training and teaches it features that look the same for both kinds of photo, so what it learned from the studio
/// labels carries over.</para>
/// </remarks>
public interface IDomainAdaptiveClassifier<T> : IProbabilisticClassifier<T>
{
    /// <summary>
    /// Trains on labeled source-domain samples while adapting to unlabeled target-domain samples.
    /// </summary>
    /// <param name="sourceInputs">Labeled source-domain features, one sample per row.</param>
    /// <param name="sourceLabels">Class labels for <paramref name="sourceInputs"/>.</param>
    /// <param name="targetInputs">Unlabeled target-domain features with the same columns as the source.</param>
    void TrainWithTargetDomain(Matrix<T> sourceInputs, Vector<T> sourceLabels, Matrix<T> targetInputs);

    /// <summary>
    /// Attaches the unlabeled target-domain samples used by subsequent calls to the standard <c>Train(x, y)</c>.
    /// </summary>
    /// <param name="targetInputs">Unlabeled target-domain features, one sample per row.</param>
    /// <remarks>
    /// The samples are training input, not learned state: they are carried by <c>Clone</c> and <c>DeepCopy</c> so a
    /// framework that copies the model before training still adapts, but they are not written by <c>Serialize</c>.
    /// </remarks>
    void SetTargetDomainData(Matrix<T> targetInputs);

    /// <summary>
    /// Removes previously attached target-domain samples, so <c>Train(x, y)</c> fits on the source domain only.
    /// </summary>
    void ClearTargetDomainData();

    /// <summary>
    /// Gets whether the most recent training run aligned the representation to target-domain samples.
    /// </summary>
    bool IsDomainAdapted { get; }

    /// <summary>
    /// Gets the name of the alignment procedure, for example "DANN (gradient reversal)".
    /// </summary>
    string AdaptationMethod { get; }

    /// <summary>
    /// Computes the learned hidden representation (the feature extractor output) for the given samples.
    /// </summary>
    /// <param name="inputs">Samples to embed, one per row.</param>
    /// <returns>The hidden features, one row per sample.</returns>
    Matrix<T> ExtractFeatures(Matrix<T> inputs);
}

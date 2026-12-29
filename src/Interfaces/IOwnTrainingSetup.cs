namespace AiDotNet.Interfaces;

/// <summary>
/// A tensor model whose <c>Train</c> takes one optimizer step on a batch with an optimizer it owns, so a caller that
/// loops over epochs and batches trains it with the setup its options or paper declare.
/// </summary>
/// <typeparam name="T">The numeric type of the model.</typeparam>
internal interface IOwnTrainingSetup<T> : IFullModel<T, Tensor<T>, Tensor<T>>
{
    /// <summary>Whether the model chose its optimizer itself, rather than taking the library's default.</summary>
    bool DeclaresTrainingOptimizer { get; }

    /// <summary>
    /// Whether comparing <c>Predict</c> with the targets measures how well the model has learned. It does not for a
    /// model that samples its output, which also makes each comparison expensive.
    /// </summary>
    bool HasValidationScore { get; }

    /// <summary>The optimizer <c>Train</c> steps with, created now if the model creates it lazily.</summary>
    IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> ResolveTrainingOptimizer();

    /// <summary>The loss of the last <c>Train</c> call.</summary>
    T GetLastLoss();

    /// <summary>Tells the optimizers how long the coming run is, so that a paper's learning-rate schedule spans it.</summary>
    /// <param name="steps">The <c>Train</c> calls that step the optimizer, or 0 when that is not known.</param>
    /// <param name="epochs">The epochs.</param>
    void BeginTrainingRun(long steps, long epochs);

    /// <summary>
    /// The <c>Train</c> calls after which running statistics, as of batch normalization, have forgotten their starting
    /// values, or 0 without any. Until then <c>Predict</c> can score at chance while the training loss falls.
    /// </summary>
    long StatisticsSettlingSteps { get; }

    /// <summary>Ends an epoch, so learning-rate schedules that step per epoch advance.</summary>
    /// <param name="epochLoss">The epoch's loss, for a schedule that follows a metric.</param>
    void EndTrainingEpoch(T epochLoss);
}

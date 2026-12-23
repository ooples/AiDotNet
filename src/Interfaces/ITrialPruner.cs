using AiDotNet.Models;

namespace AiDotNet.Interfaces;

/// <summary>
/// Decides, while a hyperparameter trial is still training, whether the trial is worth finishing.
/// </summary>
/// <typeparam name="T">The numeric type of the scores.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A search tries many settings, and bad ones often look bad after a few epochs. A pruner stops
/// those early, so that the time goes to better ones. <c>TrialPruner</c> has the usual rules; implement this interface for a
/// rule of your own, and set it as <c>HyperparameterSearchOptions.Pruner</c>.</para>
/// </remarks>
public interface ITrialPruner<T>
{
    /// <summary>
    /// Gets whether the pruner takes a higher value for the better one. A search whose metric runs the other way reports its
    /// scores negated.
    /// </summary>
    bool Maximize { get; }

    /// <summary>Records a trial's score so far and says whether to stop the trial.</summary>
    /// <param name="trial">The trial.</param>
    /// <param name="step">How many epochs the trial has been trained for, starting at 1.</param>
    /// <param name="value">Its validation score after them.</param>
    /// <returns><c>true</c> to stop the trial. The answer after a trial's last epoch is not used.</returns>
    bool ReportAndCheckPrune(HyperparameterTrial<T> trial, int step, T value);

    /// <summary>Forgets every trial. A search calls it before its first one.</summary>
    void Reset();
}

namespace AiDotNet.Models.Options;

/// <summary>
/// Stochastic variance-reduced gradient (SVRG; Johnson &amp; Zhang, 2013) settings for a gradient-based optimizer.
/// </summary>
/// <remarks>
/// <para>
/// From epoch <see cref="StartEpoch"/> on, training keeps an anchor copy of the parameters and the full-training-set mean
/// gradient at that anchor. Every <see cref="RefreshEveryEpochs"/> epochs (counted from <see cref="StartEpoch"/>), at the
/// start of the epoch, the anchor is replaced by the current parameters and the full gradient is recomputed with one pass
/// over the training data, each batch's mean-loss gradient weighted by its share of the samples; that pass takes no
/// optimizer step. Each training step of an active epoch then replaces its mini-batch gradient <c>g</c> by
/// <c>g + g_full - g_anchor</c>, where <c>g_anchor</c> is the gradient of the same batch's loss at the anchor parameters.
/// Gradient clipping and the optimizer's own update run after the correction, so every gradient-based optimizer can use it.
/// </para>
/// <para><b>For Beginners:</b> A mini-batch gradient is a noisy estimate of the true gradient. SVRG subtracts the part of
/// that noise it can predict from a fixed reference point, which lets training settle closer to a minimum late in a run.
/// Each step costs about one extra forward and backward pass, and each refresh one pass over the training data.</para>
/// </remarks>
public sealed class VarianceReductionOptions
{
    /// <summary>The zero-based epoch at which the correction starts. Default 0.</summary>
    public int StartEpoch { get; set; }

    /// <summary>How many epochs pass between anchor refreshes, counted from <see cref="StartEpoch"/>. Default 5.</summary>
    public int RefreshEveryEpochs { get; set; } = 5;

    /// <summary>Checks that the settings are in range.</summary>
    /// <exception cref="ArgumentOutOfRangeException"><see cref="StartEpoch"/> is negative or <see cref="RefreshEveryEpochs"/>
    /// is less than one.</exception>
    public void Validate()
    {
        if (StartEpoch < 0)
            throw new ArgumentOutOfRangeException(nameof(StartEpoch), StartEpoch, "StartEpoch must be zero or greater.");
        if (RefreshEveryEpochs < 1)
            throw new ArgumentOutOfRangeException(nameof(RefreshEveryEpochs), RefreshEveryEpochs, "RefreshEveryEpochs must be at least one.");
    }
}

namespace AiDotNet.Models.Options;

/// <summary>
/// The moving average of a detector's weights that is kept while it trains and used for everything else.
/// </summary>
/// <remarks>
/// <para>
/// After step n the average moves toward the trained weights with the decay <c>Decay * (1 - exp(-n / WarmupSteps))</c>, as in the
/// ModelEMA of ultralytics and of RT-DETR's authors, over the weights and the batch-norm statistics. Between training steps the
/// model holds the average: predictions, saved files, copies and <c>GetParameters</c> all see it, as the published checkpoints
/// do. The next step continues from the trained weights. Writing weights into the model starts a new average from them.
/// </para>
/// <para><b>For Beginners:</b> weights jump around a little at every training step. Their running average is steadier and usually
/// detects better. It costs memory for two more copies of the weights.</para>
/// </remarks>
public class WeightAveragingOptions
{
    /// <summary>Whether the average is kept. Default: true.</summary>
    public bool Enabled { get; set; } = true;

    /// <summary>The decay after the warmup, at least 0 and at most 1. Default: 0.9999.</summary>
    public double Decay { get; set; } = 0.9999;

    /// <summary>The time constant of the decay's rise from 0, in training steps; 0 uses the full decay at once. Default: 2000.</summary>
    public int WarmupSteps { get; set; } = 2000;

    /// <summary>Checks the settings.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is outside its range.</exception>
    public void Validate()
    {
        if (!(Decay >= 0 && Decay <= 1)) throw new ArgumentOutOfRangeException(nameof(Decay), Decay, "Decay must be between 0 and 1.");
        if (WarmupSteps < 0) throw new ArgumentOutOfRangeException(nameof(WarmupSteps), WarmupSteps, "WarmupSteps cannot be negative.");
    }
}

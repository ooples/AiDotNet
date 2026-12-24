namespace AiDotNet.Models.Options;

/// <summary>
/// The moving average of a detector's weights that is kept while it trains and used for everything else.
/// </summary>
/// <remarks>
/// <para>
/// This is an exponential moving average of the weights and the batch-norm statistics (Tarvainen and Valpola 2017, "Mean teachers
/// are better role models"): after training step n, <c>average = d(n) * average + (1 - d(n)) * weights</c>. The decay rises as
/// <c>d(n) = Decay * (1 - exp(-n / WarmupSteps))</c>, because an average that starts with a decay near 1 would keep the first
/// weights for thousands of steps. The defaults are the values in RT-DETR's published training configuration (Zhao et al. 2024).
/// </para>
/// <para>
/// Between training steps the model holds the average: predictions, saved files, copies and <c>GetParameters</c> all see it, as
/// the published checkpoints do. The next step continues from the trained weights. Writing weights into the model starts a new average from them.
/// </para>
/// <para><b>For Beginners:</b> weights jump around a little at every training step. Their running average is steadier and usually
/// detects better. It costs memory for two more copies of the weights.</para>
/// </remarks>
public class WeightAveragingOptions
{
    /// <summary>Creates the options with RT-DETR's published values.</summary>
    public WeightAveragingOptions()
    {
    }

    /// <summary>Copies every setting of <paramref name="other"/>.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public WeightAveragingOptions(WeightAveragingOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        Enabled = other.Enabled;
        Decay = other.Decay;
        WarmupSteps = other.WarmupSteps;
    }

    /// <summary>Whether the average is kept. Default: true.</summary>
    public bool Enabled { get; set; } = true;

    /// <summary>The decay after the warmup, at least 0 and at most 1. Default: 0.9999.</summary>
    public double Decay { get; set; } = 0.9999;

    /// <summary>The time constant of the decay's rise from 0, in training steps; 0 uses the full decay at once. Default: 2000.</summary>
    public int WarmupSteps { get; set; } = 2000;

    /// <summary>The decay of the average's update after training step <paramref name="step"/>, counted from 1.</summary>
    internal double DecayAt(long step) => WarmupSteps == 0 ? Decay : Decay * (1.0 - Math.Exp(-(double)step / WarmupSteps));

    /// <summary>Checks the settings.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is outside its range.</exception>
    public void Validate()
    {
        if (!(Decay >= 0 && Decay <= 1)) throw new ArgumentOutOfRangeException(nameof(Decay), Decay, "Decay must be between 0 and 1.");
        if (WarmupSteps < 0) throw new ArgumentOutOfRangeException(nameof(WarmupSteps), WarmupSteps, "WarmupSteps cannot be negative.");
    }
}

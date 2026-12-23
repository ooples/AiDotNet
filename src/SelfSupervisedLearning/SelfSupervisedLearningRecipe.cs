namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// The optimizer and the schedules a method was published with. <see cref="SelfSupervisedLearningConfig{T}"/> overrides any of
/// them.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> You only need this class to write a method of your own: return one from
/// <see cref="SelfSupervisedLearningMethodBase{T}.Recipe"/> to say how the method trains when the user sets nothing.</para>
/// </remarks>
public sealed class SelfSupervisedLearningRecipe
{
    /// <summary>Gets or sets the optimizer.</summary>
    public SelfSupervisedLearningOptimizerType Optimizer { get; set; } = SelfSupervisedLearningOptimizerType.AdamW;

    /// <summary>Gets or sets the number of epochs.</summary>
    public int Epochs { get; set; } = 100;

    /// <summary>Gets or sets the number of samples per step.</summary>
    public int BatchSize { get; set; } = 256;

    /// <summary>Gets or sets the learning rate for 256 samples.</summary>
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>Gets or sets the learning rate at the end of the cosine decay.</summary>
    public double FinalLearningRate { get; set; }

    /// <summary>Gets or sets the learning rate at the end of the cosine decay as a share of the scaled rate; it replaces
    /// <see cref="FinalLearningRate"/>.</summary>
    public double? FinalLearningRateShare { get; set; }

    /// <summary>Gets or sets whether the learning rate falls along a cosine.</summary>
    public bool CosineDecay { get; set; } = true;

    /// <summary>
    /// Gets or sets the shares of training after which the learning rate falls to a tenth, used without a cosine decay.
    /// </summary>
    public double[] DecaySteps { get; set; } = [];

    /// <summary>Gets or sets the number of epochs over which the learning rate rises from zero.</summary>
    public int WarmupEpochs { get; set; }

    /// <summary>Gets or sets whether the last step of the warmup already runs at the full rate (DINO), instead of the step after it.</summary>
    public bool WarmupEndsAtFullRate { get; set; }

    /// <summary>Gets or sets whether the learning rate changes only between epochs.</summary>
    public bool LearningRatePerEpoch { get; set; }

    /// <summary>Gets or sets the factor on the learning rate of parameters with one axis (Barlow Twins).</summary>
    public double BiasLearningRateFactor { get; set; } = 1;

    /// <summary>Gets or sets the weight decay.</summary>
    public double WeightDecay { get; set; }

    /// <summary>Gets or sets the weight decay at the end of training; null keeps it constant.</summary>
    public double? FinalWeightDecay { get; set; }

    /// <summary>Gets or sets whether parameters with one axis have no weight decay and no layer-wise scaling.</summary>
    public bool ExcludeBiasAndNormalization { get; set; } = true;

    /// <summary>Gets or sets the momentum of SGD and LARS.</summary>
    public double Momentum { get; set; } = 0.9;

    /// <summary>
    /// Gets or sets whether the momentum collects steps that already contain the learning rate (SimCLR's LARS) instead of
    /// gradients. The two differ while the rate changes.
    /// </summary>
    public bool RateInsideMomentum { get; set; }

    /// <summary>Gets or sets the first beta of Adam.</summary>
    public double Beta1 { get; set; } = 0.9;

    /// <summary>Gets or sets the second beta of Adam.</summary>
    public double Beta2 { get; set; } = 0.999;

    /// <summary>Gets or sets the largest norm of a gradient; 0 for no clipping.</summary>
    public double GradientClipNorm { get; set; }

    /// <summary>Gets or sets whether the norm is taken per parameter.</summary>
    public bool ClipPerParameter { get; set; }

    /// <summary>The cosine from <paramref name="start"/> to <paramref name="end"/> at a share of the way.</summary>
    internal static double Cosine(double start, double end, double progress)
        => end + (start - end) * 0.5 * (1 + Math.Cos(Math.PI * Math.Min(1, Math.Max(0, progress))));

    /// <summary>
    /// The learning rate at a point of training.
    /// </summary>
    /// <param name="peak">The rate after the warmup.</param>
    /// <param name="epoch">The current epoch, from 0.</param>
    /// <param name="step">The step within the epoch, from 0.</param>
    /// <param name="stepsPerEpoch">Steps of an epoch; null when unknown, then the rate changes only between epochs and the warmup
    /// starts at its first fraction instead of zero.</param>
    /// <param name="epochs">All epochs.</param>
    /// <param name="warmupEpochs">Epochs of the warmup.</param>
    /// <param name="end">The rate at the end of the decay.</param>
    /// <param name="cosine">Whether the rate falls along a cosine.</param>
    internal double RateAt(double peak, int epoch, int step, int? stepsPerEpoch, int epochs, int warmupEpochs, double end, bool cosine)
    {
        bool perEpoch = LearningRatePerEpoch || stepsPerEpoch is null;
        double position = perEpoch ? epoch : epoch + (double)step / (stepsPerEpoch ?? 1);
        if (position < warmupEpochs)
        {
            if (perEpoch) return peak * (epoch + 1) / warmupEpochs;
            int steps = warmupEpochs * (stepsPerEpoch ?? 1);
            return peak * position / warmupEpochs * (WarmupEndsAtFullRate && steps > 1 ? steps / (steps - 1.0) : 1);
        }

        if (cosine) return Cosine(peak, end, (position - warmupEpochs) / Math.Max(1, epochs - warmupEpochs));
        return peak * Math.Pow(0.1, DecaySteps.Count(share => position >= share * epochs));
    }
}

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>Settings of the MoCo methods. A value left at null takes the published one.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> The queue holds the wrong answers; a longer one makes the task harder.</para>
/// </remarks>
public class MoCoConfig
{
    /// <summary>Gets or sets the number of keys in the queue; MoCo v3 has none. Default: 65536.</summary>
    public int? QueueSize { get; set; }

    /// <summary>Gets or sets the momentum of the key encoder, at the start of training for MoCo v3. Default: 0.999, and 0.99 in MoCo v3.</summary>
    public double? Momentum { get; set; }

    /// <summary>Gets or sets whether the projector has two layers instead of one. Default: false in MoCo, true in MoCo v2.</summary>
    public bool? UseMLPProjector { get; set; }

    /// <summary>Gets the settings that were set, as a dictionary.</summary>
    public IDictionary<string, object> GetConfiguration()
    {
        var config = new Dictionary<string, object>();
        if (QueueSize.HasValue) config["queueSize"] = QueueSize.Value;
        if (Momentum.HasValue) config["momentum"] = Momentum.Value;
        if (UseMLPProjector.HasValue) config["useMLPProjector"] = UseMLPProjector.Value;
        return config;
    }

    /// <summary>Creates a copy of these settings.</summary>
    public MoCoConfig Clone() => (MoCoConfig)MemberwiseClone();

    /// <summary>Throws when a value is outside its range.</summary>
    public void Validate()
    {
        SelfSupervisedLearningConfig<double>.RequirePositive(QueueSize, nameof(QueueSize));
        if (Momentum is { } givenMomentum && !(givenMomentum >= 0 && givenMomentum <= 1))
            throw new ArgumentOutOfRangeException(nameof(Momentum), givenMomentum, "The value must be from 0 to 1.");
    }
}

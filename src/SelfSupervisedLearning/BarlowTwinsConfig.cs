namespace AiDotNet.SelfSupervisedLearning;

/// <summary>Settings of <see cref="BarlowTwins{T}"/>. A value left at null takes the published one.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> Lambda says how much it counts that no two outputs say the same.</para>
/// </remarks>
public class BarlowTwinsConfig
{
    /// <summary>Gets or sets the weight of the correlations between different outputs. Default: 0.0051.</summary>
    public double? Lambda { get; set; }

    /// <summary>Gets the settings that were set, as a dictionary.</summary>
    public IDictionary<string, object> GetConfiguration()
    {
        var config = new Dictionary<string, object>();
        if (Lambda.HasValue) config["lambda"] = Lambda.Value;
        return config;
    }

    /// <summary>Creates a copy of these settings.</summary>
    public BarlowTwinsConfig Clone() => (BarlowTwinsConfig)MemberwiseClone();

    /// <summary>Throws when a value is outside its range.</summary>
    public void Validate()
    {
        SelfSupervisedLearningConfig<double>.RequireNotNegative(Lambda, nameof(Lambda));
    }
}

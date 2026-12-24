namespace AiDotNet.SelfSupervisedLearning;

/// <summary>Settings of <see cref="SimSiam{T}"/>. A value left at null takes the published one.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> The predictor is a small network with a narrow middle.</para>
/// </remarks>
public class SimSiamConfig
{
    /// <summary>Gets or sets the width of the predictor's hidden layer. Default: 512.</summary>
    public int? PredictorHiddenDimension { get; set; }

    /// <summary>Gets or sets whether the predictor keeps the full learning rate, which improves the result slightly in the paper. Default: false.</summary>
    public bool? ConstantPredictorLearningRate { get; set; }

    /// <summary>Gets the settings that were set, as a dictionary.</summary>
    public IDictionary<string, object> GetConfiguration()
    {
        var config = new Dictionary<string, object>();
        if (PredictorHiddenDimension.HasValue) config["predictorHiddenDimension"] = PredictorHiddenDimension.Value;
        if (ConstantPredictorLearningRate.HasValue) config["constantPredictorLearningRate"] = ConstantPredictorLearningRate.Value;
        return config;
    }

    /// <summary>Creates a copy of these settings.</summary>
    public SimSiamConfig Clone() => (SimSiamConfig)MemberwiseClone();

    /// <summary>Throws when a value is outside its range.</summary>
    public void Validate()
    {
        SelfSupervisedLearningConfig<double>.RequirePositive(PredictorHiddenDimension, nameof(PredictorHiddenDimension));
    }
}

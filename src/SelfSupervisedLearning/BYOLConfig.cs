namespace AiDotNet.SelfSupervisedLearning;

/// <summary>Settings of <see cref="BYOL{T}"/>. A value left at null takes the published one.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> The momentum says how slowly the teacher follows the student.</para>
/// </remarks>
public class BYOLConfig
{
    /// <summary>Gets or sets the momentum at the start. Default: 0.996, 0.99 up to 300 epochs and 0.97 up to 40.</summary>
    public double? BaseMomentum { get; set; }

    /// <summary>Gets or sets the momentum at the end, reached along a cosine. Default: 1.</summary>
    public double? FinalMomentum { get; set; }

    /// <summary>Gets or sets the width of the predictor's hidden layer. Default: 4096.</summary>
    public int? PredictorHiddenDimension { get; set; }

    /// <summary>Gets the settings that were set, as a dictionary.</summary>
    public IDictionary<string, object> GetConfiguration()
    {
        var config = new Dictionary<string, object>();
        if (BaseMomentum.HasValue) config["baseMomentum"] = BaseMomentum.Value;
        if (FinalMomentum.HasValue) config["finalMomentum"] = FinalMomentum.Value;
        if (PredictorHiddenDimension.HasValue) config["predictorHiddenDimension"] = PredictorHiddenDimension.Value;
        return config;
    }

    /// <summary>Creates a copy of these settings.</summary>
    public BYOLConfig Clone() => (BYOLConfig)MemberwiseClone();

    /// <summary>Throws when a value is outside its range.</summary>
    public void Validate()
    {
        if (BaseMomentum is { } givenBaseMomentum && !(givenBaseMomentum >= 0 && givenBaseMomentum <= 1))
            throw new ArgumentOutOfRangeException(nameof(BaseMomentum), givenBaseMomentum, "The value must be from 0 to 1.");
        if (FinalMomentum is { } givenFinalMomentum && !(givenFinalMomentum >= 0 && givenFinalMomentum <= 1))
            throw new ArgumentOutOfRangeException(nameof(FinalMomentum), givenFinalMomentum, "The value must be from 0 to 1.");
        SelfSupervisedLearningConfig<double>.RequirePositive(PredictorHiddenDimension, nameof(PredictorHiddenDimension));
    }
}

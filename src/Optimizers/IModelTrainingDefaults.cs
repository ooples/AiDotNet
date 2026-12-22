namespace AiDotNet.Optimizers;

/// <summary>
/// Model options that carry the learning rate and weight decay the model trains with when it is given no optimizer.
/// A value the user set wins over the paper's, and the paper's over the documented default.
/// </summary>
internal interface IModelTrainingDefaults
{
    /// <summary>The learning rate that was set, or null.</summary>
    double? LearningRate { get; }

    /// <summary>The weight decay that was set, or null.</summary>
    double? WeightDecay { get; }

    /// <summary>The learning rate when neither the user nor the paper states one.</summary>
    double DefaultLearningRate { get; }

    /// <summary>The weight decay when neither the user nor the paper states one.</summary>
    double DefaultWeightDecay { get; }
}

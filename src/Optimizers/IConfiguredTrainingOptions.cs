namespace AiDotNet.Optimizers;

/// <summary>
/// Options whose learning rate and weight decay reach the model's paper optimizer when the caller changes them.
/// </summary>
/// <remarks>
/// The factory finds these settings on other options types by name, which no analyzer can follow, so they look unread
/// (ADNOPT001) wherever the models do not also read them themselves. Reading them through this contract is visible.
/// </remarks>
internal interface IConfiguredTrainingOptions
{
    /// <summary>The learning rate.</summary>
    double LearningRate { get; }

    /// <summary>The weight decay.</summary>
    double WeightDecay { get; }
}

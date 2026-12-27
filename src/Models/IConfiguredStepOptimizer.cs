namespace AiDotNet.Models;

/// <summary>A model that may hold the optimizer it was given only as the one its training step uses.</summary>
internal interface IConfiguredStepOptimizer
{
    /// <summary>The field that holds that optimizer, or null when none was configured.</summary>
    string? ConfiguredOptimizerField { get; }
}

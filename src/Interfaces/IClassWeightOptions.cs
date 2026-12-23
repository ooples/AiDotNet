using AiDotNet.Enums;

namespace AiDotNet.Interfaces;

/// <summary>Options of a classifier that can weigh its classes.</summary>
/// <remarks>
/// Only classifiers that use class weights have options implementing this, so a weight cannot be set where it would
/// be ignored.
/// </remarks>
public interface IClassWeightOptions
{
    /// <summary>Gets or sets how the classes are weighed.</summary>
    ClassWeightMode ClassWeightMode { get; set; }

    /// <summary>
    /// Gets or sets the weight per class label, for <see cref="Enums.ClassWeightMode.Custom"/>. A class that is not
    /// listed weighs 1.
    /// </summary>
    Dictionary<double, double>? ClassWeights { get; set; }

    /// <summary>Checks that the settings agree with each other.</summary>
    /// <exception cref="InvalidOperationException">
    /// Custom mode has no weights, weights are given in another mode, or a weight is NaN or infinite.
    /// </exception>
    void Validate();
}

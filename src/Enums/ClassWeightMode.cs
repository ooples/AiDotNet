namespace AiDotNet.Enums;

/// <summary>How a classifier weighs its classes during training.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> When one class is much rarer than the others, a model can score well by ignoring it.
/// Giving that class a higher weight makes mistakes on it cost more.</para>
/// </remarks>
public enum ClassWeightMode
{
    /// <summary>Every class weighs 1.</summary>
    None = 0,

    /// <summary>Each class weighs the row count divided by (the number of classes times its own row count).</summary>
    Balanced = 1,

    /// <summary>The weights are the ones given per label in the options' <c>ClassWeights</c>.</summary>
    Custom = 2,
}

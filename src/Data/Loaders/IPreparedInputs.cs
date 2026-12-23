using AiDotNet.Data.Transforms;
using AiDotNet.Enums;
using AiDotNet.Models.Inputs;

namespace AiDotNet.Data.Loaders;

/// <summary>What a loader did to its features before a model sees them, so that a build can repeat it on new inputs.</summary>
internal interface IPreparedInputs<T>
{
    /// <summary>Whether and how a model built from the loader repeats it.</summary>
    NewInputTransformation NewInputs { get; }

    /// <summary>The fixed scaling, with the user's limits; null when there is none. It comes before the transform.</summary>
    InputScaling? Scaling { get; }

    /// <summary>A transform <see cref="SourceFeatures"/> went through before this loader got them, or null.</summary>
    LoaderTransform<T>? EarlierTransform { get; }

    /// <summary>A transform that still has to learn from the training rows, or null.</summary>
    ITransform<T[], T[]>? UnfittedTransform { get; }

    /// <summary>The features before <see cref="UnfittedTransform"/>.</summary>
    Tensor<T>? SourceFeatures { get; }

    /// <summary>The row data before <see cref="UnfittedTransform"/>.</summary>
    TrainingRowData<T, Tensor<T>, Tensor<T>>? SourceRowData { get; }

    /// <summary>The transform the loader's own features went through, with its statistics, or null.</summary>
    LoaderTransform<T>? AppliedTransform { get; }
}

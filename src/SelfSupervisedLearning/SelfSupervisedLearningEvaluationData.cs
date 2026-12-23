using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>Labelled data that measures during pretraining how useful the encoder's output is.</summary>
/// <typeparam name="T">The numeric type used for computations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A simple classifier learns from the first set and is tested on the second. The encoder never sees the
/// labels.</para>
/// </remarks>
public sealed class SelfSupervisedLearningEvaluationData<T>
{
    /// <summary>Creates the data.</summary>
    /// <param name="trainingData">Samples the classifiers learn from.</param>
    /// <param name="trainingLabels">Their classes, from 0.</param>
    /// <param name="validationData">Samples the classifiers are tested on.</param>
    /// <param name="validationLabels">Their classes, from 0.</param>
    public SelfSupervisedLearningEvaluationData(Tensor<T> trainingData, int[] trainingLabels, Tensor<T> validationData, int[] validationLabels)
    {
        Guard.NotNull(trainingData);
        Guard.NotNull(trainingLabels);
        Guard.NotNull(validationData);
        Guard.NotNull(validationLabels);
        if (trainingLabels.Length == 0 || trainingData.Shape[0] != trainingLabels.Length)
            throw new ArgumentException("Every training sample needs one label.", nameof(trainingLabels));
        if (validationLabels.Length == 0 || validationData.Shape[0] != validationLabels.Length)
            throw new ArgumentException("Every validation sample needs one label.", nameof(validationLabels));
        if (trainingLabels.Concat(validationLabels).Any(label => label < 0))
            throw new ArgumentException("Labels start at 0.", nameof(trainingLabels));
        TrainingData = trainingData;
        TrainingLabels = trainingLabels;
        ValidationData = validationData;
        ValidationLabels = validationLabels;
    }

    /// <summary>Gets the samples the classifiers learn from.</summary>
    public Tensor<T> TrainingData { get; }

    /// <summary>Gets their classes.</summary>
    public int[] TrainingLabels { get; }

    /// <summary>Gets the samples the classifiers are tested on.</summary>
    public Tensor<T> ValidationData { get; }

    /// <summary>Gets their classes.</summary>
    public int[] ValidationLabels { get; }

    internal int Classes => Math.Max(TrainingLabels.Max(), ValidationLabels.Max()) + 1;
}

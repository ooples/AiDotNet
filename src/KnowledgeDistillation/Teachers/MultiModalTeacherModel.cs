using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.KnowledgeDistillation.Teachers;

/// <summary>
/// Multi-modal teacher that combines multiple input modalities (vision, text, audio).
/// </summary>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.Compression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Distilling the Knowledge in a Neural Network",
    "https://arxiv.org/abs/1503.02531",
    Year = 2015,
    Authors = "Geoffrey Hinton, Oriol Vinyals, Jeff Dean")]
[ComponentType(ComponentType.DistillationStrategy)]
[PipelineStage(PipelineStage.Training)]
public class MultiModalTeacherModel<T> : TeacherModelBase<Vector<T>, Vector<T>, T>
{
    private readonly ITeacherModel<Vector<T>, Vector<T>>[] _modalityTeachers;
    private readonly double[] _modalityWeights;
    private readonly Vector<T> _modalityWeightVector;

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <inheritdoc />
    public override int OutputDimension => _modalityTeachers[0].OutputDimension;

    public MultiModalTeacherModel(
        ITeacherModel<Vector<T>, Vector<T>>[] modalityTeachers,
        double[]? modalityWeights = null)
    {
        Guard.NotNull(modalityTeachers);
        _modalityTeachers = modalityTeachers;

        // Validate modality teachers array is non-empty
        if (_modalityTeachers.Length == 0)
            throw new ArgumentException("Modality teachers array cannot be empty", nameof(modalityTeachers));

        // Validate no teacher is null
        for (int i = 0; i < _modalityTeachers.Length; i++)
        {
            if (_modalityTeachers[i] == null)
                throw new ArgumentException($"Modality teacher at index {i} is null", nameof(modalityTeachers));
        }

        // Validate all teachers have the same output dimension
        int expectedOutputDim = _modalityTeachers[0].OutputDimension;
        for (int i = 1; i < _modalityTeachers.Length; i++)
        {
            if (_modalityTeachers[i].OutputDimension != expectedOutputDim)
                throw new ArgumentException(
                    $"Modality teacher at index {i} has OutputDimension {_modalityTeachers[i].OutputDimension}, " +
                    $"but expected {expectedOutputDim} (from teacher 0). " +
                    $"All modality teachers must have the same OutputDimension.",
                    nameof(modalityTeachers));
        }

        // Set or validate modality weights
        if (modalityWeights == null)
        {
            _modalityWeights = Enumerable.Repeat(1.0 / modalityTeachers.Length, modalityTeachers.Length).ToArray();
        }
        else
        {
            if (modalityWeights.Length != modalityTeachers.Length)
                throw new ArgumentException(
                    $"Modality weights length ({modalityWeights.Length}) must match number of teachers ({modalityTeachers.Length})",
                    nameof(modalityWeights));
            _modalityWeights = modalityWeights;
        }

        _modalityWeightVector = Tensor<double>.FromVector(new Vector<double>(_modalityWeights)).Cast<T>().ToVector();
    }

    /// <summary>
    /// Gets combined logits from all modality teachers.
    /// </summary>
    /// <param name="input">Input data.</param>
    /// <returns>Combined logits from all modalities.</returns>
    /// <remarks>
    /// <para><b>Architecture Note:</b> Returns raw combined logits. Temperature scaling and softmax
    /// are handled by distillation strategies, not by the teacher model.</para>
    /// </remarks>
    public override Vector<T> GetLogits(Vector<T> input)
    {
        var weightSpan = _modalityWeightVector.AsSpan();
        Vector<T>? combined = null;

        for (int i = 0; i < _modalityTeachers.Length; i++)
        {
            var logits = _modalityTeachers[i].GetLogits(input);
            var weighted = Engine.Multiply(logits, weightSpan[i]);
            combined = combined is null ? weighted : Engine.Add(combined, weighted);
        }

        return combined ?? new Vector<T>(_modalityTeachers[0].OutputDimension);
    }
}

using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation;

/// <summary>
/// A term a distillation step adds to the strategy's loss on the student's gradient tape (multi-token prediction,
/// feature distillation). <see cref="NeuralNetworks.NeuralNetworkBase{T}"/> brackets every distillation step's forward
/// with <see cref="BeginStep"/> and <see cref="EndStep"/>, in both the per-batch and the accumulated step.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal interface IDistillationAuxiliaryObjective<T>
{
    /// <summary>The weight of the strategy's own loss beside this term (1 leaves it unchanged).</summary>
    double MainLossWeight { get; }

    /// <summary>Called with the step's (or micro-batch's) student input, and its ground-truth targets when the step has
    /// them, before the student's forward.</summary>
    void BeginStep(Tensor<T> input, Tensor<T>? labels);

    /// <summary>
    /// Called once the student's main training forward has finished, before any objective's
    /// <see cref="ComputeTapeLoss"/>: an objective that reads that forward's intermediate features takes them here, so
    /// the forwards another objective runs while computing its term (multi-token prediction's heads call the student's
    /// output head again) are not taken for the main forward's.
    /// </summary>
    void CaptureMainForward();

    /// <summary>The term for the forward since <see cref="BeginStep"/>, on the tape, or null when it adds nothing.</summary>
    Tensor<T>? ComputeTapeLoss(Tensor<T> mainPrediction);

    /// <summary>Called after the step (or micro-batch), also when it throws.</summary>
    void EndStep();
}

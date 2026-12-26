namespace AiDotNet.Models;

/// <summary>
/// A model that can tell which of the networks it holds it saves itself, so that a construction record adds the weights of
/// the others and of no network twice.
/// </summary>
internal interface INestedWeightOwner
{
    /// <summary>Whether this model has weights a file must hold (an ONNX model's are in its own file).</summary>
    bool HasWeights { get; }

    /// <summary>Whether this model's file has the weights of <paramref name="nested"/> without a construction record.</summary>
    bool SavesWeightsOf(object nested);
}

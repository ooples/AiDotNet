using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

public abstract partial class NeuralNetworkModelTestBase<T>
{
    /// <summary>
    /// Why the saved model contains what it was trained on, for a model that predicts from stored examples, such as an
    /// associative memory. Null for every other model. Its documentation must say the same.
    /// </summary>
    protected virtual string? SavesTrainingExamplesBecause => null;

    /// <summary>
    /// Asserts that a network that was just trained does not pass on its training data when it is saved (#2760): neither
    /// a stored example, nor the last batch that a layer cached for its backward pass. Called from a test that has
    /// trained the network anyway, so that it adds one save and no training.
    /// </summary>
    private void AssertSavedNetworkHasNoTrainingExample(INeuralNetworkModel<T> network, Tensor<T> input, Tensor<T> target)
        => SavedTrainingExamples.Check(
            network.GetType().Name, network.Serialize(), input, target,
            SavedTrainingExamples.Preprocessed(network, input), SavesTrainingExamplesBecause, allowShortInput: true);
}

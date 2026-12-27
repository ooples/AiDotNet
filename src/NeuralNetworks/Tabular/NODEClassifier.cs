using AiDotNet.Attributes;
using System.Collections.Generic;
using AiDotNet.Interfaces;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// NODE implementation for classification tasks.
/// </summary>
/// <remarks>
/// <para>
/// NODEClassifier uses an ensemble of differentiable oblivious decision trees
/// for multi-class classification on tabular data.
/// </para>
/// <para>
/// <b>For Beginners:</b> Use NODE for classification when you want:
/// - Interpretable models (see feature importance via GetFeatureImportance())
/// - Tree-based structure with neural network trainability
/// - Good performance on tabular data with mixed feature types
///
/// Example:
/// <code>
/// var options = new NODEOptions&lt;double&gt;
/// {
///     NumTrees = 20,
///     TreeDepth = 6
/// };
/// var classifier = new NODEClassifier&lt;double&gt;(numFeatures: 10, numClasses: 3, options);
///
/// var predictions = classifier.Predict(features);
/// var importance = classifier.GetFeatureImportance();
/// </code>
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data",
    "https://arxiv.org/abs/1909.06312",
    Year = 2020,
    Authors = "Popov, S., Morozov, S., & Babenko, A.")]
public class NODEClassifier<T> : NODEBase<T>
{
    private readonly int _numClasses;
    private readonly FullyConnectedLayer<T> _classificationHead;

    /// <summary>
    /// Gets the number of output classes.
    /// </summary>
    public int NumClasses => _numClasses;

    /// <summary>
    /// Creates an independent deep copy of this classifier, preserving all trainable parameters.
    /// </summary>
    public NODEClassifier<T> Clone()
    {
        var clone = new NODEClassifier<T>(NumFeatures, _numClasses, Options);
        clone.Deserialize(Serialize());
        return clone;
    }

    /// <summary>
    /// Initializes a new instance of the NODEClassifier class.
    /// </summary>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="numClasses">Number of output classes.</param>
    /// <param name="options">Model configuration options.</param>
    public NODEClassifier(
        int numFeatures,
        int numClasses,
        NODEOptions<T>? options = null)
        : base(numFeatures, options)
    {
        if (numClasses < 2)
        {
            throw new ArgumentException("Number of classes must be at least 2", nameof(numClasses));
        }

        _numClasses = numClasses;

        // Classification head maps from tree output to class logits
        _classificationHead = new FullyConnectedLayer<T>(
            TreeOutputDimension,
            numClasses,
            (IActivationFunction<T>?)null);
    }

    /// <summary>
    /// Performs the forward pass to get class logits.
    /// </summary>
    /// <param name="features">Input features [batch_size, num_features].</param>
    /// <returns>Class logits [batch_size, num_classes].</returns>
    public Tensor<T> Forward(Tensor<T> features)
    {
        var backboneOutput = ForwardBackbone(features);

        var logits = _classificationHead.Forward(backboneOutput);

        return logits;
    }

    /// <summary>
    /// Predicts class probabilities using softmax.
    /// </summary>
    public Tensor<T> PredictProbabilities(Tensor<T> features)
    {
        var logits = Forward(features);
        var probabilities = ApplySoftmax(logits);
        return probabilities;
    }

    /// <summary>
    /// Predicts the most likely class for each sample.
    /// </summary>
    public Vector<int> Predict(Tensor<T> features)
    {
        var probabilities = PredictProbabilities(features);
        int batchSize = probabilities.Shape[0];
        return TabularMetrics.ArgMaxRows(probabilities, batchSize, _numClasses);
    }

    /// <summary>
    /// Computes the cross-entropy loss.
    /// </summary>
    public T ComputeCrossEntropyLoss(Tensor<T> probabilities, Vector<int> targets)
    {
        int batchSize = probabilities.Shape[0];
        var epsilon = NumOps.FromDouble(1e-15);
        return TabularMetrics.MeanNegativeLogLikelihood(probabilities, targets, batchSize, _numClasses, epsilon);
    }

    /// <summary>
    /// Performs a single training step.
    /// </summary>
    public T TrainStep(Tensor<T> features, Vector<int> targets, T learningRate)
    {
        int batchSize = features.Shape[0];
        var labels = TabularTraining.OneHotTargets<T>(targets, batchSize, _numClasses);
        var epsilon = NumOps.FromDouble(1e-15);
        return TrainWithTape(
            () => TabularTraining.CrossEntropyObjective(PredictProbabilities(features), labels, epsilon),
            learningRate);
    }

    /// <summary>
    /// Computes classification accuracy.
    /// </summary>
    public T ComputeAccuracy(Tensor<T> features, Vector<int> targets)
    {
        var predictions = Predict(features);
        int correct = TabularMetrics.CountMatches(predictions, targets);
        return NumOps.FromDouble((double)correct / predictions.Length);
    }

    private Tensor<T> ApplySoftmax(Tensor<T> logits)
    {
        return Engine.Softmax(logits, -1);
    }

    /// <summary>
    /// Updates all parameters.
    /// </summary>
    public override void UpdateParameters(T learningRate)
    {
        base.UpdateParameters(learningRate);
        _classificationHead.UpdateParameters(learningRate);
    }

    /// <summary>
    /// Resets internal state.
    /// </summary>
    public override void ResetState()
    {
        base.ResetState();
        _classificationHead.ResetState();
    }
}

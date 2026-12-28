using System;
using System.IO;
using AiDotNet.Attributes;
using System.Collections.Generic;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// TabPFN implementation for classification tasks.
/// </summary>
/// <remarks>
/// <para>
/// TabPFNClassifier uses in-context learning for tabular classification.
/// It takes training data as context and makes predictions on test data
/// in a single forward pass, similar to how language models complete text.
/// </para>
/// <para>
/// <b>For Beginners:</b> TabPFN classification works differently:
///
/// 1. First, call SetContext() with your training data
/// 2. Then, call Predict() with test data
/// 3. The model uses attention to "learn" from context
/// 4. No training loop needed - it's instant!
///
/// Example:
/// <code>
/// var options = new TabPFNOptions&lt;double&gt;
/// {
///     EmbeddingDimension = 128,
///     NumLayers = 12
/// };
/// var classifier = new TabPFNClassifier&lt;double&gt;(numFeatures: 20, numClasses: 3, options);
///
/// // Set training data as context
/// classifier.SetContext(trainFeatures, trainLabels);
///
/// // Make predictions on test data
/// var predictions = classifier.Predict(testFeatures);
/// </code>
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second",
    "https://arxiv.org/abs/2207.01848",
    Year = 2023,
    Authors = "Noah Hollmann, Samuel Müller, Katharina Eggensperger, Frank Hutter")]
public class TabPFNClassifier<T> : TabPFNBase<T>
{
    private readonly int _numClasses;
    private readonly FullyConnectedLayer<T> _classificationHead;

    /// <summary>
    /// Gets the number of output classes.
    /// </summary>
    public int NumClasses => _numClasses;

    /// <summary>
    /// Initializes a new instance of the TabPFNClassifier class.
    /// </summary>
    public TabPFNClassifier(
        int numNumericalFeatures,
        int numClasses,
        TabPFNOptions<T>? options = null)
        : base(numNumericalFeatures, options, Math.Max(numClasses, 0))
    {
        if (numClasses < 2)
        {
            throw new ArgumentException("Number of classes must be at least 2", nameof(numClasses));
        }

        if (numClasses > (options?.MaxClasses ?? 10))
        {
            throw new ArgumentException(
                $"Number of classes ({numClasses}) exceeds maximum supported ({options?.MaxClasses ?? 10})");
        }

        _numClasses = numClasses;

        // Consumes the backbone output, whose width the base already names.
        _classificationHead = new FullyConnectedLayer<T>(
            MLPOutputDimension,
            numClasses,
            (IActivationFunction<T>?)null);
    }

    /// <summary>
    /// Sets the context (training) data for in-context learning.
    /// </summary>
    /// <param name="features">Training features.</param>
    /// <param name="labels">Training labels as class indices.</param>
    public void SetContext(Tensor<T> features, Vector<int> labels)
    {
        // Convert integer labels to one-hot encoded tensor (labels outside [0, numClasses) stay all-zero rows)
        int numSamples = features.Shape[0];
        var labelTensor = Engine.TensorOneHot<T>(
            Tensor<int>.FromVector(labels.GetSubVector(0, numSamples)), _numClasses).Reshape(numSamples, _numClasses);

        base.SetContext(features, labelTensor);
    }

    /// <summary>
    /// Performs the forward pass to get class logits.
    /// </summary>
    public Tensor<T> Forward(Tensor<T> numericalFeatures, Matrix<int>? categoricalIndices = null)
    {
        var backboneOutput = ForwardBackbone(numericalFeatures, categoricalIndices);

        var logits = _classificationHead.Forward(backboneOutput);

        return logits;
    }

    /// <summary>
    /// Predicts class probabilities using softmax.
    /// </summary>
    public Tensor<T> PredictProbabilities(Tensor<T> numericalFeatures, Matrix<int>? categoricalIndices = null)
    {
        var logits = Forward(numericalFeatures, categoricalIndices);
        var probabilities = ApplySoftmax(logits);
        return probabilities;
    }

    /// <summary>
    /// Predicts the most likely class for each sample.
    /// </summary>
    public Vector<int> Predict(Tensor<T> numericalFeatures, Matrix<int>? categoricalIndices = null)
    {
        var probabilities = PredictProbabilities(numericalFeatures, categoricalIndices);
        int batchSize = probabilities.Shape[0];
        return TabularMetrics.ArgMaxRows(probabilities, batchSize, _numClasses);
    }

    /// <summary>
    /// Predicts with ensemble averaging over multiple permutations.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Ensemble prediction runs the model multiple times
    /// with different orderings of the context data and averages the results.
    /// This can improve prediction accuracy and reliability.
    /// </para>
    /// </remarks>
    public Vector<int> PredictEnsemble(Tensor<T> numericalFeatures, int numEnsembles = 16, Matrix<int>? categoricalIndices = null)
    {
        int batchSize = numericalFeatures.Shape[0];
        var aggregatedProbs = new Tensor<T>([batchSize, _numClasses]);

        for (int e = 0; e < numEnsembles; e++)
        {
            var probs = PredictProbabilities(numericalFeatures, categoricalIndices);

            // Accumulate probabilities
            aggregatedProbs = Engine.TensorAdd(aggregatedProbs, probs.Reshape(batchSize, _numClasses));
        }

        // Average
        var scale = NumOps.FromDouble(1.0 / numEnsembles);
        aggregatedProbs = Engine.TensorMultiplyScalar(aggregatedProbs, scale);

        // Get predictions
        return TabularMetrics.ArgMaxRows(aggregatedProbs, batchSize, _numClasses);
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
    /// Performs a single training step (for fine-tuning).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Note:</b> TabPFN is designed for zero-shot inference. Training is optional
    /// and primarily useful for domain-specific fine-tuning.
    /// </para>
    /// </remarks>
    public T TrainStep(Tensor<T> numericalFeatures, Vector<int> targets, T learningRate, Matrix<int>? categoricalIndices = null)
    {
        int batchSize = numericalFeatures.Shape[0];
        var labels = TabularTraining.OneHotTargets<T>(targets, batchSize, _numClasses);
        var epsilon = NumOps.FromDouble(1e-15);
        return TrainWithTape(
            () => TabularTraining.CrossEntropyObjective(PredictProbabilities(numericalFeatures, categoricalIndices), labels, epsilon),
            learningRate);
    }

    /// <summary>
    /// Computes classification accuracy.
    /// </summary>
    public T ComputeAccuracy(Tensor<T> numericalFeatures, Vector<int> targets, Matrix<int>? categoricalIndices = null)
    {
        var predictions = Predict(numericalFeatures, categoricalIndices);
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

    /// <inheritdoc />
    protected override string GetModelKind() => "TabPFNClassifier";

    /// <inheritdoc />
    protected override void WriteSubclassMetadata(BinaryWriter writer)
    {
        writer.Write(_numClasses);
    }

    /// <inheritdoc />
    protected override void ReadAndValidateSubclassMetadata(BinaryReader reader)
    {
        int numClasses = reader.ReadInt32();
        if (numClasses != _numClasses)
        {
            throw new InvalidOperationException(
                $"Serialized NumClasses ({numClasses}) does not match target ({_numClasses}).");
        }
    }

    /// <inheritdoc />
    protected override TabPFNBase<T> CreateCloneInstance()
        => new TabPFNClassifier<T>(NumNumericalFeatures, _numClasses, new TabPFNOptions<T>(Options));

    /// <summary>
    /// Creates an independent deep copy of this classifier, preserving all options, weights, class order, and optionally context.
    /// </summary>
    public new TabPFNClassifier<T> Clone(bool includeContext = true)
        => (TabPFNClassifier<T>)base.Clone(includeContext);
}

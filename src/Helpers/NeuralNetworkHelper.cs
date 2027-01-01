namespace AiDotNet.Helpers;

/// <summary>
/// Provides helper methods for neural network operations including activation functions and loss functions.
/// </summary>
/// <typeparam name="T">The numeric type used in calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Neural networks are computing systems inspired by the human brain. They process information
/// through interconnected nodes (neurons) that transform input data using mathematical functions.
/// This helper class provides those mathematical functions needed to build neural networks.
/// </para>
/// </remarks>
public static class NeuralNetworkHelper<T>
{
    /// <summary>
    /// Provides operations for the numeric type T.
    /// </summary>
    private static readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Calculates the Euclidean distance between two vectors.
    /// </summary>
    /// <param name="v1">The first vector.</param>
    /// <param name="v2">The second vector.</param>
    /// <returns>A scalar value representing the Euclidean distance.</returns>
    /// <remarks>
    /// <para>For Beginners: Euclidean distance is the straight-line distance between two points in space.
    /// Think of it as measuring the length of a ruler placed between two points. This is used in many
    /// machine learning algorithms to measure how different two data points are.</para>
    /// </remarks>
    public static T EuclideanDistance(Vector<T> v1, Vector<T> v2)
    {
        return VectorHelper.EuclideanDistance(v1, v2);
    }

    /// <summary>
    /// Gets the default loss function based on the task type.
    /// </summary>
    /// <param name="taskType">The neural network task type.</param>
    /// <returns>An appropriate loss function for the task type.</returns>
    public static ILossFunction<T> GetDefaultLossFunction(NeuralNetworkTaskType taskType)
    {
        return taskType switch
        {
            NeuralNetworkTaskType.BinaryClassification => new BinaryCrossEntropyLoss<T>(),
            NeuralNetworkTaskType.MultiClassClassification => new CategoricalCrossEntropyLoss<T>(),
            NeuralNetworkTaskType.MultiLabelClassification => new BinaryCrossEntropyLoss<T>(),
            NeuralNetworkTaskType.Regression => new MeanSquaredErrorLoss<T>(),
            NeuralNetworkTaskType.SequenceToSequence => new MeanSquaredErrorLoss<T>(),
            NeuralNetworkTaskType.SequenceClassification => new CategoricalCrossEntropyLoss<T>(),
            NeuralNetworkTaskType.TimeSeriesForecasting => new MeanSquaredErrorLoss<T>(),
            NeuralNetworkTaskType.ImageClassification => new CategoricalCrossEntropyLoss<T>(),
            NeuralNetworkTaskType.ObjectDetection => new MeanSquaredErrorLoss<T>(),
            NeuralNetworkTaskType.ImageSegmentation => new DiceLoss<T>(),
            NeuralNetworkTaskType.NaturalLanguageProcessing => new CategoricalCrossEntropyLoss<T>(),
            NeuralNetworkTaskType.TextGeneration => new CategoricalCrossEntropyLoss<T>(),
            NeuralNetworkTaskType.ReinforcementLearning => new MeanSquaredErrorLoss<T>(),
            NeuralNetworkTaskType.AnomalyDetection => new MeanSquaredErrorLoss<T>(),
            NeuralNetworkTaskType.Recommendation => new MeanSquaredErrorLoss<T>(),
            NeuralNetworkTaskType.Clustering => new MeanSquaredErrorLoss<T>(),
            NeuralNetworkTaskType.DimensionalityReduction => new MeanSquaredErrorLoss<T>(),
            NeuralNetworkTaskType.Generative => new MeanSquaredErrorLoss<T>(),
            NeuralNetworkTaskType.SpeechRecognition => new CategoricalCrossEntropyLoss<T>(),
            NeuralNetworkTaskType.AudioProcessing => new MeanSquaredErrorLoss<T>(),
            NeuralNetworkTaskType.Translation => new CategoricalCrossEntropyLoss<T>(),
            NeuralNetworkTaskType.TokenClassification => new CategoricalCrossEntropyLoss<T>(),
            NeuralNetworkTaskType.Embedding => new CosineSimilarityLoss<T>(),
            _ => new MeanSquaredErrorLoss<T>() // Default to MSE for Custom or unknown types
        };
    }

    /// <summary>
    /// The default loss for a network whose classification head emits raw logits (no output activation): the
    /// with-logits form of <see cref="GetDefaultLossFunction"/>'s choice, which applies the activation inside the loss
    /// (log-softmax for mutually exclusive classes, sigmoid for binary or independent labels). Pairing a logits head
    /// with a probability loss uses values outside that loss's domain. A softmax head with a with-logits loss
    /// applies the activation twice and weakens the gradients.
    /// </summary>
    /// <param name="taskType">The neural network task type.</param>
    /// <returns>The with-logits loss for classification, sigmoid Dice for segmentation; otherwise <see cref="GetDefaultLossFunction"/>.</returns>
    /// <remarks>
    /// Derived from <see cref="GetDefaultLossFunction"/> rather than listing task types again, so every task that table
    /// gives a probability cross-entropy (sequence and token classification, NLP, text generation, speech recognition,
    /// translation as well as the classification tasks) gets its with-logits form, and the two can never disagree.
    /// Binary and multi-label tasks take sigmoid + BCE: a one-output softmax collapses to a constant 1, and independent
    /// labels are not mutually exclusive.
    /// </remarks>
    internal static ILossFunction<T> GetDefaultLogitsLossFunction(NeuralNetworkTaskType taskType)
        => GetDefaultLossFunction(taskType) switch
        {
            CategoricalCrossEntropyLoss<T> => new CrossEntropyWithLogitsLoss<T>(),
            BinaryCrossEntropyLoss<T> => new BinaryCrossEntropyWithLogitsLoss<T>(),
            DiceLoss<T> dice => new CompositeLossWithLogits<T>((dice, 1.0)),
            var other => other,
        };

    /// <summary>
    /// The default loss for a network that generates a raw-logits head unless the architecture supplies its own layers:
    /// the with-logits loss for the generated head, and the probability loss of <see cref="GetDefaultLossFunction"/> for
    /// supplied layers, whose head (typically ending in softmax or sigmoid) the network does not change. Pass a loss
    /// explicitly for a supplied head that emits logits.
    /// </summary>
    internal static ILossFunction<T> GetDefaultLossForGeneratedLogitsHead(NeuralNetworkArchitecture<T> architecture)
        => architecture.Layers is { Count: > 0 }
            ? GetDefaultLossFunction(architecture.TaskType)
            : GetDefaultLogitsLossFunction(architecture.TaskType);

    /// <summary>
    /// The default loss for a network whose output layer emits raw scores, chosen by the task its architecture
    /// declares: the with-logits cross-entropy of <see cref="GetDefaultLogitsLossFunction"/> when the task classifies,
    /// and <paramref name="otherwise"/> for every other task.
    /// </summary>
    /// <param name="architecture">The architecture, whose task chooses the loss; null leaves <paramref name="otherwise"/>.</param>
    /// <param name="otherwise">The network's own loss for tasks that do not classify.</param>
    /// <remarks>
    /// Squared error on class scores treats a label as a regression target and does not train a classifier the way
    /// its paper does. Only classification tasks change, so a network that regresses or embeds keeps its loss.
    /// </remarks>
    internal static ILossFunction<T> GetDefaultLossForRawScoreHead(NeuralNetworkArchitecture<T>? architecture, ILossFunction<T> otherwise)
        => architecture is not null && IsClassificationTask(architecture.TaskType)
            ? GetDefaultLogitsLossFunction(architecture.TaskType)
            : otherwise;

    /// <summary>True for the tasks whose targets are class labels.</summary>
    internal static bool IsClassificationTask(NeuralNetworkTaskType taskType) => taskType is NeuralNetworkTaskType.BinaryClassification
        or NeuralNetworkTaskType.MultiClassClassification or NeuralNetworkTaskType.MultiLabelClassification
        or NeuralNetworkTaskType.SequenceClassification or NeuralNetworkTaskType.ImageClassification;

    /// <summary>
    /// The output activation of a default stack, so that the network's loss reads what it expects: sigmoid for the losses
    /// over independent probabilities (binary cross-entropy, Dice), softmax for categorical cross-entropy, none for a
    /// loss that reads raw scores. The network then predicts raw scores, as ResNet and VGG do.
    /// </summary>
    /// <param name="taskType">The neural network task type.</param>
    /// <param name="loss">The loss the network trains with, or null for the task's default.</param>
    /// <param name="usual">The stack's activation for this task. Softmax and sigmoid stay, except softmax over independent labels.</param>
    /// <returns>The activation of the output layer.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> A loss that compares probabilities learns nothing useful from raw scores, so the last layer has to turn its scores into probabilities first.</para>
    /// </remarks>
    internal static IActivationFunction<T> GetHeadActivation(
        NeuralNetworkTaskType taskType, ILossFunction<T>? loss, IActivationFunction<T> usual)
    {
        loss ??= GetDefaultLossFunction(taskType);
        // These losses apply the sigmoid or softmax themselves.
        if (loss is BinaryCrossEntropyWithLogitsLoss<T> or CrossEntropyWithLogitsLoss<T> or CompositeLossWithLogits<T>)
            return new IdentityActivation<T>();
        bool labels = taskType == NeuralNetworkTaskType.MultiLabelClassification;
        if (usual is not IdentityActivation<T> && !labels) return usual;
        return loss switch
        {
            BinaryCrossEntropyLoss<T> or DiceLoss<T> => new SigmoidActivation<T>(),
            CategoricalCrossEntropyLoss<T> when !labels => new SoftmaxActivation<T>(),
            _ => usual is SoftmaxActivation<T> ? new SigmoidActivation<T>() : usual,
        };
    }

    /// <summary>
    /// The loss for a binary judge whose generated head must stay a raw score, such as a GAN's discriminator whose
    /// gradient penalty is defined on the score; null when the network's own default applies.
    /// </summary>
    internal static ILossFunction<T>? GetRawScoreLoss(NeuralNetworkArchitecture<T> architecture)
        => architecture.TaskType == NeuralNetworkTaskType.BinaryClassification && architecture.Layers is not { Count: > 0 }
            ? new BinaryCrossEntropyWithLogitsLoss<T>()
            : null;

    /// <summary>
    /// Gets the default activation function based on the task type.
    /// </summary>
    /// <param name="taskType">The neural network task type.</param>
    /// <returns>An appropriate activation function for the task type.</returns>
    public static IActivationFunction<T> GetDefaultActivationFunction(NeuralNetworkTaskType taskType)
    {
        return taskType switch
        {
            NeuralNetworkTaskType.BinaryClassification => new SigmoidActivation<T>(),
            NeuralNetworkTaskType.MultiClassClassification => new SoftmaxActivation<T>(),
            NeuralNetworkTaskType.MultiLabelClassification => new SigmoidActivation<T>(),
            NeuralNetworkTaskType.Regression => new IdentityActivation<T>(),
            NeuralNetworkTaskType.SequenceToSequence => new IdentityActivation<T>(),
            NeuralNetworkTaskType.SequenceClassification => new SoftmaxActivation<T>(),
            NeuralNetworkTaskType.TimeSeriesForecasting => new IdentityActivation<T>(),
            NeuralNetworkTaskType.ImageClassification => new SoftmaxActivation<T>(),
            NeuralNetworkTaskType.ObjectDetection => new SigmoidActivation<T>(),
            NeuralNetworkTaskType.ImageSegmentation => new SigmoidActivation<T>(),
            NeuralNetworkTaskType.NaturalLanguageProcessing => new SoftmaxActivation<T>(),
            NeuralNetworkTaskType.TextGeneration => new SoftmaxActivation<T>(),
            NeuralNetworkTaskType.ReinforcementLearning => new TanhActivation<T>(),
            NeuralNetworkTaskType.AnomalyDetection => new SigmoidActivation<T>(),
            NeuralNetworkTaskType.Recommendation => new IdentityActivation<T>(),
            NeuralNetworkTaskType.Clustering => new IdentityActivation<T>(),
            NeuralNetworkTaskType.DimensionalityReduction => new IdentityActivation<T>(),
            NeuralNetworkTaskType.Generative => new IdentityActivation<T>(),
            NeuralNetworkTaskType.SpeechRecognition => new SoftmaxActivation<T>(),
            NeuralNetworkTaskType.AudioProcessing => new IdentityActivation<T>(),
            NeuralNetworkTaskType.Translation => new SoftmaxActivation<T>(),
            NeuralNetworkTaskType.Embedding => new IdentityActivation<T>(),
            _ => new SigmoidActivation<T>() // Default to sigmoid for Custom or unknown types
        };
    }

    /// <summary>
    /// Gets the default vector activation function based on the task type.
    /// </summary>
    /// <param name="taskType">The neural network task type.</param>
    /// <returns>An appropriate vector activation function for the task type.</returns>
    public static IVectorActivationFunction<T> GetDefaultVectorActivationFunction(NeuralNetworkTaskType taskType)
    {
        return taskType switch
        {
            NeuralNetworkTaskType.BinaryClassification => new SigmoidActivation<T>(),
            NeuralNetworkTaskType.MultiClassClassification => new SoftmaxActivation<T>(),
            NeuralNetworkTaskType.MultiLabelClassification => new SigmoidActivation<T>(),
            NeuralNetworkTaskType.Regression => new IdentityActivation<T>(),
            NeuralNetworkTaskType.SequenceToSequence => new IdentityActivation<T>(),
            NeuralNetworkTaskType.SequenceClassification => new SoftmaxActivation<T>(),
            NeuralNetworkTaskType.TimeSeriesForecasting => new IdentityActivation<T>(),
            NeuralNetworkTaskType.ImageClassification => new SoftmaxActivation<T>(),
            NeuralNetworkTaskType.ObjectDetection => new SigmoidActivation<T>(),
            NeuralNetworkTaskType.ImageSegmentation => new SigmoidActivation<T>(),
            NeuralNetworkTaskType.NaturalLanguageProcessing => new SoftmaxActivation<T>(),
            NeuralNetworkTaskType.TextGeneration => new SoftmaxActivation<T>(),
            NeuralNetworkTaskType.ReinforcementLearning => new TanhActivation<T>(),
            NeuralNetworkTaskType.AnomalyDetection => new SigmoidActivation<T>(),
            NeuralNetworkTaskType.Recommendation => new IdentityActivation<T>(),
            NeuralNetworkTaskType.Clustering => new IdentityActivation<T>(),
            NeuralNetworkTaskType.DimensionalityReduction => new IdentityActivation<T>(),
            NeuralNetworkTaskType.Generative => new IdentityActivation<T>(),
            NeuralNetworkTaskType.SpeechRecognition => new SoftmaxActivation<T>(),
            NeuralNetworkTaskType.AudioProcessing => new IdentityActivation<T>(),
            NeuralNetworkTaskType.Translation => new SoftmaxActivation<T>(),
            NeuralNetworkTaskType.Embedding => new IdentityActivation<T>(),
            _ => new SigmoidActivation<T>() // Default to sigmoid for Custom or unknown types
        };
    }

    /// <summary>
    /// Applies the appropriate activation function to the output tensor based on the task type.
    /// </summary>
    /// <param name="output">The output tensor to apply activation to.</param>
    public static void ApplyOutputActivation(Tensor<T> output, NeuralNetworkArchitecture<T> architecture)
    {
        // Apply appropriate activation based on task type
        switch (architecture.TaskType)
        {
            case NeuralNetworkTaskType.BinaryClassification:
                // Apply sigmoid to the output
                ApplySigmoid(output);
                break;

            case NeuralNetworkTaskType.MultiClassClassification:
            case NeuralNetworkTaskType.ImageClassification:
            case NeuralNetworkTaskType.SequenceClassification:
            case NeuralNetworkTaskType.NaturalLanguageProcessing:
            case NeuralNetworkTaskType.TextGeneration:
            case NeuralNetworkTaskType.SpeechRecognition:
            case NeuralNetworkTaskType.Translation:
                // Apply softmax to the output
                ApplySoftmax(output);
                break;

            case NeuralNetworkTaskType.MultiLabelClassification:
            case NeuralNetworkTaskType.ObjectDetection:
            case NeuralNetworkTaskType.ImageSegmentation:
            case NeuralNetworkTaskType.AnomalyDetection:
                // Apply sigmoid to each output independently
                ApplySigmoid(output);
                break;

            case NeuralNetworkTaskType.ReinforcementLearning:
                // Apply tanh activation
                ApplyTanh(output);
                break;

            // For regression tasks and others, usually no activation or linear activation
            case NeuralNetworkTaskType.Regression:
            case NeuralNetworkTaskType.TimeSeriesForecasting:
            case NeuralNetworkTaskType.Recommendation:
            case NeuralNetworkTaskType.Clustering:
            case NeuralNetworkTaskType.DimensionalityReduction:
            case NeuralNetworkTaskType.Generative:
            case NeuralNetworkTaskType.AudioProcessing:
            case NeuralNetworkTaskType.Custom:
            case NeuralNetworkTaskType.SequenceToSequence:
            case NeuralNetworkTaskType.Embedding:
                // No activation (identity)
                break;

            default:
                // Default to no activation
                break;
        }
    }

    /// <summary>
    /// Applies the sigmoid activation function to all elements in a tensor.
    /// </summary>
    /// <param name="tensor">The tensor to apply sigmoid to.</param>
    private static void ApplySigmoid(Tensor<T> tensor)
    {
        // In-place overwrite of a [batch, outputs] tensor, kept off any active gradient tape.
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            AiDotNetEngine.Current.SigmoidInPlace(tensor);
        }
    }

    /// <summary>
    /// Applies the tanh activation function to all elements in a tensor.
    /// </summary>
    /// <param name="tensor">The tensor to apply tanh to.</param>
    private static void ApplyTanh(Tensor<T> tensor)
    {
        // In-place overwrite of a [batch, outputs] tensor, kept off any active gradient tape.
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            AiDotNetEngine.Current.TanhInPlace(tensor);
        }
    }

    /// <summary>
    /// Applies the softmax activation function to a tensor along the last dimension.
    /// </summary>
    /// <param name="tensor">The tensor to apply softmax to.</param>
    private static void ApplySoftmax(Tensor<T> tensor)
    {
        var result = AiDotNetEngine.Current.Softmax(tensor, -1);
        result.Data.Span.CopyTo(tensor.Data.Span);
    }

    /// <summary>
    /// Applies an activation function to a vector of values.
    /// </summary>
    /// <param name="input">The input vector to apply the activation function to.</param>
    /// <param name="scalarActivation">An optional scalar activation function.</param>
    /// <param name="vectorActivation">An optional vector activation function.</param>
    /// <returns>A new vector with the activation function applied.</returns>
    /// <remarks>
    /// <para>
    /// This method applies either a vector activation function, a scalar activation function,
    /// or no activation (identity) to the input vector, based on the provided parameters.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Activation functions are mathematical operations applied to the output
    /// of a neuron in a neural network. They introduce non-linearity, allowing the network to learn
    /// complex patterns. This method lets you apply different types of activation functions to a set of numbers:
    /// - Vector activation: applies the function to the whole set at once
    /// - Scalar activation: applies the function to each number individually
    /// - If no activation is specified, it returns the original numbers unchanged
    /// </para>
    /// </remarks>
    public static Vector<T> ApplyActivation(Vector<T> input, IActivationFunction<T>? scalarActivation = null, IVectorActivationFunction<T>? vectorActivation = null)
    {
        if (vectorActivation != null)
        {
            return vectorActivation.Activate(input);
        }
        else if (scalarActivation != null)
        {
            return input.Transform(scalarActivation.Activate);
        }
        else
        {
            return input; // Identity activation
        }
    }

    /// <summary>
    /// Applies an activation function to a tensor of values.
    /// </summary>
    /// <param name="input">The input tensor to apply the activation function to.</param>
    /// <param name="scalarActivation">An optional scalar activation function.</param>
    /// <param name="vectorActivation">An optional vector activation function.</param>
    /// <returns>A new tensor with the activation function applied.</returns>
    /// <exception cref="ArgumentException">Thrown when the input tensor is not rank-1 (vector).</exception>
    /// <remarks>
    /// <para>
    /// This method flattens the input tensor to a vector, applies the specified activation function,
    /// and then reconstructs the result as a tensor. It only works with rank-1 tensors (vectors).
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method is similar to the vector version above, but it works with
    /// tensors. A tensor is a more general mathematical object that can represent multi-dimensional data.
    /// In this case, we're working with a specific type of tensor that's essentially a vector (a list of numbers).
    /// The method converts the tensor to a vector, applies the activation function, and then converts it back to a tensor.
    /// </para>
    /// </remarks>
    public static Tensor<T> ApplyActivation(Tensor<T> input, IActivationFunction<T>? scalarActivation = null, IVectorActivationFunction<T>? vectorActivation = null)
    {
        if (input.Rank != 1)
            throw new ArgumentException("Input tensor must be rank-1 (vector).");

        Vector<T> inputVector = input.ToVector();
        Vector<T> outputVector = ApplyActivation(inputVector, scalarActivation, vectorActivation);

        return Tensor<T>.FromVector(outputVector);
    }
}

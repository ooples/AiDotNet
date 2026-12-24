using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Classification.Meta;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Validation;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

using AiDotNet.Models.Parameters;
namespace AiDotNet.Classification.MultiLabel;

/// <summary>
/// Implements the Classifier Chain approach for multi-label classification.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Classifier Chain is an extension of Binary Relevance that models label dependencies by training
/// classifiers in a chain, where each classifier uses the predictions of previous classifiers as
/// additional features.
/// </para>
/// <para>
/// <b>For Beginners:</b> Classifier Chain improves on Binary Relevance by capturing label correlations:
///
/// Consider predicting movie genres:
/// 1. First classifier asks: "Is this a sequel?" (uses only movie features)
/// 2. Second classifier asks: "Is this action?" (uses movie features + "is sequel" prediction)
/// 3. Third classifier asks: "Is this comedy?" (uses movie features + "is sequel" + "is action")
/// 4. And so on...
///
/// By including previous predictions as features, each classifier can learn from label dependencies.
/// For example, if a movie is classified as "sequel", the next classifier knows this and can adjust
/// its predictions accordingly (sequels are more likely to be action movies).
///
/// Pros:
/// - Captures label dependencies
/// - Still relatively simple to implement
/// - Often outperforms Binary Relevance
///
/// Cons:
/// - Chain order matters (different orders can give different results)
/// - Errors can propagate through the chain
/// - Order selection can be tricky
///
/// The chain order can be specified manually or determined randomly. For best results, consider
/// training multiple chains with different orders and combining their predictions (Ensemble of Classifier Chains).
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create Classifier Chain that captures label dependencies
///
/// // Prepare features and multi-label targets
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var labels = new Matrix&lt;double&gt;(new double[,] { { 1, 0, 1 }, { 1, 1, 0 }, { 0, 1, 1 }, { 0, 0, 1 } });
///
/// // Train chained classifiers where each uses previous predictions as features
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Matrix&lt;double&gt;&gt;()
///     .ConfigureModel(new ClassifierChainClassifier&lt;double&gt;())
///     .Build(features, labels);
///
/// // Predict label set with label correlation awareness
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 2.0, 3.0 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Classifier Chains for Multi-Label Classification", "https://doi.org/10.1007/s10994-011-5256-5", Year = 2011, Authors = "Jesse Read, Bernhard Pfahringer, Geoff Holmes, Eibe Frank")]
public partial class ClassifierChainClassifier<T> : MultiLabelClassifierBase<T>
{

    /// <inheritdoc />
    /// <remarks>The classifiers along the chain, in chain order. That order is load-bearing twice over: each link sees the previous links' predictions as features, and it is also the serialization order.</remarks>
    protected override void RegisterComponents()
    {
        if (_chainClassifiers is null) return;
        foreach (var classifier in _chainClassifiers)
        {
            RegisterParameterComponent(classifier);
        }
    }
    #region Fields

    /// <summary>
    /// Initializes a new instance with default settings using logistic regression as the base classifier.
    /// </summary>
    public ClassifierChainClassifier()
        : this(LabelChain.DefaultBase<T>)
    {
    }

    /// <summary>
    /// Factory function to create binary classifiers for each position in the chain.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This function creates new binary classifiers. The Classifier Chain
    /// creates one classifier per label, but unlike Binary Relevance, each classifier receives
    /// additional features from previous predictions in the chain.
    /// </para>
    /// </remarks>
    private readonly Func<IClassifier<T>> _classifierFactory;

    // The method of the last training or the loaded file, so changing the option later can't change a trained chain.
    private int _trainedMethod;

    /// <summary>
    /// The trained binary classifiers in chain order.
    /// </summary>
    private IClassifier<T>[]? _chainClassifiers;

    /// <summary>
    /// The order of labels in the chain (indices into the label array).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This determines which label is predicted first, second, etc.
    /// The order matters because later classifiers use earlier predictions as features.
    /// For example, if order is [2, 0, 1], then label 2 is predicted first (with no
    /// additional features), then label 0 (with label 2's prediction), then label 1
    /// (with labels 2 and 0's predictions).
    /// </para>
    /// </remarks>
    private int[]? _chainOrder;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance of the ClassifierChainClassifier class with a classifier factory.
    /// </summary>
    /// <param name="classifierFactory">A function that creates binary classifiers. Called once per label.</param>
    /// <param name="options">The order of the chain, cross-validation and what the links hand on; null for the defaults.</param>
    /// <param name="regularization">Regularization method to prevent overfitting.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> To create a Classifier Chain:
    ///
    /// 1. Provide a factory function that creates binary classifiers
    /// 2. Optionally specify the chain order (which label to predict first, second, etc.)
    ///
    /// Example usage:
    /// <code>
    /// // Logistic regression in natural order (0, 1, 2, ...)
    /// var chain = new ClassifierChainClassifier&lt;double&gt;();
    ///
    /// // Another base, label 2 first, then 0, then 1
    /// var chain2 = new ClassifierChainClassifier&lt;double&gt;(
    ///     () => new KNeighborsClassifier&lt;double&gt;(),
    ///     new ClassifierChainOptions&lt;double&gt; { Order = new[] { 2, 0, 1 } });
    ///
    /// // Random order; ChainOrder shows it after training
    /// var chain3 = new ClassifierChainClassifier&lt;double&gt;(
    ///     () => new KNeighborsClassifier&lt;double&gt;(),
    ///     new ClassifierChainOptions&lt;double&gt; { RandomOrder = true });
    /// </code>
    /// </para>
    /// </remarks>
    public ClassifierChainClassifier(
        Func<IClassifier<T>> classifierFactory,
        ClassifierChainOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ?? new ClassifierChainOptions<T>(), regularization)
    {
        Guard.NotNull(classifierFactory);
        _classifierFactory = classifierFactory;
        ChainOptions.Validate();
    }

    #endregion

    private ClassifierChainOptions<T> ChainOptions => (ClassifierChainOptions<T>)Options;

    #region Training

    /// <summary>
    /// Core implementation of multi-label training using Classifier Chain.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The multi-label target matrix.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method trains classifiers in a chain:
    ///
    /// 1. Determine the chain order (specified, random, or natural)
    /// 2. For each position in the chain:
    ///    a. Create the augmented feature matrix (original features + previous labels)
    ///    b. Train a binary classifier for that label
    ///    c. Store the classifier
    ///
    /// The key difference from Binary Relevance is the augmented features - each classifier
    /// after the first gets additional features representing previous labels in the chain.
    /// </para>
    /// </remarks>
    protected override void TrainMultiLabelCore(Matrix<T> x, Matrix<T> y)
    {
        int[] order = LabelChain.Order(ChainOptions, NumLabels, out int? usedSeed);
        _chainClassifiers = LabelChain.Train(x, Array.ConvertAll(order, y.GetColumn), _classifierFactory, ChainOptions);
        _chainOrder = order;
        UsedSeed = usedSeed;
        _trainedMethod = (int)ChainOptions.ChainMethod;
    }

    #endregion

    #region Prediction

    /// <summary>
    /// Predicts probabilities for each label for each sample.
    /// </summary>
    /// <param name="input">The input feature matrix.</param>
    /// <returns>A probability matrix where each row is a sample and each column is the probability of that label.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method predicts labels following the chain:
    ///
    /// 1. For the first classifier in the chain, predict using only original features
    /// 2. For each subsequent classifier:
    ///    a. Add the predictions from previous classifiers as additional features
    ///    b. Predict using the augmented features
    ///
    /// The predictions propagate through the chain, allowing later classifiers to benefit
    /// from the predictions of earlier ones.
    /// </para>
    /// <para>
    /// Later links get the predicted labels, 0 or 1, as in training. A base classifier that has no probabilities gives 0 or 1 in the
    /// result too.
    /// </para>
    /// </remarks>
    public override Matrix<T> PredictMultiLabelProbabilities(Matrix<T> input)
    {
        if (_chainClassifiers is not { } links || _chainOrder is not { } order)
        {
            throw new InvalidOperationException("Model must be trained before making predictions.");
        }

        if (order.Length == 0) return new Matrix<T>(input.Rows, 0);
        var results = LabelChain.Predict(input, links, (ClassifierChainMethod)_trainedMethod, LabelChainOutput.Probability);
        Array.Sort(order.ToArray(), results);
        return StackColumns(results);
    }

    #endregion

    #region Serialization

    #endregion

    #region Abstract Method Implementations

    /// <summary>
    /// Creates a new instance of the model with the specified parameters.
    /// </summary>
    /// <param name="parameters">The parameters to use.</param>
    /// <returns>A new instance of the classifier.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This creates a new Classifier Chain and distributes
    /// the provided parameters among its chain classifiers.
    /// </para>
    /// </remarks>
    public override IFullModel<T, Matrix<T>, Matrix<T>> WithParameters(Vector<T> parameters)
    {
        var clone = (ClassifierChainClassifier<T>)Clone();
        clone.SetParameters(parameters);
        return clone;
    }

    /// <summary>
    /// Computes gradients for gradient-based optimization.
    /// </summary>
    /// <param name="input">The input features.</param>
    /// <param name="target">The target labels.</param>
    /// <param name="lossFunction">The loss function (optional).</param>
    /// <returns>A concatenated gradient vector from all chain classifiers.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This computes gradients for each chain classifier and
    /// concatenates them into a single vector.
    /// </para>
    /// </remarks>
    public override Vector<T> ComputeGradients(Matrix<T> input, Matrix<T> target, ILossFunction<T>? lossFunction = null)
    {
        if (_chainClassifiers is null || _chainClassifiers.Length == 0 || _chainOrder is null)
        {
            return new Vector<T>(0);
        }

        var allGradients = new List<Tensor<T>>();
        for (int chainIdx = 0; chainIdx < _chainClassifiers.Length; chainIdx++)
        {
            var classifier = _chainClassifiers[chainIdx];
            var labelIdx = _chainOrder[chainIdx];

            // Binary labels for this label
            var binaryTarget = target.GetColumn(labelIdx);

            // Use augmented features to match training dimensions
            var previous = _chainOrder.Take(chainIdx).Select(target.GetColumn).ToArray();
            var augmentedX = LabelChain.Append(input, previous);
            var gradients = ((IGradientComputable<T, Matrix<T>, Vector<T>>)classifier).ComputeGradients(augmentedX, binaryTarget, lossFunction);
            if (gradients.Length > 0)
            {
                allGradients.Add(gradients.AsTensor());
            }
        }

        return allGradients.Count == 0
            ? new Vector<T>(0)
            : Engine.TensorConcatenate(allGradients.ToArray(), 0).ToVector();
    }

    /// <summary>
    /// Applies gradients to update model parameters.
    /// </summary>
    /// <param name="gradients">The gradients to apply.</param>
    /// <param name="learningRate">The learning rate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This distributes the gradient updates to each chain classifier.
    /// </para>
    /// </remarks>
    public override void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        if (_chainClassifiers is null || _chainClassifiers.Length == 0)
        {
            return;
        }

        int gradIndex = 0;
        foreach (var classifier in _chainClassifiers)
        {
            var classifierParams = ((IParameterizable<T, Matrix<T>, Vector<T>>)classifier).GetParameters();
            // This classifier's slice of the gradients (zero-padded when the gradients run out)
            int taken = Math.Min(classifierParams.Length, gradients.Length - gradIndex);
            var classifierGradients = taken <= 0
                ? new Vector<T>(classifierParams.Length)
                : FitToLength(gradients.GetSubVector(gradIndex, taken), classifierParams.Length);
            gradIndex += Math.Max(0, taken);

            ((IGradientComputable<T, Matrix<T>, Vector<T>>)classifier).ApplyGradients(classifierGradients, learningRate);
        }
    }

    #endregion

    #region Properties

    /// <summary>
    /// Gets the chain order used for training and prediction.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This tells you which label is predicted first, second, etc.
    /// Useful for understanding how predictions flow through the chain.
    /// </para>
    /// </remarks>
    public int[]? ChainOrder => _chainOrder?.ToArray();

    #endregion
}

using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Helpers;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Classification.Meta;

/// <summary>
/// Classifier Chain for multi-label classification.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Classifier Chain transforms a multi-label problem into a chain of binary
/// classification problems, where each classifier uses the predictions of
/// previous classifiers as additional features.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Classifier Chain captures label dependencies:
///
/// For labels A, B, C:
/// - Classifier 1: Predict A using features X
/// - Classifier 2: Predict B using features X + prediction of A
/// - Classifier 3: Predict C using features X + predictions of A and B
///
/// Benefits:
/// - Captures dependencies between labels
/// - Better than independent binary classifiers
///
/// Trade-offs:
/// - Order of chain matters (can use random order or learned order)
/// - Error propagation (early mistakes affect later predictions)
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create classifier chain for multi-label classification with dependencies
/// var options = new ClassifierChainOptions&lt;double&gt;();
///
/// // Prepare training data: 6 samples with 2 features
/// var features = new Matrix&lt;double&gt;(6, 2);
/// features[0, 0] = 1.0; features[0, 1] = 1.1;
/// features[1, 0] = 1.2; features[1, 1] = 0.9;
/// features[2, 0] = 0.8; features[2, 1] = 1.0;
/// features[3, 0] = 5.0; features[3, 1] = 5.1;
/// features[4, 0] = 5.2; features[4, 1] = 4.9;
/// features[5, 0] = 4.8; features[5, 1] = 5.0;
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train chained classifiers where each uses previous outputs as features
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ClassifierChain&lt;double&gt;())
///     .Build(features, labels);
///
/// // Predict using chained label dependencies
/// var newSample = new Matrix&lt;double&gt;(1, 2);
/// newSample[0, 0] = 1.1; newSample[0, 1] = 1.0;
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Classifier)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.MultiClassClassification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Classifier Chains for Multi-label Classification", "https://doi.org/10.1007/s10994-011-5256-5")]
public partial class ClassifierChain<T> : MetaClassifierBase<T>
{
    /// <summary>
    /// Initializes a new instance with default settings using logistic regression as the base estimator.
    /// </summary>
    public ClassifierChain()
        : this(LabelChain.DefaultBase<T>)
    {
    }

    /// <summary>
    /// Gets the chain-specific options.
    /// </summary>
    protected new ClassifierChainOptions<T> Options => (ClassifierChainOptions<T>)base.Options;

    /// <summary>
    /// The classifiers in the chain, one per label.
    /// </summary>
    private IClassifier<T>[]? _classifiers;

    /// <summary>
    /// The order of labels in the chain.
    /// </summary>
    private int[]? _order;

    /// <summary>
    /// Gets the number of labels (same as number of classes for multi-label).
    /// </summary>
    public int NumLabels => NumClasses;

    // The method of the last training or the loaded file, so changing the option later can't change a trained chain.
    private int _trainedMethod;

    /// <summary>
    /// Gets the order the chain was trained in, also when it was random: the label at each position, or null before training.
    /// </summary>
    public int[]? ChainOrder => _order?.ToArray();

    /// <summary>
    /// Gets or sets the label names if available.
    /// </summary>
    public string[]? LabelNames { get; set; }

    /// <summary>
    /// Initializes a new instance of the ClassifierChain class.
    /// </summary>
    /// <param name="estimatorFactory">Factory function to create base binary classifiers.</param>
    /// <param name="options">Configuration options for the classifier.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    public ClassifierChain(
        Func<IClassifier<T>> estimatorFactory,
        ClassifierChainOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ?? new ClassifierChainOptions<T>(), estimatorFactory, regularization)
    {
        Options.Validate();
    }

    /// <summary>
    /// Returns the model type identifier for this classifier.
    /// </summary>

    /// <summary>
    /// Trains the Classifier Chain on multi-label data.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="yMultiLabel">The multi-label target matrix (rows=samples, cols=labels).</param>
    public void TrainMultiLabel(Matrix<T> x, Matrix<T> yMultiLabel)
    {
        if (x.Rows != yMultiLabel.Rows)
        {
            throw new ArgumentException("Number of samples in X must match number of rows in Y.");
        }

        NumFeatures = x.Columns;
        NumClasses = yMultiLabel.Columns;
        TaskType = ClassificationTaskType.MultiLabel;

        // Only set class labels to 0..N-1 indices if not already set by Train()
        // This preserves caller labels when Train(x, y) calls TrainMultiLabel
        if (ClassLabels is null || ClassLabels.Length != NumClasses)
        {
            ClassLabels = NumClasses == 0 ? new Vector<T>(0) : Engine.TensorArange<T>(0, NumClasses, 1).ToVector();
        }

        int[] order = LabelChain.Order(Options, NumClasses, out int? usedSeed);
        var links = LabelChain.Train(x, Array.ConvertAll(order, yMultiLabel.GetColumn), CreateBaseEstimator, Options);
        _classifiers = new IClassifier<T>[NumClasses];
        for (int i = 0; i < order.Length; i++) _classifiers[order[i]] = links[i];
        _order = order;
        UsedSeed = usedSeed;
        _trainedMethod = (int)Options.ChainMethod;
    }

    /// <summary>
    /// Standard training method - converts single labels to multi-label format.
    /// </summary>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Number of samples in X must match length of y.");
        }

        NumFeatures = x.Columns;
        ClassLabels = ExtractClassLabels(y);
        NumClasses = ClassLabels.Length;
        TaskType = InferTaskType(y);

        // Convert to multi-label format (one-hot encoding)
        TrainMultiLabel(x, ClassMembership(y).ToMatrix());
    }

    /// <inheritdoc/>
    public override Vector<T> Predict(Matrix<T> input)
    {
        // For single-label prediction, return the class with highest probability
        var probs = PredictChain(input, LabelChainOutput.Rank);
        if (ClassLabels is null)
        {
            throw new InvalidOperationException("ClassLabels has not been initialized.");
        }

        return input.Rows == 0 ? new Vector<T>(0) : ClassIndicesToLabels(ArgMaxRows(probs));
    }

    /// <summary>
    /// Predicts multi-label output for the given input.
    /// </summary>
    /// <param name="input">The input features matrix.</param>
    /// <returns>A matrix of binary predictions for each label.</returns>
    public Matrix<T> PredictMultiLabel(Matrix<T> input) => PredictChain(input, LabelChainOutput.Label);

    /// <inheritdoc/>
    /// <remarks>A base classifier that has no probabilities gives 0 or 1.</remarks>
    public Matrix<T> PredictMultiLabelProbabilities(Matrix<T> input) => PredictChain(input, LabelChainOutput.Probability);

    private Matrix<T> PredictChain(Matrix<T> input, LabelChainOutput output)
    {
        if (_classifiers is not { } classifiers || _order is not { } order)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        if (order.Length == 0) return new Matrix<T>(input.Rows, 0);
        var results = LabelChain.Predict(
            LeadingColumns(input, NumFeatures), Array.ConvertAll(order, label => classifiers[label]), (ClassifierChainMethod)_trainedMethod, output);
        Array.Sort(order.ToArray(), results);
        return StackColumns(results);
    }

    /// <inheritdoc/>
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        return PredictMultiLabelProbabilities(input);
    }

    /// <inheritdoc/>
    public override Matrix<T> PredictLogProbabilities(Matrix<T> input)
    {
        // log(max(p, 1e-15))
        return base.PredictLogProbabilities(input);
    }
}

/// <summary>
/// Configuration options for Classifier Chain.
/// </summary>
/// <typeparam name="T">The data type used for calculations.</typeparam>
public class ClassifierChainOptions<T> : MetaClassifierOptions<T>
{
    /// <summary>
    /// Gets or sets the order of the labels in the chain: the label at each position, every label once.
    /// </summary>
    /// <value>Default is null: 0, 1, 2 and so on, or a random order with <see cref="RandomOrder"/>.</value>
    public int[]? Order { get; set; }

    /// <summary>
    /// Gets or sets whether the labels are put in random order. An <see cref="Order"/> wins over it.
    /// </summary>
    /// <value>Default is false. The order differs each time unless <see cref="ModelOptions.Seed"/> is set.</value>
    public bool RandomOrder { get; set; } = false;

    /// <summary>
    /// Gets or sets the number of folds that produce what each link learns from. Every fold is predicted by a model trained on the
    /// other folds.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Without folds, a link learns from the true earlier labels, but later it only gets predicted ones, which
    /// are sometimes wrong. With folds it learns from predictions too, so it trusts them only as far as they deserve. Training then
    /// takes about one more fit per fold and label. 5 is a common choice.
    /// </para>
    /// </remarks>
    /// <value>Default is null: learn from the true labels, as in the paper and in scikit-learn (cv=None). At least 2 otherwise.</value>
    public int? CrossValidationFolds { get; set; }

    /// <summary>
    /// Gets or sets what a link hands to the links after it.
    /// </summary>
    /// <remarks>
    /// Any choice but Predict suits a chain with <see cref="CrossValidationFolds"/>. Without them the links are trained on labels of
    /// 0 and 1 and later see values of another kind. Training fails when the base classifier can't give the value.
    /// </remarks>
    /// <value>Default is <see cref="ClassifierChainMethod.Predict"/>, as in scikit-learn (chain_method="predict").</value>
    public ClassifierChainMethod ChainMethod { get; set; } = ClassifierChainMethod.Predict;

    /// <summary>Checks the options that don't depend on the data.</summary>
    /// <exception cref="InvalidOperationException">An option is out of range.</exception>
    public void Validate()
    {
        if (CrossValidationFolds < 2)
            throw new InvalidOperationException($"CrossValidationFolds must be at least 2, or null, but is {CrossValidationFolds}.");
        if (!Enum.IsDefined(typeof(ClassifierChainMethod), ChainMethod))
            throw new InvalidOperationException($"ChainMethod has the unknown value {ChainMethod}.");
    }
}

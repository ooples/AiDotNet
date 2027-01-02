using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Classification.Meta;

/// <summary>
/// Voting classifier that combines multiple classifiers through voting.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Voting classifier combines predictions from multiple different classifiers
/// using either hard voting (majority vote) or soft voting (average probabilities).
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Voting combines predictions from multiple models:
///
/// Hard Voting:
/// - Each classifier votes for a class
/// - The class with most votes wins
/// - Example: [A, A, B] -> A wins (2 vs 1)
///
/// Soft Voting:
/// - Average the probability predictions
/// - Pick the class with highest average probability
/// - Generally works better when classifiers output calibrated probabilities
///
/// When to use:
/// - To combine different types of classifiers
/// - When you want to reduce the risk of a single bad model
/// - To leverage the strengths of different algorithms
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create voting classifier combining multiple models
/// var options = new VotingClassifierOptions&lt;double&gt;();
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
/// // Train multiple diverse classifiers
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new VotingClassifier&lt;double&gt;())
///     .Build(features, labels);
///
/// // Predict using majority vote or averaged probabilities
/// var newSample = new Matrix&lt;double&gt;(1, 2);
/// newSample[0, 0] = 1.1; newSample[0, 1] = 1.0;
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("The Strength of Weak Learnability", "https://doi.org/10.1007/BF00116037")]
public partial class VotingClassifier<T> : MetaClassifierBase<T>
{
    /// <summary>
    /// Initializes a new instance with default settings and three different kinds of members: a random forest,
    /// histogram gradient boosting and linear discriminant analysis. None of them needs scaled features.
    /// </summary>
    public VotingClassifier()
        : this(DefaultMembers.Mixed<T>())
    {
        _defaultMembers = true;
    }

    // True when the members are this model's own, which then follow its seed.
    [Scratch]
    private readonly bool _defaultMembers;

    /// <summary>
    /// Gets the voting-specific options.
    /// </summary>
    protected new VotingClassifierOptions<T> Options => (VotingClassifierOptions<T>)base.Options;

    /// <summary>
    /// The list of classifiers in the ensemble.
    /// </summary>
    private List<IClassifier<T>> _estimators = new();

    /// <summary>
    /// The weights for each classifier.
    /// </summary>
    private double[] _weights = Array.Empty<double>();

    /// <summary>
    /// Initializes a new instance of the VotingClassifier class.
    /// </summary>
    /// <param name="estimators">List of classifiers to combine.</param>
    /// <param name="options">Configuration options for the classifier.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    public VotingClassifier(
        IEnumerable<IClassifier<T>> estimators,
        VotingClassifierOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ?? new VotingClassifierOptions<T>(), null, regularization)
    {
        _estimators = estimators.ToList();
    }

    /// <summary>
    /// Returns the model type identifier for this classifier.
    /// </summary>

    /// <summary>
    /// Trains all classifiers in the voting ensemble.
    /// </summary>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Number of samples in X must match length of y.");
        }

        if (_estimators is null || _estimators.Count == 0)
        {
            throw new InvalidOperationException("No estimators provided for voting.");
        }

        NumFeatures = x.Columns;
        ClassLabels = ExtractClassLabels(y);
        NumClasses = ClassLabels.Length;
        TaskType = InferTaskType(y);

        // Set up weights
        if (Options.Weights is not null && Options.Weights.Length == _estimators.Count)
        {
            _weights = Options.Weights;
        }
        else
        {
            _weights = new double[_estimators.Count];
            for (int i = 0; i < _estimators.Count; i++)
            {
                _weights[i] = 1.0;
            }
        }

        // Normalize weights
        double weightSum = 0;
        for (int i = 0; i < _weights.Length; i++)
        {
            weightSum += _weights[i];
        }
        for (int i = 0; i < _weights.Length; i++)
        {
            _weights[i] /= weightSum;
        }

        if (_defaultMembers) DefaultMembers.PassSeed<T>(_estimators, Options.Seed);

        // Train each estimator
        foreach (var estimator in _estimators)
        {
            estimator.Train(x, y);
        }
    }

    /// <inheritdoc/>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (_estimators is null || ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        if (Options.Voting == VotingType.Soft)
        {
            // Soft voting: use probabilities
            var probs = PredictProbabilities(input);
            return input.Rows == 0 ? new Vector<T>(0) : ClassIndicesToLabels(ArgMaxRows(probs));
        }
        else
        {
            // Hard voting: majority vote
            return HardVotePredict(input);
        }
    }

    /// <summary>
    /// Performs hard voting prediction.
    /// </summary>
    private Vector<T> HardVotePredict(Matrix<T> input)
    {
        if (_weights.Length == 0 || _estimators.Count == 0)
            throw new InvalidOperationException("Model must be trained before making predictions.");
        if (ClassLabels is null)
            throw new InvalidOperationException("Model has not been fitted.");

        var engine = Engine;
        var samples = LeadingColumns(input, NumFeatures);
        var votes = new Tensor<T>(new[] { input.Rows, NumClasses });

        var weightsT = Array.ConvertAll(_weights, NumOps.FromDouble);

        // Each classifier adds its weight to the class it predicts. Predict returns the original class labels
        // (issue #2886), so the predictions are matched against ClassLabels directly.
        for (int e = 0; e < _estimators.Count; e++)
        {
            var pred = _estimators[e].Predict(samples);
            votes = engine.TensorAdd(votes,
                engine.TensorMultiplyScalar(ClassMembership(pred), weightsT[e]));
        }

        // Class with most weighted votes (first class wins ties)
        return MajorityVoteLabels(votes);
    }

    /// <inheritdoc/>
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        if (_estimators.Count == 0 || _weights.Length == 0)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        var engine = Engine;
        var probs = new Tensor<T>(new[] { input.Rows, NumClasses });
        var weightsT = Array.ConvertAll(_weights, NumOps.FromDouble);

        // Weighted average of probabilities from all classifiers
        for (int e = 0; e < _estimators.Count; e++)
        {
            Tensor<T> estProbs;

            if (ClassifierProbabilities.Of<T>(_estimators[e]) is { } probClassifier)
            {
                // Columns follow the member's own ClassLabels; put them in this model's ClassLabels order.
                var rawProbs = probClassifier.PredictProbabilities(input);
                estProbs = Tensor<T>.FromMatrix(_estimators[e].ClassLabels is { } memberLabels
                    ? AlignProbabilities(rawProbs, memberLabels)
                    : LeadingColumns(rawProbs, NumClasses));
            }
            else
            {
                // Use hard predictions
                if (ClassLabels is null)
                {
                    throw new InvalidOperationException("Model has not been fitted.");
                }

                estProbs = ClassMembership(_estimators[e].Predict(input));
            }

            // Weighted accumulation
            probs = engine.TensorAdd(probs, engine.TensorMultiplyScalar(estProbs, weightsT[e]));
        }

        return probs.ToMatrix();
    }

    /// <inheritdoc/>
    public override Matrix<T> PredictLogProbabilities(Matrix<T> input)
    {
        // log(max(p, 1e-15))
        return base.PredictLogProbabilities(input);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["VotingType"] = Options.Voting.ToString();
        metadata.AdditionalInfo["NumEstimators"] = _estimators?.Count ?? 0;
        return metadata;
    }
}

/// <summary>
/// Configuration options for Voting classifier.
/// </summary>
/// <typeparam name="T">The data type used for calculations.</typeparam>
public class VotingClassifierOptions<T> : MetaClassifierOptions<T>
{
    /// <summary>
    /// Gets or sets the voting type.
    /// </summary>
    /// <value>Hard or soft voting. Default is hard voting.</value>
    public VotingType Voting { get; set; } = VotingType.Hard;

    /// <summary>
    /// Gets or sets the weights for each classifier.
    /// </summary>
    /// <value>Array of weights. If null, all classifiers have equal weight.</value>
    public double[]? Weights { get; set; }
}

/// <summary>
/// Type of voting for ensemble classifiers.
/// </summary>
public enum VotingType
{
    /// <summary>
    /// Hard voting: majority vote of class labels.
    /// </summary>
    Hard,

    /// <summary>
    /// Soft voting: average of predicted probabilities.
    /// </summary>
    Soft
}

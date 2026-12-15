using AiDotNet.Classification;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.Ensemble;

/// <summary>
/// Base class for ensemble classification methods that combine multiple classifiers.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Ensemble methods combine multiple individual classifiers (base estimators) to produce
/// a more robust and accurate prediction than any single classifier could achieve.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Ensemble learning is like getting opinions from a group of experts instead of just one.
///
/// Imagine you want to predict if a movie will be successful. You could:
/// 1. Ask just one expert (single classifier)
/// 2. Ask many experts and combine their opinions (ensemble)
///
/// The second approach is usually more reliable because:
/// - Individual experts may have blind spots that others don't
/// - Combining diverse opinions often leads to better decisions
/// - Errors from one expert may be corrected by others
///
/// Common ensemble strategies:
/// - Bagging: Train on different random subsets of data
/// - Boosting: Train sequentially, focusing on mistakes
/// - Voting: Let classifiers vote on the answer
/// </para>
/// </remarks>
public abstract partial class EnsembleClassifierBase<T> : ProbabilisticClassifierBase<T>
{
    /// <summary>
    /// The base estimators in the ensemble.
    /// </summary>
    protected List<IClassifier<T>> Estimators { get; set; } = new();

    /// <summary>
    /// The number of estimators in the ensemble.
    /// </summary>
    public virtual int NEstimators => Estimators.Count;

    /// <summary>
    /// Gets or sets the feature importances aggregated across all estimators.
    /// </summary>
    public Vector<T>? FeatureImportances { get; protected set; }

    /// <summary>
    /// Initializes a new instance of the EnsembleClassifierBase class.
    /// </summary>
    /// <param name="options">Configuration options for the ensemble classifier.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    protected EnsembleClassifierBase(ClassifierOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null,
        ILossFunction<T>? lossFunction = null)
        : base(options ?? new ClassifierOptions<T>(), regularization, lossFunction ?? new CrossEntropyWithLogitsLoss<T>())
    {
    }

    /// <summary>
    /// Aggregates predictions from all estimators in the ensemble.
    /// </summary>
    /// <param name="input">The input features matrix.</param>
    /// <returns>A matrix of aggregated class probabilities.</returns>
    /// <remarks>
    /// Default implementation averages the probability predictions from all estimators.
    /// Derived classes may override this for different aggregation strategies.
    /// </remarks>
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        if (Estimators.Count == 0)
        {
            throw new InvalidOperationException("Ensemble has no estimators. Model must be trained first.");
        }

        var aggregatedProbs = new Matrix<T>(input.Rows, NumClasses);

        // Collect predictions from all estimators. A member's columns follow its own ClassLabels, which miss a class
        // its bootstrap sample did not draw, so they are put in this model's ClassLabels order first.
        var allPredictions = new List<Matrix<T>>();
        foreach (var estimator in Estimators)
        {
            if (estimator is IProbabilisticClassifier<T> probClassifier)
            {
                var memberProbs = probClassifier.PredictProbabilities(input);
                allPredictions.Add(estimator.ClassLabels is { } memberLabels && memberLabels.Length != NumClasses
                    ? AlignProbabilities(memberProbs, memberLabels)
                    : memberProbs);
            }
        }

        if (allPredictions.Count == 0)
        {
            throw new InvalidOperationException("No probabilistic classifiers in ensemble.");
        }

        // Average the probabilities
        if (input.Rows == 0 || NumClasses == 0)
        {
            return aggregatedProbs;
        }

        var engine = Engine;
        Tensor<T>? sum = null;
        foreach (var pred in allPredictions)
        {
            var classColumns = Tensor<T>.FromMatrix(pred.Columns == NumClasses
                ? pred
                : pred.GetSubMatrix(0, 0, input.Rows, NumClasses));
            sum = sum is null ? classColumns : engine.TensorAdd(sum, classColumns);
        }

        return sum is null
            ? aggregatedProbs
            : engine.TensorDivideScalar(sum, NumOps.FromDouble(allPredictions.Count)).ToMatrix();
    }

    /// <summary>
    /// Aggregates feature importances from all tree-based estimators.
    /// </summary>
    protected void AggregateFeatureImportances()
    {
        var engine = Engine;
        var importances = new Vector<T>(NumFeatures);

        int treeCount = 0;
        foreach (var estimator in Estimators)
        {
            if (estimator is ITreeBasedClassifier<T> treeClassifier && treeClassifier.FeatureImportances != null)
            {
                importances = engine.Add(importances, FitToLength(treeClassifier.FeatureImportances, NumFeatures));
                treeCount++;
            }
        }

        // Average the importances
        if (treeCount > 0 && NumFeatures > 0)
        {
            importances = engine.Divide(importances, NumOps.FromDouble(treeCount));
        }

        FeatureImportances = importances;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["NEstimators"] = NEstimators;
        metadata.AdditionalInfo["EnsembleType"] = GetType().Name;
        return metadata;
    }
}

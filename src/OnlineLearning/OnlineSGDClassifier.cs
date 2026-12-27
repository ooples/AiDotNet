using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Attributes;
using AiDotNet.Tensors.LinearAlgebra;

using AiDotNet.Models.Parameters;

namespace AiDotNet.OnlineLearning;

/// <summary>
/// Online Stochastic Gradient Descent classifier for incremental learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Online SGD Classifier implements logistic regression with SGD updates, allowing
/// the model to learn incrementally from streaming data.
/// </para>
/// <para>
/// <b>For Beginners:</b> This classifier learns to separate classes using linear
/// decision boundaries, updating itself one example at a time. Two classes share one boundary; with
/// three or more it keeps one boundary per class (one-vs-rest).
///
/// How it works:
/// 1. Compute prediction: P(y=1) = sigmoid(w·x + b)
/// 2. Compare with true label: error = prediction - truth
/// 3. Update weights: w = w - learning_rate × error × x
///
/// The model "nudges" itself toward correct predictions with each example.
/// Over many examples, it converges to a good decision boundary.
///
/// Advantages:
/// - Handles streaming data naturally
/// - Memory-efficient (doesn't store data)
/// - Can adapt to changing patterns
///
/// Supports:
/// - L1 regularization (sparse weights)
/// - L2 regularization (smooth weights)
/// - Elastic Net (combination)
///
/// Usage:
/// <code>
/// var classifier = new OnlineSGDClassifier&lt;double&gt;(learningRate: 0.01, l2Penalty: 0.001);
/// foreach (var (x, y) in dataStream)
/// {
///     classifier.PartialFit(x, y);
///     double prob = classifier.PredictProbability(x);
/// }
/// </code>
///
/// Used one row at a time it is river's LogisticRegression(optimizer=SGD(0.01), l2=0, l1=0), and the defaults are river's too:
/// a constant learning rate of 0.01 and no penalty.
///
/// References:
/// - river 0.27, linear_model.LogisticRegression
/// - Bottou, L. (2010). "Large-Scale Machine Learning with Stochastic Gradient Descent"
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Large-Scale Machine Learning with Stochastic Gradient Descent", "https://doi.org/10.1007/978-3-7908-2604-3_16", Year = 2010, Authors = "Léon Bottou")]
public partial class OnlineSGDClassifier<T> : OnlineLinearClassifierBase<T>
{
    private double _l1Penalty;

    private double _currentL2Penalty;

    private bool _fitIntercept;

    // What the caller chose, which a file without these settings doesn't replace and a copy is built with. Null: the default.
    private readonly LearningRateSchedule? _learningRateSchedule;
    private readonly double? _l2Penalty;

    /// <summary>
    /// Creates an online logistic-regression classifier trained by stochastic gradient descent.
    /// </summary>
    /// <param name="learningRate">The initial learning rate.</param>
    /// <param name="learningRateSchedule">How the learning rate changes as samples arrive; null for the default, Constant.</param>
    /// <param name="l1Penalty">The L1 (lasso) penalty, applied by soft thresholding; zero for none.</param>
    /// <param name="l2Penalty">The L2 (ridge) penalty; null for the default, no penalty.</param>
    /// <param name="fitIntercept">Whether each learner has an intercept.</param>
    /// <remarks>
    /// A file of a release that didn't save these settings trains on with the schedule and the L2 penalty given here. The
    /// ones left at null get the defaults of that release, InverseScaling and 0.0001.
    /// </remarks>
    public OnlineSGDClassifier(
        double learningRate = 0.01,
        LearningRateSchedule? learningRateSchedule = null,
        double l1Penalty = 0.0,
        double? l2Penalty = null,
        bool fitIntercept = true)
        : base(learningRate, learningRateSchedule ?? LearningRateSchedule.Constant)
    {
        _l1Penalty = l1Penalty;
        _currentL2Penalty = l2Penalty ?? 0.0;
        _learningRateSchedule = learningRateSchedule;
        _l2Penalty = l2Penalty;
        _fitIntercept = fitIntercept;
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);

        // Files without the settings come from releases whose defaults were a decaying rate and a penalty of 0.0001. They
        // apply to each setting the caller left open.
        state.ResetWhenAbsent("OnlineSGDClassifier._currentL2Penalty", () =>
        {
            Rate = (InitialLearningRate, _learningRateSchedule ?? LearningRateSchedule.InverseScaling);
            _currentL2Penalty = _l2Penalty ?? 0.0001;
        });
    }

    // The two-class learner reads a lone label as a 0/1 target.
    private protected override bool IsPositiveAlone(double label) => label > 0.5;

    private protected override OnlineLinearClassifierBase<T> CreateWithSameSettings() =>
        new OnlineSGDClassifier<T>(Rate.InitialRate, _learningRateSchedule, _l1Penalty, _l2Penalty, _fitIntercept)
        {
            Rate = Rate,
            _currentL2Penalty = _currentL2Penalty,
        };

    // One step down the gradient of the log loss of this learner's "is it my class?" problem.
    private protected override void UpdateLearner(double[] learners, int offset, double[] x, bool positive)
    {
        int features = NumFeatures;
        double error = Sigmoid(Score(learners, offset, x)) - (positive ? 1.0 : 0.0);
        double lr = NumOps.ToDouble(GetLearningRate());
        for (int i = 0; i < features; i++)
        {
            double weight = learners[offset + i];

            // Gradient of the log loss, error * x, plus that of the L2 penalty, l2 * w.
            weight -= lr * (error * x[i] + _currentL2Penalty * weight);

            // The L1 penalty is applied by soft thresholding (a proximal step).
            if (_l1Penalty > 0) weight = SoftThreshold(weight, lr * _l1Penalty);
            learners[offset + i] = weight;
        }

        if (_fitIntercept) learners[offset + features] -= lr * error;
    }

    // The members below are declared on this class in the published API; the shared base does the work.

    /// <inheritdoc />
    protected override void RegisterComponents() => base.RegisterComponents();

    /// <inheritdoc />
    public override void PartialFit(Vector<T> x, T y) => base.PartialFit(x, y);

    /// <inheritdoc />
    public override T PredictSingle(Vector<T> x) => base.PredictSingle(x);

    /// <inheritdoc />
    public override void Reset() => base.Reset();

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters) => base.WithParameters(parameters);

    /// <inheritdoc />
    public override Dictionary<string, T> GetFeatureImportance() => base.GetFeatureImportance();

    /// <inheritdoc cref="OnlineLinearClassifierBase{T}.GetWeights" />
    public new Vector<T>? GetWeights() => base.GetWeights();

    /// <inheritdoc cref="OnlineLinearClassifierBase{T}.GetBias" />
    public new T GetBias() => base.GetBias();

    private static double SoftThreshold(double x, double threshold)
    {
        if (x > threshold)
            return x - threshold;
        if (x < -threshold)
            return x + threshold;
        return 0.0;
    }

    private static double Sigmoid(double x)
    {
        if (x >= 0)
        {
            return 1.0 / (1.0 + Math.Exp(-x));
        }

        double exp = Math.Exp(x);
        return exp / (1.0 + exp);
    }

    /// <summary>
    /// The probability of the positive class of a two-class model: the larger of its two labels. With more than
    /// two classes use <see cref="PredictClassProbabilities"/>.
    /// </summary>
    /// <param name="x">The input feature vector.</param>
    /// <returns>The probability, between 0 and 1.</returns>
    public T PredictProbability(Vector<T> x) => NumOps.FromDouble(Sigmoid(BinaryScore(x)));

    /// <summary>
    /// The probability of each class for a sample, in the order of
    /// <see cref="OnlineLinearClassifierBase{T}.ClassLabels"/>. With more than two classes each learner's own
    /// probability is divided by their sum, as one-vs-rest logistic regression is read.
    /// </summary>
    /// <param name="x">The input feature vector.</param>
    /// <returns>One probability per class; they sum to one.</returns>
    public Vector<T> PredictClassProbabilities(Vector<T> x)
    {
        double[] scores = ClassScores(AiDotNet.TimeSeries.ArimaEstimation.ToDoubles(x));
        var probabilities = new double[scores.Length];
        if (scores.Length <= 2)
        {
            // One learner: the last score is its own, and the other class has the rest of the probability.
            double positive = Sigmoid(scores[scores.Length - 1]);
            probabilities[scores.Length - 1] = positive;
            if (scores.Length == 2) probabilities[0] = 1.0 - positive;
            else probabilities[0] = 1.0;
            return AiDotNet.TimeSeries.ArimaEstimation.ToVector<T>(probabilities);
        }

        double total = 0.0;
        for (int k = 0; k < scores.Length; k++)
        {
            probabilities[k] = Sigmoid(scores[k]);
            total += probabilities[k];
        }

        for (int k = 0; k < scores.Length; k++)
        {
            probabilities[k] = total > 0.0 ? probabilities[k] / total : 1.0 / scores.Length;
        }

        return AiDotNet.TimeSeries.ArimaEstimation.ToVector<T>(probabilities);
    }

    /// <summary>
    /// Predicts the positive-class probability of every row; see <see cref="PredictProbability"/>.
    /// </summary>
    public Vector<T> PredictProbabilities(Matrix<T> x)
    {
        var probabilities = new double[x.Rows];
        for (int i = 0; i < probabilities.Length; i++) probabilities[i] = Sigmoid(BinaryScore(x.GetRow(i)));
        return AiDotNet.TimeSeries.ArimaEstimation.ToVector<T>(probabilities);
    }

    /// <summary>
    /// The raw score of the two-class learner (before the sigmoid): positive for the larger label. Zero before any
    /// sample. With more than two classes use <see cref="OnlineLinearClassifierBase{T}.DecisionScores"/>.
    /// </summary>
    public T DecisionFunction(Vector<T> x) => HasLearners ? NumOps.FromDouble(BinaryScore(x)) : NumOps.Zero;
}

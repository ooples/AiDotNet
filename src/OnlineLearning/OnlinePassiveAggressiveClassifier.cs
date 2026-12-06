using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Attributes;
using AiDotNet.Tensors.LinearAlgebra;

using AiDotNet.Models.Parameters;

namespace AiDotNet.OnlineLearning;

/// <summary>
/// Online Passive-Aggressive classifier for margin-based incremental learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Passive-Aggressive (PA) algorithms are a family of online learning algorithms that
/// aggressively update when a mistake is made but remain passive when the prediction is correct.
/// </para>
/// <para>
/// <b>For Beginners:</b> PA classifiers are like strict teachers:
///
/// - Passive: When the prediction is correct with good margin → do nothing
/// - Aggressive: When wrong or uncertain → update strongly to fix the mistake
///
/// How it works:
/// 1. Compute margin: y × (w·x) - how confident and correct is the prediction?
/// 2. If margin >= 1: Correct with good margin → stay passive
/// 3. If margin &lt; 1: Wrong or uncertain → aggressively update
///
/// The update is designed to:
/// - Correct the mistake with minimum change to weights
/// - Maintain a margin of at least 1 after update
///
/// PA variants:
/// - PA: Original, no regularization (can diverge with noise)
/// - PA-I: Adds slack variable, bounds the update size
/// - PA-II: Adds squared penalty, smoother updates
///
/// Advantages over SGD:
/// - No learning rate to tune (automatically determined)
/// - Fast convergence on linearly separable data
/// - Naturally handles the margin
///
/// Usage:
/// <code>
/// var classifier = new OnlinePassiveAggressiveClassifier&lt;double&gt;(C: 1.0, type: PAType.PA_II);
/// foreach (var (x, y) in dataStream)
/// {
///     classifier.PartialFit(x, y);  // y should be +1 or -1
///     double prediction = classifier.PredictSingle(x);
/// }
/// </code>
///
/// References:
/// - Crammer et al. (2006). "Online Passive-Aggressive Algorithms"
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Online Passive-Aggressive Algorithms", "https://doi.org/10.1162/jmlr.2006.7.19.551", Year = 2006, Authors = "Koby Crammer, Ofer Dekel, Joseph Keshet, Shai Shalev-Shwartz, Yoram Singer")]
public partial class OnlinePassiveAggressiveClassifier<T> : OnlineLinearClassifierBase<T>
{
    private readonly double _c;

    private readonly PAType _paType;

    private readonly bool _fitIntercept;

    /// <summary>
    /// Creates an online passive-aggressive classifier.
    /// </summary>
    /// <param name="c">The aggressiveness: the cap (PA-I) or the softening (PA-II) of each step.</param>
    /// <param name="type">The variant of the algorithm.</param>
    /// <param name="fitIntercept">Whether each learner has an intercept.</param>
    public OnlinePassiveAggressiveClassifier(
        double c = 1.0,
        PAType type = PAType.PA_I,
        bool fitIntercept = true)
        : base(1.0, LearningRateSchedule.Constant)  // PA doesn't use learning rate
    {
        _c = c;
        _paType = type;
        _fitIntercept = fitIntercept;
    }

    // The two-class learner reads a lone label by its sign.
    private protected override bool IsPositiveAlone(double label) => label > 0;

    private protected override OnlineLinearClassifierBase<T> CreateWithSameSettings() =>
        new OnlinePassiveAggressiveClassifier<T>(_c, _paType, _fitIntercept);

    // The passive-aggressive step of this learner's "is it my class?" problem: nothing while the sample is on its
    // side with margin, otherwise the smallest change that puts it there.
    private protected override void UpdateLearner(double[] learners, int offset, double[] x, bool positive)
    {
        int features = NumFeatures;
        double label = positive ? 1.0 : -1.0;
        double hingeLoss = Math.Max(0, 1.0 - label * Score(learners, offset, x));
        if (hingeLoss <= 0) return;

        // The squared norm of the sample; the intercept adds one.
        double normSq = _fitIntercept ? 1.0 : 0.0;
        for (int i = 0; i < features; i++) normSq += x[i] * x[i];

        double tau = ComputeStepSize(hingeLoss, normSq);
        for (int i = 0; i < features; i++) learners[offset + i] += tau * label * x[i];
        if (_fitIntercept) learners[offset + features] += tau * label;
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

    private double ComputeStepSize(double loss, double normSq)
    {
        if (normSq == 0)
        {
            return 0;
        }

        return _paType switch
        {
            PAType.PA => loss / normSq,
            PAType.PA_I => Math.Min(_c, loss / normSq),
            PAType.PA_II => loss / (normSq + 1.0 / (2.0 * _c)),
            _ => loss / normSq
        };
    }

    /// <summary>
    /// The score of the two-class learner: positive for the larger label. With more than two classes use
    /// <see cref="OnlineLinearClassifierBase{T}.DecisionScores"/>.
    /// </summary>
    /// <param name="x">The input feature vector.</param>
    public T DecisionFunction(Vector<T> x) => NumOps.FromDouble(BinaryScore(x));

    /// <summary>
    /// Whether the two-class learner puts a sample on its positive side: 1 or 0.
    /// </summary>
    /// <param name="x">The input feature vector.</param>
    public T PredictBinary(Vector<T> x) => NumOps.FromDouble(BinaryScore(x) >= 0 ? 1.0 : 0.0);

    /// <summary>
    /// The mean hinge loss over a set of samples. With more than two classes it is the sum of each class's
    /// one-vs-rest hinge loss.
    /// </summary>
    /// <param name="x">The feature matrix.</param>
    /// <param name="y">The labels.</param>
    public T GetHingeLoss(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("X and y must have the same number of samples.");
        }

        var (learners, count, stride) = Learners();
        double[] labels = AiDotNet.TimeSeries.ArimaEstimation.ToDoubles(y);
        double totalLoss = 0;
        for (int i = 0; i < x.Rows; i++)
        {
            double[] row = AiDotNet.TimeSeries.ArimaEstimation.ToDoubles(x.GetRow(i));
            for (int k = 0; k < count; k++)
            {
                double label = IsClassOf(k, labels[i]) ? 1.0 : -1.0;
                totalLoss += Math.Max(0, 1.0 - label * Score(learners, k * stride, row));
            }
        }

        return NumOps.FromDouble(totalLoss / x.Rows);
    }
}

/// <summary>
/// Passive-Aggressive algorithm variants.
/// </summary>
public enum PAType
{
    /// <summary>
    /// Original PA: No regularization. τ = loss / ||x||²
    /// </summary>
    PA,

    /// <summary>
    /// PA-I: Bounded updates. τ = min(C, loss / ||x||²)
    /// </summary>
    PA_I,

    /// <summary>
    /// PA-II: Smooth updates. τ = loss / (||x||² + 1/(2C))
    /// </summary>
    PA_II
}

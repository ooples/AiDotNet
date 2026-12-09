using AiDotNet.Interfaces;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;

namespace AiDotNet.OnlineLearning;

/// <summary>
/// An online linear classifier that learns any number of classes from a stream: one linear learner for two
/// classes, and one learner per class (one-vs-rest) for more.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// The classes are the distinct labels seen so far, in ascending order. With two classes a single learner
/// separates the larger label (positive) from the smaller. When a third label arrives the learner becomes the
/// larger label's, its negation the smaller label's (the update rules are symmetric in the sign of the label, so
/// that is the learner the smaller label would have had), and the new class starts from zero. Each later class
/// also starts from zero when it is first seen.
/// </para>
/// <para>
/// <b>For Beginners:</b> A linear classifier draws one boundary, which separates two classes. For three or more
/// it keeps one boundary per class ("is it this class or not?") and predicts the class whose boundary the sample
/// is furthest inside.
/// </para>
/// </remarks>
public abstract partial class OnlineLinearClassifierBase<T> : OnlineLearningModelBase<T>
{
    // The learners, one after another, each NumFeatures weights followed by its intercept: one learner while two
    // classes or fewer are known, and one per class from the third class on.
    private double[] _learners = Array.Empty<double>();

    // The distinct labels seen, ascending. Empty in a model given its parameters without having seen labels, which
    // then predicts 0 and 1 as the two-class learner always has.
    // Kept as doubles so that it is saved state and not a slot of the parameter vector, which a Vector<T> field is.
    private double[] _classLabels = Array.Empty<double>();

    /// <summary>Creates the classifier with the learning-rate settings its updates use.</summary>
    /// <param name="learningRate">The initial learning rate.</param>
    /// <param name="learningRateSchedule">How the learning rate changes as samples arrive.</param>
    protected OnlineLinearClassifierBase(double learningRate, LearningRateSchedule learningRateSchedule)
        : base(learningRate, learningRateSchedule)
    {
    }

    /// <inheritdoc />
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VariableLengthParameterSource<T>(
            () => _learners.Length,
            () => ArimaEstimation.ToVector<T>(_learners),
            RestoreLearners));
    }

    // The learners from a parameter vector. How it divides into learners is read from the classes, which are
    // restored first (they are saved state, not parameters).
    private void RestoreLearners(Vector<T> value)
    {
        if (value.Length == 0) return;
        int learners = LearnerCount;
        if (value.Length % learners != 0 || value.Length / learners < 1)
        {
            throw new ArgumentException(
                $"{value.Length} parameters do not divide into the {learners} learners of a model with {_classLabels.Length} classes.",
                nameof(value));
        }

        NumFeatures = value.Length / learners - 1;
        _learners = ArimaEstimation.ToDoubles(value);
        IsInitialized = true;
    }

    /// <summary>The distinct labels seen so far, in ascending order.</summary>
    public IReadOnlyList<T> ClassLabels => ArimaEstimation.ToVector<T>(_classLabels).ToArray();

    private int LearnerCount => _classLabels.Length > 2 ? _classLabels.Length : 1;

    private int Stride => NumFeatures + 1;

    /// <summary>
    /// Whether a label is the positive one while it is the only label seen. The two-class learner has always read
    /// labels this way, and keeps doing so until a second label says which of the two is larger.
    /// </summary>
    private protected abstract bool IsPositiveAlone(double label);

    /// <summary>
    /// One update of the learner at <paramref name="offset"/> in <paramref name="learners"/> (its weights, then its
    /// intercept) from a sample that is, or is not, of that learner's class.
    /// </summary>
    private protected abstract void UpdateLearner(double[] learners, int offset, double[] x, bool positive);

    /// <inheritdoc />
    public override void PartialFit(Vector<T> x, T y)
    {
        EnsureInitialized(x);
        if (_learners.Length == 0) _learners = new double[Stride];

        double[] features = ArimaEstimation.ToDoubles(x);
        double label = NumOps.ToDouble(y);
        int index = ClassIndexOf(label);
        int classes = _classLabels.Length;
        if (classes <= 2)
        {
            UpdateLearner(_learners, 0, features, classes == 1 ? IsPositiveAlone(label) : index == 1);
        }
        else
        {
            for (int k = 0; k < classes; k++) UpdateLearner(_learners, k * Stride, features, k == index);
        }

        SampleCount++;
    }

    // The position of a label among the classes, adding it (and the learners that needs) when it is new.
    private int ClassIndexOf(double label)
    {
        double[] known = _classLabels;
        int index = Array.IndexOf(known, label);
        if (index >= 0) return index;

        index = 0;
        while (index < known.Length && known[index] < label) index++;
        var labels = new List<double>(known);
        labels.Insert(index, label);

        if (known.Length == 1)
        {
            // The learner read the one label as positive or negative by its value; from here the larger label is
            // the positive one. Turn the learner around if that changes the side the first label is on.
            bool wasPositive = IsPositiveAlone(known[0]);
            bool isPositive = known[0] > label;
            if (wasPositive != isPositive) Negate(_learners, 0, _learners.Length);
        }
        else if (known.Length == 2)
        {
            // One learner per class: the larger label keeps the learner, the smaller gets its negation, and the new
            // class starts from zero at its place in the order.
            int stride = Stride;
            var grown = new double[3 * stride];
            int smaller = index == 0 ? 1 : 0;
            int larger = index == 2 ? 1 : 2;
            Array.Copy(_learners, 0, grown, smaller * stride, stride);
            Negate(grown, smaller * stride, stride);
            Array.Copy(_learners, 0, grown, larger * stride, stride);
            _learners = grown;
        }
        else if (known.Length > 2)
        {
            int stride = Stride;
            var grown = new double[_learners.Length + stride];
            Array.Copy(_learners, 0, grown, 0, index * stride);
            Array.Copy(_learners, index * stride, grown, (index + 1) * stride, _learners.Length - index * stride);
            _learners = grown;
        }

        _classLabels = labels.ToArray();
        return index;
    }

    private static void Negate(double[] values, int offset, int count)
    {
        for (int i = offset; i < offset + count; i++) values[i] = -values[i];
    }

    /// <summary>The score of the learner at <paramref name="offset"/>: its weights times the features, plus its intercept.</summary>
    private protected double Score(double[] learners, int offset, double[] x)
    {
        int features = NumFeatures;
        double score = learners[offset + features];
        int count = Math.Min(features, x.Length);
        for (int i = 0; i < count; i++) score += learners[offset + i] * x[i];
        return score;
    }

    private double[] Fitted()
    {
        if (_learners.Length == 0) throw new InvalidOperationException("The model has not been fitted: it has seen no samples.");
        return _learners;
    }

    /// <summary>
    /// The score of the single two-class learner; with more than two classes there is one score per class, which
    /// <see cref="DecisionScores"/> gives.
    /// </summary>
    private protected double BinaryScore(Vector<T> x)
    {
        if (_classLabels.Length > 2)
        {
            throw new InvalidOperationException(
                $"The model has {_classLabels.Length} classes, so it has one score per class: use DecisionScores.");
        }

        return Score(Fitted(), 0, ArimaEstimation.ToDoubles(x));
    }

    /// <summary>Whether the model has seen a sample; before that it has no learner.</summary>
    private protected bool HasLearners => _learners.Length > 0;

    /// <summary>Whether the model has one learner per class (more than two classes).</summary>
    private protected bool IsMultiClass => _classLabels.Length > 2;

    /// <summary>
    /// The decision score of each class for a sample, in the order of <see cref="ClassLabels"/>: the sample is
    /// predicted as the class with the largest. With two classes these are the learner's score for the larger label
    /// and its negation for the smaller.
    /// </summary>
    /// <param name="x">The input feature vector.</param>
    /// <returns>One score per class.</returns>
    public Vector<T> DecisionScores(Vector<T> x) => ArimaEstimation.ToVector<T>(ClassScores(ArimaEstimation.ToDoubles(x)));

    private protected double[] ClassScores(double[] x)
    {
        double[] learners = Fitted();
        int classes = _classLabels.Length;
        if (classes > 2)
        {
            var scores = new double[classes];
            for (int k = 0; k < classes; k++) scores[k] = Score(learners, k * Stride, x);
            return scores;
        }

        double score = Score(learners, 0, x);
        return classes == 1 ? new[] { IsPositiveAlone(_classLabels[0]) ? score : -score } : new[] { -score, score };
    }

    /// <summary>
    /// Predicts the class of a single sample: the label whose learner scores it highest. A model that has seen
    /// fewer than two labels predicts 1 or 0 from the sign of its score.
    /// </summary>
    /// <param name="x">The input feature vector.</param>
    /// <returns>The predicted class label.</returns>
    public override T PredictSingle(Vector<T> x)
    {
        double[] features = ArimaEstimation.ToDoubles(x);
        int classes = _classLabels.Length;
        if (classes < 2) return NumOps.FromDouble(Score(Fitted(), 0, features) >= 0 ? 1.0 : 0.0);

        double[] scores = ClassScores(features);
        if (classes == 2) return NumOps.FromDouble(_classLabels[scores[1] >= 0 ? 1 : 0]);

        int best = 0;
        for (int k = 1; k < scores.Length; k++)
        {
            if (scores[k] > scores[best]) best = k;
        }

        return NumOps.FromDouble(_classLabels[best]);
    }

    /// <summary>
    /// Whether a label is the class of the learner at <paramref name="learner"/>: the larger of two labels, the
    /// positive side of the two-class learner's own reading before two labels are known, or that learner's class.
    /// </summary>
    private protected bool IsClassOf(int learner, double label)
    {
        int classes = _classLabels.Length;
        if (classes > 2) return _classLabels[learner] == label;
        return classes == 2 ? _classLabels[1] == label : IsPositiveAlone(label);
    }

    /// <summary>The number of learners, and where each starts in the learners handed to <see cref="Score"/>.</summary>
    private protected (double[] Learners, int Count, int Stride) Learners() => (Fitted(), LearnerCount, Stride);

    /// <inheritdoc />
    public override void Reset()
    {
        base.Reset();
        _learners = Array.Empty<double>();
        _classLabels = Array.Empty<double>();
    }

    /// <summary>Creates an unfitted model with this model's settings.</summary>
    private protected abstract OnlineLinearClassifierBase<T> CreateWithSameSettings();

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var model = CreateWithSameSettings();
        // The classes say how the parameters divide into learners, so they go first.
        model._classLabels = (double[])_classLabels.Clone();
        model.SetParameters(parameters);
        return model;
    }

    /// <summary>
    /// The importance of each feature: the size of its weight, averaged over the learners.
    /// </summary>
    public override Dictionary<string, T> GetFeatureImportance()
    {
        var result = new Dictionary<string, T>();
        if (_learners.Length == 0) return result;

        int stride = Stride;
        int learners = _learners.Length / stride;
        var importance = new double[NumFeatures];
        for (int k = 0; k < learners; k++)
        {
            for (int i = 0; i < importance.Length; i++) importance[i] += Math.Abs(_learners[k * stride + i]) / learners;
        }

        T[] values = ArimaEstimation.ToVector<T>(importance).ToArray();
        for (int i = 0; i < importance.Length; i++)
        {
            string name = FeatureNames is not null && i < FeatureNames.Length ? FeatureNames[i] : $"Feature_{i}";
            result[name] = values[i];
        }

        return result;
    }

    /// <summary>
    /// The weights of the two-class learner (null before any sample). With more than two classes each class has its
    /// own weights, which <see cref="GetClassWeights"/> gives.
    /// </summary>
    public Vector<T>? GetWeights()
    {
        if (_learners.Length == 0) return null;
        if (IsMultiClass)
        {
            throw new InvalidOperationException(
                $"The model has {_classLabels.Length} classes, so it has one weight vector per class: use GetClassWeights.");
        }

        return GetClassWeights(0);
    }

    /// <summary>
    /// The intercept of the two-class learner. With more than two classes each class has its own, which
    /// <see cref="GetClassBias"/> gives.
    /// </summary>
    public T GetBias()
    {
        if (_learners.Length == 0) return NumOps.Zero;
        if (IsMultiClass)
        {
            throw new InvalidOperationException(
                $"The model has {_classLabels.Length} classes, so it has one intercept per class: use GetClassBias.");
        }

        return GetClassBias(0);
    }

    /// <summary>
    /// The weights of one learner: with more than two classes, the learner of the class at
    /// <paramref name="learner"/> in <see cref="ClassLabels"/>; otherwise learner 0, which scores the larger label.
    /// </summary>
    /// <param name="learner">The learner's index.</param>
    public Vector<T> GetClassWeights(int learner)
    {
        var (learners, count, stride) = Learners();
        if (learner < 0 || learner >= count) throw new ArgumentOutOfRangeException(nameof(learner), $"The model has {count} learner(s).");
        var weights = new double[NumFeatures];
        Array.Copy(learners, learner * stride, weights, 0, weights.Length);
        return ArimaEstimation.ToVector<T>(weights);
    }

    /// <summary>The intercept of one learner; see <see cref="GetClassWeights"/>.</summary>
    /// <param name="learner">The learner's index.</param>
    public T GetClassBias(int learner)
    {
        var (learners, count, stride) = Learners();
        if (learner < 0 || learner >= count) throw new ArgumentOutOfRangeException(nameof(learner), $"The model has {count} learner(s).");
        return NumOps.FromDouble(learners[learner * stride + NumFeatures]);
    }
}

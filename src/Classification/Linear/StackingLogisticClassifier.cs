using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.Linear;

/// <summary>
/// Logistic regression with an L2 penalty, the default final estimator of stacking. The objective is that of
/// scikit-learn's LogisticRegression with C = 1: the sum of the log losses plus half the squared weights, with the
/// intercepts left out of the penalty; one weight vector for two classes, one per class for more.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelMetadataExempt]
internal partial class StackingLogisticClassifier<T> : ProbabilisticClassifierBase<T>
{
    // One row per weight vector: the features' weights, then the intercept.
    [FittedParameter]
    private Matrix<T> _coefficients = new Matrix<T>(0, 0);

    private readonly StackingLogisticOptions _options;

    /// <summary>Creates an untrained model. The training labels determine the task.</summary>
    public StackingLogisticClassifier(StackingLogisticOptions? options = null)
        : base(null, null, new AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<T>())
    {
        _options = options ?? new StackingLogisticOptions();
    }

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <inheritdoc/>
    [AiDotNet.Attributes.ScalarKernel("Copies the training data to double once for the solver.")]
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
        int width = NumFeatures + 1, vectors = NumClasses == 2 ? 1 : NumClasses;
        var index = new Dictionary<double, int>();
        for (int c = 0; c < NumClasses; c++) index[NumOps.ToDouble(ClassLabels[c])] = c;
        var target = new int[x.Rows];
        var rows = new double[x.Rows][];
        // The solver sees centered features. The intercept is not penalized, so the minimum is the same model, and
        // features far from zero no longer stop the solver early.
        var mean = new double[NumFeatures];
        for (int j = 0; j < NumFeatures; j++)
        {
            // A running mean, divided before subtracting: neither a sum nor a difference of very large values overflows,
            // and a constant column centers to exactly zero.
            for (int i = 0; i < x.Rows; i++) mean[j] += NumOps.ToDouble(x[i, j]) / (i + 1) - mean[j] / (i + 1);
        }

        for (int i = 0; i < x.Rows; i++)
        {
            target[i] = index[NumOps.ToDouble(y[i])];
            rows[i] = new double[width];
            for (int j = 0; j < NumFeatures; j++) rows[i][j] = NumOps.ToDouble(x[i, j]) - mean[j];
            rows[i][NumFeatures] = 1.0;
        }

        double[] solution = NumClasses < 2 ? new double[vectors * width] : Minimize(rows, target, vectors, width);
        _coefficients = new Matrix<T>(vectors, width);
        for (int v = 0; v < vectors; v++)
        {
            double intercept = solution[(v * width) + NumFeatures];
            for (int j = 0; j < NumFeatures; j++)
            {
                double weight = solution[(v * width) + j];
                _coefficients[v, j] = NumOps.FromDouble(weight);
                intercept -= weight * mean[j];
            }

            _coefficients[v, NumFeatures] = NumOps.FromDouble(intercept);
        }
    }

    /// <inheritdoc/>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (input.Rows == 0) return new Vector<T>(0);
        var probabilities = PredictProbabilities(input);
        if (NumClasses != 2 || _options.DecisionThreshold == 0.5)
            return ClassIndicesToLabels(ArgMaxRows(probabilities));

        var positive = probabilities.GetColumn(1).AsTensor();
        return ClassIndicesToLabels(Engine.TensorGreaterThan(positive, NumOps.FromDouble(_options.DecisionThreshold)).Cast<int>());
    }

    /// <inheritdoc/>
    [AiDotNet.Attributes.ScalarKernel("A softmax over a handful of classes per row, in double as in training.")]
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        if (_coefficients.Rows == 0) throw new InvalidOperationException("Model has not been trained.");
        if (input.Columns != NumFeatures)
        {
            throw new ArgumentException($"The input has {input.Columns} features but the model was trained on {NumFeatures}.", nameof(input));
        }

        int vectors = _coefficients.Rows;
        var result = new Matrix<T>(input.Rows, NumClasses);
        var scores = new double[NumClasses];
        for (int i = 0; i < input.Rows; i++)
        {
            Array.Clear(scores, 0, scores.Length);
            for (int v = 0; v < vectors; v++)
            {
                double score = NumOps.ToDouble(_coefficients[v, NumFeatures]);
                for (int j = 0; j < NumFeatures; j++) score += NumOps.ToDouble(_coefficients[v, j]) * NumOps.ToDouble(input[i, j]);
                scores[NumClasses - vectors + v] = score;
            }

            Softmax(scores);
            for (int c = 0; c < NumClasses; c++) result[i, c] = NumOps.FromDouble(scores[c]);
        }

        return result;
    }

    // Turns scores into probabilities and returns the log of the normalizer.
    private static double Softmax(double[] scores)
    {
        double top = scores.Max(), sum = 0.0;
        for (int c = 0; c < scores.Length; c++) sum += scores[c] = Math.Exp(scores[c] - top);
        for (int c = 0; c < scores.Length; c++) scores[c] /= sum;
        return top + Math.Log(sum);
    }

    /// <summary>The mean penalized loss at <paramref name="weights"/>, with its gradient.</summary>
    private static double Loss(double[] weights, double[][] rows, int[] target, int vectors, int width, double[] gradient)
    {
        int classes = Math.Max(2, vectors);
        double loss = 0.0;
        var scores = new double[classes];
        Array.Clear(gradient, 0, gradient.Length);
        for (int i = 0; i < rows.Length; i++)
        {
            double[] row = rows[i];
            Array.Clear(scores, 0, classes);
            for (int v = 0; v < vectors; v++)
            {
                double score = 0.0;
                for (int j = 0, k = v * width; j < width; j++, k++) score += weights[k] * row[j];
                scores[classes - vectors + v] = score;
            }

            double own = scores[target[i]];
            loss += Softmax(scores) - own;
            for (int v = 0; v < vectors; v++)
            {
                int c = classes - vectors + v;
                double error = scores[c] - (c == target[i] ? 1.0 : 0.0);
                for (int j = 0, k = v * width; j < width; j++, k++) gradient[k] += error * row[j];
            }
        }

        for (int k = 0; k < weights.Length; k++)
        {
            if (k % width != width - 1)
            {
                loss += 0.5 * weights[k] * weights[k];
                gradient[k] += weights[k];
            }

            gradient[k] /= rows.Length;
        }

        return loss / rows.Length;
    }

    private static double[] Minimize(double[][] rows, int[] target, int vectors, int width)
    {
        int size = vectors * width;
        var weights = new double[size];
        new BoundedLbfgsMinimizer(size).Minimize(
            (point, gradient) => Loss(point, rows, target, vectors, width, gradient), weights,
            Enumerable.Repeat(double.NegativeInfinity, size).ToArray(), Enumerable.Repeat(double.PositiveInfinity, size).ToArray(),
            Enumerable.Repeat(1.0, size).ToArray());
        return weights;
    }
}

/// <summary>Decision settings for the stacking final estimator. The class count is fitted state.</summary>
internal sealed class StackingLogisticOptions : ModelOptions
{
    private double _decisionThreshold = 0.5;

    /// <summary>For two classes, predict the second label when its probability exceeds this threshold.</summary>
    public double DecisionThreshold
    {
        get => _decisionThreshold;
        set => _decisionThreshold = value >= 0 && value <= 1
            ? value
            : throw new ArgumentOutOfRangeException(nameof(value), value, "The decision threshold must be between 0 and 1.");
    }
}

using AiDotNet.Attributes;

namespace AiDotNet.Classification.Trees;

/// <summary>
/// A depth-one tree grown on weighted rows, for boosting by reweighting (AdaBoost SAMME).
/// </summary>
public partial class DecisionTreeClassifier<T>
{
    /// <summary>
    /// AdaBoost files before the scoring marker distinguish the two training paths by this saved state.
    /// Ordinary tree training always initialized the tree's generator. A weighted stump never used one.
    /// </summary>
    internal bool HasTreeTrainingRandom => _random is not null;

    /// <summary>
    /// Grows a stump on all rows of <paramref name="x"/>, each counted with its weight: the split with the largest
    /// weighted Gini decrease (features in order, thresholds ascending, the first best kept, as scikit-learn's strict
    /// comparison), its threshold the midpoint of the two neighbouring distinct values, and each leaf predicting its
    /// weighted class shares. A node that is pure, or has no boundary between distinct values, stays one leaf.
    /// </summary>
    /// <param name="classLabels">Every class of the ensemble, in order; leaf probabilities have one entry per class.</param>
    /// <param name="classIndex">The index into <paramref name="classLabels"/> of each row's label.</param>
    /// <param name="weights">One non-negative weight per row.</param>
    [AiDotNet.Attributes.ScalarKernel("Weighted class sums per sorted row of one stump: a running scan an engine dispatch cannot fuse.")]
    internal void TrainWeightedStump(Matrix<T> x, Vector<T> classLabels, int[] classIndex, double[] weights)
    {
        int n = x.Rows, features = x.Columns, classes = classLabels.Length;
        NumFeatures = features;
        ClassLabels = classLabels;
        NumClasses = classes;
        TaskType = classes > 2 ? Enums.ClassificationTaskType.MultiClass : Enums.ClassificationTaskType.Binary;
        FeatureImportances = new Vector<T>(features);

        var total = new double[classes];
        for (int i = 0; i < n; i++) total[classIndex[i]] += weights[i];
        double totalWeight = total.Sum();

        int bestFeature = -1;
        double bestThreshold = 0.0, bestProxy = double.NegativeInfinity;
        if (n >= 2 && total.Count(w => w > 0) > 1)
        {
            var values = new double[n];
            var order = new int[n];
            var left = new double[classes];
            for (int f = 0; f < features; f++)
            {
                for (int i = 0; i < n; i++) { values[i] = NumOps.ToDouble(x[i, f]); order[i] = i; }
                Array.Sort(values, order);
                Array.Clear(left, 0, classes);
                double leftWeight = 0.0;
                for (int k = 1; k < n; k++)
                {
                    left[classIndex[order[k - 1]]] += weights[order[k - 1]];
                    leftWeight += weights[order[k - 1]];
                    if (!(values[k] > values[k - 1])) continue;

                    // Gini proxy: sum_c w_{L,c}^2 / W_L + sum_c w_{R,c}^2 / W_R (larger is a larger decrease).
                    double rightWeight = totalWeight - leftWeight, leftSquares = 0.0, rightSquares = 0.0;
                    for (int c = 0; c < classes; c++)
                    {
                        leftSquares += left[c] * left[c];
                        double right = total[c] - left[c];
                        rightSquares += right * right;
                    }

                    double proxy = (leftWeight > 0 ? leftSquares / leftWeight : 0.0)
                        + (rightWeight > 0 ? rightSquares / rightWeight : 0.0);
                    if (proxy > bestProxy)
                    {
                        bestProxy = proxy;
                        bestFeature = f;
                        double midpoint = values[k - 1] / 2 + values[k] / 2;
                        bestThreshold = midpoint >= values[k] ? values[k - 1] : midpoint;
                    }
                }
            }
        }

        if (bestFeature < 0)
        {
            _root = WeightedLeaf(total);
            return;
        }

        var leftTotals = new double[classes];
        var rightTotals = new double[classes];
        for (int i = 0; i < n; i++)
        {
            if (NumOps.ToDouble(x[i, bestFeature]) <= bestThreshold) leftTotals[classIndex[i]] += weights[i];
            else rightTotals[classIndex[i]] += weights[i];
        }

        FeatureImportances[bestFeature] = NumOps.One;
        _root = new DecisionNode<T>
        {
            IsLeaf = false,
            FeatureIndex = bestFeature,
            Threshold = NumOps.FromDouble(bestThreshold),
            Left = WeightedLeaf(leftTotals),
            Right = WeightedLeaf(rightTotals),
            NumSamples = n
        };
    }

    [AiDotNet.Attributes.ScalarKernel("One probability per class of one leaf: a handful of values, below what an engine dispatch repays.")]
    private DecisionNode<T> WeightedLeaf(double[] classWeights)
    {
        double sum = classWeights.Sum();
        var probabilities = new T[classWeights.Length];
        for (int c = 0; c < classWeights.Length; c++)
            probabilities[c] = NumOps.FromDouble(sum > 0 ? classWeights[c] / sum : 1.0 / classWeights.Length);

        return new DecisionNode<T>
        {
            IsLeaf = true,
            ClassProbabilities = new Vector<T>(probabilities),
            PredictedClass = Array.IndexOf(classWeights, classWeights.Max()),
            NumSamples = 0
        };
    }
}

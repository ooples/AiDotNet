using AiDotNet.Attributes;

namespace AiDotNet.Classification.Trees;

/// <summary>
/// A small tree grown on weighted rows, for boosting by reweighting (AdaBoost SAMME).
/// </summary>
public partial class DecisionTreeClassifier<T>
{
    /// <summary>
    /// Grows a tree of <paramref name="maxDepth"/> levels, by default a stump, on all rows of <paramref name="x"/>, each
    /// counted with its weight. A node takes the split with the largest
    /// weighted Gini decrease (features in order, thresholds ascending, the first best kept, as scikit-learn's strict
    /// comparison), its threshold the midpoint of the two neighbouring distinct values, and each leaf predicting its
    /// weighted class shares. A node that is pure, or has no boundary between distinct values, stays one leaf.
    /// </summary>
    /// <param name="classLabels">Every class of the ensemble, in order; leaf probabilities have one entry per class.</param>
    /// <param name="classIndex">The index into <paramref name="classLabels"/> of each row's label.</param>
    /// <param name="weights">One non-negative weight per row.</param>
    /// <param name="maxDepth">The number of splits between the root and the deepest leaf.</param>
    [AiDotNet.Attributes.ScalarKernel("Weighted class sums per sorted row of one small tree: a running scan an engine dispatch cannot fuse.")]
    internal void TrainWeightedStump(Matrix<T> x, Vector<T> classLabels, int[] classIndex, double[] weights, int maxDepth = 1)
    {
        int features = x.Columns, classes = classLabels.Length;
        NumFeatures = features;
        ClassLabels = classLabels;
        NumClasses = classes;
        TaskType = classes > 2 ? Enums.ClassificationTaskType.MultiClass : Enums.ClassificationTaskType.Binary;
        FeatureImportances = new Vector<T>(features);

        var decreases = new double[features];
        _root = GrowWeighted(x, Enumerable.Range(0, x.Rows).ToArray(), classes, classIndex, weights, maxDepth, decreases);
        double decrease = decreases.Sum();
        for (int f = 0; f < features && decrease > 0; f++) FeatureImportances[f] = NumOps.FromDouble(decreases[f] / decrease);
    }

    [AiDotNet.Attributes.ScalarKernel("Weighted class sums per sorted row of one small tree: a running scan an engine dispatch cannot fuse.")]
    private DecisionNode<T> GrowWeighted(
        Matrix<T> x, int[] rows, int classes, int[] classIndex, double[] weights, int depth, double[] decreases)
    {
        int n = rows.Length;
        var total = new double[classes];
        foreach (int row in rows) total[classIndex[row]] += weights[row];
        double totalWeight = total.Sum();

        int bestFeature = -1;
        double bestThreshold = 0.0, bestProxy = double.NegativeInfinity;
        if (depth > 0 && n >= 2 && total.Count(w => w > 0) > 1)
        {
            var values = new double[n];
            var order = new int[n];
            var left = new double[classes];
            for (int f = 0; f < x.Columns; f++)
            {
                for (int i = 0; i < n; i++) { values[i] = NumOps.ToDouble(x[rows[i], f]); order[i] = rows[i]; }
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
                        double candidate = midpoint >= values[k] ? values[k - 1] : midpoint;
                        // Ensure the threshold stored in precision T remains strictly below values[k]
                        // (e.g. a double midpoint between two adjacent floats rounds up to values[k] when cast to float).
                        T candidateT = NumOps.FromDouble(candidate);
                        bestThreshold = NumOps.ToDouble(candidateT) >= values[k]
                            ? values[k - 1]
                            : NumOps.ToDouble(candidateT);
                    }
                }
            }
        }

        if (bestFeature < 0) return WeightedLeaf(total);

        // The Gini decrease times the node's weight
        decreases[bestFeature] += Math.Max(0.0, bestProxy - total.Sum(w => w * w) / totalWeight);
        var below = rows.Where(row => NumOps.ToDouble(x[row, bestFeature]) <= bestThreshold).ToArray();
        var above = rows.Where(row => !(NumOps.ToDouble(x[row, bestFeature]) <= bestThreshold)).ToArray();
        return new DecisionNode<T>
        {
            IsLeaf = false,
            FeatureIndex = bestFeature,
            Threshold = NumOps.FromDouble(bestThreshold),
            Left = GrowWeighted(x, below, classes, classIndex, weights, depth - 1, decreases),
            Right = GrowWeighted(x, above, classes, classIndex, weights, depth - 1, decreases),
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

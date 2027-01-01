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
    /// <summary>
    /// Pre-extracts feature columns as double arrays and pre-sorts row indices per feature once for repeated
    /// weighted stump training (e.g., AdaBoost boosting rounds), turning per-round O(F * N log N) sorting into O(F * N) scans.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("One-time column extraction and per-feature index sort for weighted boosting stumps.")]
    internal static (double[][] Columns, int[][] SortedOrders) PrepareWeightedStumpData(Matrix<T> x)
    {
        int n = x.Rows;
        int features = x.Columns;
        var numOps = MathHelper.GetNumericOperations<T>();
        var columns = new double[features][];
        var sortedOrders = new int[features][];
        var sortKeys = new double[n];
        for (int f = 0; f < features; f++)
        {
            var col = new double[n];
            var order = new int[n];
            for (int i = 0; i < n; i++)
            {
                double v = numOps.ToDouble(x[i, f]);
                col[i] = v;
                sortKeys[i] = v;
                order[i] = i;
            }
            Array.Sort(sortKeys, order);
            columns[f] = col;
            sortedOrders[f] = order;
        }
        return (columns, sortedOrders);
    }

    /// <summary>
    /// Grows a tree of <paramref name="maxDepth"/> levels on pre-extracted and pre-sorted feature columns.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Weighted class sums per pre-sorted row of one small tree: a running scan an engine dispatch cannot fuse.")]
    internal void TrainWeightedStump(
        double[][] columns, int[][] sortedOrders, Vector<T> classLabels, int[] classIndex, double[] weights, int maxDepth = 1)
    {
        int features = columns.Length, classes = classLabels.Length;
        int n = features > 0 ? columns[0].Length : classIndex.Length;
        NumFeatures = features;
        ClassLabels = classLabels;
        NumClasses = classes;
        TaskType = classes > 2 ? Enums.ClassificationTaskType.MultiClass : Enums.ClassificationTaskType.Binary;
        FeatureImportances = new Vector<T>(features);

        var decreases = new double[features];
        var left = new double[classes];
        var total = new double[classes];
        _root = GrowWeightedRoot(columns, sortedOrders, n, classes, classIndex, weights, maxDepth, decreases, total, left);
        double decrease = 0.0;
        for (int f = 0; f < features; f++) decrease += decreases[f];
        if (decrease > 0.0)
        {
            double invDecrease = 1.0 / decrease;
            for (int f = 0; f < features; f++) FeatureImportances[f] = NumOps.FromDouble(decreases[f] * invDecrease);
        }
    }

    [AiDotNet.Attributes.ScalarKernel("Weighted class sums per sorted row of one small tree: a running scan an engine dispatch cannot fuse.")]
    internal void TrainWeightedStump(Matrix<T> x, Vector<T> classLabels, int[] classIndex, double[] weights, int maxDepth = 1)
    {
        var (columns, sortedOrders) = PrepareWeightedStumpData(x);
        TrainWeightedStump(columns, sortedOrders, classLabels, classIndex, weights, maxDepth);
    }

    [AiDotNet.Attributes.ScalarKernel("Weighted class sums per pre-sorted row at the root of a stump.")]
    private DecisionNode<T> GrowWeightedRoot(
        double[][] columns, int[][] sortedOrders, int n, int classes, int[] classIndex, double[] weights, int depth,
        double[] decreases, double[] total, double[] left)
    {
        Array.Clear(total, 0, classes);
        for (int row = 0; row < n; row++) total[classIndex[row]] += weights[row];
        double totalWeight = 0.0;
        int activeClasses = 0;
        for (int c = 0; c < classes; c++)
        {
            double w = total[c];
            totalWeight += w;
            if (w > 0.0) activeClasses++;
        }

        int bestFeature = -1;
        double bestThreshold = 0.0, bestProxy = double.NegativeInfinity;
        if (depth > 0 && n >= 2 && activeClasses > 1)
        {
            for (int f = 0; f < columns.Length; f++)
            {
                var col = columns[f];
                var order = sortedOrders[f];
                Array.Clear(left, 0, classes);
                double leftWeight = 0.0;
                double prevVal = col[order[0]];
                for (int k = 1; k < n; k++)
                {
                    int prevRow = order[k - 1];
                    left[classIndex[prevRow]] += weights[prevRow];
                    leftWeight += weights[prevRow];
                    double curVal = col[order[k]];
                    if (!(curVal > prevVal)) { prevVal = curVal; continue; }

                    double rightWeight = totalWeight - leftWeight, leftSquares = 0.0, rightSquares = 0.0;
                    for (int c = 0; c < classes; c++)
                    {
                        double lc = left[c];
                        leftSquares += lc * lc;
                        double rc = total[c] - lc;
                        rightSquares += rc * rc;
                    }

                    double proxy = (leftWeight > 0.0 ? leftSquares / leftWeight : 0.0)
                        + (rightWeight > 0.0 ? rightSquares / rightWeight : 0.0);
                    if (proxy > bestProxy)
                    {
                        bestProxy = proxy;
                        bestFeature = f;
                        double midpoint = prevVal * 0.5 + curVal * 0.5;
                        double candidate = midpoint >= curVal ? prevVal : midpoint;
                        // Ensure the threshold stored in precision T remains strictly below curVal
                        // (e.g. a double midpoint between two adjacent floats rounds up to curVal when cast to float).
                        T candidateT = NumOps.FromDouble(candidate);
                        bestThreshold = NumOps.ToDouble(candidateT) >= curVal
                            ? prevVal
                            : NumOps.ToDouble(candidateT);
                    }
                    prevVal = curVal;
                }
            }
        }

        if (bestFeature < 0) return WeightedLeaf(total);

        double totalSq = 0.0;
        for (int c = 0; c < classes; c++) totalSq += total[c] * total[c];
        decreases[bestFeature] += Math.Max(0.0, bestProxy - totalSq / totalWeight);

        var splitCol = columns[bestFeature];
        if (depth == 1)
        {
            // Fast path for depth-1 stump (standard AdaBoost): compute child leaf weights directly without allocating row arrays.
            var leftTotals = new double[classes];
            var rightTotals = new double[classes];
            for (int r = 0; r < n; r++)
            {
                if (splitCol[r] <= bestThreshold) leftTotals[classIndex[r]] += weights[r];
                else rightTotals[classIndex[r]] += weights[r];
            }
            return new DecisionNode<T>
            {
                IsLeaf = false,
                FeatureIndex = bestFeature,
                Threshold = NumOps.FromDouble(bestThreshold),
                Left = WeightedLeaf(leftTotals),
                Right = WeightedLeaf(rightTotals),
                NumSamples = n
            };
        }

        int belowCount = 0;
        for (int r = 0; r < n; r++) if (splitCol[r] <= bestThreshold) belowCount++;
        var below = new int[belowCount];
        var above = new int[n - belowCount];
        int bi = 0, ai = 0;
        for (int r = 0; r < n; r++)
        {
            if (splitCol[r] <= bestThreshold) below[bi++] = r;
            else above[ai++] = r;
        }

        return new DecisionNode<T>
        {
            IsLeaf = false,
            FeatureIndex = bestFeature,
            Threshold = NumOps.FromDouble(bestThreshold),
            Left = GrowWeightedSub(columns, below, classes, classIndex, weights, depth - 1, decreases),
            Right = GrowWeightedSub(columns, above, classes, classIndex, weights, depth - 1, decreases),
            NumSamples = n
        };
    }

    [AiDotNet.Attributes.ScalarKernel("Weighted class sums per sorted row of a deeper boosted tree node.")]
    private DecisionNode<T> GrowWeightedSub(
        double[][] columns, int[] rows, int classes, int[] classIndex, double[] weights, int depth, double[] decreases)
    {
        int n = rows.Length;
        var total = new double[classes];
        for (int i = 0; i < n; i++) total[classIndex[rows[i]]] += weights[rows[i]];
        double totalWeight = 0.0;
        int activeClasses = 0;
        for (int c = 0; c < classes; c++)
        {
            double w = total[c];
            totalWeight += w;
            if (w > 0.0) activeClasses++;
        }

        int bestFeature = -1;
        double bestThreshold = 0.0, bestProxy = double.NegativeInfinity;
        if (depth > 0 && n >= 2 && activeClasses > 1)
        {
            var values = new double[n];
            var order = new int[n];
            var left = new double[classes];
            for (int f = 0; f < columns.Length; f++)
            {
                var col = columns[f];
                for (int i = 0; i < n; i++) { int r = rows[i]; values[i] = col[r]; order[i] = r; }
                Array.Sort(values, order);
                Array.Clear(left, 0, classes);
                double leftWeight = 0.0;
                for (int k = 1; k < n; k++)
                {
                    int prevRow = order[k - 1];
                    left[classIndex[prevRow]] += weights[prevRow];
                    leftWeight += weights[prevRow];
                    if (!(values[k] > values[k - 1])) continue;

                    double rightWeight = totalWeight - leftWeight, leftSquares = 0.0, rightSquares = 0.0;
                    for (int c = 0; c < classes; c++)
                    {
                        double lc = left[c];
                        leftSquares += lc * lc;
                        double rc = total[c] - lc;
                        rightSquares += rc * rc;
                    }

                    double proxy = (leftWeight > 0.0 ? leftSquares / leftWeight : 0.0)
                        + (rightWeight > 0.0 ? rightSquares / rightWeight : 0.0);
                    if (proxy > bestProxy)
                    {
                        bestProxy = proxy;
                        bestFeature = f;
                        double midpoint = values[k - 1] * 0.5 + values[k] * 0.5;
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

        double totalSq = 0.0;
        for (int c = 0; c < classes; c++) totalSq += total[c] * total[c];
        decreases[bestFeature] += Math.Max(0.0, bestProxy - totalSq / totalWeight);

        var splitCol = columns[bestFeature];
        int belowCount = 0;
        for (int i = 0; i < n; i++) if (splitCol[rows[i]] <= bestThreshold) belowCount++;
        var below = new int[belowCount];
        var above = new int[n - belowCount];
        int bi = 0, ai = 0;
        for (int i = 0; i < n; i++)
        {
            int r = rows[i];
            if (splitCol[r] <= bestThreshold) below[bi++] = r;
            else above[ai++] = r;
        }
        return new DecisionNode<T>
        {
            IsLeaf = false,
            FeatureIndex = bestFeature,
            Threshold = NumOps.FromDouble(bestThreshold),
            Left = GrowWeightedSub(columns, below, classes, classIndex, weights, depth - 1, decreases),
            Right = GrowWeightedSub(columns, above, classes, classIndex, weights, depth - 1, decreases),
            NumSamples = n
        };
    }

    [AiDotNet.Attributes.ScalarKernel("One probability per class of one leaf: a handful of values, below what an engine dispatch repays.")]
    private DecisionNode<T> WeightedLeaf(double[] classWeights)
    {
        double sum = 0.0;
        int bestClass = 0;
        double bestWeight = classWeights.Length > 0 ? classWeights[0] : 0.0;
        for (int c = 0; c < classWeights.Length; c++)
        {
            double w = classWeights[c];
            sum += w;
            if (w > bestWeight) { bestWeight = w; bestClass = c; }
        }
        var probabilities = new T[classWeights.Length];
        double invSum = sum > 0.0 ? 1.0 / sum : 0.0;
        double uniform = classWeights.Length > 0 ? 1.0 / classWeights.Length : 0.0;
        for (int c = 0; c < classWeights.Length; c++)
            probabilities[c] = NumOps.FromDouble(sum > 0.0 ? classWeights[c] * invSum : uniform);

        return new DecisionNode<T>
        {
            IsLeaf = true,
            ClassProbabilities = new Vector<T>(probabilities),
            PredictedClass = bestClass,
            NumSamples = 0
        };
    }
}

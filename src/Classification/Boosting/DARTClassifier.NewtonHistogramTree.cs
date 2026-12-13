using AiDotNet.Models.Options;

namespace AiDotNet.Classification.Boosting;

public partial class DARTClassifier<T>
{
    /// <summary>
    /// A fitted second-order regression tree on raw feature values: internal nodes send a row left when its value is
    /// at most the node's threshold (a bin upper bound), and every leaf holds its output.
    /// </summary>
    private sealed class NewtonHistogramTree
    {
        private readonly List<int> _feature = [];
        private readonly List<double> _threshold = [];
        private readonly List<int> _left = [];
        private readonly List<int> _right = [];
        private readonly List<double> _value = [];
        private readonly List<double> _gain = [];

        public NewtonHistogramTree(int rows)
        {
            TrainingOutputs = new double[rows];
        }

        /// <summary>The leaf output of every training row.</summary>
        public double[] TrainingOutputs { get; }

        public int AddNode()
        {
            _feature.Add(-1);
            _threshold.Add(0.0);
            _left.Add(-1);
            _right.Add(-1);
            _value.Add(0.0);
            _gain.Add(0.0);
            return _feature.Count - 1;
        }

        public void SetLeaf(int node, double value) => _value[node] = value;

        public void SetSplit(int node, int feature, double threshold, int left, int right, double gain)
        {
            _feature[node] = feature;
            _threshold[node] = threshold;
            _left[node] = left;
            _right[node] = right;
            _gain[node] = gain;
        }

        // Appends the nodes to flat arrays, child indices offset to their new positions; returns the root's index.
        public int AppendTo(List<int> feature, List<double> threshold, List<int> left, List<int> right, List<double> value)
        {
            int offset = feature.Count;
            for (int node = 0; node < _feature.Count; node++)
            {
                feature.Add(_feature[node]);
                threshold.Add(_threshold[node]);
                left.Add(_left[node] < 0 ? -1 : _left[node] + offset);
                right.Add(_right[node] < 0 ? -1 : _right[node] + offset);
                value.Add(_value[node]);
            }

            return offset;
        }

        public void AddGains(double[] importances)
        {
            for (int node = 0; node < _feature.Count; node++)
            {
                int feature = _feature[node];
                if (feature >= 0 && feature < importances.Length) importances[feature] += _gain[node];
            }
        }
    }

    /// <summary>
    /// LightGBM's random generator (its Random class): the MSVC linear congruential generator, x = 214013 x + 2531011
    /// (mod 2^32), whose bits 16-30 give a 15-bit draw.
    /// </summary>
    private sealed class LightGbmRandom
    {
        private uint _state;

        public LightGbmRandom(int seed)
        {
            _state = unchecked((uint)seed);
        }

        // LightGBM's drop_seed for a given seed: Config draws data_random_seed, bagging_seed and then drop_seed with
        // NextShort(0, 32767) from a generator seeded with seed.
        public static int DropSeed(int seed)
        {
            var random = new LightGbmRandom(seed);
            random.NextShort(0, short.MaxValue);
            random.NextShort(0, short.MaxValue);
            return random.NextShort(0, short.MaxValue);
        }

        private int RandInt16()
        {
            _state = unchecked(214013u * _state + 2531011u);
            return (int)((_state >> 16) & 0x7FFF);
        }

        public int NextShort(int lower, int upper) => RandInt16() % (upper - lower) + lower;

        public float NextFloat() => RandInt16() / 32768.0f;

        public int NextInt(int upper) => upper <= 1 ? 0 : (int)(NextFloat() * upper) % upper;
    }

    /// <summary>
    /// Grows LightGBM's histogram trees on one training matrix: the features are bucketed once into LightGBM's bins,
    /// and every tree is grown on a gradient and hessian.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The bins are LightGBM's (GreedyFindBin inside FindBinWithZeroAsOneBin): at most MaxBins per feature, each
    /// holding at least MinSamplesPerBin training rows, bounded midway between neighbouring distinct values, with
    /// zero in a bin of its own. A split is a bin boundary. Each node takes the split with the largest
    /// G_L^2/H_L + G_R^2/H_R over G^2/H, scanning every feature's bins from the top as LightGBM does, so among
    /// boundaries that part the node's rows alike the highest one is kept; a child must hold at least
    /// MinSumHessianInLeaf hessian and MinSamplesLeaf rows, where, as in LightGBM, a bin's row count is estimated
    /// from its hessian share of the node. Trees grow level by level to MaxDepth, which matches LightGBM's
    /// leaf-wise growth whenever num_leaves is at least 2^max_depth. A leaf outputs the Newton step -G/H.
    /// </para>
    /// </remarks>
    private sealed class NewtonHistogramTreeBuilder
    {
        private const double ZeroThreshold = 1e-35;

        private readonly double[][] _columns;
        private readonly int[][] _bins;
        private readonly double[][] _upperBounds;
        private readonly DARTClassifierOptions<T> _options;
        private readonly int _rows;

        public NewtonHistogramTreeBuilder(double[][] columns, DARTClassifierOptions<T> options)
        {
            _columns = columns;
            _options = options;
            _rows = columns.Length == 0 ? 0 : columns[0].Length;
            _upperBounds = new double[columns.Length][];
            _bins = new int[columns.Length][];
            for (int j = 0; j < columns.Length; j++)
            {
                _upperBounds[j] = FindBinUpperBounds(columns[j], Math.Max(2, options.MaxBins), Math.Max(1, options.MinSamplesPerBin));
                var bins = new int[_rows];
                for (int i = 0; i < _rows; i++) bins[i] = BinOf(_upperBounds[j], columns[j][i]);
                _bins[j] = bins;
            }
        }

        public NewtonHistogramTree Build(double[] gradient, double[] hessian, double shrinkage, double bias, Random random)
        {
            var tree = new NewtonHistogramTree(_rows);
            var rows = new int[_rows];
            for (int i = 0; i < _rows; i++) rows[i] = i;
            int[] features = SampleFeatures(random);
            int root = tree.AddNode();
            Grow(tree, root, rows, 0, _rows, 0, gradient, hessian, shrinkage, bias, features, new int[_rows]);
            return tree;
        }

        private int[] SampleFeatures(Random random)
        {
            int total = _columns.Length;
            var all = Enumerable.Range(0, total).ToArray();
            if (_options.MaxFeatures >= 1.0 || total == 0)
            {
                return all;
            }

            int count = Math.Max(1, Math.Min(total, (int)(total * _options.MaxFeatures + 0.5)));
            for (int i = 0; i < count; i++)
            {
                int pick = i + random.Next(total - i);
                (all[i], all[pick]) = (all[pick], all[i]);
            }

            var chosen = all.Take(count).ToArray();
            Array.Sort(chosen);
            return chosen;
        }

        private void Grow(NewtonHistogramTree tree, int node, int[] rows, int start, int count, int depth,
            double[] gradient, double[] hessian, double shrinkage, double bias, int[] features, int[] scratch)
        {
            double sumGradient = 0.0, sumHessian = 0.0;
            for (int r = start; r < start + count; r++)
            {
                sumGradient += gradient[rows[r]];
                sumHessian += hessian[rows[r]];
            }

            var split = depth < _options.MaxDepth && count >= Math.Max(2, _options.MinSamplesSplit)
                ? FindBestSplit(rows, start, count, gradient, hessian, sumGradient, sumHessian, features)
                : (Feature: -1, Bin: -1, Gain: 0.0);
            if (split.Feature < 0)
            {
                double value = (sumHessian > 0 ? -sumGradient / sumHessian : 0.0) * shrinkage + bias;
                tree.SetLeaf(node, value);
                for (int r = start; r < start + count; r++) tree.TrainingOutputs[rows[r]] = value;
                return;
            }

            // Stable partition: rows in bins up to the threshold bin go left.
            var bins = _bins[split.Feature];
            int leftCount = 0, rightCount = 0;
            for (int r = start; r < start + count; r++)
            {
                int row = rows[r];
                if (bins[row] <= split.Bin) rows[start + leftCount++] = row; else scratch[rightCount++] = row;
            }

            Array.Copy(scratch, 0, rows, start + leftCount, rightCount);
            int left = tree.AddNode();
            int right = tree.AddNode();
            tree.SetSplit(node, split.Feature, _upperBounds[split.Feature][split.Bin], left, right, split.Gain);
            Grow(tree, left, rows, start, leftCount, depth + 1, gradient, hessian, shrinkage, bias, features, scratch);
            Grow(tree, right, rows, start + leftCount, rightCount, depth + 1, gradient, hessian, shrinkage, bias, features, scratch);
        }

        private (int Feature, int Bin, double Gain) FindBestSplit(int[] rows, int start, int count, double[] gradient,
            double[] hessian, double sumGradient, double sumHessian, int[] features)
        {
            if (sumHessian <= 0)
            {
                return (-1, -1, 0.0);
            }

            double parentGain = sumGradient * sumGradient / sumHessian;
            double countFactor = count / sumHessian;
            int minLeaf = Math.Max(1, _options.MinSamplesLeaf);
            double minHessian = _options.MinSumHessianInLeaf;
            int bestFeature = -1, bestBin = -1;
            double bestGain = 0.0;
            foreach (int j in features)
            {
                var upper = _upperBounds[j];
                int binCount = upper.Length;
                if (binCount < 2) continue;
                var bins = _bins[j];
                var histGradient = new double[binCount];
                var histHessian = new double[binCount];
                for (int r = start; r < start + count; r++)
                {
                    int row = rows[r];
                    histGradient[bins[row]] += gradient[row];
                    histHessian[bins[row]] += hessian[row];
                }

                // LightGBM's reverse scan: the right child grows from the top bin down; a strictly larger gain wins.
                double rightGradient = 0.0, rightHessian = 0.0, featureGain = 0.0;
                int rightCount = 0, featureBin = -1;
                for (int t = binCount - 1; t >= 1; t--)
                {
                    rightGradient += histGradient[t];
                    rightHessian += histHessian[t];
                    rightCount += (int)(histHessian[t] * countFactor + 0.5);
                    if (rightCount < minLeaf || rightHessian < minHessian || rightHessian <= 0) continue;
                    int leftCount = count - rightCount;
                    double leftHessian = sumHessian - rightHessian;
                    if (leftCount < minLeaf || leftHessian < minHessian || leftHessian <= 0) break;
                    double leftGradient = sumGradient - rightGradient;
                    double gain = leftGradient * leftGradient / leftHessian + rightGradient * rightGradient / rightHessian;
                    if (gain <= parentGain) continue;
                    if (gain > featureGain)
                    {
                        featureGain = gain;
                        featureBin = t - 1;
                    }
                }

                if (featureBin >= 0 && featureGain > bestGain)
                {
                    bestGain = featureGain;
                    bestFeature = j;
                    bestBin = featureBin;
                }
            }

            return (bestFeature, bestBin, bestFeature < 0 ? 0.0 : bestGain - parentGain);
        }

        private static int BinOf(double[] upperBounds, double value)
        {
            if (double.IsNaN(value)) value = 0.0;
            int lo = 0, hi = upperBounds.Length - 1;
            while (lo < hi)
            {
                int mid = (lo + hi) >> 1;
                if (value <= upperBounds[mid]) hi = mid; else lo = mid + 1;
            }

            return lo;
        }

        // LightGBM's FindBinWithZeroAsOneBin: negative and positive values are binned apart, zero gets its own bin.
        internal static double[] FindBinUpperBounds(double[] column, int maxBin, int minDataInBin)
        {
            var sorted = column.Where(v => !double.IsNaN(v)).OrderBy(v => v).ToArray();
            if (sorted.Length == 0)
            {
                return new[] { double.PositiveInfinity };
            }

            var distinct = new List<double>();
            var counts = new List<int>();
            foreach (double v in sorted)
            {
                if (distinct.Count > 0 && distinct[distinct.Count - 1] == v) counts[counts.Count - 1]++;
                else
                {
                    distinct.Add(v);
                    counts.Add(1);
                }
            }

            int leftData = 0, zeroData = 0, rightData = 0;
            for (int i = 0; i < distinct.Count; i++)
            {
                if (distinct[i] <= -ZeroThreshold) leftData += counts[i];
                else if (distinct[i] > ZeroThreshold) rightData += counts[i];
                else zeroData += counts[i];
            }

            int leftCount = distinct.FindIndex(v => v > -ZeroThreshold);
            if (leftCount < 0) leftCount = distinct.Count;
            var bounds = new List<double>();
            if (leftCount > 0 && maxBin > 1)
            {
                int leftMaxBin = Math.Max(1, (int)((double)leftData / (sorted.Length - zeroData) * (maxBin - 1)));
                bounds = GreedyFindBin(distinct.GetRange(0, leftCount), counts.GetRange(0, leftCount), leftMaxBin, leftData, minDataInBin);
                if (bounds.Count > 0) bounds[bounds.Count - 1] = -ZeroThreshold;
            }

            int rightStart = -1;
            for (int i = leftCount; i < distinct.Count; i++)
            {
                if (distinct[i] > ZeroThreshold)
                {
                    rightStart = i;
                    break;
                }
            }

            int rightMaxBin = maxBin - 1 - bounds.Count;
            if (rightStart >= 0 && rightMaxBin > 0)
            {
                int rightCount = distinct.Count - rightStart;
                var right = GreedyFindBin(distinct.GetRange(rightStart, rightCount), counts.GetRange(rightStart, rightCount), rightMaxBin, rightData, minDataInBin);
                bounds.Add(ZeroThreshold);
                bounds.AddRange(right);
            }
            else
            {
                bounds.Add(double.PositiveInfinity);
            }

            return bounds.ToArray();
        }

        // LightGBM's GreedyFindBin over sorted distinct values and their counts.
        private static List<double> GreedyFindBin(List<double> values, List<int> counts, int maxBin, int totalCount, int minDataInBin)
        {
            var upperBounds = new List<double>();
            int distinctCount = values.Count;
            if (distinctCount <= maxBin)
            {
                int inBin = 0;
                for (int i = 0; i < distinctCount - 1; i++)
                {
                    inBin += counts[i];
                    if (inBin >= minDataInBin)
                    {
                        double value = DoubleUpperBound((values[i] + values[i + 1]) / 2.0);
                        if (upperBounds.Count == 0 || !EqualOrdered(upperBounds[upperBounds.Count - 1], value))
                        {
                            upperBounds.Add(value);
                            inBin = 0;
                        }
                    }
                }

                upperBounds.Add(double.PositiveInfinity);
                return upperBounds;
            }

            if (minDataInBin > 0)
            {
                maxBin = Math.Max(1, Math.Min(maxBin, totalCount / minDataInBin));
            }

            double meanBinSize = (double)totalCount / maxBin;
            int restBinCount = maxBin;
            int restSampleCount = totalCount;
            var isBig = new bool[distinctCount];
            for (int i = 0; i < distinctCount; i++)
            {
                if (counts[i] >= meanBinSize)
                {
                    isBig[i] = true;
                    restBinCount--;
                    restSampleCount -= counts[i];
                }
            }

            meanBinSize = (double)restSampleCount / restBinCount;
            var uppers = new double[maxBin];
            var lowers = new double[maxBin];
            for (int i = 0; i < maxBin; i++)
            {
                uppers[i] = double.PositiveInfinity;
                lowers[i] = double.PositiveInfinity;
            }

            int binCount = 0;
            lowers[0] = values[0];
            int current = 0;
            for (int i = 0; i < distinctCount - 1; i++)
            {
                if (!isBig[i]) restSampleCount -= counts[i];
                current += counts[i];
                if (isBig[i] || current >= meanBinSize || (isBig[i + 1] && current >= Math.Max(1.0, meanBinSize * 0.5)))
                {
                    uppers[binCount] = values[i];
                    binCount++;
                    lowers[binCount] = values[i + 1];
                    if (binCount >= maxBin - 1) break;
                    current = 0;
                    if (!isBig[i])
                    {
                        restBinCount--;
                        meanBinSize = restSampleCount / (double)restBinCount;
                    }
                }
            }

            binCount++;
            for (int i = 0; i < binCount - 1; i++)
            {
                double value = DoubleUpperBound((uppers[i] + lowers[i + 1]) / 2.0);
                if (upperBounds.Count == 0 || !EqualOrdered(upperBounds[upperBounds.Count - 1], value))
                {
                    upperBounds.Add(value);
                }
            }

            upperBounds.Add(double.PositiveInfinity);
            return upperBounds;
        }

        // The next representable double above a finite value (LightGBM's GetDoubleUpperBound).
        private static double DoubleUpperBound(double value)
        {
            if (double.IsNaN(value) || double.IsInfinity(value)) return value;
            if (value == 0.0) return double.Epsilon;
            long bits = BitConverter.DoubleToInt64Bits(value);
            bits += value > 0 ? 1 : -1;
            return BitConverter.Int64BitsToDouble(bits);
        }

        // LightGBM's CheckDoubleEqualOrdered: b (not below a) equals a up to one representable step.
        private static bool EqualOrdered(double a, double b) => b <= DoubleUpperBound(a);
    }
}

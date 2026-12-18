using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// Handles conditional vector generation and training-by-sampling for CTGAN.
/// Implements the sampling strategy from the CTGAN paper that ensures all categories
/// are represented equally during training.
/// </summary>
/// <remarks>
/// <para>
/// The CTGAN paper introduces "training-by-sampling" to handle imbalanced categorical columns:
/// 1. Randomly pick a discrete/categorical column
/// 2. Randomly pick a category value from that column (with equal probability)
/// 3. Construct a conditional vector indicating the selected category
/// 4. Sample a real row that has the selected category value
///
/// This ensures that rare categories are sampled proportionally during training,
/// preventing the generator from ignoring minority classes.
/// </para>
/// <para>
/// <b>For Beginners:</b> Real data often has imbalanced categories. For example, in a
/// "car color" column, 80% might be "white" and only 2% "yellow". Without special handling,
/// the generator would mostly learn to produce white cars.
///
/// The data sampler fixes this by:
/// 1. Picking a random categorical column
/// 2. Picking a random category (so "yellow" gets equal chance as "white")
/// 3. Finding a real row with that category to use as training data
/// 4. Creating a "conditional vector" that tells the generator what category to produce
///
/// This ensures the generator learns to produce all categories well.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ComponentType(ComponentType.DataLoader)]
[PipelineStage(PipelineStage.Preprocessing)]
public class CTGANDataSampler<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly Random _random;

    // Per discrete/categorical column: list of row indices per category
    private readonly List<DiscreteColumnInfo> _discreteColumnInfos = new();

    // Indices of discrete/categorical columns in the original data
    private readonly List<int> _discreteColumnIndices = new();

    // Total width of the conditional vector
    private int _condVectorWidth;

    // Total number of rows in the training data (for random row selection when no categorical columns)
    private int _totalRows;

    /// <summary>
    /// Gets the width of the conditional vector.
    /// </summary>
    public int ConditionalVectorWidth => _condVectorWidth;

    /// <summary>
    /// Gets the number of discrete/categorical columns used for conditioning.
    /// </summary>
    public int NumDiscreteColumns => _discreteColumnIndices.Count;

    /// <summary>
    /// Initializes a new <see cref="CTGANDataSampler{T}"/>.
    /// </summary>
    /// <param name="random">Random number generator.</param>
    public CTGANDataSampler(Random random)
    {
        _random = random;
    }

    /// <summary>
    /// Builds the category-to-row-index tables from the training data.
    /// </summary>
    /// <param name="data">The original (untransformed) data matrix.</param>
    /// <param name="columns">Column metadata.</param>
    public void Fit(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns)
    {
        _discreteColumnInfos.Clear();
        _discreteColumnIndices.Clear();
        _condVectorWidth = 0;
        _totalRows = data.Rows;

        for (int col = 0; col < columns.Count; col++)
        {
            var meta = columns[col];
            if (!meta.IsCategorical) continue;

            _discreteColumnIndices.Add(col);

            // Build row-index lists for each category
            int numCats = meta.NumCategories;
            var rowsByCategory = new List<int>[numCats];
            for (int c = 0; c < numCats; c++)
            {
                rowsByCategory[c] = new List<int>();
            }

            // Category index of every row: the value rounded half to even, as Math.Round does.
            var categoryOfRow = AiDotNetEngine.Current.TensorRound(data.GetColumn(col).AsTensor()).Cast<int>().ToArray();
            for (int row = 0; row < data.Rows; row++)
            {
                int catIdx = categoryOfRow[row];
                if (catIdx >= 0 && catIdx < numCats)
                {
                    rowsByCategory[catIdx].Add(row);
                }
            }

            // Log-frequency category-sampling distribution (Xu 2019 §4.3). The
            // paper samples the conditioned category from the LOGARITHM of its
            // frequency, not uniformly — this is the actual imbalance-handling
            // mechanism of training-by-sampling (it lifts rare categories without
            // fully flattening to uniform, which would over-represent noise). The
            // official CTGAN uses log(count + 1) normalized.
            var logFreqProb = new double[numCats];
            double probSum = 0;
            for (int c = 0; c < numCats; c++)
            {
                logFreqProb[c] = Math.Log(rowsByCategory[c].Count + 1.0);
                probSum += logFreqProb[c];
            }
            if (probSum > 1e-12)
                for (int c = 0; c < numCats; c++) logFreqProb[c] /= probSum;
            else
                for (int c = 0; c < numCats; c++) logFreqProb[c] = 1.0 / numCats;

            _discreteColumnInfos.Add(new DiscreteColumnInfo(numCats, rowsByCategory, logFreqProb));
            _condVectorWidth += numCats;
        }
    }

    /// <summary>
    /// Full training-by-sampling draw (Xu 2019 §4.3) exposing everything the
    /// generator's conditional cross-entropy loss needs: the one-hot conditional
    /// vector, a MASK that is 1 only over the selected column's category block,
    /// the selected discrete-column and category indices, and a real row index
    /// whose value in that column equals the selected category.
    /// </summary>
    public (Vector<T> CondVector, Vector<T> Mask, int DiscreteColIndex, int CategoryIndex, int RowIndex) SampleCondVecWithMask()
    {
        var condVector = new Vector<T>(_condVectorWidth);
        if (_discreteColumnInfos.Count == 0)
        {
            int randomRow = _totalRows > 0 ? _random.Next(_totalRows) : 0;
            return (condVector, new Vector<T>(_condVectorWidth), -1, -1, randomRow);
        }

        int colIdx = _random.Next(_discreteColumnInfos.Count);
        var colInfo = _discreteColumnInfos[colIdx];
        int catIdx = SampleCategoryByLogFreq(colInfo);

        int condOffset = 0;
        for (int c = 0; c < colIdx; c++) condOffset += _discreteColumnInfos[c].NumCategories;

        condVector[condOffset + catIdx] = NumOps.One;
        // 1 over the selected column's category block, 0 elsewhere.
        var mask = new Vector<T>(Enumerable.Repeat(NumOps.Zero, condOffset)
            .Concat(Enumerable.Repeat(NumOps.One, colInfo.NumCategories))
            .Concat(Enumerable.Repeat(NumOps.Zero, _condVectorWidth - condOffset - colInfo.NumCategories)));

        var rows = colInfo.RowsByCategory[catIdx];
        int rowIdx = rows.Count > 0 ? rows[_random.Next(rows.Count)] : (_totalRows > 0 ? _random.Next(_totalRows) : 0);

        return (condVector, mask, colIdx, catIdx, rowIdx);
    }

    /// <summary>
    /// Samples a category index from a discrete column's log-frequency
    /// distribution (Xu 2019 §4.3), falling back to a populated category if the
    /// draw lands on an empty one.
    /// </summary>
    private int SampleCategoryByLogFreq(DiscreteColumnInfo colInfo)
    {
        double u = _random.NextDouble();
        double acc = 0;
        int catIdx = colInfo.NumCategories - 1;
        for (int c = 0; c < colInfo.NumCategories; c++)
        {
            acc += colInfo.CategoryProb[c];
            if (u <= acc) { catIdx = c; break; }
        }
        // Guard: if the chosen category has no real rows, resample to a populated one.
        int guard = 0;
        while (colInfo.RowsByCategory[catIdx].Count == 0 && colInfo.NumCategories > 1 && guard++ < 64)
        {
            catIdx = _random.Next(colInfo.NumCategories);
        }
        return catIdx;
    }

    /// <summary>
    /// Samples a conditional vector and a corresponding real row index for training.
    /// </summary>
    /// <returns>
    /// A tuple of (conditionalVector, rowIndex) where conditionalVector is the one-hot
    /// conditional vector and rowIndex is the index of a real row matching the condition.
    /// </returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method:
    /// 1. Picks a random categorical column
    /// 2. Picks a random category from that column (equally likely)
    /// 3. Finds a real data row that has that category
    /// 4. Returns the conditional vector (telling the generator what to produce)
    ///    and the row index (for training the discriminator with a matching real row)
    /// </para>
    /// </remarks>
    public (Vector<T> CondVector, int RowIndex) SampleConditionAndRow()
    {
        var condVector = new Vector<T>(_condVectorWidth);

        if (_discreteColumnInfos.Count == 0)
        {
            // No categorical columns; return zero vector and random index from whole dataset
            int randomRow = _totalRows > 0 ? _random.Next(_totalRows) : 0;
            return (condVector, randomRow);
        }

        // Step 1: Pick a random discrete column (uniform over columns, per paper)
        int colIdx = _random.Next(_discreteColumnInfos.Count);
        var colInfo = _discreteColumnInfos[colIdx];

        // Step 2: Pick a category by LOG-FREQUENCY (Xu 2019 §4.3), not uniformly.
        int catIdx = SampleCategoryByLogFreq(colInfo);

        // Step 3: Set the conditional vector
        int condOffset = 0;
        for (int c = 0; c < colIdx; c++)
        {
            condOffset += _discreteColumnInfos[c].NumCategories;
        }
        condVector[condOffset + catIdx] = NumOps.One;

        // Step 4: Sample a real row with this category value
        var rows = colInfo.RowsByCategory[catIdx];
        int rowIdx = rows.Count > 0 ? rows[_random.Next(rows.Count)] : 0;

        return (condVector, rowIdx);
    }

    /// <summary>
    /// Generates a conditional vector for a specific category in generation mode.
    /// </summary>
    /// <param name="discreteColIndex">Index into the discrete columns list (0-based).</param>
    /// <param name="categoryIndex">The category index to condition on.</param>
    /// <returns>A conditional vector with the specified condition set.</returns>
    public Vector<T> CreateConditionVector(int discreteColIndex, int categoryIndex)
    {
        var condVector = new Vector<T>(_condVectorWidth);

        if (discreteColIndex >= 0 && discreteColIndex < _discreteColumnInfos.Count)
        {
            int condOffset = 0;
            for (int c = 0; c < discreteColIndex; c++)
            {
                condOffset += _discreteColumnInfos[c].NumCategories;
            }

            if (categoryIndex >= 0 && categoryIndex < _discreteColumnInfos[discreteColIndex].NumCategories)
            {
                condVector[condOffset + categoryIndex] = NumOps.One;
            }
        }

        return condVector;
    }

    /// <summary>
    /// Generates a conditional vector for unconditional generation: a uniform discrete column, then a category from
    /// its log-frequency distribution (ctgan sample_original_condvec).
    /// </summary>
    /// <returns>A random conditional vector.</returns>
    public Vector<T> SampleRandomConditionVector()
    {
        var condVector = new Vector<T>(_condVectorWidth);

        if (_discreteColumnInfos.Count == 0)
        {
            return condVector;
        }

        // ctgan DataSampler.sample_original_condvec: one draw over the flattened per-column log-frequency table,
        // renormalized. Each column's row sums to 1, so that is a uniform column and then a category from the
        // column's log-frequency distribution; generation then reproduces the training conditions instead of
        // over-sampling rare categories with a uniform category draw.
        int colIdx = _random.Next(_discreteColumnInfos.Count);
        int catIdx = SampleCategoryByLogFreq(_discreteColumnInfos[colIdx]);

        int condOffset = 0;
        for (int c = 0; c < colIdx; c++)
        {
            condOffset += _discreteColumnInfos[c].NumCategories;
        }
        condVector[condOffset + catIdx] = NumOps.One;

        return condVector;
    }

    #region Internal Types

    private sealed class DiscreteColumnInfo
    {
        public int NumCategories { get; }
        public List<int>[] RowsByCategory { get; }

        /// <summary>Log-frequency sampling distribution over categories (Xu 2019 §4.3).</summary>
        public double[] CategoryProb { get; }

        public DiscreteColumnInfo(int numCategories, List<int>[] rowsByCategory, double[] categoryProb)
        {
            NumCategories = numCategories;
            RowsByCategory = rowsByCategory;
            CategoryProb = categoryProb;
        }
    }

    #endregion
}

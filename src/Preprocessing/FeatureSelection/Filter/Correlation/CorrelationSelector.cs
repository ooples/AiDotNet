using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation;

/// <summary>
/// Feature selector that removes highly correlated features to reduce redundancy.
/// </summary>
/// <remarks>
/// <para>
/// CorrelationSelector identifies and removes features that are highly correlated with other
/// features. When features are strongly correlated, they provide redundant information, so
/// keeping just one of them can simplify your model without losing predictive power.
/// </para>
/// <para><b>For Beginners:</b> This selector removes duplicate or redundant information from your data.
///
/// Imagine you're collecting data about houses and include both:
/// - Square footage of the house
/// - Number of rooms
/// - Price
///
/// Square footage and number of rooms are often highly correlated (bigger houses tend to have
/// more rooms). This selector would detect this relationship and might keep only one of these
/// features, reducing redundancy while preserving the most important information.
///
/// By eliminating redundant features:
/// - Your model trains faster
/// - You reduce the risk of overfitting
/// - The model becomes easier to interpret and explain
///
/// The threshold setting controls how strict this filtering is:
/// - Higher values (e.g., 0.9) allow more features to be included
/// - Lower values (e.g., 0.5) result in more features being removed
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class CorrelationSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly double _threshold;

    // Fitted parameters
    private int[]? _selectedFeatures;
    private int _nInputFeatures;
    private Matrix<T>? _correlationMatrix;

    /// <summary>
    /// Gets the correlation threshold above which features are considered highly correlated.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This value determines how similar two features need to be before
    /// one is removed. Values range from 0 to 1:
    /// - 0: No correlation (features are completely unrelated)
    /// - 1: Perfect correlation (features are identical)
    ///
    /// A common threshold is 0.5, meaning features with absolute correlation above 0.5 are
    /// considered highly correlated.
    /// </para>
    /// </remarks>
    public double Threshold => _threshold;

    /// <summary>
    /// Gets the indices of selected features after fitting.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> After fitting, this property tells you which original column
    /// indices were kept. For example, if you started with 10 features and this returns [0, 2, 5, 8],
    /// it means features 0, 2, 5, and 8 were kept and the others were removed due to high correlation.
    /// </para>
    /// </remarks>
    public int[]? SelectedFeatures => _selectedFeatures;

    /// <summary>
    /// Gets the number of selected features after fitting.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This tells you how many features remain after removing
    /// correlated ones. If you started with 20 features and this returns 8, it means
    /// 12 features were removed due to high correlation.
    /// </para>
    /// </remarks>
    public int SelectedCount => _selectedFeatures?.Length ?? 0;

    /// <summary>
    /// Gets the correlation matrix computed during fitting.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is a square matrix where the value at position [i, j]
    /// represents the correlation between feature i and feature j. Values range from -1 to 1:
    /// - +1: Perfect positive correlation
    /// - 0: No correlation
    /// - -1: Perfect negative correlation
    /// </para>
    /// </remarks>
    public Matrix<T>? CorrelationMatrix => _correlationMatrix;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Feature selection removes columns entirely, so we cannot
    /// recover the removed data. Unlike scaling which can be reversed, feature selection
    /// is a one-way transformation.
    /// </para>
    /// </remarks>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="CorrelationSelector{T}"/>.
    /// </summary>
    /// <param name="threshold">Correlation threshold above which features are considered highly correlated.
    /// Features with absolute correlation above this with an already-selected feature will be removed.
    /// Defaults to 0.5.</param>
    /// <param name="columnIndices">The column indices to consider, or null for all columns.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a new correlation-based feature selector.
    ///
    /// The threshold parameter controls how aggressive the filtering is:
    /// - threshold = 0.9: Only removes nearly identical features
    /// - threshold = 0.5: Removes moderately correlated features (default)
    /// - threshold = 0.2: Aggressively removes even weakly correlated features
    ///
    /// The columnIndices parameter lets you apply selection only to specific columns.
    /// </para>
    /// </remarks>
    public CorrelationSelector(
        double threshold = 0.5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (threshold < 0 || threshold > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(threshold),
                "Threshold must be between 0 and 1.");
        }

        _threshold = threshold;
    }

    /// <summary>
    /// Computes the correlation matrix and determines which features to keep.
    /// </summary>
    /// <param name="data">The training data matrix where each column is a feature.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method analyzes your data to find correlated features:
    ///
    /// 1. First, it calculates the Pearson correlation between every pair of features
    /// 2. Then, it processes features in order:
    ///    - The first feature is always kept
    ///    - For each subsequent feature, check if it's highly correlated with any already-selected feature
    ///    - If not highly correlated with any selected feature, add it to the selected set
    ///
    /// This ensures we keep the first feature from each group of correlated features.
    /// </para>
    /// </remarks>
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCoreCpuFast(data, n, p);
            return;
        }

        var columnsToProcess = GetColumnsToProcess(_nInputFeatures);
        var processSet = new HashSet<int>(columnsToProcess);

        // Compute full correlation matrix for analysis
        var correlations = FeatureScoringTensorOps.CorrelationMatrix(Tensor<T>.FromMatrix(data));
        _correlationMatrix = correlations.ToMatrix();

        // Flattened (i * p + j) positions of the pairs whose absolute correlation exceeds the threshold
        var highlyCorrelated = new HashSet<int>(PreprocessingTensorOps.MaskPositions(
            Engine.TensorGreaterThan(Engine.TensorAbs(correlations), NumOps.FromDouble(_threshold))));

        // Select features using greedy forward selection
        var selectedList = new List<int>();

        for (int i = 0; i < _nInputFeatures; i++)
        {
            if (!processSet.Contains(i))
            {
                // Pass-through columns are always included
                selectedList.Add(i);
                continue;
            }

            bool isIndependent = true;

            // Check correlation with already selected features
            foreach (int j in selectedList)
            {
                if (!processSet.Contains(j))
                {
                    continue; // Skip pass-through columns in correlation check
                }

                if (highlyCorrelated.Contains(i * _nInputFeatures + j))
                {
                    isIndependent = false;
                    break;
                }
            }

            if (isIndependent)
            {
                selectedList.Add(i);
            }
        }

        // Safety check: ensure at least one feature is selected
        if (selectedList.Count == 0 && _nInputFeatures > 0)
        {
            selectedList.Add(0);
        }

        _selectedFeatures = selectedList.ToArray();
    }

    private void FitCoreCpuFast(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double invN = 1.0 / n;
        var columnsToProcess = GetColumnsToProcess(p);

        bool[] inProcess = ArrayPool<bool>.Shared.Rent(p);
        double[] centered = ArrayPool<double>.Shared.Rent(p * n);
        double[] normInv = ArrayPool<double>.Shared.Rent(p);
        bool[] usable = ArrayPool<bool>.Shared.Rent(p);
        double[] corrArr = ArrayPool<double>.Shared.Rent(p * p);
        int[] selectedBuf = ArrayPool<int>.Shared.Rent(p);

        try
        {
            Array.Clear(inProcess, 0, p);
            for (int i = 0; i < columnsToProcess.Length; i++)
            {
                int col = columnsToProcess[i];
                if ((uint)col < (uint)p)
                    inProcess[col] = true;
            }

            ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());
            for (int j = 0; j < p; j++)
            {
                double sum = 0.0;
                int colOff = j * n;
                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        centered[colOff + i] = v;
                        sum += v;
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        centered[colOff + i] = v;
                        sum += v;
                    }
                }

                double mean = sum * invN;
                double ss = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double d = centered[colOff + i] - mean;
                    centered[colOff + i] = d;
                    ss += d * d;
                }

                if (ss > 1e-10)
                {
                    usable[j] = true;
                    normInv[j] = Math.Sqrt(ss);
                }
                else
                {
                    usable[j] = false;
                    normInv[j] = 0.0;
                }
            }

            for (int a = 0; a < p; a++)
            {
                corrArr[a * p + a] = 1.0;
                int aOff = a * n;
                bool aOk = usable[a];
                double aNorm = normInv[a];
                for (int b = a + 1; b < p; b++)
                {
                    double rVal = 0.0;
                    if (aOk && usable[b])
                    {
                        int bOff = b * n;
                        double dot = 0.0;
                        for (int i = 0; i < n; i++)
                            dot += centered[aOff + i] * centered[bOff + i];
                        rVal = dot / (aNorm * normInv[b]);
                        if (rVal > 1.0) rVal = 1.0;
                        else if (rVal < -1.0) rVal = -1.0;
                    }
                    corrArr[a * p + b] = rVal;
                    corrArr[b * p + a] = rVal;
                }
            }

            var corrMat = new Matrix<T>(p, p);
            int pp = p * p;
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(corrMat.AsWritableSpan()));
                for (int idx = 0; idx < pp; idx++)
                    Unsafe.Add(ref dst, idx) = corrArr[idx];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(corrMat.AsWritableSpan()));
                for (int idx = 0; idx < pp; idx++)
                    Unsafe.Add(ref dst, idx) = (float)corrArr[idx];
            }
            _correlationMatrix = corrMat;

            double thresh = isDouble ? _threshold : (float)_threshold;
            int selCount = 0;
            for (int i = 0; i < p; i++)
            {
                if (!inProcess[i])
                {
                    selectedBuf[selCount++] = i;
                    continue;
                }

                bool isIndependent = true;
                int iRow = i * p;
                for (int s = 0; s < selCount; s++)
                {
                    int j = selectedBuf[s];
                    if (!inProcess[j])
                        continue;

                    double cVal = isDouble ? Math.Abs(corrArr[iRow + j]) : Math.Abs((float)corrArr[iRow + j]);
                    if (cVal > thresh)
                    {
                        isIndependent = false;
                        break;
                    }
                }

                if (isIndependent)
                    selectedBuf[selCount++] = i;
            }

            if (selCount == 0 && p > 0)
                selectedBuf[selCount++] = 0;

            var selected = new int[selCount];
            Array.Copy(selectedBuf, 0, selected, 0, selCount);
            _selectedFeatures = selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(selectedBuf);
            ArrayPool<double>.Shared.Return(corrArr);
            ArrayPool<bool>.Shared.Return(usable);
            ArrayPool<double>.Shared.Return(normInv);
            ArrayPool<double>.Shared.Return(centered);
            ArrayPool<bool>.Shared.Return(inProcess);
        }
    }

    /// <summary>
    /// Removes features that are highly correlated with other selected features.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The data with correlated features removed.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method applies the feature selection learned during fitting.
    /// It keeps only the columns that were determined to be independent (not highly correlated).
    ///
    /// For example, if you have 10 columns and the fitting determined that columns [0, 2, 5, 8]
    /// are independent, this method returns a matrix with only those 4 columns.
    /// </para>
    /// </remarks>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedFeatures is null)
        {
            throw new InvalidOperationException("Selector has not been fitted.");
        }

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int cols = data.Columns;
            int outCols = _selectedFeatures.Length;
            for (int c = 0; c < outCols; c++)
            {
                if ((uint)_selectedFeatures[c] >= (uint)cols)
                    throw new ArgumentOutOfRangeException(nameof(data),
                        $"Selected column index {_selectedFeatures[c]} is out of range for input with {cols} columns.");
            }
            var result = new Matrix<T>(rows, outCols);
            if (rows > 0 && outCols > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int srcRow = r * cols;
                        int dstRow = r * outCols;
                        for (int c = 0; c < outCols; c++)
                            Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + _selectedFeatures[c]);
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int srcRow = r * cols;
                        int dstRow = r * outCols;
                        for (int c = 0; c < outCols; c++)
                            Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + _selectedFeatures[c]);
                    }
                }
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedFeatures);
    }

    /// <summary>
    /// Inverse transformation is not supported for feature selection.
    /// </summary>
    /// <param name="data">The transformed data.</param>
    /// <returns>Never returns - always throws.</returns>
    /// <exception cref="NotSupportedException">Always thrown because feature selection cannot be reversed.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Once features are removed, we cannot get them back because the
    /// data is gone. Unlike scaling (where we can multiply/divide to reverse), feature selection
    /// permanently removes columns from the data.
    /// </para>
    /// </remarks>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException(
            "CorrelationSelector does not support inverse transformation. " +
            "Feature selection removes data that cannot be recovered.");
    }

    /// <summary>
    /// Gets a boolean mask indicating which features are selected.
    /// </summary>
    /// <returns>Array where true indicates the feature is selected.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Returns an array of true/false values, one for each original feature.
    /// True means the feature was kept; false means it was removed due to high correlation.
    ///
    /// For example, if GetSupportMask() returns [true, false, true, false, true], it means
    /// features 0, 2, and 4 were kept, while features 1 and 3 were removed.
    /// </para>
    /// </remarks>
    public bool[] GetSupportMask()
    {
        if (_selectedFeatures is null)
        {
            throw new InvalidOperationException("Selector has not been fitted.");
        }

        var mask = new bool[_nInputFeatures];
        var selectedSet = new HashSet<int>(_selectedFeatures);

        for (int i = 0; i < _nInputFeatures; i++)
        {
            mask[i] = selectedSet.Contains(i);
        }

        return mask;
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    /// <param name="inputFeatureNames">Optional names of the input features.</param>
    /// <returns>Names of the selected features.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Returns the names of features that were kept.
    /// If you provided names like ["age", "height", "weight", "income"] and features 0 and 2
    /// were selected, this returns ["age", "weight"].
    /// </para>
    /// </remarks>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedFeatures is null)
        {
            return Array.Empty<string>();
        }

        var names = new string[_selectedFeatures.Length];
        for (int i = 0; i < _selectedFeatures.Length; i++)
        {
            int col = _selectedFeatures[i];
            names[i] = inputFeatureNames is not null && col < inputFeatureNames.Length
                ? inputFeatureNames[col]
                : $"x{col}";
        }

        return names;
    }

    /// <summary>
    /// Gets the correlations between a specific feature and all selected features.
    /// </summary>
    /// <param name="featureIndex">The index of the feature to check.</param>
    /// <returns>Dictionary mapping selected feature indices to their correlation with the specified feature.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is useful for understanding why a feature was kept or removed.
    /// It shows how correlated a specific feature is with each of the selected features.
    ///
    /// For example, if feature 5 was removed and you call this method with index 5, you might see
    /// that it has a high correlation (0.95) with feature 2, which explains why it was removed.
    /// </para>
    /// </remarks>
    public Dictionary<int, T> GetCorrelationsWithSelected(int featureIndex)
    {
        if (_selectedFeatures is null || _correlationMatrix is null)
        {
            throw new InvalidOperationException("Selector has not been fitted.");
        }

        if (featureIndex < 0 || featureIndex >= _nInputFeatures)
        {
            throw new ArgumentOutOfRangeException(nameof(featureIndex));
        }

        ReadOnlySpan<T> featureRow = _correlationMatrix.GetRowReadOnlySpan(featureIndex);
        var correlations = new Dictionary<int, T>(_selectedFeatures.Length);
        foreach (int selectedIdx in _selectedFeatures)
        {
            correlations[selectedIdx] = featureRow[selectedIdx];
        }

        return correlations;
    }
}

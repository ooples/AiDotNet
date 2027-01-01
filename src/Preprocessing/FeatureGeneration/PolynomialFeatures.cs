using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SNVectorD = System.Numerics.Vector<double>;
using SNVectorF = System.Numerics.Vector<float>;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureGeneration;

/// <summary>
/// Generates polynomial and interaction features.
/// </summary>
/// <remarks>
/// <para>
/// PolynomialFeatures generates a new feature matrix consisting of all polynomial combinations
/// of the features with degree less than or equal to the specified degree. For example, with
/// degree=2 and input [a, b], generates [1, a, b, a², ab, b²].
/// </para>
/// <para><b>For Beginners:</b> This transformer creates new features from existing ones:
/// - Polynomial terms: a, a², a³, etc.
/// - Interaction terms: a*b, a*b*c, etc.
/// - Useful for capturing non-linear relationships
///
/// Example with degree=2 and features [x₁, x₂]:
/// Output: [1, x₁, x₂, x₁², x₁x₂, x₂²]
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.FeatureGenerator)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PolynomialFeatures<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly int _degree;
    private readonly bool _interactionOnly;
    private readonly bool _includeBias;

    // Fitted parameters
    private int _nInputFeatures;
    private int _nOutputFeatures;
    private List<int[]>? _powers;
    private int[]? _flatTermOffsets;
    private int[]? _flatTermFeatIdx;
    private int[]? _flatTermExps;

    /// <summary>
    /// Gets the degree of polynomial features.
    /// </summary>
    public int Degree => _degree;

    /// <summary>
    /// Gets whether only interaction features are generated.
    /// </summary>
    public bool InteractionOnly => _interactionOnly;

    /// <summary>
    /// Gets whether a bias (constant) column is included.
    /// </summary>
    public bool IncludeBias => _includeBias;

    /// <summary>
    /// Gets the number of input features.
    /// </summary>
    public int NInputFeatures => _nInputFeatures;

    /// <summary>
    /// Gets the number of output features after transformation.
    /// </summary>
    public int NOutputFeatures => _nOutputFeatures;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    /// <remarks>
    /// Inverse transform is not supported because polynomial feature generation is not reversible.
    /// </remarks>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="PolynomialFeatures{T}"/>.
    /// </summary>
    /// <param name="degree">The maximum degree of polynomial features. Defaults to 2.</param>
    /// <param name="interactionOnly">If true, only interaction features are produced (no x², x³, etc.). Defaults to false.</param>
    /// <param name="includeBias">If true, includes a bias (constant 1) column. Defaults to true.</param>
    /// <param name="columnIndices">The column indices to use for polynomial generation. If null, uses all columns.</param>
    public PolynomialFeatures(
        int degree = 2,
        bool interactionOnly = false,
        bool includeBias = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (degree < 1)
        {
            throw new ArgumentException("Degree must be at least 1.", nameof(degree));
        }

        _degree = degree;
        _interactionOnly = interactionOnly;
        _includeBias = includeBias;
    }

    /// <summary>
    /// Learns the polynomial feature combinations from the training data.
    /// </summary>
    /// <param name="data">The training data matrix where each column is a feature.</param>
    protected override void FitCore(Matrix<T> data)
    {
        var columnsToProcess = GetColumnsToProcess(data.Columns);
        _nInputFeatures = columnsToProcess.Length;

        // Generate all power combinations
        _powers = new List<int[]>();

        // Generate powers for each degree from 0 (or 1) to _degree
        int minDegree = _includeBias ? 0 : 1;

        for (int d = minDegree; d <= _degree; d++)
        {
            GenerateCombinations(_nInputFeatures, d, _powers);
        }

        _nOutputFeatures = _powers.Count;

        // Pre-flatten non-zero (featureIndex, exponent) descriptors once at Fit time
        // so TransformCore allocates zero descriptor arrays per call.
        int totalFactors = 0;
        for (int p = 0; p < _nOutputFeatures; p++)
        {
            var pw = _powers[p];
            for (int j = 0; j < _nInputFeatures; j++)
            {
                if (pw[j] != 0) totalFactors++;
            }
        }

        var offsets = new int[_nOutputFeatures + 1];
        var featIdx = new int[totalFactors];
        var exps = new int[totalFactors];
        int k = 0;
        for (int p = 0; p < _nOutputFeatures; p++)
        {
            offsets[p] = k;
            var pw = _powers[p];
            for (int j = 0; j < _nInputFeatures; j++)
            {
                if (pw[j] != 0)
                {
                    featIdx[k] = j;
                    exps[k] = pw[j];
                    k++;
                }
            }
        }
        offsets[_nOutputFeatures] = k;
        _flatTermOffsets = offsets;
        _flatTermFeatIdx = featIdx;
        _flatTermExps = exps;
    }

    private void GenerateCombinations(int nFeatures, int degree, List<int[]> result)
    {
        if (degree == 0)
        {
            result.Add(new int[nFeatures]); // All zeros = bias term
            return;
        }

        // Generate all combinations of powers that sum to 'degree'
        var current = new int[nFeatures];
        GenerateCombinationsRecursive(nFeatures, degree, 0, current, result);
    }

    private void GenerateCombinationsRecursive(int nFeatures, int remaining, int startIdx, int[] current, List<int[]> result)
    {
        if (startIdx == nFeatures - 1)
        {
            current[startIdx] = remaining;
            if (IsValidCombination(current))
            {
                result.Add((int[])current.Clone());
            }
            current[startIdx] = 0;
            return;
        }

        // Highest power of the earlier feature first, so each degree lists its terms in scikit-learn's order
        // (combinations with replacement of the feature indices in lexicographic order: a^2, ab, b^2).
        int maxPower = _interactionOnly ? Math.Min(1, remaining) : remaining;
        for (int power = maxPower; power >= 0; power--)
        {
            current[startIdx] = power;
            GenerateCombinationsRecursive(nFeatures, remaining - power, startIdx + 1, current, result);
        }
        current[startIdx] = 0;
    }

    private bool IsValidCombination(int[] powers)
    {
        if (_interactionOnly)
        {
            // For interaction only, each power must be 0 or 1
            foreach (int p in powers)
            {
                if (p > 1) return false;
            }
        }
        return true;
    }

    /// <summary>
    /// Transforms the data by generating polynomial features.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The data with polynomial features.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_powers is null)
        {
            throw new InvalidOperationException("Transformer has not been fitted.");
        }

        var engine = Engine;
        int numRows = data.Rows;
        // The typed kernels build their term descriptors over the selected columns against the fitted power
        // vectors, so they only run when the two widths agree; otherwise the generic path keeps its behaviour.
        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int[]? selectedCols = ColumnIndices is null ? null : GetColumnsToProcess(data.Columns);
            int width = selectedCols is null ? data.Columns : selectedCols.Length;
            if (width == _nInputFeatures)
            {
                if (typeof(T) == typeof(double))
                {
                    return TransformCoreDouble(data, selectedCols);
                }
                if (typeof(T) == typeof(float))
                {
                    return TransformCoreFloat(data, selectedCols);
                }
            }
        }

        var columnsToProcess = GetColumnsToProcess(data.Columns);

        // Relevant feature columns and, lazily, their powers x_j^e
        var features = new Tensor<T>[_nInputFeatures];
        var powers = new Dictionary<(int Feature, int Exponent), Tensor<T>>();
        for (int j = 0; j < _nInputFeatures; j++)
            features[j] = PreprocessingTensorOps.Column(data, columnsToProcess[j]);

        Tensor<T> Power(int feature, int exponent)
        {
            if (exponent == 1)
                return features[feature];
            if (!powers.TryGetValue((feature, exponent), out var value))
            {
                value = engine.TensorMultiply(Power(feature, exponent - 1), features[feature]);
                powers[(feature, exponent)] = value;
            }

            return value;
        }

        // Each polynomial term is the product of its features' powers (the empty product is 1)
        var columns = new List<Tensor<T>>(_powers.Count);
        for (int p = 0; p < _powers.Count; p++)
        {
            Tensor<T>? term = null;
            for (int j = 0; j < _nInputFeatures; j++)
            {
                if (_powers[p][j] == 0)
                    continue;
                var factor = Power(j, _powers[p][j]);
                term = term is null ? factor : engine.TensorMultiply(term, factor);
            }

            columns.Add(term ?? PreprocessingTensorOps.Filled(new[] { numRows }, NumOps.One));
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    private Matrix<T> TransformCoreDouble(Matrix<T> data, int[]? selectedCols)
    {
        int rows = data.Rows;
        int inCols = data.Columns;
        int outCols = _nOutputFeatures;
        var result = new Matrix<T>(rows, outCols);
        if (rows == 0 || outCols == 0) return result;

        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        // Fast SIMD path for degree == 2 with all columns (the overwhelmingly common case)
        if (_degree == 2 && selectedCols is null)
        {
            int vecSize = SNVectorD.Count;
            uint copyBytes = (uint)(inCols * sizeof(double));

            for (int r = 0; r < rows; r++)
            {
                int srcRow = r * inCols;
                int dstRow = r * outCols;
                int outIdx = dstRow;

                if (_includeBias)
                {
                    Unsafe.Add(ref dst, outIdx++) = 1.0;
                }

                // Degree 1: copy all input features directly
                Unsafe.CopyBlockUnaligned(
                    ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, outIdx)),
                    ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, srcRow)),
                    copyBytes);
                outIdx += inCols;

                // Degree 2: x_i * x_j for j = (interactionOnly ? i + 1 : i) .. inCols - 1
                for (int i = 0; i < inCols; i++)
                {
                    double xi = Unsafe.Add(ref src, srcRow + i);
                    int jStart = _interactionOnly ? i + 1 : i;
                    int count = inCols - jStart;
                    int simdEnd = jStart + (count - (count % vecSize));

                    var xiVec = new SNVectorD(xi);
                    int j = jStart;
                    for (; j < simdEnd; j += vecSize)
                    {
                        var xjVec = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, srcRow + j)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, outIdx)), xiVec * xjVec);
                        outIdx += vecSize;
                    }
                    for (; j < inCols; j++)
                    {
                        Unsafe.Add(ref dst, outIdx++) = xi * Unsafe.Add(ref src, srcRow + j);
                    }
                }
            }

            return result;
        }

        var offsets = _flatTermOffsets!;
        var featIdx = _flatTermFeatIdx!;
        var exps = _flatTermExps!;

        for (int r = 0; r < rows; r++)
        {
            int srcRow = r * inCols;
            int dstRow = r * outCols;
            for (int p = 0; p < outCols; p++)
            {
                int start = offsets[p];
                int end = offsets[p + 1];
                double prod = 1.0;
                for (int k = start; k < end; k++)
                {
                    int col = selectedCols is null ? featIdx[k] : selectedCols[featIdx[k]];
                    double v = Unsafe.Add(ref src, srcRow + col);
                    int e = exps[k];
                    if (e == 1) prod *= v;
                    else if (e == 2) prod *= v * v;
                    else if (e == 3) prod *= v * v * v;
                    else
                    {
                        // Repeated multiplication, as the generic path forms x^e = x^(e-1) * x.
                        double pw = v * v * v;
                        for (int m = 3; m < e; m++) pw *= v;
                        prod *= pw;
                    }
                }
                Unsafe.Add(ref dst, dstRow + p) = prod;
            }
        }

        return result;
    }

    private Matrix<T> TransformCoreFloat(Matrix<T> data, int[]? selectedCols)
    {
        int rows = data.Rows;
        int inCols = data.Columns;
        int outCols = _nOutputFeatures;
        var result = new Matrix<T>(rows, outCols);
        if (rows == 0 || outCols == 0) return result;

        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        // Fast SIMD path for degree == 2 with all columns (the overwhelmingly common case)
        if (_degree == 2 && selectedCols is null)
        {
            int vecSize = SNVectorF.Count;
            uint copyBytes = (uint)(inCols * sizeof(float));

            for (int r = 0; r < rows; r++)
            {
                int srcRow = r * inCols;
                int dstRow = r * outCols;
                int outIdx = dstRow;

                if (_includeBias)
                {
                    Unsafe.Add(ref dst, outIdx++) = 1f;
                }

                // Degree 1: copy all input features directly
                Unsafe.CopyBlockUnaligned(
                    ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dst, outIdx)),
                    ref Unsafe.As<float, byte>(ref Unsafe.Add(ref src, srcRow)),
                    copyBytes);
                outIdx += inCols;

                // Degree 2: x_i * x_j for j = (interactionOnly ? i + 1 : i) .. inCols - 1
                for (int i = 0; i < inCols; i++)
                {
                    float xi = Unsafe.Add(ref src, srcRow + i);
                    int jStart = _interactionOnly ? i + 1 : i;
                    int count = inCols - jStart;
                    int simdEnd = jStart + (count - (count % vecSize));

                    var xiVec = new SNVectorF(xi);
                    int j = jStart;
                    for (; j < simdEnd; j += vecSize)
                    {
                        var xjVec = Unsafe.ReadUnaligned<SNVectorF>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref src, srcRow + j)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dst, outIdx)), xiVec * xjVec);
                        outIdx += vecSize;
                    }
                    for (; j < inCols; j++)
                    {
                        Unsafe.Add(ref dst, outIdx++) = xi * Unsafe.Add(ref src, srcRow + j);
                    }
                }
            }

            return result;
        }

        var offsets = _flatTermOffsets!;
        var featIdx = _flatTermFeatIdx!;
        var exps = _flatTermExps!;

        for (int r = 0; r < rows; r++)
        {
            int srcRow = r * inCols;
            int dstRow = r * outCols;
            for (int p = 0; p < outCols; p++)
            {
                int start = offsets[p];
                int end = offsets[p + 1];
                float prod = 1f;
                for (int k = start; k < end; k++)
                {
                    int col = selectedCols is null ? featIdx[k] : selectedCols[featIdx[k]];
                    float v = Unsafe.Add(ref src, srcRow + col);
                    int e = exps[k];
                    if (e == 1) prod *= v;
                    else if (e == 2) prod *= v * v;
                    else if (e == 3) prod *= v * v * v;
                    else
                    {
                        // Repeated multiplication rounded in float at each step, as the generic path forms
                        // x^e = x^(e-1) * x; a double Math.Pow rounded once differs in the last bit.
                        float pw = v * v * v;
                        for (int m = 3; m < e; m++) pw *= v;
                        prod *= pw;
                    }
                }
                Unsafe.Add(ref dst, dstRow + p) = prod;
            }
        }

        return result;
    }

    /// <summary>
    /// Inverse transformation is not supported for polynomial features.
    /// </summary>
    /// <param name="data">The transformed data.</param>
    /// <returns>Never returns - always throws.</returns>
    /// <exception cref="NotSupportedException">Always thrown because polynomial expansion is not reversible.</exception>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException(
            "PolynomialFeatures does not support inverse transformation. " +
            "Polynomial feature generation is not reversible.");
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    /// <param name="inputFeatureNames">The input feature names.</param>
    /// <returns>The output feature names with polynomial notation.</returns>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_powers is null)
        {
            return Array.Empty<string>();
        }

        var columnsToProcess = GetColumnsToProcess(_nInputFeatures);
        string[] names = inputFeatureNames ??
            Enumerable.Range(0, _nInputFeatures).Select(i => $"x{i}").ToArray();

        // Map to actual column names
        if (inputFeatureNames is not null && columnsToProcess.Length < inputFeatureNames.Length)
        {
            names = columnsToProcess.Select(c => inputFeatureNames[c]).ToArray();
        }

        var outputNames = new string[_powers.Count];
        for (int p = 0; p < _powers.Count; p++)
        {
            var parts = new List<string>();
            for (int j = 0; j < _nInputFeatures; j++)
            {
                if (_powers[p][j] == 1)
                {
                    parts.Add(names[j]);
                }
                else if (_powers[p][j] > 1)
                {
                    parts.Add($"{names[j]}^{_powers[p][j]}");
                }
            }

            if (parts.Count == 0)
            {
                outputNames[p] = "1"; // Bias term
            }
            else
            {
                outputNames[p] = string.Join("*", parts);
            }
        }

        return outputNames;
    }
}

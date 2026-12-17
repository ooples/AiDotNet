using AiDotNet.AnomalyDetection;
using AiDotNet.Attributes;
using AiDotNet.DecompositionMethods.MatrixDecomposition;
using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.TransferLearning.FeatureMapping;

/// <summary>
/// Maps features between two domains with a linear map learned from the principal axes of each domain.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <remarks>
/// <para>
/// Training runs a principal component analysis of each centered domain (the eigendecomposition of its sample
/// covariance, normalized by n - 1, as scikit-learn's PCA). With the source axes V_s, the target axes V_t, their
/// variances l_s and l_t and r the number of components both domains carry (at most min(source dimension, target
/// dimension)), the i-th source axis is aligned with the i-th target axis and rescaled to the target's spread:
/// </para>
/// <para>
/// MapToTarget(x) = mu_t + (x - mu_s) V_s diag(sqrt(l_t / l_s)) V_t^T, and MapToSource is its Moore-Penrose
/// pseudo-inverse, MapToSource(z) = mu_s + (z - mu_t) V_t diag(sqrt(l_s / l_t)) V_s^T. Mapping a source point to the
/// target domain and back returns its projection on the source's leading r axes (the point itself when r is the
/// source dimension). Each axis is signed as scikit-learn signs PCA components: its largest-magnitude entry is
/// positive.
/// </para>
/// <para>
/// The mapping confidence is the Bhattacharyya coefficient of the two domains' normalized variance spectra over the
/// aligned axes: sum_i sqrt(p_s,i p_t,i) with p = l / sum(l) over all of a domain's axes. It is 1 when both domains
/// spread their variance over the aligned axes in the same proportions and falls toward 0 as the spectra differ or as
/// variance sits on axes the map cannot align.
/// </para>
/// <para>
/// <b>For Beginners:</b> Each domain's data is summarized by its main directions of variation. The mapper lines up
/// the strongest direction of the source with the strongest direction of the target, the second with the second, and
/// so on, stretching each so its spread matches, and moves the center of one domain onto the center of the other.
/// </para>
/// </remarks>
[ComponentType(ComponentType.TransferAlgorithm)]
[PipelineStage(PipelineStage.Training)]
public class LinearFeatureMapper<T> : IFeatureMapper<T>
{
    private readonly INumericOperations<T> _numOps;
    protected static IEngine Engine => AiDotNetEngine.Current;
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _projectionMatrix;
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _reverseProjectionMatrix;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _sourceMean = Vector<T>.Empty();
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _targetMean = Vector<T>.Empty();
    private T _confidence;

    /// <summary>Variances below this fraction of a domain's largest are treated as zero (no axis to align).</summary>
    private const double RelativeVarianceTolerance = 1e-12;

    /// <summary>
    /// Indicates whether the mapper has been trained.
    /// </summary>
    public bool IsTrained { get; private set; }

    /// <summary>
    /// Initializes a new instance of the LinearFeatureMapper class.
    /// </summary>
    public LinearFeatureMapper()
    {
        _numOps = MathHelper.GetNumericOperations<T>();
        IsTrained = false;
        _confidence = _numOps.Zero;
    }

    /// <summary>
    /// Learns the map from the principal axes of the centered source and target data.
    /// </summary>
    /// <param name="sourceData">Training data from the source domain (rows are samples).</param>
    /// <param name="targetData">Training data from the target domain (rows are samples).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This finds the main directions of variation in each domain and how far the data spreads
    /// along each, then builds the map that lines them up (see the class remarks).
    /// </para>
    /// </remarks>
    public void Train(Matrix<T> sourceData, Matrix<T> targetData)
    {
        if (sourceData is null) throw new ArgumentNullException(nameof(sourceData));
        if (targetData is null) throw new ArgumentNullException(nameof(targetData));
        if (sourceData.Rows < 2 || targetData.Rows < 2)
        {
            throw new ArgumentException("Each domain needs at least two samples to estimate its covariance.");
        }

        if (sourceData.Columns < 1 || targetData.Columns < 1)
        {
            throw new ArgumentException("Each domain needs at least one feature.");
        }

        int sourceDim = sourceData.Columns;
        int targetDim = targetData.Columns;

        var (sourceMean, sourceVariances, sourceAxes) = PrincipalAxes(sourceData);
        var (targetMean, targetVariances, targetAxes) = PrincipalAxes(targetData);

        var (rank, scales, confidence) = AlignSpectra(sourceVariances, targetVariances, Math.Min(sourceDim, targetDim));

        var engine = Engine;
        if (rank == 0)
        {
            // Neither domain varies along any shared axis: every point maps to the other domain's mean.
            _projectionMatrix = new Matrix<T>(sourceDim, targetDim);
            _reverseProjectionMatrix = new Matrix<T>(targetDim, sourceDim);
        }
        else
        {
            var vs = Tensor<T>.FromMatrix(sourceAxes.GetSubMatrix(0, 0, sourceDim, rank));
            var vt = Tensor<T>.FromMatrix(targetAxes.GetSubMatrix(0, 0, targetDim, rank));
            var scaleRow = scales.AsTensor();
            var inverseScaleRow = engine.TensorDivide(engine.TensorOnesLike(scaleRow), scaleRow);

            _projectionMatrix = engine.TensorMatMul(
                AnomalyTensorOps.MultiplyRow(vs, scaleRow), engine.TensorTranspose(vt)).ToMatrix();
            _reverseProjectionMatrix = engine.TensorMatMul(
                AnomalyTensorOps.MultiplyRow(vt, inverseScaleRow), engine.TensorTranspose(vs)).ToMatrix();
        }

        _sourceMean = sourceMean;
        _targetMean = targetMean;
        _confidence = _numOps.FromDouble(confidence);
        IsTrained = true;
    }

    /// <summary>
    /// Maps features from the source domain to the target domain.
    /// </summary>
    /// <param name="sourceFeatures">Source-domain samples (rows), with the source dimension seen in training.</param>
    /// <param name="targetDimension">The target dimension; must equal the one seen in training.</param>
    /// <returns>The samples in the target domain.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the mapper hasn't been trained.</exception>
    /// <exception cref="ArgumentException">Thrown when a dimension differs from the trained one.</exception>
    public Matrix<T> MapToTarget(Matrix<T> sourceFeatures, int targetDimension)
    {
        if (!IsTrained || _projectionMatrix is null)
        {
            throw new InvalidOperationException("Feature mapper must be trained before use.");
        }

        return Apply(sourceFeatures, _sourceMean, _projectionMatrix, _targetMean, targetDimension, nameof(targetDimension));
    }

    /// <summary>
    /// Maps features from the target domain back to the source domain (the pseudo-inverse of
    /// <see cref="MapToTarget"/>).
    /// </summary>
    /// <param name="targetFeatures">Target-domain samples (rows), with the target dimension seen in training.</param>
    /// <param name="sourceDimension">The source dimension; must equal the one seen in training.</param>
    /// <returns>The samples in the source domain.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the mapper hasn't been trained.</exception>
    /// <exception cref="ArgumentException">Thrown when a dimension differs from the trained one.</exception>
    public Matrix<T> MapToSource(Matrix<T> targetFeatures, int sourceDimension)
    {
        if (!IsTrained || _reverseProjectionMatrix is null)
        {
            throw new InvalidOperationException("Feature mapper must be trained before use.");
        }

        return Apply(targetFeatures, _targetMean, _reverseProjectionMatrix, _sourceMean, sourceDimension, nameof(sourceDimension));
    }

    /// <summary>
    /// Gets the confidence score for the mapping quality.
    /// </summary>
    /// <returns>
    /// The Bhattacharyya coefficient of the two domains' normalized variance spectra over the aligned axes, between 0
    /// and 1 (see the class remarks).
    /// </returns>
    public T GetMappingConfidence()
    {
        return _confidence;
    }

    /// <summary>
    /// (features - fromMean) map + toMean, after checking the dimensions.
    /// </summary>
    private static Matrix<T> Apply(Matrix<T> features, Vector<T> fromMean, Matrix<T> map, Vector<T> toMean,
        int outputDimension, string dimensionName)
    {
        if (features is null) throw new ArgumentNullException(nameof(features));
        if (features.Columns != map.Rows)
        {
            throw new ArgumentException(
                $"The features have {features.Columns} columns but the mapper was trained on {map.Rows}.", nameof(features));
        }

        if (outputDimension != map.Columns)
        {
            throw new ArgumentException(
                $"The mapper was trained to produce {map.Columns} dimensions, not {outputDimension}.", dimensionName);
        }

        if (features.Rows == 0)
        {
            return new Matrix<T>(0, map.Columns);
        }

        var engine = Engine;
        var centered = AnomalyTensorOps.SubtractRow(Tensor<T>.FromMatrix(features), fromMean.AsTensor());
        var mapped = engine.TensorMatMul(centered, Tensor<T>.FromMatrix(map));
        return engine.TensorAdd(mapped, AnomalyTensorOps.BroadcastRow(toMean.AsTensor(), features.Rows)).ToMatrix();
    }

    /// <summary>
    /// The column means, the covariance eigenvalues (largest first, negatives from rounding set to zero) and the
    /// matching eigenvectors as columns, each signed so its largest-magnitude entry is positive.
    /// </summary>
    private (Vector<T> Mean, Vector<T> Variances, Matrix<T> Axes) PrincipalAxes(Matrix<T> data)
    {
        var engine = Engine;
        var values = Tensor<T>.FromMatrix(data);
        var mean = engine.ReduceMean(values, new[] { 0 }, false);
        var centered = AnomalyTensorOps.SubtractRow(values, mean);
        var covariance = engine.TensorDivideScalar(
            engine.TensorMatMul(engine.TensorTranspose(centered), centered), _numOps.FromDouble(data.Rows - 1));

        var decomposition = new EigenDecomposition<T>(covariance.ToMatrix());
        var variances = engine.TensorMax(decomposition.EigenValues.AsTensor(), _numOps.Zero).ToVector();
        var axes = FlipAxisSigns(decomposition.EigenVectors);
        return (mean.ToVector(), variances, axes);
    }

    /// <summary>
    /// Signs every column so its largest-magnitude entry is positive (scikit-learn's svd_flip on PCA components).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("one pass over a features-by-features eigenvector matrix, once per training: the per-column argmax "
        + "and sign choice are scalar decisions over a matrix no larger than the feature count squared")]
    private Matrix<T> FlipAxisSigns(Matrix<T> axes)
    {
        int rows = axes.Rows;
        int columns = axes.Columns;
        var result = new Matrix<T>(rows, columns);
        var source = axes.AsSpan();
        var cells = result.AsWritableSpan();
        for (int j = 0; j < columns; j++)
        {
            int best = 0;
            double bestMagnitude = -1.0;
            for (int i = 0; i < rows; i++)
            {
                double magnitude = Math.Abs(_numOps.ToDouble(source[i * columns + j]));
                if (magnitude > bestMagnitude)
                {
                    bestMagnitude = magnitude;
                    best = i;
                }
            }

            bool negate = _numOps.ToDouble(source[best * columns + j]) < 0.0;
            for (int i = 0; i < rows; i++)
            {
                T value = source[i * columns + j];
                cells[i * columns + j] = negate ? _numOps.Negate(value) : value;
            }
        }

        return result;
    }

    /// <summary>
    /// The number of leading axes both domains vary along (at most <paramref name="maxRank"/>), the per-axis scales
    /// sqrt(l_t / l_s) on them, and the Bhattacharyya coefficient of the normalized spectra over those axes.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("a handful of scalar decisions over two eigenvalue lists no longer than the feature count, once "
        + "per training")]
    private (int Rank, Vector<T> Scales, double Confidence) AlignSpectra(Vector<T> sourceVariances, Vector<T> targetVariances, int maxRank)
    {
        var ls = sourceVariances.AsSpan();
        var lt = targetVariances.AsSpan();
        double sourceTotal = 0.0;
        double targetTotal = 0.0;
        for (int i = 0; i < ls.Length; i++) sourceTotal += _numOps.ToDouble(ls[i]);
        for (int i = 0; i < lt.Length; i++) targetTotal += _numOps.ToDouble(lt[i]);
        double sourceLargest = ls.Length > 0 ? _numOps.ToDouble(ls[0]) : 0.0;
        double targetLargest = lt.Length > 0 ? _numOps.ToDouble(lt[0]) : 0.0;

        var scales = new List<T>();
        double confidence = 0.0;
        for (int i = 0; i < maxRank; i++)
        {
            double s = _numOps.ToDouble(ls[i]);
            double t = _numOps.ToDouble(lt[i]);
            if (s <= RelativeVarianceTolerance * sourceLargest || t <= RelativeVarianceTolerance * targetLargest
                || s <= 0.0 || t <= 0.0)
            {
                break;
            }

            // sqrt(t) / sqrt(s), not sqrt(t / s): the quotient t / s can leave the double range (2e200 / 2e-200)
            // while the scale itself (1e200) is representable.
            scales.Add(_numOps.FromDouble(Math.Sqrt(t) / Math.Sqrt(s)));
            confidence += Math.Sqrt(s / sourceTotal * (t / targetTotal));
        }

        return (scales.Count, new Vector<T>(scales), confidence);
    }
}

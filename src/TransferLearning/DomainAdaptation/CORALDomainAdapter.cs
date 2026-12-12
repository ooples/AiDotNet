using AiDotNet.AnomalyDetection;
using AiDotNet.DecompositionMethods.MatrixDecomposition;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.TransferLearning.DomainAdaptation;

/// <summary>
/// Implements domain adaptation using CORrelation ALignment (CORAL).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> CORAL (CORrelation ALignment) aligns the second-order statistics
/// (covariances) of source and target domains. Think of it as making sure the "spread" and
/// "correlation patterns" of features are similar in both domains.
/// </para>
/// <para>
/// Imagine you have two datasets: one where features vary a lot, and another where they
/// vary less. CORAL adjusts the data so both have similar variability patterns, making
/// transfer learning more effective.
/// </para>
/// </remarks>
[ComponentType(ComponentType.DomainAdapter)]
[PipelineStage(PipelineStage.Training)]
public class CORALDomainAdapter<T> : IDomainAdapter<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly double _regularization;
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _transformationMatrix;

    /// <summary>
    /// Gets the name of the adaptation method.
    /// </summary>
    public string AdaptationMethod => "CORAL (CORrelation ALignment)";

    /// <inheritdoc/>
    /// <remarks>CORAL re-colors the data with a linear map in the original feature space.</remarks>
    public bool PreservesFeatureSpace => true;

    /// <summary>
    /// Gets whether this adapter requires training.
    /// </summary>
    public bool RequiresTraining => true;

    /// <summary>
    /// Initializes a new instance of the CORALDomainAdapter class.
    /// </summary>
    /// <param name="regularization">
    /// The weight lambda of the identity added to both covariance matrices before whitening and re-coloring. Sun, Feng
    /// and Saenko (2016), Algorithm 1, use cov(D) + eye, that is lambda = 1, which assumes standardized features; it
    /// also keeps C_S^{-1/2} well conditioned when there are fewer samples than features.
    /// </param>
    public CORALDomainAdapter(double regularization = 1.0)
    {
        if (regularization < 0 || double.IsNaN(regularization) || double.IsInfinity(regularization))
            throw new ArgumentOutOfRangeException(nameof(regularization), "Regularization must be a finite non-negative value.");
        _numOps = MathHelper.GetNumericOperations<T>();
        _regularization = regularization;
    }

    /// <summary>
    /// Trains the CORAL adapter by computing the transformation matrix.
    /// </summary>
    /// <param name="sourceData">Training data from the source domain.</param>
    /// <param name="targetData">Training data from the target domain.</param>
    public void Train(Matrix<T> sourceData, Matrix<T> targetData)
    {
        // Compute covariance matrices
        var sourceCov = ComputeCovariance(sourceData);
        var targetCov = ComputeCovariance(targetData);

        // Compute the CORAL transformation: C_s^{-1/2} * C_t^{1/2}
        _transformationMatrix = ComputeCORALTransformation(sourceCov, targetCov);
    }

    /// <summary>
    /// Adapts source data to match target distribution using CORAL.
    /// </summary>
    /// <param name="sourceData">Data from the source domain.</param>
    /// <param name="targetData">Data from the target domain.</param>
    /// <returns>Adapted source data.</returns>
    public Matrix<T> AdaptSource(Matrix<T> sourceData, Matrix<T> targetData)
    {
        if (_transformationMatrix == null)
        {
            Train(sourceData, targetData);
        }

        // Center the source data
        var sourceMean = ComputeMean(sourceData);
        var centeredSource = CenterData(sourceData, sourceMean);

        // Apply CORAL transformation
        var adapted = centeredSource.Multiply((_transformationMatrix ?? throw new InvalidOperationException("_transformationMatrix is null where it is required.")));

        // Add back the target mean
        var targetMean = ComputeMean(targetData);
        return DecenterData(adapted, targetMean);
    }

    /// <summary>
    /// Adapts target data to match source distribution.
    /// </summary>
    /// <param name="targetData">Data from the target domain.</param>
    /// <param name="sourceData">Data from the source domain.</param>
    /// <returns>Adapted target data.</returns>
    public Matrix<T> AdaptTarget(Matrix<T> targetData, Matrix<T> sourceData)
    {
        // Compute inverse transformation
        var targetCov = ComputeCovariance(targetData);
        var sourceCov = ComputeCovariance(sourceData);
        var inverseTransform = ComputeCORALTransformation(targetCov, sourceCov);

        // Center the target data
        var targetMean = ComputeMean(targetData);
        var centeredTarget = CenterData(targetData, targetMean);

        // Apply inverse transformation
        var adapted = centeredTarget.Multiply(inverseTransform);

        // Add back the source mean
        var sourceMean = ComputeMean(sourceData);
        return DecenterData(adapted, sourceMean);
    }

    /// <summary>
    /// Computes the domain discrepancy using Frobenius norm of covariance difference.
    /// </summary>
    /// <param name="sourceData">Data from the source domain.</param>
    /// <param name="targetData">Data from the target domain.</param>
    /// <returns>The discrepancy measure.</returns>
    public T ComputeDomainDiscrepancy(Matrix<T> sourceData, Matrix<T> targetData)
    {
        var sourceCov = ComputeCovariance(sourceData);
        var targetCov = ComputeCovariance(targetData);

        // Compute Frobenius norm of the difference
        return ComputeFrobeniusNorm(MatrixSubtract(sourceCov, targetCov));
    }

    /// <summary>
    /// Computes the mean of each feature column.
    /// </summary>
    private Vector<T> ComputeMean(Matrix<T> data)
    {
        var means = new Vector<T>(data.Columns);
        for (int j = 0; j < data.Columns; j++)
        {
            T sum = _numOps.Zero;
            for (int i = 0; i < data.Rows; i++)
            {
                sum = _numOps.Add(sum, data[i, j]);
            }
            means[j] = _numOps.Divide(sum, _numOps.FromDouble(data.Rows));
        }
        return means;
    }

    /// <summary>
    /// Centers the data by subtracting the mean.
    /// </summary>
    private Matrix<T> CenterData(Matrix<T> data, Vector<T> mean)
    {
        var centered = new Matrix<T>(data.Rows, data.Columns);
        for (int i = 0; i < data.Rows; i++)
        {
            for (int j = 0; j < data.Columns; j++)
            {
                centered[i, j] = _numOps.Subtract(data[i, j], mean[j]);
            }
        }
        return centered;
    }

    /// <summary>
    /// Decenters the data by adding the mean.
    /// </summary>
    private Matrix<T> DecenterData(Matrix<T> data, Vector<T> mean)
    {
        var decentered = new Matrix<T>(data.Rows, data.Columns);
        for (int i = 0; i < data.Rows; i++)
        {
            for (int j = 0; j < data.Columns; j++)
            {
                decentered[i, j] = _numOps.Add(data[i, j], mean[j]);
            }
        }
        return decentered;
    }

    /// <summary>
    /// Computes the regularized covariance cov(D) + lambda I of the data, where cov is the unbiased sample covariance
    /// (normalized by n - 1) and lambda is the regularization weight (1 in Sun, Feng and Saenko 2016, Algorithm 1).
    /// </summary>
    private Matrix<T> ComputeCovariance(Matrix<T> data)
    {
        var engine = AiDotNetEngine.Current;
        var values = Tensor<T>.FromMatrix(data);
        int n = data.Rows;
        int d = data.Columns;
        var centered = AnomalyTensorOps.SubtractRow(values, engine.ReduceMean(values, new[] { 0 }, false));
        var covariance = engine.TensorDivideScalar(
            engine.TensorMatMul(engine.TensorTranspose(centered), centered), _numOps.FromDouble(Math.Max(1, n - 1)));
        var ridge = engine.TensorMultiplyScalar(engine.TensorEye<T>(d), _numOps.FromDouble(_regularization));
        return engine.TensorAdd(covariance, ridge).ToMatrix();
    }

    /// <summary>
    /// Computes the CORAL transformation C_S^{-1/2} C_T^{1/2}: whitening by the source covariance followed by
    /// re-coloring with the target covariance (Sun, Feng and Saenko 2016, Algorithm 1).
    /// </summary>
    private Matrix<T> ComputeCORALTransformation(Matrix<T> sourceCov, Matrix<T> targetCov)
    {
        var sourceInvSqrt = ComputeSymmetricMatrixPower(sourceCov, -0.5);
        var targetSqrt = ComputeSymmetricMatrixPower(targetCov, 0.5);
        return sourceInvSqrt.Multiply(targetSqrt);
    }

    /// <summary>
    /// Computes A^p for a symmetric positive semi-definite matrix through its eigendecomposition A = V diag(l) V^T,
    /// so A^p = V diag(l^p) V^T. Eigenvalues are floored at 1e-10 so the inverse square root stays finite.
    /// </summary>
    private Matrix<T> ComputeSymmetricMatrixPower(Matrix<T> matrix, double power)
    {
        var engine = AiDotNetEngine.Current;
        var decomposition = new EigenDecomposition<T>(matrix);
        var vectors = Tensor<T>.FromMatrix(decomposition.EigenVectors);
        var values = engine.TensorPower(
            engine.TensorMax(decomposition.EigenValues.AsTensor(), _numOps.FromDouble(1e-10)), _numOps.FromDouble(power));
        var scaled = AnomalyTensorOps.MultiplyRow(vectors, values);
        return engine.TensorMatMul(scaled, engine.TensorTranspose(vectors)).ToMatrix();
    }

    /// <summary>
    /// Subtracts two matrices.
    /// </summary>
    private Matrix<T> MatrixSubtract(Matrix<T> a, Matrix<T> b)
    {
        var result = new Matrix<T>(a.Rows, a.Columns);
        for (int i = 0; i < a.Rows; i++)
        {
            for (int j = 0; j < a.Columns; j++)
            {
                result[i, j] = _numOps.Subtract(a[i, j], b[i, j]);
            }
        }
        return result;
    }

    /// <summary>
    /// Computes the Frobenius norm of a matrix.
    /// </summary>
    private T ComputeFrobeniusNorm(Matrix<T> matrix)
    {
        T sum = _numOps.Zero;
        for (int i = 0; i < matrix.Rows; i++)
        {
            for (int j = 0; j < matrix.Columns; j++)
            {
                T val = matrix[i, j];
                sum = _numOps.Add(sum, _numOps.Multiply(val, val));
            }
        }
        return _numOps.Sqrt(sum);
    }
}

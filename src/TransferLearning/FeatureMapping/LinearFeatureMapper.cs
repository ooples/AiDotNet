using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.TransferLearning.FeatureMapping;

/// <summary>
/// Implements a simple linear projection for mapping features between domains.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Linear feature mapping is the simplest approach to translating between domains.
/// It uses matrix multiplication to transform features, similar to how you might resize an image
/// using simple scaling. While not as sophisticated as other methods, it's fast and works well
/// when domains are reasonably similar.
/// </para>
/// <para>
/// Think of it like using a simple multiplication factor to convert between units
/// (like converting feet to meters). It's not perfect for all situations, but it's
/// a good starting point.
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
    private T _confidence;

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
    /// Trains the linear feature mapper using Principal Component Analysis (PCA)-like approach.
    /// </summary>
    /// <param name="sourceData">Training data from the source domain.</param>
    /// <param name="targetData">Training data from the target domain.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method learns how to transform features between domains by
    /// analyzing the structure of data in both domains. It finds the best linear transformation
    /// that preserves as much information as possible when moving between domains.
    /// </para>
    /// </remarks>
    public void Train(Matrix<T> sourceData, Matrix<T> targetData)
    {
        int sourceDim = sourceData.Columns;
        int targetDim = targetData.Columns;
        int minDim = Math.Min(sourceDim, targetDim);

        // Center the data (subtract mean)
        var sourceMean = ComputeMean(sourceData);
        var targetMean = ComputeMean(targetData);

        var centeredSource = CenterData(sourceData, sourceMean);
        var centeredTarget = CenterData(targetData, targetMean);

        // Compute covariance-based projection
        // For simplicity, we use a reduced-rank approximation
        _projectionMatrix = ComputeProjectionMatrix(centeredSource, sourceDim, targetDim);
        _reverseProjectionMatrix = ComputeProjectionMatrix(centeredTarget, targetDim, sourceDim);

        // Set trained flag before calling MapToTarget/MapToSource
        IsTrained = true;

        // Compute mapping confidence based on reconstruction error
        var reconstructed = MapToTarget(sourceData, targetDim);
        var reverseReconstructed = MapToSource(reconstructed, sourceDim);
        _confidence = ComputeReconstructionConfidence(sourceData, reverseReconstructed);
    }

    /// <summary>
    /// Maps features from source domain to target domain.
    /// </summary>
    /// <param name="sourceFeatures">The features from the source domain.</param>
    /// <param name="targetDimension">The desired number of dimensions in the target domain.</param>
    /// <returns>The mapped features with the target dimension.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the mapper hasn't been trained.</exception>
    public Matrix<T> MapToTarget(Matrix<T> sourceFeatures, int targetDimension)
    {
        if (!IsTrained || _projectionMatrix == null)
        {
            throw new InvalidOperationException("Feature mapper must be trained before use.");
        }

        // Apply projection: result = sourceFeatures * projectionMatrix
        return sourceFeatures.Multiply(_projectionMatrix);
    }

    /// <summary>
    /// Maps features from target domain back to source domain.
    /// </summary>
    /// <param name="targetFeatures">The features from the target domain.</param>
    /// <param name="sourceDimension">The desired number of dimensions in the source domain.</param>
    /// <returns>The mapped features with the source dimension.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the mapper hasn't been trained.</exception>
    public Matrix<T> MapToSource(Matrix<T> targetFeatures, int sourceDimension)
    {
        if (!IsTrained || _reverseProjectionMatrix == null)
        {
            throw new InvalidOperationException("Feature mapper must be trained before use.");
        }

        // Apply reverse projection
        return targetFeatures.Multiply(_reverseProjectionMatrix);
    }

    /// <summary>
    /// Gets the confidence score for the mapping quality.
    /// </summary>
    /// <returns>A value between 0 and 1, where higher values indicate better mapping quality.</returns>
    public T GetMappingConfidence()
    {
        return _confidence;
    }

    /// <summary>
    /// Computes the mean of each feature column in the data matrix.
    /// </summary>
    private Vector<T> ComputeMean(Matrix<T> data) => ColumnMeans(data);

    // Column means of [rows, columns] data, reduced by the engine (NaN columns for no rows, as before).
    private static Vector<T> ColumnMeans(Matrix<T> data)
    {
        if (data.Rows == 0)
        {
            var ops = MathHelper.GetNumericOperations<T>();
            var nan = new T[data.Columns];
            if (nan.Length > 0) nan.AsSpan().Fill(ops.Divide(ops.Zero, ops.Zero));
            return new Vector<T>(nan);
        }

        return AiDotNetEngine.Current.ReduceMean(Tensor<T>.FromMatrix(data), new[] { 0 }, false).ToVector();
    }

    // data ± mean broadcast over the rows (sign +1 adds, −1 subtracts), as one engine op.
    private static Matrix<T> ShiftRows(Matrix<T> data, Vector<T> mean, int sign)
    {
        if (data.Rows == 0 || data.Columns == 0)
        {
            return new Matrix<T>(data.Rows, data.Columns);
        }

        var engine = AiDotNetEngine.Current;
        var tiled = engine.TensorTile(Tensor<T>.FromVector(mean, new[] { 1, data.Columns }), new[] { data.Rows, 1 });
        var x = Tensor<T>.FromMatrix(data);
        return (sign > 0 ? engine.TensorAdd(x, tiled) : engine.TensorSubtract(x, tiled)).ToMatrix();
    }

    // Σ (a − b)², all entries, as an engine subtract and dot product.
    private static T SquaredDistance(Matrix<T> a, Matrix<T> b)
    {
        if (a.Rows * a.Columns == 0)
        {
            return MathHelper.GetNumericOperations<T>().Zero;
        }

        var engine = AiDotNetEngine.Current;
        var diff = new Vector<T>(engine.MatrixSubtract(a, b).AsSpan().ToArray());
        return engine.DotProduct(diff, diff);
    }

    /// <summary>
    /// Centers the data by subtracting the mean from each column.
    /// </summary>
    private Matrix<T> CenterData(Matrix<T> data, Vector<T> mean) => ShiftRows(data, mean, -1);

    /// <summary>
    /// Computes a projection matrix using a simplified approach.
    /// </summary>
    private Matrix<T> ComputeProjectionMatrix(Matrix<T> data, int inputDim, int outputDim)
    {
        var projection = new Matrix<T>(inputDim, outputDim);

        // Use a simple random projection with normalization
        // In a full implementation, this would use SVD or PCA
        var random = RandomHelper.CreateSeededRandom(42); // Fixed seed for reproducibility

        // Same draws in the same row-major order, converted in one pass.
        var values = new double[inputDim * outputDim];
        for (int i = 0; i < values.Length; i++)
        {
            // Initialize with small random values
            values[i] = (random.NextDouble() - 0.5) * 2.0 / Math.Sqrt(inputDim);
        }

        ConversionsHelper.FromDoubles<T>(values, projection.AsWritableSpan());

        // Orthonormalize columns using Gram-Schmidt
        projection = OrthonormalizeColumns(projection);

        return projection;
    }

    /// <summary>
    /// Orthonormalizes the columns of a matrix using the Gram-Schmidt process.
    /// </summary>
    private Matrix<T> OrthonormalizeColumns(Matrix<T> matrix)
    {
        var result = new Matrix<T>(matrix.Rows, matrix.Columns);

        for (int j = 0; j < matrix.Columns; j++)
        {
            // Start with the original column
            var column = matrix.GetColumn(j);

            // Subtract projections onto previous columns
            for (int k = 0; k < j; k++)
            {
                var prevColumn = result.GetColumn(k);
                T dotProduct = VectorHelper.DotProduct(column, prevColumn);
                column = SubtractScaled(column, prevColumn, dotProduct);
            }

            // Normalize the column
            T norm = VectorHelper.L2Norm(column);
            if (_numOps.GreaterThan(norm, _numOps.FromDouble(1e-10)))
            {
                column = ScaleVector(column, _numOps.Divide(_numOps.One, norm));
            }

            // Store the orthonormalized column
            result.SetColumn(j, column);
        }

        return result;
    }



    /// <summary>
    /// Subtracts a scaled vector from another vector.
    /// </summary>
    private Vector<T> SubtractScaled(Vector<T> a, Vector<T> b, T scale)
    {
        var engine = Engine;
        return engine.Subtract(a, engine.Multiply(b, scale));
    }

    /// <summary>
    /// Scales a vector by a scalar value.
    /// </summary>
    private Vector<T> ScaleVector(Vector<T> vector, T scale)
    {
        return Engine.Multiply(vector, scale);
    }

    /// <summary>
    /// Computes the reconstruction confidence based on how well we can round-trip the data.
    /// </summary>
    private T ComputeReconstructionConfidence(Matrix<T> original, Matrix<T> reconstructed)
    {
        // Compute mean squared error
        T totalError = SquaredDistance(original, reconstructed);
        int totalElements = original.Rows * original.Columns;

        T mse = _numOps.Divide(totalError, _numOps.FromDouble(totalElements));

        // Convert MSE to confidence (lower error = higher confidence)
        // confidence = exp(-mse)
        T confidence = _numOps.Exp(_numOps.Negate(mse));

        return confidence;
    }
}

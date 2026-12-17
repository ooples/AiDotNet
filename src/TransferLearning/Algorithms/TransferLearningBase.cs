
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.TransferLearning.DomainAdaptation;
using AiDotNet.TransferLearning.FeatureMapping;

namespace AiDotNet.TransferLearning.Algorithms;

/// <summary>
/// Base class for transfer learning algorithms.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <typeparam name="TInput">The input data type (e.g., Matrix&lt;T>, Tensor&lt;T>).</typeparam>
/// <typeparam name="TOutput">The output data type (e.g., Vector&lt;T>, Tensor&lt;T>).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Transfer learning is like using knowledge from one task to help with another.
/// Imagine learning to ride a bicycle helps you learn to ride a motorcycle faster. This base class
/// provides common functionality for all transfer learning methods in AiDotNet.
/// </para>
/// </remarks>
public abstract class TransferLearningBase<T, TInput, TOutput>
{
    protected readonly INumericOperations<T> NumOps;
    protected IFeatureMapper<T>? FeatureMapper;
    protected IDomainAdapter<T>? DomainAdapter;

    /// <summary>
    /// Initializes a new instance of the TransferLearningBase class.
    /// </summary>
    protected TransferLearningBase()
    {
        NumOps = MathHelper.GetNumericOperations<T>();
    }

    /// <summary>
    /// Sets the feature mapper to use for cross-domain transfer.
    /// </summary>
    /// <param name="mapper">The feature mapper instance.</param>
    public void SetFeatureMapper(IFeatureMapper<T> mapper)
    {
        FeatureMapper = mapper;
    }

    /// <summary>
    /// Sets the domain adapter to use for reducing distribution shift.
    /// </summary>
    /// <param name="adapter">The domain adapter instance.</param>
    public void SetDomainAdapter(IDomainAdapter<T> adapter)
    {
        DomainAdapter = adapter;
    }

    /// <summary>
    /// Transfers knowledge from a source model to a target domain (same feature space).
    /// </summary>
    /// <param name="sourceModel">The model trained on the source domain.</param>
    /// <param name="targetData">Training data from the target domain.</param>
    /// <param name="targetLabels">Labels for the target domain data.</param>
    /// <returns>A new model adapted to the target domain.</returns>
    protected abstract IFullModel<T, TInput, TOutput> TransferSameDomain(
        IFullModel<T, TInput, TOutput> sourceModel,
        TInput targetData,
        TOutput targetLabels);

    /// <summary>
    /// Transfers knowledge from a source model to a target domain (different feature space).
    /// </summary>
    /// <param name="sourceModel">The model trained on the source domain.</param>
    /// <param name="targetData">Training data from the target domain.</param>
    /// <param name="targetLabels">Labels for the target domain data.</param>
    /// <returns>A new model adapted to the target domain.</returns>
    protected abstract IFullModel<T, TInput, TOutput> TransferCrossDomain(
        IFullModel<T, TInput, TOutput> sourceModel,
        TInput targetData,
        TOutput targetLabels);

    /// <summary>
    /// Evaluates if cross-domain transfer is necessary based on feature dimensions.
    /// </summary>
    /// <param name="sourceModel">The source model.</param>
    /// <param name="targetData">The target data.</param>
    /// <returns>True if cross-domain transfer is needed; otherwise, false.</returns>
    protected bool RequiresCrossDomainTransfer(IFullModel<T, TInput, TOutput> sourceModel, TInput targetData)
    {
        // Get active features from source model
        int sourceFeatures;
        if (sourceModel is IFeatureAware featureAware)
        {
            sourceFeatures = featureAware.GetActiveFeatureIndices().Count();
        }
        else if (sourceModel is IModelShape shapeModel)
        {
            var shape = shapeModel.GetInputShape();
            sourceFeatures = shape.Length > 0 ? shape[^1] : 0;
        }
        else
        {
            // Cannot determine source features — assume same domain
            return false;
        }

        // Get target features based on input type
        int targetFeatures = InputHelper<T, TInput>.GetInputSize(targetData);

        return sourceFeatures != targetFeatures;
    }

    /// <summary>
    /// The input width the source model was trained on, which is what its <c>Predict</c> reads and what a feature
    /// mapper must produce for it: the source training data's columns when they are at hand, else the model's
    /// declared input shape. A model that declares neither falls back to the highest active feature index + 1 (the
    /// active-feature count is smaller than the width whenever a feature goes unused).
    /// </summary>
    /// <param name="sourceModel">The trained source model.</param>
    /// <param name="sourceDataColumns">The source training data's column count, when the caller has that data.</param>
    protected static int SourceInputWidth(object sourceModel, int? sourceDataColumns = null)
    {
        if (sourceDataColumns is int columns && columns > 0) return columns;
        if (sourceModel is IModelShape shapeModel)
        {
            var shape = shapeModel.GetInputShape();
            if (shape.Length > 0 && shape[shape.Length - 1] > 0) return shape[shape.Length - 1];
        }

        if (sourceModel is IFeatureAware featureAware)
        {
            int width = 0;
            foreach (int index in featureAware.GetActiveFeatureIndices()) width = Math.Max(width, index + 1);
            if (width > 0) return width;
        }

        throw new InvalidOperationException(
            "The source model's input width cannot be determined: it declares no input shape and no active features. "
            + "Use the Transfer overload that takes the source training data.");
    }

    /// <summary>
    /// Computes a confidence score for transfer learning success.
    /// </summary>
    /// <param name="sourceData">Source domain data.</param>
    /// <param name="targetData">Target domain data.</param>
    /// <returns>A confidence score between 0 and 1.</returns>
    protected T ComputeTransferConfidence(TInput sourceData, TInput targetData)
    {
        T confidence = NumOps.One;

        // Factor in feature mapper confidence if available
        if (FeatureMapper != null && FeatureMapper.IsTrained)
        {
            T mapperConfidence = FeatureMapper.GetMappingConfidence();
            confidence = NumOps.Multiply(confidence, mapperConfidence);
        }

        // Factor in domain discrepancy if adapter is available
        if (DomainAdapter != null && sourceData is Matrix<T> sourceMatrix && targetData is Matrix<T> targetMatrix)
        {
            T discrepancy = DomainAdapter.ComputeDomainDiscrepancy(sourceMatrix, targetMatrix);
            // Convert discrepancy to confidence (exp(-discrepancy))
            T domainConfidence = NumOps.Exp(NumOps.Negate(discrepancy));
            confidence = NumOps.Multiply(confidence, domainConfidence);
        }

        return confidence;
    }

    /// <summary>
    /// Selects the most relevant samples from source domain for transfer.
    /// </summary>
    /// <param name="sourceData">Source domain data.</param>
    /// <param name="targetData">Target domain data.</param>
    /// <param name="sampleRatio">Ratio of samples to select (0 to 1).</param>
    /// <returns>Indices of selected source samples.</returns>
    protected int[] SelectRelevantSourceSamples(TInput sourceData, TInput targetData, double sampleRatio = 0.5)
    {
        int batchSize = InputHelper<T, TInput>.GetBatchSize(sourceData);
        int numSamples = (int)(batchSize * sampleRatio);
        numSamples = Math.Max(1, Math.Min(numSamples, batchSize));

        // Compute distances from each source sample to target distribution
        var relevanceScores = new List<(int index, T score)>();

        // Compute target centroid
        var targetCentroid = ComputeCentroid(targetData);

        for (int i = 0; i < batchSize; i++)
        {
            // Get row as vector using InputHelper
            var sourceRow = GetRowAsVector(sourceData, i);

            // Distance to target centroid (negative so closer = higher score)
            T distance = ComputeEuclideanDistance(sourceRow, targetCentroid);
            T score = NumOps.Negate(distance);
            relevanceScores.Add((i, score));
        }

        // Sort by relevance and take top samples
        relevanceScores.Sort((a, b) => Convert.ToDouble(b.score).CompareTo(Convert.ToDouble(a.score)));

        return relevanceScores.Take(numSamples).Select(x => x.index).ToArray();
    }

    /// <summary>
    /// Gets a single row from TInput as a Vector.
    /// </summary>
    private Vector<T> GetRowAsVector(TInput data, int rowIndex)
    {
        if (data is Matrix<T> matrix)
        {
            return matrix.GetRow(rowIndex);
        }
        else if (data is Tensor<T> tensor)
        {
            // The row is the slice at rowIndex along the first dimension.
            return new Vector<T>(tensor.GetSlice(rowIndex).ToArray());
        }

        throw new ArgumentException($"Unsupported input type: {typeof(TInput).Name}");
    }

    /// <summary>
    /// Computes the centroid (mean) of a data matrix.
    /// </summary>
    protected Vector<T> ComputeCentroid(TInput data)
    {
        // Column means of the [batch, features] data, reduced by the engine.
        Matrix<T> matrix = data switch
        {
            Matrix<T> m => m,
            Tensor<T> t when t.Rank == 2 => t.ToMatrix(),
            _ => throw new ArgumentException($"Unsupported input type for a centroid: {typeof(TInput).Name}. Expected a Matrix<T> or a rank-2 Tensor<T>.")
        };

        if (matrix.Rows == 0)
        {
            // An empty batch has no mean; the old fold divided zero by zero.
            var nan = new T[matrix.Columns];
            if (nan.Length > 0) nan.AsSpan().Fill(NumOps.Divide(NumOps.Zero, NumOps.Zero));
            return new Vector<T>(nan);
        }

        return AiDotNetEngine.Current.ReduceMean(Tensor<T>.FromMatrix(matrix), new[] { 0 }, false).ToVector();
    }

    /// <summary>
    /// Computes the Euclidean distance between two vectors.
    /// </summary>
    protected T ComputeEuclideanDistance(Vector<T> a, Vector<T> b)
    {
        return VectorHelper.EuclideanDistance(a, b);
    }
}

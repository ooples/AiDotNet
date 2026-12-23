using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.FederatedLearning.Infrastructure;
using AiDotNet.Tensors;

namespace AiDotNet.FederatedLearning.Graph;

/// <summary>
/// Adds differential-privacy noise to what a client shares about its part of a graph: node embeddings, node degrees and
/// single edges.
/// </summary>
/// <remarks>
/// <list type="bullet">
/// <item><description><b>Embeddings:</b> each node's vector is clipped to L2 norm S and gets Gaussian noise for sensitivity
/// 2S. Each released vector is (epsilon, delta)-private whatever the node's neighborhood was.</description></item>
/// <item><description><b>Degrees:</b> Laplace noise for one edge, which changes the degree of both its ends.</description></item>
/// <item><description><b>Edges:</b> randomized response, which flips each answer with probability 1/(1 + e^epsilon).</description></item>
/// </list>
/// <para>
/// Epsilon is spent by every call, and the calls add up. An edge or node that influences several released vectors is
/// protected with the sum of their epsilons: an edge whose two ends are both released costs 2 epsilon. This class keeps no
/// total.
/// </para>
/// <para>
/// <b>For Beginners:</b> Embeddings and degrees reveal who is connected to whom. The noise hides a single connection. The
/// more you release, the weaker the protection.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ComponentType(ComponentType.FederatedAggregator)]
[PipelineStage(PipelineStage.Training)]
public class GraphNeighborhoodPrivacy<T> : FederatedLearningComponentBase<T>
{
    private readonly double _epsilon;
    private readonly double _delta;
    private readonly double _sensitivity;

    /// <summary>
    /// Initializes a new instance of <see cref="GraphNeighborhoodPrivacy{T}"/>.
    /// </summary>
    /// <param name="epsilon">Privacy budget epsilon. Default 2.0.</param>
    /// <param name="delta">Privacy failure probability. Default 1e-5.</param>
    /// <param name="sensitivity">The L2 norm S each node embedding is clipped to, and the change one edge makes to one degree. Default 1.0.</param>
    public GraphNeighborhoodPrivacy(double epsilon = 2.0, double delta = 1e-5, double sensitivity = 1.0)
    {
        Privacy.DifferentialPrivacyMath.ValidateEpsilon(epsilon, nameof(epsilon));
        Privacy.DifferentialPrivacyMath.ValidateDelta(delta, nameof(delta));
        if (!Privacy.DifferentialPrivacyMath.IsPositiveFinite(sensitivity)) throw new ArgumentOutOfRangeException(nameof(sensitivity), "Sensitivity must be positive and finite.");

        _epsilon = epsilon;
        _delta = delta;
        _sensitivity = sensitivity;
    }

    /// <summary>
    /// Adds calibrated Gaussian noise to node embeddings to protect neighborhood structure.
    /// </summary>
    /// <param name="embeddings">Node embeddings to privatize (flattened [numNodes * embDim]).</param>
    /// <param name="embeddingDim">Dimensionality of each embedding vector.</param>
    /// <returns>Privatized embeddings with Gaussian noise added.</returns>
    public Tensor<T> PrivatizeEmbeddings(Tensor<T> embeddings, int embeddingDim)
    {
        if (embeddings is null) throw new ArgumentNullException(nameof(embeddings));
        if (embeddingDim <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDim), "Embedding dimension must be positive.");

        int totalElements = embeddings.Shape[0];

        if (totalElements % embeddingDim != 0)
        {
            throw new ArgumentException(
                $"Embedding tensor length ({totalElements}) is not divisible by embeddingDim ({embeddingDim}). " +
                "Expected a flattened [numNodes * embDim] tensor.",
                nameof(embeddings));
        }

        // Each node's vector is bounded before the noise, so the noise covers any neighborhood it could have had.
        var values = embeddings.ToArray().AsSpan(0, totalElements);
        var noisy = new T[totalElements];
        for (int start = 0; start < totalElements; start += embeddingDim)
        {
            ClipAndNoise(new Vector<T>(values.Slice(start, embeddingDim).ToArray()), _sensitivity)
                .AsSpan().CopyTo(noisy.AsSpan(start, embeddingDim));
        }

        return new Tensor<T>(noisy, new[] { totalElements });
    }

    private Vector<T> ClipAndNoise(Vector<T> values, double clipNorm) =>
        Privacy.GaussianMechanism<T>.AddNoise(
            Privacy.GaussianMechanism<T>.Clip(values, clipNorm),
            Privacy.GaussianMechanism<T>.ReplacementSensitivity(clipNorm),
            _epsilon,
            _delta,
            AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom());

    /// <summary>
    /// Perturbs node degree information with Laplace noise.
    /// </summary>
    /// <param name="degrees">Array of node degrees.</param>
    /// <returns>Perturbed degrees.</returns>
    public double[] PerturbDegrees(int[] degrees)
    {
        if (degrees is null) throw new ArgumentNullException(nameof(degrees));

        // One edge changes the degree of both its ends, so the released list moves by twice the sensitivity.
        double scale = 2.0 * _sensitivity / _epsilon;
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        var perturbed = new double[degrees.Length];

        for (int i = 0; i < degrees.Length; i++)
        {
            double noise = SampleLaplace(rng, 0, scale);
            perturbed[i] = Math.Max(0, degrees[i] + noise);
        }

        return perturbed;
    }

    /// <summary>
    /// Applies randomized response to edge existence queries.
    /// </summary>
    /// <param name="edgeExists">True if the edge actually exists.</param>
    /// <returns>Reported value (may be flipped for privacy).</returns>
    public bool RandomizedResponseEdge(bool edgeExists)
    {
        double flipProbability = 1.0 / (Math.Exp(_epsilon) + 1.0);
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();

        if (rng.NextDouble() < flipProbability)
        {
            return !edgeExists; // Flip with calibrated probability
        }

        return edgeExists;
    }

    /// <summary>
    /// Clips and adds noise to an aggregated neighborhood feature vector.
    /// </summary>
    /// <param name="aggregatedFeatures">Mean-aggregated neighbor features.</param>
    /// <param name="clipNorm">Maximum L2 norm before noise addition.</param>
    /// <returns>Clipped and noised feature vector.</returns>
    public Tensor<T> ClipAndNoiseNeighborhood(Tensor<T> aggregatedFeatures, double clipNorm)
    {
        if (aggregatedFeatures is null) throw new ArgumentNullException(nameof(aggregatedFeatures));

        int dim = aggregatedFeatures.Shape[0];
        if (dim == 0)
        {
            return new Tensor<T>(new[] { 0 });
        }

        if (!Privacy.DifferentialPrivacyMath.IsPositiveFinite(clipNorm))
        {
            throw new ArgumentOutOfRangeException(nameof(clipNorm), "Clip norm must be positive and finite.");
        }

        return ClipAndNoise(new Vector<T>(aggregatedFeatures.ToArray().AsSpan(0, dim).ToArray()), clipNorm).AsTensor();
    }

    private static double SampleLaplace(Random rng, double mean, double scale)
    {
        double u = rng.NextDouble() - 0.5;
        return mean - scale * Math.Sign(u) * Math.Log(1 - 2 * Math.Abs(u));
    }
}

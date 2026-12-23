using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.FederatedLearning.Adapters;

/// <summary>
/// Implements DP-FedLoRA — Differentially Private Federated LoRA aggregation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Each client's LoRA adapter update is clipped to a fixed L2 norm, the
/// clipped updates are averaged, and Gaussian noise calibrated to that clip norm is added, which limits
/// what the aggregate reveals about any single client. <see cref="ComputePrivacySpent"/> says by how much.</para>
///
/// <para>Gaussian mechanism (DP-FedAvg, McMahan et al. 2018):</para>
/// <code>
/// clipped_k = adapter_k * min(1, C / ||adapter_k||)
/// aggregated = weighted_avg(clipped_k) + N(0, (sigma * C / n)² * I)
/// </code>
/// <para>The noise scale is data independent. Deriving per-layer noise from the clients' own adapter
/// norms would make the noise depend on private data and under-noise the release.</para>
///
/// <para>Reference: DP-FedLoRA: Differentially Private Federated LoRA Fine-Tuning (2024).</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ComponentType(ComponentType.FederatedAggregator)]
[PipelineStage(PipelineStage.Training)]
public class DPFedLoRA<T> : Infrastructure.FederatedLearningComponentBase<T>, IFederatedAdapterStrategy<T>
{
    private readonly int _rank;
    private readonly double _alpha;
    private readonly double _noiseMultiplier;
    private readonly double _clipNorm;
    private readonly int _modelDim;
    private readonly int _numAdaptedLayers;
    private readonly int _layerInputDim;
    private readonly int _layerOutputDim;
    private readonly int _seed;
    private int _roundCounter;
    private readonly Privacy.Accounting.RdpPrivacyAccountant _accountant = new();
    private double _cumulativeRdpEpsilon;

    /// <summary>The Rényi order <see cref="CumulativeRdpEpsilon"/> is reported at.</summary>
    private const double ReportedRdpOrder = 10.0;

    /// <inheritdoc/>
    public int AdapterParameterCount { get; }

    /// <inheritdoc/>
    public double CompressionRatio { get; }

    /// <summary>
    /// Creates a new DP-FedLoRA strategy.
    /// </summary>
    /// <param name="modelDim">Total model parameter count.</param>
    /// <param name="rank">LoRA rank. Default: 8.</param>
    /// <param name="alpha">LoRA alpha. Default: 16.</param>
    /// <param name="noiseMultiplier">Noise standard deviation divided by the largest effect of one client. 0 adds no noise and gives no privacy. Default: 1.0.</param>
    /// <param name="clipNorm">L2 norm each client's adapter vector is clipped to. Default: 1.0.</param>
    /// <param name="numAdaptedLayers">Number of adapted layers. Default: 4.</param>
    /// <param name="layerInputDim">Input dimension. Default: 768.</param>
    /// <param name="layerOutputDim">Output dimension. Default: 768.</param>
    /// <param name="seed">Random seed for noise. Default: 42.</param>
    public DPFedLoRA(
        int modelDim,
        int rank = 8,
        double alpha = 16.0,
        double noiseMultiplier = 1.0,
        double clipNorm = 1.0,
        int numAdaptedLayers = 4,
        int layerInputDim = 768,
        int layerOutputDim = 768,
        int seed = 42)
    {
        if (modelDim <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(modelDim), "Model dimension must be positive.");
        }

        if (rank <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(rank), "Rank must be positive.");
        }

        if (!(noiseMultiplier >= 0) || double.IsInfinity(noiseMultiplier))
        {
            throw new ArgumentOutOfRangeException(nameof(noiseMultiplier), "Noise multiplier must be non-negative.");
        }

        if (!Privacy.DifferentialPrivacyMath.IsPositiveFinite(clipNorm))
        {
            throw new ArgumentOutOfRangeException(nameof(clipNorm), "Clip norm must be positive.");
        }

        if (alpha <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(alpha), "Alpha must be positive.");
        }

        if (numAdaptedLayers <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(numAdaptedLayers), "Number of adapted layers must be positive.");
        }

        if (layerInputDim <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(layerInputDim), "Layer input dimension must be positive.");
        }

        if (layerOutputDim <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(layerOutputDim), "Layer output dimension must be positive.");
        }

        _rank = rank;
        _alpha = alpha;
        _noiseMultiplier = noiseMultiplier;
        _clipNorm = clipNorm;
        _modelDim = modelDim;
        _numAdaptedLayers = numAdaptedLayers;
        _layerInputDim = layerInputDim;
        _layerOutputDim = layerOutputDim;
        _seed = seed;

        int paramsPerLayer = _layerOutputDim * _rank + _rank * _layerInputDim;
        AdapterParameterCount = _numAdaptedLayers * paramsPerLayer;
        CompressionRatio = _modelDim > 0 ? (double)AdapterParameterCount / _modelDim : 0;
    }

    /// <inheritdoc/>
    public Vector<T> ExtractAdapterParameters(Vector<T> fullModelParameters)
    {
        int totalParams = fullModelParameters.Length;
        int adapterCount = Math.Min(AdapterParameterCount, totalParams);
        int start = totalParams - adapterCount;

        var adapterParams = new Vector<T>(adapterCount);
        fullModelParameters.AsSpan().Slice(start, adapterCount).CopyTo(adapterParams.AsWritableSpan());
        return adapterParams;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The stored LoRA factors are written back unscaled. LoRA (Hu et al. 2021) applies alpha / rank to the
    /// product B*A in the forward pass (see <see cref="LoraScaling"/>); scaling both stored factors here
    /// would apply it squared and compound it every round.
    /// </remarks>
    public Vector<T> MergeAdapterParameters(Vector<T> fullModelParameters, Vector<T> aggregatedAdapters)
    {
        Guard.NotNull(fullModelParameters);
        Guard.NotNull(aggregatedAdapters);
        int totalParams = fullModelParameters.Length;
        int adapterCount = aggregatedAdapters.Length;
        if (adapterCount > totalParams)
        {
            throw new ArgumentException(
                $"Adapter length {adapterCount} exceeds model length {totalParams}.");
        }

        int start = totalParams - adapterCount;

        var merged = fullModelParameters.Clone();
        aggregatedAdapters.AsSpan().CopyTo(merged.AsWritableSpan().Slice(start, adapterCount));
        return merged;
    }

    /// <summary>
    /// Gets the LoRA output scaling alpha / rank that the forward pass applies to B*A.
    /// </summary>
    public double LoraScaling => _alpha / _rank;

    /// <inheritdoc/>
    public Vector<T> AggregateAdapters(Dictionary<int, Vector<T>> clientAdapters, Dictionary<int, double>? clientWeights)
    {
        Guard.NotNull(clientAdapters);
        if (clientAdapters.Count == 0)
        {
            throw new ArgumentException("No client adapters provided.", nameof(clientAdapters));
        }

        int adapterLen = clientAdapters.Values.First().Length;
        foreach (var (clientId, adapters) in clientAdapters)
        {
            if (adapters.Length != adapterLen)
            {
                throw new ArgumentException(
                    $"Client {clientId} adapter length {adapters.Length} differs from expected {adapterLen}.");
            }
        }

        // Steps 1-2: clip each client's adapters to clipNorm, then take the weighted average.
        double totalWeight = 0;
        double maxWeight = 0;
        foreach (var clientId in clientAdapters.Keys)
        {
            // A negative or non-finite weight breaks the noise calibration: weights [10, -10] average with
            // coefficients [5, -5] while the noise below would cover a share of 0.5.
            double w = clientWeights?.GetValueOrDefault(clientId, 1.0) ?? 1.0;
            if (double.IsNaN(w) || double.IsInfinity(w) || w < 0)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(clientWeights), $"Client {clientId} weight must be finite and non-negative.");
            }

            totalWeight += w;
            maxWeight = Math.Max(maxWeight, w);
        }

        int n = clientAdapters.Count;
        if (double.IsInfinity(totalWeight))
        {
            throw new ArgumentException("Client weights must have a finite sum.", nameof(clientWeights));
        }

        // The clip scale and the normalized weight are applied as one coefficient, in double for Half: a clip
        // scale below the smallest Half would zero the update and a raw weight above 65504 would overflow it.
        double normalizer = totalWeight > 0 ? totalWeight : n;
        var sum = new Infrastructure.FederatedTensorMath<T>.Accumulator(adapterLen);
        foreach (var (clientId, adapters) in clientAdapters)
        {
            // The norm is taken pre-scaled and kept in double: squaring a Half entry above 256 overflows, and an
            // infinite norm would clip the client's update to zero.
            double norm = Infrastructure.FederatedTensorMath<T>.ScaledNorm(adapters);
            if (double.IsNaN(norm) || double.IsInfinity(norm))
            {
                throw new ArgumentException($"Client {clientId}'s adapter must be finite: a NaN or infinite entry cannot be clipped.", nameof(clientAdapters));
            }

            double clipScale = norm > _clipNorm ? _clipNorm / norm : 1.0;
            double w = clientWeights?.GetValueOrDefault(clientId, 1.0) ?? 1.0;
            sum.Add(adapters.AsTensor(), clipScale * w / normalizer);
        }

        var aggregated = sum.ToTensor().ToVector();

        // The largest share any one client has of the average: max_k |w_k| / W (1 / n for equal weights).
        double largestShare = 1.0 / n;
        if (totalWeight > 0)
        {
            largestShare = maxWeight / totalWeight;
        }

        // Step 3: Gaussian mechanism on the weighted average of n clipped vectors. Every client's whole adapter
        // vector is clipped to clipNorm, so adding or removing client k (add/remove adjacency, the DP-FedAvg
        // convention, with the normalizer W treated as fixed) moves the average by at most
        // (w_k / W) * clipNorm: the L2 sensitivity is clipNorm * max_k w_k / W, which is clipNorm / n only for
        // equal weights. Replacing one client's update with another can move it by twice that, so an epsilon
        // accounted from this noise holds for add/remove adjacency, not for replace-one adjacency.
        // Every coordinate gets N(0, (sigma * sensitivity)^2). The noise scale depends on the
        // weights but not on the updates: a per-layer split of the clip budget taken from the clients' own
        // norms under-noises the release, and so does clipNorm / n when one client carries most of the weight.
        if (_noiseMultiplier > 0 && n > 0)
        {
            // System.Random is used with a deterministic seed for reproducible DP noise.
            // For production deployments requiring cryptographic-strength randomness,
            // replace with System.Security.Cryptography.RandomNumberGenerator.
            var rng = RandomHelper.CreateSeededRandom(_seed + _roundCounter);
            _roundCounter++;
            double noiseStd = _noiseMultiplier * _clipNorm * largestShare;

            var noise = new double[adapterLen];
            for (int i = 0; i < adapterLen; i++)
            {
                // Box-Muller transform for Gaussian noise.
                noise[i] = noiseStd * SeededNoiseTensors.NextStandardNormal(rng);
            }

            var values = aggregated.AsWritableSpan();
            NumOps.Add(values, ConversionsHelper.FromDoubles<T>(noise), values);

            // Track cumulative privacy cost via Renyi DP accounting.
            // The noise is _noiseMultiplier times the sensitivity, whatever the weights are.
            _accountant.AddGaussian(_noiseMultiplier);
            _cumulativeRdpEpsilon += ReportedRdpOrder / (2.0 * _noiseMultiplier * _noiseMultiplier);
        }

        return aggregated;
    }

    /// <summary>
    /// Computes the epsilon proven at <paramref name="delta"/> for all aggregation rounds so far.
    /// </summary>
    /// <remarks>
    /// <para>Rényi accounting of the Gaussian mechanism over the rounds. It protects one client's participation: adding or
    /// removing that client, with the total weight treated as fixed and public. It doesn't cover client weights that are
    /// themselves private, such as exact sample counts.</para>
    /// <para><b>For Beginners:</b> Smaller epsilon means stronger privacy. Every round makes it larger.</para>
    /// </remarks>
    /// <param name="delta">Target failure probability (typically 1e-5 to 1e-7). Default: 1e-5.</param>
    /// <returns>The cumulative epsilon for the given delta; 0 before the first round.</returns>
    /// <exception cref="InvalidOperationException">The noise multiplier is 0, so nothing is protected.</exception>
    public double ComputePrivacySpent(double delta = 1e-5)
    {
        Privacy.DifferentialPrivacyMath.ValidateDelta(delta, nameof(delta));
        if (_noiseMultiplier <= 0)
        {
            throw new InvalidOperationException(
                "The noise multiplier is 0: the aggregates carry no noise and are not differentially private, so there is no epsilon to report.");
        }

        return _accountant.GetEpsilonAtDelta(delta);
    }

    /// <summary>
    /// The largest number of rounds whose proven epsilon stays within a target budget.
    /// </summary>
    /// <param name="targetEpsilon">Target total epsilon. Default: 8.0.</param>
    /// <param name="delta">Target delta. Default: 1e-5.</param>
    /// <param name="numClientsPerRound">Expected clients per round. It doesn't change the result: the noise follows the
    /// largest client share. Default: 10.</param>
    /// <returns>The number of rounds from a fresh start; 0 when the noise multiplier is 0.</returns>
    public int EstimateMaxRounds(double targetEpsilon = 8.0, double delta = 1e-5, int numClientsPerRound = 10)
    {
        Privacy.DifferentialPrivacyMath.ValidateEpsilon(targetEpsilon, nameof(targetEpsilon));
        Privacy.DifferentialPrivacyMath.ValidateDelta(delta, nameof(delta));
        if (numClientsPerRound < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(numClientsPerRound), "Number of clients must be at least 1.");
        }

        if (_noiseMultiplier <= 0) return 0;

        // For every order the epsilon is linear in the rounds, so each order allows a number of rounds; the best one counts.
        double rounds = 0.0;
        foreach (double order in Privacy.DifferentialPrivacyMath.DefaultRdpOrders)
        {
            double perRound = order / (2.0 * _noiseMultiplier * _noiseMultiplier);
            double available = targetEpsilon - Privacy.DifferentialPrivacyMath.RdpConversionTerm(order, delta);
            rounds = Math.Max(rounds, available / perRound);
        }

        return rounds >= int.MaxValue ? int.MaxValue : (int)rounds;
    }

    /// <summary>Gets the DP noise multiplier.</summary>
    public double NoiseMultiplier => _noiseMultiplier;

    /// <summary>Gets the L2 norm each client's adapter vector is clipped to.</summary>
    public double ClipNorm => _clipNorm;

    /// <summary>Gets the LoRA rank.</summary>
    public int Rank => _rank;

    /// <summary>Gets the cumulative Rényi divergence bound of order 10. It isn't an epsilon; use <see cref="ComputePrivacySpent"/> for that.</summary>
    public double CumulativeRdpEpsilon => _cumulativeRdpEpsilon;

    /// <summary>Gets the number of aggregation rounds completed so far.</summary>
    public int RoundsCompleted => _roundCounter;
}

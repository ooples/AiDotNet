
using AiDotNet.Attributes;
using AiDotNet.Enums;
namespace AiDotNet.FederatedLearning.Privacy;

/// <summary>
/// Shuffle-model differential privacy: every client noises its own update and a trusted shuffler removes the link between
/// updates and clients.
/// </summary>
/// <remarks>
/// <para>
/// Each update is clipped to norm C and noised for sensitivity 2C, the largest distance between two clipped updates:
/// Gaussian noise with the scale of the analytic Gaussian mechanism (Balle and Wang 2018), or Laplace noise with an L1 clip
/// when delta is 0. Each update alone is then differentially private with the local epsilon.
/// </para>
/// <para>
/// Shuffling the updates of n clients proves a smaller epsilon for the server (Feldman, McMillan and Talwar 2021, "Hiding
/// Among the Clones", Theorems 3.1 and 3.8):
/// </para>
/// <code>
/// epsilon = ln(1 + (e^e0 - 1)/(e^e0 + 1) * (8 sqrt(e^e0 ln(4/delta)) / sqrt(n) + 8 e^e0 / n))
/// </code>
/// <para>
/// It needs a local epsilon e0 of at most ln(n / (16 ln(2/delta))). With fewer clients nothing is gained and the local
/// epsilon is reported: at the default local epsilon of 8 that is every group below about 600,000 clients.
/// </para>
/// <para>
/// <b>For Beginners:</b> Everyone adds noise to their answer, and the answers are mixed in a hat before anyone reads them.
/// The mixing helps only when there are very many answers. It needs a shuffler that keeps the order secret; if the server
/// can shuffle or see the order, only the local epsilon counts.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for model parameters.</typeparam>
[ComponentType(ComponentType.FederatedAggregator)]
[PipelineStage(PipelineStage.Training)]
public class ShuffleModelDP<T> : PrivacyMechanismBase<Dictionary<string, T[]>, T>
{
    private readonly double _localEpsilon;
    private readonly double _clipNorm;
    private readonly int _seed;
    private int _roundCounter;
    private double _totalBudgetConsumed;

    /// <summary>
    /// Creates a new Shuffle Model DP mechanism.
    /// </summary>
    /// <param name="localEpsilon">Per-client local DP epsilon. Default: 8.0, which is weak on its own.</param>
    /// <param name="seed">Random seed. Default: 42.</param>
    /// <param name="clipNorm">Fixed sensitivity bound C: each update is clipped to L2 norm C (Gaussian) or
    /// L1 norm C (Laplace) before noise for sensitivity 2C is added. Default: 1.0.</param>
    public ShuffleModelDP(double localEpsilon = 8.0, int seed = 42, double clipNorm = 1.0)
    {
        if (!DifferentialPrivacyMath.IsPositiveFinite(localEpsilon))
        {
            throw new ArgumentOutOfRangeException(nameof(localEpsilon), "Epsilon must be positive and finite.");
        }

        if (double.IsNaN(clipNorm) || double.IsInfinity(clipNorm) || clipNorm <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(clipNorm), "Clip norm must be a positive finite value.");
        }

        _clipNorm = clipNorm;

        _localEpsilon = localEpsilon;
        _seed = seed;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Clips and noises one client's update. The smaller of <paramref name="epsilon"/> and <see cref="LocalEpsilon"/> is
    /// used, and the result is differentially private with that epsilon before any shuffling. A
    /// <paramref name="delta"/> of 0 gives Laplace noise and pure epsilon-differential privacy.
    /// </remarks>
    public override Dictionary<string, T[]> ApplyPrivacy(
        Dictionary<string, T[]> model, double epsilon, double delta)
    {
        Guard.NotNull(model);
        DifferentialPrivacyMath.ValidateEpsilon(epsilon, nameof(epsilon));
        ValidateDelta(delta);

        double effectiveEpsilon = Math.Min(epsilon, _localEpsilon);
        var privatized = Privatize(model, effectiveEpsilon, delta);
        _totalBudgetConsumed += effectiveEpsilon;
        return privatized;
    }

    private static void ValidateDelta(double delta)
    {
        if (!(delta >= 0.0 && delta < 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(delta), "Delta must be in [0, 1).");
        }
    }

    /// <summary>One client's clipped and noised update, without recording the spend.</summary>
    private Dictionary<string, T[]> Privatize(Dictionary<string, T[]> model, double epsilon, double delta)
    {
        var rng = RandomHelper.CreateSeededRandom(_seed + _roundCounter++);
        double sensitivity = GaussianMechanism<T>.ReplacementSensitivity(_clipNorm);
        var flat = Vector<T>.Wrap(model.Values.SelectMany(layer => layer).ToArray());
        var noisy = delta == 0
            ? AddLaplaceNoise(ClipToL1Norm(flat), sensitivity / epsilon, rng)
            : GaussianMechanism<T>.AddNoise(GaussianMechanism<T>.Clip(flat, _clipNorm), sensitivity, epsilon, delta, rng);

        var privatized = new Dictionary<string, T[]>(model.Count);
        int offset = 0;
        foreach (var layer in model)
        {
            privatized[layer.Key] = noisy.AsSpan().Slice(offset, layer.Value.Length).ToArray();
            offset += layer.Value.Length;
        }

        return privatized;
    }

    /// <summary>
    /// Shuffles a collection of client updates, removing the association between client IDs
    /// and their updates. This is the core of the shuffle model — after shuffling, the server
    /// sees a bag of anonymized updates and cannot determine which client sent which update.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Think of this like putting everyone's answers in a hat and
    /// drawing them out in random order. Nobody can tell who wrote which answer. This anonymity
    /// is what lets each person add less noise — the crowd provides privacy protection.</para>
    ///
    /// <para>Uses Fisher-Yates shuffle for uniform random permutation with O(n) time.</para>
    /// </remarks>
    /// <param name="clientUpdates">Dictionary mapping client IDs to their (already locally noised) updates.</param>
    /// <returns>A list of anonymized updates in random order (client IDs removed).</returns>
    public List<Dictionary<string, T[]>> ShuffleAndAnonymize(
        Dictionary<int, Dictionary<string, T[]>> clientUpdates)
    {
        if (clientUpdates == null || clientUpdates.Count == 0)
        {
            throw new ArgumentException("Client updates cannot be null or empty.", nameof(clientUpdates));
        }

        // Collect all updates into a list (stripping client IDs).
        var updates = clientUpdates.Values.ToList();
        int n = updates.Count;

        // Fisher-Yates shuffle for uniform random permutation.
        var rng = RandomHelper.CreateSeededRandom(_seed + _roundCounter);
        for (int i = n - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (updates[i], updates[j]) = (updates[j], updates[i]);
        }

        return updates;
    }

    /// <summary>
    /// Applies local DP noise to each client's update and then shuffles the collection.
    /// This is the complete shuffle-model DP pipeline for a single round.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method does both steps: (1) each client adds noise to
    /// their update for local DP protection, then (2) all the noisy updates are shuffled so
    /// the server can't link them back to clients.</para>
    /// <para>The result is (<see cref="ComputeEffectiveEpsilon"/>, <paramref name="delta"/>)-differentially private when one
    /// client's update is replaced by another. Each client noises with a much smaller local delta, chosen so that the total
    /// stays at <paramref name="delta"/>. The spend grows by that central epsilon once per call.</para>
    /// </remarks>
    /// <param name="clientUpdates">Dictionary mapping client IDs to their raw (un-noised) updates.</param>
    /// <param name="delta">Target delta for the (epsilon, delta)-DP guarantee.</param>
    /// <returns>A shuffled list of anonymized, locally-noised updates.</returns>
    public List<Dictionary<string, T[]>> ApplyLocalDPAndShuffle(
        Dictionary<int, Dictionary<string, T[]>> clientUpdates,
        double delta = 1e-5)
    {
        Guard.NotNull(clientUpdates);
        if (clientUpdates.Count == 0)
        {
            throw new ArgumentException("Client updates cannot be empty.", nameof(clientUpdates));
        }

        ValidateDelta(delta);

        // Step 1: noise each update. Half of delta pays for the shuffling bound, half for the clients' local deltas.
        int n = clientUpdates.Count;
        var (centralEpsilon, localDelta) = DifferentialPrivacyMath.ShuffledRound(_localEpsilon, n, delta);

        var noisedUpdates = new Dictionary<int, Dictionary<string, T[]>>(n);
        foreach (var (clientId, update) in clientUpdates)
        {
            noisedUpdates[clientId] = Privatize(update, _localEpsilon, localDelta);
        }

        _totalBudgetConsumed += centralEpsilon;

        // Step 2: Shuffle and anonymize.
        return ShuffleAndAnonymize(noisedUpdates);
    }

    /// <summary>
    /// Aggregates shuffled, anonymized updates by simple averaging.
    /// </summary>
    /// <remarks>
    /// <para>The server receives a list of anonymized updates (no client IDs) and averages them.
    /// This is the standard aggregation step after the shuffle model DP pipeline.</para>
    /// </remarks>
    /// <param name="shuffledUpdates">List of anonymized updates from <see cref="ShuffleAndAnonymize"/>.</param>
    /// <returns>Averaged model update.</returns>
    public Dictionary<string, T[]> AggregateShuffled(List<Dictionary<string, T[]>> shuffledUpdates)
    {
        if (shuffledUpdates == null || shuffledUpdates.Count == 0)
        {
            throw new ArgumentException("Shuffled updates cannot be null or empty.", nameof(shuffledUpdates));
        }

        var reference = shuffledUpdates[0];
        var result = new Dictionary<string, T[]>(reference.Count);
        int n = shuffledUpdates.Count;

        foreach (var layerName in reference.Keys)
        {
            int layerLen = reference[layerName].Length;
            var members = new List<Vector<T>>(n);
            foreach (var update in shuffledUpdates)
            {
                if (!update.TryGetValue(layerName, out var layerData))
                {
                    throw new ArgumentException(
                        $"A shuffled update is missing layer '{layerName}'.", nameof(shuffledUpdates));
                }

                if (layerData.Length != layerLen)
                {
                    throw new ArgumentException(
                        $"Layer '{layerName}' length mismatch: {layerData.Length} vs expected {layerLen}.",
                        nameof(shuffledUpdates));
                }

                members.Add(Vector<T>.Wrap(layerData));
            }

            // Mean of the shuffled updates (formed in float for Half / BFloat16, whose running sums saturate).
            var aggregated = AiDotNet.FederatedLearning.Infrastructure.FederatedReductions.Mean(members).ToArray();
            result[layerName] = aggregated;
        }

        return result;
    }

    /// <summary>
    /// The epsilon proven for the server's view after shuffling the updates of <paramref name="numClients"/> clients.
    /// </summary>
    /// <remarks>
    /// <para>Uses Feldman, McMillan and Talwar 2021, Theorem 3.1, with half of <paramref name="delta"/>; the other half
    /// covers the clients' local deltas. Outside the theorem's range, and for delta 0, this is the local epsilon.</para>
    /// <para><b>For Beginners:</b> The privacy level you may state for one round of
    /// <see cref="ApplyLocalDPAndShuffle"/>. Rounds add up.</para>
    /// </remarks>
    /// <param name="numClients">Number of clients participating in the round.</param>
    /// <param name="delta">Target delta for the whole round.</param>
    /// <returns>The central epsilon, never above <see cref="LocalEpsilon"/>.</returns>
    public double ComputeEffectiveEpsilon(int numClients, double delta)
    {
        if (numClients < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(numClients), "Must have at least 1 client.");
        }

        ValidateDelta(delta);
        return DifferentialPrivacyMath.ShuffledRound(_localEpsilon, numClients, delta).CentralEpsilon;
    }

    /// <summary>
    /// The smallest number of clients for which <see cref="ComputeEffectiveEpsilon"/> is at most the target.
    /// </summary>
    /// <param name="targetEpsilon">Desired central epsilon after amplification.</param>
    /// <param name="delta">Target delta for the whole round.</param>
    /// <returns>Minimum number of clients required.</returns>
    /// <exception cref="InvalidOperationException">More than <see cref="int.MaxValue"/> clients would be needed.</exception>
    public int ComputeMinClientsNeeded(double targetEpsilon, double delta)
    {
        DifferentialPrivacyMath.ValidateEpsilon(targetEpsilon, nameof(targetEpsilon));
        DifferentialPrivacyMath.ValidateDelta(delta, nameof(delta));
        if (targetEpsilon >= _localEpsilon) return 1;

        if (ComputeEffectiveEpsilon(int.MaxValue, delta) > targetEpsilon)
        {
            throw new InvalidOperationException(
                $"No number of clients up to {int.MaxValue} brings a local epsilon of {_localEpsilon:R} down to {targetEpsilon:R}. " +
                "Use a smaller local epsilon.");
        }

        // The proven epsilon never grows with the number of clients.
        int low = 1, high = int.MaxValue;
        while (high - low > 1)
        {
            int middle = low + (high - low) / 2;
            if (ComputeEffectiveEpsilon(middle, delta) > targetEpsilon) low = middle;
            else high = middle;
        }

        return high;
    }

    /// <inheritdoc/>
    /// <remarks>The sum of the epsilons of all calls; the deltas add up as well.</remarks>
    public override double GetPrivacyBudgetConsumed() => _totalBudgetConsumed;

    /// <inheritdoc/>
    public override string GetMechanismName() => $"ShuffleDP(\u03b5_local={_localEpsilon})";

    /// <summary>Gets the local epsilon value.</summary>
    public double LocalEpsilon => _localEpsilon;

    private static Vector<T> AddLaplaceNoise(Vector<T> values, double scale, Random rng)
    {
        var noise = new double[values.Length];
        for (int i = 0; i < noise.Length; i++)
        {
            // Inverse CDF: -b sign(u) ln(1 - 2|u|), u uniform in (-0.5, 0.5).
            double u = rng.NextDouble() - 0.5;
            noise[i] = u <= -0.5 ? 0.0 : -scale * Math.Sign(u) * Math.Log(1.0 - 2.0 * Math.Abs(u));
        }

        var noisy = values.Clone();
        var target = noisy.AsWritableSpan();
        NumOps.Add(target, ConversionsHelper.FromDoubles<T>(noise), target);
        return noisy;
    }

    private Vector<T> ClipToL1Norm(Vector<T> values)
    {
        double norm = Infrastructure.FederatedReductions.SumAbs(values.AsTensor());
        if (double.IsNaN(norm) || double.IsInfinity(norm))
        {
            throw new ArgumentException("The values must be finite: a NaN or infinite entry cannot be clipped.", nameof(values));
        }

        return norm > _clipNorm ? Infrastructure.FederatedReductions.Scale(values, _clipNorm / norm) : values;
    }

    /// <summary>Gets the norm C each update is clipped to.</summary>
    public double ClipNorm => _clipNorm;
}

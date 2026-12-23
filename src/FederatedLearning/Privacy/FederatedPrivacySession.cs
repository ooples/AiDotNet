using AiDotNet.FederatedLearning.Infrastructure;
using AiDotNet.FederatedLearning.Privacy.Accounting;
using AiDotNet.Models;
using AiDotNet.Models.Options;

namespace AiDotNet.FederatedLearning.Privacy;

/// <summary>
/// Client-level differential privacy of one federated trainer: it clips and noises updates and adds up what was spent. It
/// lives as long as the trainer, so repeated training calls add to the same total.
/// </summary>
/// <remarks>
/// The protected change is replacing everything one client contributes by any other contribution. Two clipped updates are at
/// most 2C apart, so a mean of m updates moves by at most 2C/m.
/// </remarks>
internal sealed class FederatedPrivacySession<T>
{
    private readonly IPrivacyMechanism<Vector<T>> _mechanism;
    private readonly IPrivacyAccountant _accountant;
    private readonly DifferentialPrivacyMode _mode;
    private readonly double _epsilon;
    private readonly double _delta;
    private readonly double _clipNorm;
    private readonly double? _maxEpsilon;

    internal FederatedPrivacySession(
        FederatedLearningOptions options,
        IPrivacyMechanism<Vector<T>>? mechanism,
        IPrivacyAccountant? accountant,
        int? randomSeed)
    {
        _mode = options.DifferentialPrivacyMode;
        _epsilon = options.PrivacyEpsilon;
        _delta = options.PrivacyDelta;
        _clipNorm = options.DifferentialPrivacyClipNorm;
        _maxEpsilon = options.MaxPrivacyEpsilon;

        if (_mode is not (DifferentialPrivacyMode.Local or DifferentialPrivacyMode.Central
            or DifferentialPrivacyMode.LocalAndCentral or DifferentialPrivacyMode.Shuffle))
        {
            throw new InvalidOperationException($"Unknown differential privacy mode '{_mode}'.");
        }

        Require(DifferentialPrivacyMath.IsPositiveFinite(_epsilon), "PrivacyEpsilon must be positive and finite.");
        Require(_delta > 0.0 && _delta < 1.0, "PrivacyDelta must be in (0, 1).");
        Require(DifferentialPrivacyMath.IsPositiveFinite(_clipNorm), "DifferentialPrivacyClipNorm must be positive and finite.");
        Require(_maxEpsilon is null || DifferentialPrivacyMath.IsPositiveFinite(_maxEpsilon.Value),
            "MaxPrivacyEpsilon must be positive and finite.");

        _mechanism = mechanism ?? new GaussianDifferentialPrivacyVector<T>(_clipNorm, randomSeed);
        _accountant = accountant ?? CreateAccountant(options.PrivacyAccountant, _clipNorm);

        if (_accountant is RdpPrivacyAccountant)
        {
            Require(_mode != DifferentialPrivacyMode.Shuffle,
                "The RDP accountant adds up Gaussian mechanisms, and a shuffled round isn't one. " +
                "Set PrivacyAccountant to Basic for DifferentialPrivacyMode.Shuffle.");
            Require(_mechanism is GaussianDifferentialPrivacyVector<T>,
                "The RDP accountant holds only for the built-in Gaussian mechanism. " +
                "Set PrivacyAccountant to Basic, or supply an accountant for your own mechanism.");
        }

        Require(_maxEpsilon is null || _accountant is RdpPrivacyAccountant or BasicCompositionPrivacyAccountant,
            "MaxPrivacyEpsilon needs a built-in accountant: a custom one can't tell in advance what a round will cost.");
    }

    internal bool NoisesClients => _mode != DifferentialPrivacyMode.Central;

    internal bool NoisesAggregate => _mode is DifferentialPrivacyMode.Central or DifferentialPrivacyMode.LocalAndCentral;

    /// <summary>Whether single updates leave the clients already noised and may be looked at by the server.</summary>
    internal bool SingleUpdatesAreProtected => _mode is DifferentialPrivacyMode.Local or DifferentialPrivacyMode.LocalAndCentral;

    /// <summary>How many times one synchronous round spends <see cref="FederatedLearningOptions.PrivacyEpsilon"/>.</summary>
    internal int EventsPerRound => _mode == DifferentialPrivacyMode.LocalAndCentral ? 2 : 1;

    /// <summary>The sum of the epsilons recorded since <see cref="BeginRound"/>.</summary>
    internal double RoundEpsilon { get; private set; }

    internal string AccountantName => _accountant.GetAccountantName();

    internal void BeginRound() => RoundEpsilon = 0.0;

    /// <summary>
    /// Refuses combinations in which private data would reach the output around the noise.
    /// </summary>
    internal void RequireCompatible(
        string aggregation,
        bool asynchronous,
        bool clusteredPersonalization,
        bool advancedCapabilities,
        IFederatedHeterogeneityCorrection<T>? correction)
    {
        bool isMean = string.Equals(aggregation, "FedAvg", StringComparison.OrdinalIgnoreCase)
            || string.Equals(aggregation, "FedProx", StringComparison.OrdinalIgnoreCase);
        Require(isMean || SingleUpdatesAreProtected,
            $"Differential privacy in {_mode} mode needs FedAvg or FedProx: the effect of one client on '{aggregation}' has no known bound. " +
            "Use one of those, or DifferentialPrivacyMode.Local.");
        Require(!asynchronous || _mode != DifferentialPrivacyMode.Shuffle,
            "DifferentialPrivacyMode.Shuffle needs synchronous rounds: updates that arrive one by one can't be shuffled.");
        Require(!clusteredPersonalization,
            "Clustered personalization shares unprotected updates between clients, so it can't be combined with differential privacy.");
        Require(!advancedCapabilities,
            "Contribution evaluation, fairness, drift detection, unlearning and the other advanced capabilities read client data without " +
            "noise, so they can't be combined with differential privacy.");
        Require(correction is null or Heterogeneity.FedNovaHeterogeneityCorrection<T> or Heterogeneity.FedDynHeterogeneityCorrection<T>,
            $"The heterogeneity correction '{correction?.GetCorrectionName()}' may carry one client's unprotected update into another's. " +
            "Only FedNova and FedDyn can be combined with differential privacy.");
    }

    /// <summary>Refuses client selection that depends on private data.</summary>
    internal void RequireCompatible(IClientSelectionStrategy strategy)
    {
        Require(strategy is not (Selection.WeightedRandomClientSelectionStrategy or Selection.PerformanceAwareClientSelectionStrategy),
            "Client selection by sample count or performance depends on private data. Use uniform, stratified or availability-aware selection with differential privacy.");
        Require(SingleUpdatesAreProtected || strategy is not Selection.ClusteredClientSelectionStrategy,
            $"Clustered client selection reads single updates, which have no protection of their own in {_mode} mode. " +
            "Use another selection strategy, or DifferentialPrivacyMode.Local.");
    }

    /// <summary>
    /// The parameters a client hands over: the start parameters plus its clipped change, noised in every mode but Central.
    /// </summary>
    internal Vector<T> ProtectClient(Vector<T> start, Vector<T> parameters, int clientsInRound)
    {
        var change = AiDotNetEngine.Current.Subtract(parameters, start);
        var shared = NoisesClients
            ? _mechanism.ApplyPrivacy(change, _epsilon, LocalDelta(clientsInRound))
            : GaussianMechanism<T>.Clip(change, _clipNorm);
        return AiDotNetEngine.Current.Add(start, shared);
    }

    private double LocalDelta(int clients) => _mode == DifferentialPrivacyMode.Shuffle
        ? DifferentialPrivacyMath.ShuffledRound(_epsilon, clients, _delta).LocalDelta
        : _delta;

    /// <summary>
    /// Adds the server's noise to an aggregate in which one client's clipped updates have the total weight
    /// <paramref name="clientShare"/>, and records the spend.
    /// </summary>
    /// <param name="reference">Public parameters the aggregate is a change of.</param>
    /// <param name="aggregate">The aggregate of clipped client parameters.</param>
    /// <param name="clientShare">The largest total weight of one client, for example 1/m in a mean of m clients.</param>
    /// <param name="roundingSensitivity">Extra L2 sensitivity of a fixed-point encoding.</param>
    internal Vector<T> ProtectAggregate(Vector<T> reference, Vector<T> aggregate, double clientShare, double roundingSensitivity)
    {
        var change = AiDotNetEngine.Current.Subtract(aggregate, reference);
        var noisy = _mechanism is GaussianDifferentialPrivacyVector<T> gaussian
            ? gaussian.AddNoise(change, Sensitivity(reference, clientShare) + roundingSensitivity, _epsilon, _delta)
            : _mechanism.ApplyPrivacy(change, _epsilon, _delta);
        Record(_epsilon);
        return AiDotNetEngine.Current.Add(reference, noisy);
    }

    /// <summary>
    /// 2C times the client's share, plus what rounding to T can add: storing start + change rounds every entry, and with a
    /// narrow type that is not small next to C.
    /// </summary>
    private double Sensitivity(Vector<T> reference, double clientShare)
    {
        double rounding = 4.0 * UnitRoundoff()
            * (FederatedTensorMath<T>.ScaledNorm(reference) + Math.Sqrt(reference.Length) * _clipNorm);
        return GaussianMechanism<T>.ReplacementSensitivity(_clipNorm) * clientShare + rounding;
    }

    private static double UnitRoundoff()
    {
        if (typeof(T) == typeof(double)) return Math.Pow(2.0, -53);
        if (typeof(T) == typeof(float)) return Math.Pow(2.0, -24);

        // Half has 11 significant bits and BFloat16 has 8; any other type is treated like the coarsest of them.
        return typeof(T) == typeof(Half) ? Math.Pow(2.0, -11) : Math.Pow(2.0, -8);
    }

    /// <summary>Records the noise the clients of one round added to their own updates.</summary>
    internal void RecordClientNoise(int clientsInRound) =>
        Record(_mode == DifferentialPrivacyMode.Shuffle
            ? DifferentialPrivacyMath.ShuffledRound(_epsilon, clientsInRound, _delta).CentralEpsilon
            : _epsilon);

    private void Record(double epsilon)
    {
        // A rate of 1 claims no extra privacy from the random choice of clients.
        _accountant.AddRound(epsilon, _delta, samplingRate: 1.0);
        RoundEpsilon += epsilon;
    }

    /// <summary>Whether <paramref name="events"/> more releases stay within <see cref="FederatedLearningOptions.MaxPrivacyEpsilon"/>.</summary>
    internal bool CanAfford(int events, int clientsInRound)
    {
        if (_maxEpsilon is not { } limit) return true;

        double after = _accountant switch
        {
            RdpPrivacyAccountant rdp => rdp.EpsilonAfter(events, _epsilon, _delta, _delta),
            BasicCompositionPrivacyAccountant basic => basic.EpsilonAfter(events, _mode == DifferentialPrivacyMode.Shuffle
                ? DifferentialPrivacyMath.ShuffledRound(_epsilon, clientsInRound, _delta).CentralEpsilon
                : _epsilon),
            _ => double.PositiveInfinity
        };
        return after <= limit * (1.0 + 1e-12);
    }

    internal string BudgetMessage =>
        $"The privacy budget doesn't pay for another round: MaxPrivacyEpsilon is {_maxEpsilon:G6}, and " +
        $"{SpentEpsilon:G6} of it is spent.";

    private double SpentEpsilon => _accountant is RdpPrivacyAccountant
        ? _accountant.GetEpsilonAtDelta(_delta)
        : _accountant.GetTotalEpsilonConsumed();

    /// <summary>Writes the proven total to the metadata.</summary>
    internal void Report(FederatedLearningMetadata metadata)
    {
        metadata.PrivacyAccountantUsed = AccountantName;
        metadata.TotalPrivacyBudgetConsumed = _accountant.GetTotalEpsilonConsumed();
        metadata.TotalPrivacyDeltaConsumed = _accountant.GetTotalDeltaConsumed();

        // Basic composition proves its epsilon only at the summed delta, not at the delta of one round.
        metadata.ReportedDelta = _accountant is BasicCompositionPrivacyAccountant
            ? Math.Max(_delta, metadata.TotalPrivacyDeltaConsumed)
            : _delta;
        metadata.ReportedEpsilonAtDelta = metadata.ReportedDelta < 1.0
            ? _accountant.GetEpsilonAtDelta(metadata.ReportedDelta)
            : double.PositiveInfinity;
    }

    private static IPrivacyAccountant CreateAccountant(FederatedPrivacyAccountant accountant, double clipNorm) => accountant switch
    {
        FederatedPrivacyAccountant.Basic => new BasicCompositionPrivacyAccountant(),
        FederatedPrivacyAccountant.Rdp => new RdpPrivacyAccountant(clipNorm),
        _ => throw new InvalidOperationException($"Unknown privacy accountant '{accountant}'. Supported values: Basic, Rdp.")
    };

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }
}

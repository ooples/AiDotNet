using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Engines;
using AiDotNet.FederatedLearning.Cryptography;
using AiDotNet.FederatedLearning.Heterogeneity;
using AiDotNet.FederatedLearning.Infrastructure;
using AiDotNet.FederatedLearning.Privacy;
using AiDotNet.FederatedLearning.Privacy.Accounting;
using AiDotNet.FederatedLearning.Selection;
using AiDotNet.FederatedLearning.ServerOptimizers;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Validation;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

namespace AiDotNet.FederatedLearning.Trainers;

/// <summary>
/// In-memory federated learning trainer for local simulation and tests.
/// </summary>
/// <remarks>
/// This trainer runs federated learning rounds in-process by creating per-client model/optimizer instances,
/// running local optimization on each client's data, and aggregating client models into a global model.
/// <para><b>For Beginners:</b> InMemoryFederatedTrainer provides AI safety functionality. Default values follow the original paper settings.</para>
/// </remarks>
[ComponentType(ComponentType.FederatedAggregator)]
[PipelineStage(PipelineStage.Training)]
public sealed class InMemoryFederatedTrainer<T, TInput, TOutput> :
    FederatedTrainerBase<IFullModel<T, TInput, TOutput>, FederatedClientDataset<TInput, TOutput>, FederatedLearningMetadata, T>
{
    private readonly IOptimizer<T, TInput, TOutput> _optimizerPrototype;
    private readonly double? _learningRateOverride;
    private readonly int? _randomSeed;
    private readonly double _convergenceThreshold;
    private readonly int _minRoundsBeforeConvergence;
    private readonly FederatedLearningOptions? _federatedLearningOptions;
    private readonly IPrivacyMechanism<Vector<T>>? _differentialPrivacyMechanismOverride;
    private readonly IPrivacyAccountant? _privacyAccountantOverride;
    private readonly IClientSelectionStrategy? _clientSelectionStrategyOverride;
    private readonly IFederatedServerOptimizer<T>? _serverOptimizerOverride;
    private readonly IFederatedHeterogeneityCorrection<T>? _heterogeneityCorrectionOverride;
    private readonly IHomomorphicEncryptionProvider<T>? _homomorphicEncryptionProviderOverride;
    private readonly FederatedAdvancedCapabilities<T>? _advancedCapabilities;
    private readonly Dictionary<int, double> _clientPerformanceScores = new();
    private readonly Dictionary<int, double[]> _clientEmbeddings = new();
    private readonly ILogger _logger;

    public InMemoryFederatedTrainer(
        IOptimizer<T, TInput, TOutput> optimizerPrototype,
        double? learningRateOverride = null,
        int? randomSeed = null,
        double convergenceThreshold = 0.001,
        int minRoundsBeforeConvergence = 10,
        FederatedLearningOptions? federatedLearningOptions = null,
        IPrivacyMechanism<Vector<T>>? differentialPrivacyMechanism = null,
        IPrivacyAccountant? privacyAccountant = null,
        IClientSelectionStrategy? clientSelectionStrategy = null,
        IFederatedServerOptimizer<T>? serverOptimizer = null,
        IFederatedHeterogeneityCorrection<T>? heterogeneityCorrection = null,
        IHomomorphicEncryptionProvider<T>? homomorphicEncryptionProvider = null,
        FederatedAdvancedCapabilities<T>? advancedCapabilities = null,
        ILogger? logger = null)
    {
        Guard.NotNull(optimizerPrototype);
        _optimizerPrototype = optimizerPrototype;
        _logger = logger ?? NullLogger.Instance;
        _learningRateOverride = learningRateOverride;
        _advancedCapabilities = advancedCapabilities;

        if (convergenceThreshold < 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(convergenceThreshold), "Convergence threshold must be non-negative.");
        }

        if (minRoundsBeforeConvergence < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(minRoundsBeforeConvergence), "Min rounds before convergence must be non-negative.");
        }

        _randomSeed = randomSeed;
        _convergenceThreshold = convergenceThreshold;
        _minRoundsBeforeConvergence = minRoundsBeforeConvergence;
        _federatedLearningOptions = federatedLearningOptions;
        _differentialPrivacyMechanismOverride = differentialPrivacyMechanism;
        _privacyAccountantOverride = privacyAccountant;
        _clientSelectionStrategyOverride = clientSelectionStrategy;
        _serverOptimizerOverride = serverOptimizer;
        _heterogeneityCorrectionOverride = heterogeneityCorrection;
        _homomorphicEncryptionProviderOverride = homomorphicEncryptionProvider;
    }

    /// <inheritdoc />
    public override FederatedLearningMetadata TrainRound(
        Dictionary<int, FederatedClientDataset<TInput, TOutput>> clientData,
        double clientSelectionFraction = 1.0,
        int localEpochs = 1)
    {
        return Train(clientData, 1, clientSelectionFraction, localEpochs);
    }

    /// <inheritdoc />
    public override FederatedLearningMetadata Train(
        Dictionary<int, FederatedClientDataset<TInput, TOutput>> clientData,
        int rounds,
        double clientSelectionFraction = 1.0,
        int localEpochs = 1)
    {
        if (rounds <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(rounds), "Rounds must be positive.");
        }

        var start = DateTime.UtcNow;
        var metadata = new FederatedLearningMetadata();
        var uniqueParticipants = new HashSet<int>();

        var previousGlobalParams = InterfaceGuard.Parameterizable(GetGlobalModel()).GetParameters();

        var aggregator = GetAggregationStrategyOrThrow();
        var aggregationName = aggregator.GetStrategyName();
        double proximalMu = ResolveProximalMu();

        var flOptions = _federatedLearningOptions;
        bool useDifferentialPrivacy = flOptions?.UseDifferentialPrivacy == true &&
                                      flOptions.DifferentialPrivacyMode != DifferentialPrivacyMode.None;

        var secureAggregationOptions = flOptions?.SecureAggregation;
        bool useSecureAggregation = flOptions?.UseSecureAggregation == true || secureAggregationOptions?.Enabled == true;
        SecureAggregationMode secureAggregationMode = secureAggregationOptions?.Mode ?? SecureAggregationMode.FullParticipation;

        if (useSecureAggregation && !Enum.IsDefined(typeof(SecureAggregationMode), secureAggregationMode))
        {
            throw new InvalidOperationException($"Unknown secure aggregation mode: '{secureAggregationMode}'.");
        }

        if (useSecureAggregation && !string.Equals(aggregationName, "FedAvg", StringComparison.OrdinalIgnoreCase) &&
            !string.Equals(aggregationName, "FedProx", StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException($"Secure aggregation is currently only supported with FedAvg/FedProx. Requested strategy: '{aggregationName}'.");
        }

        var dpMode = flOptions?.DifferentialPrivacyMode ?? DifferentialPrivacyMode.None;
        double dpEpsilon = flOptions?.PrivacyEpsilon ?? 0.0;
        double dpDelta = flOptions?.PrivacyDelta ?? 0.0;
        double dpClipNorm = flOptions?.DifferentialPrivacyClipNorm ?? 1.0;
        FederatedPrivacyAccountant accountant = flOptions?.PrivacyAccountant ?? FederatedPrivacyAccountant.Rdp;

        IPrivacyMechanism<Vector<T>>? dpMechanism = null;
        IPrivacyAccountant? privacyAccountant = null;

        if (useDifferentialPrivacy)
        {
            dpMechanism = _differentialPrivacyMechanismOverride ?? new GaussianDifferentialPrivacyVector<T>(dpClipNorm, _randomSeed);
            privacyAccountant = _privacyAccountantOverride ?? CreateDefaultPrivacyAccountant(accountant, dpClipNorm);
        }

        metadata.DifferentialPrivacyEnabled = useDifferentialPrivacy;
        metadata.SecureAggregationEnabled = useSecureAggregation;
        metadata.SecureAggregationModeUsed = useSecureAggregation ? secureAggregationMode.ToString() : "None";
        metadata.SecureAggregationMinimumUploaderCountUsed = 0;
        metadata.SecureAggregationReconstructionThresholdUsed = 0;
        metadata.AggregationStrategyUsed = aggregationName;
        if (privacyAccountant != null)
        {
            metadata.PrivacyAccountantUsed = privacyAccountant.GetAccountantName();
        }

        var serverOptimizer = _serverOptimizerOverride ?? CreateDefaultServerOptimizer(flOptions?.ServerOptimizer);
        metadata.ServerOptimizerUsed = serverOptimizer?.GetOptimizerName() ?? "None";

        var heterogeneityCorrection = _heterogeneityCorrectionOverride ?? CreateDefaultHeterogeneityCorrection(flOptions?.HeterogeneityCorrection);
        metadata.HeterogeneityCorrectionUsed = heterogeneityCorrection?.GetCorrectionName() ?? "None";

        var compressionOptions = ResolveCompressionOptions(flOptions);
        bool useCompression = compressionOptions != null &&
                              compressionOptions.Strategy != FederatedCompressionStrategy.None;
        var effectiveCompressionOptions = useCompression ? compressionOptions : null;
        metadata.CompressionEnabled = useCompression;
        metadata.CompressionStrategyUsed = effectiveCompressionOptions?.Strategy.ToString() ?? "None";
        Dictionary<int, Vector<T>>? compressionResiduals = effectiveCompressionOptions is { UseErrorFeedback: true }
            ? new Dictionary<int, Vector<T>>()
            : null;

        var heOptions = flOptions?.HomomorphicEncryption;
        bool useHomomorphicEncryption = heOptions?.Enabled == true;
        var effectiveHeOptions = useHomomorphicEncryption ? heOptions : null;
        HomomorphicEncryptionScheme heScheme = effectiveHeOptions?.Scheme ?? HomomorphicEncryptionScheme.Ckks;
        HomomorphicEncryptionMode heMode = effectiveHeOptions?.Mode ?? HomomorphicEncryptionMode.HeOnly;

        // The Microsoft SEAL provider was extracted to the opt-in AiDotNet.Privacy.HE
        // package (audit-2026-05 finding #14) so the homomorphic-encryption native
        // dependency is no longer in the core package's surface. When HE is requested,
        // a provider must be supplied explicitly via the constructor; we fail loudly
        // rather than silently degrade security.
        IHomomorphicEncryptionProvider<T>? heProvider = null;
        if (useHomomorphicEncryption)
        {
            heProvider = _homomorphicEncryptionProviderOverride
                ?? throw new InvalidOperationException(
                    "Homomorphic encryption is enabled (HomomorphicEncryption.Enabled = true) but no " +
                    "IHomomorphicEncryptionProvider<T> was supplied. The Microsoft SEAL provider now ships in " +
                    "the opt-in AiDotNet.Privacy.HE package: add a reference to AiDotNet.Privacy.HE and supply " +
                    "`new SealHomomorphicEncryptionProvider<T>()` (or your own IHomomorphicEncryptionProvider<T>) " +
                    "— via AiModelBuilder.ConfigureFederatedLearning(...) when using the facade, or directly to " +
                    "the InMemoryFederatedTrainer constructor.");
        }
        var encryptedIndices = useHomomorphicEncryption && effectiveHeOptions != null
            ? ResolveEncryptedIndices(effectiveHeOptions, (int)InterfaceGuard.Parameterizable(GetGlobalModel()).ParameterCount, heMode)
            : Array.Empty<int>();

        metadata.HomomorphicEncryptionEnabled = useHomomorphicEncryption;
        metadata.HomomorphicEncryptionSchemeUsed = useHomomorphicEncryption ? GetHomomorphicEncryptionSchemeName(heScheme) : "None";
        metadata.HomomorphicEncryptionModeUsed = useHomomorphicEncryption ? GetHomomorphicEncryptionModeName(heMode) : "None";
        metadata.HomomorphicEncryptionProviderUsed = heProvider?.GetProviderName() ?? "None";

        var personalizationOptions = ResolvePersonalizationOptions(flOptions);
        bool usePersonalization = personalizationOptions != null &&
                                  personalizationOptions.Enabled &&
                                  personalizationOptions.Strategy != FederatedPersonalizationStrategy.None;
        // personalizationOptions is guaranteed non-null when usePersonalization is true (checked above).
        var effectivePersonalizationOptions = usePersonalization ? personalizationOptions : null;

        metadata.PersonalizationEnabled = usePersonalization;
        metadata.PersonalizationStrategyUsed = effectivePersonalizationOptions?.Strategy.ToString() ?? "None";
        metadata.PersonalizedParameterFraction = effectivePersonalizationOptions?.PersonalizedParameterFraction ?? 0.0;
        metadata.PersonalizationLocalAdaptationEpochs = effectivePersonalizationOptions != null ? Math.Max(0, effectivePersonalizationOptions.LocalAdaptationEpochs) : 0;

        var metaLearningOptions = flOptions?.MetaLearning;
        bool useMetaLearning = metaLearningOptions != null &&
                               metaLearningOptions.Enabled &&
                               metaLearningOptions.Strategy != FederatedMetaLearningStrategy.None;
        var effectiveMetaLearningOptions = useMetaLearning ? metaLearningOptions : null;

        metadata.MetaLearningEnabled = useMetaLearning;
        metadata.MetaLearningStrategyUsed = effectiveMetaLearningOptions?.Strategy.ToString() ?? "None";
        metadata.MetaLearningRateUsed = effectiveMetaLearningOptions?.MetaLearningRate ?? 0.0;
        metadata.MetaLearningInnerEpochsUsed = effectiveMetaLearningOptions != null ? (effectiveMetaLearningOptions.InnerEpochs > 0 ? effectiveMetaLearningOptions.InnerEpochs : localEpochs) : 0;

        if (usePersonalization && useMetaLearning)
        {
            throw new InvalidOperationException("Personalization and federated meta-learning are not supported together in the v1 in-memory trainer. Choose one.");
        }

        var asyncOptions = flOptions?.AsyncFederatedLearning;
        FederatedAsyncMode asyncMode = asyncOptions?.Mode ?? FederatedAsyncMode.None;
        metadata.AsyncModeUsed = asyncMode.ToString();

        if (asyncMode != FederatedAsyncMode.None)
        {
            if (usePersonalization || useMetaLearning)
            {
                throw new InvalidOperationException("Personalization and federated meta-learning are currently only supported in synchronous mode in the v1 in-memory trainer.");
            }

            if (useSecureAggregation)
            {
                throw new InvalidOperationException("Secure aggregation is currently not supported with asynchronous federated learning modes.");
            }

            TrainAsyncInMemory(
                clientData,
                rounds,
                clientSelectionFraction,
                localEpochs,
                metadata,
                uniqueParticipants,
                previousGlobalParams,
                aggregator,
                serverOptimizer,
                useDifferentialPrivacy,
                dpMechanism,
                privacyAccountant,
                dpMode,
                dpEpsilon,
                dpDelta,
                asyncOptions,
                compressionOptions,
                compressionResiduals,
                heterogeneityCorrection,
                heProvider,
                heOptions,
                encryptedIndices);

            var asyncElapsed = DateTime.UtcNow - start;
            metadata.TotalTrainingTimeSeconds = asyncElapsed.TotalSeconds;
            metadata.AverageRoundTimeSeconds = metadata.RoundsCompleted > 0 ? asyncElapsed.TotalSeconds / metadata.RoundsCompleted : 0.0;
            metadata.AverageClientsPerRound = metadata.RoundsCompleted > 0 ? (double)metadata.RoundMetrics.Sum(r => r.SelectedClientIds.Count) / metadata.RoundsCompleted : 0.0;
            return metadata;
        }

        var personalizationStrategy = effectivePersonalizationOptions?.Strategy ?? FederatedPersonalizationStrategy.None;
        bool isHeadSplitPersonalization = usePersonalization && IsHeadSplitPersonalization(personalizationStrategy);
        bool isClusteredPersonalization = usePersonalization && IsClusteredPersonalization(personalizationStrategy);
        var personalizedIndices = (isHeadSplitPersonalization || isClusteredPersonalization)
            ? ResolvePersonalizedIndices(metadata.PersonalizedParameterFraction, (int)InterfaceGuard.Parameterizable(GetGlobalModel()).ParameterCount)
            : Array.Empty<int>();

        Dictionary<int, Vector<T>>? perClientPersonalState = usePersonalization ? new Dictionary<int, Vector<T>>() : null;
        Dictionary<int, Vector<T>>? perClusterPersonalState = isClusteredPersonalization ? new Dictionary<int, Vector<T>>() : null;

        // Advanced capabilities: PSI overlap runs once up front; per-client parameters are recorded per round.
        Dictionary<int, Vector<T>>? lastAdvancedClientParams = null;
        if (_advancedCapabilities?.AnyConfigured == true)
        {
            _advancedCapabilities.RunPrivateSetIntersection(ComputeClientSampleIdentities(clientData));
        }

        for (int round = 0; round < rounds; round++)
        {
            var roundStart = DateTime.UtcNow;
            var globalBefore = GetGlobalModel();
            var globalBeforeParams = InterfaceGuard.Parameterizable(globalBefore).GetParameters();
            var selectedClientIds = SelectClients(clientData, round, clientSelectionFraction);

            foreach (var id in selectedClientIds)
            {
                uniqueParticipants.Add(id);
            }

            var clientModels = new Dictionary<int, IFullModel<T, TInput, TOutput>>();
            var clientWeights = new Dictionary<int, double>();
            var maskedParameters = new List<SecureAggregationMaskedInput>();
            var heClientParameters = useHomomorphicEncryption ? new Dictionary<int, Vector<T>>() : null;
            double uploadRatioSum = 0.0;
            int uploadRatioCount = 0;

            SecureAggregation<T>? secureAggregation = null;
            var secureAggregationWeights = new Dictionary<int, double>();
            double secureAggregationTotalWeight = 0.0;
            if (useSecureAggregation)
            {
                // Bonawitz et al. (2017): rounds 0 (AdvertiseKeys) and 1 (ShareKeys) run for every selected client
                // that has data. Clients pre-weight their update by their share of the total sample count so the
                // encoded values stay within the clip bound, and the server divides by the survivors' total share.
                var participants = selectedClientIds.Where(clientData.ContainsKey).ToList();
                foreach (var id in participants)
                {
                    secureAggregationTotalWeight += Math.Max(1.0, clientData[id].SampleCount);
                }

                secureAggregation = new SecureAggregation<T>(
                    (int)InterfaceGuard.Parameterizable(globalBefore).ParameterCount,
                    secureAggregationOptions ?? new SecureAggregationOptions { Mode = secureAggregationMode });
                secureAggregation.InitializeRound(participants);

                // Every round of the protocol needs at least t clients, so t is both the minimum uploader count and
                // the reconstruction threshold.
                metadata.SecureAggregationMinimumUploaderCountUsed = secureAggregation.Threshold;
                metadata.SecureAggregationReconstructionThresholdUsed = secureAggregation.Threshold;
            }

            int privacyEventsThisRound = 0;

            foreach (var clientId in selectedClientIds)
            {
                if (!clientData.TryGetValue(clientId, out var dataset))
                {
                    continue;
                }

                int effectiveLocalEpochs = useMetaLearning && effectiveMetaLearningOptions is { InnerEpochs: > 0 } ? effectiveMetaLearningOptions.InnerEpochs : localEpochs;
                IFullModel<T, TInput, TOutput> trainedModel;
                if (usePersonalization && IsPFedMePersonalization(personalizationStrategy) &&
                    effectivePersonalizationOptions is { } pFedMeOptions && perClientPersonalState is { } pFedMeState)
                {
                    // pFedMe trains with its own bi-level update rather than the local optimizer.
                    trainedModel = TrainPFedMeClient(globalBefore, globalBeforeParams, dataset, pFedMeOptions, effectiveLocalEpochs, clientId, pFedMeState);
                }
                else
                {
                    var clientStartModel = usePersonalization && effectivePersonalizationOptions is not null && perClientPersonalState != null
                        ? CreatePersonalizedStartModel(
                            personalizationStrategy,
                            effectivePersonalizationOptions,
                            clientId,
                            globalBefore,
                            globalBeforeParams,
                            personalizedIndices,
                            perClientPersonalState,
                            perClusterPersonalState)
                        : globalBefore;

                    var localModel = CloneModelByParameters(clientStartModel);
                    trainedModel = TrainLocalModel(localModel, dataset, effectiveLocalEpochs, globalBeforeParams, proximalMu);
                }

                double weight = Math.Max(1.0, dataset.SampleCount);
                clientWeights[clientId] = weight;

                var trainedParameters = InterfaceGuard.Parameterizable(trainedModel).GetParameters();
                var parameters = usePersonalization && effectivePersonalizationOptions is not null && perClientPersonalState != null
                    ? ApplyPersonalizationAfterLocalTraining(
                        personalizationStrategy,
                        effectivePersonalizationOptions,
                        clientId,
                        globalBeforeParams,
                        trainedParameters,
                        personalizedIndices,
                        perClientPersonalState)
                    : trainedParameters;

                UpdateClientEmbedding(clientId, globalBeforeParams, parameters);

                if (heterogeneityCorrection != null)
                {
                    parameters = heterogeneityCorrection.Correct(
                        clientId,
                        round,
                        globalBeforeParams,
                        parameters,
                        effectiveLocalEpochs);
                }

                if (useCompression && effectiveCompressionOptions != null)
                {
                    var clientRandom = FederatedRandom.CreateClientRandom(_randomSeed, round, clientId, salt: 4242);
                    parameters = ApplyCompressionToParameters(
                        clientId,
                        globalBeforeParams,
                        parameters,
                        effectiveCompressionOptions,
                        compressionResiduals,
                        clientRandom,
                        out var uploadRatio);

                    uploadRatioSum += uploadRatio;
                    uploadRatioCount++;
                }

                if (useDifferentialPrivacy && dpMechanism is not null &&
                    (dpMode == DifferentialPrivacyMode.Local || dpMode == DifferentialPrivacyMode.LocalAndCentral))
                {
                    parameters = dpMechanism.ApplyPrivacy(parameters, dpEpsilon, dpDelta);
                }

                var parametersForAggregation = parameters;
                if (useHomomorphicEncryption && heClientParameters is not null)
                {
                    heClientParameters[clientId] = parameters;

                    parametersForAggregation = heMode == HomomorphicEncryptionMode.HeOnly
                        ? globalBeforeParams
                        : MaskEncryptedIndices(parameters, globalBeforeParams, encryptedIndices);
                }

                if (useHomomorphicEncryption && heMode == HomomorphicEncryptionMode.HeOnly)
                {
                    // Do not add to plaintext aggregation dictionaries in HE-only mode.
                    continue;
                }

                if (useSecureAggregation)
                {
                    if (secureAggregation is null || secureAggregationTotalWeight <= 0.0)
                    {
                        throw new InvalidOperationException("Secure aggregation is enabled but was not initialized for this round.");
                    }

                    double normalizedWeight = weight / secureAggregationTotalWeight;
                    secureAggregationWeights[clientId] = normalizedWeight;
                    maskedParameters.Add(secureAggregation.MaskUpdate(clientId, parametersForAggregation, normalizedWeight));
                }
                else
                {
                    clientModels[clientId] = InterfaceGuard.Parameterizable(trainedModel).WithParameters(parametersForAggregation);
                }
            }

            if (useDifferentialPrivacy && privacyAccountant is not null &&
                (dpMode == DifferentialPrivacyMode.Local || dpMode == DifferentialPrivacyMode.LocalAndCentral))
            {
                privacyAccountant.AddRound(dpEpsilon, dpDelta, samplingRate: (double)selectedClientIds.Count / GetNumberOfClientsOrThrow());
                privacyEventsThisRound++;
            }

            IFullModel<T, TInput, TOutput> newGlobalModel;
            if (useHomomorphicEncryption && heMode == HomomorphicEncryptionMode.HeOnly)
            {
                if (useSecureAggregation)
                {
                    throw new InvalidOperationException("Secure aggregation is not applicable when HE-only aggregation is enabled.");
                }

                // effectiveHeOptions is non-null when useHomomorphicEncryption is true
                if (heProvider is null || heClientParameters is null || effectiveHeOptions is null)
                {
                    throw new InvalidOperationException("Homomorphic encryption is enabled but required HE components are null.");
                }

                var heAggregated = heProvider.AggregateEncryptedWeightedAverage(
                    heClientParameters,
                    clientWeights,
                    InterfaceGuard.Parameterizable(globalBefore).GetParameters(),
                    encryptedIndices,
                    effectiveHeOptions);

                newGlobalModel = InterfaceGuard.Parameterizable(globalBefore).WithParameters(heAggregated);
            }
            else if (useSecureAggregation)
            {
                if (secureAggregation is null)
                {
                    throw new InvalidOperationException("Secure aggregation is enabled but was not initialized for this round.");
                }

                Vector<T> averagedParameters;
                using (secureAggregation)
                {
                    averagedParameters = secureAggregation.AggregateWeightedAverage(maskedParameters, secureAggregationWeights);
                }

                newGlobalModel = InterfaceGuard.Parameterizable(globalBefore).WithParameters(averagedParameters);
            }
            else
            {
                newGlobalModel = aggregator.Aggregate(clientModels, clientWeights);
            }

            if (useHomomorphicEncryption && heMode != HomomorphicEncryptionMode.HeOnly)
            {
                if (heProvider is null || heClientParameters is null || effectiveHeOptions is null)
                {
                    throw new InvalidOperationException("Homomorphic encryption is enabled but required HE components are null.");
                }

                var heAggregated = heProvider.AggregateEncryptedWeightedAverage(
                    heClientParameters,
                    clientWeights,
                    globalBeforeParams,
                    encryptedIndices,
                    effectiveHeOptions);

                var merged = ReplaceAt(InterfaceGuard.Parameterizable(newGlobalModel).GetParameters(), heAggregated, encryptedIndices, skipOutOfRange: false);

                newGlobalModel = InterfaceGuard.Parameterizable(newGlobalModel).WithParameters(merged);
            }

            if (usePersonalization && IsPFedMePersonalization(personalizationStrategy) &&
                effectivePersonalizationOptions is { } pFedMeServerOptions)
            {
                // pFedMe server step: w <- (1 - beta) w + beta * mean of the clients' local models.
                var averaged = InterfaceGuard.Parameterizable(newGlobalModel).GetParameters();
                var mixed = ApplyMetaLearningUpdate(globalBeforeParams, averaged, pFedMeServerOptions.PFedMeBeta);
                newGlobalModel = InterfaceGuard.Parameterizable(globalBefore).WithParameters(mixed);
            }

            if (useMetaLearning && effectiveMetaLearningOptions != null)
            {
                var metaRate = effectiveMetaLearningOptions.MetaLearningRate;
                var averaged = InterfaceGuard.Parameterizable(newGlobalModel).GetParameters();
                var metaUpdated = ApplyMetaLearningUpdate(globalBeforeParams, averaged, metaRate);
                newGlobalModel = InterfaceGuard.Parameterizable(globalBefore).WithParameters(metaUpdated);
            }

            if (serverOptimizer != null)
            {
                var updatedParams = serverOptimizer.Step(globalBeforeParams, InterfaceGuard.Parameterizable(newGlobalModel).GetParameters());
                newGlobalModel = InterfaceGuard.Parameterizable(newGlobalModel).WithParameters(updatedParams);
            }

            if (useDifferentialPrivacy && dpMechanism is not null && privacyAccountant is not null &&
                (dpMode == DifferentialPrivacyMode.Central || dpMode == DifferentialPrivacyMode.LocalAndCentral))
            {
                var globalParams = InterfaceGuard.Parameterizable(newGlobalModel).GetParameters();
                var privateGlobalParams = dpMechanism.ApplyPrivacy(globalParams, dpEpsilon, dpDelta);
                privacyAccountant.AddRound(dpEpsilon, dpDelta, samplingRate: (double)selectedClientIds.Count / GetNumberOfClientsOrThrow());
                privacyEventsThisRound++;
                newGlobalModel = InterfaceGuard.Parameterizable(newGlobalModel).WithParameters(privateGlobalParams);
            }

            SetGlobalModel(newGlobalModel);

            if (_advancedCapabilities?.AnyConfigured == true && clientModels.Count > 0)
            {
                var advClientParams = new Dictionary<int, Vector<T>>(clientModels.Count);
                foreach (var kv in clientModels)
                {
                    advClientParams[kv.Key] = InterfaceGuard.Parameterizable(kv.Value).GetParameters();
                }

                var advGlobalParams = InterfaceGuard.Parameterizable(newGlobalModel).GetParameters();
                _advancedCapabilities.RecordClientParameters(advClientParams);
                _advancedCapabilities.OnRoundComplete(round, advClientParams, advGlobalParams, new Dictionary<int, double>());
                lastAdvancedClientParams = advClientParams;
            }

            if (usePersonalization && effectivePersonalizationOptions != null && perClientPersonalState != null)
            {
                ApplyPostAggregationPersonalization(
                    personalizationStrategy,
                    effectivePersonalizationOptions,
                    clientData,
                    selectedClientIds,
                    InterfaceGuard.Parameterizable(newGlobalModel).GetParameters(),
                    personalizedIndices,
                    perClientPersonalState,
                    perClusterPersonalState);
            }

            metadata.RoundsCompleted = round + 1;
            metadata.TotalClientsParticipated = uniqueParticipants.Count;
            if (privacyAccountant != null)
            {
                metadata.TotalPrivacyBudgetConsumed = privacyAccountant.GetTotalEpsilonConsumed();
                metadata.TotalPrivacyDeltaConsumed = privacyAccountant.GetTotalDeltaConsumed();
                metadata.ReportedDelta = dpDelta;
                metadata.ReportedEpsilonAtDelta = privacyAccountant.GetEpsilonAtDelta(dpDelta);
            }

            var newParams = InterfaceGuard.Parameterizable(newGlobalModel).GetParameters();
            var deltaNorm = ComputeL2Distance(previousGlobalParams, newParams);

            UpdateClientPerformanceScores(selectedClientIds, clientWeights);

            double averageUploadRatio = uploadRatioCount > 0 ? uploadRatioSum / uploadRatioCount : 1.0;
            double roundCommunicationMB = EstimateRoundCommunicationMB(selectedClientIds.Count, (int)InterfaceGuard.Parameterizable(globalBefore).ParameterCount, averageUploadRatio);
            metadata.TotalCommunicationMB += roundCommunicationMB;
            metadata.RoundMetrics.Add(new RoundMetadata
            {
                RoundNumber = round,
                SelectedClientIds = selectedClientIds,
                RoundTimeSeconds = (DateTime.UtcNow - roundStart).TotalSeconds,
                GlobalLoss = double.NaN,
                GlobalAccuracy = double.NaN,
                AverageLocalLoss = double.NaN,
                CommunicationMB = roundCommunicationMB,
                UploadCompressionRatio = averageUploadRatio,
                PrivacyBudgetConsumed = useDifferentialPrivacy ? privacyEventsThisRound * dpEpsilon : 0.0
            });

            previousGlobalParams = newParams;

            if (round + 1 >= _minRoundsBeforeConvergence && deltaNorm <= _convergenceThreshold)
            {
                metadata.Converged = true;
                metadata.ConvergenceRound = round + 1;
                metadata.Notes = $"Converged by parameter delta L2 <= {_convergenceThreshold:0.########}.";
                break;
            }
        }

        var elapsed = DateTime.UtcNow - start;
        metadata.TotalTrainingTimeSeconds = elapsed.TotalSeconds;
        metadata.AverageRoundTimeSeconds = metadata.RoundsCompleted > 0 ? elapsed.TotalSeconds / metadata.RoundsCompleted : 0.0;
        metadata.AverageClientsPerRound = metadata.RoundsCompleted > 0 ? (double)metadata.RoundMetrics.Sum(r => r.SelectedClientIds.Count) / metadata.RoundsCompleted : 0.0;

        if (_advancedCapabilities?.AnyConfigured == true)
        {
            var finalGlobalParams = InterfaceGuard.Parameterizable(GetGlobalModel()).GetParameters();
            _advancedCapabilities.Finalize(
                lastAdvancedClientParams ?? new Dictionary<int, Vector<T>>(), finalGlobalParams);
            metadata.AdvancedCapabilities = _advancedCapabilities.BuildMetadata();
        }

        return metadata;
    }

    /// <summary>
    /// Removes a client's contribution from the trained global model (GDPR right-to-be-forgotten), when an
    /// unlearner was configured. Returns the unlearned parameters and a verification certificate, or <c>null</c>
    /// when no unlearner is configured or the client did not participate.
    /// </summary>
    /// <param name="clientId">The client to unlearn.</param>
    public (Vector<T> UnlearnedParameters, Unlearning.UnlearningCertificate Certificate)? UnlearnClient(int clientId)
    {
        if (_advancedCapabilities is null) return null;
        var globalParams = InterfaceGuard.Parameterizable(GetGlobalModel()).GetParameters();
        return _advancedCapabilities.UnlearnClient(clientId, globalParams);
    }

    /// <summary>
    /// Hashes each client's sample rows into identity strings for the private-set-intersection overlap check. A
    /// client whose features cannot be read as a matrix is left out of the check, with a warning.
    /// </summary>
    internal Dictionary<int, IReadOnlyList<string>> ComputeClientSampleIdentities(
        Dictionary<int, FederatedClientDataset<TInput, TOutput>> clientData)
    {
        var result = new Dictionary<int, IReadOnlyList<string>>();
        foreach (var kv in clientData)
        {
            try
            {
                var matrix = ConversionsHelper.ConvertToMatrix<T, TInput>(kv.Value.Features);
                var ids = new List<string>(matrix.Rows);
                using var sha = System.Security.Cryptography.SHA256.Create();
                // Each row's features as consecutive 8-byte doubles, converted one row at a time so the scratch
                // memory stays proportional to the row width.
                var values = matrix.AsSpan();
                int columns = matrix.Columns;
                for (int r = 0; r < matrix.Rows; r++)
                {
                    ids.Add(Convert.ToBase64String(sha.ComputeHash(ConversionsHelper.ToDoubleBytes<T>(values.Slice(r * columns, columns)))));
                }

                result[kv.Key] = ids;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                _logger.LogWarning(ex, "Could not hash the samples of client {ClientId}; it is left out of the private set intersection.", kv.Key);
            }
        }

        return result;
    }

    private void TrainAsyncInMemory(
        Dictionary<int, FederatedClientDataset<TInput, TOutput>> clientData,
        int serverSteps,
        double clientSelectionFraction,
        int localEpochs,
        FederatedLearningMetadata metadata,
        HashSet<int> uniqueParticipants,
        Vector<T> previousGlobalParams,
        IAggregationStrategy<IFullModel<T, TInput, TOutput>> aggregator,
        IFederatedServerOptimizer<T>? serverOptimizer,
        bool useDifferentialPrivacy,
        IPrivacyMechanism<Vector<T>>? dpMechanism,
        IPrivacyAccountant? privacyAccountant,
        DifferentialPrivacyMode dpMode,
        double dpEpsilon,
        double dpDelta,
        AsyncFederatedLearningOptions? asyncOptions,
        FederatedCompressionOptions? compressionOptions,
        Dictionary<int, Vector<T>>? compressionResiduals,
        IFederatedHeterogeneityCorrection<T>? heterogeneityCorrection,
        IHomomorphicEncryptionProvider<T>? heProvider,
        HomomorphicEncryptionOptions? heOptions,
        int[] encryptedIndices)
    {
        FederatedAsyncMode mode = asyncOptions?.Mode ?? FederatedAsyncMode.None;
        int maxDelay = Math.Max(0, asyncOptions?.SimulatedMaxClientDelaySteps ?? 0);
        int rejectStale = Math.Max(0, asyncOptions?.RejectUpdatesWithStalenessGreaterThan ?? 0);
        int bufferSize = Math.Max(1, asyncOptions?.FedBuffBufferSize ?? 5);
        double mixingRate = asyncOptions?.FedAsyncMixingRate ?? 0.5;

        double proximalMu = ResolveProximalMu();
        var pending = new List<(int ClientId, Vector<T> Parameters, double Weight, int StartStep, int ArrivalStep)>();
        var bufferModels = new Dictionary<int, IFullModel<T, TInput, TOutput>>();
        var bufferWeights = new Dictionary<int, double>();
        var bufferHeParameters = heProvider != null && heOptions?.Enabled == true && encryptedIndices.Length > 0
            ? new Dictionary<int, Vector<T>>()
            : null;
        int bufferedUpdateKey = 0;

        bool useCompression = compressionOptions != null &&
                              compressionOptions.Strategy != FederatedCompressionStrategy.None;
        // FedAsync and FedBuff both aggregate via the HE provider when HE is
        // enabled. The pre-existing per-arrival HE merge code at the bottom
        // of each branch already handles both modes uniformly:
        //   Hybrid   — encryptedIndices spans only the user-marked range, so
        //              MaskEncryptedIndices preserves plaintext slots and the
        //              foreach overwrites only the encrypted ones.
        //   HE-only  — encryptedIndices spans the full parameter range
        //              (ResolveEncryptedIndices does this), so the mask zeros
        //              everything and the foreach replaces every slot with
        //              the homomorphic aggregate.
        // Both behaviours fall out without a mode branch here.
        bool useHomomorphicEncryption = heProvider != null &&
                                        heOptions != null &&
                                        heOptions.Enabled &&
                                        encryptedIndices.Length > 0;

        for (int step = 0; step < serverSteps; step++)
        {
            var stepStart = DateTime.UtcNow;
            var globalAtStepStart = GetGlobalModel();
            var selectedClientIds = SelectClients(clientData, step, clientSelectionFraction);

            foreach (var id in selectedClientIds)
            {
                uniqueParticipants.Add(id);
            }

            var startedClientWeights = new Dictionary<int, double>();
            double uploadRatioSum = 0.0;
            int uploadRatioCount = 0;
            int privacyEventsThisStep = 0;

            foreach (var clientId in selectedClientIds)
            {
                if (!clientData.TryGetValue(clientId, out var dataset))
                {
                    continue;
                }

                var localModel = CloneModelByParameters(globalAtStepStart);
                var trainedModel = TrainLocalModel(
                    localModel,
                    dataset,
                    localEpochs,
                    InterfaceGuard.Parameterizable(globalAtStepStart).GetParameters(),
                    proximalMu);

                double weight = Math.Max(1.0, dataset.SampleCount);
                startedClientWeights[clientId] = weight;

                var parameters = InterfaceGuard.Parameterizable(trainedModel).GetParameters();
                UpdateClientEmbedding(clientId, InterfaceGuard.Parameterizable(globalAtStepStart).GetParameters(), parameters);

                if (heterogeneityCorrection != null)
                {
                    parameters = heterogeneityCorrection.Correct(
                        clientId,
                        step,
                        InterfaceGuard.Parameterizable(globalAtStepStart).GetParameters(),
                        parameters,
                        localEpochs);
                }

                if (useCompression && compressionOptions != null)
                {
                    var clientRandom = FederatedRandom.CreateClientRandom(_randomSeed, step, clientId, salt: 4242);
                    parameters = ApplyCompressionToParameters(
                        clientId,
                        InterfaceGuard.Parameterizable(globalAtStepStart).GetParameters(),
                        parameters,
                        compressionOptions,
                        compressionResiduals,
                        clientRandom,
                        out var uploadRatio);

                    uploadRatioSum += uploadRatio;
                    uploadRatioCount++;
                }

                if (useDifferentialPrivacy && dpMechanism is not null &&
                    (dpMode == DifferentialPrivacyMode.Local || dpMode == DifferentialPrivacyMode.LocalAndCentral))
                {
                    parameters = dpMechanism.ApplyPrivacy(parameters, dpEpsilon, dpDelta);
                }

                int delay = 0;
                if (maxDelay > 0)
                {
                    var delayRandom = FederatedRandom.CreateClientRandom(_randomSeed, step, clientId, salt: 9001);
                    delay = delayRandom.Next(0, maxDelay + 1);
                }

                pending.Add((clientId, parameters, weight, step, step + delay));
            }

            if (useDifferentialPrivacy && privacyAccountant is not null &&
                (dpMode == DifferentialPrivacyMode.Local || dpMode == DifferentialPrivacyMode.LocalAndCentral))
            {
                privacyAccountant.AddRound(dpEpsilon, dpDelta, samplingRate: (double)selectedClientIds.Count / GetNumberOfClientsOrThrow());
                privacyEventsThisStep++;
            }

            var due = pending
                .Where(u => u.ArrivalStep <= step)
                .OrderBy(u => u.ArrivalStep)
                .ThenBy(u => u.ClientId)
                .ToList();

            pending.RemoveAll(u => u.ArrivalStep <= step);

            if (rejectStale > 0)
            {
                due = due.Where(u => (step - u.StartStep) <= rejectStale).ToList();
            }

            if (mode == FederatedAsyncMode.FedAsync)
            {
                foreach (var update in due)
                {
                    int staleness = step - update.StartStep;
                    double stalenessWeight = ComputeStalenessWeight(staleness, asyncOptions);
                    double alpha = Clamp01(mixingRate * stalenessWeight);

                    var currentModel = GetGlobalModel();

                    var targetParameters = update.Parameters;
                    if (useHomomorphicEncryption)
                    {
                        if (heProvider is null || heOptions is null)
                        {
                            throw new InvalidOperationException("Homomorphic encryption is enabled but required HE components are null.");
                        }

                        var singleParams = new Dictionary<int, Vector<T>> { [update.ClientId] = update.Parameters };
                        var singleWeights = new Dictionary<int, double> { [update.ClientId] = update.Weight };
                        var heAggregated = heProvider.AggregateEncryptedWeightedAverage(
                            singleParams,
                            singleWeights,
                            InterfaceGuard.Parameterizable(currentModel).GetParameters(),
                            encryptedIndices,
                            heOptions);

                        var maskedPlain = MaskEncryptedIndices(update.Parameters, InterfaceGuard.Parameterizable(currentModel).GetParameters(), encryptedIndices);
                        targetParameters = ReplaceAt(maskedPlain, heAggregated, encryptedIndices, skipOutOfRange: false);
                    }

                    var mixed = MixParameters(InterfaceGuard.Parameterizable(currentModel).GetParameters(), targetParameters, alpha);
                    var targetModel = InterfaceGuard.Parameterizable(currentModel).WithParameters(mixed);

                    if (serverOptimizer != null)
                    {
                        var updatedParams = serverOptimizer.Step(InterfaceGuard.Parameterizable(currentModel).GetParameters(), InterfaceGuard.Parameterizable(targetModel).GetParameters());
                        targetModel = InterfaceGuard.Parameterizable(targetModel).WithParameters(updatedParams);
                    }

                    if (useDifferentialPrivacy && dpMechanism is not null && privacyAccountant is not null &&
                        (dpMode == DifferentialPrivacyMode.Central || dpMode == DifferentialPrivacyMode.LocalAndCentral))
                    {
                        var globalParams = InterfaceGuard.Parameterizable(targetModel).GetParameters();
                        var privateGlobalParams = dpMechanism.ApplyPrivacy(globalParams, dpEpsilon, dpDelta);
                        privacyAccountant.AddRound(dpEpsilon, dpDelta, samplingRate: (double)selectedClientIds.Count / GetNumberOfClientsOrThrow());
                        privacyEventsThisStep++;
                        targetModel = InterfaceGuard.Parameterizable(targetModel).WithParameters(privateGlobalParams);
                    }

                    SetGlobalModel(targetModel);
                }
            }
            else if (mode == FederatedAsyncMode.FedBuff)
            {
                foreach (var update in due)
                {
                    var parametersForPlain = useHomomorphicEncryption
                        ? MaskEncryptedIndices(update.Parameters, InterfaceGuard.Parameterizable(globalAtStepStart).GetParameters(), encryptedIndices)
                        : update.Parameters;

                    bufferModels[bufferedUpdateKey] = InterfaceGuard.Parameterizable(globalAtStepStart).WithParameters(parametersForPlain);
                    bufferWeights[bufferedUpdateKey] = update.Weight;
                    if (useHomomorphicEncryption)
                    {
                        if (bufferHeParameters is null)
                        {
                            throw new InvalidOperationException("Homomorphic encryption is enabled but the buffer HE parameters dictionary was not initialized.");
                        }

                        bufferHeParameters[bufferedUpdateKey] = update.Parameters;
                    }
                    bufferedUpdateKey++;
                }

                if (bufferModels.Count >= bufferSize)
                {
                    var aggregated = aggregator.Aggregate(bufferModels, bufferWeights);
                    var currentModel = GetGlobalModel();
                    var newGlobalModel = aggregated;

                    if (useHomomorphicEncryption)
                    {
                        if (heProvider is null || bufferHeParameters is null || heOptions is null)
                        {
                            throw new InvalidOperationException("Homomorphic encryption is enabled but required HE components are null.");
                        }

                        var heAggregated = heProvider.AggregateEncryptedWeightedAverage(
                            bufferHeParameters,
                            bufferWeights,
                            InterfaceGuard.Parameterizable(globalAtStepStart).GetParameters(),
                            encryptedIndices,
                            heOptions);

                        var merged = ReplaceAt(InterfaceGuard.Parameterizable(newGlobalModel).GetParameters(), heAggregated, encryptedIndices, skipOutOfRange: false);

                        newGlobalModel = InterfaceGuard.Parameterizable(newGlobalModel).WithParameters(merged);
                    }

                    if (serverOptimizer != null)
                    {
                        var updatedParams = serverOptimizer.Step(InterfaceGuard.Parameterizable(currentModel).GetParameters(), InterfaceGuard.Parameterizable(newGlobalModel).GetParameters());
                        newGlobalModel = InterfaceGuard.Parameterizable(newGlobalModel).WithParameters(updatedParams);
                    }

                    if (useDifferentialPrivacy && dpMechanism is not null && privacyAccountant is not null &&
                        (dpMode == DifferentialPrivacyMode.Central || dpMode == DifferentialPrivacyMode.LocalAndCentral))
                    {
                        var globalParams = InterfaceGuard.Parameterizable(newGlobalModel).GetParameters();
                        var privateGlobalParams = dpMechanism.ApplyPrivacy(globalParams, dpEpsilon, dpDelta);
                        privacyAccountant.AddRound(dpEpsilon, dpDelta, samplingRate: (double)selectedClientIds.Count / GetNumberOfClientsOrThrow());
                        privacyEventsThisStep++;
                        newGlobalModel = InterfaceGuard.Parameterizable(newGlobalModel).WithParameters(privateGlobalParams);
                    }

                    SetGlobalModel(newGlobalModel);
                    bufferModels.Clear();
                    bufferWeights.Clear();
                    bufferHeParameters?.Clear();
                }
            }
            else
            {
                throw new InvalidOperationException($"Unknown async federated learning mode '{mode}'. Supported values: None, FedAsync, FedBuff.");
            }

            metadata.RoundsCompleted = step + 1;
            metadata.TotalClientsParticipated = uniqueParticipants.Count;
            if (privacyAccountant != null)
            {
                metadata.TotalPrivacyBudgetConsumed = privacyAccountant.GetTotalEpsilonConsumed();
                metadata.TotalPrivacyDeltaConsumed = privacyAccountant.GetTotalDeltaConsumed();
                metadata.ReportedDelta = dpDelta;
                metadata.ReportedEpsilonAtDelta = privacyAccountant.GetEpsilonAtDelta(dpDelta);
            }

            var newParams = InterfaceGuard.Parameterizable(GetGlobalModel()).GetParameters();
            var deltaNorm = ComputeL2Distance(previousGlobalParams, newParams);

            UpdateClientPerformanceScores(selectedClientIds, startedClientWeights);

            double averageUploadRatio = uploadRatioCount > 0 ? uploadRatioSum / uploadRatioCount : 1.0;
            double stepCommunicationMB = EstimateRoundCommunicationMB(selectedClientIds.Count, (int)InterfaceGuard.Parameterizable(globalAtStepStart).ParameterCount, averageUploadRatio);
            metadata.TotalCommunicationMB += stepCommunicationMB;
            metadata.RoundMetrics.Add(new RoundMetadata
            {
                RoundNumber = step,
                SelectedClientIds = selectedClientIds,
                RoundTimeSeconds = (DateTime.UtcNow - stepStart).TotalSeconds,
                GlobalLoss = double.NaN,
                GlobalAccuracy = double.NaN,
                AverageLocalLoss = double.NaN,
                CommunicationMB = stepCommunicationMB,
                UploadCompressionRatio = averageUploadRatio,
                PrivacyBudgetConsumed = useDifferentialPrivacy ? privacyEventsThisStep * dpEpsilon : 0.0
            });

            previousGlobalParams = newParams;

            if (step + 1 >= _minRoundsBeforeConvergence && deltaNorm <= _convergenceThreshold)
            {
                metadata.Converged = true;
                metadata.ConvergenceRound = step + 1;
                metadata.Notes = $"Converged by parameter delta L2 <= {_convergenceThreshold:0.########}.";
                break;
            }
        }
    }

    private static double Clamp01(double value)
    {
        if (value < 0.0)
        {
            return 0.0;
        }

        if (value > 1.0)
        {
            return 1.0;
        }

        return value;
    }

    private static string GetHomomorphicEncryptionSchemeName(HomomorphicEncryptionScheme scheme)
    {
        switch (scheme)
        {
            case HomomorphicEncryptionScheme.Ckks:
                return "CKKS";

            case HomomorphicEncryptionScheme.Bfv:
                return "BFV";

            default:
                return scheme.ToString();
        }
    }

    private static string GetHomomorphicEncryptionModeName(HomomorphicEncryptionMode mode)
    {
        switch (mode)
        {
            case HomomorphicEncryptionMode.HeOnly:
                return "HEOnly";

            case HomomorphicEncryptionMode.Hybrid:
                return "Hybrid";

            default:
                return mode.ToString();
        }
    }

    private static double ComputeStalenessWeight(int staleness, AsyncFederatedLearningOptions? options)
    {
        if (staleness <= 0)
        {
            return 1.0;
        }

        FederatedStalenessWeighting mode = options?.StalenessWeighting ?? FederatedStalenessWeighting.Inverse;
        double rate = options?.StalenessDecayRate ?? 1.0;

        if (mode == FederatedStalenessWeighting.Constant)
        {
            return 1.0;
        }

        if (mode == FederatedStalenessWeighting.Inverse)
        {
            return 1.0 / (1.0 + staleness);
        }

        if (mode == FederatedStalenessWeighting.Exponential)
        {
            return Math.Exp(-rate * staleness);
        }

        if (mode == FederatedStalenessWeighting.Polynomial)
        {
            return 1.0 / Math.Pow(1.0 + staleness, rate);
        }

        throw new InvalidOperationException($"Unknown staleness weighting '{mode}'. Supported values: Constant, Inverse, Exponential, Polynomial.");
    }

    private Vector<T> MixParameters(Vector<T> current, Vector<T> target, double alpha)
    {
        if (current.Length != target.Length)
        {
            throw new ArgumentException("Parameter vectors must have the same length for async mixing.");
        }

        if (alpha <= 0.0)
        {
            return current;
        }

        if (alpha >= 1.0)
        {
            return target;
        }

        // Vectorized EMA: result = current + alpha * (target - current)
        var alphaT = NumOps.FromDouble(alpha);
        var diff = Engine.Subtract(target, current);
        return (Vector<T>)Engine.Add(current, Engine.Multiply(diff, alphaT));
    }

    private static IFederatedServerOptimizer<T>? CreateDefaultServerOptimizer(FederatedServerOptimizerOptions? options)
    {
        if (options == null)
        {
            return null;
        }

        switch (options.Optimizer)
        {
            case FederatedServerOptimizer.None:
                return null;

            case FederatedServerOptimizer.FedAvgM:
                return new FedAvgMServerOptimizer<T>(options.LearningRate, options.Momentum);

            case FederatedServerOptimizer.FedAdagrad:
                return new FedAdagradServerOptimizer<T>(options.LearningRate, options.Epsilon);

            case FederatedServerOptimizer.FedAdam:
                return new FedAdamServerOptimizer<T>(options.LearningRate, options.Beta1, options.Beta2, options.Epsilon);

            case FederatedServerOptimizer.FedYogi:
                return new FedYogiServerOptimizer<T>(options.LearningRate, options.Beta1, options.Beta2, options.Epsilon);

            default:
                throw new InvalidOperationException($"Unknown server optimizer '{options.Optimizer}'. Supported values: None, FedAvgM, FedAdagrad, FedAdam, FedYogi.");
        }
    }

    private static IFederatedHeterogeneityCorrection<T>? CreateDefaultHeterogeneityCorrection(FederatedHeterogeneityCorrectionOptions? options)
    {
        if (options == null)
        {
            return null;
        }

        switch (options.Algorithm)
        {
            case FederatedHeterogeneityCorrection.None:
                return null;

            case FederatedHeterogeneityCorrection.Scaffold:
                return new ScaffoldHeterogeneityCorrection<T>(options.ClientLearningRate);

            case FederatedHeterogeneityCorrection.FedNova:
                return new FedNovaHeterogeneityCorrection<T>();

            case FederatedHeterogeneityCorrection.FedDyn:
                return new FedDynHeterogeneityCorrection<T>(options.FedDynAlpha);

            default:
                throw new InvalidOperationException($"Unknown heterogeneity correction '{options.Algorithm}'. Supported values: None, Scaffold, FedNova, FedDyn.");
        }
    }

    private static IPrivacyAccountant CreateDefaultPrivacyAccountant(FederatedPrivacyAccountant accountant, double clipNorm)
    {
        switch (accountant)
        {
            case FederatedPrivacyAccountant.Basic:
                return new BasicCompositionPrivacyAccountant();

            case FederatedPrivacyAccountant.Rdp:
                return new RdpPrivacyAccountant(clipNorm);

            default:
                throw new InvalidOperationException($"Unknown privacy accountant '{accountant}'. Supported values: Basic, Rdp.");
        }
    }

    private List<int> SelectClients(
        Dictionary<int, FederatedClientDataset<TInput, TOutput>> clientData,
        int roundNumber,
        double fraction)
    {
        var allClientIds = clientData.Keys.OrderBy(id => id).ToList();
        if (allClientIds.Count == 0)
        {
            return new List<int>();
        }

        var weights = new Dictionary<int, double>(allClientIds.Count);
        foreach (var clientId in allClientIds)
        {
            weights[clientId] = clientData.TryGetValue(clientId, out var dataset)
                ? Math.Max(1.0, dataset.SampleCount)
                : 1.0;
        }

        var flOptions = _federatedLearningOptions;
        var selectionOptions = flOptions?.ClientSelection;
        FederatedClientSelectionStrategy strategyName = selectionOptions?.Strategy ?? FederatedClientSelectionStrategy.UniformRandom;

        var random = FederatedRandom.CreateRoundRandom(_randomSeed, roundNumber, salt: 1337);

        var request = new ClientSelectionRequest
        {
            RoundNumber = roundNumber,
            FractionToSelect = fraction,
            CandidateClientIds = allClientIds,
            ClientWeights = weights,
            ClientGroupKeys = selectionOptions?.ClientGroupKeys,
            ClientAvailabilityProbabilities = selectionOptions?.ClientAvailabilityProbabilities,
            ClientPerformanceScores = _clientPerformanceScores.Count > 0 ? _clientPerformanceScores : null,
            ClientEmbeddings = _clientEmbeddings.Count > 0 ? _clientEmbeddings : null,
            Random = random
        };

        var strategy = _clientSelectionStrategyOverride ?? CreateBuiltInSelectionStrategy(strategyName, selectionOptions);
        return strategy.SelectClients(request);
    }

    private static IClientSelectionStrategy CreateBuiltInSelectionStrategy(FederatedClientSelectionStrategy name, ClientSelectionOptions? options)
    {
        if (name == FederatedClientSelectionStrategy.UniformRandom)
        {
            return new UniformRandomClientSelectionStrategy();
        }

        if (name == FederatedClientSelectionStrategy.WeightedRandom)
        {
            return new WeightedRandomClientSelectionStrategy();
        }

        if (name == FederatedClientSelectionStrategy.Stratified)
        {
            return new StratifiedClientSelectionStrategy();
        }

        if (name == FederatedClientSelectionStrategy.AvailabilityAware)
        {
            var threshold = options?.AvailabilityThreshold ?? 0.0;
            return new AvailabilityAwareClientSelectionStrategy(threshold);
        }

        if (name == FederatedClientSelectionStrategy.PerformanceAware)
        {
            var rate = options?.ExplorationRate ?? 0.1;
            return new PerformanceAwareClientSelectionStrategy(rate);
        }

        if (name == FederatedClientSelectionStrategy.Clustered)
        {
            int clusters = options?.ClusterCount ?? 3;
            int iterations = options?.KMeansIterations ?? 5;
            return new ClusteredClientSelectionStrategy(clusters, iterations);
        }

        throw new InvalidOperationException($"Unknown client selection strategy '{name}'. Supported values: UniformRandom, WeightedRandom, Stratified, AvailabilityAware, PerformanceAware, Clustered.");
    }

    private void UpdateClientPerformanceScores(List<int> selectedClientIds, Dictionary<int, double> clientWeights)
    {
        foreach (var (id, _, weight) in selectedClientIds
            .Select(id => (Id: id, HasWeight: clientWeights.TryGetValue(id, out var w), Weight: w))
            .Where(x => x.HasWeight))
        {
            // Initial, simple proxy score: prefer clients that contributed more data.
            // More advanced scoring (e.g., validation improvement per update) can be layered on later.
            _clientPerformanceScores[id] = weight;
        }
    }

    private void UpdateClientEmbedding(int clientId, Vector<T> globalParams, Vector<T> localParams)
    {
        if (globalParams.Length != localParams.Length)
        {
            return;
        }

        // Lightweight embedding: take the first few parameter deltas (as doubles) as a coarse signature.
        int dim = Math.Min(8, globalParams.Length);
        var delta = new T[dim];
        NumOps.Subtract(localParams.AsSpan().Slice(0, dim), globalParams.AsSpan().Slice(0, dim), delta);
        _clientEmbeddings[clientId] = ConversionsHelper.ToDoubles<T>(delta);
    }

    private static double EstimateRoundCommunicationMB(int selectedClientCount, int parameterCount, double uploadRatio = 1.0)
    {
        if (selectedClientCount <= 0 || parameterCount <= 0)
        {
            return 0.0;
        }

        uploadRatio = Math.Max(0.0, Math.Min(1.0, uploadRatio));
        int bytesPerParam = EstimateBytesPerNumericType(typeof(T));
        long bytesPerVector = (long)parameterCount * bytesPerParam;

        // Approximate: each selected client downloads global params (uncompressed) + uploads one update vector (optionally compressed).
        long uploadBytes = (long)Math.Round(bytesPerVector * uploadRatio);
        long totalBytes = (long)selectedClientCount * (bytesPerVector + uploadBytes);
        return totalBytes / 1_000_000.0;
    }

    private static FederatedCompressionOptions? ResolveCompressionOptions(FederatedLearningOptions? options)
    {
        if (options == null)
        {
            return null;
        }

        if (options.Compression != null)
        {
            return options.Compression;
        }

        if (options.UseCompression)
        {
            return new FederatedCompressionOptions
            {
                Strategy = FederatedCompressionStrategy.TopK,
                Ratio = options.CompressionRatio,
                UseErrorFeedback = true
            };
        }

        return null;
    }

    private static FederatedPersonalizationOptions? ResolvePersonalizationOptions(FederatedLearningOptions? options)
    {
        if (options == null)
        {
            return null;
        }

        if (options.Personalization != null)
        {
            return options.Personalization;
        }

        if (options.EnablePersonalization)
        {
            return new FederatedPersonalizationOptions
            {
                Enabled = true,
                Strategy = FederatedPersonalizationStrategy.FedPer,
                PersonalizedParameterFraction = options.PersonalizationLayerFraction,
                LocalAdaptationEpochs = 0
            };
        }

        return null;
    }

    private static bool IsHeadSplitPersonalization(FederatedPersonalizationStrategy strategy) =>
        strategy == FederatedPersonalizationStrategy.FedPer ||
        strategy == FederatedPersonalizationStrategy.FedRep;

    private static bool IsClusteredPersonalization(FederatedPersonalizationStrategy strategy) =>
        strategy == FederatedPersonalizationStrategy.Clustered;

    private static bool IsDittoPersonalization(FederatedPersonalizationStrategy strategy) =>
        strategy == FederatedPersonalizationStrategy.Ditto;

    private static bool IsPFedMePersonalization(FederatedPersonalizationStrategy strategy) =>
        strategy == FederatedPersonalizationStrategy.PFedMe;

    private static int[] ResolvePersonalizedIndices(double fraction, int parameterCount)
    {
        if (parameterCount <= 0)
        {
            return Array.Empty<int>();
        }

        if (double.IsNaN(fraction) || double.IsInfinity(fraction))
        {
            fraction = 0.0;
        }

        fraction = Math.Max(0.0, Math.Min(1.0, fraction));
        int personalizedCount = (int)Math.Ceiling(parameterCount * fraction);
        personalizedCount = Math.Max(0, Math.Min(parameterCount, personalizedCount));

        if (personalizedCount == 0)
        {
            return Array.Empty<int>();
        }

        var indices = new int[personalizedCount];
        int start = parameterCount - personalizedCount;
        for (int i = 0; i < personalizedCount; i++)
        {
            indices[i] = start + i;
        }

        return indices;
    }

    private IFullModel<T, TInput, TOutput> CreatePersonalizedStartModel(
        FederatedPersonalizationStrategy personalizationStrategy,
        FederatedPersonalizationOptions options,
        int clientId,
        IFullModel<T, TInput, TOutput> globalModel,
        Vector<T> globalParameters,
        int[] personalizedIndices,
        Dictionary<int, Vector<T>> perClientState,
        Dictionary<int, Vector<T>>? perClusterState)
    {
        if (IsClusteredPersonalization(personalizationStrategy))
        {
            int clusters = Math.Max(1, options.ClusterCount);
            int clusterId = GetClusterId(clientId, clusters);
            Vector<T>? clusterVector = null;
            if (perClusterState != null)
            {
                perClusterState.TryGetValue(clusterId, out clusterVector);
            }

            var start = clusterVector != null && personalizedIndices.Length > 0
                ? ReplaceAt(globalParameters, clusterVector, personalizedIndices, skipOutOfRange: false)
                : globalParameters.Clone();

            return InterfaceGuard.Parameterizable(globalModel).WithParameters(start);
        }

        if (IsPFedMePersonalization(personalizationStrategy))
        {
            if (!perClientState.TryGetValue(clientId, out var theta))
            {
                theta = globalParameters.Clone();
                perClientState[clientId] = theta;
            }

            return InterfaceGuard.Parameterizable(globalModel).WithParameters(theta);
        }

        if (IsHeadSplitPersonalization(personalizationStrategy))
        {
            if (!perClientState.TryGetValue(clientId, out var clientVector))
            {
                clientVector = globalParameters.Clone();
                perClientState[clientId] = clientVector;
            }

            var start = ReplaceAt(globalParameters, clientVector, personalizedIndices, skipOutOfRange: false);

            return InterfaceGuard.Parameterizable(globalModel).WithParameters(start);
        }

        // Ditto (and unknown strategies) start from the current global model for the global update path.
        return globalModel;
    }

    private Vector<T> ApplyPersonalizationAfterLocalTraining(
        FederatedPersonalizationStrategy personalizationStrategy,
        FederatedPersonalizationOptions options,
        int clientId,
        Vector<T> globalBaseline,
        Vector<T> trainedParameters,
        int[] personalizedIndices,
        Dictionary<int, Vector<T>> perClientState)
    {
        if (IsHeadSplitPersonalization(personalizationStrategy))
        {
            perClientState[clientId] = trainedParameters;
            return MaskIndices(trainedParameters, globalBaseline, personalizedIndices);
        }

        if (IsClusteredPersonalization(personalizationStrategy))
        {
            // Store client head values so the post-round clustering step can compute cluster-specific heads.
            perClientState[clientId] = trainedParameters;
            return MaskIndices(trainedParameters, globalBaseline, personalizedIndices);
        }

        if (IsPFedMePersonalization(personalizationStrategy))
        {
            // TrainPFedMeClient has stored the personalized model; the local model w is what the server averages.
            return trainedParameters;
        }

        if (IsDittoPersonalization(personalizationStrategy))
        {
            // Ditto keeps a personalized model per client; the global update remains the standard client-trained parameters.
            // Store the client-trained parameters so the post-round step can apply proximal personalization toward the new global model.
            perClientState[clientId] = trainedParameters;
            return trainedParameters;
        }

        // Unknown strategy: treat as no personalization.
        return trainedParameters;
    }

    private void ApplyPostAggregationPersonalization(
        FederatedPersonalizationStrategy personalizationStrategy,
        FederatedPersonalizationOptions options,
        Dictionary<int, FederatedClientDataset<TInput, TOutput>> clientData,
        List<int> selectedClientIds,
        Vector<T> globalAfterAggregation,
        int[] personalizedIndices,
        Dictionary<int, Vector<T>> perClientState,
        Dictionary<int, Vector<T>>? perClusterState)
    {
        if (selectedClientIds.Count == 0)
        {
            return;
        }

        if (IsClusteredPersonalization(personalizationStrategy))
        {
            if (perClusterState == null)
            {
                return;
            }

            int clusters = Math.Max(1, options.ClusterCount);
            var clusterMembers = new Dictionary<int, List<(Vector<T> Parameters, double Weight)>>();
            var clusterWeights = new Dictionary<int, double>();

            foreach (var clientId in selectedClientIds)
            {
                if (!clientData.TryGetValue(clientId, out var dataset))
                {
                    continue;
                }

                if (!perClientState.TryGetValue(clientId, out var clientParams) || clientParams.Length != globalAfterAggregation.Length)
                {
                    continue;
                }

                int clusterId = GetClusterId(clientId, clusters);
                double w = Math.Max(1.0, dataset.SampleCount);

                if (!clusterMembers.TryGetValue(clusterId, out var members))
                {
                    members = new List<(Vector<T> Parameters, double Weight)>();
                    clusterMembers[clusterId] = members;
                    clusterWeights[clusterId] = 0.0;
                }

                members.Add((clientParams, w));

                clusterWeights[clusterId] += w;
            }

            foreach (var kvp in clusterMembers)
            {
                int clusterId = kvp.Key;
                double totalW = clusterWeights.TryGetValue(clusterId, out var tw) ? tw : 0.0;
                if (totalW <= 0.0)
                {
                    continue;
                }

                // Only the personalized entries of the mean are read back.
                perClusterState[clusterId] = ReplaceAt(
                    globalAfterAggregation, WeightedMean(kvp.Value, totalW), personalizedIndices, skipOutOfRange: false);
            }
        }

        if (IsDittoPersonalization(personalizationStrategy))
        {
            double lambda = Math.Max(0.0, options.DittoLambda);
            double denom = 1.0 + lambda;
            if (denom <= 0.0)
            {
                return;
            }

            var lambdaT = NumOps.FromDouble(lambda);
            var denomT = NumOps.FromDouble(denom);

            foreach (var clientId in selectedClientIds)
            {
                if (!perClientState.TryGetValue(clientId, out var clientTrained) || clientTrained.Length != globalAfterAggregation.Length)
                {
                    continue;
                }

                // Proximal-style averaging: argmin_theta ||theta - clientTrained||^2 + lambda||theta - global||^2
                var num = Engine.Add(clientTrained, Engine.Multiply(globalAfterAggregation, lambdaT));
                perClientState[clientId] = Engine.Divide(num, denomT);
            }
        }

        int adaptationEpochs = Math.Max(0, options.LocalAdaptationEpochs);
        if (adaptationEpochs <= 0)
        {
            return;
        }

        if (!IsHeadSplitPersonalization(personalizationStrategy) && !IsClusteredPersonalization(personalizationStrategy))
        {
            return;
        }

        var globalModel = GetGlobalModel();
        var globalAfterParams = globalAfterAggregation;

        if (IsHeadSplitPersonalization(personalizationStrategy))
        {
            foreach (var clientId in selectedClientIds)
            {
                if (!clientData.TryGetValue(clientId, out var dataset))
                {
                    continue;
                }

                if (!perClientState.TryGetValue(clientId, out var clientParams) || clientParams.Length != globalAfterParams.Length)
                {
                    clientParams = globalAfterParams.Clone();
                }

                var start = ReplaceAt(globalAfterParams, clientParams, personalizedIndices, skipOutOfRange: false);

                var localModel = CloneModelByParameters(InterfaceGuard.Parameterizable(globalModel).WithParameters(start));
                var localOptimizer = CreateOptimizerForModel(localModel);
                ConfigureLocalOptimizer(localOptimizer, adaptationEpochs);
                var input = CreateLocalOptimizationInputData(dataset, localModel);
                var result = localOptimizer.Optimize(input);
                var adapted = InterfaceGuard.Parameterizable((result.BestSolution ?? localModel)).GetParameters();

                perClientState[clientId] = adapted;
            }

            return;
        }

        if (IsClusteredPersonalization(personalizationStrategy) && perClusterState != null)
        {
            int clusters = Math.Max(1, options.ClusterCount);
            var clusterMeans = new Dictionary<int, Tensor<double>>();
            var clusterWeights = new Dictionary<int, double>();

            foreach (var clientId in selectedClientIds)
            {
                if (!clientData.TryGetValue(clientId, out var dataset))
                {
                    continue;
                }

                int clusterId = GetClusterId(clientId, clusters);
                if (!perClusterState.TryGetValue(clusterId, out var clusterHead) || clusterHead.Length != globalAfterParams.Length)
                {
                    clusterHead = globalAfterParams.Clone();
                }

                var start = ReplaceAt(globalAfterParams, clusterHead, personalizedIndices, skipOutOfRange: false);

                var localModel = CloneModelByParameters(InterfaceGuard.Parameterizable(globalModel).WithParameters(start));
                var localOptimizer = CreateOptimizerForModel(localModel);
                ConfigureLocalOptimizer(localOptimizer, adaptationEpochs);
                var input = CreateLocalOptimizationInputData(dataset, localModel);
                var result = localOptimizer.Optimize(input);
                var adapted = InterfaceGuard.Parameterizable((result.BestSolution ?? localModel)).GetParameters();

                double w = Math.Max(1.0, dataset.SampleCount);
                double oldWeight = clusterWeights.TryGetValue(clusterId, out var previousWeight) ? previousWeight : 0.0;
                double totalWeight = oldWeight + w;
                var term = Engine.TensorMultiplyScalar(adapted.AsTensor().Cast<double>(), w / totalWeight);
                clusterMeans[clusterId] = clusterMeans.TryGetValue(clusterId, out var mean)
                    ? Engine.TensorAdd(Engine.TensorMultiplyScalar(mean, oldWeight / totalWeight), term)
                    : term;
                clusterWeights[clusterId] = totalWeight;
            }

            foreach (var kvp in clusterMeans)
            {
                int clusterId = kvp.Key;
                double totalW = clusterWeights.TryGetValue(clusterId, out var tw) ? tw : 0.0;
                if (totalW <= 0.0)
                {
                    continue;
                }

                // Only the personalized entries of the mean are read back.
                perClusterState[clusterId] = ReplaceAt(
                    globalAfterParams, kvp.Value.Cast<T>().ToVector(), personalizedIndices, skipOutOfRange: false);
            }
        }
    }

    /// <summary>
    /// The sample-weighted mean sum_i (w_i / totalWeight) x_i. Each weight is divided by the total before it
    /// multiplies the parameters: sample counts times parameters overflow T (Half: above 65504).
    /// </summary>
    internal static Vector<T> WeightedMean(IReadOnlyList<(Vector<T> Parameters, double Weight)> members, double totalWeight)
    {
        var engine = AiDotNetEngine.Current;
        int length = members[0].Parameters.Length;
        var mean = new Tensor<double>(new[] { length });
        foreach (var member in members)
        {
            if (member.Parameters.Length != length)
                throw new ArgumentException("Cluster members must have matching parameter lengths.", nameof(members));
            mean = engine.TensorAdd(mean, engine.TensorMultiplyScalar(
                member.Parameters.AsTensor().Cast<double>(), member.Weight / totalWeight));
        }
        return mean.Cast<T>().ToVector();
    }

    /// <summary>
    /// <paramref name="delta"/> with every entry whose magnitude is below |<paramref name="threshold"/>| set to zero,
    /// and the number kept. The magnitudes are compared in double against the threshold itself: rounded to T the
    /// threshold moves (Half holds 0.2 as 0.19995), so an entry just below it would be uploaded.
    /// </summary>
    internal static Vector<T> ThresholdSparsify(Vector<T> delta, double threshold, out int kept)
    {
        var engine = AiDotNetEngine.Current;
        int n = delta.Length;
        var magnitudes = engine.TensorAbs(delta.AsTensor().Cast<double>());
        var limit = new Tensor<double>([n]);
        limit.Fill(Math.Abs(threshold));
        var keep = engine.TensorGreaterEqual(magnitudes, limit);
        kept = engine.TensorSum(keep.Cast<int>());
        return engine.TensorWhere(keep.Cast<T>(), delta.AsTensor(), new Tensor<T>([n])).ToVector();
    }

    /// <summary>
    /// Uniform quantization of <paramref name="delta"/> onto <paramref name="levels"/> + 1 grid points over
    /// [-maxAbs, maxAbs]: q = round((clamp(v / maxAbs, -1, 1) + 1) / 2 * levels) (half to even, as Math.Round),
    /// dequantized as (q / levels * 2 - 1) * maxAbs. The grid arithmetic runs in double and is rounded to T once:
    /// the level count (up to 65535) is not a Half (it rounds to infinity, which sends every entry to -maxAbs),
    /// and neither Half nor float holds the half-level steps of the finer grids.
    /// </summary>
    internal static Vector<T> QuantizeUniform(Vector<T> delta, double maxAbs, int levels)
    {
        var engine = AiDotNetEngine.Current;
        var values = delta.AsTensor().Cast<double>();
        var normalized = engine.TensorClamp(engine.TensorDivideScalar(values, maxAbs), -1.0, 1.0);
        var qReal = engine.TensorMultiplyScalar(engine.TensorAddScalar(normalized, 1.0), 0.5 * levels);
        var q = engine.TensorClamp(engine.TensorRound(qReal), 0.0, (double)levels);
        var deNormalized = engine.TensorAddScalar(engine.TensorMultiplyScalar(engine.TensorDivideScalar(q, (double)levels), 2.0), -1.0);
        return engine.TensorMultiplyScalar(deNormalized, maxAbs).Cast<T>().ToVector();
    }

    private static int GetClusterId(int clientId, int clusterCount)
    {
        clusterCount = Math.Max(1, clusterCount);
        int mod = clientId % clusterCount;
        return mod < 0 ? mod + clusterCount : mod;
    }

    /// <summary>
    /// One client's pFedMe round: the local model starts from the global one, <see cref="PFedMeLocalUpdate"/>
    /// runs over the client's data, the personalized model is stored for the client and the local model is
    /// returned for aggregation.
    /// </summary>
    private IFullModel<T, TInput, TOutput> TrainPFedMeClient(
        IFullModel<T, TInput, TOutput> globalModel,
        Vector<T> globalParameters,
        FederatedClientDataset<TInput, TOutput> dataset,
        FederatedPersonalizationOptions options,
        int localRounds,
        int clientId,
        Dictionary<int, Vector<T>> perClientState)
    {
        var parameterizable = InterfaceGuard.Parameterizable(globalModel);
        Vector<T> Gradient(Vector<T> theta)
        {
            if (parameterizable.WithParameters(theta) is not IGradientComputable<T, TInput, TOutput> differentiable)
            {
                throw new InvalidOperationException(
                    "pFedMe solves each client's personalized problem with gradients of the client loss, so the model must implement IGradientComputable.");
            }

            return differentiable.ComputeGradients(dataset.Features, dataset.Labels);
        }

        var local = PFedMeLocalUpdate(Gradient, globalParameters, options, localRounds, out var personalized);
        perClientState[clientId] = personalized;
        return parameterizable.WithParameters(local);
    }

    /// <summary>
    /// The client update of pFedMe (Dinh, Tran and Nguyen 2020, Algorithm 1). For each of
    /// <paramref name="localRounds"/> local rounds the personalized model theta approximately solves the
    /// Moreau-envelope problem min_theta f(theta) + lambda/2 ||theta - w||^2 with K gradient steps of size
    /// <see cref="FederatedPersonalizationOptions.PFedMePersonalLearningRate"/>, then the local model moves toward it:
    /// w &lt;- w - eta lambda (w - theta). Theta starts from the global model and carries over between local rounds.
    /// </summary>
    /// <param name="gradient">The gradient of the client loss f at a parameter vector.</param>
    /// <param name="globalParameters">The global model w the round starts from.</param>
    /// <param name="options">lambda (<see cref="FederatedPersonalizationOptions.PFedMeMu"/>), K, eta and the personal rate.</param>
    /// <param name="localRounds">The number of local rounds R.</param>
    /// <param name="personalized">The personalized model theta after the last local round.</param>
    /// <returns>The local model w after R local rounds.</returns>
    internal static Vector<T> PFedMeLocalUpdate(
        Func<Vector<T>, Vector<T>> gradient,
        Vector<T> globalParameters,
        FederatedPersonalizationOptions options,
        int localRounds,
        out Vector<T> personalized)
    {
        if (gradient is null) throw new ArgumentNullException(nameof(gradient));
        if (options is null) throw new ArgumentNullException(nameof(options));

        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        if (double.IsNaN(options.PFedMeMu) || double.IsInfinity(options.PFedMeMu) || options.PFedMeMu < 0)
            throw new ArgumentOutOfRangeException(nameof(options.PFedMeMu), "The regularization strength must be finite and nonnegative.");
        if (double.IsNaN(options.PFedMePersonalLearningRate) || double.IsInfinity(options.PFedMePersonalLearningRate) || options.PFedMePersonalLearningRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(options.PFedMePersonalLearningRate), "The personal learning rate must be finite and positive.");
        if (double.IsNaN(options.PFedMeLearningRate) || double.IsInfinity(options.PFedMeLearningRate) || options.PFedMeLearningRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(options.PFedMeLearningRate), "The local learning rate must be finite and positive.");
        double lambda = options.PFedMeMu;
        var lambdaT = numOps.FromDouble(lambda);
        var personalRate = numOps.FromDouble(options.PFedMePersonalLearningRate);
        var localStep = numOps.FromDouble(options.PFedMeLearningRate * lambda);
        if (numOps.IsNaN(lambdaT) || numOps.IsInfinity(lambdaT) || (lambda > 0 && numOps.Equals(lambdaT, numOps.Zero)))
            throw new ArgumentOutOfRangeException(nameof(options.PFedMeMu), "The regularization strength must be representable in the model numeric type.");
        if (numOps.IsNaN(personalRate) || numOps.IsInfinity(personalRate) || !numOps.GreaterThan(personalRate, numOps.Zero))
            throw new ArgumentOutOfRangeException(nameof(options.PFedMePersonalLearningRate), "The personal learning rate must be representable in the model numeric type.");
        var localRate = numOps.FromDouble(options.PFedMeLearningRate);
        if (numOps.IsNaN(localRate) || numOps.IsInfinity(localRate) || !numOps.GreaterThan(localRate, numOps.Zero) ||
            numOps.IsNaN(localStep) || numOps.IsInfinity(localStep) || (lambda > 0 && numOps.Equals(localStep, numOps.Zero)))
            throw new ArgumentOutOfRangeException(nameof(options.PFedMeLearningRate), "The local learning rate and regularized step must be representable in the model numeric type.");
        int innerSteps = Math.Max(1, options.PFedMeInnerSteps);
        int rounds = Math.Max(1, localRounds);

        var w = globalParameters.Clone();
        var theta = globalParameters.Clone();
        for (int r = 0; r < rounds; r++)
        {
            for (int k = 0; k < innerSteps; k++)
            {
                var g = gradient(theta);
                if (g.Length != theta.Length)
                {
                    throw new InvalidOperationException($"The loss gradient has {g.Length} entries for {theta.Length} parameters.");
                }

                // gradient of f(theta) + lambda/2 ||theta - w||^2
                var moreau = engine.Add(g, engine.Multiply(engine.Subtract(theta, w), lambdaT));
                theta = engine.Subtract(theta, engine.Multiply(moreau, personalRate));
            }

            w = engine.Subtract(w, engine.Multiply(engine.Subtract(w, theta), localStep));
        }

        personalized = theta.Clone();
        return w;
    }

    private Vector<T> ApplyMetaLearningUpdate(Vector<T> baseline, Vector<T> averaged, double metaRate)
    {
        if (baseline.Length != averaged.Length)
        {
            throw new ArgumentException("Vector length mismatch when applying meta-learning update.");
        }

        if (double.IsNaN(metaRate) || double.IsInfinity(metaRate))
        {
            metaRate = 0.0;
        }

        var rateT = NumOps.FromDouble(metaRate);
        return Engine.Add(baseline, Engine.Multiply(Engine.Subtract(averaged, baseline), rateT));
    }

    /// <summary>
    /// A copy of <paramref name="target"/> with the entries at <paramref name="indices"/> taken from
    /// <paramref name="source"/>. Out-of-range indices are skipped when <paramref name="skipOutOfRange"/>
    /// is set, otherwise they throw.
    /// </summary>
    private static Vector<T> ReplaceAt(Vector<T> target, Vector<T> source, int[] indices, bool skipOutOfRange)
    {
        int n = target.Length;
        var mask = new bool[n];
        bool any = false;
        foreach (var idx in indices)
        {
            if (idx < 0 || idx >= n || idx >= source.Length)
            {
                if (skipOutOfRange)
                {
                    continue;
                }

                throw new ArgumentOutOfRangeException(nameof(indices), $"Index {idx} is outside the parameter vector.");
            }

            mask[idx] = true;
            any = true;
        }

        if (!any)
        {
            return target.Clone();
        }

        var aligned = source;
        if (source.Length != n)
        {
            aligned = new Vector<T>(n);
            source.AsSpan().Slice(0, Math.Min(n, source.Length)).CopyTo(aligned.AsWritableSpan());
        }

        return AiDotNetEngine.Current.TensorWhere(mask, aligned.AsTensor(), target.AsTensor()).ToVector();
    }

    private static Vector<T> MaskIndices(Vector<T> parameters, Vector<T> baseline, int[] indices)
    {
        if (parameters.Length != baseline.Length)
        {
            throw new ArgumentException("Baseline and parameter vectors must have the same length for masking.");
        }

        if (indices == null || indices.Length == 0)
        {
            return parameters;
        }

        return ReplaceAt(parameters, baseline, indices, skipOutOfRange: true);
    }

    private static int[] ResolveEncryptedIndices(HomomorphicEncryptionOptions options, int parameterCount, HomomorphicEncryptionMode mode)
    {
        if (options == null)
        {
            throw new ArgumentNullException(nameof(options));
        }

        if (parameterCount <= 0)
        {
            return Array.Empty<int>();
        }

        if (mode == HomomorphicEncryptionMode.HeOnly)
        {
            var all = new int[parameterCount];
            for (int i = 0; i < parameterCount; i++)
            {
                all[i] = i;
            }
            return all;
        }

        if (mode != HomomorphicEncryptionMode.Hybrid)
        {
            throw new InvalidOperationException($"Unknown homomorphic encryption mode '{mode}'. Supported values: HeOnly, Hybrid.");
        }

        var indices = new List<int>();
        foreach (var range in options.EncryptedRanges ?? new List<ParameterIndexRange>())
        {
            if (range == null || range.Length <= 0)
            {
                continue;
            }

            int start = Math.Max(0, range.Start);
            int endExclusive = start + range.Length;
            if (endExclusive <= 0)
            {
                continue;
            }

            endExclusive = Math.Min(parameterCount, endExclusive);
            for (int i = start; i < endExclusive; i++)
            {
                indices.Add(i);
            }
        }

        return indices.Distinct().OrderBy(i => i).ToArray();
    }

    private Vector<T> MaskEncryptedIndices(Vector<T> parameters, Vector<T> baseline, int[] encryptedIndices)
    {
        if (parameters.Length != baseline.Length)
        {
            throw new ArgumentException("Baseline and parameter vectors must have the same length for masking.");
        }

        if (encryptedIndices == null || encryptedIndices.Length == 0)
        {
            return parameters;
        }

        return ReplaceAt(parameters, baseline, encryptedIndices, skipOutOfRange: true);
    }

    private Vector<T> ApplyCompressionToParameters(
        int clientId,
        Vector<T> globalParameters,
        Vector<T> localParameters,
        FederatedCompressionOptions options,
        Dictionary<int, Vector<T>>? residuals,
        Random random,
        out double uploadRatio)
    {
        if (globalParameters.Length != localParameters.Length)
        {
            throw new ArgumentException("Global and local parameter vectors must have the same length for compression.");
        }

        // Vectorized delta compression pipeline
        var delta = (Vector<T>)Engine.Subtract(localParameters, globalParameters);

        if (residuals != null && residuals.TryGetValue(clientId, out var residual) && residual.Length == delta.Length)
        {
            delta = (Vector<T>)Engine.Add(delta, residual);
        }

        var compressedDelta = CompressDelta(delta, options, random, out uploadRatio);

        if (residuals != null && options.UseErrorFeedback)
        {
            residuals[clientId] = (Vector<T>)Engine.Subtract(delta, compressedDelta);
        }

        return (Vector<T>)Engine.Add(globalParameters, compressedDelta);
    }

    private Vector<T> CompressDelta(Vector<T> delta, FederatedCompressionOptions options, Random random, out double uploadRatio)
    {
        var strategy = options.Strategy;
        int n = delta.Length;

        if (n == 0 || strategy == FederatedCompressionStrategy.None)
        {
            uploadRatio = 1.0;
            return delta;
        }

        if (strategy == FederatedCompressionStrategy.TopK)
        {
            double ratio = Math.Max(0.0, Math.Min(1.0, options.Ratio));
            int k = Math.Max(1, (int)Math.Round(ratio * n));
            k = Math.Min(k, n);

            // Keep the k largest |delta|; NaN ranks below every number, as in Array.Sort.
            var magnitudes = AiDotNet.Helpers.NanToNumHelper.Apply(Engine, Engine.TensorAbs(delta.AsTensor()), -1.0, double.PositiveInfinity, double.NegativeInfinity);
            Engine.TensorTopK(magnitudes, k, 0, out var topIndices);

            uploadRatio = (double)k / n;
            return ReplaceAt(new Vector<T>(n), delta, topIndices.ToArray(), skipOutOfRange: false);
        }

        if (strategy == FederatedCompressionStrategy.RandomK)
        {
            double ratio = Math.Max(0.0, Math.Min(1.0, options.Ratio));
            int k = Math.Max(1, (int)Math.Round(ratio * n));
            k = Math.Min(k, n);

            var indices = new int[n];
            for (int i = 0; i < n; i++)
            {
                indices[i] = i;
            }

            for (int i = 0; i < k; i++)
            {
                int j = i + random.Next(n - i);
                (indices[i], indices[j]) = (indices[j], indices[i]);
            }

            var chosen = new int[k];
            Array.Copy(indices, chosen, k);

            uploadRatio = (double)k / n;
            return ReplaceAt(new Vector<T>(n), delta, chosen, skipOutOfRange: false);
        }

        if (strategy == FederatedCompressionStrategy.Threshold)
        {
            var sparse = ThresholdSparsify(delta, options.Threshold, out int kept);
            uploadRatio = n > 0 ? (double)kept / n : 1.0;
            return sparse;
        }

        if (strategy == FederatedCompressionStrategy.UniformQuantization ||
            strategy == FederatedCompressionStrategy.StochasticQuantization)
        {
            int bits = Math.Max(1, Math.Min(16, options.QuantizationBits));
            int levels = (1 << bits) - 1;

            var absDelta = Engine.TensorAbs(delta.AsTensor());
            // Any NaN makes maxAbs NaN, as the Math.Max fold did (the sum of |delta| is then NaN too).
            double maxAbs = double.IsNaN(NumOps.ToDouble(Engine.TensorSum(absDelta)))
                ? double.NaN
                : NumOps.ToDouble(Engine.ReduceMax(absDelta, [0], false).GetFlat(0));

            if (maxAbs <= 0.0)
            {
                uploadRatio = ComputeQuantizationRatio(bits);
                return delta;
            }

            if (strategy == FederatedCompressionStrategy.UniformQuantization)
            {
                uploadRatio = ComputeQuantizationRatio(bits);
                return QuantizeUniform(delta, maxAbs, levels);
            }

            var values = ConversionsHelper.ToDoubles<T>(delta.AsSpan());
            for (int i = 0; i < n; i++)
            {
                double v = values[i];
                double normalized = v / maxAbs;
                normalized = Math.Max(-1.0, Math.Min(1.0, normalized));
                double qReal = (normalized + 1.0) * 0.5 * levels;

                double floor = Math.Floor(qReal);
                double prob = qReal - floor;
                double q = (random.NextDouble() < prob) ? floor + 1.0 : floor;

                q = Math.Max(0.0, Math.Min(levels, q));
                double deNormalized = (q / levels) * 2.0 - 1.0;
                values[i] = deNormalized * maxAbs;
            }

            var result = new Vector<T>(n);
            ConversionsHelper.FromDoubles<T>(values, result.AsWritableSpan());
            uploadRatio = ComputeQuantizationRatio(bits);
            return result;
        }

        if (strategy == FederatedCompressionStrategy.Advanced)
        {
            // Advanced compression (PowerSGD, FetchSGD, FedKD, etc.) requires specialized
            // compressor instances that are handled by the advanced compression pipeline.
            // Throw explicitly instead of silently falling back to a simpler strategy.
            throw new NotSupportedException(
                $"'{nameof(FederatedCompressionStrategy)}.{nameof(FederatedCompressionStrategy.Advanced)}' " +
                "requires a specialized compressor instance (FetchSGDCompressor, FedKDCompressor, etc.). " +
                "Use the advanced compression pipeline or select a simpler strategy (TopK, RandomSparsification, Quantization).");
        }

        throw new InvalidOperationException($"Unknown compression strategy '{strategy}'. Supported values: {string.Join(", ", Enum.GetNames(typeof(FederatedCompressionStrategy)))}.");
    }

    private static double ComputeQuantizationRatio(int bits)
    {
        int bytesPerParam = EstimateBytesPerNumericType(typeof(T));
        int fullBits = Math.Max(1, bytesPerParam * 8);
        return Math.Max(0.0, Math.Min(1.0, (double)bits / fullBits));
    }

    private static int EstimateBytesPerNumericType(Type numericType)
    {
        try
        {
            return System.Runtime.InteropServices.Marshal.SizeOf(numericType);
        }
        catch (ArgumentException)
        {
            // Conservative default for unknown numeric types (treat as double-like).
            return 8;
        }
        catch (NotSupportedException)
        {
            // Conservative default for unknown numeric types (treat as double-like).
            return 8;
        }
    }

    /// <summary>
    /// Runs one client's local training, starting from the parameters <paramref name="localModel"/> holds (a copy of
    /// the round's global or personalized start model).
    /// </summary>
    /// <remarks>
    /// <para>The local optimizer is bound to <paramref name="localModel"/> and asked to warm-start from it, so local
    /// training refines the weights the client received instead of reseeding them.</para>
    /// <para>With <paramref name="proximalMu"/> &gt; 0 (FedProx, Li et al. 2020, Algorithm 2) each client minimizes
    /// <c>F_k(w) + mu/2 ||w - w_t||^2</c>. The configured optimizer is opaque (any <see cref="IOptimizer{T,TInput,TOutput}"/>,
    /// not only gradient-based ones), so the proximal term is applied by operator splitting: the optimizer runs one
    /// local epoch on <c>F_k</c>, then the closed-form proximal step of the penalty,
    /// <c>w &lt;- w_t + (w - w_t) / (1 + eta mu)</c> (eta = the optimizer's learning rate), pulls the weights back toward
    /// the round's global weights <paramref name="proximalAnchor"/>. That step is the exact minimizer of
    /// <c>mu/2 ||w - w_t||^2 + 1/(2 eta) ||w - w_epoch||^2</c>, i.e. a backward-Euler step on the proximal gradient
    /// <c>mu (w - w_t)</c>, stable for any mu. The pulled weights are written back into the bound model, so the next
    /// epoch continues from them. With <paramref name="proximalMu"/> = 0 training is exactly FedAvg's. Optimizers
    /// without a fixed positive step size (for example Adafactor's relative step) are rejected for FedProx.</para>
    /// </remarks>
    private IFullModel<T, TInput, TOutput> TrainLocalModel(
        IFullModel<T, TInput, TOutput> localModel,
        FederatedClientDataset<TInput, TOutput> dataset,
        int localEpochs,
        Vector<T> proximalAnchor,
        double proximalMu)
    {
        var localOptimizer = CreateOptimizerForModel(localModel);
        if (localOptimizer is AiDotNet.Optimizers.OptimizerBase<T, TInput, TOutput> optimizerBase)
        {
            optimizerBase.WarmStartFromBoundModel = true;
        }

        if (proximalMu <= 0.0 || localEpochs <= 0)
        {
            ConfigureLocalOptimizer(localOptimizer, localEpochs);
            var inputData = CreateLocalOptimizationInputData(dataset, localModel);
            OptimizationResult<T, TInput, TOutput> localResult = localOptimizer.Optimize(inputData);
            return localResult.BestSolution ?? localModel;
        }

        ConfigureLocalOptimizer(localOptimizer, 1);
        double learningRate = ResolveProximalStepSize(localOptimizer);
        var shrink = NumOps.FromDouble(1.0 / (1.0 + learningRate * proximalMu));
        var boundParameters = InterfaceGuard.Parameterizable(localModel);

        for (int epoch = 0; epoch < localEpochs; epoch++)
        {
            var epochResult = localOptimizer.Optimize(CreateLocalOptimizationInputData(dataset, localModel));
            var trained = epochResult.BestSolution ?? localModel;
            var trainedParameters = InterfaceGuard.Parameterizable(trained).GetParameters();
            if (trainedParameters.Length != proximalAnchor.Length)
            {
                throw new InvalidOperationException(
                    $"FedProx: local model has {trainedParameters.Length} parameters but the global model has {proximalAnchor.Length}.");
            }

            // Closed-form proximal step toward the round's global weights, written into the bound model so the
            // next local epoch continues from the pulled weights.
            var pulled = (Vector<T>)Engine.Add(proximalAnchor, Engine.Multiply(Engine.Subtract(trainedParameters, proximalAnchor), shrink));
            boundParameters.SetParameters(pulled);
        }

        return localModel;
    }

    /// <summary>
    /// The fixed step size eta used by the FedProx proximal pull. Throws when the optimizer has no fixed positive
    /// step size, rather than silently skipping the proximal term.
    /// </summary>
    private static double ResolveProximalStepSize(IOptimizer<T, TInput, TOutput> optimizer)
    {
        var options = optimizer.GetOptions();
        if (options is AdafactorOptimizerOptions<T, TInput, TOutput> { UseRelativeStepSize: true })
        {
            throw new InvalidOperationException(
                "FedProx needs a fixed step size for its proximal step, but the configured Adafactor optimizer uses a " +
                "relative step size. Set UseRelativeStepSize = false and a positive InitialLearningRate, or use another optimizer.");
        }

        double learningRate = AiDotNet.Optimizers.OptimizerBase<T, TInput, TOutput>.InitialLearningRateOf(optimizer);
        if (double.IsNaN(learningRate) || double.IsInfinity(learningRate) || learningRate <= 0.0)
        {
            throw new InvalidOperationException(
                $"FedProx needs a positive, finite InitialLearningRate for its proximal step; the configured optimizer has {learningRate}.");
        }

        return learningRate;
    }

    /// <summary>
    /// The FedProx proximal coefficient mu for the configured aggregation strategy (0 for every other strategy).
    /// </summary>
    private double ResolveProximalMu()
    {
        var aggregator = GetAggregationStrategyOrThrow();
        double mu;
        if (aggregator is AiDotNet.FederatedLearning.Aggregators.FedProxFullModelAggregationStrategy<T, TInput, TOutput> fedProx)
        {
            mu = fedProx.GetMu();
        }
        else
        {
            mu = string.Equals(aggregator.GetStrategyName(), "FedProx", StringComparison.OrdinalIgnoreCase)
                ? _federatedLearningOptions?.ProximalMu ?? 0.0
                : 0.0;
        }

        if (double.IsNaN(mu) || double.IsInfinity(mu) || mu < 0.0)
        {
            throw new InvalidOperationException($"FedProx ProximalMu must be finite and non-negative; got {mu}.");
        }

        return mu;
    }

    // The schedule of the configured optimizer, and the copy of it that the clients share and advance.
    private AiDotNet.LearningRateSchedulers.ILearningRateScheduler? _configuredSchedule;
    private AiDotNet.LearningRateSchedulers.ILearningRateScheduler? _clientSchedule;

    /// <summary>
    /// The options of one client's optimizer: a copy, because the local epochs, the learning rate and the progress of the
    /// schedule belong to the federated run. The configured options stay as given, for whatever trains with them next.
    /// </summary>
    /// <remarks>A custom schedule cannot be copied, so the clients advance the configured one.</remarks>
    private OptimizationAlgorithmOptions<T, TInput, TOutput> CopyOptionsForClient()
    {
        var options = _optimizerPrototype.GetOptions().CopyForRun();
        options.ModelCache = options.ModelCache.CreateEmptyCopy();
        options.ModelCacheSuppliedByCaller = false;
        if (options is GradientBasedOptimizerOptions<T, TInput, TOutput> { LearningRateScheduler: { } schedule } gradientOptions)
        {
            if (!ReferenceEquals(schedule, _configuredSchedule))
            {
                _configuredSchedule = schedule;
                _clientSchedule = AiDotNet.LearningRateSchedulers.LearningRateSchedulerCheckpointFactory.TryCopy(schedule);
            }

            gradientOptions.LearningRateScheduler = _clientSchedule ?? schedule;
        }

        return options;
    }

    private IOptimizer<T, TInput, TOutput> CreateOptimizerForModel(IFullModel<T, TInput, TOutput> model)
    {
        var optimizerType = _optimizerPrototype.GetType();
        var options = CopyOptionsForClient();

        IOptimizer<T, TInput, TOutput> WithBuildSettings(IOptimizer<T, TInput, TOutput> created)
        {
            AiDotNet.Optimizers.OptimizerBase<T, TInput, TOutput>.CopyBuildSettings(_optimizerPrototype, created);
            return created;
        }

        // Remaining parameters must all be optional (e.g. a trailing "IEngine? engine = null"); Type.Missing makes
        // reflection use each one's declared default.
        static bool RestOptional(System.Reflection.ParameterInfo[] parameters, int from)
        {
            for (int i = from; i < parameters.Length; i++)
            {
                if (!parameters[i].IsOptional)
                {
                    return false;
                }
            }

            return true;
        }

        static object?[] Arguments(System.Reflection.ParameterInfo[] parameters, params object?[] leading)
        {
            var args = new object?[parameters.Length];
            for (int i = 0; i < args.Length; i++)
            {
                args[i] = i < leading.Length ? leading[i] : Type.Missing;
            }

            return args;
        }

        var constructors = optimizerType.GetConstructors();

        // (model, options, optional...)
        foreach (var ctor in constructors.OrderBy(c => c.GetParameters().Length))
        {
            var parameters = ctor.GetParameters();
            if (parameters.Length >= 2 &&
                parameters[0].ParameterType.IsInstanceOfType(model) &&
                parameters[1].ParameterType.IsInstanceOfType(options) &&
                RestOptional(parameters, 2))
            {
                return WithBuildSettings((IOptimizer<T, TInput, TOutput>)ctor.Invoke(Arguments(parameters, model, options)));
            }
        }

        // (model, optional...)
        foreach (var ctor in constructors.OrderBy(c => c.GetParameters().Length))
        {
            var parameters = ctor.GetParameters();
            if (parameters.Length >= 1 &&
                parameters[0].ParameterType.IsInstanceOfType(model) &&
                RestOptional(parameters, 1))
            {
                return WithBuildSettings((IOptimizer<T, TInput, TOutput>)ctor.Invoke(Arguments(parameters, model)));
            }
        }

        throw new InvalidOperationException(
            $"Unable to construct optimizer of type '{optimizerType.FullName}' for model '{model.GetType().FullName}'. " +
            "Expected a constructor like (IFullModel<...> model, <Options> options) or (IFullModel<...> model).");
    }

    private void ConfigureLocalOptimizer(IOptimizer<T, TInput, TOutput> optimizer, int localEpochs)
    {
        var options = optimizer.GetOptions();
        options.MaxIterations = localEpochs;
        options.UseEarlyStopping = false;
        if (_learningRateOverride.HasValue)
        {
            if (optimizer is AiDotNet.Optimizers.OptimizerBase<T, TInput, TOutput> known) known.InitialLearningRateOverride = _learningRateOverride.Value;
            else options.InitialLearningRate = _learningRateOverride.Value;
        }
    }

    private OptimizationInputData<T, TInput, TOutput> CreateLocalOptimizationInputData(
        FederatedClientDataset<TInput, TOutput> dataset,
        IFullModel<T, TInput, TOutput> globalModel)
    {
        var input = OptimizerHelper<T, TInput, TOutput>.CreateOptimizationInputData(
            dataset.Features, dataset.Labels,
            dataset.Features, dataset.Labels,
            dataset.Features, dataset.Labels);

        input.InitialSolution = globalModel;
        return input;
    }

    private double ComputeL2Distance(Vector<T> a, Vector<T> b)
    {
        return NumOps.ToDouble(VectorHelper.EuclideanDistance(a, b));
    }

    private static IFullModel<T, TInput, TOutput> CloneModelByParameters(IFullModel<T, TInput, TOutput> model)
    {
        // Prefer parameter-based cloning to avoid relying on model-specific serialization in DeepCopy().
        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();
        return InterfaceGuard.Parameterizable(model).WithParameters(parameters);
    }
}

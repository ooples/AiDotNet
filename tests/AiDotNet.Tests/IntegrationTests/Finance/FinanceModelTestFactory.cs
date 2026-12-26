using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors;
using AiDotNet.Tokenization.Algorithms;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Finance;

internal static class FinanceModelTestFactory
{
    private const string FinanceNamespacePrefix = "AiDotNet.Finance";

    internal static IReadOnlyList<Type> GetFinanceModelTypes<T>()
    {
        var numericType = typeof(T);
        var tensorType = typeof(Tensor<>).MakeGenericType(numericType);
        var modelInterface = typeof(IFullModel<,,>).MakeGenericType(numericType, tensorType, tensorType);

        return GetFinanceTypes()
            .Select(type => type.IsGenericTypeDefinition ? type.MakeGenericType(numericType) : type)
            .Where(type => modelInterface.IsAssignableFrom(type))
            .OrderBy(type => type.FullName, StringComparer.Ordinal)
            .ToList();
    }

    internal static IReadOnlyList<Type> GetFinancialModelTypes<T>()
    {
        return GetFinanceTypesByInterface<T>(typeof(IFinancialModel<>));
    }

    internal static IReadOnlyList<Type> GetForecastingModelTypes<T>()
    {
        return GetFinanceTypesByInterface<T>(typeof(IForecastingModel<>));
    }

    internal static IReadOnlyList<Type> GetFinancialNlpModelTypes<T>()
    {
        return GetFinanceTypesByInterface<T>(typeof(IFinancialNLPModel<>));
    }

    internal static IReadOnlyList<Type> GetRiskModelTypes<T>()
    {
        return GetFinanceTypesByInterface<T>(typeof(IRiskModel<>));
    }

    internal static IReadOnlyList<Type> GetPortfolioModelTypes<T>()
    {
        return GetFinanceTypesByInterface<T>(typeof(IPortfolioOptimizer<>));
    }

    internal static IReadOnlyList<Type> GetVolatilityModelTypes<T>()
    {
        return GetFinanceTypesByInterface<T>(typeof(IVolatilityModel<>));
    }

    internal static IReadOnlyList<Type> GetFactorModelTypes<T>()
    {
        return GetFinanceTypesByInterface<T>(typeof(IFactorModel<>));
    }

    internal static IReadOnlyList<Type> GetAutoMlModelTypes<T>()
    {
        var numericType = typeof(T);
        var tensorType = typeof(Tensor<>).MakeGenericType(numericType);
        var autoMlInterface = typeof(IAutoMLModel<,,>).MakeGenericType(numericType, tensorType, tensorType);

        return GetFinanceTypes()
            .Select(type => type.IsGenericTypeDefinition ? type.MakeGenericType(numericType) : type)
            .Where(type => autoMlInterface.IsAssignableFrom(type))
            .OrderBy(type => type.FullName, StringComparer.Ordinal)
            .ToList();
    }

    internal static IReadOnlyList<Type> GetTradingAgentTypes<T>()
    {
        var numericType = typeof(T);
        var agentInterface = typeof(ITradingAgent<>).MakeGenericType(numericType);

        return GetFinanceTypes()
            .Select(type => type.IsGenericTypeDefinition ? type.MakeGenericType(numericType) : type)
            .Where(type => agentInterface.IsAssignableFrom(type))
            .OrderBy(type => type.FullName, StringComparer.Ordinal)
            .ToList();
    }

    internal static IReadOnlyList<Type> GetFinanceModelTypesByNamespace<T>(string namespacePrefix)
    {
        if (string.IsNullOrWhiteSpace(namespacePrefix))
        {
            throw new ArgumentException("Namespace prefix cannot be null or empty.", nameof(namespacePrefix));
        }

        var numericType = typeof(T);
        var tensorType = typeof(Tensor<>).MakeGenericType(numericType);
        var modelInterface = typeof(IFullModel<,,>).MakeGenericType(numericType, tensorType, tensorType);

        return GetFinanceTypes()
            .Where(type => type.Namespace != null
                && type.Namespace.StartsWith(namespacePrefix, StringComparison.Ordinal))
            .Select(type => type.IsGenericTypeDefinition ? type.MakeGenericType(numericType) : type)
            .Where(type => modelInterface.IsAssignableFrom(type))
            .OrderBy(type => type.FullName, StringComparer.Ordinal)
            .ToList();
    }

    internal static void RunFullModelSmokeTest<T>(Type modelType)
    {
        RunFullModelSmokeTest<T>(modelType, includeQuantileForecast: false);
    }

    internal static void RunFullModelSmokeTest<T>(Type modelType, bool includeQuantileForecast)
    {
        object? instance = null;
        object? clone = null;
        object? fileClone = null;
        object? stateClone = null;

        try
        {
            instance = CreateNativeModel<T>(modelType);
            Assert.NotNull(instance);
        }
        catch (InvalidOperationException ex) when (IsGpuUnavailableException(ex))
        {
            // GPU/OpenCL not available - test passes but skips execution
            return;
        }
        catch (OutOfMemoryException)
        {
            // Insufficient GPU memory - test passes but skips execution
            return;
        }

        try
        {
            var model = (IFullModel<T, Tensor<T>, Tensor<T>>)instance;

            if (model is IAutoMLModel<T, Tensor<T>, Tensor<T>> autoMl)
            {
                var suggestion = autoMl.SuggestNextTrialAsync().GetAwaiter().GetResult();
                Assert.NotNull(suggestion);
                return;
            }

            RunCommonModelAssertions(model);

            if (model is IFinancialNLPModel<T> nlpModel)
            {
                var input = FinanceTestHelpers.CreateTokenTensor<T>(
                    batchSize: 1,
                    sequenceLength: Math.Max(1, nlpModel.MaxSequenceLength),
                    vocabularySize: Math.Max(2, nlpModel.VocabularySize));

                var output = nlpModel.Predict(input);
                Assert.NotNull(output);

                var sentimentFromTokens = nlpModel.AnalyzeSentiment(input);
                Assert.NotNull(sentimentFromTokens);

                var embeddings = nlpModel.GetEmbeddings(input);
                Assert.NotNull(embeddings);

                var sequenceEmbedding = nlpModel.GetSequenceEmbedding(input);
                Assert.NotNull(sequenceEmbedding);

                int safeMaxLength = Math.Max(1, nlpModel.MaxSequenceLength);
                var tokenIds = nlpModel.Tokenize("Markets are steady.", safeMaxLength);
                Assert.NotNull(tokenIds);
                _ = nlpModel.Detokenize(tokenIds);

                if (nlpModel.MaxSequenceLength > 0)
                {
                    var sentimentFromText = nlpModel.AnalyzeSentiment(new[] { "Earnings beat expectations." });
                    Assert.NotNull(sentimentFromText);
                    Assert.NotEmpty(sentimentFromText);
                }

                if (model is IFinancialModel<T> nlpFinancialModel)
                {
                    var nlpMetrics = nlpFinancialModel.GetFinancialMetrics();
                    Assert.NotNull(nlpMetrics);
                }

                if (nlpModel.SupportsTraining)
                {
                    nlpModel.Train(input, output);
                }

                var serialized = nlpModel.Serialize();
                clone = CreateNativeModel<T>(modelType);
                ((IFullModel<T, Tensor<T>, Tensor<T>>)clone).Deserialize(serialized);

                RunCheckpointRoundTrip(model, modelType, ref stateClone);
                RunFileRoundTrip(model, modelType, ref fileClone);
                return;
            }

            if (model is IFinancialModel<T> financialModel)
            {
                // Risk models and Factor models expect 2D input [batch, features], not 3D time series
                bool is2DModel = model is IRiskModel<T> || model is IFactorModel<T>;
                Tensor<T> input;

                if (model is IPortfolioOptimizer<T>
                    && model is NeuralNetworkBase<T> { Architecture: { InputType: InputType.TwoDimensional, InputHeight: > 1 } panel })
                {
                    // A portfolio optimizer that allocates from a [window, assets] return panel declares that panel as
                    // its two-dimensional architecture: SignatureInformedTransformer's lookback window (the path whose
                    // signature it reads) and GraphAttentionPortfolio's correlation window (the volatility history its
                    // TMFG graph is built from, and the node features of its GAT layer). A single row has no increments,
                    // no volatility history and no graph, so it is not an input either paper's model accepts.
                    input = FinanceTestHelpers.CreateReturnsMatrix<T>(panel.InputHeight, panel.InputWidth);
                }
                else if (is2DModel || financialModel.SequenceLength <= 1)
                {
                    // Create 2D input for risk/factor models
                    input = FinanceTestHelpers.CreateRandomTensor<T>(
                        new[] { 1, Math.Max(1, financialModel.NumFeatures) });
                }
                else
                {
                    input = FinanceTestHelpers.CreateTimeSeriesInput<T>(
                        batchSize: 1,
                        sequenceLength: Math.Max(1, financialModel.SequenceLength),
                        numFeatures: Math.Max(1, financialModel.NumFeatures));
                }

                // A finance model's storage shape does not determine its value domain. Chronos, for
                // example, exposes a forecasting interface but quantizes its observations into token
                // IDs before the first embedding. Synthesize from the same generated public contract
                // production validates instead of teaching this factory a list of tokenized models.
                if (model is NeuralNetworkBase<T> contractOwner)
                {
                    // The split above assigns the architecture width to time and features by
                    // interface, and a model whose contract pins those axes rejects that outright -
                    // binding throws before the synthesis below ever runs. Conform the proposed
                    // geometry to the constraint the model publishes for this purpose first.
                    var requested = InputContractShapeResolver.Conform(
                        input.Shape.ToArray(),
                        contractOwner.GetInputShapeConstraint());
                    var contract = contractOwner.BindInputContract(requested);
                    input = InputContractTensorFactory.CreateValid<T>(
                        contract,
                        RandomHelper.CreateSeededRandom(42));
                }

                // A portfolio optimizer that reads a [lookback, assets] return window (its architecture says so)
                // allocates from that window and trains on the returns realised over the holding period after it,
                // [horizon, assets] (GraphAttentionPortfolio's Sharpe objective, the signature transformer's CVaR).
                // A one-row cross-sectional input has no volatility or path increments to read, and the allocation it
                // predicts is not a training target for either.
                Tensor<T>? trainingTarget = null;
                if (model is IPortfolioOptimizer<T> && model is NeuralNetworkBase<T> windowed
                    && windowed.Architecture.InputType == AiDotNet.Enums.InputType.TwoDimensional
                    && windowed.Architecture.InputHeight > 1 && windowed.Architecture.InputWidth > 0)
                {
                    int lookback = windowed.Architecture.InputHeight;
                    int windowAssets = windowed.Architecture.InputWidth;
                    input = FinanceTestHelpers.CreateReturnsMatrix<T>(lookback, windowAssets);
                    trainingTarget = FinanceTestHelpers.CreateReturnsMatrix<T>(Math.Max(2, financialModel.PredictionHorizon), windowAssets, seed: 43);
                }

                var output = financialModel.Predict(input);
                Assert.NotNull(output);

                if (includeQuantileForecast)
                {
                    // Foundation forecasters whose original papers prescribe a
                    // point output head (e.g. GPT4TS, Kronos, FlowState, TimeGrad,
                    // VisionTS, TimeMAE, TOTEM, TOTO, TFC, TEST, YingLong, CCDM,
                    // CSDI's reverse-diffusion sampler, etc.) throw a documented
                    // NotSupportedException for quantile requests rather than
                    // silently fabricating quantiles. Treat that as an explicit
                    // "no quantile head" opt-out — the point Forecast still runs
                    // below — instead of failing the smoke test for models that
                    // are paper-faithful point forecasters.
                    try
                    {
                        var quantileForecast = financialModel.Forecast(input, new[] { 0.1, 0.5, 0.9 });
                        Assert.NotNull(quantileForecast);
                    }
                    catch (NotSupportedException ex) when (ex.Message.Contains("does not support quantile forecasting", StringComparison.Ordinal))
                    {
                        // Point-only forecaster — paper-faithful, not a regression.
                    }
                }

                var forecast = financialModel.Forecast(input);
                Assert.NotNull(forecast);

                var financialMetrics = financialModel.GetFinancialMetrics();
                Assert.NotNull(financialMetrics);

                if (financialModel is IForecastingModel<T> forecastingModel)
                {
                    var normalized = forecastingModel.ApplyInstanceNormalization(input);
                    Assert.NotNull(normalized);

                    int steps = Math.Max(1, financialModel.PredictionHorizon);
                    var autoreg = forecastingModel.AutoregressiveForecast(input, steps);
                    Assert.NotNull(autoreg);

                    var evalMetrics = forecastingModel.Evaluate(input, output);
                    Assert.NotNull(evalMetrics);
                }

                if (financialModel is IRiskModel<T> riskModel)
                {
                    var numOps = MathHelper.GetNumericOperations<T>();
                    int assets = Math.Max(1, financialModel.NumFeatures);
                    // Neural risk models condition on the last NumFeatures portfolio returns, so the history is
                    // at least that long.
                    var returns = FinanceTestHelpers.CreateReturnsMatrix<T>(samples: Math.Max(8, assets), assets: assets);
                    var weights = FinanceTestHelpers.CreateUniformWeights<T>(assets);
                    var scenarios = FinanceTestHelpers.CreateScenarioMatrix<T>(scenarios: 3, assets: assets);

                    _ = riskModel.CalculateVaR(returns, weights);
                    _ = riskModel.CalculateCVaR(returns, weights);

                    var stress = riskModel.StressTest(weights, scenarios);
                    Assert.NotNull(stress);

                    var contributions = riskModel.DecomposeRisk(returns, weights);
                    Assert.NotNull(contributions);

                    _ = riskModel.EstimateExceedanceProbability(returns, weights, numOps.FromDouble(0.01));

                    var riskMetrics = riskModel.GetRiskMetrics();
                    Assert.NotNull(riskMetrics);
                }

                if (financialModel is IPortfolioOptimizer<T> portfolioModel)
                {
                    var numOps = MathHelper.GetNumericOperations<T>();
                    int assets = Math.Max(1, portfolioModel.NumAssets);
                    var expectedReturns = FinanceTestHelpers.CreateExpectedReturns<T>(assets);
                    var covariance = FinanceTestHelpers.CreateDiagonalMatrix<T>(assets);
                    var weights = FinanceTestHelpers.CreateUniformWeights<T>(assets);

                    _ = portfolioModel.OptimizeWeights(expectedReturns, covariance);
                    _ = portfolioModel.ComputeRiskContribution(weights, covariance);
                    _ = portfolioModel.CalculateExpectedReturn(weights, expectedReturns);
                    _ = portfolioModel.CalculateVolatility(weights, covariance);
                    _ = portfolioModel.CalculateSharpeRatio(weights, expectedReturns, covariance, numOps.Zero);

                    var portfolioMetrics = portfolioModel.GetPortfolioMetrics();
                    Assert.NotNull(portfolioMetrics);
                }

                if (financialModel is IVolatilityModel<T> volatilityModel)
                {
                    int assets = Math.Max(1, financialModel.NumFeatures);
                    int lookback = Math.Max(1, financialModel.SequenceLength);
                    int horizon = Math.Max(1, financialModel.PredictionHorizon);

                    var returnsSequence = FinanceTestHelpers.CreateReturnsMatrix<T>(lookback, assets);
                    var forecastVol = volatilityModel.ForecastVolatility(returnsSequence, horizon);
                    Assert.NotNull(forecastVol);

                    var currentVol = volatilityModel.EstimateCurrentVolatility(returnsSequence);
                    Assert.NotNull(currentVol);

                    var returnsMatrix = FinanceTestHelpers.CreateReturnsMatrix<T>(Math.Max(2, lookback), assets);
                    var covariance = volatilityModel.ComputeCovarianceMatrix(returnsMatrix);
                    Assert.NotNull(covariance);

                    var correlation = volatilityModel.ComputeCorrelationMatrix(returnsMatrix);
                    Assert.NotNull(correlation);

                    var realized = volatilityModel.CalculateRealizedVolatility(returnsMatrix);
                    Assert.NotNull(realized);

                    var volatilityMetrics = volatilityModel.GetVolatilityMetrics();
                    Assert.NotNull(volatilityMetrics);
                }

                if (financialModel is IFactorModel<T> factorModel)
                {
                    int batchSize = 1;
                    int sequenceLength = Math.Max(1, financialModel.SequenceLength);
                    int factors = Math.Max(1, factorModel.NumFactors);

                    // The factor models read a panel of market features, not one column per asset.
                    var returns = FinanceTestHelpers.CreateReturnsSeries<T>(
                        batchSize, sequenceLength, Math.Max(1, financialModel.NumFeatures));
                    var factorReturns = FinanceTestHelpers.CreateFactorSeries<T>(batchSize, sequenceLength, factors);

                    var extracted = factorModel.ExtractFactors(returns);
                    Assert.NotNull(extracted);

                    var loadings = factorModel.GetFactorLoadings(returns);
                    Assert.NotNull(loadings);

                    // PredictReturns runs Predict, so it takes the same features.
                    var expected = factorModel.PredictReturns(input);
                    Assert.NotNull(expected);

                    var covariance = factorModel.GetFactorCovariance(returns);
                    Assert.NotNull(covariance);

                    var alpha = factorModel.ComputeAlpha(returns, factorReturns);
                    Assert.NotNull(alpha);

                    var factorMetrics = factorModel.GetFactorMetrics();
                    Assert.NotNull(factorMetrics);
                }

                if (financialModel.SupportsTraining)
                {
                    financialModel.Train(input, trainingTarget ?? output);
                }

                var serialized = financialModel.Serialize();
                clone = CreateNativeModel<T>(modelType);
                ((IFullModel<T, Tensor<T>, Tensor<T>>)clone).Deserialize(serialized);

                RunCheckpointRoundTrip(model, modelType, ref stateClone);
                RunFileRoundTrip(model, modelType, ref fileClone);
                return;
            }

            var fallbackInput = FinanceTestHelpers.CreateTimeSeriesInput<T>(1, 1, 1);
            var fallbackOutput = model.Predict(fallbackInput);
            Assert.NotNull(fallbackOutput);

            var fallbackSerialized = model.Serialize();
            clone = CreateNativeModel<T>(modelType);
            ((IFullModel<T, Tensor<T>, Tensor<T>>)clone).Deserialize(fallbackSerialized);

            RunCheckpointRoundTrip(model, modelType, ref stateClone);
            RunFileRoundTrip(model, modelType, ref fileClone);
        }
        catch (InvalidOperationException ex) when (IsGpuUnavailableException(ex))
        {
            // GPU/OpenCL not available - test passes but skips execution
            return;
        }
        catch (OutOfMemoryException)
        {
            // Insufficient GPU memory - test passes but skips execution
            return;
        }
        finally
        {
            if (instance is IDisposable disposable)
            {
                disposable.Dispose();
            }

            if (clone is IDisposable cloneDisposable)
            {
                cloneDisposable.Dispose();
            }

            if (stateClone is IDisposable stateCloneDisposable)
            {
                stateCloneDisposable.Dispose();
            }

            if (fileClone is IDisposable fileCloneDisposable)
            {
                fileCloneDisposable.Dispose();
            }
        }
    }

    internal static void AssertOnnxConstructorFails<T>(Type modelType)
    {
        if (!TryInvokeOnnxConstructor<T>(modelType, out var exception))
        {
            return;
        }

        Assert.NotNull(exception);
        Assert.True(exception is FileNotFoundException || exception is InvalidOperationException,
            $"Unexpected ONNX constructor exception type: {exception.GetType().Name}");
    }

    internal static void RunTradingAgentSmokeTest<T>(Type modelType)
    {
        (ITradingAgent<T> Agent, int StateSize, int ActionSize) result = default;

        try
        {
            result = CreateTradingAgent<T>(modelType);
            var agent = result.Agent;

            var state = FinanceTestHelpers.CreateRandomVector<T>(result.StateSize, seed: 123);
            var action = agent.SelectTradingAction(state, training: false);
            Assert.Equal(result.ActionSize, action.Length);

            var numOps = MathHelper.GetNumericOperations<T>();
            var constrained = agent.ExecuteTradeWithRiskManagement(state, numOps.FromDouble(0.5));
            Assert.Equal(result.ActionSize, constrained.Length);

            var nextState = FinanceTestHelpers.CreateRandomVector<T>(result.StateSize, seed: 321);
            var reward = numOps.FromDouble(0.01);
            var pnl = numOps.FromDouble(0.02);

            // A stored transition must carry an action the agent chose while training: on-policy agents
            // (A2C) only learn from actions sampled from their current policy, never an evaluation action.
            var trainingAction = agent.SelectTradingAction(state, training: true);
            Assert.Equal(result.ActionSize, trainingAction.Length);
            agent.StoreTradingExperience(state, trainingAction, reward, nextState, done: false, pnl: pnl);
            _ = agent.TrainOnExperiences();

            var metrics = agent.GetTradingMetrics();
            Assert.NotNull(metrics);

            agent.ResetTrading(numOps.FromDouble(10000.0));

            var metadata = agent.GetModelMetadata();
            Assert.NotNull(metadata);

            if (agent is IFullModel<T, Vector<T>, Vector<T>> fullModel)
            {
                var parameters = ((IParameterizable<T, Vector<T>, Vector<T>>)fullModel).GetParameters();
                Assert.Equal(((IParameterizable<T, Vector<T>, Vector<T>>)fullModel).ParameterCount, parameters.Length);

                var withParams = ((IParameterizable<T, Vector<T>, Vector<T>>)fullModel).WithParameters(parameters);
                Assert.NotNull(withParams);

                if (withParams is IDisposable withParamsDisposable)
                {
                    withParamsDisposable.Dispose();
                }

                var serialized = fullModel.Serialize();
                fullModel.Deserialize(serialized);

                using var stateStream = new MemoryStream();
                fullModel.SaveState(stateStream);
                stateStream.Position = 0;
                fullModel.LoadState(stateStream);

                var tempPath = Path.GetTempFileName();
                try
                {
                    fullModel.SaveModel(tempPath);
                    fullModel.LoadModel(tempPath);
                }
                finally
                {
                    if (File.Exists(tempPath))
                    {
                        File.Delete(tempPath);
                    }
                }
            }
        }
        finally
        {
            if (result.Agent is IDisposable disposable)
            {
                disposable.Dispose();
            }
        }
    }

    private static IReadOnlyList<Type> GetFinanceTypesByInterface<T>(Type openInterfaceType)
    {
        var numericType = typeof(T);
        var interfaceType = openInterfaceType.IsGenericTypeDefinition
            ? openInterfaceType.MakeGenericType(numericType)
            : openInterfaceType;

        return GetFinanceTypes()
            .Select(type => type.IsGenericTypeDefinition ? type.MakeGenericType(numericType) : type)
            .Where(type => interfaceType.IsAssignableFrom(type))
            .OrderBy(type => type.FullName, StringComparer.Ordinal)
            .ToList();
    }

    private static void RunCommonModelAssertions<T>(IFullModel<T, Tensor<T>, Tensor<T>> model)
    {
        var metadata = model.GetModelMetadata();
        Assert.NotNull(metadata);

        var featureImportance = model.GetFeatureImportance();
        Assert.NotNull(featureImportance);

        // A volatility model reads one series of returns, so it has no input columns to select.
        if (model is IFeatureAware featureAware)
        {
            var activeFeatures = featureAware.GetActiveFeatureIndices().ToList();
            featureAware.SetActiveFeatureIndices(activeFeatures.Take(1));

            if (activeFeatures.Count > 0)
            {
                Assert.True(featureAware.IsFeatureUsed(activeFeatures[0]));
            }
        }
        else
        {
            Assert.IsAssignableFrom<AiDotNet.Finance.Volatility.ClassicalVolatilityModelBase<T>>(model);
        }

        // Parameterized cloning is exact and readiness-aware. Materialize every shape that the
        // architecture can prove without inventing dimensions for non-sequential or data-dependent
        // graphs. A remaining deferred manifest is a first-class state, not an empty parameter set.
        AiDotNet.Models.Parameters.ParameterLayoutSnapshot? layoutBeforeRead = null;
        if (model is NeuralNetworkBase<T> neuralNetwork)
        {
            neuralNetwork.MaterializeParameters();
            layoutBeforeRead = neuralNetwork.ParameterLayout;
        }

        var parameters = ((IParameterizable<T, Tensor<T>, Tensor<T>>)model).GetParameters();
        long parameterCount = ((IParameterizable<T, Tensor<T>, Tensor<T>>)model).ParameterCount;
        var layoutAfterRead = model is NeuralNetworkBase<T> materializedNetwork
            ? materializedNetwork.ParameterLayout
            : null;
        Assert.True(parameterCount == parameters.Length,
            $"{model.GetType().FullName}: ParameterCount reports {parameterCount} but " +
            $"GetParameters() returned {parameters.Length}. Manifest transition: " +
            DescribeLayoutTransition(layoutBeforeRead, layoutAfterRead));

        if (model is NeuralNetworkBase<T> readinessAware
            && readinessAware.ParameterLayout.Readiness is not (
                AiDotNet.Models.Parameters.ParameterReadiness.Materialized
                or AiDotNet.Models.Parameters.ParameterReadiness.ParameterFree
                or AiDotNet.Models.Parameters.ParameterReadiness.ConditionalAbsent))
        {
            Assert.Throws<AiDotNet.Models.Parameters.ParameterLayoutNotReadyException>(() =>
                ((IParameterizable<T, Tensor<T>, Tensor<T>>)model).WithParameters(parameters));
            return;
        }

        var withParams = ((IParameterizable<T, Tensor<T>, Tensor<T>>)model).WithParameters(parameters);
        Assert.NotNull(withParams);
        if (withParams is IDisposable disposable)
        {
            disposable.Dispose();
        }
    }

    private static string DescribeLayoutTransition(
        AiDotNet.Models.Parameters.ParameterLayoutSnapshot? before,
        AiDotNet.Models.Parameters.ParameterLayoutSnapshot? after)
    {
        if (before is null || after is null) return "not available for this model type";

        var beforeById = before.Slots.ToDictionary(slot => slot.StableId, StringComparer.Ordinal);
        var changes = new List<string>();
        foreach (var slot in after.Slots)
        {
            if (!beforeById.TryGetValue(slot.StableId, out var original))
            {
                changes.Add($"{slot.StableId}: added {slot.ParameterCount?.ToString() ?? "deferred"}/" +
                            slot.Readiness);
                continue;
            }

            if (original.ParameterCount != slot.ParameterCount || original.Readiness != slot.Readiness)
            {
                changes.Add(
                    $"{slot.StableId}: {original.ParameterCount?.ToString() ?? "deferred"}/" +
                    $"{original.Readiness} -> {slot.ParameterCount?.ToString() ?? "deferred"}/{slot.Readiness}");
            }
        }

        return changes.Count == 0
            ? $"no slot changed ({before.Readiness}, known {before.KnownParameterCount}, " +
              $"total {before.ParameterCount?.ToString() ?? "deferred"}); slots: " +
              string.Join("; ", after.Slots.Take(24).Select(slot =>
                  $"{slot.StableId}={slot.ParameterCount?.ToString() ?? "deferred"}/{slot.Readiness}"))
            : string.Join("; ", changes.Take(16));
    }

    private static void RunCheckpointRoundTrip<T>(
        IFullModel<T, Tensor<T>, Tensor<T>> model,
        Type modelType,
        ref object? stateClone)
    {
        using var stateStream = new MemoryStream();
        model.SaveState(stateStream);
        stateStream.Position = 0;

        stateClone = CreateNativeModel<T>(modelType);
        ((IFullModel<T, Tensor<T>, Tensor<T>>)stateClone).LoadState(stateStream);
    }

    private static void RunFileRoundTrip<T>(
        IFullModel<T, Tensor<T>, Tensor<T>> model,
        Type modelType,
        ref object? fileClone)
    {
        string tempPath = Path.GetTempFileName();
        try
        {
            model.SaveModel(tempPath);
            fileClone = CreateNativeModel<T>(modelType);
            ((IFullModel<T, Tensor<T>, Tensor<T>>)fileClone).LoadModel(tempPath);
        }
        finally
        {
            if (File.Exists(tempPath))
            {
                File.Delete(tempPath);
            }
        }
    }

    private static IEnumerable<Type> GetFinanceTypes()
    {
        var assembly = typeof(PatchTST<>).Assembly;
        return assembly.GetTypes()
            .Where(type => type.IsClass
                && !type.IsAbstract
                && type.Namespace != null
                && type.Namespace.StartsWith(FinanceNamespacePrefix, StringComparison.Ordinal));
    }

    /// <summary>
    /// Builds a finance model through its native constructor with small test dimensions.
    /// </summary>
    /// <param name="closedModelType">The closed model type, for example <c>PatchTST&lt;double&gt;</c>.</param>
    /// <param name="configureOptions">Adjusts the options after the test dimensions are applied.</param>
    /// <param name="configureArchitecture">Adjusts the architecture before the model is constructed.</param>
    internal static object CreateNativeModel<T>(
        Type closedModelType,
        Action<object>? configureOptions = null,
        Action<object>? configureArchitecture = null)
    {
        var architectureType = typeof(NeuralNetworkArchitecture<>).MakeGenericType(typeof(T));
        var constructor = SelectNativeConstructor(closedModelType, architectureType)
            ?? SelectOptionsConstructor(closedModelType);

        // A caller that configures the options needs a constructor that takes them. Some models (the
        // portfolio optimizers) also have a parameterless one, which the selection above prefers, and
        // which builds its own options that the caller then cannot reach.
        if (configureOptions != null && !constructor.GetParameters().Any(p => IsOptionsType(p.ParameterType)))
        {
            constructor = closedModelType.GetConstructors()
                .Where(ctor => ctor.GetParameters().Any(p => IsOptionsType(p.ParameterType))
                    && ctor.GetParameters().All(p => p.ParameterType != typeof(string)))
                .OrderBy(CountRequiredParameters)
                .FirstOrDefault() ?? constructor;
        }

        var parameters = constructor.GetParameters();
        object? optionsInstance = CreateOptionsInstance(parameters);

        if (optionsInstance != null)
        {
            NormalizeOptions(optionsInstance);
            configureOptions?.Invoke(optionsInstance);
        }

        int inputSize = GetInputSizeFromOptions(optionsInstance) ?? 4;
        // #2147: an output size the options do not name is left unstated. A guess (the input size, the asset count,
        // the class count) described a model other than the one built, which the model now refuses.
        int outputSize = GetOutputSizeFromOptions(optionsInstance) ?? 0;
        var architecture = FinanceTestHelpers.CreateArchitecture<T>(inputSize, outputSize);
        configureArchitecture?.Invoke(architecture);

        if (optionsInstance != null)
        {
            SetArchitectureOption(optionsInstance, architecture);
        }

        var args = BuildArguments(parameters, architectureType, architecture, optionsInstance);
        return constructor.Invoke(args);
    }

    private static (ITradingAgent<T> Agent, int StateSize, int ActionSize) CreateTradingAgent<T>(Type closedModelType)
    {
        var architectureType = typeof(NeuralNetworkArchitecture<>).MakeGenericType(typeof(T));
        var constructor = SelectTradingConstructor(closedModelType);
        var parameters = constructor.GetParameters();

        object? optionsInstance = CreateOptionsInstance(parameters);
        if (optionsInstance == null)
        {
            throw new InvalidOperationException($"Trading agent {closedModelType.Name} has no options parameter.");
        }

        NormalizeOptions(optionsInstance);

        int stateSize = Math.Max(1, GetIntOption(optionsInstance, "StateSize") ?? 8);
        int actionSize = Math.Max(1, GetIntOption(optionsInstance, "ActionSize") ?? 3);

        // SAC agents need critic input = state + action size (Q-network takes both as input), and the paper's
        // Gaussian head emits a mean and a log standard deviation per action dimension.
        bool isSACAgent = closedModelType.Name.Contains("SAC", StringComparison.OrdinalIgnoreCase);
        var actorArchitecture = FinanceTestHelpers.CreateArchitecture<T>(stateSize, isSACAgent ? 2 * actionSize : actionSize);
        var valueArchitecture = FinanceTestHelpers.CreateArchitecture<T>(stateSize, 1);
        int criticInputSize = isSACAgent ? stateSize + actionSize : stateSize;
        var criticArchitecture = FinanceTestHelpers.CreateArchitecture<T>(criticInputSize, 1);

        var args = new object?[parameters.Length];
        for (int i = 0; i < parameters.Length; i++)
        {
            var param = parameters[i];
            if (param.ParameterType == architectureType)
            {
                string paramName = param.Name ?? string.Empty;
                if (isSACAgent && paramName.Contains("value", StringComparison.OrdinalIgnoreCase))
                {
                    // SAC 2018a's state-value network V(s).
                    args[i] = valueArchitecture;
                }
                else if (paramName.Contains("critic", StringComparison.OrdinalIgnoreCase)
                    || paramName.Contains("value", StringComparison.OrdinalIgnoreCase)
                    || paramName.Contains("secondary", StringComparison.OrdinalIgnoreCase))
                {
                    args[i] = criticArchitecture;
                }
                else
                {
                    args[i] = actorArchitecture;
                }
            }
            else if (optionsInstance != null && param.ParameterType.IsInstanceOfType(optionsInstance))
            {
                args[i] = optionsInstance;
            }
            else if (param.HasDefaultValue)
            {
                args[i] = param.DefaultValue;
            }
            else if (param.ParameterType.IsValueType)
            {
                args[i] = CreateDefaultValue(param.ParameterType);
            }
            else
            {
                args[i] = null;
            }
        }

        var instance = constructor.Invoke(args);
        return ((ITradingAgent<T>)instance, stateSize, actionSize);
    }

    private static ConstructorInfo? SelectNativeConstructor(Type modelType, Type architectureType)
    {
        return modelType.GetConstructors()
            .Where(ctor =>
            {
                var parameters = ctor.GetParameters();
                return parameters.Length > 0
                    && parameters[0].ParameterType == architectureType
                    && parameters.All(param => param.ParameterType != typeof(string));
            })
            .OrderBy(CountRequiredParameters)
            .ThenBy(ctor => ctor.GetParameters().Length)
            .FirstOrDefault();
    }

    private static ConstructorInfo SelectOptionsConstructor(Type modelType)
    {
        var constructor = modelType.GetConstructors()
            .Where(ctor => ctor.GetParameters().All(param => param.ParameterType != typeof(string)))
            .OrderBy(CountRequiredParameters)
            .ThenBy(ctor => ctor.GetParameters().Length)
            .FirstOrDefault();

        if (constructor == null)
        {
            throw new InvalidOperationException($"No suitable constructor found for {modelType.Name}.");
        }

        return constructor;
    }

    private static ConstructorInfo SelectTradingConstructor(Type modelType)
    {
        var constructor = modelType.GetConstructors()
            .Where(ctor => ctor.GetParameters().All(param => param.ParameterType != typeof(string)))
            .OrderByDescending(CountArchitectureParameters)
            .ThenBy(CountRequiredParameters)
            .FirstOrDefault();

        if (constructor == null)
        {
            throw new InvalidOperationException($"No trading constructor found for {modelType.Name}.");
        }

        return constructor;
    }

    private static bool TryInvokeOnnxConstructor<T>(Type closedModelType, out Exception? exception)
    {
        exception = null;
        var architectureType = typeof(NeuralNetworkArchitecture<>).MakeGenericType(typeof(T));
        var constructor = closedModelType.GetConstructors()
            .FirstOrDefault(ctor =>
            {
                var parameters = ctor.GetParameters();
                return parameters.Length > 1
                    && parameters[0].ParameterType == architectureType
                    && parameters.Any(param => param.ParameterType == typeof(string));
            });

        if (constructor == null)
        {
            return false;
        }

        var parameters = constructor.GetParameters();
        object? optionsInstance = CreateOptionsInstance(parameters);

        if (optionsInstance != null)
        {
            NormalizeOptions(optionsInstance);
        }

        int inputSize = GetInputSizeFromOptions(optionsInstance) ?? 4;
        // #2147: an output size the options do not name is left unstated. A guess (the input size, the asset count,
        // the class count) described a model other than the one built, which the model now refuses.
        int outputSize = GetOutputSizeFromOptions(optionsInstance) ?? 0;
        var architecture = FinanceTestHelpers.CreateArchitecture<T>(inputSize, outputSize);

        if (optionsInstance != null)
        {
            SetArchitectureOption(optionsInstance, architecture);
        }

        var args = BuildArguments(parameters, architectureType, architecture, optionsInstance);
        for (int i = 0; i < parameters.Length; i++)
        {
            if (parameters[i].ParameterType == typeof(string))
            {
                args[i] = "C:\\nonexistent\\model.onnx";
                break;
            }
        }

        try
        {
            _ = constructor.Invoke(args);
        }
        catch (TargetInvocationException ex)
        {
            exception = ex.InnerException ?? ex;
            return true;
        }
        catch (Exception ex)
        {
            exception = ex;
            return true;
        }

        return true;
    }

    private static int CountRequiredParameters(ConstructorInfo ctor)
    {
        return ctor.GetParameters().Count(param => !param.IsOptional);
    }

    private static int CountArchitectureParameters(ConstructorInfo ctor)
    {
        return ctor.GetParameters().Count(param => param.ParameterType.IsGenericType
            && param.ParameterType.GetGenericTypeDefinition() == typeof(NeuralNetworkArchitecture<>));
    }

    private static object? CreateOptionsInstance(ParameterInfo[] parameters)
    {
        foreach (var param in parameters)
        {
            if (!IsOptionsType(param.ParameterType))
            {
                continue;
            }

            var instance = Activator.CreateInstance(param.ParameterType);
            if (instance != null)
            {
                return instance;
            }
        }

        return null;
    }

    private static bool IsOptionsType(Type type)
    {
        if (!type.IsClass)
        {
            return false;
        }

        if (!type.Name.Contains("Options", StringComparison.Ordinal))
        {
            return false;
        }

        return type.GetConstructor(Type.EmptyTypes) != null;
    }

    private static object?[] BuildArguments(ParameterInfo[] parameters, Type architectureType, object architecture, object? optionsInstance)
    {
        var args = new object?[parameters.Length];

        // Extract input size from architecture for numFeatures parameters
        int? inputSizeFromArch = null;
        var inputSizeProp = architectureType.GetProperty("InputSize", BindingFlags.Public | BindingFlags.Instance);
        if (inputSizeProp != null)
        {
            var val = inputSizeProp.GetValue(architecture);
            if (val is int intVal)
            {
                inputSizeFromArch = intVal;
            }
        }

        for (int i = 0; i < parameters.Length; i++)
        {
            var param = parameters[i];
            if (param.ParameterType == architectureType)
            {
                args[i] = architecture;
            }
            else if (optionsInstance != null && param.ParameterType.IsInstanceOfType(optionsInstance))
            {
                args[i] = optionsInstance;
            }
            else if (param.ParameterType == typeof(int) && param.Name != null &&
                     (param.Name.Equals("numFeatures", StringComparison.OrdinalIgnoreCase) ||
                      param.Name.Equals("features", StringComparison.OrdinalIgnoreCase) ||
                      param.Name.Equals("inputFeatures", StringComparison.OrdinalIgnoreCase)))
            {
                // Use architecture's InputSize for numFeatures parameters to match layer dimensions
                args[i] = inputSizeFromArch ?? GetIntOption(optionsInstance, "NumFeatures") ?? 1;
            }
            else if (param.HasDefaultValue)
            {
                args[i] = param.DefaultValue;
            }
            else if (param.ParameterType.IsValueType)
            {
                args[i] = CreateDefaultValue(param.ParameterType);
            }
            else
            {
                args[i] = null;
            }
        }

        return args;
    }

    private static object? CreateDefaultValue(Type type)
    {
        if (type == typeof(int))
        {
            return 4;
        }

        if (type == typeof(double))
        {
            return 0.1;
        }

        if (type == typeof(float))
        {
            return 0.1f;
        }

        if (type == typeof(long))
        {
            return 1L;
        }

        if (type == typeof(bool))
        {
            return false;
        }

        return Activator.CreateInstance(type);
    }

    private static int? GetInputSizeFromOptions(object? options)
    {
        if (IsOptionsType(options, typeof(MGTSDOptions<>)))
        {
            return GetIntOption(options, "ContextLength");
        }

        // These options have no feature count: the models read one series, so the input size is the context length.
        // Without this, the hidden dimension below would be stated as the input size, which the model refuses (#2147).
        // The window goes by another name in some of them, and Chronos keeps it in its T5 settings.
        if (options is TimeSeriesFoundationModelOptions)
        {
            return GetIntOption(options, "ContextLength")
                ?? GetIntOption(options, "SequenceLength")
                ?? GetIntOption(options.GetType().GetProperty(nameof(ChronosFinanceOptions<double>.T5))?.GetValue(options), "ContextLength");
        }

        return GetIntOption(options, "NumFeatures")
            ?? GetIntOption(options, "InputDim")
            ?? GetIntOption(options, "InputSize")
            ?? GetIntOption(options, "FeatureCount")
            ?? GetIntOption(options, "StateSize")
            ?? GetIntOption(options, "NumAssets")
            ?? GetIntOption(options, "NumNodes")
            ?? GetIntOption(options, "NodeCount")
            ?? GetIntOption(options, "HiddenDimension");  // For NLP models like FinBERT, InvestLM, etc.
    }

    private static int? GetOutputSizeFromOptions(object? options)
    {
        if (IsOptionsType(options, typeof(MGTSDOptions<>)))
        {
            return GetIntOption(options, "ForecastHorizon");
        }

        // Only options that ARE the output width. A class or asset count is not: a language model's output is its
        // vocabulary whatever its sentiment classes, and Black-Litterman emits two values per asset (#2147).
        return GetIntOption(options, "ActionSize")
            ?? GetIntOption(options, "OutputSize")
            ?? GetIntOption(options, "NumOutputs");
    }

    private static bool IsOptionsType(object? options, Type genericTypeDefinition)
    {
        Type? optionsType = options?.GetType();
        return optionsType?.IsGenericType == true
            && optionsType.GetGenericTypeDefinition() == genericTypeDefinition;
    }

    private static int? GetIntOption(object? options, string name)
    {
        if (options == null)
        {
            return null;
        }

        var property = options.GetType().GetProperty(name, BindingFlags.Public | BindingFlags.Instance);
        if (property == null || !property.CanRead)
        {
            return null;
        }

        var value = property.GetValue(options);
        if (value == null)
        {
            return null;
        }

        if (value is int intValue)
        {
            return intValue;
        }

        if (value is long longValue)
        {
            return (int)longValue;
        }

        if (value is short shortValue)
        {
            return shortValue;
        }

        return null;
    }

    private static void NormalizeOptions(object options)
    {
        if (options.GetType().GetProperty(nameof(ChronosFinanceOptions<double>.T5))?.GetValue(options)
            is ChronosT5Settings settings)
        {
            NormalizeOptions(settings);
            settings.KeyValueDim = settings.ModelDim / settings.NumHeads;
            settings.TrainingSteps = 1;
            settings.MinPast = 2;
            settings.NumSamples = 2;
        }

        SetInt(options, "LookbackWindow", 8);
        SetInt(options, "SequenceLength", 8);
        SetInt(options, "ContextLength", 8);
        SetInt(options, "HistoryLength", 8);
        SetInt(options, "InputLength", 8);
        SetInt(options, "WindowSize", 8);
        SetInt(options, "InputSize", 4);
        SetInt(options, "ForecastHorizon", 4);
        SetInt(options, "PredictionHorizon", 4);
        SetInt(options, "PredictionLength", 4);
        SetInt(options, "ForecastLength", 4);
        SetInt(options, "OutputLength", 4);
        SetInt(options, "OutputSize", 4);
        SetInt(options, "NumFeatures", 8);   // Must be compatible with test input shapes
        SetInt(options, "InputDim", 8);       // Must be compatible with test input shapes
        SetInt(options, "FeatureCount", 8);   // Must be compatible with test input shapes
        SetInt(options, "NumAssets", 4);
        SetInt(options, "NumFactors", 3);
        SetInt(options, "NumNodes", 4);
        SetInt(options, "NodeCount", 4);
        SetInt(options, "NumSentimentClasses", 3);
        SetInt(options, "VocabularySize", 128);
        // The released tokenizers (BERT WordPiece, Llama-2 SentencePiece) emit ids far beyond this 128-entry fixture
        // vocabulary, and Tokenize refuses an id the embedding cannot hold. Printable ASCII characters plus the
        // special tokens fit, so the text paths run end to end on the small model.
        var tokenizerProperty = options.GetType().GetProperty("Tokenizer", BindingFlags.Public | BindingFlags.Instance);
        if (tokenizerProperty is { CanWrite: true } && tokenizerProperty.PropertyType == typeof(AiDotNet.Tokenization.Interfaces.ITokenizer)
            && tokenizerProperty.GetValue(options) is null)
            tokenizerProperty.SetValue(options, CharacterTokenizer.CreateAscii());
        SetInt(options, "NumTokens", 32);
        SetInt(options, "MaxSequenceLength", 16);
        SetInt(options, "HiddenDimension", 24);  // Must be divisible by 12 (NLP model attention heads)
        SetInt(options, "HiddenDim", 24);        // Must be divisible by 12 (NLP model attention heads)
        SetInt(options, "HiddenSize", 24);       // Must be divisible by 12 (NLP model attention heads)
        SetInt(options, "HiddenLayerSize", 24);  // Must be divisible by 12 (NLP model attention heads)
        SetInt(options, "EmbeddingDim", 24);     // Must be divisible by 12 (NLP model attention heads)
        SetInt(options, "EmbeddingSize", 24);    // Must be divisible by 12 (NLP model attention heads)
        SetInt(options, "LLMDimension", 24);     // Must be divisible by 12 (NLP model attention heads)
        SetInt(options, "ModelDimension", 24);   // Must be divisible by 12 (NLP model attention heads)
        SetInt(options, "ModelDim", 24);         // Must be divisible by 12 (NLP model attention heads)
        SetInt(options, "FeedForwardDimension", 48);  // Typically 2-4x hidden dimension
        SetInt(options, "FeedForwardDim", 48);       // Typically 2-4x hidden dimension
        SetInt(options, "IntermediateDimension", 48); // Typically 2-4x hidden dimension
        SetInt(options, "NumLayers", 1);
        SetInt(options, "NumHiddenLayers", 1);
        SetInt(options, "NumEncoderLayers", 1);
        SetInt(options, "NumDecoderLayers", 1);
        SetInt(options, "NumAttentionHeads", 2);
        SetInt(options, "NumHeads", 2);
        SetInt(options, "HeadCount", 2);
        SetInt(options, "PatchSize", 2);
        SetInt(options, "PatchLength", 1);
        SetInt(options, "PatchStride", 1);
        SetInt(options, "Stride", 1);
        SetInt(options, "MovingAverageKernel", 3);
        SetInt(options, "AutoCorrelationFactor", 2);
        SetInt(options, "TopK", 2);
        SetInt(options, "KernelSize", 3);
        SetInt(options, "ConvKernelSize", 3);
        SetInt(options, "NumStacks", 1);
        SetInt(options, "NumBlocks", 1);
        SetInt(options, "NumLevels", 1);
        SetInt(options, "NumChannels", 4);
        SetInt(options, "Dilation", 1);
        SetInt(options, "BatchSize", 4);
        SetInt(options, "ReplayBufferSize", 32);
        SetInt(options, "TargetUpdateFrequency", 10);
        // Preserve each model's scheduler default. Zero is not a universally valid shortcut:
        // paper-faithful schedules such as TOTO require a positive warmup interval.
        SetInt(options, "StateSize", 8);
        SetInt(options, "ActionSize", 3);
        SetInt(options, "MaxInventory", 10);
        SetInt(options, "LabelLength", 4);
        SetInt(options, "SegmentLength", 4);
        SetInt(options, "NumPrototypes", 4);

        SetDouble(options, "Dropout", 0.0);
        SetDouble(options, "DropoutRate", 0.0);
        SetDouble(options, "AttentionDropout", 0.0);
        SetDouble(options, "InventoryPenalty", 0.0);
        SetDouble(options, "BaseSpread", 0.001);
        SetDouble(options, "TransactionCost", 0.0);
        SetDouble(options, "EpsilonStart", 0.1);
        SetDouble(options, "EpsilonEnd", 0.01);
        SetDouble(options, "EpsilonDecay", 0.99);

        SetNumeric(options, "LearningRate", 0.001);
        SetNumeric(options, "DiscountFactor", 0.99);
        SetNumeric(options, "InitialCapital", 10000.0);
        SetNumeric(options, "MaxPositionSize", 1.0);

        // Set LossFunction for RL agents (required by ReinforcementLearningAgentBase)
        SetLossFunction(options);

        SetBool(options, "UseInstanceNormalization", false);
        SetBool(options, "ChannelIndependent", true);

        SetIntArray(options, "HiddenLayers", new[] { 16, 8 });
        SetIntArray(options, "HiddenLayerSizes", new[] { 16, 8 });
        SetIntArray(options, "LayerSizes", new[] { 16, 8 });
    }

    private static void SetArchitectureOption(object options, object architecture)
    {
        var property = options.GetType().GetProperty("Architecture", BindingFlags.Public | BindingFlags.Instance);
        if (property == null || !property.CanWrite)
        {
            return;
        }

        if (property.PropertyType.IsInstanceOfType(architecture))
        {
            property.SetValue(options, architecture);
        }
    }

    private static void SetInt(object options, string name, int value)
    {
        var property = options.GetType().GetProperty(name, BindingFlags.Public | BindingFlags.Instance);
        if (property == null || !property.CanWrite)
        {
            return;
        }

        var targetType = Nullable.GetUnderlyingType(property.PropertyType) ?? property.PropertyType;
        if (targetType == typeof(int))
        {
            property.SetValue(options, value);
        }
        else if (targetType == typeof(long))
        {
            property.SetValue(options, (long)value);
        }
        else if (targetType == typeof(short))
        {
            property.SetValue(options, (short)value);
        }
    }

    private static void SetDouble(object options, string name, double value)
    {
        var property = options.GetType().GetProperty(name, BindingFlags.Public | BindingFlags.Instance);
        if (property == null || !property.CanWrite)
        {
            return;
        }

        var targetType = Nullable.GetUnderlyingType(property.PropertyType) ?? property.PropertyType;
        if (targetType == typeof(double))
        {
            property.SetValue(options, value);
        }
        else if (targetType == typeof(float))
        {
            property.SetValue(options, (float)value);
        }
    }

    private static void SetNumeric(object options, string name, double value)
    {
        var property = options.GetType().GetProperty(name, BindingFlags.Public | BindingFlags.Instance);
        if (property == null || !property.CanWrite)
        {
            return;
        }

        var targetType = Nullable.GetUnderlyingType(property.PropertyType) ?? property.PropertyType;
        if (targetType == typeof(float))
        {
            property.SetValue(options, (float)value);
        }
        else if (targetType == typeof(double))
        {
            property.SetValue(options, value);
        }
        else if (targetType == typeof(decimal))
        {
            property.SetValue(options, (decimal)value);
        }
        else if (targetType == typeof(int))
        {
            property.SetValue(options, (int)Math.Round(value));
        }
        else if (targetType == typeof(long))
        {
            property.SetValue(options, (long)Math.Round(value));
        }
    }

    private static void SetBool(object options, string name, bool value)
    {
        var property = options.GetType().GetProperty(name, BindingFlags.Public | BindingFlags.Instance);
        if (property == null || !property.CanWrite)
        {
            return;
        }

        if (property.PropertyType == typeof(bool))
        {
            property.SetValue(options, value);
        }
    }

    private static void SetIntArray(object options, string name, int[] value)
    {
        var property = options.GetType().GetProperty(name, BindingFlags.Public | BindingFlags.Instance);
        if (property == null || !property.CanWrite)
        {
            return;
        }

        if (property.PropertyType == typeof(int[]))
        {
            property.SetValue(options, value);
        }
    }

    private static void SetLossFunction(object options)
    {
        var property = options.GetType().GetProperty("LossFunction", BindingFlags.Public | BindingFlags.Instance);
        if (property == null || !property.CanWrite || property.GetValue(options) != null)
        {
            // Property doesn't exist, can't be written, or already has a value
            return;
        }

        var propertyType = property.PropertyType;
        if (!propertyType.IsGenericType)
        {
            return;
        }

        // Get ILossFunction<T> generic argument to determine T
        var genericDef = propertyType.GetGenericTypeDefinition();
        if (genericDef != typeof(ILossFunction<>))
        {
            // Also handle nullable ILossFunction<T>?
            var underlyingType = Nullable.GetUnderlyingType(propertyType);
            if (underlyingType != null && underlyingType.IsGenericType)
            {
                genericDef = underlyingType.GetGenericTypeDefinition();
                propertyType = underlyingType;
            }

            if (genericDef != typeof(ILossFunction<>))
            {
                return;
            }
        }

        var typeArg = propertyType.GetGenericArguments()[0];
        var lossFunctionType = typeof(MeanSquaredErrorLoss<>).MakeGenericType(typeArg);
        var lossFunction = Activator.CreateInstance(lossFunctionType);
        property.SetValue(options, lossFunction);
    }

    /// <summary>
    /// Checks if an exception indicates GPU/OpenCL is unavailable.
    /// </summary>
    private static bool IsGpuUnavailableException(Exception ex)
    {
        var message = ex.Message;
        return message.Contains("OpenCL") ||
               message.Contains("Failed to create") ||
               message.Contains("Failed to write") ||
               message.Contains("Failed to enqueue") ||
               message.Contains("GPU") ||
               message.Contains("buffer") ||
               message.Contains("kernel");
    }
}

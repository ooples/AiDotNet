using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using System.IO;
using AiDotNet.Validation;

namespace AiDotNet.Finance.Trading.Agents;

/// <summary>
/// Unified FinRL-style agent that can switch between multiple RL algorithms.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> FinRL is a unified framework for applying reinforcement
/// learning to stock trading. It can switch between different RL algorithms (DQN, PPO,
/// A2C, SAC) while providing a consistent trading interface. Think of it as a toolkit
/// that lets you train an AI trader that learns buy/sell/hold strategies by practicing
/// on historical market data, similar to how a game AI learns by playing thousands of games.</para>
/// </remarks>
/// <example>
/// <code>
/// // Define actor architecture for FinRL multi-algorithm trading (30 state features, 3 actions)
/// var actorArch = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 30, outputSize: 3);
///
/// // Create FinRL agent with PPO algorithm for stock trading
/// var options = new TradingAgentOptions&lt;double&gt;();
/// var model = new FinRLAgent&lt;double&gt;(actorArch, options, FinRLAlgorithm.PPO);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.ReinforcementLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("FinRL: Deep Reinforcement Learning Framework to Automate Trading in Quantitative Finance", "https://arxiv.org/abs/2111.09395", Year = 2021, Authors = "Xiao-Yang Liu, Hongyang Yang, Jiechao Gao, Christina Dan Wang")]
public partial class FinRLAgent<T> : TradingAgentBase<T>, IMaskableAgent<T>
{

    #region Fields

    private readonly TradingAgentOptions<T> _options;
    private readonly TradingAgentBase<T> _innerAgent;
    private readonly FinRLAlgorithm _algorithm;
    private readonly NeuralNetworkArchitecture<T> _primaryArchitecture;
    private readonly NeuralNetworkArchitecture<T>? _secondaryArchitecture;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override int FeatureCount => TradingOptions.StateSize;

    /// <summary>
    /// Gets the RL algorithm being used.
    /// </summary>
    public FinRLAlgorithm Algorithm => _algorithm;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance of the FinRLAgent class.
    /// </summary>
    /// <param name="primaryArchitecture">Primary architecture (Q-network or actor).</param>
    /// <param name="options">Configuration options for the trading agent.</param>
    /// <param name="algorithm">The RL algorithm to use.</param>
    /// <param name="secondaryArchitecture">Secondary architecture (critic), required for actor-critic algorithms.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinRLAgent model, FinRLAgent sets up the architecture and options. This prepares the model for training or inference.
    /// </para>
    /// </remarks>
    public FinRLAgent(
        NeuralNetworkArchitecture<T> primaryArchitecture,
        TradingAgentOptions<T> options,
        FinRLAlgorithm algorithm = FinRLAlgorithm.PPO,
        NeuralNetworkArchitecture<T>? secondaryArchitecture = null)
        : base(options)
    {
        _options = options;

        _algorithm = algorithm;
        Guard.NotNull(primaryArchitecture);
        _primaryArchitecture = primaryArchitecture;
        _secondaryArchitecture = secondaryArchitecture;
        _innerAgent = CreateInnerAgent(primaryArchitecture, secondaryArchitecture, options, algorithm);
    }

    /// <summary>
    /// Creates the concrete agent for the selected algorithm.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> FinRL is a wrapper, so it builds the real agent
    /// (DQN, PPO, A2C, or SAC) based on your chosen algorithm.</para>
    /// </remarks>
    private static TradingAgentBase<T> CreateInnerAgent(
        NeuralNetworkArchitecture<T> primaryArchitecture,
        NeuralNetworkArchitecture<T>? secondaryArchitecture,
        TradingAgentOptions<T> options,
        FinRLAlgorithm algorithm)
    {
        return algorithm switch
        {
            FinRLAlgorithm.DQN => new FinancialDQNAgent<T>(primaryArchitecture, options),
            FinRLAlgorithm.PPO => new FinancialPPOAgent<T>(primaryArchitecture, RequireSecondary(secondaryArchitecture, algorithm), options),
            FinRLAlgorithm.A2C => new FinancialA2CAgent<T>(primaryArchitecture, RequireSecondary(secondaryArchitecture, algorithm), options),
            FinRLAlgorithm.SAC => new FinancialSACAgent<T>(primaryArchitecture, RequireSecondary(secondaryArchitecture, algorithm), options),
            _ => throw new ArgumentException($"Unknown algorithm: {algorithm}")
        };
    }

    /// <summary>
    /// Ensures a secondary (critic) architecture is provided when required.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Actor-critic algorithms need two networks:
    /// one for actions (actor) and one for value estimates (critic).</para>
    /// </remarks>
    private static NeuralNetworkArchitecture<T> RequireSecondary(NeuralNetworkArchitecture<T>? secondaryArchitecture, FinRLAlgorithm algorithm)
    {
        if (secondaryArchitecture is null)
            throw new ArgumentNullException(nameof(secondaryArchitecture), $"{algorithm} requires a secondary (critic) architecture.");

        return secondaryArchitecture;
    }

    #endregion

    #region Action Selection

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinRLAgent model, SelectAction performs a supporting step in the workflow. It keeps the FinRLAgent architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        return _innerAgent.SelectAction(state, training);
    }

    /// <inheritdoc cref="IMaskableAgent{T}.SelectAction(Vector{T}, bool, bool[])"/>
    /// <remarks>
    /// <para>This wrapper is only as maskable as whatever it wraps. The DQN, PPO and A2C inner agents are
    /// discrete and honour a mask; a SAC inner agent is continuous and cannot, because there is no index set
    /// to restrict.</para>
    ///
    /// <para><b>A mask handed to a non-maskable inner agent THROWS rather than being dropped.</b> Silently
    /// ignoring it would return an action the caller has been told is legal when nothing checked — a
    /// pre-shield that quietly degrades to no shield at all, which is more dangerous than having none,
    /// because the caller stops looking. Failing here names the algorithm that cannot comply.</para>
    /// </remarks>
    public Vector<T> SelectAction(Vector<T> state, bool training, bool[]? legalActions)
    {
        if (legalActions is null)
        {
            return _innerAgent.SelectAction(state, training);
        }

        if (_innerAgent is IMaskableAgent<T> maskable)
        {
            return maskable.SelectAction(state, training, legalActions);
        }

        throw new InvalidOperationException(
            $"A legal-action mask was supplied, but the inner {_innerAgent.GetType().Name} has a continuous "
            + "action space and cannot honour one. Masking restricts a set of discrete indices; constraining "
            + "a continuous action is projection onto a feasible region, which is a different operation.");
    }

    #endregion

    #region Training

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinRLAgent model, Train performs a training step. This updates the FinRLAgent architecture so it learns from data.
    /// </para>
    /// </remarks>
    public override T Train()
    {
        return _innerAgent.Train();
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The inner agent owns both the labelled-transition route and the one-shot supervised
    /// update flag. Forward the complete operation, rather than creating a target action in
    /// the wrapper and sending it through the inner agent's public on-policy collection API.
    /// </remarks>
    public override void Train(Vector<T> state, Vector<T> target) => _innerAgent.Train(state, target);

    #endregion

    #region Base Implementation

    /// <summary>
    /// Executes LoadModel for the FinRLAgent.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinRLAgent model, LoadModel performs a supporting step in the workflow. It keeps the FinRLAgent architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override void LoadModel(string filepath)
    {
        var data = File.ReadAllBytes(filepath);
        Deserialize(data);
    }

    /// <summary>
    /// Executes SaveModel for the FinRLAgent.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinRLAgent model, SaveModel performs a supporting step in the workflow. It keeps the FinRLAgent architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override void SaveModel(string filepath)
    {
        var data = Serialize();
        File.WriteAllBytes(filepath, data);
    }

    /// <summary>
    /// Executes StoreExperience for the FinRLAgent.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinRLAgent model, StoreExperience performs a supporting step in the workflow. It keeps the FinRLAgent architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool done, bool[]? nextLegalActions)
        => _innerAgent.StoreExperience(state, action, reward, nextState, done, nextLegalActions);

    /// <inheritdoc/>

    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        _innerAgent.StoreExperience(state, action, reward, nextState, done);
    }

    /// <inheritdoc/>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool terminated, bool truncated)
        => _innerAgent.StoreExperience(state, action, reward, nextState, terminated, truncated);

    #endregion

    #region Serialization

    #endregion

    #region Model Metadata

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinRLAgent model, GetModelMetadata performs a supporting step in the workflow. It keeps the FinRLAgent architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var innerMetadata = _innerAgent.GetModelMetadata();
        innerMetadata.AdditionalInfo["WrapperType"] = "FinRL";
        innerMetadata.AdditionalInfo["Algorithm"] = _algorithm.ToString();
        return innerMetadata;
    }

    #endregion

    #region Disposal

    /// <summary>
    /// Disposes the wrapped algorithm agent, which owns every network this wrapper trains.
    /// </summary>
    /// <remarks>
    /// The wrapper builds no networks of its own; it delegates to the DQN/PPO/A2C/SAC agent it
    /// constructed, so releasing that agent is what releases the networks. Repeated calls are
    /// harmless because the inner agent's networks are released through a once-only guard.
    /// </remarks>
    public override void Dispose()
    {
        try
        {
            _innerAgent.Dispose();
        }
        finally
        {
            base.Dispose();
        }
    }

    #endregion
}

/// <summary>
/// RL algorithms supported by FinRLAgent.
/// </summary>
public enum FinRLAlgorithm
{
    /// <summary>
    /// Deep Q-Network - good for discrete action spaces.
    /// </summary>
    DQN,

    /// <summary>
    /// Proximal Policy Optimization - robust and stable training.
    /// </summary>
    PPO,

    /// <summary>
    /// Advantage Actor-Critic - fast synchronous training.
    /// </summary>
    A2C,

    /// <summary>
    /// Soft Actor-Critic - best for continuous actions with entropy regularization.
    /// </summary>
    SAC
}

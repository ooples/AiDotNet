using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>
/// Base class for deep reinforcement learning agents that use neural networks as function approximators.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// This class extends ReinforcementLearningAgentBase to provide specific support for neural network-based
/// RL algorithms. It manages neural network instances and provides infrastructure for deep RL methods.
/// </para>
/// <para><b>For Beginners:</b> This is the base class for modern "deep" RL agents.
///
/// Deep RL uses neural networks to approximate the policy and/or value functions, enabling
/// agents to handle high-dimensional state spaces (like images) and complex decision problems.
///
/// Classical RL methods (tabular Q-learning, linear approximation) inherit directly from
/// ReinforcementLearningAgentBase, while deep RL methods (DQN, PPO, A3C, etc.) inherit from
/// this class which adds neural network support.
///
/// Examples of deep RL algorithms:
/// - DQN family (DQN, Double DQN, Rainbow)
/// - Policy gradient methods (PPO, TRPO, A3C)
/// - Actor-Critic methods (SAC, TD3, DDPG)
/// - Model-based methods (Dreamer, MuZero, World Models)
/// - Transformer-based methods (Decision Transformer)
/// </para>
/// <para><b>Auto-Compile:</b> Policy inference goes through the standard neural-network path,
/// which is auto-compiled by Tensors' AutoTracer once the input-shape pattern repeats. No
/// explicit compile call is required. Users can opt out via
/// <c>TensorCodecOptions.Current.EnableCompilation = false</c>.
/// </para>
/// </remarks>
public abstract partial class DeepReinforcementLearningAgentBase<T> : ReinforcementLearningAgentBase<T>
{
    /// <summary>
    /// Gets the global execution engine for hardware-accelerated vector operations.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// The neural network(s) used by this agent for function approximation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Deep RL agents typically use one or more neural networks:
    /// - Value-based: Q-network (and possibly target network)
    /// - Policy-based: Policy network
    /// - Actor-Critic: Separate policy and value networks
    /// - Model-based: Dynamics model, reward model, etc.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// Neural networks are the "brains" of deep RL agents. They learn to map states to:
    /// - Action values (Q-networks in DQN)
    /// - Action probabilities (Policy networks in PPO)
    /// - State values (Value networks in A3C)
    /// - Or combinations of these
    ///
    /// This list holds all the networks this agent uses. For example:
    /// - DQN: 1-2 networks (Q-network, optional target network)
    /// - A3C: 2 networks (policy network, value network)
    /// - SAC: 4+ networks (policy, two Q-networks, two target Q-networks)
    /// </para>
    /// </remarks>
    // Non-owning lifecycle bookkeeping. Concrete agent fields/generated registrations own the
    // networks and declare whether each is trainable or a target buffer. Registering this mixed-role
    // aggregate as trainable aliases target networks under the wrong role and correctly trips the
    // strict parameter registry (DQN/QMIX were the first deterministic reproducers).
    [ExternalState]
    protected List<INeuralNetwork<T>> Networks;

    /// <summary>
    /// Initializes a new instance of the DeepReinforcementLearningAgentBase class.
    /// </summary>
    /// <param name="options">Configuration options for the agent.</param>
    protected DeepReinforcementLearningAgentBase(ReinforcementLearningOptions<T> options)
        : base(options)
    {
        Networks = new List<INeuralNetwork<T>>();
    }

    /// <summary>
    /// Copies a complete, materialized parameter state between topology-compatible networks.
    /// </summary>
    /// <remarks>
    /// Target-network agents must not copy the lazy, pre-forward view: a concrete architecture can
    /// have shape-resolved weights whose storage has not been allocated yet, in which case a bare
    /// <c>GetParameters()</c> honestly returns an empty vector. Materializing both peers here gives
    /// every DQN/actor-critic implementation the same lifecycle rule. Comparing stable manifest
    /// fingerprints before applying values is stronger than a length check: it also rejects shifted
    /// slot boundaries or semantic-role changes that happen to preserve the aggregate count.
    /// </remarks>
    protected static void CopyNetworkWeights(INeuralNetwork<T> source, INeuralNetwork<T> target)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (ReferenceEquals(source, target)) return;

        if (source is NeuralNetworkBase<T> sourceBase) sourceBase.MaterializeParameters();
        if (target is NeuralNetworkBase<T> targetBase) targetBase.MaterializeParameters();

        if (source is AiDotNet.Models.Parameters.IParameterManifestProvider sourceManifest &&
            target is AiDotNet.Models.Parameters.IParameterManifestProvider targetManifest)
        {
            var sourceLayout = sourceManifest.ParameterLayout;
            var targetLayout = targetManifest.ParameterLayout;
            if (!string.Equals(sourceLayout.Fingerprint, targetLayout.Fingerprint, StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"Cannot copy network weights from {source.GetType().Name} to {target.GetType().Name}: " +
                    $"their stable parameter manifests differ ({sourceLayout.Fingerprint} vs " +
                    $"{targetLayout.Fingerprint}).");
            }
        }

        target.UpdateParameters(source.GetParameters());
    }

    /// <summary>
    /// The Adam optimizer (β1 = 0.9, β2 = 0.999, ε = 1e-8) a network trains with at
    /// <paramref name="learningRate"/>, for handing to the network's constructor.
    /// </summary>
    /// <param name="learningRate">The network's step size; must be positive and finite.</param>
    /// <param name="maxGradientNorm">
    /// When set, each step's gradient is rescaled to at most this global L2 norm (as PPO's MaxGradNorm
    /// prescribes); when null the gradient is applied unclipped, as the RL papers' Adam is.
    /// </param>
    /// <returns>An optimizer that the network's <c>Train</c> and <c>TrainWithCustomLoss</c> step with.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The learning rate is not positive and finite.</exception>
    /// <remarks>
    /// A network built without an optimizer trains with the network's own default rate, so an agent option
    /// such as a critic or value learning rate only takes effect when the network is constructed with this.
    /// Before this existed every deep agent's per-network learning-rate option was stored and never reached
    /// the network it named.
    /// </remarks>
    protected static IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateNetworkOptimizer(
        T learningRate, double? maxGradientNorm = null)
    {
        double rate = MathHelper.GetNumericOperations<T>().ToDouble(learningRate);
        if (double.IsNaN(rate) || rate <= 0.0 || double.IsInfinity(rate))
        {
            throw new ArgumentOutOfRangeException(nameof(learningRate), rate,
                "A network learning rate must be positive and finite.");
        }
        if (maxGradientNorm is double norm && (double.IsNaN(norm) || norm <= 0.0 || double.IsInfinity(norm)))
        {
            throw new ArgumentOutOfRangeException(nameof(maxGradientNorm), norm,
                "A gradient-norm bound must be positive and finite.");
        }

        var options = new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = rate,
            Beta1 = 0.9,
            Beta2 = 0.999,
            Epsilon = 1e-8,
            UseAdaptiveLearningRate = false,
            UseAMSGrad = false,
            EnableGradientClipping = maxGradientNorm.HasValue,
            GradientClippingMethod = AiDotNet.Models.Options.GradientClippingMethod.ByNorm,
        };
        // Without a bound, clipping is off and MaxGradientNorm keeps the option's own default.
        if (maxGradientNorm is double bound) options.MaxGradientNorm = bound;
        return new AiDotNet.Optimizers.AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, options);
    }

    /// <summary>The bound <c>MaxGradientNorm</c> sets: null (no clipping) for 0.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The option is negative or not finite.</exception>
    private protected static double? GradientClip(double maxGradientNorm)
    {
        if (double.IsNaN(maxGradientNorm) || double.IsInfinity(maxGradientNorm) || maxGradientNorm < 0.0)
            throw new ArgumentOutOfRangeException(nameof(maxGradientNorm), maxGradientNorm,
                "MaxGradientNorm must be finite and non-negative (0 disables clipping).");
        return maxGradientNorm > 0.0 ? maxGradientNorm : null;
    }

    /// <summary>
    /// Whether the agent still has to collect <c>WarmupSteps</c> transitions before it learns. The wait is capped at the
    /// buffer's capacity, which it could not exceed, and does not hold back a supervised one-shot update.
    /// </summary>
    private protected bool IsWarmingUp(long stored, int warmupSteps, int capacity)
        => !SupervisedUpdateRequested && stored < Math.Min(warmupSteps, capacity);

    /// <summary>
    /// The weight-initialisation seed for the next network this agent builds, for its
    /// <see cref="NeuralNetworkArchitecture{T}.RandomSeed"/>: derived from the options' Seed and the network's position
    /// in construction order, so two agents built from the same options start from the same weights while each network
    /// (twin critics included) gets its own stream. Null when the options carry no seed, which keeps entropy-seeded
    /// initialisation.
    /// </summary>
    /// <returns>The architecture seed, or null for an unseeded agent.</returns>
    /// <remarks>
    /// Seed reached only the agent's exploration and sampling generator, so every seeded agent built without this
    /// started from different weights: PPO's entropy-bonus test compared two different initialisations. A rebuilt
    /// clone constructs its networks in the same order, so it draws the same seeds.
    /// </remarks>
    protected int? NextNetworkInitializationSeed()
    {
        int networkIndex = _networksSeeded++;
        return (Options.Seed ?? UsedSeed) is int seed ? unchecked(seed * 31 + networkIndex * 1009) : null;
    }

    // Construction bookkeeping only: a rebuilt agent recounts as it builds its networks, so it is not persisted.
    [ExternalState]
    private int _networksSeeded;

    /// <summary>The networks this agent registered, in <see cref="Networks"/> order.</summary>
    internal IReadOnlyList<INeuralNetwork<T>> GetNetworks() => Networks;

    /// <summary>
    /// The weights of every network in <see cref="Networks"/>, concatenated in list order. Unlike
    /// <c>GetParameters</c>, this leaves out state an agent keeps outside its networks.
    /// </summary>
    internal Vector<T> GetNetworkParameters()
    {
        // Every network's parameters, end to end.
        return RLTensorOps.Concat(Networks.Select(network => network.GetParameters()).ToArray());
    }

    /// <summary>
    /// Disposes of resources used by the agent, including every network registered in <see cref="Networks"/>.
    /// </summary>
    /// <remarks>
    /// Each network is released at most once, even when it is registered twice or shared with another
    /// owner, through the same once-only guard <see cref="NeuralNetworkBase{T}"/> uses for its layers.
    /// A network whose <c>Dispose</c> throws no longer stops the loop and leaks every network after it:
    /// all are released first. A single failure is then rethrown unchanged (same type and stack); two or more
    /// are reported together in one <see cref="AggregateException"/>.
    /// </remarks>
    /// <exception cref="AggregateException">Two or more networks threw from <c>Dispose</c>.</exception>
    public override void Dispose()
    {
        try
        {
            AiDotNet.Helpers.DisposeOnceGuard.DisposeAll(Networks, GetType().Name);
        }
        finally
        {
            base.Dispose();
        }
    }

    // ===== JIT Compilation Support =====

    /// <summary>
    /// Gets the policy network used for action selection.
    /// </summary>
    /// <returns>The policy network, or null if no policy network is available.</returns>
    /// <remarks>
    /// <para>
    /// Override this method in derived classes to return the network responsible for action selection.
    /// This enables JIT compilation support for policy inference.
    /// </para>
    /// <para><b>Examples:</b></para>
    /// <list type="bullet">
    /// <item><description><b>DQN:</b> Returns the Q-network (actions selected via argmax Q(s,a))</description></item>
    /// <item><description><b>PPO/A3C:</b> Returns the policy network (actor)</description></item>
    /// <item><description><b>SAC/TD3:</b> Returns the policy network (actor)</description></item>
    /// </list>
    /// </remarks>
    protected virtual INeuralNetworkModel<T>? GetPolicyNetworkForJit()
    {
        // JIT compilation has been removed — always returns null
        return null;
    }

    /// <summary>
    /// Applies pre-computed parameter-space gradients as a single gradient-descent step.
    /// </summary>
    /// <param name="gradients">Gradients laid out like <c>GetParameters()</c>.</param>
    /// <param name="learningRate">The step size.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="gradients"/> is null.</exception>
    /// <exception cref="ArgumentException">
    /// Thrown when <paramref name="gradients"/> is not the same length as the parameter vector.
    /// </exception>
    /// <remarks>
    /// The length check is the point of this method rather than an afterthought: it is what
    /// separates a genuine parameter-space gradient from the output-space vector these agents used
    /// to return, which is shorter and means something else entirely. Failing loudly beats applying
    /// a mismatched vector by index.
    /// </remarks>
    public virtual void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        if (gradients is null) throw new ArgumentNullException(nameof(gradients));

        var currentParams = GetParameters();
        if (gradients.Length != currentParams.Length)
        {
            throw new ArgumentException(
                $"Gradient vector length ({gradients.Length}) must match parameter vector length "
                + $"({currentParams.Length}).",
                nameof(gradients));
        }

        // theta <- theta - lr * g
        var updated = Engine.Subtract(currentParams, Engine.Multiply(gradients, learningRate));
        ApplyingGradients = true;
        try
        {
            SetParameters(updated);
        }
        finally
        {
            ApplyingGradients = false;
        }
    }

    /// <summary>
    /// Whether the parameters being set come from <see cref="ApplyGradients"/>. Such an update moves the trained networks
    /// only, as a training step does, so an agent does not copy them to its target networks.
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    private protected bool ApplyingGradients { get; private set; }

    /// <summary>
    /// The gradients of a loss of one of this agent's networks, at that network's place in <c>GetParameters()</c> and zero
    /// everywhere else.
    /// </summary>
    /// <remarks>The parameter registry decides the order of the networks, so the places are read from it. The order in
    /// which an agent registers or lists its networks says nothing about them.</remarks>
    private protected Vector<T> ComputeAgentGradients(
        INeuralNetwork<T> network, Vector<T> input, Vector<T> target, ILossFunction<T>? lossFunction)
        => PlaceInParameters(network, ComputeGradientsForNetwork(network, [network], input, target, lossFunction));

    /// <summary>
    /// Computes gradients of the loss with respect to this agent's PARAMETERS, laid out to match
    /// <c>GetParameters()</c> so the result can be handed straight to <c>ApplyGradients</c>.
    /// </summary>
    /// <param name="trainedNetwork">The network on the forward path, whose parameters receive gradients.</param>
    /// <param name="parameterOrder">
    /// Every network contributing to <c>GetParameters()</c>, in the exact order that method
    /// concatenates them. Networks other than <paramref name="trainedNetwork"/> get a zero slice.
    /// </param>
    /// <param name="input">The input state.</param>
    /// <param name="target">The target output.</param>
    /// <param name="lossFunction">The loss to differentiate, or null to use the agent's own.</param>
    /// <returns>A gradient vector the same length as <c>GetParameters()</c>.</returns>
    /// <exception cref="ArgumentNullException">Thrown when a required argument is null.</exception>
    /// <exception cref="NotSupportedException">
    /// Thrown when <paramref name="trainedNetwork"/> cannot produce parameter gradients.
    /// </exception>
    /// <remarks>
    /// <para>
    /// <b>This returns parameter-space gradients, not output-space ones.</b> That is what
    /// <see cref="IGradientComputable{T, TInput, TOutput}.ComputeGradients"/> promises -- "gradients
    /// with respect to all model parameters" -- and what every consumer assumes: ApplyGradients
    /// subtracts the vector from the parameters element-wise, and Elastic Weight Consolidation,
    /// Gradient Episodic Memory and Memory Aware Synapses all build Fisher-information estimates
    /// out of it. Returning the loss gradient with respect to the network OUTPUT, as these agents
    /// previously did, produced a vector of the wrong length and the wrong meaning.
    /// </para>
    /// <para>
    /// The gradient itself comes from the network's own tape pass, so the agent never expresses a
    /// derivative of its own; a frozen target network is simply absent from the forward path and
    /// therefore correctly receives zeros rather than being skipped and shifting the layout.
    /// </para>
    /// </remarks>
    protected Vector<T> ComputeGradientsForNetwork(
        INeuralNetwork<T> trainedNetwork,
        IReadOnlyList<INeuralNetwork<T>> parameterOrder,
        Vector<T> input,
        Vector<T> target,
        ILossFunction<T>? lossFunction)
    {
        if (trainedNetwork is null) throw new ArgumentNullException(nameof(trainedNetwork));
        if (parameterOrder is null) throw new ArgumentNullException(nameof(parameterOrder));
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (target is null) throw new ArgumentNullException(nameof(target));

        if (trainedNetwork is not IGradientComputable<T, Tensor<T>, Tensor<T>> computable)
        {
            throw new NotSupportedException(
                $"{GetType().Name} cannot compute parameter gradients because its network "
                + $"({trainedNetwork.GetType().Name}) does not implement "
                + "IGradientComputable<T, Tensor<T>, Tensor<T>>. Networks deriving from "
                + "NeuralNetworkBase<T> do.");
        }

        var trainedGradients = computable.ComputeGradients(
            Tensor<T>.FromVector(input),
            Tensor<T>.FromVector(target),
            lossFunction ?? LossFunction);

        // Single-network agents are the common case and need no copying.
        if (parameterOrder.Count == 1)
        {
            return trainedGradients;
        }

        int total = 0;
        foreach (var network in parameterOrder)
        {
            total += (int)network.ParameterCount;
        }

        var gradients = new Vector<T>(total);
        int offset = 0;
        foreach (var network in parameterOrder)
        {
            int width = (int)network.ParameterCount;
            if (ReferenceEquals(network, trainedNetwork))
            {
                if (trainedGradients.Length != width)
                {
                    throw new InvalidOperationException(
                        $"{trainedNetwork.GetType().Name} returned {trainedGradients.Length} gradients "
                        + $"for {width} parameters. The gradient layout must match GetParameters().");
                }

                trainedGradients.AsSpan().CopyTo(gradients.AsWritableSpan().Slice(offset, width));
            }

            offset += width;
        }

        return gradients;
    }
}

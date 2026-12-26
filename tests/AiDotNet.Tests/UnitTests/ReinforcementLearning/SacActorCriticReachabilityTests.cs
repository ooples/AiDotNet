using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.ReinforcementLearning.Agents.SAC;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ReinforcementLearning;

/// <summary>
/// Reachability regression for SAC's actor update.
/// </summary>
/// <remarks>
/// <para>
/// SAC's actor minimizes <c>alpha * log pi - min(Q1, Q2)</c>. Reading the critics through
/// <c>Predict</c> runs them inside a <c>NoGradScope</c>, so the Q term arrives as a tape-detached
/// constant: the actor is then trained by the entropy term alone and never follows the reward.
/// </para>
/// <para>
/// No parameter-movement test can catch this. The entropy term still carries real gradient, so the
/// actor's weights change every single step and every liveness assertion passes while the agent is
/// silently broken. The only question that separates the two cases is whether the critic parameters
/// were REACHABLE from the actor's loss — the question <c>torch.autograd.grad(loss, params)</c>
/// answers by raising when a parameter is unused in the graph.
/// </para>
/// </remarks>
public class SacActorCriticReachabilityTests
{
    private const int StateDim = 4;
    private const int ActionDim = 2;
    private const int Batch = 8;

    private static NeuralNetworkBase<double> PrivateNetwork(SACAgent<double> agent, string fieldName)
    {
        var field = typeof(SACAgent<double>).GetField(
            fieldName, BindingFlags.Instance | BindingFlags.NonPublic);
        if (field is null)
        {
            throw new InvalidOperationException(
                $"SACAgent<double> no longer has a private field '{fieldName}'. This test reaches the "
                + "actor and critics directly because the agent does not expose them.");
        }

        if (field.GetValue(agent) is not NeuralNetworkBase<double> network)
        {
            throw new InvalidOperationException(
                $"Field '{fieldName}' is not a NeuralNetworkBase<double>, so its parameter tensors "
                + "cannot be enumerated for a reachability check.");
        }

        return network;
    }

    private static List<Tensor<double>> TrainableTensors(NeuralNetworkBase<double> network)
    {
        var tensors = new List<Tensor<double>>();
        foreach (var chunk in network.GetParameterStateChunks())
        {
            if (chunk.Tensor is not null && chunk.Tensor.Length > 0)
            {
                tensors.Add(chunk.Tensor);
            }
        }

        return tensors;
    }

    /// <summary>
    /// Reference-identity membership. The probe keys on tensor identity, and Tensor&lt;T&gt; may define
    /// value equality, so a default-comparer lookup could silently match the wrong instance.
    /// </summary>
    private static int CountReached(
        IReadOnlyCollection<Tensor<double>> reached, IReadOnlyList<Tensor<double>> wanted)
        => wanted.Count(w => reached.Any(r => ReferenceEquals(r, w)));

    private static void FillBuffer(SACAgent<double> agent, int count)
    {
        var rng = RandomHelper.CreateSeededRandom(11);
        for (int i = 0; i < count; i++)
        {
            var state = new Vector<double>(StateDim);
            var nextState = new Vector<double>(StateDim);
            for (int j = 0; j < StateDim; j++)
            {
                state[j] = rng.NextDouble() * 2.0 - 1.0;
                nextState[j] = rng.NextDouble() * 2.0 - 1.0;
            }

            var action = new Vector<double>(ActionDim);
            for (int k = 0; k < ActionDim; k++)
            {
                action[k] = rng.NextDouble() * 2.0 - 1.0;
            }

            // Reward correlated with the first action dimension so the objective is not degenerate.
            agent.StoreExperience(state, action, action[0] > 0.0 ? 1.0 : -1.0, nextState, false);
        }
    }

    [Fact]
    public void AskingAboutAnExternalTensor_PreservesTheJointGradientClip()
    {
        using var plain = new ClippedNetwork();
        using var observed = new ClippedNetwork();
        var external = new Tensor<double>(new[] { 1 });
        external[0] = 2;
        plain.Step(external);
        using var probe = TapeReachabilityProbe<double>.Arm(new[] { external });
        observed.Step(external);

        Assert.Contains(external, Assert.Single(probe.Observations).Reached);
        Assert.Equal(2.0, external[0]);
        // The trained gradients are (3,4). The external derivative of 12 is observation-only.
        Assert.Equal(-0.03, plain.LayerParameter[0], 6);
        Assert.Equal(-0.04, plain.ModelParameter[0], 6);
        Assert.Equal(plain.LayerParameter[0], observed.LayerParameter[0], 10);
        Assert.Equal(plain.ModelParameter[0], observed.ModelParameter[0], 10);
    }

    [TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
    [TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
    private sealed class ClippedNetwork : NeuralNetworkBase<double>
    {
        public Tensor<double> LayerParameter { get; }
        public Tensor<double> ModelParameter { get; } = new(new[] { 1 });

        public ClippedNetwork()
            : base(new NeuralNetworkArchitecture<double>(inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1),
                new MeanSquaredErrorLoss<double>())
        {
            var dense = new DenseLayer<double>(1);
            _ = dense.Forward(new Tensor<double>(new[] { 1, 1 }));
            Layers.Add(dense);
            LayerParameter = dense.GetTrainableParameters().First(p => p.Shape.Length == 1);
            LayerParameter[0] = ModelParameter[0] = 0;
        }

        // Not the default of 1: the default gives way to a supplied optimizer that does not clip.
        public override double MaxGradNormValue => 0.5;
        protected override bool SupportsFusedCompiledTraining => false;
        protected override IEnumerable<Tensor<double>> GetExtraTrainableTensors() { yield return ModelParameter; }

        public void Step(Tensor<double> external)
        {
            var optimizer = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = 0.1, UseAdaptiveLearningRate = false,
                    // Stated here: a supplied optimizer that does not clip leaves the default norm out of a custom step.
                    EnableGradientClipping = true, GradientClippingMethod = GradientClippingMethod.ByNorm, MaxGradientNorm = 1,
                });
            TrainCustomTapeStep(external, external,
                x => Engine.TensorAdd(Engine.TensorMultiplyScalar(LayerParameter, 3),
                    Engine.TensorAdd(Engine.TensorMultiplyScalar(ModelParameter, 4), Engine.TensorMultiplyScalar(x, 12))),
                (prediction, _) => prediction, optimizer);
        }

        protected override void InitializeLayers() { }
        public override void UpdateParameters(Vector<double> parameters) => SetParameters(parameters);
        public override ModelMetadata<double> GetModelMetadata() => new() { Name = nameof(ClippedNetwork) };
        protected override void SerializeNetworkSpecificData(BinaryWriter writer) { }
        protected override void DeserializeNetworkSpecificData(BinaryReader reader) { }
        protected override IFullModel<double, Tensor<double>, Tensor<double>> CreateNewInstance() => new ClippedNetwork();
    }

    [Fact]
    public void Sac_actor_update_must_reach_the_critic_parameters()
    {
        var options = new SACOptions<double>
        {
            StateSize = StateDim,
            ActionSize = ActionDim,
            BatchSize = Batch,
            ReplayBufferSize = 256,
            // The defaults (WarmupSteps = 10000, BatchSize = 256) put the gradient update out of
            // reach of any test budget; the update itself is unchanged.
            WarmupSteps = 1,
            GradientSteps = 1,
            AutoTuneTemperature = false,
        };

        var agent = new SACAgent<double>(options);
        var actor = PrivateNetwork(agent, "_actor");
        var critic1 = PrivateNetwork(agent, "_critic1");
        var critic2 = PrivateNetwork(agent, "_critic2");

        var actorTensors = TrainableTensors(actor);
        var criticTensors = TrainableTensors(critic1).Concat(TrainableTensors(critic2)).ToList();

        Assert.True(actorTensors.Count > 0, "The actor exposed no parameter tensors to probe.");
        Assert.True(criticTensors.Count > 0, "The critics exposed no parameter tensors to probe.");

        FillBuffer(agent, Batch * 8);

        // Arm with BOTH sets. The critics train before the actor in the same Train() call, so the
        // probe records each backward pass separately and only the actor-owned pass is inspected.
        var probed = actorTensors.Concat(criticTensors).ToList();
        using var probe = TapeReachabilityProbe<double>.Arm(probed);

        agent.Train();

        var actorPasses = probe.Observations.Where(o => ReferenceEquals(o.Owner, actor)).ToList();
        Assert.True(
            actorPasses.Count > 0,
            "SAC's actor update never ran, so nothing was measured. The warmup/batch gate in Train() "
            + "was not cleared and this test proves nothing about reachability.");

        var actorPass = actorPasses[actorPasses.Count - 1];

        // Positive control FIRST. The actor's own parameters are the sources of this very backward
        // pass, so they must be reachable. If they are not, the probe is not seeing the live tensors
        // (for example, if the parameter chunks handed out copies) and the critic result below would
        // be a false alarm rather than evidence.
        int actorReached = CountReached(actorPass.Reached, actorTensors);
        Assert.True(
            actorReached > 0,
            $"Instrument check failed: none of the actor's {actorTensors.Count} parameter tensors "
            + "were reachable from the actor's own loss. The probe is not observing the tensors the "
            + "tape differentiates, so no conclusion about the critics can be drawn from this run.");

        int criticReached = CountReached(actorPass.Reached, criticTensors);
        Assert.True(
            criticReached > 0,
            $"SAC's actor update reached {actorReached} actor tensors but 0 of "
            + $"{criticTensors.Count} critic tensors. The min(Q1,Q2) term is detached from the tape, "
            + "so the actor is trained by the entropy term alone and the policy cannot follow the "
            + "reward. Read the critics with ForwardForTraining instead of Predict, which runs "
            + "inside a NoGradScope.");
    }
}

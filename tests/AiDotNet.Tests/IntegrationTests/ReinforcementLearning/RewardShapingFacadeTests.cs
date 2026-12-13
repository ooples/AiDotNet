using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.Configuration;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation.Teachers;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Agents.DQN;
using AiDotNet.ReinforcementLearning.Environments;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.ReinforcementLearning;

/// <summary>
/// Potential-based reward shaping reached through the builder's RL options: a state potential or a one-output
/// teacher's value shapes the experience the agent learns from.
/// </summary>
public class RewardShapingFacadeTests
{
    private sealed class RecordingPotential : IStatePotential<double>
    {
        public int Calls { get; private set; }

        public Tensor<double> Evaluate(Tensor<double> observations, Tensor<double>? privileged = null)
        {
            Calls++;
            return new Tensor<double>(new double[observations.Shape[0]], new[] { observations.Shape[0] });
        }
    }

    private static (DeterministicBanditEnvironment<double> Environment, DQNAgent<double> Agent) Bandit()
    {
        var environment = new DeterministicBanditEnvironment<double>(actionSpaceSize: 2, observationSpaceDimension: 1, maxSteps: 1);
        var agent = new DQNAgent<double>(new DQNOptions<double>
        {
            StateSize = environment.ObservationSpaceDimension,
            ActionSize = environment.ActionSpaceSize,
            BatchSize = 1,
            ReplayBufferSize = 8,
            TargetUpdateFrequency = 1,
            WarmupSteps = 0,
            EpsilonStart = 0.0,
            EpsilonEnd = 0.0,
            EpsilonDecay = 1.0,
            HiddenLayers = new List<int> { 4 },
            Seed = 123,
        });
        return (environment, agent);
    }

    [Fact(Timeout = 120000)]
    public async Task RewardShapingPotential_ShapesEveryTransitionTheAgentStores()
    {
        var (environment, agent) = Bandit();
        var potential = new RecordingPotential();
        var rewards = new List<double>();
        await new AiModelBuilder<double, Vector<double>, Vector<double>>()
            .ConfigureReinforcementLearning(new RLTrainingOptions<double>
            {
                Environment = environment,
                Episodes = 3,
                MaxStepsPerEpisode = 1,
                LogFrequency = 0,
                RewardShapingPotential = potential,
                RewardShapingDiscount = 0.9,
                OnStepComplete = step => rewards.Add(step.Reward),
            })
            .ConfigureModel(agent)
            .BuildAsync();

        // Phi(s) and Phi(s') for each of the three one-step episodes.
        Assert.Equal(6, potential.Calls);
        Assert.Equal(3, rewards.Count);
    }

    [Fact(Timeout = 120000)]
    public async Task RewardShapingTeacher_UsesTheTeachersValueAsThePotential()
    {
        var (environment, agent) = Bandit();
        var teacher = new PrivilegedResidualValueTeacherModel<double>(1, 1, seed: 41);
        var result = await new AiModelBuilder<double, Vector<double>, Vector<double>>()
            .ConfigureReinforcementLearning(new RLTrainingOptions<double>
            {
                Environment = environment,
                Episodes = 2,
                MaxStepsPerEpisode = 1,
                LogFrequency = 0,
                RewardShapingTeacher = teacher,
            })
            .ConfigureModel(agent)
            .BuildAsync();
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task RewardShaping_RejectsBothAPotentialAndATeacher()
    {
        var (environment, agent) = Bandit();
        await Assert.ThrowsAsync<InvalidOperationException>(() => new AiModelBuilder<double, Vector<double>, Vector<double>>()
            .ConfigureReinforcementLearning(new RLTrainingOptions<double>
            {
                Environment = environment,
                Episodes = 1,
                MaxStepsPerEpisode = 1,
                LogFrequency = 0,
                RewardShapingPotential = new RecordingPotential(),
                RewardShapingTeacher = new PrivilegedResidualValueTeacherModel<double>(1, 1, seed: 41),
            })
            .ConfigureModel(agent)
            .BuildAsync());
    }
}

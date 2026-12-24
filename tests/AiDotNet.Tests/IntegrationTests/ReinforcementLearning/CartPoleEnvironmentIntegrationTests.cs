using System;
using AiDotNet.ReinforcementLearning.Environments;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.ReinforcementLearning;

[Collection("NonParallelIntegration")]
public class CartPoleEnvironmentIntegrationTests
{
    [Fact(Timeout = 120000)]
    public async Task Reset_ReturnsStateWithExpectedDimensionsAndRange()
    {
        var environment = new CartPoleEnvironment<double>(maxSteps: 5, seed: 123);

        var state = environment.Reset();

        Assert.Equal(environment.ObservationSpaceDimension, state.Length);
        for (int i = 0; i < state.Length; i++)
        {
            Assert.InRange(state[i], -0.1, 0.1);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Step_MaxStepsReached_EndsEpisodeWithTheRewardOfAStep()
    {
        var environment = new CartPoleEnvironment<double>(maxSteps: 1, seed: 7);
        environment.Reset();
        var action = new Vector<double>(environment.ActionSpaceSize);
        action[1] = 1.0;

        var (nextState, reward, done, info) = environment.Step(action);

        Assert.Equal(environment.ObservationSpaceDimension, nextState.Length);
        Assert.True(done);
        // Gymnasium gives +1 for every step taken, the last one included.
        Assert.Equal(1.0, reward);
        Assert.True(info.ContainsKey("steps"));
        Assert.True(info.ContainsKey("x"));
        Assert.True(info.ContainsKey("theta"));
    }

    [Fact(Timeout = 120000)]
    public async Task Step_InvalidActionIndex_Throws()
    {
        var environment = new CartPoleEnvironment<double>(maxSteps: 5, seed: 5);
        environment.Reset();
        var invalidAction = new Vector<double>(1);
        invalidAction[0] = 3.0;

        Assert.Throws<ArgumentException>(() => environment.Step(invalidAction));
    }
}

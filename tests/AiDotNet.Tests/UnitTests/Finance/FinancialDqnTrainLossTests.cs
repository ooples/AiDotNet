using AiDotNet.Finance.Trading.Agents;
using AiDotNet.Models.Options;
using Xunit;
using static AiDotNet.Tests.UnitTests.Finance.FinancialAgentTestKit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// <see cref="FinancialDQNAgent{T}.Train()"/> returns the Q-network's TD-regression loss for the update it took.
/// </summary>
/// <remarks>It returned a constant zero after every real update, so a caller monitoring the loss saw a value
/// function that had apparently converged before it had learned anything.</remarks>
public class FinancialDqnTrainLossTests
{
    private const int StateSize = 4;
    private const int ActionSize = 3;

    [Fact]
    public void Train_ReturnsThePositiveTdLossOfTheUpdate()
    {
        var options = (FinancialDQNAgentOptions<double>)Options(Dqn, StateSize, ActionSize, seed: 7);
        options.WarmupSteps = 0;
        options.BatchSize = 4;
        options.EpsilonStart = 0.0;
        options.EpsilonEnd = 0.0;
        using var agent = (FinancialDQNAgent<double>)Create(Dqn, options);
        for (int i = 0; i < 8; i++)
        {
            // Rewards of magnitude 1 against a freshly initialized Q-network: the TD error cannot be zero.
            agent.StoreExperience(
                State(StateSize, salt: i),
                OneHot(ActionSize, i % ActionSize),
                (i % 2 == 0) ? 1.0 : -1.0,
                State(StateSize, salt: i + 1),
                done: false);
        }

        double loss = agent.Train();

        Assert.False(double.IsNaN(loss) || double.IsInfinity(loss), $"loss = {loss}");
        Assert.True(loss > 0.0, $"Train() returned {loss}; the Q-network's minibatch loss is strictly positive.");
    }
}

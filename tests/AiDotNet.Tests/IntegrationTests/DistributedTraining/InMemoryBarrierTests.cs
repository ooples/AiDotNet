using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.DistributedTraining;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DistributedTraining;

/// <summary>Barriers that follow each other without a pause hold every process back until all have arrived.</summary>
public class InMemoryBarrierTests
{
    [Theory(Timeout = 120000)]
    [InlineData(2)]
    [InlineData(3)]
    public async Task ConsecutiveBarriers_KeepTheProcessesTogether(int processes)
    {
        const int Rounds = 2000;
        string group = Guid.NewGuid().ToString("N");
        var arrived = new int[Rounds];
        await Task.WhenAll(Enumerable.Range(0, processes).Select(rank => Task.Factory.StartNew(() =>
        {
            var backend = new InMemoryCommunicationBackend<double>(rank, processes, group);
            backend.Initialize();
            try
            {
                for (int round = 0; round < Rounds; round++)
                {
                    Interlocked.Increment(ref arrived[round]);
                    backend.Barrier();
                    Assert.Equal(processes, Volatile.Read(ref arrived[round]));
                }
            }
            finally
            {
                backend.Shutdown();
            }
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)));
    }
}

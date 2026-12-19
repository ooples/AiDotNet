using System;
using System.Diagnostics;
using System.Threading.Tasks;
using AiDotNet.DistributedTraining;
using AiDotNet.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DistributedTraining;

/// <summary>
/// A rank that hangs, dies or never starts surfaces on the other ranks as an exception within the backend's timeout,
/// never as a hang (PyTorch's process-group timeout). Each test bounds its own wait well past the timeout, so a backend
/// that blocks forever fails the test instead of hanging the run.
/// </summary>
[Collection("SequentialMultiProcessGpuDistributed")]
public sealed class CollectiveFailureTimeoutTests
{
    private const int TimeoutMs = 2000;
    // A timeout must fire within its bound, not hang; the slack absorbs a loaded CI machine's scheduling and socket teardown.
    private const int SchedulingSlackMs = 20_000;
    private static readonly TimeSpan Guard = TimeSpan.FromSeconds(30);

    // A free base port for an explicit rendezvous. Not the process-wide AIDOTNET_MASTER_* variables: tests in
    // parallel collections set them too, and a port changed between one test's set and its Initialize hung that test.
    // Rank r listens on base + r, so every port of the range must be free, and the range sits below the ephemeral
    // ports (49152+): Windows hands those out in sequence, so the port after a just-released ephemeral one is the next
    // any outgoing connection takes, and rank 1 then failed to bind while rank 0 waited out its rendezvous.
    private static int FreeRendezvousPort(int worldSize = 2)
    {
        var random = new Random();
        for (int attempt = 0; attempt < 1000; attempt++)
        {
            int port = random.Next(20000, 40000);
            bool free = true;
            for (int r = 0; r < worldSize && free; r++) free = PortFree(port + r);
            if (free) return port;
        }
        throw new InvalidOperationException("no free rendezvous port range");
    }

    private static bool PortFree(int port)
    {
        try
        {
            var listener = new System.Net.Sockets.TcpListener(System.Net.IPAddress.Any, port);
            listener.Start();
            listener.Stop();
            return true;
        }
        catch (System.Net.Sockets.SocketException) { return false; }
    }

    // Initializes the ranks together and, if any fails, reports every rank's failure: awaiting Task.WhenAll rethrows
    // only the first, which hid a rank that failed to start behind rank 0's rendezvous timeout.
    private static async Task InitializeAll(params Func<Task>[] ranks)
    {
        var tasks = Array.ConvertAll(ranks, r => r());
        try
        {
            await Task.WhenAll(tasks);
        }
        catch (Exception)
        {
            var errors = new System.Collections.Generic.List<Exception>();
            foreach (var t in tasks)
                if (t.Exception is not null) errors.AddRange(t.Exception.InnerExceptions);
            throw new AggregateException("rendezvous failed", errors);
        }
    }

    // Runs the surviving rank's collective and returns what it threw, failing if it is still blocked after the guard.
    private static Exception Surfaced(Action collective, out TimeSpan took)
    {
        var watch = Stopwatch.StartNew();
        var run = Task.Run(collective);
        bool finished = Task.WhenAny(run, Task.Delay(Guard)).GetAwaiter().GetResult() == run;
        Assert.True(finished, $"the collective was still blocked after {Guard.TotalSeconds} s: a hang, not an error");
        took = watch.Elapsed;
        Assert.True(run.IsFaulted, "the collective completed although its peer never took part");
        return run.Exception!.GetBaseException();
    }

    [Fact(Timeout = 120000)]
    public async Task Gloo_APeerThatHangs_FailsTheCollectiveWithinTheTimeout()
    {
        int port = FreeRendezvousPort();
        var g0 = new GlooCommunicationBackend<float>(0, 2) { TimeoutMilliseconds = TimeoutMs, MasterAddress = "127.0.0.1", MasterPort = port };
        var g1 = new GlooCommunicationBackend<float>(1, 2) { TimeoutMilliseconds = TimeoutMs, MasterAddress = "127.0.0.1", MasterPort = port };
        try
        {
            await InitializeAll(() => Task.Run(() => g0.Initialize()), () => Task.Run(() => g1.Initialize()));
            // Rank 1 stays connected but never joins the all-reduce.
            var error = Surfaced(() => g0.AllReduce(new Vector<float>(new float[1024]), ReductionOperation.Sum), out var took);
            Assert.True(error is TimeoutException or System.IO.IOException, $"unexpected {error.GetType().Name}: {error.Message}");
            Assert.True(took < TimeSpan.FromMilliseconds(TimeoutMs + SchedulingSlackMs), $"took {took.TotalMilliseconds:F0} ms for a {TimeoutMs} ms timeout");
        }
        finally
        {
            try { g0.Shutdown(); } catch (Exception) { /* already broken */ }
            try { g1.Shutdown(); } catch (Exception) { /* already broken */ }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Gloo_APeerThatDies_FailsTheCollective()
    {
        int port = FreeRendezvousPort();
        var g0 = new GlooCommunicationBackend<float>(0, 2) { TimeoutMilliseconds = TimeoutMs, MasterAddress = "127.0.0.1", MasterPort = port };
        var g1 = new GlooCommunicationBackend<float>(1, 2) { TimeoutMilliseconds = TimeoutMs, MasterAddress = "127.0.0.1", MasterPort = port };
        try
        {
            await InitializeAll(() => Task.Run(() => g0.Initialize()), () => Task.Run(() => g1.Initialize()));
            g1.Shutdown();   // its sockets close, as a killed process's do
            var error = Surfaced(() => g0.AllReduce(new Vector<float>(new float[1024]), ReductionOperation.Sum), out _);
            Assert.True(error is TimeoutException or System.IO.IOException or System.Net.Sockets.SocketException or InvalidOperationException,
                $"unexpected {error.GetType().Name}: {error.Message}");
        }
        finally
        {
            try { g0.Shutdown(); } catch (Exception) { /* already broken */ }
        }
    }

    // A rank that starts later than the collective timeout is slow to start, not dead: the rendezvous still completes.
    // Rank 0 used to stop accepting after TimeoutMilliseconds, and a connect refused before a peer listened waited a
    // fixed second after Windows' ~2 s refusal, so a rank joining late failed the rendezvous.
    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    public async Task Gloo_ARankThatJoinsLate_StillRendezvouses(int lateRank)
    {
        int port = FreeRendezvousPort();
        var g0 = new GlooCommunicationBackend<float>(0, 2) { TimeoutMilliseconds = TimeoutMs, MasterAddress = "127.0.0.1", MasterPort = port };
        var g1 = new GlooCommunicationBackend<float>(1, 2) { TimeoutMilliseconds = TimeoutMs, MasterAddress = "127.0.0.1", MasterPort = port };
        try
        {
            await InitializeAll(
                () => Task.Run(() => (lateRank == 0 ? g1 : g0).Initialize()),
                async () => { await Task.Delay(TimeoutMs + 1500); await Task.Run(() => (lateRank == 0 ? g0 : g1).Initialize()); });
            var a = new Vector<float>(new float[] { 1f, 2f });
            var b = new Vector<float>(new float[] { 3f, 4f });
            await Task.WhenAll(Task.Run(() => g0.AllReduce(a, ReductionOperation.Sum)), Task.Run(() => g1.AllReduce(b, ReductionOperation.Sum)));
            Assert.Equal(4f, a[0]);
            Assert.Equal(6f, b[1]);
        }
        finally
        {
            try { g0.Shutdown(); } catch (Exception) { /* already broken */ }
            try { g1.Shutdown(); } catch (Exception) { /* already broken */ }
        }
    }

    /// <summary>
    /// A peer that connects but never sends its rank fails rendezvous within the rendezvous deadline, as a timeout,
    /// rather than getting a fresh socket timeout of its own after the accept.
    /// </summary>
    [Fact]
    public void Gloo_APeerThatConnectsButNeverHandshakes_FailsRendezvousAsATimeout()
    {
        int port = FreeRendezvousPort();
        var g0 = new GlooCommunicationBackend<float>(0, 2) { TimeoutMilliseconds = TimeoutMs, MasterAddress = "127.0.0.1", MasterPort = port };
        using var silent = new System.Net.Sockets.TcpClient();
        var connector = Task.Run(async () =>
        {
            for (int attempt = 0; attempt < 400 && !silent.Connected; attempt++)
            {
                try { await silent.ConnectAsync("127.0.0.1", port); }
                catch (System.Net.Sockets.SocketException) { await Task.Delay(25); }
            }
        });
        try
        {
            var error = Surfaced(() => g0.Initialize(), out var took);
            Assert.IsType<TimeoutException>(error);
            Assert.True(silent.Connected, "the silent peer never connected, so the handshake path was not exercised");
            Assert.True(took < TimeSpan.FromMilliseconds(10_000 + SchedulingSlackMs), $"took {took.TotalMilliseconds:F0} ms");
        }
        finally
        {
            connector.Wait(TimeSpan.FromSeconds(30));
            try { g0.Shutdown(); } catch (Exception) { /* never initialized */ }
        }
    }

    [Fact]
    public void Gloo_ARankThatNeverStarts_FailsRendezvous()
    {
        int port = FreeRendezvousPort();
        var g0 = new GlooCommunicationBackend<float>(0, 2) { TimeoutMilliseconds = TimeoutMs, MasterAddress = "127.0.0.1", MasterPort = port };
        try
        {
            var error = Surfaced(() => g0.Initialize(), out var took);
            Assert.IsType<TimeoutException>(error);
            Assert.True(took < TimeSpan.FromMilliseconds(TimeoutMs + SchedulingSlackMs), $"took {took.TotalMilliseconds:F0} ms");
        }
        finally
        {
            try { g0.Shutdown(); } catch (Exception) { /* never initialized */ }
        }
    }

    [Fact]
    public void SharedMemory_APeerThatHangs_FailsTheCollectiveWithinTheTimeout()
    {
        string session = "aidn_timeout_" + Guid.NewGuid().ToString("N");
        var s0 = new SharedMemoryCommunicationBackend<float>(0, 2, session, 1L << 20, TimeoutMs);
        var s1 = new SharedMemoryCommunicationBackend<float>(1, 2, session, 1L << 20, TimeoutMs);
        try
        {
            Task.WaitAll(Task.Run(() => s0.Initialize()), Task.Run(() => s1.Initialize()));
            var error = Surfaced(() => s0.AllReduce(new Vector<float>(new float[1024]), ReductionOperation.Sum), out var took);
            Assert.True(error is TimeoutException or System.IO.IOException, $"unexpected {error.GetType().Name}: {error.Message}");
            Assert.True(took < TimeSpan.FromMilliseconds(TimeoutMs + SchedulingSlackMs), $"took {took.TotalMilliseconds:F0} ms");
        }
        finally
        {
            try { s0.Shutdown(); } catch (Exception) { /* already broken */ }
            try { s1.Shutdown(); } catch (Exception) { /* already broken */ }
        }
    }

    [Fact]
    public void SharedMemory_APeerWhoseHandleCannotBeQueried_IsStillSeenToHaveExited()
    {
        // A child that exits at once, started with the platform's own shell so the test runs on Linux hosts too.
        bool windows = Environment.OSVersion.Platform == PlatformID.Win32NT;
        using var peer = Process.Start(new ProcessStartInfo(windows ? "cmd.exe" : "/bin/sh", windows ? "/c exit 0" : "-c \"exit 0\"")
        {
            UseShellExecute = false,
            CreateNoWindow = true
        })!;
        peer.WaitForExit();
        static bool Restricted(Process p) => throw new System.ComponentModel.Win32Exception(5, "Access is denied");
        // A restricted handle used to read as "alive", leaving only the collective timeout to notice the dead rank.
        Assert.True(SharedMemoryCommunicationBackend<float>.HasPeerExited(peer, Restricted));
        using var self = Process.GetCurrentProcess();
        Assert.False(SharedMemoryCommunicationBackend<float>.HasPeerExited(self, Restricted));
    }
}

/// <summary>
/// The multi-process and rendezvous tests run alone: they set the process-wide rendezvous variables
/// (AIDOTNET_MASTER_ADDR, AIDOTNET_MASTER_PORT) and bind loopback ports, which a test running beside them would read.
/// </summary>
[CollectionDefinition("SequentialMultiProcessGpuDistributed", DisableParallelization = true)]
public sealed class SequentialMultiProcessGpuDistributedCollection { }

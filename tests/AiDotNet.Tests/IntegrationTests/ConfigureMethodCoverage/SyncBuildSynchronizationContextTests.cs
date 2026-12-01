using System;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.Data.Loaders;
using AiDotNet.Models.Results;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.ConfigureMethodCoverage;

/// <summary>
/// Building must not deadlock when the caller blocks on it from a thread that owns a single-threaded
/// synchronization context (WinForms, WPF, classic ASP.NET).
/// </summary>
/// <remarks>
/// <para>
/// <c>Build(features, labels)</c> runs <c>BuildAsync</c> and blocks on it, and UI code commonly does the same with
/// <c>BuildAsync().GetAwaiter().GetResult()</c>. Any await inside the library that captures the caller's context
/// posts its continuation to the blocked thread, which never runs it. The context here behaves like a busy UI
/// thread: it records every post and runs none, so one captured await either hangs the build (caught by the
/// timeout) or shows up as a recorded post.
/// </para>
/// <para>
/// An await only posts back when the awaited task has not finished yet, so the second test supplies a data loader
/// whose load completes later on the thread pool, the way a file or network read does. CA2007 is an error for the
/// library (<c>src/ConfigureAwait.globalconfig</c>) so new awaits cannot reintroduce the capture.
/// </para>
/// </remarks>
public sealed class SyncBuildSynchronizationContextTests
{
    private sealed class BlockedThreadContext : SynchronizationContext
    {
        private int _posts;

        public int Posts => Volatile.Read(ref _posts);

        // The owning thread is blocked waiting for the build, so a posted continuation never runs.
        public override void Post(SendOrPostCallback d, object? state) => Interlocked.Increment(ref _posts);

        public override void Send(SendOrPostCallback d, object? state) => Interlocked.Increment(ref _posts);

        public override SynchronizationContext CreateCopy() => this;
    }

    /// <summary>An in-memory loader whose load finishes asynchronously, like a file or network read.</summary>
    private sealed class AsyncCompletingLoader : InMemoryDataLoader<double, Matrix<double>, Vector<double>>
    {
        public AsyncCompletingLoader(Matrix<double> features, Vector<double> labels) : base(features, labels) { }

        protected override async Task LoadDataCoreAsync(CancellationToken cancellationToken)
        {
            await Task.Delay(20, cancellationToken).ConfigureAwait(false);
            await base.LoadDataCoreAsync(cancellationToken).ConfigureAwait(false);
        }
    }

    private static (Matrix<double> X, Vector<double> Y) LinearData()
    {
        // y = 2*x0 + 3*x1, exactly representable so the fitted model can be checked against the truth.
        var x = new Matrix<double>(60, 2);
        var y = new Vector<double>(60);
        for (int i = 0; i < 60; i++)
        {
            double a = (i % 10) * 0.5, b = ((i * 7) % 10) * 0.25;
            x[i, 0] = a; x[i, 1] = b;
            y[i] = (2.0 * a) + (3.0 * b);
        }

        return (x, y);
    }

    private static void BuildsOnABlockedContext(Func<AiModelResult<double, Matrix<double>, Vector<double>>> build)
    {
        var context = new BlockedThreadContext();
        double? prediction = null;
        Exception? failure = null;
        var thread = new Thread(() =>
        {
            SynchronizationContext.SetSynchronizationContext(context);
            try
            {
                var result = build();
                var probe = new Matrix<double>(1, 2);
                probe[0, 0] = 1.0; probe[0, 1] = 1.0;
                prediction = result.Predict(probe)[0];
            }
            catch (Exception ex)
            {
                failure = ex;
            }
        })
        { IsBackground = true, Name = "single-threaded context" };

        thread.Start();
        bool finished = thread.Join(TimeSpan.FromMinutes(2));

        Assert.True(finished,
            $"The build did not return within 2 minutes; {context.Posts} continuation(s) were posted to the blocked context.");
        Assert.Null(failure);
        Assert.Equal(0, context.Posts);
        Assert.NotNull(prediction);
        Assert.Equal(5.0, prediction!.Value, 6);
    }

    [Fact]
    [Trait("category", "integration-configure-method")]
    public void Sync_Build_on_a_single_threaded_context_neither_deadlocks_nor_posts_back()
    {
        var (x, y) = LinearData();
        BuildsOnABlockedContext(() => new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new MultipleRegression<double>())
            .Build(x, y));
    }

    [Fact]
    [Trait("category", "integration-configure-method")]
    public void Blocking_on_BuildAsync_with_an_asynchronous_loader_neither_deadlocks_nor_posts_back()
    {
        var (x, y) = LinearData();
        BuildsOnABlockedContext(() => new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new MultipleRegression<double>())
            .ConfigureDataLoader(new AsyncCompletingLoader(x, y))
            .BuildAsync()
            .GetAwaiter()
            .GetResult());
    }
}

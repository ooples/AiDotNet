using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines.Optimization;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Unit tests for <see cref="CompiledModelHost{T}"/> — covers invalidation on
/// structure-version bump, eager-path fallback when compilation is disabled or
/// when the host is disposed, thread-safe behavior under concurrent access,
/// and narrow-catch of non-fatal exceptions.
/// </summary>
public class CompiledModelHostTests
{
    private static Tensor<float> MakeInput(int[] shape)
    {
        int len = 1;
        foreach (var d in shape) len *= d;
        var data = new float[len];
        for (int i = 0; i < data.Length; i++) data[i] = i * 0.1f;
        return new Tensor<float>(data, shape);
    }

    /// <summary>
    /// When <see cref="TensorCodecOptions.EnableCompilation"/> is false, Predict must
    /// invoke the eager lambda and return its output without ever allocating a compile
    /// cache — the eager path is the safety valve users depend on when compilation
    /// is disabled.
    /// </summary>
    [Fact]
    public void Predict_EagerFallback_WhenCompilationDisabled()
    {
        using var host = new CompiledModelHost<float>();
        var input = MakeInput(new[] { 2, 3 });
        var expected = MakeInput(new[] { 2, 3 });
        int eagerCalls = 0;

        var previousOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = false });
            var result1 = host.Predict(input, structureVersion: 0, eagerForward: () => { eagerCalls++; return expected; });
            var result2 = host.Predict(input, structureVersion: 0, eagerForward: () => { eagerCalls++; return expected; });

            Assert.Same(expected, result1);
            Assert.Same(expected, result2);
            Assert.Equal(2, eagerCalls); // Each call runs the eager lambda — no compile.
        }
        finally
        {
            TensorCodecOptions.SetCurrent(previousOptions);
        }
    }

    /// <summary>
    /// After Dispose, Predict must short-circuit to the eager path — the compile
    /// cache is torn down and any attempt to use it would throw. Verifies the
    /// contract documented on <see cref="CompiledModelHost{T}.Dispose"/>.
    /// </summary>
    [Fact]
    public void Predict_EagerFallback_AfterDispose()
    {
        var host = new CompiledModelHost<float>();
        var input = MakeInput(new[] { 2, 3 });
        var expected = MakeInput(new[] { 2, 3 });

        host.Dispose();

        // Compilation enabled but host disposed — must still run eager without throwing.
        var previousOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            int eagerCalls = 0;
            var result = host.Predict(input, structureVersion: 0, eagerForward: () => { eagerCalls++; return expected; });
            Assert.Same(expected, result);
            Assert.Equal(1, eagerCalls);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(previousOptions);
        }
    }

    /// <summary>
    /// Dispose must be idempotent — calling it twice must not throw. Services that
    /// wire Dispose into both explicit shutdown and finalizer paths depend on this.
    /// </summary>
    [Fact]
    public void Dispose_IsIdempotent()
    {
        var host = new CompiledModelHost<float>();
        host.Dispose();
        host.Dispose(); // Must not throw.
    }

    /// <summary>
    /// When the caller bumps <c>structureVersion</c> between Predict calls, the host
    /// must drop any cached plans compiled at the old version. We can observe this
    /// indirectly: the eager lambda is re-invoked on the version bump (for re-tracing)
    /// even though the input shape is unchanged.
    /// </summary>
    [Fact]
    public void Predict_InvalidatesCache_OnStructureVersionBump()
    {
        using var host = new CompiledModelHost<float>();
        var input = MakeInput(new[] { 2, 3 });
        var output = MakeInput(new[] { 2, 3 });
        int eagerCalls = 0;

        var previousOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });

            host.Predict(input, structureVersion: 0, eagerForward: () => { eagerCalls++; return output; });
            int callsAfterV0 = eagerCalls;

            // Bump the version — must force cache invalidation and re-trace.
            host.Predict(input, structureVersion: 1, eagerForward: () => { eagerCalls++; return output; });
            int callsAfterV1 = eagerCalls;

            // Version bump must cause at least one additional eager-lambda call
            // (the re-trace). Strict monotonic bump from the cache rebuild.
            Assert.True(callsAfterV1 > callsAfterV0,
                $"Version bump should force re-trace but eagerCalls stayed at {callsAfterV0}");
        }
        finally
        {
            TensorCodecOptions.SetCurrent(previousOptions);
        }
    }

    [Fact]
    public void Predict_FailedTraceForOneWidthDoesNotDisableAnotherWidth()
    {
        using var host = new CompiledModelHost<float>(SymbolicShapeMode.Static);
        var narrow = MakeInput(new[] { 1, 1, 1, 1 });
        var wide = MakeInput(new[] { 1, 1, 1, 1025 });
        var previousOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            Assert.Throws<NotSupportedException>(() =>
                host.Predict(narrow, 0, () => throw new NotSupportedException()));
            long callsAfterFailure = host.SlowPathCalls;
            Assert.Same(narrow, host.Predict(narrow, 0, () => narrow));
            Assert.Equal(callsAfterFailure, host.SlowPathCalls);

            var result = host.Predict(wide, 0, () => wide.Add(wide));
            Assert.Equal(callsAfterFailure + 1, host.SlowPathCalls);
            Assert.Equal(wide.Add(wide).ToArray(), result.ToArray());
        }
        finally
        {
            TensorCodecOptions.SetCurrent(previousOptions);
        }
    }

    /// <summary>
    /// Explicit Invalidate() must drop cached plans so the NEXT Predict triggers a
    /// re-trace (observed via the eager lambda being invoked again).
    /// </summary>
    [Fact]
    public void Invalidate_ForcesRecompileOnNextPredict()
    {
        using var host = new CompiledModelHost<float>();
        var input = MakeInput(new[] { 2, 3 });
        var output = MakeInput(new[] { 2, 3 });
        int eagerCalls = 0;

        var previousOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });

            host.Predict(input, structureVersion: 0, eagerForward: () => { eagerCalls++; return output; });
            int callsBefore = eagerCalls;

            host.Invalidate();

            host.Predict(input, structureVersion: 0, eagerForward: () => { eagerCalls++; return output; });
            int callsAfter = eagerCalls;

            Assert.True(callsAfter > callsBefore,
                $"Invalidate() should force re-trace but eagerCalls stayed at {callsBefore}");
        }
        finally
        {
            TensorCodecOptions.SetCurrent(previousOptions);
        }
    }

    /// <summary>
    /// When the eager lambda throws a recoverable exception during tracing, the host
    /// must propagate the exception (there's no cached plan to fall back to, and
    /// swallowing would hide user-visible bugs in the forward pass). This exercises
    /// the catch-exception-filter path: recoverable exceptions bubble up so callers
    /// see the root cause.
    /// </summary>
    [Fact]
    public void Predict_PropagatesEagerException_OnFirstTrace()
    {
        using var host = new CompiledModelHost<float>();
        var input = MakeInput(new[] { 2, 3 });

        var previousOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });

            Assert.ThrowsAny<Exception>(() =>
                host.Predict(input, structureVersion: 0, eagerForward: () =>
                    throw new InvalidOperationException("forward-pass bug")));
        }
        finally
        {
            TensorCodecOptions.SetCurrent(previousOptions);
        }
    }

    /// <summary>
    /// Concurrent Predict + Invalidate must not crash, corrupt the cache, or
    /// produce wrong outputs. The host synchronizes lifecycle mutations under
    /// <c>_sync</c>; this test stress-tests that guarantee under contention.
    /// </summary>
    [Fact]
    public async Task ConcurrentPredictAndInvalidate_DoesNotCrash()
    {
        using var host = new CompiledModelHost<float>();
        var input = MakeInput(new[] { 2, 3 });
        var output = MakeInput(new[] { 2, 3 });

        var previousOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });

            var cts = new CancellationTokenSource(TimeSpan.FromSeconds(2));
            int errors = 0;

            var predictTask = Task.Run(() =>
            {
                int version = 0;
                while (!cts.IsCancellationRequested)
                {
                    try
                    {
                        var result = host.Predict(
                            input,
                            structureVersion: Interlocked.Increment(ref version) / 100,
                            eagerForward: () => output);
                        Assert.NotNull(result);
                    }
                    catch (ObjectDisposedException)
                    {
                        // Host disposed by another thread — acceptable during
                        // concurrent dispose scenarios in future tests.
                    }
                    catch
                    {
                        Interlocked.Increment(ref errors);
                    }
                }
            });

            var invalidateTask = Task.Run(() =>
            {
                while (!cts.IsCancellationRequested)
                {
                    try { host.Invalidate(); }
                    catch { Interlocked.Increment(ref errors); }
                }
            });

            await Task.WhenAll(predictTask, invalidateTask);

            Assert.Equal(0, errors);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(previousOptions);
        }
    }

    /// <summary>
    /// Concurrent Predict + Dispose must terminate cleanly. Predict calls occurring
    /// after Dispose must fall back to eager (not throw), per the documented contract.
    /// </summary>
    [Fact]
    public async Task ConcurrentPredictAndDispose_FallsBackToEagerAfterDispose()
    {
        var host = new CompiledModelHost<float>();
        var input = MakeInput(new[] { 2, 3 });
        var output = MakeInput(new[] { 2, 3 });

        var previousOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });

            var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(500));
            int errors = 0;
            int successfulPredicts = 0;

            var predictTask = Task.Run(() =>
            {
                while (!cts.IsCancellationRequested)
                {
                    try
                    {
                        host.Predict(input, structureVersion: 0, eagerForward: () => output);
                        Interlocked.Increment(ref successfulPredicts);
                    }
                    catch
                    {
                        Interlocked.Increment(ref errors);
                    }
                }
            });

            // Let some Predicts run first, then dispose mid-flight.
            await Task.Delay(100);
            host.Dispose();

            await predictTask;

            // After dispose, predict must still work via eager fallback (no errors).
            Assert.Equal(0, errors);
            Assert.True(successfulPredicts > 0);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(previousOptions);
        }
    }

    private static Tensor<float> Filled(float value, int rows, int columns)
    {
        var data = new float[rows * columns];
        for (int i = 0; i < data.Length; i++) data[i] = value;
        return new Tensor<float>(data, new[] { rows, columns });
    }

    /// <summary>
    /// Two threads that use one model at once must each get the result of their own input. A plan has one set of
    /// buffers, so without a gate around feeding, running and copying out they receive each other's numbers.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData("single")]
    [InlineData("several")]
    [InlineData("async")]
    public async Task Two_threads_on_one_plan_each_get_their_own_result(string path)
    {
        const int rows = 64, width = 128, calls = 400;
        using var host = new CompiledModelHost<float>(SymbolicShapeMode.Static);
        var weight = Filled(1f, width, width);
        int traces = 0;

        Tensor<float> Forward(Tensor<float> x)
        {
            Interlocked.Increment(ref traces);
            return AiDotNetEngine.Current.TensorMatMul(x, weight);
        }

        async Task<Tensor<float>> Run(Tensor<float> x) => path switch
        {
            "single" => host.Predict(x, 0, Forward),
            "several" => host.Predict(new[] { x }, 0, own => Forward(own[0])),
            _ => await host.PredictAsync(x, 0, Forward),
        };

        TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
        try
        {
            await Run(Filled(1f, rows, width));
        }
        finally
        {
            TensorCodecOptions.SetCurrent(null);
        }
        int tracesOfFirstCall = Volatile.Read(ref traces);

        using var start = new Barrier(2);
        Task<int> Caller(float value) => Task.Factory.StartNew(() =>
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            try
            {
                var input = Filled(value, rows, width);
                int wrong = 0;
                start.SignalAndWait();
                for (int i = 0; i < calls; i++)
                {
                    var result = Run(input).GetAwaiter().GetResult().ToArray();
                    if (Array.Exists(result, v => v != value * width)) wrong++;
                }
                return wrong;
            }
            finally
            {
                TensorCodecOptions.SetCurrent(null);
            }
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);

        int[] wrongResults = await Task.WhenAll(Caller(1f), Caller(2f));

        Assert.Equal(new[] { 0, 0 }, wrongResults);
        // Every call after the first ran the plan; an eager fallback would trace again and prove nothing.
        Assert.Equal(1, tracesOfFirstCall);
        Assert.Equal(tracesOfFirstCall, Volatile.Read(ref traces));
    }

    /// <summary>
    /// The gate belongs to a plan: while one model is held inside its gate, another model, and another input shape of the
    /// same model, keep predicting.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task A_busy_plan_does_not_hold_up_other_plans()
    {
        using var busy = new CompiledModelHost<float>(SymbolicShapeMode.Static);
        using var other = new CompiledModelHost<float>(SymbolicShapeMode.Static);
        using var inside = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var weight = Filled(1f, 4, 4);
        var small = Filled(1f, 2, 4);
        var large = Filled(1f, 3, 4);

        Tensor<float> Forward(IReadOnlyList<Tensor<float>> x) => AiDotNetEngine.Current.TensorMatMul(x[0], weight);

        // Runs on a thread of its own: the options are per thread and the first call blocks.
        static Task OnThread(Action action) => Task.Factory.StartNew(() =>
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            try { action(); }
            finally { TensorCodecOptions.SetCurrent(null); }
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);

        await OnThread(() =>
        {
            other.Predict(new[] { small }, 0, Forward);
            busy.Predict(new[] { large }, 0, Forward);
        });
        long otherBefore = other.MultiInputReplays, busyBefore = busy.MultiInputReplays;

        var held = OnThread(() => busy.Predict(new[] { small }, 0, x =>
        {
            inside.Set();
            release.Wait();
            return Forward(x);
        }));
        try
        {
            Assert.True(inside.Wait(TimeSpan.FromSeconds(30)), "the first call never started");
            var others = OnThread(() =>
            {
                other.Predict(new[] { small }, 0, Forward);
                busy.Predict(new[] { large }, 0, Forward);
            });
            Assert.Same(others, await Task.WhenAny(others, Task.Delay(TimeSpan.FromSeconds(30))));
            await others;
            Assert.Equal(otherBefore + 1, other.MultiInputReplays);
            Assert.Equal(busyBefore + 1, busy.MultiInputReplays);
        }
        finally
        {
            release.Set();
            await held;
        }
    }

    /// <summary>
    /// A model that reads its input outside the recorded graph (as an embedding reads token numbers) and has one weight of
    /// the input's shape. The weight must not be taken for the input: it keeps its values, and every call gets the
    /// result of its own input.
    /// </summary>
    [Theory(Timeout = 60000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task A_weight_of_the_inputs_shape_is_not_taken_for_the_input(bool asynchronous)
    {
        using var host = new CompiledModelHost<float>();
        var weight = Filled(3f, 2, 4);
        Tensor<float> Forward(Tensor<float> x) => AiDotNetEngine.Current.TensorMultiplyScalar(weight, x.GetFlat(0));

        TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
        try
        {
            foreach (float value in new[] { 2f, 5f, 7f, 2f })
            {
                var input = Filled(value, 2, 4);
                var result = asynchronous ? await host.PredictAsync(input, 0, Forward) : host.Predict(input, 0, Forward);

                Assert.All(weight.ToArray(), number => Assert.Equal(3f, number));
                Assert.All(result.ToArray(), number => Assert.Equal(3f * value, number));
            }
        }
        finally
        {
            TensorCodecOptions.SetCurrent(null);
        }
    }

    /// <summary>
    /// A model that does read its input in the graph runs from a plan also when a weight has the input's shape, and the
    /// caller's tensors are only read.
    /// </summary>
    [Theory(Timeout = 60000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task A_model_with_a_weight_of_the_inputs_shape_runs_from_a_plan(bool asynchronous)
    {
        using var host = new CompiledModelHost<float>();
        var weight = Filled(3f, 2, 4);
        int forwards = 0;
        Tensor<float> Forward(Tensor<float> x)
        {
            forwards++;
            return AiDotNetEngine.Current.TensorAdd(AiDotNetEngine.Current.TensorMultiply(x, x), weight);
        }

        TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
        try
        {
            var first = Filled(2f, 2, 4);
            foreach (var (input, value) in new[] { (first, 2f), (Filled(5f, 2, 4), 5f), (Filled(7f, 2, 4), 7f) })
            {
                var result = asynchronous ? await host.PredictAsync(input, 0, Forward) : host.Predict(input, 0, Forward);
                Assert.All(result.ToArray(), number => Assert.Equal(value * value + 3f, number));
            }

            Assert.Equal(1, forwards); // the later calls ran the plan
            Assert.All(first.ToArray(), number => Assert.Equal(2f, number));
            Assert.All(weight.ToArray(), number => Assert.Equal(3f, number));
        }
        finally
        {
            TensorCodecOptions.SetCurrent(null);
        }
    }

    /// <summary>The same two models as a forward that reads the caller's own tensor instead of an argument.</summary>
    [Theory(Timeout = 60000)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task A_forward_without_an_argument_uses_each_input(bool readsOutsideTheGraph, bool asynchronous)
    {
        using var host = new CompiledModelHost<float>();
        var weight = Filled(3f, 2, 4);
        int forwards = 0;

        TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
        try
        {
            foreach (float value in new[] { 2f, 5f, 7f })
            {
                var input = Filled(value, 2, 4);
                Tensor<float> Forward()
                {
                    forwards++;
                    var engine = AiDotNetEngine.Current;
                    return readsOutsideTheGraph
                        ? engine.TensorMultiplyScalar(weight, input.GetFlat(0))
                        : engine.TensorAdd(engine.TensorMultiply(input, input), weight);
                }

                var result = asynchronous ? await host.PredictAsync(input, 0, Forward) : host.Predict(input, 0, Forward);
                float expected = readsOutsideTheGraph ? 3f * value : value * value + 3f;
                Assert.All(result.ToArray(), number => Assert.Equal(expected, number));
                Assert.All(weight.ToArray(), number => Assert.Equal(3f, number));
            }

            if (!readsOutsideTheGraph) Assert.Equal(1, forwards); // the later calls ran the plan
        }
        finally
        {
            TensorCodecOptions.SetCurrent(null);
        }
    }

    private sealed class ScalingPredictor : AiDotNet.Diffusion.NoisePredictors.NoisePredictorBase<double>
    {
        public override int InputChannels => 1;
        public override int OutputChannels => 1;
        public override int BaseChannels => 1;
        public override int TimeEmbeddingDim => 1;
        public override bool SupportsCFG => false;
        public override bool SupportsCrossAttention => false;
        public override int ContextDimension => 0;

        public override Tensor<double> PredictNoise(Tensor<double> noisySample, int timestep, Tensor<double>? conditioning = null)
        {
            var engine = AiDotNetEngine.Current;
            var scaled = engine.TensorMultiplyScalar(noisySample, timestep);
            return conditioning is null ? scaled : engine.TensorAdd(scaled, conditioning);
        }
    }

    private static Tensor<double> FilledDouble(double value)
    {
        var tensor = new Tensor<double>(new[] { 2, 4 });
        for (int i = 0; i < tensor.Length; i++) tensor[i] = value;
        return tensor;
    }

    /// <summary>Noise prediction uses each call's time step and conditioning, not those of the first call.</summary>
    [Fact(Timeout = 60000)]
    public async Task Async_noise_prediction_uses_each_time_step_and_conditioning()
    {
        using var predictor = new ScalingPredictor();
        TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
        try
        {
            foreach (var (sample, timestep, conditioning) in new[] { (2.0, 3, 10.0), (2.0, 5, 10.0), (2.0, 5, 20.0), (4.0, 5, 20.0) })
            {
                var result = await predictor.PredictNoiseAsync(FilledDouble(sample), timestep, FilledDouble(conditioning));
                Assert.All(result.ToArray(), number => Assert.Equal(sample * timestep + conditioning, number));
            }
        }
        finally
        {
            TensorCodecOptions.SetCurrent(null);
        }
    }

    /// <summary>A chained stage uses each call's side input, also when only the side input changes.</summary>
    [Fact(Timeout = 60000)]
    public async Task A_chained_stage_uses_each_side_input()
    {
        using var chain = new ChainedCompiledModelHost<float>(stageCount: 2);
        var engine = AiDotNetEngine.Current;
        int sideStageForwards = 0;
        var stages = new Func<Tensor<float>, Tensor<float>[], Tensor<float>>[]
        {
            (x, _) => engine.TensorMultiplyScalar(x, 2f),
            (x, side) =>
            {
                sideStageForwards++;
                return engine.TensorAdd(x, side[0]);
            },
        };

        TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
        try
        {
            foreach (var (value, side) in new[] { (3f, 10f), (3f, 20f), (4f, 20f) })
            {
                var result = await chain.PredictAsync(
                    Filled(value, 2, 4), new[] { 0, 0 },
                    new[] { Array.Empty<Tensor<float>>(), new[] { Filled(side, 2, 4) } }, stages);
                Assert.All(result.ToArray(), number => Assert.Equal(2f * value + side, number));
            }

            Assert.Equal(1, sideStageForwards); // the later calls ran the plan
        }
        finally
        {
            TensorCodecOptions.SetCurrent(null);
        }
    }

    /// <summary>The same two models as a single layer that local training runs as a compiled block.</summary>
    [Theory(Timeout = 60000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task A_compiled_block_with_a_weight_of_the_inputs_shape_uses_each_input(bool readsOutsideTheGraph)
    {
        await Task.Yield();
        var layer = new WeightOfInputShapeLayer(readsOutsideTheGraph);
        foreach (float value in new[] { 2f, 5f, 7f })
        {
            var result = AiDotNet.NeuralNetworks.CreditAssignment.SegmentedBlockGraphCache<float>
                .ForwardDetachedBlock(layer, Filled(value, 2, 4));

            float expected = readsOutsideTheGraph ? 3f * value : value * value + 3f;
            Assert.All(result.ToArray(), number => Assert.Equal(expected, number));
            Assert.All(layer.Weight.ToArray(), number => Assert.Equal(3f, number));
        }

        if (!readsOutsideTheGraph) Assert.Equal(1, layer.Forwards); // the later calls ran the plan
    }

    [AiDotNet.Attributes.ElementWiseShape]
    private sealed class WeightOfInputShapeLayer : AiDotNet.NeuralNetworks.Layers.LayerBase<float>
    {
        private readonly bool _readsOutsideTheGraph;

        internal WeightOfInputShapeLayer(bool readsOutsideTheGraph) : base([4], [4]) =>
            _readsOutsideTheGraph = readsOutsideTheGraph;

        internal Tensor<float> Weight { get; } = Filled(3f, 2, 4);

        internal int Forwards { get; private set; }

        protected override Tensor<float> ForwardTraced(Tensor<float> input)
        {
            Forwards++;
            return _readsOutsideTheGraph
                ? Engine.TensorMultiplyScalar(Weight, input.GetFlat(0))
                : Engine.TensorAdd(Engine.TensorMultiply(input, input), Weight);
        }

        public override bool SupportsTraining => false;

        public override void ResetState()
        {
        }
    }

    /// <summary>
    /// Null eagerForward must throw ArgumentNullException immediately — no silent
    /// deferral to the compile path where the error would be obscured.
    /// </summary>
    [Fact]
    public void Predict_ThrowsOnNullEagerForward()
    {
        using var host = new CompiledModelHost<float>();
        var input = MakeInput(new[] { 2, 3 });
        Assert.Throws<ArgumentNullException>(() =>
            host.Predict(input, structureVersion: 0, eagerForward: global::AiDotNet.Tests.TestNull.Of<System.Func<AiDotNet.Tensors.LinearAlgebra.Tensor<float>>>()));
    }
}

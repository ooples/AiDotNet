using System;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Threading;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests;

/// <summary>
/// Scales the model-family tests' wall-clock timeouts to how fast this machine is running right now.
/// </summary>
/// <remarks>
/// <para>
/// The model-family timeouts were sized on GitHub's hosted <c>ubuntu-latest</c> runners. On a loaded
/// self-hosted runner the same tests ran 7-15x slower (ODISE 31 s hosted, StateSpace 27 s hosted) and
/// tripped their fixed 120 s / 60 s budgets even though nothing hung. Here the process runs a small fixed
/// CPU benchmark once, compares its speed with the speed the same benchmark reaches on the hosted runner
/// class, and multiplies each test's base timeout by the slowdown. A machine at least as fast as the
/// reference keeps the base timeout unchanged. The benchmark runs inside the test process on purpose:
/// when other processes are competing for the cores, it measures that competition too.
/// </para>
/// <para>
/// There is no configuration: no environment variable, no runsettings entry. The calibration runs once
/// per process, lazily, the first time a scaled attribute is constructed (at test discovery), and takes
/// well under a second even on a heavily loaded machine.
/// </para>
/// </remarks>
public static class LoadScaledTimeout
{
    /// <summary>
    /// Best-of time, in milliseconds, for one <see cref="BenchmarkUnit"/> on the reference runner class
    /// (GitHub-hosted <c>ubuntu-latest</c>, 4 vCPU).
    /// </summary>
    /// <remarks>
    /// <para>
    /// How it was measured. The benchmark cannot be run on a hosted runner outside CI, so it was tied to the
    /// hosted runner through a test whose hosted duration is on record. On a 28-thread Windows development
    /// machine (otherwise mostly idle, 13% CPU), inside the test process, the benchmark's best-of-7 time was
    /// 14.3, 14.3 and 13.9 ms over three runs. In the same build,
    /// <c>StateSpaceModelTests.MoreData_ShouldNotDegrade_R2</c> took 26.3 s there against 27 s on the hosted
    /// runner, so for that test the two machines run at the same speed (27 / 26.3 = 1.03), and the reference is
    /// 14 ms x 1.03, rounded to 14.5 ms.
    /// </para>
    /// <para>
    /// The other recorded test does not give the same ratio: <c>ODISETests.TrainingStep_ShouldDependOnTheTarget</c>
    /// took 97.6 s and 99.9 s on that machine against 31 s hosted. It is multi-threaded and ran on Windows rather
    /// than Linux, so its time says more about the platform than about raw CPU speed. Calibrating on it would set
    /// the reference to about 4.5 ms and triple every timeout on every machine, so it was not used.
    /// <c>LoadScaledTimeoutTests</c> prints the measured time and factor on each run, so the CI logs from a hosted
    /// runner show the benchmark's actual speed there.
    /// </para>
    /// </remarks>
    public const double ReferenceUnitMilliseconds = 14.5;

    /// <summary>
    /// Upper bound, in milliseconds, for a scaled timeout: 4 minutes. The sharded CI run kills the test
    /// host when one test makes no progress for 5 minutes (<c>--blame-hang-timeout 5min</c>, the default in
    /// <c>.github/scripts/Invoke-Shard.ps1</c>), and that kill loses the shard's results. Capping a minute
    /// below it means a genuine hang still fails as a single timed-out test. A base timeout already above
    /// the cap (the nightly paper-fidelity tests) is left as it is and never reduced.
    /// </summary>
    public const int CapMilliseconds = 240_000;

    private const int MaxRuns = 7;
    private const long BudgetMilliseconds = 800;

    private static readonly Lazy<double> Measured =
        new Lazy<double>(Calibrate, LazyThreadSafetyMode.ExecutionAndPublication);

    private static double _sink;

    /// <summary>
    /// This process's best-of time for one benchmark unit, in milliseconds, or NaN if calibration failed.
    /// </summary>
    public static double MeasuredUnitMilliseconds => Measured.Value;

    /// <summary>
    /// How many times slower than the reference runner this process measured itself, never below 1
    /// (and exactly 1 if calibration failed).
    /// </summary>
    public static double SlowdownFactor
    {
        get
        {
            double factor = Measured.Value / ReferenceUnitMilliseconds;
            return double.IsNaN(factor) || factor < 1.0 ? 1.0 : factor;
        }
    }

    /// <summary>
    /// <paramref name="baseMilliseconds"/> x <see cref="SlowdownFactor"/>, capped at
    /// <see cref="CapMilliseconds"/>. A base already at or above the cap is returned unchanged.
    /// </summary>
    public static int Scale(int baseMilliseconds)
    {
        if (baseMilliseconds <= 0 || baseMilliseconds >= CapMilliseconds) return baseMilliseconds;
        double scaled = baseMilliseconds * SlowdownFactor;
        return scaled >= CapMilliseconds ? CapMilliseconds : (int)Math.Ceiling(scaled);
    }

    private static double Calibrate()
    {
        try
        {
            // Warm-up so the timed runs see optimized code, not the JIT.
            _sink += BenchmarkUnit();

            var total = Stopwatch.StartNew();
            var run = new Stopwatch();
            double best = double.MaxValue;
            for (int runs = 0; runs < MaxRuns; runs++)
            {
                // On a machine so loaded that the minimum runs alone overrun the budget, one timed run is enough.
                if (runs >= 1 && total.ElapsedMilliseconds >= BudgetMilliseconds) break;
                run.Restart();
                _sink += BenchmarkUnit();
                run.Stop();
                best = Math.Min(best, run.Elapsed.TotalMilliseconds);
            }

            return best;
        }
        catch (Exception)
        {
            // Calibration must never stop the tests from being discovered; fall back to the base timeouts.
            return double.NaN;
        }
    }

    /// <summary>
    /// The fixed, deterministic work unit: a xorshift stream driving reads and writes into a 64 KiB table
    /// (fits in L2 on every runner class), mixing integer, floating-point and memory work.
    /// </summary>
    // 512 = MethodImplOptions.AggressiveOptimization (skips tier-0 on .NET; .NET Framework ignores it).
    [MethodImpl((MethodImplOptions)512 | MethodImplOptions.NoInlining)]
    private static double BenchmarkUnit()
    {
        var table = new double[8192];
        ulong state = 0x9E3779B97F4A7C15UL;
        double accumulator = 0;
        for (int i = 0; i < 8_000_000; i++)
        {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            int index = (int)(state & 8191);
            double value = table[index] * 0.999 + (state >> 40) * 1e-9;
            table[index] = value;
            accumulator += value;
        }

        return accumulator;
    }
}

/// <summary>
/// <c>[Fact(Timeout = baseMilliseconds)]</c> with the timeout scaled by <see cref="LoadScaledTimeout"/>.
/// </summary>
/// <remarks>
/// xUnit 2 reads <c>Timeout</c> from the attribute instance when it builds the test case, so a value set
/// in the constructor is the one it enforces. As with <c>Fact(Timeout)</c>, it only applies to async tests.
/// </remarks>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false)]
public sealed class ScaledFactAttribute : FactAttribute
{
    public ScaledFactAttribute(int baseTimeoutMilliseconds)
    {
        BaseTimeoutMilliseconds = baseTimeoutMilliseconds;
        Timeout = LoadScaledTimeout.Scale(baseTimeoutMilliseconds);
    }

    /// <summary>The unscaled timeout, as sized on the reference runner.</summary>
    public int BaseTimeoutMilliseconds { get; }
}

/// <summary>
/// <c>[SkippableFact(Timeout = baseMilliseconds)]</c> with the timeout scaled by <see cref="LoadScaledTimeout"/>.
/// </summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false)]
public sealed class ScaledSkippableFactAttribute : SkippableFactAttribute
{
    private int _baseTimeoutMilliseconds;

    /// <remarks>
    /// The constructor keeps the base attribute's <c>params Type[]</c> signature: its discoverer reads constructor
    /// argument 0 as the skipping exception types, so the timeout is a named property instead.
    /// </remarks>
    public ScaledSkippableFactAttribute(params Type[] skippingExceptions)
        : base(skippingExceptions)
    {
    }

    /// <summary>The unscaled timeout, as sized on the reference runner. Setting it sets the scaled <c>Timeout</c>.</summary>
    public int BaseTimeoutMilliseconds
    {
        get => _baseTimeoutMilliseconds;
        set
        {
            _baseTimeoutMilliseconds = value;
            Timeout = LoadScaledTimeout.Scale(value);
        }
    }
}

/// <summary>
/// <c>[SkippableTheory(Timeout = baseMilliseconds)]</c> with the timeout scaled by <see cref="LoadScaledTimeout"/>.
/// </summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false)]
public sealed class ScaledSkippableTheoryAttribute : SkippableTheoryAttribute
{
    private int _baseTimeoutMilliseconds;

    /// <remarks>
    /// The constructor keeps the base attribute's <c>params Type[]</c> signature: its discoverer reads constructor
    /// argument 0 as the skipping exception types, so the timeout is a named property instead.
    /// </remarks>
    public ScaledSkippableTheoryAttribute(params Type[] skippingExceptions)
        : base(skippingExceptions)
    {
    }

    /// <summary>The unscaled timeout, as sized on the reference runner. Setting it sets the scaled <c>Timeout</c>.</summary>
    public int BaseTimeoutMilliseconds
    {
        get => _baseTimeoutMilliseconds;
        set
        {
            _baseTimeoutMilliseconds = value;
            Timeout = LoadScaledTimeout.Scale(value);
        }
    }
}

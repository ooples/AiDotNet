using System;

namespace AiDotNet.Tests.Helpers;

/// <summary>
/// Cross-target allocation counter for the performance tests.
/// </summary>
/// <remarks>
/// On .NET Core this is the exact per-thread counter <c>GC.GetAllocatedBytesForCurrentThread</c>.
/// net471's reference assembly does not expose that API, so there it reads the AppDomain-wide
/// <c>AppDomain.MonitoringTotalAllocatedMemorySize</c> counter (monitoring is switched on at first use).
/// That counter advances in allocation-context blocks of about 8 KB and also counts other threads in
/// the domain, so on net471 a delta can only resolve allocations to roughly 8 KB and is an upper bound.
/// </remarks>
internal static class AllocationMeter
{
#if !NETCOREAPP
    static AllocationMeter()
    {
        if (!AppDomain.MonitoringIsEnabled)
        {
            AppDomain.MonitoringIsEnabled = true;
        }
    }
#endif

    /// <summary>
    /// Gets the allocated-bytes counter for the current measurement scope. Only differences between
    /// two readings are meaningful.
    /// </summary>
    public static long GetAllocatedBytes()
    {
#if NETCOREAPP
        return GC.GetAllocatedBytesForCurrentThread();
#else
        return AppDomain.CurrentDomain.MonitoringTotalAllocatedMemorySize;
#endif
    }

    /// <summary>
    /// True when <see cref="GetAllocatedBytes"/> is an exact per-thread counter; false on net471,
    /// where it is AppDomain-wide and rounded to allocation blocks of about 8 KB.
    /// </summary>
    public static bool IsExactPerThread =>
#if NETCOREAPP
        true;
#else
        false;
#endif
}

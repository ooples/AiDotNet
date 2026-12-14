using System.Collections.Concurrent;
using AiDotNet.Enums;
using AiDotNet.Models;

namespace AiDotNet.Helpers;

/// <summary>
/// Keeps an ephemeral license seat leased while this process is alive.
/// </summary>
/// <remarks>
/// <para>An ephemeral seat (a CI job or a throwaway container, see <see cref="LicenseSeatIdentity"/>) is leased for
/// <c>license_keys.ephemeral_activation_lease</c> (2 hours by default, at least 1 hour) after its last validation.
/// Validation is otherwise demand-driven: it runs when the process saves or loads a model. A process that computes
/// for longer than the lease between two such calls would lose its seat to another machine and then fail its next
/// save with <see cref="LicenseKeyStatus.SeatLimitReached"/>.</para>
/// <para>So after a successful online validation in ephemeral mode, the key is tracked here and revalidated every
/// <see cref="RenewalInterval"/> by a background timer, well inside the shortest allowed lease. One timer per key and
/// server; callbacks never overlap. A definitive denial (revoked, expired, invalid, seat limit) stops the renewal;
/// an unreachable server does not, the next tick tries again. The timers run on thread-pool threads, so they never
/// keep the process alive, and they are disposed on process exit. Persistent seats are not tracked: their 7-day lease
/// is renewed by normal use.</para>
/// </remarks>
internal static class EphemeralSeatRenewal
{
    /// <summary>How often a tracked ephemeral seat is revalidated: a quarter of the default 2-hour lease and half
    /// of the 1-hour minimum the server enforces on <c>ephemeral_activation_lease</c>. The effective lease is the
    /// lesser of that and <c>activation_lease</c>, so the margin holds when both are at least an hour.</summary>
    internal static readonly TimeSpan RenewalInterval = TimeSpan.FromMinutes(30);

    private static readonly ConcurrentDictionary<string, Renewal> Renewals = new(StringComparer.Ordinal);

    // Definitive denials a background renewal received, by renewal id. Every validator of the key consults them
    // before it reuses a cached Active result or falls back to a grace window, so a seat lost in the background is
    // not hidden behind a cached Active. A later successful online validation clears the denial.
    private static readonly ConcurrentDictionary<string, LicenseKeyStatus> Denials = new(StringComparer.Ordinal);

    // Acceptances by renewal id: bumped (under CommitGate) whenever the server accepts the key. A renewal reads it
    // before it calls the server and commits a denial only if no acceptance came in meanwhile, so a slow renewal that
    // was denied before a later acceptance cannot store its stale denial or stop the renewal that acceptance kept.
    private static readonly ConcurrentDictionary<string, long> Acceptances = new(StringComparer.Ordinal);
    private static readonly object CommitGate = new();

    static EphemeralSeatRenewal()
    {
        AppDomain.CurrentDomain.ProcessExit += (_, _) => StopAll();
    }

    /// <summary>
    /// Starts renewing the seat of <paramref name="licenseKey"/> if this process holds an ephemeral seat and the
    /// key is validated online. Idempotent per key and server.
    /// </summary>
    internal static void TrackIfEphemeral(AiDotNetLicenseKey licenseKey)
    {
        if (licenseKey is null) throw new ArgumentNullException(nameof(licenseKey));
        if (LicenseSeatIdentity.GetSeatMode() != LicenseSeatMode.Ephemeral) return;
        if (licenseKey.ServerUrl is { } url && url.Trim().Length == 0) return; // offline-only: no server seat

        // A snapshot of the key's configuration, taken once: the id and every renewal use the same server, so a
        // caller that later changes ServerUrl cannot make this registration renew (or record a denial) for another.
        var snapshot = new AiDotNetLicenseKey(licenseKey.Key)
        {
            ServerUrl = licenseKey.ServerUrl,
            Environment = licenseKey.Environment,
            OfflineGracePeriod = licenseKey.OfflineGracePeriod,
            EnableTelemetry = licenseKey.EnableTelemetry
        };

        // A fresh validator per renewal, so its one-hour result cache cannot answer instead of the server.
        Track(RenewalIdFor(snapshot), () => new LicenseValidator(snapshot).Validate().Status, RenewalInterval);
    }

    /// <summary>Tracks <paramref name="id"/>, renewed by <paramref name="renew"/> every <paramref name="interval"/>.
    /// Returns false when it was already tracked.</summary>
    /// <remarks><paramref name="timerFactory"/> creates the repeating timer from its callback and period (a
    /// <see cref="System.Threading.Timer"/> by default); tests pass one they fire by hand.</remarks>
    internal static bool Track(string id, Func<LicenseKeyStatus> renew, TimeSpan interval,
        Func<Action, TimeSpan, IDisposable>? timerFactory = null)
    {
        if (id is null) throw new ArgumentNullException(nameof(id));
        if (renew is null) throw new ArgumentNullException(nameof(renew));
        if (interval <= TimeSpan.Zero) throw new ArgumentOutOfRangeException(nameof(interval));
        if (Renewals.ContainsKey(id)) return false;

        // A renewal owns nothing until Start creates its timer, so one that loses the race is simply dropped.
        var renewal = new Renewal(id, renew, timerFactory ?? CreateTimer);
        if (!Renewals.TryAdd(id, renewal)) return false;

        bool started = false;
        try
        {
            renewal.Start(interval);
            started = true;
            return true;
        }
        finally
        {
            // Start threw: untrack exactly this renewal (never a later one under the same id).
            if (!started)
            {
                ((System.Collections.Generic.ICollection<System.Collections.Generic.KeyValuePair<string, Renewal>>)Renewals)
                    .Remove(new System.Collections.Generic.KeyValuePair<string, Renewal>(id, renewal));
            }
        }
    }

    private static IDisposable CreateTimer(Action callback, TimeSpan interval) =>
        new System.Threading.Timer(_ => callback(), null, interval, interval);

    internal static bool IsTracked(string id) => Renewals.ContainsKey(id);

    /// <summary>The definitive denial a background renewal of <paramref name="licenseKey"/> received, if any.</summary>
    internal static bool TryGetDenial(AiDotNetLicenseKey licenseKey, out LicenseKeyStatus status)
    {
        if (licenseKey is null) throw new ArgumentNullException(nameof(licenseKey));
        status = default;
        return !Denials.IsEmpty && Denials.TryGetValue(RenewalIdFor(licenseKey), out status);
    }

    /// <summary>Forgets a recorded renewal denial: the server has since accepted the key.</summary>
    internal static void ClearDenial(AiDotNetLicenseKey licenseKey)
    {
        if (licenseKey is null) throw new ArgumentNullException(nameof(licenseKey));
        ClearDenial(RenewalIdFor(licenseKey));
    }

    /// <summary>Records that the server accepted <paramref name="id"/>: forgets its denial and invalidates any
    /// renewal decision taken before now.</summary>
    internal static void ClearDenial(string id)
    {
        lock (CommitGate)
        {
            Acceptances.AddOrUpdate(id, 1, (_, generation) => generation + 1);
            Denials.TryRemove(id, out _);
        }
    }

    private static long AcceptanceGeneration(string id) => Acceptances.TryGetValue(id, out var generation) ? generation : 0;

    // Stores a renewal's denial and stops its renewal, unless the server accepted the key after that renewal began.
    private static bool CommitDenial(string id, long observedGeneration, LicenseKeyStatus status)
    {
        lock (CommitGate)
        {
            if (AcceptanceGeneration(id) != observedGeneration) return false;
            Denials[id] = status;
            Stop(id);
            return true;
        }
    }

    internal static bool IsDenied(string id) => Denials.ContainsKey(id);

    /// <summary>Runs one renewal of <paramref name="id"/> now, as its timer would. Returns false when it is not
    /// tracked or another renewal of it is in progress.</summary>
    internal static bool RenewNow(string id) => Renewals.TryGetValue(id, out var renewal) && renewal.Renew();

    internal static void Stop(string id)
    {
        if (Renewals.TryRemove(id, out var renewal)) renewal.Cancel();
    }

    private static void StopAll()
    {
        foreach (var id in Renewals.Keys) Stop(id);
    }

    // The key itself is never part of an id that could be logged: only its hash.
    internal static string RenewalIdFor(AiDotNetLicenseKey licenseKey)
    {
        byte[] hash;
        using (var sha = System.Security.Cryptography.SHA256.Create())
        {
            hash = sha.ComputeHash(System.Text.Encoding.UTF8.GetBytes(licenseKey.Key + "\n" + (licenseKey.ServerUrl ?? string.Empty)));
        }

        return BitConverter.ToString(hash).Replace("-", string.Empty);
    }

    /// <summary>
    /// Fatal runtime errors (out of memory, stack overflow, access violation, thread abort) that no license check may
    /// treat as a server outage. Shared with <see cref="LicenseValidator"/>, so validation and renewal classify the
    /// same failures the same way.
    /// </summary>
    internal static bool IsFatal(Exception ex) =>
        ex is OutOfMemoryException or StackOverflowException or AccessViolationException
            or System.Threading.ThreadAbortException;

    private static bool IsDefinitiveDenial(LicenseKeyStatus status) =>
        status is LicenseKeyStatus.Revoked or LicenseKeyStatus.Expired or LicenseKeyStatus.Invalid
            or LicenseKeyStatus.SeatLimitReached;

    private sealed class Renewal
    {
        private readonly string _id;
        private readonly Func<LicenseKeyStatus> _renew;
        private readonly Func<Action, TimeSpan, IDisposable> _timerFactory;
        private readonly object _timerGate = new();
        private IDisposable? _timer;
        private int _running;
        private int _cancelled;

        public Renewal(string id, Func<LicenseKeyStatus> renew, Func<Action, TimeSpan, IDisposable> timerFactory)
        {
            _id = id;
            _renew = renew;
            _timerFactory = timerFactory;
        }

        public void Start(TimeSpan interval)
        {
            var timer = _timerFactory(() => Renew(), interval);
            IDisposable? replaced;
            lock (_timerGate)
            {
                replaced = _timer;
                _timer = timer;
            }

            replaced?.Dispose();

            // Stopped while starting (Stop ran between registration and here): release the timer just created.
            if (System.Threading.Volatile.Read(ref _cancelled) != 0) Cancel();
        }

        /// <summary>One renewal; false when another one is still running.</summary>
        public bool Renew()
        {
            // A tick already queued when the renewal was stopped (a disposed timer can still deliver one) does nothing.
            if (System.Threading.Volatile.Read(ref _cancelled) != 0) return false;
            if (System.Threading.Interlocked.CompareExchange(ref _running, 1, 0) != 0) return false;
            try
            {
                long observedGeneration = AcceptanceGeneration(_id);
                LicenseKeyStatus status;
                try
                {
                    status = _renew();
                }
                catch (Exception ex) when (!IsFatal(ex))
                {
                    // Any non-fatal failure of a renewal (network, TLS, a malformed reply, ...) is treated like an
                    // unreachable server: the next tick tries again. Fatal runtime errors propagate.
                    System.Diagnostics.Trace.TraceWarning("EphemeralSeatRenewal: renewal failed: " + ex.GetType().Name);
                    return true;
                }

                if (IsDefinitiveDenial(status) && CommitDenial(_id, observedGeneration, status))
                {
                    System.Diagnostics.Trace.TraceWarning(
                        "EphemeralSeatRenewal: the license server denied the seat renewal (" + status + "); renewal stopped.");
                }

                return true;
            }
            finally
            {
                System.Threading.Volatile.Write(ref _running, 0);
            }
        }

        /// <summary>Stops and releases the timer; a renewal that was never started has none.</summary>
        public void Cancel()
        {
            System.Threading.Volatile.Write(ref _cancelled, 1);
            IDisposable? timer;
            lock (_timerGate)
            {
                timer = _timer;
                _timer = null;
            }

            timer?.Dispose();
        }
    }
}

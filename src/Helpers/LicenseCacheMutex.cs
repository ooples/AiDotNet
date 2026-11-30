namespace AiDotNet.Helpers;

/// <summary>Bounds cross-process waits on the synchronous license cache file operations.</summary>
internal sealed class LicenseCacheMutex : IDisposable
{
    private readonly System.Threading.Mutex _mutex;

    private LicenseCacheMutex(System.Threading.Mutex mutex) => _mutex = mutex;

    internal static LicenseCacheMutex Acquire(string name)
    {
        var mutex = new System.Threading.Mutex(false, name);
        try
        {
            if (!mutex.WaitOne(TimeSpan.FromSeconds(5)))
                throw new TimeoutException("Timed out waiting for the license cache mutex.");
        }
        catch (System.Threading.AbandonedMutexException)
        {
            // The waiting thread now owns the mutex.
        }
        catch
        {
            mutex.Dispose();
            throw;
        }
        return new LicenseCacheMutex(mutex);
    }

    public void Dispose()
    {
        _mutex.ReleaseMutex();
        _mutex.Dispose();
    }
}

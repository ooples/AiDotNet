using System.Collections.Generic;
using AiDotNet.Caching;
using AiDotNet.Enums;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Caching;

// The store reports an evicted value so its owner can reuse it. A value stored under two keys is still in the store
// after one key is evicted, so it must not be reported until the last key holding it goes.
public class BoundedEvictingStoreSharedValueTests
{
    private sealed class Entry
    {
    }

    [Theory]
    [InlineData(CacheEvictionPolicy.FIFO)]
    [InlineData(CacheEvictionPolicy.LRU)]
    [InlineData(CacheEvictionPolicy.LFU)]
    public void AValueUnderTwoKeys_IsReportedOnlyWhenItsLastKeyIsEvicted(CacheEvictionPolicy policy)
    {
        var store = new BoundedEvictingStore<Entry>(1, policy);
        var reported = new List<Entry>();
        store.Evicted = reported.Add;
        var shared = new Entry();

        store.Set("outer", shared);
        store.Set("inner", shared);   // evicts "outer"; the value is still held under "inner"

        Assert.Empty(reported);
        Assert.Equal(1, store.Count);   // a read here would count as a use and change the LFU victim

        store.Set("next", new Entry());   // evicts "inner", the last key holding it

        Assert.Equal(new[] { shared }, reported);
    }

    [Fact]
    public void AHitCallback_RunsOnlyForAValueStillInTheStore()
    {
        var store = new BoundedEvictingStore<Entry>(1, CacheEvictionPolicy.FIFO);
        var seen = new List<Entry>();
        var first = new Entry();
        store.Set("a", first);

        Assert.Same(first, store.Get("a", seen.Add));
        store.Set("b", new Entry());
        Assert.Null(store.Get("a", seen.Add));

        Assert.Equal(new[] { first }, seen);
    }
}

using System;
using AiDotNet.Inference.PagedAttention;
using AiDotNet.Inference.Quantization;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.Inference;

/// <summary>
/// Unit tests for PagedAttention components.
/// </summary>
public class BlockManagerTests
{
    [Fact(Timeout = 60000)]
    public async Task BlockManager_Creation_InitializesCorrectly()
    {
        // Arrange & Act
        var config = new BlockManagerConfig
        {
            BlockSize = 16,
            NumBlocks = 100,
            NumLayers = 32,
            NumHeads = 32,
            HeadDimension = 128
        };
        var manager = new BlockManager<float>(config);

        // Assert
        Assert.Equal(100, manager.TotalBlocks);
        Assert.Equal(100, manager.FreeBlockCount);
        Assert.Equal(0, manager.AllocatedBlockCount);
        Assert.Equal(0, manager.MemoryUtilization);
    }

    [Fact(Timeout = 60000)]
    public async Task BlockManager_AllocateBlock_DecrementsFreeCount()
    {
        // Arrange
        var config = new BlockManagerConfig { NumBlocks = 10 };
        var manager = new BlockManager<float>(config);

        // Act
        int blockId = manager.AllocateBlock();

        // Assert
        Assert.True(blockId >= 0);
        Assert.Equal(9, manager.FreeBlockCount);
        Assert.Equal(1, manager.AllocatedBlockCount);
    }

    [Fact(Timeout = 60000)]
    public async Task BlockManager_AllocateBlocks_AllocatesMultiple()
    {
        // Arrange
        var config = new BlockManagerConfig { NumBlocks = 20 };
        var manager = new BlockManager<float>(config);

        // Act
        var blocks = manager.AllocateBlocks(5);

        // Assert
        Assert.NotNull(blocks);
        Assert.Equal(5, blocks.Length);
        Assert.Equal(15, manager.FreeBlockCount);
        Assert.Equal(5, manager.AllocatedBlockCount);
    }

    [Fact(Timeout = 60000)]
    public async Task BlockManager_AllocateBlocks_ReturnsNullWhenNotEnough()
    {
        // Arrange
        var config = new BlockManagerConfig { NumBlocks = 5 };
        var manager = new BlockManager<float>(config);

        // Act
        var blocks = manager.AllocateBlocks(10);

        // Assert
        Assert.Null(blocks);
        Assert.Equal(5, manager.FreeBlockCount); // No change
    }

    [Fact(Timeout = 60000)]
    public async Task BlockManager_FreeBlock_ReturnsToPool()
    {
        // Arrange
        var config = new BlockManagerConfig { NumBlocks = 10 };
        var manager = new BlockManager<float>(config);
        int blockId = manager.AllocateBlock();

        // Act
        manager.FreeBlock(blockId);

        // Assert
        Assert.Equal(10, manager.FreeBlockCount);
        Assert.Equal(0, manager.AllocatedBlockCount);
    }

    [Fact(Timeout = 60000)]
    public async Task BlockManager_AddReference_IncreasesRefCount()
    {
        // Arrange
        var config = new BlockManagerConfig { NumBlocks = 10 };
        var manager = new BlockManager<float>(config);
        int blockId = manager.AllocateBlock();

        // Act
        manager.AddReference(blockId);

        // Assert
        Assert.Equal(2, manager.GetReferenceCount(blockId));
    }

    [Fact(Timeout = 60000)]
    public async Task BlockManager_FreeBlock_WithMultipleRefs_OnlyDecrementsRef()
    {
        // Arrange
        var config = new BlockManagerConfig { NumBlocks = 10 };
        var manager = new BlockManager<float>(config);
        int blockId = manager.AllocateBlock();
        manager.AddReference(blockId); // ref count = 2

        // Act
        manager.FreeBlock(blockId);

        // Assert
        Assert.Equal(1, manager.GetReferenceCount(blockId));
        Assert.Equal(9, manager.FreeBlockCount); // Still allocated
    }

    [Fact(Timeout = 60000)]
    public async Task BlockManager_CopyOnWrite_CreatesNewBlock()
    {
        // Arrange
        var config = new BlockManagerConfig { NumBlocks = 10 };
        var manager = new BlockManager<float>(config);
        int blockId = manager.AllocateBlock();
        manager.AddReference(blockId); // ref count = 2

        // Act
        int newBlockId = manager.CopyOnWrite(blockId);

        // Assert
        Assert.NotEqual(blockId, newBlockId);
        Assert.Equal(1, manager.GetReferenceCount(blockId));
        Assert.Equal(1, manager.GetReferenceCount(newBlockId));
    }

    [Fact(Timeout = 60000)]
    public async Task BlockManager_CopyOnWrite_NoopForSingleRef()
    {
        // Arrange
        var config = new BlockManagerConfig { NumBlocks = 10 };
        var manager = new BlockManager<float>(config);
        int blockId = manager.AllocateBlock();

        // Act
        int result = manager.CopyOnWrite(blockId);

        // Assert
        Assert.Equal(blockId, result); // Same block returned
    }

    [Fact(Timeout = 60000)]
    public async Task BlockManager_CopyOnWrite_CopyFailure_LeavesRefCountsAndPoolUnchanged()
    {
        await Task.Yield();
        var manager = new BlockManager<float>(new BlockManagerConfig { NumBlocks = 4 });
        int blockId = manager.AllocateBlock();
        manager.AddReference(blockId); // shared: ref count = 2
        int freeBefore = manager.FreeBlockCount;

        // The copy callback (e.g. lazily allocating the destination's storage) fails.
        Assert.Throws<InvalidOperationException>(() =>
            manager.CopyOnWrite(blockId, (_, _) => throw new InvalidOperationException("copy failed")));

        // Nothing committed: the source is still shared and the reserved destination went back to the pool.
        Assert.Equal(2, manager.GetReferenceCount(blockId));
        Assert.Equal(freeBefore, manager.FreeBlockCount);
        Assert.Equal(0, manager.GetStats().CopyOnWriteCount);

        // A retry performs a real copy-on-write.
        int copied = -1;
        int newBlockId = manager.CopyOnWrite(blockId, (_, dst) => copied = dst);
        Assert.NotEqual(blockId, newBlockId);
        Assert.Equal(newBlockId, copied);
        Assert.Equal(1, manager.GetReferenceCount(blockId));
        Assert.Equal(1, manager.GetReferenceCount(newBlockId));
        Assert.Equal(freeBefore - 1, manager.FreeBlockCount);
    }

    [Fact(Timeout = 60000)]
    public async Task BlockManager_CanAllocate_ChecksAvailability()
    {
        // Arrange
        var config = new BlockManagerConfig { NumBlocks = 5 };
        var manager = new BlockManager<float>(config);
        manager.AllocateBlocks(3);

        // Assert
        Assert.True(manager.CanAllocate(2));
        Assert.False(manager.CanAllocate(3));
    }

    [Fact(Timeout = 60000)]
    public async Task BlockManager_BlocksForTokens_CalculatesCorrectly()
    {
        // Arrange
        var config = new BlockManagerConfig { BlockSize = 16, NumBlocks = 100 };
        var manager = new BlockManager<float>(config);

        // Assert
        Assert.Equal(1, manager.BlocksForTokens(1));
        Assert.Equal(1, manager.BlocksForTokens(16));
        Assert.Equal(2, manager.BlocksForTokens(17));
        Assert.Equal(7, manager.BlocksForTokens(100));
    }

    [Fact(Timeout = 60000)]
    public async Task BlockManager_GetStats_ReturnsCorrectStats()
    {
        // Arrange
        var config = new BlockManagerConfig { BlockSize = 16, NumBlocks = 100 };
        var manager = new BlockManager<float>(config);
        manager.AllocateBlocks(25);

        // Act
        var stats = manager.GetStats();

        // Assert
        Assert.Equal(100, stats.TotalBlocks);
        Assert.Equal(25, stats.AllocatedBlocks);
        Assert.Equal(75, stats.FreeBlocks);
        Assert.Equal(0.25, stats.MemoryUtilization, 0.001);
    }

    [Fact(Timeout = 60000)]
    public async Task BlockManager_Reset_FreesAllBlocks()
    {
        // Arrange
        var config = new BlockManagerConfig { NumBlocks = 50 };
        var manager = new BlockManager<float>(config);
        manager.AllocateBlocks(30);

        // Act
        manager.Reset();

        // Assert
        Assert.Equal(50, manager.FreeBlockCount);
        Assert.Equal(0, manager.AllocatedBlockCount);
    }
}

/// <summary>
/// Tests for BlockTable.
/// </summary>
public class BlockTableTests
{
    [Fact(Timeout = 60000)]
    public async Task BlockTable_Creation_InitializesEmpty()
    {
        // Act
        var table = new BlockTable(1, 16);

        // Assert
        Assert.Equal(1, table.SequenceId);
        Assert.Equal(16, table.BlockSize);
        Assert.Equal(0, table.NumLogicalBlocks);
        Assert.Equal(0, table.Capacity);
    }

    [Fact(Timeout = 60000)]
    public async Task BlockTable_AppendBlock_IncreasesCapacity()
    {
        // Arrange
        var table = new BlockTable(1, 16);

        // Act
        table.AppendBlock(5);
        table.AppendBlock(10);

        // Assert
        Assert.Equal(2, table.NumLogicalBlocks);
        Assert.Equal(32, table.Capacity);
    }

    [Fact(Timeout = 60000)]
    public async Task BlockTable_GetPhysicalBlock_ReturnsCorrectId()
    {
        // Arrange
        var table = new BlockTable(1, 16);
        table.AppendBlocks(new[] { 5, 10, 15 });

        // Assert
        Assert.Equal(5, table.GetPhysicalBlock(0));
        Assert.Equal(10, table.GetPhysicalBlock(1));
        Assert.Equal(15, table.GetPhysicalBlock(2));
    }

    [Fact(Timeout = 60000)]
    public async Task BlockTable_GetBlockAndOffset_CalculatesCorrectly()
    {
        // Arrange
        var table = new BlockTable(1, 16);
        table.AppendBlocks(new[] { 5, 10, 15 });

        // Assert
        Assert.Equal((5, 0), table.GetBlockAndOffset(0));
        Assert.Equal((5, 15), table.GetBlockAndOffset(15));
        Assert.Equal((10, 0), table.GetBlockAndOffset(16));
        Assert.Equal((10, 5), table.GetBlockAndOffset(21));
        Assert.Equal((15, 0), table.GetBlockAndOffset(32));
    }

    [Fact(Timeout = 60000)]
    public async Task BlockTable_ReplaceBlock_UpdatesMapping()
    {
        // Arrange
        var table = new BlockTable(1, 16);
        table.AppendBlocks(new[] { 5, 10, 15 });

        // Act
        int oldId = table.ReplaceBlock(1, 99);

        // Assert
        Assert.Equal(10, oldId);
        Assert.Equal(99, table.GetPhysicalBlock(1));
    }

    [Fact(Timeout = 60000)]
    public async Task BlockTable_RemoveLastBlock_DecreasesCapacity()
    {
        // Arrange
        var table = new BlockTable(1, 16);
        table.AppendBlocks(new[] { 5, 10, 15 });

        // Act
        int removed = table.RemoveLastBlock();

        // Assert
        Assert.Equal(15, removed);
        Assert.Equal(2, table.NumLogicalBlocks);
        Assert.Equal(32, table.Capacity);
    }

    [Fact(Timeout = 60000)]
    public async Task BlockTable_Copy_CreatesShallowCopy()
    {
        // Arrange
        var table = new BlockTable(1, 16);
        table.AppendBlocks(new[] { 5, 10, 15 });

        // Act
        var copy = table.Copy(2);

        // Assert
        Assert.Equal(2, copy.SequenceId);
        Assert.Equal(table.NumLogicalBlocks, copy.NumLogicalBlocks);
        Assert.Equal(table.GetPhysicalBlock(0), copy.GetPhysicalBlock(0));
    }

    [Fact(Timeout = 60000)]
    public async Task BlockTable_TruncateTo_RemovesExcessBlocks()
    {
        // Arrange
        var table = new BlockTable(1, 16);
        table.AppendBlocks(new[] { 5, 10, 15, 20 });

        // Act
        var removed = table.TruncateTo(2);

        // Assert
        Assert.Equal(2, removed.Count);
        Assert.Contains(20, removed);
        Assert.Contains(15, removed);
        Assert.Equal(2, table.NumLogicalBlocks);
    }

    [Fact(Timeout = 60000)]
    public async Task BlockTable_BlocksNeededFor_CalculatesCorrectly()
    {
        // Arrange
        var table = new BlockTable(1, 16);

        // Assert
        Assert.Equal(1, table.BlocksNeededFor(1));
        Assert.Equal(1, table.BlocksNeededFor(16));
        Assert.Equal(2, table.BlocksNeededFor(17));
        Assert.Equal(10, table.BlocksNeededFor(160));
    }
}

/// <summary>
/// Tests for BlockTableManager.
/// </summary>
public class BlockTableManagerTests
{
    [Fact(Timeout = 60000)]
    public async Task BlockTableManager_CreateBlockTable_AllocatesInitialBlocks()
    {
        // Arrange
        var blockManager = new BlockManager<float>(new BlockManagerConfig { NumBlocks = 100 });
        var tableManager = new BlockTableManager<float>(blockManager);

        // Act
        var table = tableManager.CreateBlockTable(1, 5);

        // Assert
        Assert.NotNull(table);
        Assert.Equal(5, table.NumLogicalBlocks);
        Assert.Equal(1, tableManager.ActiveTableCount);
    }

    [Fact(Timeout = 60000)]
    public async Task BlockTableManager_GetBlockTable_ReturnsExisting()
    {
        // Arrange
        var blockManager = new BlockManager<float>(new BlockManagerConfig { NumBlocks = 100 });
        var tableManager = new BlockTableManager<float>(blockManager);
        tableManager.CreateBlockTable(1, 2);

        // Act
        var table = tableManager.GetBlockTable(1);

        // Assert
        Assert.NotNull(table);
        Assert.Equal(1, table.SequenceId);
    }

    [Fact(Timeout = 60000)]
    public async Task BlockTableManager_FreeBlockTable_ReleasesBlocks()
    {
        // Arrange
        var blockManager = new BlockManager<float>(new BlockManagerConfig { NumBlocks = 100 });
        var tableManager = new BlockTableManager<float>(blockManager);
        tableManager.CreateBlockTable(1, 10);

        // Act
        tableManager.FreeBlockTable(1);

        // Assert
        Assert.Null(tableManager.GetBlockTable(1));
        Assert.Equal(100, blockManager.FreeBlockCount);
    }

    [Fact(Timeout = 60000)]
    public async Task BlockTableManager_ForkBlockTable_SharesBlocks()
    {
        // Arrange
        var blockManager = new BlockManager<float>(new BlockManagerConfig { NumBlocks = 100, BlockSize = 16 });
        var tableManager = new BlockTableManager<float>(blockManager);
        var sourceTable = tableManager.CreateBlockTable(1, 5);

        // Act
        var forkedTable = tableManager.ForkBlockTable(1, 2);

        // Assert
        Assert.NotNull(forkedTable);
        Assert.Equal(5, forkedTable.NumLogicalBlocks);
        // Blocks should be shared (ref count increased)
        Assert.Equal(2, blockManager.GetReferenceCount((sourceTable ?? throw new InvalidOperationException("sourceTable is null where it is required.")).GetPhysicalBlock(0)));
    }

    [Fact(Timeout = 60000)]
    public async Task BlockTableManager_EnsureCapacity_AllocatesMoreBlocks()
    {
        // Arrange
        var blockManager = new BlockManager<float>(new BlockManagerConfig { NumBlocks = 100, BlockSize = 16 });
        var tableManager = new BlockTableManager<float>(blockManager);
        tableManager.CreateBlockTable(1, 2); // 32 tokens capacity

        // Act
        bool success = tableManager.EnsureCapacity(1, 50); // Need 4 blocks total

        // Assert
        Assert.True(success);
        var table = tableManager.GetBlockTable(1);
        Assert.True((table ?? throw new InvalidOperationException("table is null where it is required.")).NumLogicalBlocks >= 4);
    }
}

/// <summary>
/// Tests for PagedKVCache.
/// </summary>
public class PagedKVCacheTests
{
    [Fact(Timeout = 60000)]
    public async Task PagedKVCache_FromAOneGigabyteBudget_AllocatesOnlyTheBlocksItUses()
    {
        await Task.Yield();
        // The serving default: a 1 GiB budget for a small model is about a million blocks. Allocating them all at
        // construction made each cache cost the whole budget and threw OutOfMemoryException under memory pressure.
        var cache = PagedKVCache<float>.FromMemorySize(1024L * 1024 * 1024, numLayers: 1, numHeads: 2, headDim: 4, blockSize: 16);
        Assert.True(cache.AllocateSequence(1, 0));
        var key = new float[] { 1, 2, 3, 4, 5, 6, 7, 8 };
        cache.WriteKey(1, 0, 0, key);
        var read = new float[8];
        cache.ReadKey(1, 0, 0, read);

        Assert.Equal(key, read);
        Assert.Equal(1 << 20, cache.Config.NumBlocks);
        Assert.Equal(1, cache.AllocatedStorageBlockCount);
    }

    [Fact(Timeout = 60000)]
    public async Task PagedKVCache_UnwrittenPositionReadsAsZero()
    {
        await Task.Yield();
        var cache = new PagedKVCache<float>(new PagedKVCacheConfig { BlockSize = 4, NumBlocks = 8, NumLayers = 1, NumHeads = 1, HeadDimension = 2 });
        Assert.True(cache.AllocateSequence(7, 4));
        var value = new float[] { 9, 9 };
        cache.ReadValue(7, 3, 0, value);
        Assert.Equal(new float[] { 0, 0 }, value);
        Assert.All(cache.GetStorageBlocks(), block => Assert.Equal(4 * 1 * 2 * 1 * 2, block.Length));
    }

    [Fact(Timeout = 60000)]
    public async Task PagedKVCache_Creation_InitializesCorrectly()
    {
        // Arrange & Act
        var config = new PagedKVCacheConfig
        {
            BlockSize = 16,
            NumBlocks = 100,
            NumLayers = 12,
            NumHeads = 12,
            HeadDimension = 64
        };
        var cache = new PagedKVCache<float>(config);

        // Assert
        Assert.Equal(0, cache.ActiveSequenceCount);
        Assert.NotNull(cache.BlockManager);
        Assert.NotNull(cache.BlockTableManager);
    }

    [Fact(Timeout = 60000)]
    public async Task PagedKVCache_AllocateSequence_CreatesEntry()
    {
        // Arrange
        var config = new PagedKVCacheConfig
        {
            BlockSize = 16,
            NumBlocks = 100,
            NumLayers = 2,
            NumHeads = 4,
            HeadDimension = 8
        };
        var cache = new PagedKVCache<float>(config);

        // Act
        bool success = cache.AllocateSequence(1, 32); // 2 blocks needed

        // Assert
        Assert.True(success);
        Assert.Equal(1, cache.ActiveSequenceCount);
        Assert.Equal(32, cache.GetSequenceLength(1));
    }

    [Fact(Timeout = 60000)]
    public async Task PagedKVCache_ExtendSequence_IncreasesLength()
    {
        // Arrange
        var config = new PagedKVCacheConfig
        {
            BlockSize = 16,
            NumBlocks = 100,
            NumLayers = 2,
            NumHeads = 4,
            HeadDimension = 8
        };
        var cache = new PagedKVCache<float>(config);
        cache.AllocateSequence(1, 16);

        // Act
        bool success = cache.ExtendSequence(1, 20);

        // Assert
        Assert.True(success);
        Assert.Equal(36, cache.GetSequenceLength(1));
    }

    [Fact(Timeout = 60000)]
    public async Task PagedKVCache_EvictBlocksBelow_FreesLeadingBlocks_KeepsWindowReadable_AndIsIdempotent()
    {
        await Task.Yield();
        var config = new PagedKVCacheConfig
        {
            BlockSize = 4,
            NumBlocks = 100,
            NumLayers = 1,
            NumHeads = 2,
            HeadDimension = 2
        };
        var cache = new PagedKVCache<float>(config);
        cache.AllocateSequence(1, 40); // 40 tokens / 4 per block => 10 blocks

        int hd = config.NumHeads * config.HeadDimension; // 4 values per position
        for (int pos = 0; pos < 40; pos++)
        {
            var key = new float[hd];
            for (int i = 0; i < hd; i++) key[i] = pos * 100 + i; // distinct per position
            cache.WriteKey(1, pos, 0, key);
        }
        int before = cache.BlockManager.AllocatedBlockCount;

        // Keep positions >= 24: logical blocks 0..5 (positions 0..23) are entirely below the window => 6 freed.
        int freed = cache.EvictBlocksBelow(1, 24);
        Assert.Equal(6, freed);
        Assert.Equal(before - 6, cache.BlockManager.AllocatedBlockCount);

        // Idempotent: a second eviction at the same window frees nothing.
        Assert.Equal(0, cache.EvictBlocksBelow(1, 24));

        // Absolute-position indexing is preserved (no rebasing): a surviving position still reads its data.
        var read = new float[hd];
        cache.ReadKey(1, 30, 0, read);
        for (int i = 0; i < hd; i++) Assert.Equal(30 * 100 + i, read[i]);

        // Logical length is unchanged.
        Assert.Equal(40, cache.GetSequenceLength(1));
    }

    [Fact(Timeout = 60000)]
    public async Task PagedKVCache_FreeSequence_RemovesEntry()
    {
        // Arrange
        var config = new PagedKVCacheConfig
        {
            BlockSize = 16,
            NumBlocks = 100,
            NumLayers = 2,
            NumHeads = 4,
            HeadDimension = 8
        };
        var cache = new PagedKVCache<float>(config);
        cache.AllocateSequence(1, 32);

        // Act
        cache.FreeSequence(1);

        // Assert
        Assert.Equal(0, cache.ActiveSequenceCount);
        Assert.Equal(0, cache.GetSequenceLength(1));
    }

    [Fact(Timeout = 60000)]
    public async Task PagedKVCache_ForkSequence_CreatesSharedCopy()
    {
        // Arrange
        var config = new PagedKVCacheConfig
        {
            BlockSize = 16,
            NumBlocks = 100,
            NumLayers = 2,
            NumHeads = 4,
            HeadDimension = 8
        };
        var cache = new PagedKVCache<float>(config);
        cache.AllocateSequence(1, 32);

        // Act
        bool success = cache.ForkSequence(1, 2);

        // Assert
        Assert.True(success);
        Assert.Equal(2, cache.ActiveSequenceCount);
        Assert.Equal(32, cache.GetSequenceLength(2));
    }

    [Fact(Timeout = 60000)]
    public async Task PagedKVCache_Write_SharedBlockWithNoFreeBlockForCopy_ThrowsAndKeepsSharedData()
    {
        await Task.Yield();
        var config = new PagedKVCacheConfig { BlockSize = 4, NumBlocks = 1, NumLayers = 1, NumHeads = 1, HeadDimension = 2 };
        var cache = new PagedKVCache<float>(config);
        Assert.True(cache.AllocateSequence(1, 4));
        cache.WriteKey(1, 0, 0, new float[] { 1f, 2f });
        Assert.True(cache.ForkSequence(1, 2)); // block shared by both sequences; the pool is now empty

        // Copy-on-write cannot get a private block: the write must fail rather than land in the shared block.
        Assert.Throws<InvalidOperationException>(() => cache.WriteKey(2, 0, 0, new float[] { 9f, 9f }));
        Assert.Throws<InvalidOperationException>(() => cache.WriteValue(2, 0, 0, new float[] { 9f, 9f }));

        var read = new float[2];
        cache.ReadKey(1, 0, 0, read);
        Assert.Equal(new[] { 1f, 2f }, read);
    }

    [Fact(Timeout = 60000)]
    public async Task PagedKVCache_WriteReadKey_RoundTrips()
    {
        // Arrange
        var config = new PagedKVCacheConfig
        {
            BlockSize = 16,
            NumBlocks = 100,
            NumLayers = 2,
            NumHeads = 4,
            HeadDimension = 8
        };
        var cache = new PagedKVCache<float>(config);
        cache.AllocateSequence(1, 16);

        var keyData = new float[4 * 8]; // num_heads * head_dim
        for (int i = 0; i < keyData.Length; i++) keyData[i] = i * 0.1f;

        // Act
        cache.WriteKey(1, 5, 0, keyData);
        var readKey = new float[4 * 8];
        cache.ReadKey(1, 5, 0, readKey);

        // Assert
        for (int i = 0; i < keyData.Length; i++)
        {
            Assert.Equal(keyData[i], readKey[i], 4);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task PagedKVCache_WriteReadValue_RoundTrips()
    {
        // Arrange
        var config = new PagedKVCacheConfig
        {
            BlockSize = 16,
            NumBlocks = 100,
            NumLayers = 2,
            NumHeads = 4,
            HeadDimension = 8
        };
        var cache = new PagedKVCache<float>(config);
        cache.AllocateSequence(1, 16);

        var valueData = new float[4 * 8];
        for (int i = 0; i < valueData.Length; i++) valueData[i] = i * 0.2f;

        // Act
        cache.WriteValue(1, 10, 1, valueData);
        var readValue = new float[4 * 8];
        cache.ReadValue(1, 10, 1, readValue);

        // Assert
        for (int i = 0; i < valueData.Length; i++)
        {
            Assert.Equal(valueData[i], readValue[i], 4);
        }
    }

    [Theory(Timeout = 60000)]
    [InlineData(false)] // ComputeAttention (non-tiled)
    [InlineData(true)]  // ComputeTiledPagedAttention
    public async Task PagedAttentionKernel_SlidingWindow_AttendsOnlyToRecentKeys(bool tiled)
    {
        await Task.Yield();
        // 1 head, headDim 4, one layer, 10 cached tokens. All KEYS are identical so the softmax is uniform
        // over whatever positions are attended; the output is therefore the MEAN of the attended VALUES.
        var config = new PagedKVCacheConfig { BlockSize = 16, NumBlocks = 8, NumLayers = 1, NumHeads = 1, HeadDimension = 4 };
        var cache = new PagedKVCache<float>(config);
        const int seqLen = 10;
        cache.AllocateSequence(1, seqLen);

        var key = new float[] { 1f, 1f, 1f, 1f };
        var lowValue = new float[] { 0f, 0f, 0f, 0f };   // positions 0..5
        var highValue = new float[] { 1f, 1f, 1f, 1f };  // positions 6..9
        for (int pos = 0; pos < seqLen; pos++)
        {
            cache.WriteKey(1, pos, 0, key);
            cache.WriteValue(1, pos, 0, pos < 6 ? lowValue : highValue);
        }

        var query = new float[] { 1f, 1f, 1f, 1f };
        const float scale = 0.5f; // 1/sqrt(4)

        float[] Run(int windowSize)
        {
            var kernel = new PagedAttentionKernel<float>(cache, new PagedAttentionConfig
            {
                NumHeads = 1, HeadDimension = 4, BlockSize = 16, WindowSize = windowSize
            });
            var output = new float[4];
            if (tiled)
                kernel.ComputeTiledPagedAttention(query, 1, 0, output, scale);
            else
                kernel.ComputeAttention(query, 1, 0, output, scale);
            return output;
        }

        // Full causal attention: mean over all 10 positions = 4 highs / 10 = 0.4.
        var full = Run(0);
        // Sliding window of 4: attends only positions 6..9 (all highValue) => mean = 1.0.
        var windowed = Run(4);

        for (int d = 0; d < 4; d++)
        {
            Assert.Equal(0.4f, full[d], 3);
            Assert.Equal(1.0f, windowed[d], 3);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task CompositePagedKVCache_FansAllocateExtendTruncateFree_ToAllRanks()
    {
        await Task.Yield();
        // Two per-rank caches (tensor-parallel serving) behind one composite the scheduler drives.
        static PagedKVCacheConfig Cfg() => new() { BlockSize = 16, NumBlocks = 100, NumLayers = 1, NumHeads = 2, HeadDimension = 4 };
        var r0 = new PagedKVCache<float>(Cfg());
        var r1 = new PagedKVCache<float>(Cfg());
        var comp = new CompositePagedKVCache<float>(new[] { r0, r1 });

        Assert.True(comp.AllocateSequence(1, 20));
        Assert.Equal(20, r0.GetSequenceLength(1));
        Assert.Equal(20, r1.GetSequenceLength(1));
        Assert.Equal(20, comp.GetSequenceLength(1)); // answered from rank 0

        Assert.True(comp.ExtendSequence(1, 5));
        Assert.Equal(25, r0.GetSequenceLength(1));
        Assert.Equal(25, r1.GetSequenceLength(1));

        Assert.True(comp.TruncateSequence(1, 10));
        Assert.Equal(10, r0.GetSequenceLength(1));
        Assert.Equal(10, r1.GetSequenceLength(1));

        comp.FreeSequence(1);
        Assert.Equal(0, r0.ActiveSequenceCount);
        Assert.Equal(0, r1.ActiveSequenceCount);
    }

    [Fact(Timeout = 60000)]
    public async Task PagedKVCache_GetStats_ReturnsValidStats()
    {
        // Arrange
        var config = new PagedKVCacheConfig
        {
            BlockSize = 16,
            NumBlocks = 100,
            NumLayers = 2,
            NumHeads = 4,
            HeadDimension = 8
        };
        var cache = new PagedKVCache<float>(config);
        cache.AllocateSequence(1, 32);
        cache.AllocateSequence(2, 48);

        // Act
        var stats = cache.GetStats();

        // Assert
        Assert.Equal(2, stats.ActiveSequences);
        Assert.Equal(80, stats.TotalTokensCached);
        Assert.Equal(40, stats.AverageSequenceLength);
    }
}

/// <summary>
/// Tests for PagedAttentionKernel.
/// </summary>
public class PagedAttentionKernelTests
{
    private PagedKVCache<float> CreateTestCache()
    {
        return new PagedKVCache<float>(new PagedKVCacheConfig
        {
            BlockSize = 16,
            NumBlocks = 100,
            NumLayers = 2,
            NumHeads = 4,
            HeadDimension = 8
        });
    }

    [Fact(Timeout = 60000)]
    public async Task PagedAttentionKernel_ComputeAttention_ProducesOutput()
    {
        // Arrange
        using var cache = CreateTestCache();
        cache.AllocateSequence(1, 16);

        // Write some KV data
        var kvData = new float[4 * 8];
        for (int pos = 0; pos < 16; pos++)
        {
            for (int i = 0; i < kvData.Length; i++) kvData[i] = (pos + 1) * 0.1f;
            cache.WriteKey(1, pos, 0, kvData);
            cache.WriteValue(1, pos, 0, kvData);
        }

        var kernel = new PagedAttentionKernel<float>(cache);
        var query = new float[4 * 8];
        for (int i = 0; i < query.Length; i++) query[i] = 0.5f;

        var output = new float[4 * 8];

        // Act
        kernel.ComputeAttention(query, 1, 0, output, 1.0f / MathF.Sqrt(8));

        // Assert
        Assert.Contains(output, v => v != 0); // Output should not be all zeros
    }

    [Fact(Timeout = 60000)]
    public async Task PagedAttentionKernel_ComputeTiledAttention_ProducesOutput()
    {
        // Arrange
        using var cache = CreateTestCache();
        cache.AllocateSequence(1, 32); // 2 blocks

        // Write some KV data
        var kvData = new float[4 * 8];
        for (int pos = 0; pos < 32; pos++)
        {
            for (int i = 0; i < kvData.Length; i++) kvData[i] = MathF.Sin(pos + i);
            cache.WriteKey(1, pos, 0, kvData);
            cache.WriteValue(1, pos, 0, kvData);
        }

        var kernel = new PagedAttentionKernel<float>(cache);
        var query = new float[4 * 8];
        for (int i = 0; i < query.Length; i++) query[i] = MathF.Cos(i);

        var output = new float[4 * 8];

        // Act
        kernel.ComputeTiledPagedAttention(query, 1, 0, output, 1.0f / MathF.Sqrt(8));

        // Assert
        Assert.Contains(output, v => v != 0);
    }

    [Fact(Timeout = 60000)]
    public async Task PagedAttentionKernel_UpdateCache_ExtendsSequence()
    {
        // Arrange
        using var cache = CreateTestCache();
        cache.AllocateSequence(1, 8);

        var kernel = new PagedAttentionKernel<float>(cache);
        var key = new float[4 * 8];
        var value = new float[4 * 8];

        // Act
        kernel.UpdateCache(key, value, 1, 8, 0);

        // Assert
        Assert.True(cache.GetSequenceLength(1) >= 8);
    }

    [Fact(Timeout = 60000)]
    public async Task PagedAttentionKernel_ComputeBatchedAttention_ProcessesMultiple()
    {
        // Arrange
        using var cache = CreateTestCache();
        cache.AllocateSequence(1, 16);
        cache.AllocateSequence(2, 16);

        // Write KV data for both
        var kvData = new float[4 * 8];
        for (int seq = 1; seq <= 2; seq++)
        {
            for (int pos = 0; pos < 16; pos++)
            {
                for (int i = 0; i < kvData.Length; i++) kvData[i] = seq * pos * 0.1f;
                cache.WriteKey(seq, pos, 0, kvData);
                cache.WriteValue(seq, pos, 0, kvData);
            }
        }

        var kernel = new PagedAttentionKernel<float>(cache);
        var queries = new float[2 * 4 * 8]; // batch_size * num_heads * head_dim
        for (int i = 0; i < queries.Length; i++) queries[i] = 0.5f;

        var outputs = new float[2 * 4 * 8];

        // Act
        kernel.ComputeBatchedAttention(queries, new long[] { 1, 2 }, 0, outputs, 0.35f);

        // Assert
        Assert.Contains(outputs, v => v != 0);
    }

    [Fact(Timeout = 60000)]
    public async Task PagedAttentionKernel_ForwardQuantized_MatchesFloatWithinTolerance()
    {
        // Arrange
        using var cacheFloat = CreateTestCache();
        cacheFloat.AllocateSequence(1, 1);
        var kernelFloat = new PagedAttentionKernel<float>(cacheFloat);

        using var cacheQ = CreateTestCache();
        cacheQ.AllocateSequence(1, 1);
        var kernelQ = new PagedAttentionKernel<float>(cacheQ);

        int hiddenDim = kernelFloat.Config.NumHeads * kernelFloat.Config.HeadDimension;
        int projDim = hiddenDim;

        var rnd = RandomHelper.CreateSeededRandom(42);
        var hidden = new float[hiddenDim];
        for (int i = 0; i < hidden.Length; i++)
        {
            hidden[i] = (float)(rnd.NextDouble() * 0.2 - 0.1);
        }

        float[] MakeWeights(int rows, int cols)
        {
            var w = new float[rows * cols];
            for (int i = 0; i < w.Length; i++)
            {
                w[i] = (float)(rnd.NextDouble() * 0.02 - 0.01);
            }
            return w;
        }

        var wQ = MakeWeights(projDim, hiddenDim);
        var wK = MakeWeights(projDim, hiddenDim);
        var wV = MakeWeights(projDim, hiddenDim);
        var wO = MakeWeights(hiddenDim, projDim);

        var qWQ = Int8WeightOnlyQuantization.QuantizePerRow(wQ, projDim, hiddenDim);
        var qWK = Int8WeightOnlyQuantization.QuantizePerRow(wK, projDim, hiddenDim);
        var qWV = Int8WeightOnlyQuantization.QuantizePerRow(wV, projDim, hiddenDim);
        var qWO = Int8WeightOnlyQuantization.QuantizePerRow(wO, hiddenDim, projDim);

        var outFloat = new float[hiddenDim];
        var outQ = new float[hiddenDim];

        // Act
        kernelFloat.Forward(hidden, wQ, wK, wV, wO, sequenceId: 1, position: 0, layer: 0, output: outFloat);
        kernelQ.ForwardQuantized(hidden, qWQ, qWK, qWV, qWO, sequenceId: 1, position: 0, layer: 0, output: outQ);

        // Assert
        float maxAbsDiff = 0f;
        for (int i = 0; i < hiddenDim; i++)
        {
            float diff = MathF.Abs(outFloat[i] - outQ[i]);
            if (diff > maxAbsDiff) maxAbsDiff = diff;
        }

        Assert.True(maxAbsDiff <= 1e-2f, $"Max abs diff was {maxAbsDiff}");
    }
}

/// <summary>
/// Tests for PagedAttentionServer.
/// </summary>
public class PagedAttentionServerTests
{
    [Fact(Timeout = 60000)]
    public async Task PagedAttentionServer_RegisterSequence_Works()
    {
        // Arrange
        var config = new PagedKVCacheConfig
        {
            BlockSize = 16,
            NumBlocks = 100,
            NumLayers = 2,
            NumHeads = 4,
            HeadDimension = 8
        };
        using var server = new PagedAttentionServer<float>(config);

        // Act
        bool success = server.RegisterSequence(1, 32);

        // Assert
        Assert.True(success);
    }

    [Fact(Timeout = 60000)]
    public async Task PagedAttentionServer_UnregisterSequence_Frees()
    {
        // Arrange
        var config = new PagedKVCacheConfig
        {
            BlockSize = 16,
            NumBlocks = 100,
            NumLayers = 2,
            NumHeads = 4,
            HeadDimension = 8
        };
        using var server = new PagedAttentionServer<float>(config);
        server.RegisterSequence(1, 32);

        // Act
        server.UnregisterSequence(1);

        // Assert
        Assert.Equal(0, server.GetStats().ActiveSequences);
    }

    [Fact(Timeout = 60000)]
    public async Task PagedAttentionServer_ForkSequence_ForBeamSearch()
    {
        // Arrange
        var config = new PagedKVCacheConfig
        {
            BlockSize = 16,
            NumBlocks = 100,
            NumLayers = 2,
            NumHeads = 4,
            HeadDimension = 8
        };
        using var server = new PagedAttentionServer<float>(config);
        server.RegisterSequence(1, 32);

        // Act
        bool success = server.ForkSequence(1, new long[] { 2, 3, 4 });

        // Assert
        Assert.True(success);
        Assert.Equal(4, server.GetStats().ActiveSequences);
    }

    [Fact(Timeout = 60000)]
    [Trait("Category", "Integration")]  // Skip on net471 - 4GB allocation exceeds .NET Framework array size limits
    public async Task PagedAttentionServer_ForModel_CreatesValidServer()
    {
        await Task.Run(() =>
        {
            // Act
            using var server = PagedAttentionServer<float>.ForModel("llama-7b", 4L * 1024 * 1024 * 1024);

            // Assert
            Assert.NotNull(server.KVCache);
            Assert.NotNull(server.Kernel);
        });
    }
}

/// <summary>
/// Integration tests for PagedAttention.
/// </summary>
public class PagedAttentionIntegrationTests
{
    [Fact(Timeout = 60000)]
    public async Task PagedAttention_MultipleSequences_ManagesMemoryEfficiently()
    {
        // Arrange - Small config for testing
        var config = new PagedKVCacheConfig
        {
            BlockSize = 4,
            NumBlocks = 50,
            NumLayers = 2,
            NumHeads = 2,
            HeadDimension = 4
        };
        using var cache = new PagedKVCache<float>(config);

        // Act - Allocate multiple sequences with varying lengths
        cache.AllocateSequence(1, 10);
        cache.AllocateSequence(2, 5);
        cache.AllocateSequence(3, 15);
        cache.AllocateSequence(4, 8);

        // Assert
        Assert.Equal(4, cache.ActiveSequenceCount);

        var stats = cache.GetStats();
        Assert.Equal(38, stats.TotalTokensCached);

        // Free some and verify memory is reclaimed
        cache.FreeSequence(2);
        cache.FreeSequence(4);

        Assert.Equal(2, cache.ActiveSequenceCount);
        Assert.Equal(25, cache.GetStats().TotalTokensCached);
    }

    [Fact(Timeout = 60000)]
    public async Task PagedAttention_BeamSearchFork_SharesMemory()
    {
        // Arrange
        var config = new PagedKVCacheConfig
        {
            BlockSize = 4,
            NumBlocks = 100,
            NumLayers = 2,
            NumHeads = 2,
            HeadDimension = 4
        };
        using var cache = new PagedKVCache<float>(config);

        // Initial sequence
        cache.AllocateSequence(1, 16);

        var initialBlocks = cache.BlockManager.AllocatedBlockCount;

        // Fork for beam search (4 beams)
        for (int i = 2; i <= 5; i++)
        {
            cache.ForkSequence(1, i);
        }

        // Assert - forked sequences should share blocks (via copy-on-write)
        Assert.Equal(5, cache.ActiveSequenceCount);

        // Allocated blocks should NOT be 5x since they share via COW
        var afterForkBlocks = cache.BlockManager.AllocatedBlockCount;
        Assert.Equal(initialBlocks, afterForkBlocks); // Same blocks, just shared
    }

    [Fact(Timeout = 60000)]
    public async Task PagedAttention_SequenceExtension_WorksAcrossBlocks()
    {
        // Arrange
        var config = new PagedKVCacheConfig
        {
            BlockSize = 4,
            NumBlocks = 100,
            NumLayers = 1,
            NumHeads = 2,
            HeadDimension = 4
        };
        using var cache = new PagedKVCache<float>(config);
        cache.AllocateSequence(1, 3); // Starts in first block

        // Act - Extend to span multiple blocks
        cache.ExtendSequence(1, 5); // Now 8 tokens = 2 blocks
        cache.ExtendSequence(1, 6); // Now 14 tokens = 4 blocks

        // Assert
        Assert.Equal(14, cache.GetSequenceLength(1));

        var table = cache.GetBlockTable(1);
        Assert.NotNull(table);
        Assert.True(table.Length >= 4);
    }
}

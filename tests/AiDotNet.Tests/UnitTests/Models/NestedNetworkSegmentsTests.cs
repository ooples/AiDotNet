using AiDotNet.Models;
using AiDotNet.Diffusion.Control;
using AiDotNet.Interfaces;
using System.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Models;

/// <summary>The part of a model file that has the networks the model was given, each of any size.</summary>
public class NestedNetworkSegmentsTests
{
    [Fact]
    public void ImageEncoder_LayerChunksPreserveFlatCheckpointOrder()
    {
        var original = new ImageEncoder<float>(16, 4, 32, 2, 4, seed: 27);
        var restored = new ImageEncoder<float>(16, 4, 32, 2, 4, seed: 31);
        var flat = original.GetParameters();
        var chunks = ((IStreamingParameterSource<float>)original).GetParameterChunks().ToArray();
        Assert.True(chunks.Length > 1);
        Assert.Equal(flat.ToArray(), chunks.SelectMany(c => c.ToArray()).ToArray());
        ((IStreamingParameterSource<float>)restored).SetParameterChunks(chunks);
        Assert.Equal(flat.ToArray(), restored.GetParameters().ToArray());
        restored.SetParameters(flat);
        Assert.Equal(flat.ToArray(), ((IStreamingParameterSource<float>)restored)
            .GetParameterChunks().SelectMany(c => c.ToArray()).ToArray());
    }

    [Fact]
    public void SegmentsBeyondTwoGigabytes_AreFoundAgain()
    {
        const long large = 5L << 30;
        using var file = new SparseStream();
        file.WriteByte(9);
        var chunk = new byte[1 << 26];
        NestedNetworkSegments.Write(file, new Action<Stream>[]
        {
            destination =>
            {
                for (long written = 0; written < large; written += chunk.Length) destination.Write(chunk, 0, chunk.Length);
                destination.WriteByte(7);
            },
            destination => destination.Write(new byte[] { 1, 2, 3 }, 0, 3),
        });

        var segments = NestedNetworkSegments.Read(file, file.Length);
        Assert.NotNull(segments);
        Assert.Equal(1, segments!.Start);
        Assert.Equal(2, segments.Count);
        using var first = segments.Open(0);
        Assert.Equal(large + 1, first.Length);
        first.Position = large;
        Assert.Equal(7, first.ReadByte());
        using var second = segments.Open(1);
        Assert.Equal(new[] { 1, 2, 3, -1 }, new[] { second.ReadByte(), second.ReadByte(), second.ReadByte(), second.ReadByte() });
    }

    [Fact]
    public void PayloadWithoutSegments_HasNone()
    {
        using var file = new MemoryStream(new byte[64]);
        Assert.Null(NestedNetworkSegments.Read(file, file.Length));
        Assert.Equal(0, file.Position);
    }

    [Fact]
    public void LengthTheFileDoesNotHold_IsRefused()
    {
        using var file = new MemoryStream();
        NestedNetworkSegments.Write(file, new Action<Stream>[] { destination => destination.WriteByte(1) });
        byte[] damaged = file.ToArray();
        damaged[1] = 200;
        using var stream = new MemoryStream(damaged);
        Assert.Throws<InvalidDataException>(() => NestedNetworkSegments.Read(stream, stream.Length));
    }

    /// <summary>Keeps only the pages that are not all zero.</summary>
    private sealed class SparseStream : Stream
    {
        private const int Page = 1 << 16;
        private readonly Dictionary<long, byte[]> _pages = new();
        private long _length;

        public override bool CanRead => true;

        public override bool CanSeek => true;

        public override bool CanWrite => true;

        public override long Length => _length;

        public override long Position { get; set; }

        public override void Flush()
        {
        }

        public override int Read(byte[] buffer, int offset, int count)
        {
            int read = (int)Math.Min(count, Math.Max(0, _length - Position));
            for (int i = 0; i < read; i++, Position++)
                buffer[offset + i] = _pages.TryGetValue(Position / Page, out var page) ? page[Position % Page] : (byte)0;
            return read;
        }

        public override void Write(byte[] buffer, int offset, int count)
        {
            if (Array.TrueForAll(buffer, value => value == 0)) Position += count;
            else
            {
                for (int i = 0; i < count; i++, Position++)
                {
                    if (!_pages.TryGetValue(Position / Page, out var page)) _pages[Position / Page] = page = new byte[Page];
                    page[Position % Page] = buffer[offset + i];
                }
            }

            _length = Math.Max(_length, Position);
        }

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();
    }
}

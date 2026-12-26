using System;
using System.Collections.Generic;
using System.IO;
using AiDotNet.Helpers;

namespace AiDotNet.Models;

/// <summary>
/// The weights of the networks a model was given, each as a stretch of the file between the model's own payload and its state
/// block. The state block is built in memory and limited to 2 GB; a T5-XXL text encoder has 19 GB. So the block names a network
/// by its number, and the network streams to and from its own stretch.
/// </summary>
/// <remarks>Layout: every segment, then each segment's length (Int64), the number of segments (Int32) and the mark (Int64).</remarks>
internal sealed class NestedNetworkSegments
{
    private const long Mark = 0x3153544E44494100; // "\0AIDNTS1" (little-endian)
    private const int FooterLength = sizeof(int) + sizeof(long);

    private readonly Stream _payload;
    private readonly List<(long Start, long Length)> _segments;

    private NestedNetworkSegments(Stream payload, long start, List<(long Start, long Length)> segments)
    {
        _payload = payload;
        Start = start;
        _segments = segments;
    }

    /// <summary>Where the first segment begins, which is where the model's own payload ends.</summary>
    public long Start { get; }

    public int Count => _segments.Count;

    public static void Write(Stream destination, IReadOnlyList<Action<Stream>> segments)
    {
        if (segments.Count == 0) return;
        var lengths = new List<long>();
        foreach (var write in segments)
        {
            using var counting = new CountingStream(destination);
            write(counting);
            lengths.Add(counting.Position);
        }

        using var writer = new BinaryWriter(destination, System.Text.Encoding.UTF8, leaveOpen: true);
        foreach (long length in lengths) writer.Write(length);
        writer.Write(lengths.Count);
        writer.Write(Mark);
    }

    /// <summary>The segments that end at <paramref name="end"/>, or null when there are none. The stream keeps its position.</summary>
    public static NestedNetworkSegments? Read(Stream payload, long end)
    {
        if (end < FooterLength) return null;
        long resumeAt = payload.Position;
        try
        {
            using var reader = new BinaryReader(payload, System.Text.Encoding.UTF8, leaveOpen: true);
            payload.Position = end - FooterLength;
            int count = reader.ReadInt32();
            if (reader.ReadInt64() != Mark) return null;
            long table = end - FooterLength - ((long)count * sizeof(long));
            if (count <= 0 || table < 0) throw new InvalidDataException($"The file declares {count} nested networks, which it cannot hold.");
            payload.Position = table;
            var lengths = new long[count];
            long total = 0;
            for (int i = 0; i < count; i++)
            {
                lengths[i] = reader.ReadInt64();
                if (lengths[i] < 0 || lengths[i] > table - total)
                    throw new InvalidDataException($"Nested network {i} declares {lengths[i]:N0} bytes, which the file does not hold.");
                total += lengths[i];
            }

            var segments = new List<(long, long)>();
            long start = table - total;
            foreach (long length in lengths)
            {
                segments.Add((start, length));
                start += length;
            }

            return new NestedNetworkSegments(payload, table - total, segments);
        }
        finally
        {
            payload.Position = resumeAt;
        }
    }

    /// <summary>The segments of a whole model payload, which its state block follows.</summary>
    public static NestedNetworkSegments? Of(Stream payload)
        => ModelStateEnvelope.BlockStart(payload) is { } end ? Read(payload, end) : null;

    public Stream Open(int index) => new PayloadWindowStream(_payload, _segments[index].Start, _segments[index].Length);

    /// <summary>Counts what is written to a stream that may not know its own position.</summary>
    private sealed class CountingStream : Stream
    {
        private readonly Stream _inner;
        private long _count;

        public CountingStream(Stream inner) => _inner = inner;

        public override bool CanRead => false;

        public override bool CanSeek => false;

        public override bool CanWrite => true;

        public override long Length => _count;

        public override long Position
        {
            get => _count;
            set => throw new NotSupportedException();
        }

        public override void Flush() => _inner.Flush();

        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count)
        {
            _inner.Write(buffer, offset, count);
            _count += count;
        }

#if !AIDN_LEGACY_TFM
        public override void Write(ReadOnlySpan<byte> buffer)
        {
            _inner.Write(buffer);
            _count += buffer.Length;
        }
#endif
    }
}

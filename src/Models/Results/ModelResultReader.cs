using System;
using System.Buffers;
using System.Buffers.Text;
using System.Collections.Generic;
using System.IO;
using System.Text;
using AiDotNet.Helpers;
using Newtonsoft.Json;

namespace AiDotNet.Models.Results;

/// <summary>Buffer sizes shared by the UTF-8 reader and writer for large model envelopes.</summary>
internal static class ResultBufferPolicy
{
    internal const int StreamThresholdBytes = 1 << 20;
    internal const int TextBufferSize = 32 * 1024;
    internal const long LiteralSlackChars = 64 * 1024;
}

/// <summary>Reads result envelopes without making a second, UTF-16 copy of the entire file.</summary>
internal static class ModelResultReader
{
    internal static JsonTextReader Open(byte[] data)
    {
        var input = new MemoryStream(data, writable: false);
        var text = new StreamReader(input, new UTF8Encoding(false), detectEncodingFromByteOrderMarks: false, bufferSize: ResultBufferPolicy.TextBufferSize);
        var reader = new JsonTextReader(text) { CloseInput = true };
        if (data.Length >= ResultBufferPolicy.StreamThresholdBytes)
            reader.ArrayPool = new SnapshotBuffer(LongestLiteral(data));
        return reader;
    }

    // The quoted base64 payload can also be present in the metadata. Estimate
    // the largest contiguous literal for sizing only. Json.NET still owns parsing,
    // escaped strings, validation, conversions and all allocations beyond the hint.
    private static int LongestLiteral(byte[] data)
    {
        int largest = 0;
        for (int start = 0; start < data.Length;)
        {
            int end = Array.IndexOf(data, (byte)'"', start);
            if (end < 0) break;
            largest = Math.Max(largest, end - start);
            start = end + 1;
        }
        return (int)Math.Min(data.Length, largest + ResultBufferPolicy.LiteralSlackChars);
    }

    // Json.NET's base64 reader can double its scratch array repeatedly. Only the
    // first long token receives a size hint. The buffer is released with the reader.
    private sealed class SnapshotBuffer(int length) : IArrayPool<char>
    {
        private bool _allocated;

        public char[] Rent(int minimumLength)
        {
            if (!_allocated && minimumLength >= ResultBufferPolicy.StreamThresholdBytes && minimumLength <= length)
            {
                _allocated = true;
                return new char[length];
            }
            return new char[minimumLength];
        }

        public void Return(char[]? array)
        {
        }
    }
}

/// <summary>Large snapshots use the same JSON wire format without a full UTF-16 string.</summary>
internal static class ModelResultWriter
{
    private static readonly UTF8Encoding WireEncoding = new(encoderShouldEmitUTF8Identifier: false);

    internal static byte[] Write(object value, JsonSerializerSettings settings, byte[] snapshot, Func<byte[], bool>? isMetadata = null)
    {
        // The model bytes already exist. Let Json.NET write the envelope, then encode
        // the owned immutable snapshot directly into its position in the final array.
        using var output = new ChunkedMemoryStream(int.MaxValue, length =>
            new NotSupportedException($"The {length:N0}-byte result cannot fit in one byte array."));
        var serializer = JsonSerializer.CreateDefault(settings);
        var snapshots = new List<(int Offset, byte[] Value)>();
        using (var text = new StreamWriter(output, WireEncoding, ResultBufferPolicy.TextBufferSize, leaveOpen: true))
        using (var writer = new EnvelopeWriter(text, output, snapshot, isMetadata, snapshots) { Formatting = serializer.Formatting })
        {
            serializer.Serialize(writer, value);
        }
        int size = checked((int)output.Length);
        foreach (var item in snapshots)
            size = checked(size + Base64.GetMaxEncodedToUtf8Length(item.Value.Length));
        byte[] bytes;
        try
        {
            bytes = new byte[size];
        }
        catch (OutOfMemoryException ex)
        {
            throw new OutOfMemoryException(
                $"The serialized result requires a contiguous array of {size:N0} bytes " +
                $"({output.Length:N0} envelope bytes and {snapshots.Count} model snapshots).", ex);
        }
        output.Position = 0;
        int cursor = 0;
        foreach (var (offset, data) in snapshots)
        {
            int count = offset - (int)output.Position;
            Copy(output, bytes, cursor, count);
            cursor += count;
            int encodedSize = Base64.GetMaxEncodedToUtf8Length(data.Length);
            if (Base64.EncodeToUtf8(data, bytes.AsSpan(cursor, encodedSize), out int consumed, out int written)
                != OperationStatus.Done || consumed != data.Length || written != encodedSize)
            {
                throw new InvalidDataException("Incomplete model snapshot encoding.");
            }
            cursor += encodedSize;
        }
        Copy(output, bytes, cursor, bytes.Length - cursor);
        return bytes;
    }

    private static void Copy(Stream source, byte[] bytes, int offset, int count)
    {
        while (count > 0)
        {
            int read = source.Read(bytes, offset, count);
            if (read == 0) throw new EndOfStreamException("Incomplete serialized model result.");
            offset += read;
            count -= read;
        }
    }

    private sealed class EnvelopeWriter(TextWriter text, Stream output, byte[] snapshot,
        Func<byte[], bool>? isMetadata, List<(int Offset, byte[] Value)> snapshots) : JsonTextWriter(text)
    {
        public override void WriteValue(byte[]? value)
        {
            // Keep both payloads if the metadata provider returned its own bytes.
            // Only use bytes already passed to the writer, without invoking the provider.
            if (value is not null && (ReferenceEquals(value, snapshot) || isMetadata?.Invoke(value) == true))
            {
                base.WriteValue(Array.Empty<byte>());
                Flush();
                // The empty string's closing quote is the first byte after the payload.
                snapshots.Add((checked((int)output.Position - 1), value));
                return;
            }
            base.WriteValue(value);
        }
    }
}

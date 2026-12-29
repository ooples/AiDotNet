using System;
using System.Buffers;
using System.Buffers.Text;
using System.Collections.Generic;
using System.IO;
using System.Text;
using AiDotNet.Helpers;
using Newtonsoft.Json;

namespace AiDotNet.Models.Results;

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

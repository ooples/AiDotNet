using System;
using System.IO;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using Newtonsoft.Json;

namespace AiDotNet.Models.Results;

/// <summary>Reads result envelopes without making a second, UTF-16 copy of the entire file.</summary>
internal static class ModelResultReader
{
    // Scan only the envelope. A snapshot can precede the metadata and may be
    // hundreds of MB. Restore ordinary token handling before returning to the serializer.
    internal static bool MoveToMetadata(JsonTextReader reader)
    {
        while (reader is SnapshotReader snapshot ? snapshot.ReadEnvelopeToken() : reader.Read())
        {
            if (reader.Depth == 1 && reader.TokenType == JsonToken.PropertyName &&
                string.Equals(reader.Value as string, "ModelMetaData", StringComparison.Ordinal))
                return reader.Read();
        }

        return false;
    }

    internal static JsonTextReader Open(byte[] data, bool shareIdenticalSnapshots = false)
    {
        if (data.Length >= 1048576 && SnapshotReader.TryOpen(data, shareIdenticalSnapshots) is { } optimized) return optimized;
        var input = new MemoryStream(data, writable: false);
        var text = new StreamReader(input, new UTF8Encoding(false), detectEncodingFromByteOrderMarks: false, bufferSize: 32768);
        var reader = new JsonTextReader(text) { CloseInput = true };
        if (data.Length >= 1048576)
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
        return (int)Math.Min(data.Length, largest + 65536L);
    }

    // Json.NET's base64 reader can double its scratch array repeatedly. Only the
    // first long token receives a size hint. The buffer is released with the reader.
    private sealed class SnapshotBuffer(int length) : IArrayPool<char>
    {
        private bool _allocated;

        public char[] Rent(int minimumLength)
        {
            if (!_allocated && minimumLength >= 1048576 && minimumLength <= length)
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

    // Fast path for the two native byte arrays in a result. Json.NET normally grows a
    // UTF-16 character buffer for the entire base64 token before returning the bytes.
    // Keep the original UTF-8 alive and decode only when the consumer asks for the value.
    private sealed class SnapshotReader : JsonTextReader
    {
        private readonly byte[] _source;
        private bool _identical;
        private byte[]? _firstSnapshot;
        private readonly Dictionary<string, (int Offset, int Count)> _ranges;

        private SnapshotReader(byte[] source, byte[] envelope, Dictionary<string, (int, int)> ranges)
            : base(new StreamReader(new MemoryStream(envelope, writable: false), new UTF8Encoding(false),
                detectEncodingFromByteOrderMarks: false, bufferSize: 32768))
        {
            _source = source;
            _ranges = ranges;
            CloseInput = true;
        }

        internal static SnapshotReader? TryOpen(byte[] source, bool shareIdenticalSnapshots)
        {
            var json = new System.Text.Json.Utf8JsonReader(source);
            var ranges = new Dictionary<string, (int Offset, int Count)>(StringComparer.Ordinal);
            bool inMetadata = false, seenMetadata = false, seenPayload = false, seenWeights = false;
            int removed = 0;
            try
            {
                while (json.Read())
                {
                    if (json.CurrentDepth == 1) inMetadata = false;
                    if (json.TokenType != System.Text.Json.JsonTokenType.PropertyName) continue;
                    string path;
                    if (json.CurrentDepth == 1 && json.ValueTextEquals("ModelMetaData"))
                    {
                        if (seenMetadata) return null;
                        seenMetadata = true;
                        if (!json.Read()) return null;
                        inMetadata = json.TokenType == System.Text.Json.JsonTokenType.StartObject;
                        continue;
                    }
                    if (json.CurrentDepth == 1 && json.ValueTextEquals("SerializedModelData"))
                    {
                        if (seenPayload) return null;
                        seenPayload = true;
                        path = "SerializedModelData";
                    }
                    else if (json.CurrentDepth == 2 && inMetadata && json.ValueTextEquals("ModelData"))
                    {
                        if (seenWeights) return null;
                        seenWeights = true;
                        path = "ModelMetaData.ModelData";
                    }
                    else continue;

                    if (!json.Read()) return null;
                    if (json.TokenType != System.Text.Json.JsonTokenType.String || json.ValueIsEscaped ||
                        json.ValueSpan.Length < 1048576 || json.ValueSpan.Length % 4 != 0) continue;
                    var value = json.ValueSpan;
                    // Preserve the permissive whitespace rules of the ordinary reader.
                    for (int i = 0; i < value.Length; i++)
                        if (value[i] <= 32 || value[i] > 126) return null;
                    ranges.Add(path, (checked((int)json.TokenStartIndex + 1), value.Length));
                    removed += value.Length;
                }
            }
            catch (System.Text.Json.JsonException)
            {
                // Comments, older JSON dialects and parse errors remain Json.NET's responsibility.
                return null;
            }
            if (removed == 0 || removed < source.Length / 2) return null;

            var envelope = new byte[source.Length - removed];
            int from = 0, to = 0;
            foreach (var range in ranges.Values.OrderBy(r => r.Offset))
            {
                int count = range.Offset - from;
                Buffer.BlockCopy(source, from, envelope, to, count);
                to += count;
                from = range.Offset + range.Count;
            }
            Buffer.BlockCopy(source, from, envelope, to, source.Length - from);
            // A result owns the native snapshot privately. When metadata repeats the same bytes,
            // its independently writable copy can wait until a caller reads ModelData.
            var reader = new SnapshotReader(source, envelope, ranges);
            if (shareIdenticalSnapshots &&
                ranges.TryGetValue("SerializedModelData", out var weights) &&
                ranges.TryGetValue("ModelMetaData.ModelData", out var metadata) &&
                weights.Count == metadata.Count)
            {
                reader._identical = source.AsSpan(weights.Offset, weights.Count)
                    .SequenceEqual(source.AsSpan(metadata.Offset, metadata.Count));
            }
            return reader;
        }

        public override byte[]? ReadAsBytes()
        {
            var bytes = base.ReadAsBytes();
            if (bytes is not { Length: 0 } || !_ranges.TryGetValue(Path, out var range)) return bytes;
            if (_firstSnapshot is { } cached)
            {
                SetToken(JsonToken.Bytes, cached, false);
                return cached;
            }
            ReadOnlySpan<byte> encoded = _source.AsSpan(range.Offset, range.Count);
            int length = range.Count / 4 * 3;
            if (encoded[range.Count - 1] == '=') length--;
            if (encoded[range.Count - 2] == '=') length--;
            var decoded = new byte[length];
            var status = System.Buffers.Text.Base64.DecodeFromUtf8(encoded, decoded, out int consumed, out int written);
            if (status != System.Buffers.OperationStatus.Done || consumed != range.Count || written != length)
                throw new JsonReaderException($"Invalid base64 snapshot at {Path}.");
            if (_identical) _firstSnapshot = decoded;
            SetToken(JsonToken.Bytes, decoded, false);
            return decoded;
        }

        internal bool ReadEnvelopeToken() => base.Read();

        public override bool Read()
        {
            if (!base.Read()) return false;
            if (TokenType == JsonToken.String && Value is "" && _ranges.TryGetValue(Path, out var range))
                SetToken(JsonToken.String, Encoding.ASCII.GetString(_source, range.Offset, range.Count), false);
            return true;
        }
    }
}

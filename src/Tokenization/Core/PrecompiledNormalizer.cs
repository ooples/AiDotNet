using System;
using System.Globalization;
using System.Text;

namespace AiDotNet.Tokenization.Core
{
    /// <summary>
    /// SentencePiece's compiled character map as the <c>tokenizers</c> library applies it (<c>Precompiled</c>, spm_precompiled):
    /// a double-array trie over UTF-8 bytes whose values point at the zero-terminated replacements stored behind it.
    /// </summary>
    internal sealed class PrecompiledNormalizer : TextNormalizerStep
    {
        // spm_precompiled looks a grapheme up as a whole only when it is shorter than this many bytes.
        private const int LongestWholeGrapheme = 6;

        private readonly uint[] _trie;
        private readonly byte[] _replacements;

        internal PrecompiledNormalizer(string charsmap)
        {
            const string invalid = "The tokenizer.json 'precompiled_charsmap' is not a SentencePiece character map.";
            byte[] bytes;
            try
            {
                bytes = Convert.FromBase64String(charsmap);
            }
            catch (FormatException ex)
            {
                throw new System.IO.InvalidDataException(invalid, ex);
            }

            int size = bytes.Length >= 4 ? BitConverter.ToInt32(bytes, 0) : -1;
            if (size <= 0 || size % 4 != 0 || size > bytes.Length - 4) throw new System.IO.InvalidDataException(invalid);
            _trie = new uint[size / 4];
            Buffer.BlockCopy(bytes, 4, _trie, 0, size);
            _replacements = new byte[bytes.Length - 4 - size];
            Buffer.BlockCopy(bytes, 4 + size, _replacements, 0, _replacements.Length);
        }

        internal override AlignedText Apply(AlignedText text, bool isFirstSegment)
        {
            var builder = new AlignedText.Builder();
            var graphemes = StringInfo.GetTextElementEnumerator(text.Text);
            while (graphemes.MoveNext())
            {
                string grapheme = graphemes.GetTextElement();
                int at = graphemes.ElementIndex;
                if (Encoding.UTF8.GetByteCount(grapheme) < LongestWholeGrapheme && Lookup(grapheme) is { } whole)
                {
                    builder.Append(whole, text.Start[at], text.End[at + grapheme.Length - 1]);
                    continue;
                }

                for (int i = 0; i < grapheme.Length;)
                {
                    int length = char.IsHighSurrogate(grapheme[i]) && i + 1 < grapheme.Length && char.IsLowSurrogate(grapheme[i + 1]) ? 2 : 1;
                    string character = grapheme.Substring(i, length);
                    builder.Append(Lookup(character) ?? character, text.Start[at + i], text.End[at + i + length - 1]);
                    i += length;
                }
            }

            return builder.Build();
        }

        // The replacement of the shortest rule that starts the text, which is the first result of the library's prefix search.
        private string? Lookup(string text)
        {
            uint node = Offset(_trie[0]);
            foreach (byte b in Encoding.UTF8.GetBytes(text))
            {
                node ^= b;
                if (node >= _trie.Length) return null;
                uint unit = _trie[node];
                if ((unit & ((1u << 31) | 0xFF)) != b) return null;
                node ^= Offset(unit);
                if (((unit >> 8) & 1) == 0 || node >= _trie.Length) continue;
                int start = (int)(_trie[node] & ((1u << 31) - 1));
                if (start >= _replacements.Length)
                    throw new System.IO.InvalidDataException("SentencePiece replacement offset falls outside the character map.");
                int end = Array.IndexOf(_replacements, (byte)0, start);
                if (end < 0)
                    throw new System.IO.InvalidDataException("SentencePiece replacement has no zero terminator.");
                return Encoding.UTF8.GetString(_replacements, start, end - start);
            }

            return null;
        }

        private static uint Offset(uint unit) => (unit >> 10) << (int)((unit & (1u << 9)) >> 6);
    }
}

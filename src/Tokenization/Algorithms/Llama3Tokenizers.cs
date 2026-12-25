using System;

namespace AiDotNet.Tokenization.Algorithms
{
    /// <summary>
    /// The Llama 3 tokenizer (shared by Llama 3, 3.1 and 3.2): byte-level BPE over 128000 tokens with 280147 merges
    /// (<c>ignore_merges</c>), and its 256 special tokens at 128000–128255; models built on it add their own tokens after
    /// those. The vocabulary comes with the models: it is read from their <c>tokenizer.json</c>.
    /// </summary>
    internal static class Llama3Tokenizers
    {
        /// <summary><c>&lt;|begin_of_text|&gt;</c>, which the post-processor puts first.</summary>
        public const int BeginOfText = 128000;

        /// <summary>The first id after the special tokens.</summary>
        public const int FirstAddedId = 128256;

        /// <summary>The error of a model asked to read or write text before its tokenizer was loaded.</summary>
        public static InvalidOperationException NotLoaded(string model, string release, string otherwise = "") => new(
            $"{model} needs its tokenizer to read or write text. Call LoadTokenizer with the tokenizer.json of {release}{otherwise}.");

        /// <summary>Whether <paramref name="tokenizer"/> has <paramref name="token"/> at <paramref name="id"/>.</summary>
        public static bool Places(ByteLevelBpeTokenizer tokenizer, string token, int id) => tokenizer.TryTokenId(token, out int actual) && actual == id;
    }
}

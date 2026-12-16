using System;
using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.RetrievalAugmentedGeneration.ChunkingStrategies
{
    /// <summary>
    /// Recursive character-based text splitting that preserves semantic meaning.
    /// </summary>
    [ComponentType(ComponentType.Chunker)]
    [PipelineStage(PipelineStage.DataIngestion)]
    public class RecursiveCharacterTextSplitter : ChunkingStrategyBase
    {
        private readonly string[] _separators;

        /// <summary>
        /// Initializes a new instance of the <see cref="RecursiveCharacterTextSplitter"/> class.
        /// </summary>
        /// <param name="chunkSize">The maximum size of each chunk.</param>
        /// <param name="chunkOverlap">The overlap between consecutive chunks.</param>
        /// <param name="separators">The separators to use for splitting, in order of preference.</param>
        public RecursiveCharacterTextSplitter(
            int chunkSize = 1000,
            int chunkOverlap = 200,
            string[]? separators = null)
            : base(chunkSize, chunkOverlap)
        {
            _separators = separators ?? new[] { "\n\n", "\n", ". ", " ", "" };
        }

        /// <summary>
        /// Splits the input text into chunks recursively.
        /// </summary>
        /// <param name="text">The text to split.</param>
        /// <returns>A collection of text chunks with positions.</returns>
        protected override IEnumerable<(string Chunk, int StartPosition, int EndPosition)> ChunkCore(string text)
            => SplitRecursivelyWithPositions(text, _separators);
    }
}

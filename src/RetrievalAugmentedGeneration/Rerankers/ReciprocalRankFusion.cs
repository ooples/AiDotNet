using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.RetrievalAugmentedGeneration.Models;


namespace AiDotNet.RetrievalAugmentedGeneration.RerankingStrategies
{
    /// <summary>
    /// Reciprocal Rank Fusion for combining multiple ranking lists.
    /// </summary>
    /// <typeparam name="T">The numeric type for vector operations.</typeparam>
    [ComponentType(ComponentType.Reranker)]
    [PipelineStage(PipelineStage.PostRetrieval)]
    public class ReciprocalRankFusion<T> : Rerankers.RerankerBase<T>
    {
        private readonly int _k;

        /// <summary>
        /// Gets a value indicating whether this reranker modifies relevance scores.
        /// </summary>
        public override bool ModifiesScores => true;

        /// <summary>
        /// Initializes a new instance of the <see cref="ReciprocalRankFusion{T}"/> class.
        /// </summary>
        /// <param name="k">The constant k for reciprocal rank formula (default: 60).</param>
        public ReciprocalRankFusion(int k = 60)
        {
            _k = k > 0 ? k : throw new ArgumentOutOfRangeException(nameof(k));
        }

        /// <summary>
        /// Reranks documents using reciprocal rank fusion.
        /// </summary>
        /// <param name="query">The query string.</param>
        /// <param name="documents">The documents to rerank.</param>
        /// <returns>A reranked list of documents.</returns>
        protected override IEnumerable<Document<T>> RerankCore(string query, IList<Document<T>> documents)
        {
            var (index, scores) = ReciprocalRankScores(new[] { documents });

            var reranked = new List<Document<T>>(documents.Count);
            for (int i = 0; i < documents.Count; i++)
            {
                var doc = documents[i];
                doc.RelevanceScore = scores[index[doc.Id]];
                doc.HasRelevanceScore = true;
                reranked.Add(doc);
            }

            reranked.Sort((a, b) => Comparer<T>.Default.Compare(b.RelevanceScore, a.RelevanceScore));
            return reranked;
        }

        /// <summary>
        /// Fuses multiple ranking lists using reciprocal rank fusion.
        /// </summary>
        /// <param name="rankingLists">Multiple lists of ranked documents.</param>
        /// <param name="topK">The number of top documents to return.</param>
        /// <returns>A fused and reranked list of documents.</returns>
        [AiDotNet.Attributes.ScalarKernel("Single-pass RRF score accumulation and conversion to T")]
        public List<Document<T>> FuseRankings(List<List<Document<T>>> rankingLists, int topK)
        {
            if (rankingLists == null || rankingLists.Count == 0)
                throw new ArgumentException("Ranking lists cannot be null or empty", nameof(rankingLists));
            if (topK <= 0) throw new ArgumentOutOfRangeException(nameof(topK));

            var index = new Dictionary<string, int>(StringComparer.Ordinal);
            var uniqueDocs = new List<Document<T>>();
            var scoreAccum = new List<double>();
            double kDouble = _k;

            for (int l = 0; l < rankingLists.Count; l++)
            {
                var rankingList = rankingLists[l];
                for (int rank = 0; rank < rankingList.Count; rank++)
                {
                    var doc = rankingList[rank];
                    if (!index.TryGetValue(doc.Id, out var position))
                    {
                        position = uniqueDocs.Count;
                        index[doc.Id] = position;
                        uniqueDocs.Add(doc);
                        scoreAccum.Add(0.0);
                    }

                    scoreAccum[position] += 1.0 / (kDouble + rank + 1);
                }
            }

            for (int i = 0; i < uniqueDocs.Count; i++)
            {
                uniqueDocs[i].RelevanceScore = NumOps.FromDouble(scoreAccum[i]);
                uniqueDocs[i].HasRelevanceScore = true;
            }

            uniqueDocs.Sort((a, b) => Comparer<T>.Default.Compare(b.RelevanceScore, a.RelevanceScore));

            if (uniqueDocs.Count > topK)
            {
                uniqueDocs.RemoveRange(topK, uniqueDocs.Count - topK);
            }

            return uniqueDocs;
        }

        /// <summary>
        /// RRF(d) = Σ_lists 1 / (k + r(d)) with r the 1-based rank (Cormack, Clarke and Buettcher 2009).
        /// </summary>
        /// <returns>Each document id's position in the score array, and the fused scores.</returns>
        [AiDotNet.Attributes.ScalarKernel("Single-pass RRF score accumulation and conversion to T")]
        private (Dictionary<string, int> Index, T[] Scores) ReciprocalRankScores(IEnumerable<IList<Document<T>>> rankingLists)
        {
            var index = new Dictionary<string, int>(StringComparer.Ordinal);
            var scoreAccum = new List<double>();
            double kDouble = _k;

            foreach (var rankingList in rankingLists)
            {
                for (int rank = 0; rank < rankingList.Count; rank++)
                {
                    var id = rankingList[rank].Id;
                    if (!index.TryGetValue(id, out var position))
                    {
                        position = scoreAccum.Count;
                        index[id] = position;
                        scoreAccum.Add(0.0);
                    }

                    scoreAccum[position] += 1.0 / (kDouble + rank + 1);
                }
            }

            int uniqueCount = scoreAccum.Count;
            if (uniqueCount == 0)
                return (index, Array.Empty<T>());

            var result = new T[uniqueCount];
            for (int i = 0; i < uniqueCount; i++)
            {
                result[i] = NumOps.FromDouble(scoreAccum[i]);
            }

            return (index, result);
        }
    }
}


using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.RetrievalAugmentedGeneration.Models;

namespace AiDotNet.RetrievalAugmentedGeneration.Retrievers
{
    /// <summary>
    /// BM25 (Best Matching 25) retrieval algorithm for sparse keyword-based search.
    /// </summary>
    /// <typeparam name="T">The numeric type for vector operations.</typeparam>
    [ComponentType(ComponentType.Retriever)]
    [PipelineStage(PipelineStage.Retrieval)]
    public class BM25Retriever<T> : RetrieverBase<T>
    {
        private static readonly char[] TokenSeparators = { ' ', '\t', '\n', '\r', ',', '.', '!', '?' };
        private readonly IDocumentStore<T> _documentStore;
        private readonly T _k1;
        private readonly T _b;

        public BM25Retriever(IDocumentStore<T> documentStore, int defaultTopK = 5, double k1 = 1.5, double b = 0.75)
            : base(defaultTopK)
        {
            if (documentStore == null)
                throw new ArgumentNullException(nameof(documentStore));
            if (double.IsNaN(k1) || k1 < 0)
                throw new ArgumentOutOfRangeException(nameof(k1), "k1 must be non-negative.");
            if (double.IsNaN(b) || b < 0 || b > 1)
                throw new ArgumentOutOfRangeException(nameof(b), "b must be in [0, 1].");

            _documentStore = documentStore;
            _k1 = NumOps.FromDouble(k1);
            _b = NumOps.FromDouble(b);
        }

        /// <inheritdoc />
        protected override IEnumerable<Document<T>> RetrieveCore(string query, int topK, Dictionary<string, object> metadataFilters)
        {
            var candidates = _documentStore.GetAll().ToList();
            if (candidates.Count == 0)
                return Enumerable.Empty<Document<T>>();

            var scores = ScoreDocuments(Tokenize(query), candidates.Select(d => Tokenize(d.Content)).ToList());

            return candidates
                .Select((doc, index) => (doc, score: scores[index]))
                .Where(x => MatchesFilters(x.doc, metadataFilters))
                .OrderByDescending(x => x.score)
                .Take(topK)
                .Select(x =>
                {
                    x.doc.RelevanceScore = x.score;
                    x.doc.HasRelevanceScore = true;
                    return x.doc;
                })
                .ToList();
        }

        /// <summary>
        /// Okapi BM25 (Robertson and Zaragoza 2009, Eq. 3.15) of every document for the query:
        /// Σ_t qtf_t · idf_t · tf (k1 + 1) / (tf + k1 (1 - b + b · dl / avgdl)),
        /// with the Lucene idf_t = ln(1 + (N - df_t + 0.5) / (df_t + 0.5)) and repeated query terms counted per
        /// occurrence. The Robertson-Sparck Jones idf without the 1 + turns negative once a term is in more than
        /// half the documents, which ranks the documents that contain a query term below the ones that do not.
        /// </summary>
        [AiDotNet.Attributes.ScalarKernel("Sparse Okapi BM25 scoring in double precision with conversion to T")]
        internal T[] ScoreDocuments(List<string> queryTerms, List<List<string>> documentTerms)
        {
            int documents = documentTerms.Count;
            if (documents == 0)
                return Array.Empty<T>();

            var termIndex = new Dictionary<string, int>(queryTerms.Count, StringComparer.Ordinal);
            var queryCountsList = new List<int>(queryTerms.Count);
            for (int i = 0; i < queryTerms.Count; i++)
            {
                var term = queryTerms[i];
                if (termIndex.TryGetValue(term, out var idx))
                {
                    queryCountsList[idx]++;
                }
                else
                {
                    termIndex[term] = queryCountsList.Count;
                    queryCountsList.Add(1);
                }
            }

            int terms = queryCountsList.Count;
            if (terms == 0)
                return new T[documents];

            var termCounts = new int[documents * terms];
            var documentFrequency = new int[terms];
            var lengths = new int[documents];
            long totalLength = 0;
            for (int d = 0; d < documents; d++)
            {
                var docTerms = documentTerms[d];
                int len = docTerms.Count;
                lengths[d] = len;
                totalLength += len;
                int rowOff = d * terms;
                for (int i = 0; i < len; i++)
                {
                    if (termIndex.TryGetValue(docTerms[i], out var t))
                    {
                        if (termCounts[rowOff + t]++ == 0)
                            documentFrequency[t]++;
                    }
                }
            }

            double k1 = NumOps.ToDouble(_k1);
            double b = NumOps.ToDouble(_b);
            double k1Plus1 = k1 + 1.0;
            double oneMinusB = 1.0 - b;
            double avgdl = (double)totalLength / documents;
            if (avgdl <= 0.0)
                avgdl = 1.0;

            var termWeights = new double[terms];
            for (int t = 0; t < terms; t++)
            {
                int df = documentFrequency[t];
                if (df > 0)
                {
                    double idf = Math.Log(1.0 + (documents - df + 0.5) / (df + 0.5));
                    termWeights[t] = idf * queryCountsList[t];
                }
            }

            var scores = new T[documents];
            for (int d = 0; d < documents; d++)
            {
                double lengthNorm = k1 * (oneMinusB + b * lengths[d] / avgdl);
                int rowOff = d * terms;
                double sum = 0.0;
                for (int t = 0; t < terms; t++)
                {
                    int tf = termCounts[rowOff + t];
                    if (tf > 0)
                    {
                        sum += (tf * k1Plus1 / (tf + lengthNorm)) * termWeights[t];
                    }
                }
                scores[d] = NumOps.FromDouble(sum);
            }

            return scores;
        }

        internal static List<string> Tokenize(string text)
        {
            if (string.IsNullOrWhiteSpace(text))
                return new List<string>();

            var parts = text.ToLowerInvariant().Split(TokenSeparators, StringSplitOptions.RemoveEmptyEntries);
            return new List<string>(parts);
        }

        private bool MatchesFilters(Document<T> document, Dictionary<string, object> filters)
        {
            if (filters.Count == 0)
                return true;

            foreach (var filter in filters)
            {
                if (!document.Metadata.TryGetValue(filter.Key, out var value))
                    return false;

                if (!filter.Value.Equals(value))
                    return false;
            }

            return true;
        }
    }
}
